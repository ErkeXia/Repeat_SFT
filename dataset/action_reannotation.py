"""One fresh annotation per remaining invalid question; no description repair passes."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from dataset.action_annotation import CONFIG, ROOT, atomic_text, check_config, labels_from_prompt
from dataset.action_annotation_api import (TERMINAL, download_result, make_client, safe_error, sleep_checked,
                                          state_path, submit_part)
from dataset.action_annotation_validation import RELAXED, validate_annotation, validation_rules
from dataset.forbidden_repair import read_reply
from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl

PROTOCOL = 'actions15-invalid-reannotation-v1'
PROMPTS = ROOT / 'dataset/prompts/actions15-qwen37-relaxed-v3'
CODE_FILES = ('dataset/reannotate_invalid_actions.py', 'dataset/action_reannotation.py',
              'dataset/action_reannotation_report.py', 'dataset/action_annotation.py',
              'dataset/action_annotation_api.py', 'dataset/action_annotation_validation.py',
              'dataset/forbidden_repair.py', 'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def load_plan(out):
    plan = read_json(out / 'setup/manifest.json')
    if plan.get('protocol') != PROTOCOL:
        raise ValueError('Use a new output directory for the single-pass reannotation job')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen reannotation input changed: {name}')
    return plan


def annotation_of(row):
    return {key: row[key] for key in ('status', 'unresolved_reason', 'steps', 'segments') if key in row}


def request_body(row, system, user_template, config):
    # Intentionally exclude prior annotation, errors and repair history: this is fresh segmentation.
    body = {key: config[key] for key in ('model', 'enable_thinking', 'max_tokens', 'temperature', 'top_p')}
    if config['enable_thinking']:
        body['thinking_budget'] = config['thinking_budget']
    body['messages'] = [{'role': 'system', 'content': system}, {'role': 'user', 'content':
                        user_template.format(question=row['question'], response=row['response'])}]
    return body


def split_requests(folder, rows, system, user_template, config):
    folder.mkdir()
    parts, items, size = [], [], 0
    def flush():
        nonlocal items, size
        if not items:
            return
        name = f'part-{len(parts)+1:04d}'
        (folder / f'{name}.jsonl').write_bytes(b''.join(line for _, line in items))
        parts.append({'name': name, 'file': f'requests/{name}.jsonl', 'count': len(items), 'bytes': size,
                      'ids': [cid for cid, _ in items]})
        items, size = [], 0
    for row in rows:
        request = {'custom_id': row['custom_id'], 'method': 'POST', 'url': config['batch_endpoint'],
                   'body': request_body(row, system, user_template, config)}
        line = (json.dumps(request, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
        if len(line) > min(config['batch_max_line_bytes'], config['batch_max_bytes']):
            raise ValueError(f'{row["question_id"]}: request exceeds byte limit; no reference text truncated')
        if items and (len(items) >= config['batch_max_requests'] or size+len(line) > config['batch_max_bytes']):
            flush()
        items.append((row['custom_id'], line))
        size += len(line)
    flush()
    return parts


def prepare(out, source, *, expected_count=5000, thinking=True, config_path=CONFIG,
            prompt_dir=PROMPTS, thinking_budget=None, max_tokens=None, check_stop=lambda: None):
    out, source, prompt_dir = Path(out).resolve(), Path(source).resolve(), Path(prompt_dir)
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate output directory; preserve the two-pass repair run')
    config = read_json(config_path)
    config.update(enable_thinking=thinking, description_repair_max_rounds=0)
    if thinking_budget is not None:
        config['thinking_budget'] = thinking_budget
    if max_tokens is not None:
        config['max_tokens'] = max_tokens
    check_config(config, require_thinking=False)
    if not thinking:
        config.pop('thinking_budget', None)
    system = (prompt_dir / 'system_prompt.txt').read_text(encoding='utf-8-sig')
    template = (prompt_dir / 'user_prompt.txt').read_text(encoding='utf-8-sig')
    labels = labels_from_prompt(system)
    request = {'source': str(source), 'expected_count': expected_count, 'max_annotation_passes': 1,
               'description_repairs_enabled': False, 'config_sha256': digest(config),
               'system_sha256': digest(system), 'user_template_sha256': digest(template),
               'validation_rules': validation_rules(RELAXED, allow_problem=True),
               'code_sha256': {name: file_hash(ROOT / name) for name in CODE_FILES}}
    if (out / 'setup/manifest.json').exists():
        plan = load_plan(out)
        if plan['request'] != request:
            raise ValueError('Existing reannotation job uses different source/config/prompt/code; choose a new --out')
        return plan
    if (out / 'setup').exists() or (out / 'batch_state').exists():
        raise ValueError('Unknown/incomplete output directory; retain it and choose a new --out')
    export = read_json(source / 'exports/manifest.json')
    if export.get('protocol') != 'actions15-final-valid-invalid-v1':
        raise ValueError('Use the completed two-pass repair run containing exports/valid_annotations.jsonl and invalid_annotations.jsonl')
    if export.get('complete') is not True or export.get('pending_total') != 0:
        raise ValueError(f'Source repair is not complete (pending={export.get("pending_total")}); '
                         'finish/resume repair_forbidden_all.py first. No reannotation requests were submitted.')
    if export['questions'] != expected_count:
        raise ValueError(f'Expected {expected_count} total questions, got {export["questions"]}')
    parent = read_json(source / 'setup/manifest.json')
    if parent['job_id'] != export['parent_job_id'] or parent['questions'] != expected_count or parent['labels'] != labels:
        raise ValueError('Export and source manifest identity/count/action labels differ')
    names = ('valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl')
    hashes = {'exports/manifest.json': file_hash(source / 'exports/manifest.json'),
              'setup/manifest.json': file_hash(source / 'setup/manifest.json')}
    for name in names:
        path = source / 'exports' / name
        sha = file_hash(path)
        if sha != export['files'].get(name):
            raise ValueError(f'Source export changed: {name}')
        hashes[f'exports/{name}'] = sha
    source_samples = source / 'setup/samples.jsonl'
    hashes['setup/samples.jsonl'] = file_hash(source_samples)
    if hashes['setup/samples.jsonl'] != parent['files'].get('samples.jsonl'):
        raise ValueError('Source question/reference snapshot changed')
    if any(iter_jsonl(source / 'exports/pending_annotations.jsonl')):
        raise ValueError('Pending source file is not empty')
    identities = {}
    for row in iter_jsonl(source_samples):
        cid = row['custom_id']
        if cid in identities:
            raise ValueError('Duplicate source sample ID')
        identities[cid] = [row['question_id'], digest(row['question'].encode()), digest(row['response'].encode())]
    previous = list(iter_jsonl(source / 'exports/valid_annotations.jsonl'))
    selected = list(iter_jsonl(source / 'exports/invalid_annotations.jsonl'))
    if len(previous) != export['valid_total'] or len(selected) != export['invalid_total']:
        raise ValueError('Export row counts differ from their manifest')
    seen, qids = set(), set()
    for is_valid, rows in ((True, previous), (False, selected)):
        for row in rows:
            check_stop()
            cid, qid = row['custom_id'], row['question_id']
            identity = [qid, digest(row['question'].encode()), digest(row['response'].encode())]
            if cid in seen or qid in qids or identities.get(cid) != identity:
                raise ValueError(f'Duplicate/mismatched exported question or reference: {cid}')
            seen.add(cid)
            qids.add(qid)
            if is_valid:
                obj = annotation_of(row)
                checks = validate_annotation(json.dumps(obj), labels, row['response'], RELAXED, allow_problem=True)
                if checks['structure_errors'] or checks['description_errors'] or obj.get('status') != 'ok':
                    raise ValueError(f'Previously valid row does not pass the current rules: {cid}')
                if json.loads(row['content']) != obj:
                    raise ValueError(f'Previously valid content/annotation mismatch: {cid}')
            elif row.get('status') != 'invalid' or row.get('resolved') is not False:
                raise ValueError(f'Expected an invalid exported record: {cid}')
    if seen != set(identities) or len(seen) != expected_count:
        raise ValueError('Valid/invalid exports do not partition the entire source dataset')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-reannotation-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'samples.jsonl', selected)
        shutil.copyfile(source / 'exports/valid_annotations.jsonl', stage / 'previous_valid.jsonl')
        write_json(stage / 'source_export_manifest.json', export)
        write_json(stage / 'config.json', config)
        atomic_text(stage / 'system_prompt.txt', system)
        atomic_text(stage / 'user_prompt.txt', template)
        parts = split_requests(stage / 'requests', selected, system, template, config)
        for name in CODE_FILES:
            dest = stage / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name, sha in hashes.items():
            if file_hash(source / name) != sha:
                raise ValueError('Source exports changed during preparation; wait for their writer to finish')
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = None
        plan = {'protocol': PROTOCOL, 'job_id': uuid.uuid4().hex, 'created_at': now(), 'request': request,
                'questions': len(selected), 'total_questions': expected_count, 'previous_valid': len(previous),
                'labels': labels, 'mode': 'batch', 'parts': parts, 'source_sha256': hashes,
                'validation_rules': request['validation_rules'], 'git_commit': commit or None,
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', plan)
        stage.rename(out / 'setup')
    print(f'REANNOTATION prepared: previous_valid={len(previous)}; selected_invalid={len(selected)}; '
          'annotation_passes=1; description_repairs=0.', flush=True)
    return plan


def evaluate_response(row, raw, labels, out, *, terminal_missing=False, batch_state=None):
    result = {'custom_id': row['custom_id'], 'question_id': row['question_id'], 'received': raw is not None,
              'status': 'pending', 'resolved': False, 'annotation': None, 'content': None,
              'reasoning_content': None, 'structure_errors': [], 'description_errors': [],
              'validation_warnings': [], 'failure_details': [], 'invalid_reasons': [],
              'raw_response': raw, 'batch_state': batch_state}
    details = result['failure_details']
    def fail(code, message, **extra):
        details.append({'code': code, 'message': message, **extra})
    if raw is None:
        if terminal_missing:
            fail('missing_response', 'Batch is terminal but no response was returned in its output/error files')
    else:
        if raw.get('custom_id') != row['custom_id']:
            raise ValueError('Raw response custom_id does not match selected question')
        result.update(read_reply(raw, out))
        checks = validate_annotation(result['content'], labels, row['response'], RELAXED, allow_problem=True)
        result.update(checks)
        if result['provider_error'] or result['http_status'] != 200:
            fail('api_error', f'API request failed: HTTP {result["http_status"]}; '
                 f'{json.dumps(result["provider_error"], ensure_ascii=False)}', http_status=result['http_status'])
        if result['finish_reason'] != 'stop':
            fail('incomplete_response', f'Incomplete/unexpected finish_reason: {result["finish_reason"]}')
        for message in result['structure_errors']:
            fail('structure_error', message)
        details.extend(result['description_errors'])
        obj = result['annotation']
        if isinstance(obj, dict) and obj.get('status') == 'unresolved':
            fail('unresolved', f'Model returned unresolved: {obj.get("unresolved_reason")}',
                 unresolved_reason=obj.get('unresolved_reason'))
        result['resolved'] = not details and isinstance(obj, dict) and obj.get('status') == 'ok'
    result['invalid_reasons'] = [entry['message'] for entry in details]
    if raw is not None or terminal_missing:
        result['status'] = 'valid' if result['resolved'] else 'invalid'
    return result


def collected(out, plan):
    rows = list(iter_jsonl(out / 'setup/samples.jsonl'))
    by_id = {r['custom_id']: r for r in rows}
    ids = [cid for part in plan['parts'] for cid in part['ids']]
    if len(by_id) != len(rows) or len(ids) != len(set(ids)) or set(ids) != set(by_id) or len(rows) != plan['questions']:
        raise ValueError('Request parts do not cover exactly the selected invalid questions')
    found, context, all_terminal = {}, {}, True
    for part in plan['parts']:
        path = state_path(out, part)
        state = read_json(path) if path.exists() else {}
        remote = state.get('remote') or {}
        terminal = remote.get('status') in TERMINAL
        for kind in ('output', 'error'):
            fid = remote.get(f'{kind}_file_id')
            info = state.get('downloads', {}).get(kind)
            if terminal and fid and (not info or info.get('file_id') != fid):
                terminal = False
            if not info:
                continue
            path = out / 'downloads' / part['name'] / f'{kind}.jsonl'
            if file_hash(path) != info['sha256']:
                raise ValueError(f'Saved Batch result changed: {path}')
            for raw in iter_jsonl(path):
                cid = raw.get('custom_id')
                if cid not in part['ids'] or cid not in by_id or cid in found:
                    raise ValueError(f'Duplicate/unexpected Batch response: {cid}')
                found[cid] = {**evaluate_response(by_id[cid], raw, plan['labels'], out, batch_state=remote),
                              'raw_file': path.relative_to(out).as_posix()}
        all_terminal &= terminal
        for cid in part['ids']:
            context[cid] = (terminal, remote)
    results = []
    for row in rows:
        cid = row['custom_id']
        if cid in found:
            results.append(found[cid])
        else:
            terminal, remote = context[cid]
            results.append(evaluate_response(row, None, plan['labels'], out, terminal_missing=terminal,
                                             batch_state=remote))
    return rows, results, bool(all_terminal)


def retry_read(call, out, config, check_stop, description, attempts=4):
    """Retry only reads/downloads. Never wrap Batch creation in this retry helper."""
    for attempt in range(attempts):
        check_stop()
        try:
            return call()
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            names = {cls.__name__ for cls in type(exc).__mro__}
            transient = (bool(names & {'APIConnectionError', 'APITimeoutError', 'ConnectError', 'ConnectTimeout',
                                      'ReadError', 'ReadTimeout', 'RemoteProtocolError'})
                         or status in (408, 429) or isinstance(status, int) and status >= 500)
            if not transient or attempt+1 >= attempts:
                raise
            delay = 2**(attempt+1)
            append_jsonl(out / 'events.jsonl', {'at': now(), 'event': 'retry_read', 'operation': description,
                         'attempt': attempt+1, 'delay_seconds': delay, 'error': safe_error(exc, config)})
            print(f'RETRY read {description}: {type(exc).__name__}; waiting {delay}s', flush=True)
            sleep_checked(delay, check_stop)


def run(out, plan, check_stop, *, wait_all=False, poll_seconds=60, client=None,
        retry_submissions=(), adopts=None):
    from dataset.action_reannotation_report import report
    if poll_seconds < 10:
        raise ValueError('Use --poll-seconds >=10')
    names = {p['name'] for p in plan['parts']}
    if not set(retry_submissions) <= names or not set(adopts or {}) <= names:
        raise ValueError('Unknown Batch part in retry/adopt options')
    config = read_json(out / 'setup/config.json')
    try:
        report(out, plan)
        if collected(out, plan)[2]:
            return True
        client = client or make_client(config)
        for part in plan['parts']:
            check_stop()
            state = submit_part(out, part, plan, client, config, check_stop,
                                part['name'] in retry_submissions, (adopts or {}).get(part['name']))
            print(f'ANNOTATION {part["name"]}: {state["batch_id"]} {state["status"]}', flush=True)
        while True:
            terminal, changed = 0, False
            for part in plan['parts']:
                check_stop()
                state = read_json(state_path(out, part))
                remote = retry_read(lambda: client.batches.retrieve(state['batch_id']).model_dump(mode='json'),
                                    out, config, check_stop, f'status {part["name"]}')
                if remote.get('input_file_id') != state['input_file_id']:
                    raise ValueError('Remote Batch input file identity mismatch')
                changed |= remote['status'] != (state.get('remote') or {}).get('status')
                state.update(status=remote['status'], last_poll=now(), remote=remote)
                write_json(state_path(out, part), state)
                append_jsonl(out / 'events.jsonl', {'at': now(), 'part': part['name'], 'remote': remote})
                print(f'ANNOTATION {part["name"]}: {remote["status"]}; {remote.get("request_counts")}', flush=True)
                if remote['status'] in TERMINAL:
                    terminal += 1
                    for kind in ('output', 'error'):
                        fid = remote.get(f'{kind}_file_id')
                        if fid:
                            changed |= retry_read(lambda: download_result(out, part, kind, fid, client, state),
                                                  out, config, check_stop, f'download {part["name"]}/{kind}')
            if changed or terminal == len(plan['parts']):
                report(out, plan)
            if terminal == len(plan['parts']) or not wait_all:
                return terminal == len(plan['parts'])
            sleep_checked(poll_seconds, check_stop)
    finally:
        report(out, plan)
