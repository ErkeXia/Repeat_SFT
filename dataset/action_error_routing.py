"""Route remaining forbidden-only errors to repair and numeric/formula errors to annotation."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from dataset.action_annotation import CONFIG, ROOT, atomic_text, check_config, labels_from_prompt
from dataset.action_annotation_api import (TERMINAL, download_result, make_client, sleep_checked,
                                          state_path, submit_part)
from dataset.action_annotation_validation import RELAXED, validate_annotation, validation_rules
from dataset.action_reannotation import (PROMPTS, annotation_of, evaluate_response,
                                        request_body as annotation_request, retry_read)
from dataset.forbidden_repair import PROMPT, request_body as repair_request, result_record
from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl

PROTOCOL = 'actions15-error-routing-v1'
STAGE_PROTOCOL = 'actions15-error-routing-stage-v1'
STAGES = ('repair-01', 'annotation-01', 'repair-02')
DESCRIPTION_CODES = {'forbidden_terms', 'formula_or_number', 'word_count', 'single_sentence', 'narrator_reference'}
CODE_FILES = ('dataset/route_invalid_actions.py', 'dataset/action_error_routing.py',
              'dataset/action_error_routing_report.py', 'dataset/action_reannotation.py',
              'dataset/action_annotation.py', 'dataset/action_annotation_api.py',
              'dataset/action_annotation_validation.py', 'dataset/forbidden_repair.py',
              'dataset/partition_action_annotations.py', 'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def load_plan(out, protocol=PROTOCOL):
    plan = read_json(out / 'setup/manifest.json')
    if plan.get('protocol') != protocol:
        raise ValueError('Wrong job type; use a separate output directory for error routing')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen input changed: {name}')
    return plan


def reason_codes(result):
    return {e['code'] for e in result['failure_details']}


def choose_route(result):
    codes = reason_codes(result)
    if result['resolved']:
        return 'already_valid'
    if codes == {'forbidden_terms'}:
        return 'forbidden_repair'
    # Numeric errors take priority over forbidden terms, but a broken/incomplete response
    # must not be mistaken for a description-only error.
    if 'formula_or_number' in codes and codes <= DESCRIPTION_CODES:
        return 'formula_reannotation'
    return 'keep_invalid'


def read_source(source, labels, expected_count, check_stop):
    export = read_json(source / 'exports/manifest.json')
    if export.get('protocol') != 'actions15-reannotated-valid-invalid-v1':
        raise ValueError('Use the completed reannotate_invalid_actions.py run as --source')
    if export.get('complete') is not True or export.get('pending_total') != 0:
        raise ValueError('Source reannotation is not complete; collect its pending Batch results first')
    parent = read_json(source / 'setup/manifest.json')
    if (export['questions'] != expected_count or parent.get('total_questions') != expected_count
            or parent['job_id'] != export['parent_job_id'] or parent['labels'] != labels):
        raise ValueError('Source total count, job identity or action labels differ')
    hashes = {name: file_hash(source / name) for name in ('exports/manifest.json', 'setup/manifest.json')}
    for name in ('valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl'):
        sha = file_hash(source / 'exports' / name)
        if sha != export['files'].get(name):
            raise ValueError(f'Source export changed: {name}')
        hashes[f'exports/{name}'] = sha
    # The reannotation job snapshots only its invalid subset in samples.jsonl;
    # its previous_valid.jsonl contains the rest of the full dataset.
    identities = {}
    for name in ('samples.jsonl', 'previous_valid.jsonl'):
        sha = file_hash(source / 'setup' / name)
        if sha != parent['files'].get(name):
            raise ValueError(f'Source input changed: {name}')
        hashes[f'setup/{name}'] = sha
        for row in iter_jsonl(source / 'setup' / name):
            cid = row['custom_id']
            if cid in identities:
                raise ValueError('Duplicate source sample ID')
            identities[cid] = [row['question_id'], digest(row['question']), digest(row['response'])]
    previous = list(iter_jsonl(source / 'exports/valid_annotations.jsonl'))
    invalid = list(iter_jsonl(source / 'exports/invalid_annotations.jsonl'))
    if (len(previous) != export['valid_total'] or len(invalid) != export['invalid_total']
            or any(iter_jsonl(source / 'exports/pending_annotations.jsonl'))):
        raise ValueError('Export counts/pending file differ from the manifest')
    seen, qids, selected = set(), set(), []
    for is_valid, rows in ((True, previous), (False, invalid)):
        for row in rows:
            check_stop()
            cid, qid = row['custom_id'], row['question_id']
            if (cid in seen or qid in qids
                    or identities.get(cid) != [qid, digest(row['question']), digest(row['response'])]):
                raise ValueError(f'Duplicate/mismatched exported question or reference: {cid}')
            seen.add(cid)
            qids.add(qid)
            if is_valid:
                obj = annotation_of(row)
                checks = validate_annotation(json.dumps(obj), labels, row['response'], RELAXED, allow_problem=True)
                if (checks['structure_errors'] or checks['description_errors'] or obj.get('status') != 'ok'
                        or json.loads(row['content']) != obj):
                    raise ValueError(f'Previously valid annotation no longer passes: {cid}')
            else:
                if row.get('status') != 'invalid' or row.get('resolved') is not False:
                    raise ValueError(f'Expected an invalid exported record: {cid}')
                result = evaluate_response(row, row.get('raw_response'), labels, source,
                                           terminal_missing=True, batch_state=row.get('batch_state'))
                selected.append({**row, 'routing_initial_result': result, 'route': choose_route(result)})
    if seen != set(identities) or len(seen) != expected_count:
        raise ValueError('Valid/invalid exports do not partition the whole source dataset')
    return previous, selected, export, hashes


def prepare(out, source, *, expected_count=5000, thinking=True, config_path=CONFIG,
            thinking_budget=None, max_tokens=None, check_stop=lambda: None):
    out, source = Path(out).resolve(), Path(source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate output directory; preserve the source run')
    config = read_json(config_path)
    config.update(enable_thinking=thinking, description_repair_max_rounds=2)
    if thinking_budget is not None:
        config['thinking_budget'] = thinking_budget
    if max_tokens is not None:
        config['max_tokens'] = max_tokens
    check_config(config, require_thinking=False)
    if not thinking:
        config.pop('thinking_budget', None)
    prompts = {'annotation_system.txt': (PROMPTS / 'system_prompt.txt').read_text(encoding='utf-8-sig'),
               'annotation_user.txt': (PROMPTS / 'user_prompt.txt').read_text(encoding='utf-8-sig'),
               'repair_system.txt': PROMPT.read_text(encoding='utf-8-sig')}
    labels = labels_from_prompt(prompts['annotation_system.txt'])
    request = {'source': str(source), 'expected_count': expected_count, 'max_repair_rounds': 2,
               'max_annotation_passes': 1, 'config_sha256': digest(config),
               'prompts_sha256': {name: digest(value) for name, value in prompts.items()},
               'validation_rules': validation_rules(RELAXED, allow_problem=True),
               'code_sha256': {name: file_hash(ROOT / name) for name in CODE_FILES}}
    if (out / 'setup/manifest.json').exists():
        plan = load_plan(out)
        if plan['request'] != request:
            raise ValueError('Source/config/prompt/code differs; choose a new --out')
        return plan
    if (out / 'setup').exists() or (out / 'stages').exists():
        raise ValueError('Incomplete/unknown output directory; retain evidence and choose another --out')
    previous, selected, export, hashes = read_source(source, labels, expected_count, check_stop)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-routing-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'samples.jsonl', selected)
        write_jsonl(stage / 'previous_valid.jsonl', previous)
        write_json(stage / 'source_export_manifest.json', export)
        write_json(stage / 'config.json', config)
        for name, value in prompts.items():
            atomic_text(stage / name, value)
        for name in CODE_FILES:
            dest = stage / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name, sha in hashes.items():
            if file_hash(source / name) != sha:
                raise ValueError('Source changed during preparation; wait for its writer to finish')
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = None
        plan = {'protocol': PROTOCOL, 'job_id': uuid.uuid4().hex, 'created_at': now(), 'request': request,
                'questions': len(selected), 'total_questions': expected_count, 'previous_valid': len(previous),
                'route_counts': dict(Counter(r['route'] for r in selected)), 'labels': labels,
                'validation_rules': request['validation_rules'], 'source_sha256': hashes, 'git_commit': commit or None,
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', plan)
        stage.rename(out / 'setup')
    print(f'ROUTES previous_valid={len(previous)}; remaining={len(selected)}; {plan["route_counts"]}', flush=True)
    return plan


def stage_path(out, name):
    return out / 'stages' / name


def next_stage(state):
    if state['route'] == 'forbidden_repair':
        if not state['history']:
            return 'repair-01'
        if len(state['history']) == 1 and reason_codes(state['result']) == {'forbidden_terms'}:
            return 'repair-02'
    elif state['route'] == 'formula_reannotation' and not state['history']:
        return 'annotation-01'
    return None


def evaluate_repair(row, raw, labels, target, *, terminal_missing=False, batch_state=None):
    result = result_record(row, raw, labels, target)
    details = []
    if raw is None:
        if terminal_missing:
            details.append({'code': 'missing_response', 'message': 'Batch is terminal but no response was returned'})
    else:
        if result.get('provider_error') or result.get('http_status') != 200:
            details.append({'code': 'api_error', 'message': f'API request failed: HTTP {result.get("http_status")}; '
                            f'{json.dumps(result.get("provider_error"), ensure_ascii=False)}'})
        if result['finish_reason'] != 'stop':
            details.append({'code': 'incomplete_response', 'message': f'Unexpected finish_reason: {result["finish_reason"]}'})
        details.extend({'code': 'structure_error', 'message': error} for error in result['structure_errors'])
        details.extend({'code': 'repair_guard', 'message': error} for error in result['repair_guard_errors'])
        details.extend(result['description_errors'])
    result.update(failure_details=details, invalid_reasons=[e['message'] for e in details], batch_state=batch_state,
                  status='valid' if result['resolved'] else 'invalid' if raw is not None or terminal_missing else 'pending')
    return result


def collect_stage(target, sp):
    rows = list(iter_jsonl(target / 'setup/samples.jsonl'))
    by_id = {r['custom_id']: r for r in rows}
    ids = [cid for part in sp['parts'] for cid in part['ids']]
    if len(by_id) != len(rows) or len(ids) != len(set(ids)) or set(ids) != set(by_id) or len(rows) != sp['questions']:
        raise ValueError('Stage parts do not cover the selected questions exactly')
    found, contexts, all_terminal = {}, {}, True
    evaluate = evaluate_repair if sp['stage'].startswith('repair-') else evaluate_response
    for part in sp['parts']:
        path = state_path(target, part)
        state = read_json(path) if path.exists() else {}
        remote = state.get('remote') or {}
        terminal = remote.get('status') in TERMINAL
        for kind in ('output', 'error'):
            fid, info = remote.get(f'{kind}_file_id'), state.get('downloads', {}).get(kind)
            if terminal and fid and (not info or info.get('file_id') != fid):
                terminal = False
            if not info:
                continue
            path = target / 'downloads' / part['name'] / f'{kind}.jsonl'
            if file_hash(path) != info['sha256']:
                raise ValueError(f'Saved Batch result changed: {path}')
            for raw in iter_jsonl(path):
                cid = raw.get('custom_id')
                if cid not in part['ids'] or cid not in by_id or cid in found:
                    raise ValueError(f'Duplicate/unexpected Batch response: {cid}')
                result = evaluate(by_id[cid], raw, sp['labels'], target, batch_state=remote)
                result['raw_file'] = path.relative_to(target).as_posix()
                found[cid] = result
        all_terminal &= terminal
        contexts.update({cid: (terminal, remote) for cid in part['ids']})
    for row in rows:
        cid = row['custom_id']
        if cid not in found:
            terminal, remote = contexts[cid]
            found[cid] = evaluate(row, None, sp['labels'], target, terminal_missing=terminal, batch_state=remote)
    return rows, found, bool(all_terminal)


def current_view(out, plan):
    rows = list(iter_jsonl(out / 'setup/samples.jsonl'))
    states = {r['custom_id']: {'source': r, 'route': r['route'], 'result': r['routing_initial_result'],
                              'history': []} for r in rows}
    summaries, terminal_stages = {}, set()
    for name in STAGES:
        target = stage_path(out, name)
        if not (target / 'setup/manifest.json').exists():
            continue
        if name == 'repair-02' and 'repair-01' not in terminal_stages:
            raise ValueError('Collect all of repair-01 before repair-02')
        sp = load_plan(target, STAGE_PROTOCOL)
        if sp['parent_job_id'] != plan['job_id'] or sp['stage'] != name or sp['labels'] != plan['labels']:
            raise ValueError('Stage belongs to a different routing job')
        if sp['parent_setup_files'] != plan['files']:
            raise ValueError('Stage does not refer to the frozen parent setup')
        samples, results, terminal = collect_stage(target, sp)
        expected = {cid for cid, s in states.items() if next_stage(s) == name}
        if {r['custom_id'] for r in samples} != expected:
            raise ValueError('Stage selection differs from current routing decisions')
        for row in samples:
            cid = row['custom_id']
            state = states[cid]
            result = state['result']
            if (any(row[k] != state['source'][k] for k in ('question_id', 'question', 'response'))
                    or row['annotation'] != result['annotation'] or row['description_errors'] != result['description_errors']):
                raise ValueError('Stage input differs from the preceding result')
            if results[cid]['status'] != 'pending':
                state['result'] = results[cid]
                state['history'].append({'stage': name, 'stage_directory': target.relative_to(out).as_posix(),
                                         'result': results[cid]})
        summaries[name] = {'questions': len(samples), 'terminal': terminal,
                           **dict(Counter(r['status'] for r in results.values()))}
        if terminal:
            terminal_stages.add(name)
    for state in states.values():
        state['status'] = ('valid' if state['result']['resolved'] else 'pending' if next_stage(state) else 'invalid')
    complete = all(s['status'] != 'pending' for s in states.values()) and all(s['terminal'] for s in summaries.values())
    return list(states.values()), summaries, complete


def prepare_stage(out, plan, name, states):
    target = stage_path(out, name)
    if (target / 'setup/manifest.json').exists():
        return load_plan(target, STAGE_PROTOCOL)
    selected = [s for s in states if next_stage(s) == name]
    if not selected:
        return None
    if name == 'repair-02':
        prior = stage_path(out, 'repair-01')
        if not collect_stage(prior, load_plan(prior, STAGE_PROTOCOL))[2]:
            raise ValueError('First repair stage is not fully collected')
    config = read_json(out / 'setup/config.json')
    repair = name.startswith('repair-')
    system = (out / 'setup' / ('repair_system.txt' if repair else 'annotation_system.txt')).read_text(encoding='utf-8')
    template = (out / 'setup/annotation_user.txt').read_text(encoding='utf-8')
    rows = []
    for state in selected:
        row, result = state['source'], state['result']
        rows.append({**{k: row.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')},
                     'source_custom_id': row['custom_id'], 'annotation': result['annotation'],
                     'content': json.dumps(result['annotation'], ensure_ascii=False),
                     'description_errors': result['description_errors']})
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'setup').exists():
        raise ValueError('Incomplete stage setup; preserve evidence and inspect before continuing')
    with tempfile.TemporaryDirectory(prefix='.prepare-stage-', dir=target) as temp:
        setup = Path(temp) / 'setup'
        setup.mkdir()
        write_jsonl(setup / 'samples.jsonl', rows)
        parts, batch, size = [], [], 0
        def flush():
            nonlocal batch, size
            if not batch:
                return
            part = f'part-{len(parts)+1:04d}'
            path = setup / 'requests' / f'{part}.jsonl'
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b''.join(line for _, line in batch))
            parts.append({'name': part, 'file': f'requests/{part}.jsonl', 'count': len(batch),
                          'bytes': size, 'ids': [cid for cid, _ in batch]})
            batch, size = [], 0
        for row in rows:
            body = repair_request(row, system, config) if repair else annotation_request(row, system, template, config)
            req = {'custom_id': row['custom_id'], 'method': 'POST', 'url': config['batch_endpoint'], 'body': body}
            line = (json.dumps(req, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
            if len(line) > min(config['batch_max_line_bytes'], config['batch_max_bytes']):
                raise ValueError(f'{row["custom_id"]}: request exceeds Batch byte limit; no text truncated')
            if batch and (len(batch) >= config['batch_max_requests'] or size+len(line) > config['batch_max_bytes']):
                flush()
            batch.append((row['custom_id'], line))
            size += len(line)
        flush()
        sp = {'protocol': STAGE_PROTOCOL, 'parent_job_id': plan['job_id'], 'job_id': uuid.uuid4().hex,
              'stage': name, 'labels': plan['labels'], 'parts': parts, 'questions': len(rows),
              'parent_setup_files': plan['files'], 'created_at': now(),
              'files': {p.relative_to(setup).as_posix(): file_hash(p) for p in setup.rglob('*') if p.is_file()}}
        write_json(setup / 'manifest.json', sp)
        setup.rename(target / 'setup')
    return sp


def run(out, plan, check_stop, *, wait_all=False, poll_seconds=60, client=None, retry_submissions=(), adopts=None):
    from dataset.action_error_routing_report import report
    if poll_seconds < 10:
        raise ValueError('Use --poll-seconds >=10')
    overrides = set(retry_submissions) | set(adopts or {})
    for ident in overrides:
        if '/' not in ident or ident.split('/', 1)[0] not in STAGES:
            raise ValueError('Use STAGE/part-0001 in retry/adopt options')
    config = read_json(out / 'setup/config.json')
    try:
        while True:
            check_stop()
            states, stages, complete = current_view(out, plan)
            if complete:
                return True
            for name in STAGES:
                if name == 'repair-02' and not stages.get('repair-01', {}).get('terminal'):
                    continue
                prepare_stage(out, plan, name, states)
            report(out, plan)
            client = client or make_client(config)
            # Submit both independent initial stages before waiting for either one.
            active = []
            for name in STAGES:
                target = stage_path(out, name)
                if not (target / 'setup/manifest.json').exists():
                    continue
                sp = load_plan(target, STAGE_PROTOCOL)
                names = {f'{name}/{p["name"]}' for p in sp['parts']}
                if any(ident.startswith(name+'/') and ident not in names for ident in overrides):
                    raise ValueError(f'Unknown part in {name}')
                if collect_stage(target, sp)[2]:
                    continue
                for part in sp['parts']:
                    ident = f'{name}/{part["name"]}'
                    check_stop()
                    state = submit_part(target, part, sp, client, config, check_stop,
                                        ident in retry_submissions, (adopts or {}).get(ident))
                    print(f'ROUTE {ident}: {state["batch_id"]} {state["status"]}', flush=True)
                active.append((name, target, sp))
            for name, target, sp in active:
                for part in sp['parts']:
                    check_stop()
                    ident = f'{name}/{part["name"]}'
                    state = read_json(state_path(target, part))
                    remote = retry_read(lambda: client.batches.retrieve(state['batch_id']).model_dump(mode='json'),
                                        target, config, check_stop, f'status {ident}')
                    if remote.get('input_file_id') != state['input_file_id']:
                        raise ValueError('Remote Batch input file identity mismatch')
                    state.update(status=remote['status'], last_poll=now(), remote=remote)
                    write_json(state_path(target, part), state)
                    append_jsonl(target / 'events.jsonl', {'at': now(), 'part': part['name'], 'remote': remote})
                    print(f'ROUTE {ident}: {remote["status"]}; {remote.get("request_counts")}', flush=True)
                    if remote['status'] in TERMINAL:
                        for kind in ('output', 'error'):
                            fid = remote.get(f'{kind}_file_id')
                            if fid:
                                retry_read(lambda: download_result(target, part, kind, fid, client, state),
                                           target, config, check_stop, f'download {ident}/{kind}')
            report(out, plan)
            states, stages, complete = current_view(out, plan)
            if complete:
                return True
            if (stages.get('repair-01', {}).get('terminal') and 'repair-02' not in stages
                    and any(next_stage(s) == 'repair-02' for s in states)):
                continue
            if not wait_all:
                return False
            sleep_checked(poll_seconds, check_stop)
    finally:
        report(out, plan)
