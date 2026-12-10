"""At most two file-Batch passes over forbidden-only errors; preserve all source questions."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from dataset.action_annotation import CONFIG, ROOT, atomic_text, check_config
from dataset.action_annotation_api import (TERMINAL, download_result, make_client, require_collected_terminal,
                                          sleep_checked, state_path, submit_part)
from dataset.action_annotation_validation import RELAXED, validation_rules
from dataset.forbidden_repair import PROMPT, request_body, result_record, source_info
from dataset.partition_action_annotations import recheck
from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl

PROTOCOL = 'actions15-forbidden-two-pass-v1'
ROUND_PROTOCOL = 'actions15-forbidden-batch-round-v1'
ORIGINS = ('initial_valid', 'revalidated_valid', 'repaired_valid')
CODE_FILES = ('dataset/repair_forbidden_all.py', 'dataset/forbidden_repair_batch.py',
              'dataset/forbidden_repair_batch_report.py', 'dataset/forbidden_repair.py',
              'dataset/partition_action_annotations.py', 'dataset/action_annotation_validation.py',
              'dataset/action_annotation.py', 'dataset/action_annotation_api.py',
              'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def load_plan(out, protocol=PROTOCOL):
    plan = read_json(out / 'setup/manifest.json')
    if plan.get('protocol') != protocol:
        raise ValueError('Wrong job type; use a new two-pass output directory')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen input changed: {out / "setup" / name}')
    return plan


def initial_origin(before, checked, comparison):
    if not checked['resolved']:
        return None
    modified = (before.get('initial_annotation') is not None and
                before['annotation'] != before['initial_annotation'])
    if modified:
        return 'repaired_valid'
    if comparison is not None:
        return 'initial_valid' if comparison['old_valid'] is True else 'revalidated_valid'
    return 'initial_valid' if before['resolved'] else 'revalidated_valid'


def prepare(out, source, *, expected_count=5000, thinking=True, config_path=CONFIG,
            prompt_path=PROMPT, thinking_budget=None, max_tokens=None, check_stop=lambda: None):
    out, source = Path(out).resolve(), Path(source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate --out; original annotations and reports must remain intact')
    config = read_json(config_path)
    config['enable_thinking'] = thinking
    if thinking_budget is not None:
        config['thinking_budget'] = thinking_budget
    if max_tokens is not None:
        config['max_tokens'] = max_tokens
    check_config(config, require_thinking=False)
    if not thinking:
        config.pop('thinking_budget', None)
    prompt = Path(prompt_path).read_text(encoding='utf-8-sig')
    request = {'source': str(source), 'expected_count': expected_count, 'max_rounds': 2,
               'config_sha256': digest(config), 'prompt_sha256': digest(prompt),
               'rules': validation_rules(RELAXED, allow_problem=True),
               'code_sha256': {name: file_hash(ROOT / name) for name in CODE_FILES}}
    if (out / 'setup/manifest.json').exists():
        plan = load_plan(out)
        if plan['request'] != request:
            raise ValueError('Different source/config/prompt/code; use a new --out')
        print('Reusing frozen source annotations; no old Batch jobs are queried.', flush=True)
        return plan
    if (out / 'setup').exists() or (out / 'rounds').exists():
        raise ValueError('Incomplete/unknown output directory; retain it and choose a new --out')
    info = source_info(source)
    if info['kind'] != 'parent':
        raise ValueError('Use the completed parent 5000-question recheck run, not its remaining-only export or 30-question pilot')
    if info['expected_count'] != expected_count:
        raise ValueError(f'Expected {expected_count} source questions, found {info["expected_count"]}')
    # This file distinguishes original validity from the earlier relaxed-rule revalidation.
    comparison_path = source / 'setup/revalidation_comparison.jsonl'
    comparisons = {}
    if comparison_path.exists():
        info['hashes']['setup/revalidation_comparison.jsonl'] = file_hash(comparison_path)
        for item in iter_jsonl(comparison_path):
            cid = item['custom_id']
            if cid in comparisons or cid not in info['expected_rows']:
                raise ValueError(f'Duplicate/unexpected revalidation comparison: {cid}')
            if item['question_id'] != info['expected_rows'][cid][0]:
                raise ValueError('Revalidation comparison question_id mismatch')
            comparisons[cid] = item
        if set(comparisons) != set(info['expected_rows']):
            raise ValueError('Incomplete original-versus-revalidated comparison')
    samples, seen, qids = [], set(), set()
    for row in iter_jsonl(source / info['file']):
        check_stop()
        cid, qid = row['custom_id'], row['question_id']
        identity = [qid, digest(row['question'].encode()), digest(row['response'].encode())]
        if cid in seen or qid in qids or info['expected_rows'].get(cid) != identity:
            raise ValueError(f'Duplicate, unexpected, or changed source question: {cid}')
        seen.add(cid)
        qids.add(qid)
        checked = recheck(row, info['labels'])
        samples.append({**checked, 'origin_category': initial_origin(row, checked, comparisons.get(cid)),
                        'origin_comparison': comparisons.get(cid)})
    if seen != set(info['expected_rows']):
        raise ValueError(f'Incomplete parent report: {len(seen)}/{expected_count}; no API requests made')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-two-pass-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'samples.jsonl', samples)
        write_jsonl(stage / 'eligible_pool.jsonl', (r for r in samples if r['partition_group'] == 'forbidden_only'))
        write_json(stage / 'config.json', config)
        atomic_text(stage / 'system_prompt.txt', prompt)
        for name in CODE_FILES:
            dest = stage / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name, sha in info['hashes'].items():
            if file_hash(source / name) != sha:
                raise ValueError('Source changed while being read; wait for its writer to finish')
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = None
        plan = {'protocol': PROTOCOL, 'job_id': uuid.uuid4().hex, 'created_at': now(), 'request': request,
                'questions': len(samples), 'labels': info['labels'], 'max_rounds': 2, 'git_commit': commit or None,
                'source_sha256': info['hashes'], 'validation_rules': request['rules'],
                'origin_basis': 'original first-pass comparison' if comparisons else 'source report before this recheck',
                'initial_groups': dict(Counter(r['partition_group'] for r in samples)),
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', plan)
        stage.rename(out / 'setup')
    print(f'PREPARED {len(samples)} questions; forbidden_only={plan["initial_groups"].get("forbidden_only", 0)}; '
          'max_rounds=2; file Batch API.', flush=True)
    return plan


def eligible(result):
    return (result['received'] and not result['resolved'] and not result['structure_errors']
            and not result['repair_guard_errors']
            and {e['code'] for e in result['description_errors']} == {'forbidden_terms'})


def round_path(out, number):
    return out / 'rounds' / f'round-{number:02d}'


def collect_round(target, plan):
    """Join by custom_id and require durable terminal downloads before completing a round."""
    samples = list(iter_jsonl(target / 'setup/samples.jsonl'))
    by_id = {r['custom_id']: r for r in samples}
    if len(by_id) != len(samples):
        raise ValueError('Duplicate round input ID')
    part_ids = [cid for part in plan['parts'] for cid in part['ids']]
    if len(part_ids) != len(set(part_ids)) or set(part_ids) != set(by_id) or len(samples) != plan['questions']:
        raise ValueError('Round parts do not cover exactly the selected questions')
    found, completed_ids, all_terminal = {}, set(), True
    for part in plan['parts']:
        path = state_path(target, part)
        state = read_json(path) if path.exists() else {}
        terminal = (state.get('remote') or {}).get('status') in TERMINAL
        if terminal:
            try:
                require_collected_terminal(target, part)
            except ValueError:
                terminal = False
        all_terminal &= terminal
        if terminal:
            completed_ids.update(part['ids'])
        for kind in ('output', 'error'):
            info = state.get('downloads', {}).get(kind)
            if not info:
                continue  # Uncommitted/partial downloads never count as complete results.
            path = target / 'downloads' / part['name'] / f'{kind}.jsonl'
            if file_hash(path) != info['sha256']:
                raise ValueError(f'Saved Batch result changed: {path}')
            for raw in iter_jsonl(path):
                cid = raw.get('custom_id')
                if cid not in part['ids'] or cid not in by_id or cid in found:
                    raise ValueError(f'Duplicate/unexpected Batch response: {cid}')
                result = result_record(by_id[cid], raw, plan['labels'], target)
                result['raw_file'] = path.relative_to(target).as_posix()
                found[cid] = result
    for cid in completed_ids - set(found):
        result = result_record(by_id[cid], None, plan['labels'], target)
        result['structure_errors'] = ['Missing response in terminal Batch output/error files']
        found[cid] = result
    return samples, found, bool(all_terminal)


def current_view(out, plan):
    rows = list(iter_jsonl(out / 'setup/samples.jsonl'))
    states = {r['custom_id']: {'source': r, 'annotation': r['annotation'], 'content': r['content'],
              'description_errors': r['description_errors'], 'structure_errors': r['structure_errors'],
              'repair_guard_errors': r.get('repair_guard_errors', []), 'resolved': r['resolved'],
              'origin_category': r['origin_category'], 'eligible': r['partition_group'] == 'forbidden_only',
              'history': [], 'status': 'valid' if r['resolved'] else
              'pending' if r['partition_group'] == 'forbidden_only' else 'invalid',
              'last_round': 0, 'invalid_group': r['partition_group']} for r in rows}
    round_summaries, barrier = [], False
    for number in (1, 2):
        target = round_path(out, number)
        if not (target / 'setup/manifest.json').exists():
            if number == 1 and (round_path(out, 2) / 'setup/manifest.json').exists():
                raise ValueError('Round two exists without round one')
            break
        if barrier:
            raise ValueError('Round two must not exist before round one is fully collected')
        rp = load_plan(target, ROUND_PROTOCOL)
        if rp.get('parent_job_id') != plan['job_id'] or rp['round'] != number or rp['labels'] != plan['labels']:
            raise ValueError('Round does not belong to this parent run')
        for name in ('system_prompt.txt', 'config.json'):
            if file_hash(target / 'setup' / name) != file_hash(out / 'setup' / name):
                raise ValueError('Round prompt/config differs from the frozen parent')
        samples, results, terminal = collect_round(target, rp)
        expected = {cid for cid, state in states.items() if state['eligible']}
        if {r['custom_id'] for r in samples} != expected:
            raise ValueError('Round selection does not exactly match the current forbidden-only set')
        counts = Counter()
        for sample in samples:
            cid = sample['custom_id']
            state = states[cid]
            source = state['source']
            if (sample['annotation'] != state['annotation'] or sample['description_errors'] != state['description_errors']
                    or any(sample[k] != source[k] for k in ('question_id', 'question', 'response'))):
                raise ValueError('Round input does not match its preceding annotation/error state')
            if cid not in results:
                continue
            r = results[cid]
            retry = eligible(r)
            # Even if the old annotation only had forbidden words, a newly introduced
            # non-forbidden/transport/guard error disqualifies this question from round two.
            state.update(annotation=r['annotation'], content=(json.dumps(r['annotation'], ensure_ascii=False)
                         if r['annotation'] is not None else None), description_errors=r['description_errors'],
                         structure_errors=r['structure_errors'], repair_guard_errors=r['repair_guard_errors'],
                         resolved=r['resolved'], origin_category='repaired_valid' if r['resolved'] else None,
                         eligible=retry and number < 2, last_round=number,
                         status='valid' if r['resolved'] else 'pending' if retry and number < 2 else 'invalid',
                         invalid_group='forbidden_only' if retry else 'api_or_structure'
                         if r['structure_errors'] or r['repair_guard_errors'] else 'other_description')
            state['history'].append({'round': number, 'only_forbidden_after': retry,
                                     'round_directory': target.relative_to(out).as_posix(), 'result': r})
            counts['received'] += r['received']
            counts['missing'] += not r['received']
            counts['repaired'] += r['resolved']
            counts['only_forbidden_remaining'] += retry
            counts['non_forbidden_failure'] += not r['resolved'] and not retry
        round_summaries.append({'round': number, 'input_questions': len(samples), 'terminal': terminal,
                                'pending': len(samples)-len(results), **{k: counts[k] for k in
                                ('received', 'missing', 'repaired', 'only_forbidden_remaining', 'non_forbidden_failure')}})
        barrier = not terminal
    complete = (not barrier and not any(s['status'] == 'pending' for s in states.values()))
    return list(states.values()), round_summaries, complete


def prepare_round(out, plan, number, states):
    if number not in (1, 2):
        raise ValueError('Exactly two rounds at most')
    target = round_path(out, number)
    if (target / 'setup/manifest.json').exists():
        return load_plan(target, ROUND_PROTOCOL)
    if number == 2:
        prior = round_path(out, 1)
        _, _, terminal = collect_round(prior, load_plan(prior, ROUND_PROTOCOL))
        if not terminal:
            raise ValueError('Finish and collect ALL first-round parts before preparing round two')
    config = read_json(out / 'setup/config.json')
    prompt = (out / 'setup/system_prompt.txt').read_text(encoding='utf-8')
    samples = [{**s['source'], 'source_custom_id': s['source']['custom_id'], 'annotation': s['annotation'],
                'content': s['content'], 'description_errors': s['description_errors']} for s in states if s['eligible']]
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'setup').exists():
        raise ValueError('Incomplete round setup exists; retain evidence and inspect before continuing')
    with tempfile.TemporaryDirectory(prefix='.prepare-round-', dir=target) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'samples.jsonl', samples)
        write_json(stage / 'config.json', config)
        atomic_text(stage / 'system_prompt.txt', prompt)
        parts, batch, size = [], [], 0
        def flush():
            nonlocal batch, size
            if not batch:
                return
            name = f'part-{len(parts)+1:04d}'
            path = stage / 'requests' / f'{name}.jsonl'
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b''.join(line for _, line in batch))
            parts.append({'name': name, 'file': f'requests/{name}.jsonl', 'count': len(batch),
                          'bytes': size, 'ids': [cid for cid, _ in batch]})
            batch, size = [], 0
        for row in samples:
            req = {'custom_id': row['custom_id'], 'method': 'POST', 'url': config['batch_endpoint'],
                   'body': request_body(row, prompt, config)}
            line = (json.dumps(req, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
            if len(line) > min(config['batch_max_line_bytes'], config['batch_max_bytes']):
                raise ValueError(f'{row["custom_id"]}: request exceeds Batch byte limit; no text truncated')
            if batch and (len(batch) >= config['batch_max_requests'] or size+len(line) > config['batch_max_bytes']):
                flush()
            batch.append((row['custom_id'], line))
            size += len(line)
        flush()
        rp = {'protocol': ROUND_PROTOCOL, 'parent_job_id': plan['job_id'], 'job_id': uuid.uuid4().hex,
              'round': number, 'labels': plan['labels'], 'parts': parts, 'questions': len(samples),
              'created_at': now(), 'files': {p.relative_to(stage).as_posix(): file_hash(p)
              for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', rp)
        stage.rename(target / 'setup')
    return rp


def run_round(target, plan, check_stop, *, wait_all, poll_seconds, client, on_change,
              retry_submissions=(), adopts=None):
    config = read_json(target / 'setup/config.json')
    names = {p['name'] for p in plan['parts']}
    if not set(retry_submissions) <= names or not set(adopts or {}) <= names:
        raise ValueError('Unknown Batch part in retry/adopt options')
    # Fully collected rounds are replayed entirely offline on resume.
    if collect_round(target, plan)[2]:
        return True
    for part in plan['parts']:
        check_stop()
        state = submit_part(target, part, plan, client, config, check_stop,
                            part['name'] in retry_submissions, (adopts or {}).get(part['name']))
        print(f'ROUND {plan["round"]}/2 {part["name"]}: {state["batch_id"]} {state["status"]}', flush=True)
    while True:
        terminal, changed = 0, False
        for part in plan['parts']:
            check_stop()
            path = state_path(target, part)
            state = read_json(path)
            old = state.get('remote') or {}
            remote = client.batches.retrieve(state['batch_id']).model_dump(mode='json')
            if remote.get('input_file_id') != state['input_file_id']:
                raise ValueError('Remote input file identity mismatch')
            changed |= remote.get('status') != old.get('status')
            state.update(status=remote['status'], remote=remote, last_poll=now())
            write_json(path, state)
            append_jsonl(target / 'events.jsonl', {'at': now(), 'part': part['name'], 'remote': remote})
            print(f'ROUND {plan["round"]}/2 {part["name"]}: {remote["status"]}; '
                  f'{remote.get("request_counts")}', flush=True)
            if remote['status'] in TERMINAL:
                terminal += 1
                for kind in ('output', 'error'):
                    fid = remote.get(f'{kind}_file_id')
                    if fid:
                        changed |= download_result(target, part, kind, fid, client, state)
        if changed or terminal == len(plan['parts']):
            on_change()
        if terminal == len(plan['parts']) or not wait_all:
            return terminal == len(plan['parts'])
        sleep_checked(poll_seconds, check_stop)


def run(out, plan, check_stop, *, wait_all=False, poll_seconds=60, client=None,
        retry_submissions=(), adopts=None):
    from dataset.forbidden_repair_batch_report import report
    if poll_seconds < 10:
        raise ValueError('Use --poll-seconds >= 10')
    for name in (*retry_submissions, *(adopts or {})):
        if '/' not in name or name.split('/')[0] not in ('round-01', 'round-02'):
            raise ValueError('Use round-01/part-0001 for retry/adopt options')
    try:
        report(out, plan)
        for number in (1, 2):
            check_stop()
            states, summaries, complete = current_view(out, plan)
            if complete:
                break
            target = round_path(out, number)
            rp = prepare_round(out, plan, number, states)
            if not collect_round(target, rp)[2]:
                client = client or make_client(read_json(out / 'setup/config.json'))
                prefix = f'round-{number:02d}/'
                done = run_round(target, rp, check_stop, wait_all=wait_all, poll_seconds=poll_seconds,
                                 client=client, on_change=lambda: report(out, plan),
                                 retry_submissions=[p[len(prefix):] for p in retry_submissions if p.startswith(prefix)],
                                 adopts={p[len(prefix):]: v for p, v in (adopts or {}).items() if p.startswith(prefix)})
                if not done:
                    return False
        return current_view(out, plan)[2]
    finally:
        report(out, plan)
