"""Frozen inputs, strict output checks and descriptive agreement reports. CPU only."""
from __future__ import annotations

from collections import Counter
import csv
import html
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import uuid

from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from dataset.action_annotation_validation import (LEGACY, SEGMENTS, RELAXED, FORBIDDEN,
                                                 repair_guard, validate_annotation, validation_rules)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / 'dataset/prompts/actions15-qwen37-v2'
CONFIG = ROOT / 'dataset/configs/qwen37_actions.json'
GOLD = ROOT / 'dataset/math-cot-20k/calibration/actions15-250-v1/gold.jsonl'
FEWSHOT_ROWS = {20144, 13140, 13883}
FEWSHOT_QIDS = {
    '04a1b36b02ed8f257a407a24f5e2468581ff45ebab30cb78a97a6143c39cc595',
    '8c7d71b0057fecdfae5ff47c4be2361910750235b9f113733b270ce69b8a61f3',
    '9483b0dfa5187878c9e9f45accf1f13f3ac4d919b0ff88dfd9d6878fd0d3a30e',
}
LIMITATION = ('Agreement with the existing mapped 250-reference annotations, not independently '
              'verified accuracy. Reference definitions and granularity predate this prompt. '
              'Descriptions need semantic human review; no text-boundary accuracy is measured.')


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def labels_from_prompt(text):
    labels = re.findall(r'^\d+\. ([^\n:]+):', text, re.M)
    if len(labels) != 15 or len(set(labels)) != 15:
        raise ValueError('Expected exactly fifteen unique action definitions in the frozen prompt')
    return labels


def check_config(c, *, require_thinking=True):
    if type(c['enable_thinking']) is not bool:
        raise ValueError('enable_thinking must be a boolean')
    if require_thinking and c['enable_thinking'] is not True:
        raise ValueError('This experiment requires thinking mode')
    if not c['base_url'].startswith('https://') or '@' in c['base_url'] or '?' in c['base_url']:
        raise ValueError('Use an HTTPS base URL without credentials or query parameters')
    if c['batch_endpoint'] != '/v1/chat/completions':
        raise ValueError('Only file Batch chat completions are supported')
    if any('key' in k.lower() and k != 'api_key_env' for k in c):
        raise ValueError('Do not put API keys into the config; use the named environment variable')
    for name, ceiling in [('batch_max_requests', 50000), ('batch_max_bytes', 500000000),
                          ('batch_max_line_bytes', 6000000)]:
        if not 0 < c[name] <= ceiling:
            raise ValueError(f'Invalid {name}')
    if type(c['max_tokens']) is not int or c['max_tokens'] <= 0:
        raise ValueError('max_tokens must be a positive integer')
    if c['enable_thinking'] and not 0 < c['thinking_budget'] <= c['max_tokens']:
        raise ValueError('Use positive thinking_budget <= max_tokens')
    rounds = c.get('description_repair_max_rounds', 0)
    if type(rounds) is not int or not 0 <= rounds <= 5:
        raise ValueError('description_repair_max_rounds must be an integer from 0 to 5')


def normalize_rows(rows):
    result, seen = [], set()
    for r in rows:
        qid = r.get('question_id')
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f'Missing or duplicate question_id: {qid}')
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ('question', 'response')):
            raise ValueError(f'{qid}: expected full question and response strings, not generated attempts')
        seen.add(qid)
        result.append({'custom_id': 'action-' + digest(qid)[:32], 'question_id': qid,
                       'sample_id': r.get('sample_id', r.get('id')), 'row_index': r.get('row_index'),
                       'question': r['question'], 'response': r['response'],
                       'response_sha256': digest(r['response'].encode()),
                       'fewshot_overlap': qid in FEWSHOT_QIDS or r.get('row_index') in FEWSHOT_ROWS})
    if len({r['custom_id'] for r in result}) != len(result):
        raise ValueError('custom_id collision')
    return result


def request_body(row, system, template, config):
    # No gold labels, reference annotation, or grading metadata enters the messages.
    if 'repair_source' in row:
        from dataset.action_annotation_repair import repair_request_body
        return repair_request_body(row, config)
    user = template.format(question=row['question'], response=row['response'])
    return {k: config[k] for k in ('model', 'enable_thinking', 'thinking_budget',
                                  'max_tokens', 'temperature', 'top_p')} | {
        'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}


def split_requests(folder, rows, system, template, config):
    folder.mkdir(parents=True)
    parts, stream, size, ids = [], None, 0, []
    try:
        for row in rows:
            request = {'custom_id': row['custom_id'], 'method': 'POST', 'url': config['batch_endpoint'],
                       'body': request_body(row, system, template, config)}
            line = (json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
            if len(line) > min(config['batch_max_line_bytes'], config['batch_max_bytes']):
                raise ValueError(f'{row["question_id"]}: input exceeds byte limit; no silent truncation')
            if stream is not None and (len(ids) >= config['batch_max_requests'] or size + len(line) > config['batch_max_bytes']):
                stream.close()
                parts.append({'name': name, 'file': f'requests/{name}.jsonl', 'count': len(ids), 'bytes': size, 'ids': ids})
                stream = None
            if stream is None:
                name = f'part-{len(parts)+1:04d}'
                stream = (folder / f'{name}.jsonl').open('wb')
                size, ids = 0, []
            stream.write(line)
            size += len(line)
            ids.append(row['custom_id'])
        if stream is not None:
            stream.close()
            parts.append({'name': name, 'file': f'requests/{name}.jsonl', 'count': len(ids), 'bytes': size, 'ids': ids})
    finally:
        if stream is not None:
            stream.close()
    return parts


def prepare(out, source, mode, count=30, seed=42, config_path=CONFIG, prompt_dir=PROMPTS,
            expected=250, parent=None, selected_ids=None, repair_sources=None, parent_job_id=None,
            annotation_schema=None):
    out, source, prompt_dir = Path(out), Path(source), Path(prompt_dir)
    config = read_json(config_path)
    check_config(config)
    request = {'mode': mode, 'source_sha256': file_hash(source), 'count': count, 'seed': seed,
               'config_sha256': file_hash(config_path), 'system_sha256': file_hash(prompt_dir / 'system_prompt.txt'),
               'user_sha256': file_hash(prompt_dir / 'user_prompt.txt'), 'expected': expected,
               'parent': str(parent) if parent else None,
               'selected_ids': sorted(selected_ids) if selected_ids is not None else None}
    if repair_sources is not None:
        request.update(repair_sources_sha256=digest(repair_sources), parent_job_id=parent_job_id)
    if annotation_schema is not None:
        if annotation_schema not in FORBIDDEN:
            raise ValueError(f'Unknown annotation schema: {annotation_schema}')
        request['annotation_schema'] = annotation_schema
    if (out / 'setup/manifest.json').exists():
        plan = load_job(out)
        if plan['request'] != request:
            raise ValueError('Existing job has different inputs/config; choose a new --out')
        return plan
    if (out / 'setup').exists():
        raise ValueError('Incomplete setup exists; retain it and choose a new --out')
    original = list(iter_jsonl(source))
    if len(original) != expected:
        raise ValueError(f'Expected {expected} source rows, got {len(original)}')
    rows = normalize_rows(original)
    if mode == 'pilot':
        eligible = sorted((r for r in rows if not r['fewshot_overlap']), key=lambda r: r['question_id'])
        if not 0 < count <= len(eligible):
            raise ValueError('Invalid pilot size')
        rows = random.Random(seed).sample(eligible, count)
    elif selected_ids is not None:
        if not set(selected_ids) <= {r['custom_id'] for r in rows}:
            raise ValueError('Retry IDs are not present in frozen samples')
        rows = [r for r in rows if r['custom_id'] in selected_ids]
    if not rows:
        raise ValueError('No requests to prepare')
    system = (prompt_dir / 'system_prompt.txt').read_bytes().decode('utf-8-sig')
    template = (prompt_dir / 'user_prompt.txt').read_bytes().decode('utf-8-sig')
    labels = labels_from_prompt(system)
    schema = annotation_schema or (SEGMENTS if 'ANNOTATION WORKFLOW' in system and 'segments' in system else LEGACY)
    if repair_sources is not None:
        if set(repair_sources) != {r['custom_id'] for r in rows}:
            raise ValueError('Repair sources must match selected rows exactly')
        for row in rows:
            row['repair_source'] = repair_sources[row['custom_id']]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.setup-', dir=out) as tmp:
        stage = Path(tmp)
        for name in ('system_prompt.txt', 'user_prompt.txt'):
            shutil.copyfile(prompt_dir / name, stage / name)
        write_json(stage / 'config.json', config)
        write_jsonl(stage / 'samples.jsonl', rows)
        if mode == 'pilot':
            chosen = {r['question_id'] for r in rows}
            write_jsonl(stage / 'gold.jsonl', (r for r in original if r['question_id'] in chosen))
        parts = split_requests(stage / 'requests', rows, system, template, config)
        for rel in ('dataset/annotate_actions.py', 'dataset/action_annotation.py', 'dataset/action_annotation_api.py',
                    'dataset/action_annotation_validation.py', 'dataset/action_annotation_repair.py',
                    'dataset/action_annotation_revalidate.py',
                    'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py'):
            target = stage / 'code' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        plan = {'protocol': 'qwen-actions15-v1', 'created_at': now(), 'job_id': uuid.uuid4().hex,
                'request': request, 'source_path': str(source.resolve()), 'mode': mode, 'questions': len(rows),
                'labels': labels, 'parts': parts, 'git_commit': git.stdout.strip() or None,
                'annotation_schema': schema,
                'task': 'description_repair' if repair_sources is not None else 'annotation',
                'description_repair_max_rounds': (config.get('description_repair_max_rounds', 0)
                                                 if mode == 'batch' and schema in (SEGMENTS, RELAXED)
                                                 and repair_sources is None else 0),
                'fewshot_excluded_rows': sorted(FEWSHOT_ROWS) if mode == 'pilot' else [],
                'fewshot_overlap': sum(r['fewshot_overlap'] for r in rows),
                'reference_limitations': LIMITATION if mode == 'pilot' else None,
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', plan)
        stage.rename(out / 'setup')
    return plan


def load_job(job):
    job = Path(job)
    plan = read_json(job / 'setup/manifest.json')
    if plan['protocol'] != 'qwen-actions15-v1':
        raise ValueError('Unsupported job protocol')
    for name, sha in plan['files'].items():
        if file_hash(job / 'setup' / name) != sha:
            raise ValueError(f'Frozen file changed: {name}; do not mix requests or overwrite inputs')
    return plan


def validate_content(content, labels, reference=None, schema=LEGACY):
    result = validate_annotation(content, labels, reference, schema)
    return (result['annotation'], result['structure_errors'] +
            [e['message'] for e in result['description_errors']], result['validation_warnings'])


def sequence_metrics(gold, pred):
    # Levenshtein alignment is diagnostic; no source-text boundaries exist in this gold set.
    n, m = len(gold), len(pred)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(gold[i-1] != pred[j-1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1]+(gold[i-1] != pred[j-1]):
            pairs.append((gold[i-1], pred[j-1])); i -= 1; j -= 1
        elif i and dp[i][j] == dp[i-1][j]+1:
            pairs.append((gold[i-1], '<missing>')); i -= 1
        else:
            pairs.append(('<extra>', pred[j-1])); j -= 1
    return {'exact_sequence': gold == pred, 'step_count_match': n == m,
            'edit_distance': dp[n][m], 'normalized_similarity': 1-dp[n][m]/max(n, m, 1),
            'aligned_pairs': list(reversed(pairs))}


def response_record(raw, labels, reference=None, schema=LEGACY, repair_source=None):
    response = raw.get('response') or {}
    body = response.get('body') or {}
    choices = body.get('choices') or []
    choice = choices[0] if choices else {}
    message = choice.get('message') or {}
    content = message.get('content')
    checks = validate_annotation(content, labels, reference, schema)
    obj, structural = checks['annotation'], checks['structure_errors']
    if raw.get('error') or response.get('status_code') != 200:
        structural.insert(0, 'API request failed')
    if choice.get('finish_reason') != 'stop':
        structural.append(f'Incomplete/unexpected finish_reason: {choice.get("finish_reason")}')
    guard_errors = repair_guard(repair_source['annotation'], obj,
                               {e['step_id'] for e in repair_source['description_errors']}) if repair_source else []
    structural.extend(guard_errors)
    errors = structural + [e['message'] for e in checks['description_errors']]
    return {**checks, 'validation_errors': errors, 'repair_guard_errors': guard_errors,
            'automated_valid': not errors, 'resolved': not errors and obj['status'] == 'ok',
            'structurally_valid': not structural,
            'description_repair_eligible': (not structural and obj['status'] == 'ok' and bool(checks['description_errors'])),
            'content': content, 'reasoning_content': message.get('reasoning_content'),
            'finish_reason': choice.get('finish_reason'), 'usage': body.get('usage'),
            'returned_model': body.get('model'), 'provider_error': raw.get('error') or body.get('error')}


def collected(job, plan):
    job = Path(job)
    rows = list(iter_jsonl(job / 'setup/samples.jsonl'))
    row_map = {r['custom_id']: r for r in rows}
    expected = {r['custom_id'] for r in rows}
    found = {}
    imported = plan.get('task') == 'revalidation'
    paths = ([job / 'setup/imported_results.jsonl'] if imported else
             sorted((job / 'raw').glob('*.json')) if plan['mode'] == 'pilot' else
             sorted((job / 'downloads').glob('*/*.jsonl')))
    for path in paths:
        if plan['mode'] == 'batch' and not imported:
            state = job / 'batch_state' / f'{path.parent.name}.json'
            info = read_json(state).get('downloads', {}).get(path.stem) if state.exists() else None
            if info and file_hash(path) != info['sha256']:
                raise ValueError(f'Saved result file changed: {path}')
        records = [read_json(path)] if plan['mode'] == 'pilot' and not imported else iter_jsonl(path)
        for raw in records:
            cid = raw.get('custom_id')
            if cid not in expected or cid in found:
                raise ValueError(f'Duplicate/unexpected returned custom_id: {cid} in {path}')
            found[cid] = {'custom_id': cid, 'raw_file': str(path.relative_to(job)),
                          **response_record(raw, plan['labels'], row_map[cid]['response'],
                                            plan.get('annotation_schema', LEGACY), row_map[cid].get('repair_source'))}
    return rows, found


def results_with_retries(job, plan, retry_jobs=None):
    job = Path(job)
    rows, results = collected(job, plan)
    initial_results = dict(results)
    sources_path = job / 'report/retry_sources.json'
    if retry_jobs is None:
        retry_jobs = read_json(sources_path) if sources_path.exists() else []
    known_parents = {str(job.resolve())}
    row_map = {r['custom_id']: r for r in rows}
    for retry in retry_jobs:
        retry = Path(retry).resolve()
        other = load_job(retry)
        if other['request']['parent'] not in known_parents:
            raise ValueError('Retry report must descend from this job, in parent-first order')
        if read_json(retry / 'setup/config.json') != read_json(job / 'setup/config.json'):
            raise ValueError('Retry uses a different model configuration')
        for name in ('system_prompt.txt', 'user_prompt.txt'):
            if file_hash(retry / 'setup' / name) != file_hash(job / 'setup' / name):
                raise ValueError('Retry uses a different prompt')
        retry_rows, retry_results = collected(retry, other)
        from dataset.action_annotation_repair import overlay_repairs
        retry_results, _ = overlay_repairs(retry, other, retry_rows, retry_results)
        for r in retry_rows:
            base = row_map.get(r['custom_id'])
            if not base or any(base[k] != r[k] for k in ('question_id', 'question', 'response')):
                raise ValueError('Retry input differs from the original question/response')
        for cid, r in retry_results.items():
            if cid not in results or r['resolved'] or not results[cid]['resolved']:
                results[cid] = {**r, 'raw_file': str(retry / r['raw_file']), 'source_job': str(retry)}
        known_parents.add(str(retry))
    return rows, initial_results, results, retry_jobs


def report(job, retry_jobs=None):
    job = Path(job)
    plan = load_job(job)
    rows, initial_results, results, retry_jobs = results_with_retries(job, plan, retry_jobs)
    sources_path = job / "report/retry_sources.json"
    from dataset.action_annotation_repair import overlay_repairs
    results, repair_histories = overlay_repairs(job, plan, rows, results)
    gold_path = job / 'setup/gold.jsonl'
    gold = {r['question_id']: r for r in iter_jsonl(gold_path)} if gold_path.exists() else {}
    counts = Counter()
    confusion = Counter()
    predictions, annotations, review, table = [], [], [], []
    description_failures, repair_outcomes = [], []
    token_usage = Counter()
    folder = job / 'report'
    folder.mkdir(exist_ok=True)
    write_json(sources_path, [str(Path(p).resolve()) for p in retry_jobs])
    esc = lambda s: html.escape(str(s))
    def block(title, value):
        if not isinstance(value, str): value = json.dumps(value, ensure_ascii=False, indent=2)
        return f'<details><summary>{esc(title)}</summary><pre>{esc(value)}</pre></details>'
    def page(title, body):
        return ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+esc(title)+
                '</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:15px}'
                'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}'
                'pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;padding:10px}'
                '</style><h1>'+esc(title)+'</h1>'+body+'</html>')
    for row in rows:
        cid, qid = row['custom_id'], row['question_id']
        r = results.get(cid)
        first = initial_results.get(cid)
        history = repair_histories.get(cid, [])
        if first and first['description_errors']:
            description_failures.append({**row, 'annotation': first['annotation'],
                                         'description_errors': first['description_errors'],
                                         'structure_errors': first['structure_errors'],
                                         'repair_eligible': first['description_repair_eligible'],
                                         'raw_file': first['raw_file']})
        if (first and first['description_errors']) or history:
            repair_outcomes.append({'custom_id': cid, 'question_id': qid, 'row_index': row['row_index'],
                                    'initial_description_errors': first['description_errors'] if first else [],
                                    'attempts': len(history),
                                    'repaired': bool(r and r['resolved'] and any(h['resolved'] for h in history)),
                                    'final_errors': r['validation_errors'] if r else ['No returned result'],
                                    'history': history})
        metric = None
        state = 'pending'
        if r:
            counts['received'] += 1
            counts['automated_valid'] += r['automated_valid']
            counts['resolved'] += r['resolved']
            counts['unresolved'] += r['automated_valid'] and not r['resolved']
            counts['invalid'] += not r['automated_valid']
            state = 'ok' if r['resolved'] else 'unresolved' if r['automated_valid'] else 'invalid'
            if qid in gold and r['resolved']:
                metric = sequence_metrics([s['action'] for s in gold[qid]['steps']],
                                          [s['action'] for s in r['annotation']['steps']])
                counts['compared'] += 1
                counts['exact_sequences'] += metric['exact_sequence']
                counts['step_count_matches'] += metric['step_count_match']
                counts['similarity_sum'] += metric['normalized_similarity']
                confusion.update(map(tuple, metric['aligned_pairs']))
            predictions.append({**row, **r, 'comparison': metric,
                                'initial_annotation': first['annotation'] if first else None,
                                'initial_validation_errors': first['validation_errors'] if first else [],
                                'initial_raw_file': first['raw_file'] if first else None,
                                'repair_history': history})
            if r['resolved']:
                annotations.append({**row, **r['annotation'], 'returned_model': r['returned_model'], 'raw_file': r['raw_file']})
            if isinstance(r.get('usage'), dict):
                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    if isinstance(r['usage'].get(key), (int, float)): token_usage[key] += r['usage'][key]
        if not r or not r['resolved'] or r['validation_warnings']:
            review.append({'custom_id': cid, 'question_id': qid, 'row_index': row['row_index'], 'status': state,
                           'errors': r['validation_errors'] if r else ['No returned result'],
                           'warnings': r['validation_warnings'] if r else []})
        exact = str(metric['exact_sequence']) if metric else '—'
        sim = f'{metric["normalized_similarity"]:.1%}' if metric else '—'
        table.append(f'<tr><td><a href="samples/{cid}.html">{esc(row["row_index"])}</a></td><td>{state}</td>'
                     f'<td>{exact}</td><td>{sim}</td><td>{esc(row["question"][:130])}</td></tr>')
        body = f'<p>question_id: {esc(qid)}; status: {state}</p>' + block('Question', row['question'])
        if qid in gold: body += block('Existing reference steps (old mapping)', gold[qid]['steps'])
        body += block('First-pass annotation and automatic checks', first or {})
        if history: body += block('Description repair attempts (including rejected changes)', history)
        body += block('Selected annotation and automatic checks', r or {})
        if metric: body += block('Action sequence comparison', metric)
        body += block('Full reference solution', row['response'])
        atomic_text(folder / 'samples' / f'{cid}.html', page(f'Row {row["row_index"]}', body))
    total, received = len(rows), counts['received']
    repair_summary = {
        'enabled': bool(plan.get('description_repair_max_rounds', 0)),
        'max_rounds': plan.get('description_repair_max_rounds', 0),
        'initial_received': len(initial_results),
        'initial_missing': total-len(initial_results),
        'initial_invalid': sum(not r['automated_valid'] for r in initial_results.values()),
        'initial_description_failed': len(description_failures),
        'initial_description_only_failed': sum(r['description_repair_eligible'] for r in initial_results.values()),
        'initial_structural_or_api_failed': sum(not r['structurally_valid'] for r in initial_results.values()),
        'attempted_questions': len(repair_histories),
        'repaired_questions': sum(o['repaired'] for o in repair_outcomes),
        'remaining_description_only_failed': sum(r['description_repair_eligible'] for r in results.values()),
        'remaining_description_failed': sum(bool(r['description_errors']) for r in results.values()),
        'rejected_structure_changes': sum(bool(h['result']['repair_guard_errors'])
                                          for hist in repair_histories.values() for h in hist),
    }
    summary = {'updated_at': now(), 'mode': plan['mode'], 'questions': total, 'received': received,
               'pending': total-received, 'automated_valid': counts['automated_valid'],
               'resolved': counts['resolved'], 'unresolved': counts['unresolved'], 'invalid': counts['invalid'],
               'automated_valid_rate_received': counts['automated_valid']/received if received else None,
               'usage_returned_by_provider': dict(token_usage), 'fewshot_overlap': plan['fewshot_overlap'],
               'retry_jobs': [str(p) for p in retry_jobs],
               'description_repair': repair_summary,
               'usage_scope': 'Selected results only; raw attempts retain additional retry usage. Not a billing total.',
                'validation_rules': validation_rules(plan.get('annotation_schema', LEGACY)),
                'validation_limitations': ('Start quotes and segments are not validated. ' if plan.get('annotation_schema') == RELAXED
                                          else 'Verbatim anchor order is checked for segments-v2. ') +
                                         'Schema, description word count, punctuation and known banned terms are checked. '
                                        'Boundary completeness, verb form, semantic fidelity and complete de-lexicalization require human review.'}
    if 'revalidation' in plan:
        summary['revalidation'] = plan['revalidation']
        # Immutable comparison of the imported text under old and new rules, before new repairs.
        shutil.copyfile(job / 'setup/revalidation_comparison.jsonl', folder / 'revalidation_comparison.jsonl')
    if gold:
        summary['agreement'] = {'reference_limitations': LIMITATION, 'compared_resolved': counts['compared'],
                                'exact_sequences': counts['exact_sequences'],
                                'exact_rate_received': counts['exact_sequences']/received if received else None,
                                'exact_rate_resolved': counts['exact_sequences']/counts['compared'] if counts['compared'] else None,
                                'step_count_matches': counts['step_count_matches'],
                                'mean_normalized_edit_similarity_resolved': counts['similarity_sum']/counts['compared'] if counts['compared'] else None}
    write_json(folder / 'summary.json', summary)
    write_jsonl(folder / 'predictions.jsonl', predictions)
    write_jsonl(folder / 'annotations.jsonl', annotations)
    write_jsonl(folder / 'needs_review.jsonl', review)
    write_jsonl(folder / 'description_failures_initial.jsonl', description_failures)
    write_jsonl(folder / 'description_repair_outcomes.jsonl', repair_outcomes)
    csv_out = io.StringIO(newline='')
    writer = csv.writer(csv_out)
    writer.writerow(['reference_action', 'predicted_action', 'aligned_count'])
    writer.writerows((a, b, n) for (a, b), n in sorted(confusion.items()))
    atomic_text(folder / 'alignment_confusion.csv', csv_out.getvalue())
    intro = '<p>每题链接包含原题、完整参考解答、模型输出和检查结果。动作一致率不等同于人工确认的正确率。</p>'
    if 'revalidation' in plan:
        rv = plan['revalidation']
        intro += ('<p>复用已有标注，未重新标注原解答。旧规则 invalid：<b>'+str(rv['old_invalid'])+
                  '</b>；相同文本按新规则重验、修复前 invalid：<b>'+str(rv['new_invalid'])+
                  '</b>；仅放宽规则后转为 valid：<b>'+str(rv['became_valid'])+
                  '</b>。下方“首次”指按新规则重验后的起点；修复成功单独统计。</p>')
    intro += ('<p>首次自动校验失败：<b>'+str(repair_summary['initial_invalid'])+
              '</b>；其中描述规范失败：<b>'+str(repair_summary['initial_description_failed'])+
              '</b>（仅描述失败、可自动修复：'+str(repair_summary['initial_description_only_failed'])+
              '）。描述修复成功：<b>'+str(repair_summary['repaired_questions'])+
              '</b>；当前仍有描述规范错误：<b>'+str(repair_summary['remaining_description_failed'])+
              '</b>。未返回、结构/API 错误和 unresolved 单独统计；修复通过不代表语义经人工确认。</p>')
    if gold: intro += '<p>'+esc(LIMITATION)+'</p>'
    body = intro + '<pre>'+esc(json.dumps(summary, ensure_ascii=False, indent=2))+'</pre>'
    body += '<table><tr><th>Row</th><th>Status</th><th>Exact action sequence</th><th>Edit similarity</th><th>Question</th></tr>' + ''.join(table) + '</table>'
    atomic_text(folder / 'report.html', page('Qwen action annotation report', body))
    print(f'REPORT {received}/{total}; resolved={counts["resolved"]}; invalid={counts["invalid"]}; {folder / "report.html"}', flush=True)
    return summary
