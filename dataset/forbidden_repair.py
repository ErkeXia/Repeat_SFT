"""Frozen, offline selection and strict steps-only repair validation for a small pilot."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from dataset.action_annotation import (CONFIG, PROMPTS, ROOT, atomic_text, check_config,
                                       labels_from_prompt)
from dataset.action_annotation_validation import RELAXED, repair_guard, validate_annotation, validation_rules
from dataset.partition_action_annotations import recheck
from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl

PROTOCOL = 'actions15-forbidden-repair-pilot-v1'
PROMPT = ROOT / 'dataset/prompts/actions15-delex-repair-v1/system_prompt.txt'
CODE_FILES = ('dataset/repair_forbidden_pilot.py', 'dataset/forbidden_repair.py',
              'dataset/forbidden_repair_report.py', 'dataset/action_annotation.py',
              'dataset/action_annotation_api.py', 'dataset/action_annotation_repair.py',
              'dataset/action_annotation_validation.py', 'dataset/partition_action_annotations.py',
              'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def source_info(source):
    """Accept either the completed parent report or the offline allow-the-problem export."""
    if (source / 'manifest.json').exists():
        manifest = read_json(source / 'manifest.json')
        if manifest.get('protocol') != 'actions15-partition-v1':
            raise ValueError('Expected the allow-the-problem partition export')
        for name in ('remaining.jsonl', 'summary.json'):
            if file_hash(source / name) != manifest['files'].get(name):
                raise ValueError(f'Source partition file changed: {name}')
        rules = manifest['request']['validation_rules']
        if rules != validation_rules(RELAXED, allow_problem=True):
            raise ValueError('Source partition uses different validation rules')
        labels = labels_from_prompt((PROMPTS / 'system_prompt.txt').read_text(encoding='utf-8-sig'))
        summary = read_json(source / 'summary.json')
        return {'kind': 'partition', 'file': 'remaining.jsonl', 'labels': labels,
                'expected_count': summary['remaining_total'], 'expected_rows': None,
                'hashes': {name: file_hash(source / name) for name in
                           ('manifest.json', 'summary.json', 'remaining.jsonl')}}
    plan = read_json(source / 'setup/manifest.json')
    if plan.get('task') == 'description_repair' or plan.get('annotation_schema') != RELAXED:
        raise ValueError('Use the completed relaxed-v3 parent run, not a repair round or the old strict run')
    names = ('setup/manifest.json', 'setup/samples.jsonl', 'report/predictions.jsonl')
    hashes = {name: file_hash(source / name) for name in names}
    expected = {}
    for row in iter_jsonl(source / 'setup/samples.jsonl'):
        cid = row['custom_id']
        if cid in expected:
            raise ValueError(f'Duplicate source sample: {cid}')
        expected[cid] = [row['question_id'], digest(row['question'].encode()), digest(row['response'].encode())]
    if len(expected) != plan['questions']:
        raise ValueError('Parent sample count differs from its manifest')
    return {'kind': 'parent', 'file': 'report/predictions.jsonl', 'labels': plan['labels'],
            'expected_count': plan['questions'], 'expected_rows': expected, 'hashes': hashes}


def request_body(row, prompt, config):
    errors = row['description_errors']
    if not errors or {e['code'] for e in errors} != {'forbidden_terms'}:
        raise ValueError('Only forbidden-term-only rows may enter this pilot')
    payload = {'steps': row['annotation']['steps'], 'validation_errors': errors}
    user = ('Repair only the desc fields identified by validation_errors. Return all steps in the '
            'original order in the required steps-only JSON object. All other values must remain unchanged.\n\n'
            + json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    body = {key: config[key] for key in ('model', 'enable_thinking', 'max_tokens', 'temperature', 'top_p')}
    if config['enable_thinking']:
        body['thinking_budget'] = config['thinking_budget']
    body['messages'] = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': user}]
    return body


def load_job(out):
    out = Path(out)
    plan = read_json(out / 'setup/manifest.json')
    if plan.get('protocol') != PROTOCOL:
        raise ValueError('Not a forbidden-term repair pilot')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen pilot input changed: {name}; existing results were not overwritten')
    return plan


def prepare(out, source, *, count=30, seed=42, thinking=True, config_path=CONFIG,
            thinking_budget=None, max_tokens=None, prompt_path=PROMPT):
    out, source = Path(out).resolve(), Path(source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a new, separate --out; do not put the pilot inside the source run')
    if type(count) is not int or not 1 <= count <= 30:
        raise ValueError('This pilot samples 1..30 questions; it never repairs the whole pool automatically')
    config = read_json(config_path)
    config['enable_thinking'] = thinking
    if thinking_budget is not None:
        config['thinking_budget'] = thinking_budget
    if max_tokens is not None:
        config['max_tokens'] = max_tokens
    check_config(config, require_thinking=False)
    if not thinking:
        config.pop('thinking_budget', None)  # Do not send an ignored budget in off mode.
    prompt = Path(prompt_path).read_text(encoding='utf-8-sig')
    info = source_info(source)
    request = {'source': str(source), 'source_kind': info['kind'], 'source_sha256': info['hashes'],
               'count': count, 'seed': seed, 'config_sha256': digest(config), 'prompt_sha256': digest(prompt),
               'code_sha256': {name: file_hash(ROOT / name) for name in CODE_FILES}}
    if (out / 'setup/manifest.json').exists():
        plan = load_job(out)
        if plan['request'] != request:
            raise ValueError('Existing pilot has different inputs, prompt, code, or thinking/config; use a new --out')
        return plan
    if (out / 'setup').exists() or (out / 'raw').exists():
        raise ValueError('Incomplete/unknown pilot directory; retain it and use a new --out')
    labels = info['labels']
    if not isinstance(labels, list) or len(set(labels)) != 15:
        raise ValueError('Expected fifteen unique action labels')
    pool, seen, question_ids, counts = [], set(), set(), Counter()
    for row in iter_jsonl(source / info['file']):
        cid, qid = row['custom_id'], row['question_id']
        if cid in seen or qid in question_ids or not isinstance(qid, str) or not qid:
            raise ValueError(f'Duplicate or invalid source identity: {cid}')
        seen.add(cid)
        question_ids.add(qid)
        if info['expected_rows'] is not None:
            actual = [qid, digest(row['question'].encode()), digest(row['response'].encode())]
            if info['expected_rows'].get(cid) != actual:
                raise ValueError(f'Unexpected source question or changed reference text: {cid}')
        revised = recheck(row, labels)
        counts[revised['partition_group']] += 1
        if revised['partition_group'] == 'forbidden_only':
            pool.append(revised)
    if len(seen) != info['expected_count']:
        raise ValueError(f'Incomplete source report: {len(seen)}/{info["expected_count"]}; finish collection first')
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} forbidden-term-only questions are eligible, fewer than --count {count}')
    pool.sort(key=lambda r: r['question_id'])
    selected = random.Random(seed).sample(pool, count)
    samples = []
    for row in selected:
        samples.append({**row, 'source_custom_id': row['custom_id'],
                        'custom_id': 'delex-' + digest(row['question_id'])[:32]})
    requests = [{'custom_id': row['custom_id'], 'body': request_body(row, prompt, config)} for row in samples]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-delex-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'eligible_pool.jsonl', pool)
        write_jsonl(stage / 'samples.jsonl', samples)
        write_jsonl(stage / 'requests.jsonl', requests)
        write_json(stage / 'selected_ids.json', [{'question_id': r['question_id'], 'row_index': r.get('row_index'),
                   'custom_id': r['custom_id'], 'source_custom_id': r['source_custom_id']} for r in samples])
        write_json(stage / 'config.json', config)
        atomic_text(stage / 'system_prompt.txt', prompt)
        for name in CODE_FILES:
            dest = stage / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name, sha in info['hashes'].items():
            if file_hash(source / name) != sha:
                raise ValueError('Source report changed during selection; rerun after its writer has stopped')
        try:
            git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
            commit = git.stdout.strip() or None
        except OSError:
            commit = None
        plan = {'protocol': PROTOCOL, 'created_at': now(), 'request': request, 'labels': labels,
                'validation_rules': validation_rules(RELAXED, allow_problem=True),
                'source_questions_scanned': len(seen), 'source_group_counts': dict(counts),
                'eligible_questions': len(pool), 'selected_questions': count, 'git_commit': commit,
                'transport': 'streaming chat completions; one request per selected question; no automatic retry',
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        write_json(stage / 'manifest.json', plan)
        stage.rename(out / 'setup')
    print(f'SELECT forbidden_only={len(pool)}; selected={count}; seed={seed}; thinking={thinking}', flush=True)
    return plan


def strict_steps(content):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f'Duplicate JSON key: {key}')
            obj[key] = value
        return obj
    def invalid_constant(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')
    obj = json.loads(content, object_pairs_hook=unique, parse_constant=invalid_constant)
    if not isinstance(obj, dict) or set(obj) != {'steps'} or not isinstance(obj['steps'], list):
        raise ValueError('Expected exactly {"steps": [...]} with no extra top-level keys')
    return obj


def read_reply(raw, out):
    """Also recover partial reply text from chunks when a streaming request failed."""
    body = (raw.get('response') or {}).get('body') or {}
    choices = body.get('choices') or []
    choice = next((c for c in choices if c.get('index', 0) == 0), {})
    message = choice.get('message') or {}
    content, reasoning = message.get('content') or '', message.get('reasoning_content') or ''
    attempt = raw.get('attempt_directory')
    if raw.get('error') and attempt:
        path = (Path(out) / attempt / 'chunks.jsonl').resolve()
        if not path.is_relative_to(Path(out).resolve()):
            raise ValueError('Invalid attempt_directory outside pilot output')
        if path.exists():
            texts, thoughts = [], []
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    if not line.endswith('\n'):
                        break  # Preserve a torn final line on disk; do not fabricate a chunk.
                    chunk = json.loads(line)
                    for item in chunk.get('choices') or []:
                        if item.get('index', 0) != 0:
                            continue
                        delta = item.get('delta') or {}
                        texts.append(delta.get('content') or '')
                        thoughts.append(delta.get('reasoning_content') or '')
            content, reasoning = ''.join(texts), ''.join(thoughts)
    return {'content': content, 'reasoning_content': reasoning, 'finish_reason': choice.get('finish_reason'),
            'returned_model': body.get('model'), 'usage': body.get('usage'),
            'provider_error': raw.get('error') or body.get('error'),
            'http_status': (raw.get('response') or {}).get('status_code')}


def result_record(row, raw, labels, out):
    original = row['annotation']
    result = {'custom_id': row['custom_id'], 'question_id': row['question_id'],
              'source_custom_id': row['source_custom_id'], 'row_index': row.get('row_index'),
              'question': row['question'], 'response': row['response'], 'original_annotation': original,
              'original_content': row['content'],
              'original_description_errors': row['description_errors'],
              'flagged_step_ids': sorted({e['step_id'] for e in row['description_errors']}),
              'received': raw is not None, 'resolved': False, 'annotation': None, 'returned_steps_object': None,
              'structure_errors': [], 'description_errors': [], 'repair_guard_errors': [],
              'content': None, 'reasoning_content': None, 'finish_reason': None, 'usage': None,
              'raw_file': f'raw/{row["custom_id"]}.json' if raw is not None else None,
              'raw_response': raw}
    if raw is None:
        return result
    if raw.get('custom_id') != row['custom_id']:
        raise ValueError('Raw response custom_id differs from selected question')
    result.update(read_reply(raw, out))
    structural = result['structure_errors']
    if result['provider_error'] or result['http_status'] != 200:
        structural.append('API request failed')
    if result['finish_reason'] != 'stop':
        structural.append(f'Incomplete/unexpected finish_reason: {result["finish_reason"]}')
    try:
        obj = strict_steps(result['content'])
    except (TypeError, ValueError) as exc:
        structural.append(f'Invalid steps-only raw JSON: {exc}')
        return result
    candidate = {**deepcopy(original), 'steps': obj['steps']}
    result['returned_steps_object'] = obj
    result['annotation'] = candidate
    # A candidate is never installed into the source; the report retains rejected proposals too.
    result['repair_guard_errors'] = repair_guard(original, candidate, result['flagged_step_ids'])
    checks = validate_annotation(json.dumps(candidate, ensure_ascii=False), labels,
                                 row['response'], RELAXED, allow_problem=True)
    structural.extend(checks['structure_errors'])
    result['description_errors'] = checks['description_errors']
    result['resolved'] = not (structural or result['description_errors'] or result['repair_guard_errors'])
    return result
