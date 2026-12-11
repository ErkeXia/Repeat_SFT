"""Targeted description patches for the two remaining rows, with full merged exports."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.action_annotation import CONFIG, atomic_text, check_config
from dataset.action_annotation_api import make_client, pilot_one
from dataset.action_annotation_validation import FORBIDDEN, RELAXED, repair_guard, validate_annotation, validation_rules
from dataset.forbidden_repair import read_reply
from dataset.forbidden_repair_report import details, escaped, step_changes
from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

PROTOCOL = 'actions15-final-two-patch-v1'
PROMPT = ROOT / 'dataset/prompts/actions15-final-two-v1/system_prompt.txt'
TARGETS = {
    '7006bb7c0e63210536dc0b31a55d2efa5e2319cefaa14639bfdee7ec3973d252': {
        'row_index': 3437, 'errors': [(1, 'formula_or_number', ['1']), (2, 'formula_or_number', ['2'])],
        'guidance': 'Repair descriptions of steps one and two only. Determine whether each digit is a label, '
                    'a concrete value, or an essential structural count. Preserve distinct roles and dependencies '
                    'between these steps; do not mechanically remove the digit or spell out a concrete constant.'},
    '3ea10260899f84fcfbbb046e7ea6b834ded6ffc33439d039f9eb539cd3ea7e71': {
        'row_index': 17333, 'errors': [(1, 'forbidden_terms', ['algebraic']),
            (2, 'formula_or_number', ['2']), (2, 'forbidden_terms', ['modulo']),
            (3, 'formula_or_number', ['2']), (3, 'forbidden_terms', ['modulo']),
            (4, 'formula_or_number', ['1'])],
        'guidance': 'Repair steps one through four only. Preserve the symbolic operation in step one. In steps '
                    'two and three preserve each distinct role of the repeating-class or residual-state reasoning; '
                    'do not merge those descriptions. Preserve the role of the specific value or label in step four '
                    'without repeating its digit. Check the reference before choosing any contextual replacement.'},
}
CODE_FILES = ('dataset/repair_final_two_actions.py', 'dataset/action_annotation.py',
              'dataset/action_annotation_api.py', 'dataset/action_annotation_validation.py',
              'dataset/forbidden_repair.py', 'dataset/forbidden_repair_report.py',
              'dataset/partition_action_annotations.py', 'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')
IDENTITY = ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')


def load_plan(out):
    plan = read_json(out / 'setup/manifest.json')
    if plan.get('protocol') != PROTOCOL:
        raise ValueError('Use a separate directory for the final two targeted repairs')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen repair input changed: {name}')
    return plan


def signature(errors):
    return sorted((e['step_id'], e['code'], tuple(str(x).lower() for x in e.get('found', []))) for e in errors)


def source_rows(source, expected, check_stop):
    export = read_json(source / 'exports/manifest.json')
    parent = read_json(source / 'setup/manifest.json')
    if (export.get('protocol') != 'actions15-error-routed-valid-invalid-v1'
            or export.get('complete') is not True or export.get('pending_total') != 0):
        raise ValueError('Use the completed route_invalid_actions.py run, with no pending results')
    if (parent.get('protocol') != 'actions15-error-routing-v1' or export['parent_job_id'] != parent['job_id']
            or export['questions'] != expected or parent['total_questions'] != expected):
        raise ValueError('Source identity or total question count differs')
    labels = parent['labels']
    hashes = {name: file_hash(source / name) for name in ('exports/manifest.json', 'setup/manifest.json')}
    for name in ('valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl'):
        sha = file_hash(source / 'exports' / name)
        if sha != export['files'].get(name):
            raise ValueError(f'Source export changed: {name}')
        hashes[f'exports/{name}'] = sha
    identities = {}
    for name in ('previous_valid.jsonl', 'samples.jsonl'):
        sha = file_hash(source / 'setup' / name)
        if sha != parent['files'].get(name):
            raise ValueError(f'Source input changed: {name}')
        hashes[f'setup/{name}'] = sha
        for row in iter_jsonl(source / 'setup' / name):
            if row['custom_id'] in identities:
                raise ValueError('Duplicate source input ID')
            identities[row['custom_id']] = [row['question_id'], row.get('row_index'), digest(row['question']), digest(row['response'])]
    previous = list(iter_jsonl(source / 'exports/valid_annotations.jsonl'))
    invalid = list(iter_jsonl(source / 'exports/invalid_annotations.jsonl'))
    if (len(previous) != export['valid_total'] or len(invalid) != export['invalid_total'] or len(invalid) != 2
            or {r['question_id'] for r in invalid} != set(TARGETS)
            or any(iter_jsonl(source / 'exports/pending_annotations.jsonl'))):
        raise ValueError('Expected exactly the two reported invalid question IDs; no requests were submitted')
    seen, qids, selected = set(), set(), []
    for is_valid, rows in ((True, previous), (False, invalid)):
        for row in rows:
            check_stop()
            cid, qid = row['custom_id'], row['question_id']
            if (cid in seen or qid in qids or identities.get(cid) !=
                    [qid, row.get('row_index'), digest(row['question']), digest(row['response'])]):
                raise ValueError(f'Duplicate/mismatched source question or reference: {cid}')
            seen.add(cid)
            qids.add(qid)
            if not re.fullmatch(r'[A-Za-z0-9_-]+', cid):
                raise ValueError('custom_id must be safe for a local filename')
            content = row['content']
            checks = validate_annotation(content, labels, row['response'], RELAXED, allow_problem=True)
            obj = checks['annotation']
            if checks['structure_errors'] or not isinstance(obj, dict) or obj.get('status') != 'ok':
                raise ValueError(f'Expected a complete, structurally valid current annotation: {qid}')
            if is_valid:
                expected_obj = {k: row[k] for k in ('status', 'unresolved_reason', 'steps', 'segments') if k in row}
                if checks['description_errors'] or obj != expected_obj:
                    raise ValueError(f'Previously valid annotation no longer passes: {qid}')
            else:
                spec = TARGETS[qid]
                expected_errors = [{'step_id': i, 'code': code, 'found': found} for i, code, found in spec['errors']]
                reply = read_reply(row.get('raw_response') or {}, source)
                if (row.get('status') != 'invalid' or row.get('resolved') is not False
                        or row.get('route') != 'formula_reannotation' or row['row_index'] != spec['row_index']
                        or reply['provider_error'] or reply['http_status'] != 200 or reply['finish_reason'] != 'stop'
                        or reply['content'] != content or obj != row['annotation']
                        or signature(checks['description_errors']) != signature(expected_errors)):
                    raise ValueError(f'Current annotation/errors differ from the supplied two-case report: {qid}')
                selected.append({**{k: row.get(k) for k in IDENTITY}, 'source_custom_id': cid,
                                 'annotation': obj, 'content': content, 'description_errors': checks['description_errors'],
                                 'allowed_step_ids': sorted({e['step_id'] for e in checks['description_errors']}),
                                 'case_guidance': spec['guidance'], 'previous_invalid_record': row})
    if seen != set(identities) or len(seen) != expected:
        raise ValueError('Source exports do not cover all questions exactly once')
    selected.sort(key=lambda r: r['row_index'])
    return previous, selected, labels, export, hashes


def request_body(row, prompt, config):
    payload = {'question_id': row['question_id'], 'row_index': row['row_index'],
               'current_annotation': row['annotation'], 'allowed_step_ids': row['allowed_step_ids'],
               'validation_errors': row['description_errors'], 'case_guidance': row['case_guidance'],
               'reference_context': {'question': row['question'], 'reference_solution': row['response']},
               'forbidden_term_pattern': FORBIDDEN[RELAXED].pattern}
    body = {k: config[k] for k in ('model', 'enable_thinking', 'max_tokens', 'temperature', 'top_p')}
    if config['enable_thinking']:
        body['thinking_budget'] = config['thinking_budget']
    body['messages'] = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content':
        'Return the minimal description patch for this case. Use the supplied context only to preserve meaning.\n\n'
        + json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)}]
    return body


def prepare(out, source, *, expected_count=5000, thinking=True, config_path=CONFIG,
            thinking_budget=None, max_tokens=None, check_stop=lambda: None):
    out, source = Path(out).resolve(), Path(source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate --out; preserve the completed source run')
    config = read_json(config_path)
    config.update(enable_thinking=thinking, description_repair_max_rounds=1)
    if thinking_budget is not None:
        config['thinking_budget'] = thinking_budget
    if max_tokens is not None:
        config['max_tokens'] = max_tokens
    check_config(config, require_thinking=False)
    if not thinking:
        config.pop('thinking_budget', None)
    prompt = PROMPT.read_text(encoding='utf-8-sig')
    request = {'source': str(source), 'expected_count': expected_count, 'targets_sha256': digest(TARGETS),
               'config_sha256': digest(config), 'prompt_sha256': digest(prompt),
               'validation_rules': validation_rules(RELAXED, allow_problem=True),
               'code_sha256': {name: file_hash(ROOT / name) for name in CODE_FILES}}
    if (out / 'setup/manifest.json').exists():
        plan = load_plan(out)
        if plan['request'] != request:
            raise ValueError('Frozen source/config/prompt/code differs; use a new --out')
        return plan
    if (out / 'setup').exists() or (out / 'raw').exists() or (out / 'attempts').exists():
        raise ValueError('Unknown/incomplete output directory; retain evidence and choose another --out')
    previous, selected, labels, export, hashes = source_rows(source, expected_count, check_stop)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-two-', dir=out) as temp:
        setup = Path(temp) / 'setup'
        setup.mkdir()
        write_jsonl(setup / 'samples.jsonl', selected)
        write_jsonl(setup / 'previous_valid.jsonl', previous)
        write_json(setup / 'source_export_manifest.json', export)
        write_json(setup / 'config.json', config)
        atomic_text(setup / 'system_prompt.txt', prompt)
        requests = [{'custom_id': r['custom_id'], 'body': request_body(r, prompt, config)} for r in selected]
        write_jsonl(setup / 'requests.jsonl', requests)
        for name in CODE_FILES:
            dest = setup / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name, sha in hashes.items():
            if file_hash(source / name) != sha:
                raise ValueError('Source changed during preparation; wait for its writer to stop')
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = None
        plan = {'protocol': PROTOCOL, 'job_id': uuid.uuid4().hex, 'created_at': now(), 'request': request,
                'questions': 2, 'total_questions': expected_count, 'previous_valid': len(previous), 'labels': labels,
                'validation_rules': request['validation_rules'], 'source_sha256': hashes, 'git_commit': commit or None,
                'transport': 'Streaming chat completions; one attempt per question; no automatic paid retry',
                'files': {p.relative_to(setup).as_posix(): file_hash(p) for p in setup.rglob('*') if p.is_file()}}
        write_json(setup / 'manifest.json', plan)
        setup.rename(out / 'setup')
    print(f'PREPARED rows=3437,17333; previous_valid={len(previous)}; targeted_repair=2', flush=True)
    return plan


def apply_patch_object(content, original, allowed):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f'Duplicate JSON key: {key}')
            obj[key] = value
        return obj
    patch = json.loads(content, object_pairs_hook=unique,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'Invalid constant: {x}')))
    if not isinstance(patch, dict) or set(patch) != {'edits'} or not isinstance(patch['edits'], list):
        raise ValueError('Return exactly {"edits": [{"step_id": ..., "desc": ...}]}')
    edits = patch['edits']
    if any(not isinstance(e, dict) or set(e) != {'step_id', 'desc'} or type(e['step_id']) is not int
           or not isinstance(e['desc'], str) for e in edits):
        raise ValueError('Each edit must contain only an integer step_id and a string desc')
    if [e['step_id'] for e in edits] != allowed:
        raise ValueError('Return every allowed step_id exactly once, in the supplied order, with no extra IDs')
    candidate = deepcopy(original)
    for edit in edits:
        candidate['steps'][edit['step_id']-1]['desc'] = edit['desc']
    return candidate


def evaluate(row, raw, labels, out):
    result = {**{k: row.get(k) for k in IDENTITY}, 'received': raw is not None, 'resolved': False,
              'status': 'pending', 'annotation': None, 'content': None, 'reasoning_content': None,
              'original_annotation': row['annotation'], 'original_content': row['content'],
              'original_description_errors': row['description_errors'], 'flagged_step_ids': row['allowed_step_ids'],
              'description_errors': [], 'structure_errors': [], 'repair_guard_errors': [],
              'failure_details': [], 'invalid_reasons': [], 'raw_response': raw,
              'raw_file': f'raw/{row["custom_id"]}.json' if raw is not None else None}
    if raw is None:
        return result
    if raw.get('custom_id') != row['custom_id']:
        raise ValueError('Raw reply custom_id does not match the selected question')
    result.update(read_reply(raw, out))
    failures = result['failure_details']
    if result['provider_error'] or result['http_status'] != 200:
        failures.append({'code': 'api_error', 'message': f'API request failed: HTTP {result["http_status"]}; '
                         f'{json.dumps(result["provider_error"], ensure_ascii=False)}'})
    if result['finish_reason'] != 'stop':
        failures.append({'code': 'incomplete_response', 'message': f'Unexpected finish_reason: {result["finish_reason"]}'})
    try:
        candidate = apply_patch_object(result['content'], row['annotation'], row['allowed_step_ids'])
    except (ValueError, TypeError) as exc:
        result['structure_errors'].append(f'Invalid description patch: {exc}')
    else:
        result['annotation'] = candidate
        checks = validate_annotation(json.dumps(candidate, ensure_ascii=False), labels, row['response'], RELAXED, allow_problem=True)
        result['structure_errors'].extend(checks['structure_errors'])
        result['description_errors'] = checks['description_errors']
        result['repair_guard_errors'] = repair_guard(row['annotation'], candidate, row['allowed_step_ids'])
    failures.extend({'code': 'structure_error', 'message': e} for e in result['structure_errors'])
    failures.extend({'code': 'repair_guard', 'message': e} for e in result['repair_guard_errors'])
    failures.extend(result['description_errors'])
    result['resolved'] = not failures and result['annotation'] is not None
    result['status'] = 'valid' if result['resolved'] else 'invalid'
    result['invalid_reasons'] = [e['message'] for e in failures]
    return result


def report(out, plan=None):
    plan = plan or load_plan(out)
    samples = list(iter_jsonl(out / 'setup/samples.jsonl'))
    requests = {r['custom_id']: r for r in iter_jsonl(out / 'setup/requests.jsonl')}
    previous = [{**r, 'source_run': r.get('source_run', plan['request']['source'])}
                for r in iter_jsonl(out / 'setup/previous_valid.jsonl')]
    if len(samples) != 2 or len(requests) != 2 or set(requests) != {r['custom_id'] for r in samples}:
        raise ValueError('Expected one frozen request for each of the two questions')
    results, added, changes, cards = [], [], [], []
    for row in samples:
        path = out / 'raw' / f'{row["custom_id"]}.json'
        result = evaluate(row, read_json(path) if path.exists() else None, plan['labels'], out)
        result.update(previous_invalid_record=row['previous_invalid_record'],
                      previous_record_sha256=digest(row), previous_record_snapshot='setup/samples.jsonl',
                      source_run=str(out), repair_kind='final_two_desc_patch')
        results.append(result)
        if result['resolved']:
            added.append({**{k: row.get(k) for k in IDENTITY}, **result['annotation'],
                          'content': json.dumps(result['annotation'], ensure_ascii=False),
                          'acceptance_group': 'repaired_valid', 'repair_kind': 'final_two_desc_patch',
                          'source_run': str(out), 'raw_file': result['raw_file'],
                          'repair_evidence': 'report/predictions.jsonl',
                          'previous_record_sha256': digest(row), 'previous_record_snapshot': 'setup/samples.jsonl'})
        changes.extend(step_changes(result))
        table_rows = []
        for change in step_changes(result):
            before, after = change['before'] or {}, change['after'] or {}
            table_rows.append(f'<tr><td>{change["position"]}<br>{"允许改写" if change["flagged"] else "保持原样"}</td>'
                              f'<td>{escaped(before.get("action", ""))}</td>'
                              f'<td>{escaped(before.get("desc", ""))}</td><td>{escaped(after.get("desc", "尚未返回"))}</td></tr>')
        cards.append(f'<section><h2>row {row["row_index"]} — {result["status"]}</h2><p>{escaped(row["question_id"])}</p>'
                     '<table><tr><th>步骤</th><th>Action（保持不变）</th><th>原 desc</th><th>新 desc</th></tr>'
                     + ''.join(table_rows) + '</table>'
                     + details('本次精确校验结果', result['failure_details'])
                     + details('完整请求与针对本题的修复指引', requests[row['custom_id']]['body'])
                     + details('完整原 annotation', row['annotation'])
                     + details('合成后的完整 annotation', result['annotation'])
                     + details('模型完整回复 content', result.get('content'))
                     + details('平台返回的完整 reasoning_content', result.get('reasoning_content'))
                     + details('完整原始 API 返回', result['raw_response'])
                     + details('原题与完整参考解答', {'question': row['question'], 'response': row['response']}) + '</section>')
    valid = previous+added
    invalid = [r for r in results if r['status'] == 'invalid']
    pending = [r for r in results if r['status'] == 'pending']
    all_rows = valid+invalid+pending
    if (len(previous) != plan['previous_valid'] or len(all_rows) != plan['total_questions']
            or len({r['question_id'] for r in all_rows}) != len(all_rows)
            or len({r['custom_id'] for r in all_rows}) != len(all_rows)
            or any(not r['invalid_reasons'] for r in invalid)):
        raise ValueError('Merge must retain every question exactly once and explain every invalid')
    summary = {'created_at': now(), 'complete': not pending, 'questions': plan['total_questions'],
               'previous_valid': len(previous), 'selected': 2, 'newly_valid': len(added),
               'valid_total': len(valid), 'invalid_total': len(invalid), 'pending_total': len(pending),
               'valid_by_origin': dict(Counter(r['acceptance_group'] for r in valid)),
               'invalid_reason_question_counts': dict(Counter(e for r in invalid for e in {x['code'] for x in r['failure_details']})),
               'target_rows': [r['row_index'] for r in samples], 'validation_rules': plan['validation_rules'],
               'transport': plan['transport'], 'limitations': 'Automatic checks do not establish semantic fidelity; '
               'compare the original and edited descriptions in the report.'}
    folder, exports = out / 'report', out / 'exports'
    folder.mkdir(exist_ok=True)
    exports.mkdir(exist_ok=True)
    for name, rows in {'valid_annotations.jsonl': valid, 'new_valid_annotations.jsonl': added,
                       'invalid_annotations.jsonl': invalid, 'pending_annotations.jsonl': pending}.items():
        write_jsonl(exports / name, rows)
    write_json(folder / 'summary.json', summary)
    write_jsonl(folder / 'predictions.jsonl', results)
    write_jsonl(folder / 'step_changes.jsonl', changes)
    atomic_text(folder / 'invalid_reasons.txt', '\n\n'.join(
        f'question_id={r["question_id"]}; row_index={r["row_index"]}\n'
        + '\n'.join('- '+e for e in r['invalid_reasons']) for r in invalid)+'\n')
    names = ('valid_annotations.jsonl', 'new_valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl')
    write_json(exports / 'manifest.json', {'protocol': 'actions15-final-two-valid-invalid-v1',
               'parent_job_id': plan['job_id'], 'created_at': now(), 'complete': not pending,
               'questions': plan['total_questions'], 'valid_total': len(valid), 'invalid_total': len(invalid),
               'pending_total': len(pending), 'source_run': plan['request']['source'],
               'files': {name: file_hash(exports / name) for name in names}})
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>最后两题专项修复</title>'
            '<style>body{font:16px/1.65 system-ui;max-width:1400px;margin:30px auto;padding:0 20px}'
            'table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #ccd4df;padding:10px;vertical-align:top}'
            'td{overflow-wrap:anywhere}section{border-top:2px solid #cbd4df;margin-top:30px;padding:16px 0}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:14px}'
            'details{margin:12px 0}summary{cursor:pointer;font-weight:600}</style><h1>最后两题：数字与禁词专项描述修复</h1>'
            f'<p>{"已完成" if not pending else "进行中"}；原 valid {len(previous)}，本次通过 {len(added)}/2。</p>'
            f'<p><b>合并 valid {len(valid)}；invalid {len(invalid)}；pending {len(pending)}</b>；总计 {plan["total_questions"]}。</p>'
            '<p>只替换允许改写的 desc；其他字段由程序原样保留。自动校验通过后，仍可用下表人工核对语义是否一致。</p>'
            '<p><a href="../exports/valid_annotations.jsonl">完整 valid 合集</a> · '
            '<a href="../exports/new_valid_annotations.jsonl">本次新增 valid</a> · '
            '<a href="invalid_reasons.txt">剩余失败原因</a></p>' + details('完整统计', summary) + ''.join(cards) + '</html>')
    atomic_text(folder / 'report.html', page)
    print(f'{"FINAL" if not pending else "PROGRESS"} valid={len(valid)}; invalid={len(invalid)}; '
          f'pending={len(pending)}; newly_valid={len(added)}; total={plan["total_questions"]}; {folder / "report.html"}', flush=True)
    return summary


def run(out, plan, check_stop, client=None):
    requests = list(iter_jsonl(out / 'setup/requests.jsonl'))
    config = read_json(out / 'setup/config.json')
    def check_rejection(request):
        path = out / 'raw' / f'{request["custom_id"]}.json'
        if path.exists() and (read_json(path).get('response') or {}).get('status_code') in (400, 401, 403, 404, 422):
            raise RuntimeError(f'API rejected the request; inspect {path}. No model/mode fallback or automatic retry was used.')
    try:
        report(out, plan)
        for request in requests:
            check_rejection(request)
        for number, request in enumerate(requests, 1):
            check_stop()
            if (out / 'raw' / f'{request["custom_id"]}.json').exists():
                continue
            client = client or make_client(config)
            print(f'TARGETED REPAIR {number}/2: {request["custom_id"]}; streaming', flush=True)
            pilot_one(out, request, client, config, check_stop, retries=1)
            report(out, plan)
            check_rejection(request)
    finally:
        report(out, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run'):
        p = sub.add_parser(command)
        p.add_argument('--source', required=True, help='Completed error-routing run; exactly these two invalid rows')
        p.add_argument('--out', required=True, help='Separate new output directory')
        p.add_argument('--thinking', choices=('on', 'off'), default='on')
        p.add_argument('--thinking-budget', type=int)
        p.add_argument('--max-tokens', type=int)
        p.add_argument('--expected-count', type=int, default=5000)
        p.add_argument('--config', type=Path, default=CONFIG)
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command != 'report' and args.thinking == 'off' and args.thinking_budget is not None:
        parser.error('--thinking-budget only applies with --thinking on')
    out = artifact_path(args.out)
    with Pipeline(out) as pipeline:
        if args.command == 'report':
            report(out)
            return
        plan = prepare(out, artifact_path(args.source), expected_count=args.expected_count,
                       thinking=args.thinking == 'on', config_path=args.config,
                       thinking_budget=args.thinking_budget, max_tokens=args.max_tokens, check_stop=pipeline.check_stop)
        if args.command == 'prepare':
            report(out, plan)
        else:
            run(out, plan, pipeline.check_stop)


if __name__ == '__main__':
    main()
