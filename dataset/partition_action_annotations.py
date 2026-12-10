"""Offline: allow 'the problem', combine usable annotations, and split the remainder."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.action_annotation_validation import RELAXED, validate_annotation, validation_rules
from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json
from recipe.paths import artifact_path

POLICY = 'allow-the-problem-v1'
GROUPS = {
    'forbidden_only': '仅禁词',
    'forbidden_and_other_description': '禁词及其他描述问题',
    'other_description': '其他描述问题',
    'api_or_structure': 'API、JSON、结构或输出完整性问题',
    'unresolved': '模型返回 unresolved',
}
VALIDATION_FIELDS = ('automated_valid', 'resolved', 'structurally_valid', 'description_repair_eligible',
                     'structure_errors', 'description_errors', 'validation_errors', 'validation_warnings')


def recheck(record, labels, schema=RELAXED):
    """Change the one narrator rule; retain all original transport and repair-guard failures."""
    required = {'content', 'annotation', 'resolved', 'automated_valid', 'structure_errors', 'description_errors'}
    if not required <= record.keys():
        raise ValueError('Use the parent report/predictions.jsonl, not annotations.jsonl or a repair output file')
    checks = validate_annotation(record['content'], labels, record.get('response'), schema, allow_problem=True)
    if checks['annotation'] != record['annotation']:
        raise ValueError(f'Annotation/content mismatch: {record.get("custom_id")}')
    # The JSON checker cannot recover HTTP status from content. Preserve source API,
    # truncation, and protected-field errors; ignoring the phrase must never erase them.
    structural = list(dict.fromkeys(record['structure_errors'] + checks['structure_errors'] +
                                    record.get('repair_guard_errors', [])))
    if record.get('provider_error') and 'API request failed' not in structural:
        structural.append('API request failed')
    if record.get('finish_reason') != 'stop':
        marker = f'Incomplete/unexpected finish_reason: {record.get("finish_reason")}'
        if marker not in structural:
            structural.append(marker)
    errors = structural + [e['message'] for e in checks['description_errors']]
    obj = checks['annotation']
    ok = isinstance(obj, dict) and obj.get('status') == 'ok'
    resolved = not errors and ok
    if record['resolved'] and not resolved:
        raise ValueError(f'Previously usable annotation became invalid: {record.get("custom_id")}; '
                         'the source checks may use a different version')
    if resolved:
        group = 'already_valid' if record['resolved'] else 'accepted_the_problem'
    elif structural:
        group = 'api_or_structure'
    elif not ok:
        group = 'unresolved'
    else:
        codes = {e['code'] for e in checks['description_errors']}
        group = ('forbidden_only' if codes == {'forbidden_terms'} else
                 'forbidden_and_other_description' if 'forbidden_terms' in codes else 'other_description')
    return {**record, **checks, 'structure_errors': structural, 'validation_errors': errors,
            'automated_valid': not errors, 'resolved': resolved, 'structurally_valid': not structural,
            'description_repair_eligible': not structural and ok and bool(checks['description_errors']),
            'previous_validation': {k: record.get(k) for k in VALIDATION_FIELDS},
            'partition_group': group, 'partition_policy': POLICY}


def usable_row(record):
    """Full question/reference + annotation, in the existing flat annotations.jsonl layout."""
    fields = ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response',
              'response_sha256', 'fewshot_overlap', 'returned_model', 'raw_file', 'content')
    return {**{k: record[k] for k in fields if k in record}, **record['annotation'],
            'acceptance_group': record['partition_group'], 'partition_policy': POLICY}


def print_summary(summary, out):
    print(f'原本可用：{summary["already_valid"]}', flush=True)
    print(f'取消 the problem 检查后新增可用：{summary["newly_accepted_the_problem"]}', flush=True)
    print(f'合并可用：{summary["usable_total"]}/{summary["questions"]}', flush=True)
    print(f'剩余待处理：{summary["remaining_total"]}', flush=True)
    for group, label in GROUPS.items():
        print(f'  {label}：{summary["remaining_groups"][group]}', flush=True)
    print(f'可用标注：{out / "usable_annotations.jsonl"}', flush=True)
    print(f'完整统计：{out / "summary.json"}', flush=True)


def partition(job, out, expected_count=5000):
    job, out = Path(job).resolve(), Path(out).resolve()
    if job == out or job.is_relative_to(out) or out.is_relative_to(job):
        raise ValueError('Use a separate output directory; source reports must not be overwritten')
    files = ('setup/manifest.json', 'setup/samples.jsonl', 'report/predictions.jsonl')
    hashes = {name: file_hash(job / name) for name in files}
    plan = read_json(job / 'setup/manifest.json')
    if plan.get('task') == 'description_repair':
        raise ValueError('Use the parent 5000-question run, not repairs/round-01 or round-02')
    schema = plan.get('annotation_schema')
    if schema != RELAXED:
        raise ValueError('This export expects the relaxed-v3 recheck run (quotes ignored; desc <=50 words)')
    rules = validation_rules(schema, allow_problem=True)
    request = {'source_job': str(job), 'source_sha256': hashes, 'expected_count': expected_count,
               'policy': POLICY, 'validation_rules': rules}
    if out.exists():
        manifest = read_json(out / 'manifest.json') if (out / 'manifest.json').exists() else {}
        if manifest.get('request') != request:
            raise ValueError('Output already exists with different inputs; choose a new --out')
        for name, sha in manifest['files'].items():
            if file_hash(out / name) != sha:
                raise ValueError(f'Export file changed: {name}; existing data were not overwritten')
        summary = read_json(out / 'summary.json')
        print_summary(summary, out)
        return summary

    expected = {}
    for row in iter_jsonl(job / 'setup/samples.jsonl'):
        cid = row['custom_id']
        if cid in expected:
            raise ValueError(f'Duplicate input question: {cid}')
        expected[cid] = (row['question_id'], digest(row['question'].encode()), digest(row['response'].encode()))
    if len(expected) != expected_count or plan['questions'] != expected_count:
        raise ValueError(f'Expected {expected_count} questions in the parent run, got {len(expected)}')

    counts, desc_counts, forbidden, narrators = Counter(), Counter(), Counter(), Counter()
    structural_messages, seen = Counter(), set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.partition-actions-', dir=out.parent) as temp:
        stage = Path(temp)
        paths = ['usable_annotations.jsonl', 'accepted_the_problem.jsonl', 'remaining.jsonl']
        paths += [f'remaining_by_reason/{name}.jsonl' for name in GROUPS]
        with ExitStack() as stack:
            streams = {}
            for name in paths:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                streams[name] = stack.enter_context(path.open('w', encoding='utf-8', newline='\n'))
            index = csv.writer(stack.enter_context((stage / 'index.csv').open('w', encoding='utf-8', newline='')))
            index.writerow(['custom_id', 'question_id', 'row_index', 'group', 'description_error_codes', 'structure_errors'])
            def save(name, row):
                streams[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            for record in iter_jsonl(job / 'report/predictions.jsonl'):
                cid = record['custom_id']
                identity = (record['question_id'], digest(record['question'].encode()), digest(record['response'].encode()))
                if cid not in expected or cid in seen or identity != expected[cid]:
                    raise ValueError(f'Duplicate, unexpected, or mismatched report question: {cid}')
                seen.add(cid)
                revised = recheck(record, plan['labels'], schema)
                group = revised['partition_group']
                counts[group] += 1
                counts['old_invalid'] += not record['automated_valid']
                counts['new_invalid'] += not revised['automated_valid']
                codes = {e['code'] for e in revised['description_errors']}
                index.writerow([cid, record['question_id'], record.get('row_index'), group,
                                '|'.join(sorted(codes)), ' | '.join(revised['structure_errors'])])
                if revised['resolved']:
                    item = usable_row(revised)
                    save('usable_annotations.jsonl', item)
                    if group == 'accepted_the_problem':
                        save('accepted_the_problem.jsonl', item)
                else:
                    save('remaining.jsonl', revised)
                    save(f'remaining_by_reason/{group}.jsonl', revised)
                    desc_counts.update(codes)
                    structural_messages.update(set(revised['structure_errors']))
                    for code, counter in [('forbidden_terms', forbidden), ('narrator_reference', narrators)]:
                        counter.update({word.lower() for e in revised['description_errors'] if e['code'] == code
                                        for word in e.get('found', [])})
            if seen != set(expected):
                raise ValueError(f'Only {len(seen)}/{expected_count} predictions saved; no partial export was published')
        usable = counts['already_valid'] + counts['accepted_the_problem']
        remaining = sum(counts[g] for g in GROUPS)
        assert usable + remaining == expected_count
        summary = {'created_at': now(), 'questions': expected_count, 'source_job': str(job),
                   'policy': POLICY, 'validation_rules': rules, 'already_valid': counts['already_valid'],
                   'newly_accepted_the_problem': counts['accepted_the_problem'], 'usable_total': usable,
                   'remaining_total': remaining, 'old_invalid': counts['old_invalid'], 'new_invalid': counts['new_invalid'],
                   'remaining_groups': {g: counts[g] for g in GROUPS},
                   'remaining_description_error_question_counts': dict(desc_counts.most_common()),
                   'remaining_forbidden_term_question_counts': dict(forbidden.most_common()),
                   'remaining_narrator_reference_question_counts': dict(narrators.most_common()),
                   'remaining_structural_error_question_counts': dict(structural_messages.most_common()),
                   'counting_notes': 'Remaining groups are exclusive; error/term counts overlap across groups. '
                                     'Usable means checks pass and status is ok; unresolved remains separate.',
                   'limitations': 'Only the selected parent-report annotations are used; rejected repair proposals '
                                  'are not promoted. This changes acceptance, not annotation text or semantic quality.'}
        write_json(stage / 'summary.json', summary)
        for rel in ('dataset/partition_action_annotations.py', 'dataset/action_annotation_validation.py',
                    'recipe/common.py', 'recipe/paths.py'):
            target = stage / 'code' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        for name, sha in hashes.items():
            if file_hash(job / name) != sha:
                raise ValueError(f'Source changed during export: {name}; rerun when report writing has finished')
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        write_json(stage / 'manifest.json', {'protocol': 'actions15-partition-v1', 'created_at': now(),
                   'request': request, 'git_commit': git.stdout.strip() or None,
                   'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}})
        if out.exists():
            raise ValueError('Output appeared during export; existing files were not overwritten')
        stage.rename(out)
    print_summary(summary, out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, help='Completed parent recheck run containing all selected predictions')
    parser.add_argument('--out', required=True, help='New output folder; original reports remain intact')
    parser.add_argument('--expected-count', type=int, default=5000)
    args = parser.parse_args()
    partition(artifact_path(args.job), artifact_path(args.out), args.expected_count)


if __name__ == '__main__':
    main()
