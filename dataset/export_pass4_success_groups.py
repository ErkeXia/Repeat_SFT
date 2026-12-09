"""CPU-only export of fully graded pass@4 questions with 1, 2 or 3 successes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.base_pass4 import batch_name, generation_identity, trials, validate_grades
from dataset.evaluate_base_pass4 import verify_setup
from dataset.prepare_base_pass4 import as_question, validate_sample
from recipe.common import file_hash, iter_jsonl, now, read_json, stable_seed, write_json
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

PROTOCOL = 'pass4-success-groups-v1'
GROUPS = (1, 2, 3)


def checksum(path):
    return file_hash(path) if path.is_file() else None


def verify_hashes(root, files):
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or checksum(path) != expected:
            raise ValueError(f'File changed: {path}; use a new --out after source grades change')


class Inputs:
    """Read without repairing/truncating source logs; record absent files as well."""
    def __init__(self, root):
        self.root, self.files = root, {}

    def path(self, name):
        path = self.root / name
        self.files[name] = checksum(path)
        return path

    def rows(self, name, optional=False):
        path = self.path(name)
        return [] if optional and not path.exists() else list(iter_jsonl(path))

    def json(self, name):
        return read_json(self.path(name))


def read_batch(inputs, number, plan):
    name = batch_name(number)
    prefix = f'batches/{name}'
    panel = inputs.rows(f'setup/{prefix}/panel.jsonl')
    references = inputs.rows(f'setup/{prefix}/samples.jsonl')
    for row in references:
        validate_sample(row)
    if [as_question(row) for row in references] != panel:
        raise ValueError(f'{name}: panel/reference mismatch')
    responses = inputs.rows(f'{prefix}/generation/responses.jsonl', optional=True)
    grades = inputs.rows(f'{prefix}/grades/graded.jsonl', optional=True)
    expanded = {row['sample_id']: row for row in trials(panel)}
    by_response = {}
    for row in responses:
        sid = row['sample_id']
        q = expanded.get(sid)
        if q is None or sid in by_response:
            raise ValueError(f'{name}: duplicate/unexpected generated attempt: {sid}')
        if (any(row[k] != q[k] for k in ('question_id', 'messages', 'gold_answer', 'task'))
                or row['epoch'] != 0 or row['backend'] != 'vllm'
                or row['seed'] != stable_seed(plan['generation']['seed'], sid)
                or not isinstance(row['raw_response'], str)
                or not row['generated_token_ids']
                or row['generated_tokens'] != len(row['generated_token_ids'])):
            raise ValueError(f'{name}: generated answer identity/content mismatch: {sid}')
        by_response[sid] = row
    gen_identity = inputs.path(f'{prefix}/generation/identity.json')
    if gen_identity.exists():
        saved = read_json(gen_identity)
        expected = generation_identity(inputs.root, number, plan, panel)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{name}: generation identity mismatch')
    elif responses:
        raise ValueError(f'{name}: missing generation identity')
    gen_complete = inputs.path(f'{prefix}/generation/complete.json')
    if gen_complete.exists() and read_json(gen_complete) != {
            'samples': len(responses),
            'responses_sha256': inputs.files[f'{prefix}/generation/responses.jsonl']}:
        raise ValueError(f'{name}: generation completion marker mismatch')
    validate_grades(grades, responses, panel)
    grade_identity = inputs.path(f'{prefix}/grades/identity.json')
    if grade_identity.exists():
        saved = read_json(grade_identity)
        expected = {'protocol': plan['protocol'], 'plan_sha256': inputs.files['setup/plan.json'],
                    'generation_identity_sha256': checksum(gen_identity), 'grader_version': plan['grading_version']}
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{name}: grading identity mismatch')
    elif grades:
        raise ValueError(f'{name}: missing grading identity')
    if any(row['grader_version'] != plan['grading_version'] for row in grades):
        raise ValueError(f'{name}: mixed grading versions')
    return panel, references, by_response, {row['sample_id']: row for row in grades}


def export_groups(run, out, check_stop=lambda: None):
    """Caller holds the run's Pipeline lock to prevent concurrent grading."""
    run, out = Path(run).resolve(), Path(out).resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('--out must be separate from, and not contain, --run')
    if out.exists():
        manifest = read_json(out / 'manifest.json')
        if manifest['protocol'] != PROTOCOL or manifest['source_run'] != str(run):
            raise ValueError('Existing output belongs to another export; use a new --out')
        verify_hashes(run, manifest['source_files'])
        verify_hashes(out, manifest['files'])
        return read_json(out / 'summary.json')

    plan = verify_setup(run)
    inputs = Inputs(run)
    for name in ('setup/plan.json', 'setup/complete.json', 'runtime/complete.json'):
        inputs.path(name)
    histogram = {str(n): 0 for n in range(5)}
    seen = set()
    generated_count = graded_count = incomplete = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after the complete export has been validated.
    with tempfile.TemporaryDirectory(prefix=f'.{out.name}-partial-', dir=out.parent) as temp:
        stage = Path(temp)
        with ExitStack() as stack:
            handles = {}
            for count in GROUPS:
                folder = stage / f'correct-{count}'
                folder.mkdir()
                for filename in ('samples', 'panel', 'results', 'responses'):
                    handles[count, filename] = stack.enter_context(
                        (folder / f'{filename}.jsonl').open('w', encoding='utf-8', newline='\n'))
            excluded = stack.enter_context((stage / 'excluded_incomplete.jsonl').open(
                'w', encoding='utf-8', newline='\n'))

            def emit(handle, row):
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

            for number in range(1, plan['batches'] + 1):
                check_stop()
                panel, references, responses, grades = read_batch(inputs, number, plan)
                generated_count += len(responses)
                graded_count += len(grades)
                for q, reference in zip(panel, references):
                    qid = q['question_id']
                    if qid in seen:
                        raise ValueError(f'Duplicate question across batches: {qid}')
                    seen.add(qid)
                    ids = [f'{q["sample_id"]}:try-{a}' for a in range(1, 5)]
                    if any(sid not in grades for sid in ids):
                        incomplete += 1
                        emit(excluded, {**q, 'batch': number,
                             'generated_attempts': sum(sid in responses for sid in ids),
                             'graded_attempts': sum(sid in grades for sid in ids),
                             'missing_grade_attempts': [a for a, sid in enumerate(ids, 1) if sid not in grades],
                             'known_correct_attempts': sum(grades[sid]['correct'] for sid in ids if sid in grades),
                             'status': 'excluded_incomplete_grading'})
                        continue
                    attempts = [grades[sid] for sid in ids]
                    count = sum(row['correct'] for row in attempts)
                    histogram[str(count)] += 1
                    if count not in GROUPS:
                        continue
                    emit(handles[count, 'samples'], reference)
                    emit(handles[count, 'panel'], q)
                    emit(handles[count, 'results'], {**q, 'batch': number, 'correct_attempts': count,
                         'attempts': attempts, 'reference_sample_id': reference['sample_id'],
                         'source_responses': f'batches/{batch_name(number)}/generation/responses.jsonl',
                         'source_grades': f'batches/{batch_name(number)}/grades/graded.jsonl'})
                    for sid in ids:
                        emit(handles[count, 'responses'], responses[sid])
                print(f'EXPORT {number}/{plan["batches"]} batches; '
                      f'correct-1={histogram["1"]}, correct-2={histogram["2"]}, '
                      f'correct-3={histogram["3"]}; incomplete={incomplete}', flush=True)
        if len(seen) != plan['questions']:
            raise ValueError('Batch question count does not match the frozen plan')
        summary = {'protocol': PROTOCOL, 'created_at': now(), 'source_run': str(run),
                   'selected_questions': len(seen), 'completed_questions': sum(histogram.values()),
                   'excluded_incomplete_questions': incomplete,
                   'generated_attempts': generated_count, 'graded_attempts': graded_count,
                   'ungraded_generated_attempts': generated_count - graded_count,
                   'correct_attempt_histogram': histogram,
                   'exported_questions': sum(histogram[str(c)] for c in GROUPS),
                   'groups': {f'correct-{c}': histogram[str(c)] for c in GROUPS},
                   'rule': 'Exactly four resolved boolean grades; group by number of correct attempts',
                   'model': plan['model'], 'generation': plan['generation'],
                   'grading_version': plan['grading_version']}
        write_json(stage / 'summary.json', summary)
        with (stage / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['correct_attempts', 'questions', 'exported'])
            writer.writerows((c, histogram[str(c)], c in GROUPS) for c in range(5))
        (stage / 'README.md').write_text(
            '# pass@4 答对次数分组\n\n'
            '仅包含四次判分均已完成的题目；correct-1/2/3 分别表示答对 1/2/3 次。\n\n'
            '各目录：samples.jsonl 是原有清理后的题目和完整参考解答；panel.jsonl 是评测题目；'
            'results.jsonl 是逐题四次判分；responses.jsonl 保留四次完整生成、token IDs、种子和停止信息。'
            '用 question_id 连接题目，用 sample_id + :try-N 连接尝试。\n\n'
            'summary.json / summary.csv 统计完整题目的 0–4 次分布；未完成题目列在 '
            'excluded_incomplete.jsonl。历史超时已解决时，以 graded.jsonl 的明确判分为准。\n\n'
            '本目录是导出时的快照。原始题目/参考解答未改写，不是新准备的训练 run。'
            '后续判分改变后请使用新的输出目录重新导出。\n', encoding='utf-8')
        check_stop()
        verify_hashes(run, inputs.files)
        # Retain the entrypoint and the exact file fingerprints used for selection.
        (stage / 'export_script.py').write_bytes(Path(__file__).read_bytes())
        write_json(stage / 'manifest.json', {'protocol': PROTOCOL, 'source_run': str(run),
                   'source_files': inputs.files,
                   'files': {p.relative_to(stage).as_posix(): file_hash(p)
                             for p in stage.rglob('*') if p.is_file()}})
        stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, help='Existing pass@4 run with saved per-attempt grades')
    parser.add_argument('--out', required=True, help='Separate export directory; never overwrite a changed export')
    args = parser.parse_args()
    run, out = artifact_path(args.run), artifact_path(args.out)
    if not (run / 'setup/complete.json').is_file():
        raise ValueError(f'Not a prepared pass@4 run: {run}')
    with Pipeline(run) as pipeline:
        summary = export_groups(run, out, pipeline.check_stop)
    print(f'四次判分完成：{summary["completed_questions"]}/{summary["selected_questions"]} 道；'
          f'未完成，排除：{summary["excluded_incomplete_questions"]} 道')
    for count in GROUPS:
        print(f'答对 {count} 次：{summary["groups"][f"correct-{count}"]} 道 -> {out / f"correct-{count}"}')
    print(f'统计：{out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
