"""Keep all pass@4 questions with 1..3 successes; randomly fill with 0/4 cases."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.check_pass4_likelihood import audit
from dataset.evaluate_base_pass4 import verify_setup
from dataset.export_pass4_success_groups import Inputs, read_batch, verify_hashes
from recipe.common import file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

PROTOCOL = 'pass4-mixed-success-filled-selection-v1'


def choose(candidates, size, seed):
    if size <= 0:
        raise ValueError('--size must be positive')
    keep = [r for r in candidates if 1 <= r['correct_attempts'] <= 3]
    zeros = sorted((r for r in candidates if r['correct_attempts'] == 0), key=lambda r: r['question_id'])
    need = size - len(keep)
    if need < 0:
        raise ValueError(f'All 1..3-success questions ({len(keep)}) exceed target {size}; no automatic dropping')
    if need > len(zeros):
        raise ValueError(f'Need {need} zero-success questions, but only {len(zeros)} fully graded candidates exist')
    chosen_zero = {r['question_id'] for r in random.Random(seed).sample(zeros, need)}
    # Original frozen question order; training can shuffle independently later.
    return [{**r, 'selection_reason': 'all_correct_1to3' if r['correct_attempts'] else 'random_correct_0'}
            for r in candidates if 1 <= r['correct_attempts'] <= 3 or r['question_id'] in chosen_zero]


def prepare(run, out, size=5000, seed=42, check_stop=lambda: None):
    """Caller holds the source run's Pipeline lock."""
    run, out = Path(run).resolve(), Path(out).resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('Use an output directory separate from the source run')
    request = {'source_run': str(run), 'size': size, 'seed': seed}
    if out.exists():
        manifest = read_json(out / 'manifest.json')
        if manifest['protocol'] != PROTOCOL or manifest['request'] != request:
            raise ValueError('Output belongs to another selection; use a new --out')
        verify_hashes(run, manifest['source_files'])
        verify_hashes(out, manifest['files'])
        return read_json(out / 'summary.json')
    plan = verify_setup(run)
    inputs = Inputs(run)
    for name in ('setup/plan.json', 'setup/complete.json', 'runtime/complete.json', 'setup/selection/samples.jsonl'):
        inputs.path(name)
    candidates, excluded, seen = [], [], set()
    for number in range(1, plan['batches'] + 1):
        check_stop()
        panel, _, responses, grades = read_batch(inputs, number, plan)
        for q in panel:
            qid = q['question_id']
            if qid in seen:
                raise ValueError(f'Duplicate question: {qid}')
            seen.add(qid)
            ids = [f'{q["sample_id"]}:try-{a}' for a in range(1, 5)]
            base = {'question_id': qid, 'sample_id': q['sample_id'], 'reference_sample_id': q['reference_sample_id'],
                    'row_index': q['row_index'], 'batch': number}
            missing = [a for a, sid in enumerate(ids, 1) if sid not in grades]
            if missing:
                excluded.append({**base, 'missing_grade_attempts': missing,
                                 'known_correct_attempts': sum(grades[sid]['correct'] for sid in ids if sid in grades)})
            else:
                candidates.append({**base, 'correct_attempts': sum(grades[sid]['correct'] for sid in ids)})
        print(f'SCAN {number}/{plan["batches"]}; complete={len(candidates)}; excluded={len(excluded)}', flush=True)
    if len(seen) != plan['questions']:
        raise ValueError('Question count differs from frozen plan')
    selected = choose(candidates, size, seed)
    chosen = {r['question_id']: r for r in selected}
    population = Counter(r['correct_attempts'] for r in candidates)
    counts = Counter(r['correct_attempts'] for r in selected)
    summary = {'protocol': PROTOCOL, **request, 'source_questions': len(seen), 'fully_graded_questions': len(candidates),
               'excluded_incomplete_questions': len(excluded), 'selected_questions': len(selected),
               'kept_correct_1to3': sum(counts[c] for c in (1, 2, 3)), 'sampled_correct_0': counts[0],
               'zero_success_pool': population[0], 'excluded_correct_4': population[4],
               'population_correct_counts': {str(c): population[c] for c in range(5)},
               'selected_correct_counts': {str(c): counts[c] for c in range(5)},
               'model': plan['model'], 'grading_version': plan['grading_version'],
               'sampling': 'random.Random(seed).sample on zero-success candidates sorted by question_id; without replacement',
               'output_order': 'original frozen question order', 'reference_policy': 'unchanged cleaned dataset solutions',
               'zero_success_meaning': 'All four saved attempts graded false, not a claim of absolute unsolvability'}
    verify_hashes(run, inputs.files)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{out.name}-partial-', dir=out.parent) as temp:
        stage = Path(temp)
        with ExitStack() as stack:
            streams = {}
            for folder in ('', *(f'correct-{c}' for c in range(4))):
                (stage / folder).mkdir(exist_ok=True)
                for name in ('samples', 'panel', 'results'):
                    streams[folder, name] = stack.enter_context((stage / folder / f'{name}.jsonl').open('w', encoding='utf-8', newline='\n'))
            answers = stack.enter_context((stage / 'responses.jsonl').open('w', encoding='utf-8', newline='\n'))
            written = []
            for number in sorted({r['batch'] for r in selected}):
                check_stop()
                panel, references, responses, grades = read_batch(inputs, number, plan)
                for q, ref in zip(panel, references):
                    if q['question_id'] not in chosen:
                        continue
                    row = chosen[q['question_id']]
                    ids = [f'{q["sample_id"]}:try-{a}' for a in range(1, 5)]
                    result = {**q, **row, 'attempts': [grades[sid] for sid in ids]}
                    if sum(g['correct'] for g in result['attempts']) != row['correct_attempts']:
                        raise ValueError('Grades changed during selection')
                    for folder in ('', f'correct-{row["correct_attempts"]}'):
                        for name, data in (('samples', ref), ('panel', q), ('results', result)):
                            streams[folder, name].write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
                    for sid in ids:
                        answers.write(json.dumps(responses[sid], ensure_ascii=False, allow_nan=False) + '\n')
                    written.append(row['question_id'])
                print(f'EXPORT {len(written)}/{size} questions', flush=True)
        if written != [r['question_id'] for r in selected]:
            raise ValueError('Exported selection differs from planned membership/order')
        write_jsonl(stage / 'selection.jsonl', selected)
        write_jsonl(stage / 'excluded_incomplete.jsonl', excluded)
        write_json(stage / 'summary.json', summary)
        (stage / 'README.md').write_text(
            '# 5,000 条候选训练参考解答\n\n'
            f'本次实际选择 {size} 条；保留全部答对 1–3 次的 {summary["kept_correct_1to3"]} 条，'
            f'随机补入答对 0 次的 {counts[0]} 条；seed={seed}。仅四次判分完整的题目入选。\n\n'
            'samples.jsonl 是清理后的原参考解答，不是模型生成的错误答案；panel.jsonl 是评测题目；'
            'results.jsonl 是四次判分；responses.jsonl 保留所选题目的四次完整回答和 token。'
            'correct-0/1/2/3 目录分别保存该组的 samples、panel、results。\n\n'
            'selection.jsonl 保存题号、原行号、批次、答对次数和入选原因；summary.json 保存数量与抽样规则。'
            'likelihood-checks/ 中每次新增一个检查报告，不启动似然度评分。\n\n'
            '这是数据子集，尚未启动训练；本次不额外改变原有长度筛选规则。'
            '0/4 只表示当前四次采样均判错，不代表该模型绝对无法解答此题。\n', encoding='utf-8')
        (stage / 'export_script.py').write_bytes(Path(__file__).read_bytes())
        verify_hashes(run, inputs.files)
        write_json(stage / 'manifest.json', {'protocol': PROTOCOL, 'created_at': now(), 'request': request,
                   'source_files': inputs.files,
                   'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}})
        stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='runs/math-cot-base-pass4-10000-s42-timeouts-v1')
    parser.add_argument('--out', default='artifacts/math-cot-pass4-selected5000-s42')
    parser.add_argument('--size', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--likelihood-dir', action='append', default=[], help='Explicit scoring output directory; repeatable')
    parser.add_argument('--search-root', action='append', default=[], help='Additional parent of scoring jobs; repeatable')
    parser.add_argument('--check-likelihood-only', action='store_true', help='Refresh likelihood audit of an existing selection')
    args = parser.parse_args()
    run, out = artifact_path(args.run), artifact_path(args.out)
    if not (run / 'setup/complete.json').is_file():
        raise ValueError(f'Pass@4 run not found: {run}')
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('Use separate source/output directories')
    with Pipeline(run) as pipeline:
        if args.check_likelihood_only:
            manifest = read_json(out / 'manifest.json')
            if manifest['protocol'] != PROTOCOL or manifest['request']['source_run'] != str(run):
                raise ValueError('Not a selection from the requested run')
            verify_hashes(out, manifest['files'])
            summary = read_json(out / 'summary.json')
        else:
            summary = prepare(run, out, args.size, args.seed, pipeline.check_stop)
        print(f'SELECTED {summary["selected_questions"]}: keep 1..3 = {summary["kept_correct_1to3"]}; '
              f'add 0/4 = {summary["sampled_correct_0"]}; seed={summary["seed"]}', flush=True)
        roots = [run.parent, artifact_path('artifacts'), artifact_path('dataset/math-cot-20k/likelihood'),
                 ROOT / 'dataset/math-cot-20k/likelihood', *(artifact_path(r) for r in args.search_root)]
        roots = list(dict.fromkeys(roots))
        report = audit(run, roots, [artifact_path(r) for r in args.likelihood_dir], pipeline.check_stop)
        target = out / 'likelihood-checks' / (now().replace(':', '-').replace('+', '_') + '-' + uuid.uuid4().hex[:8] + '.json')
        write_json(target, report)
        print(f'LIKELIHOOD {report["status"]}; expected={report["expected_questions"]}', flush=True)
        for job in report['jobs']:
            print(f'  {job["status"]}: {job["scored_rows"]}/{report["expected_questions"]}  {job["path"]}', flush=True)
        print(f'Selection: {out}\nLikelihood audit: {target}', flush=True)


if __name__ == '__main__':
    main()
