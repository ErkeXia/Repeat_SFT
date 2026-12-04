"""Bounded-size grading and reports for four independent Base answers per question."""
from __future__ import annotations

from collections import Counter
import csv
from html import escape
import importlib.metadata
import io
import math
from pathlib import Path

from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, now, read_json, recover_jsonl, write_json, write_jsonl
from recipe.evaluation import bind_output
from recipe.grading import GRADER_VERSION, grade_one
from recipe.vllm_generation import completed_rows

PROTOCOL = 'cleaned-math-cot-base-pass4-v1'
ATTEMPTS = 4
GRADING_POLICY = 'defer-timeouts-v1'


def trials(panel):
    return [{**q, 'sample_id': f'{q["sample_id"]}:try-{a}',
             'original_sample_id': q['sample_id'], 'attempt': a}
            for q in panel for a in range(1, ATTEMPTS + 1)]


def batch_name(number):
    return f'batch-{number:04d}'


def batch_panel(out, number):
    return list(iter_jsonl(Path(out) / 'setup/batches' / batch_name(number) / 'panel.jsonl'))


def generation_identity(out, number, plan, panel):
    return {'protocol': PROTOCOL, 'plan_sha256': file_hash(out / 'setup/plan.json'), 'batch': number,
            'runtime_sha256': file_hash(out / 'runtime/complete.json'), 'epoch': 0, 'base_only': True,
            'model': plan['model'], 'settings': plan['generation'],
            'selected_ids': [q['sample_id'] for q in trials(panel)]}


def generated_batch(out, number, plan):
    panel = batch_panel(out, number)
    directory = out / 'batches' / batch_name(number)
    settings = plan['generation']
    runtime = read_json(out / 'runtime/identity.json')
    prompts = read_json(out / 'runtime/prompts' / (batch_name(number) + '.json'))
    expanded = trials(panel)
    expanded_prompts = {q['sample_id']: prompts[q['original_sample_id']] for q in expanded}
    bind_output(directory / 'generation', generation_identity(out, number, plan, panel))
    completed_rows(directory / 'generation', expanded, expanded_prompts, 0, settings,
                   runtime['eos_id'], runtime['end_id'])
    path = directory / 'generation/responses.jsonl'
    return panel, list(iter_jsonl(path)) if path.exists() else []


def validate_grades(rows, responses, panel):
    expected = {q['sample_id']: q for q in trials(panel)}
    originals = {r['sample_id']: r for r in responses}
    seen = set()
    for r in rows:
        sid = r['sample_id']
        if sid in seen or sid not in originals or sid not in expected:
            raise ValueError('Duplicate/unexpected graded trial')
        q = expected[sid]
        if (r['response_sha256'] != digest(originals[sid]) or r['attempt'] != q['attempt']
                or r['original_sample_id'] != q['original_sample_id'] or r['question_id'] != q['question_id']
                or type(r['correct']) is not bool or r.get('grading_error') is not None):
            raise ValueError('Changed response or unresolved grading error')
        seen.add(sid)
    return seen


def is_timeout(result):
    return result.get('correct') is None and str(result.get('grading_error', '')).startswith('TimeoutError:')


def pending_timeouts(events, responses, panel, done):
    """Append-only timeout history; a later successful grade resolves an event."""
    expected = {q['sample_id']: q for q in trials(panel)}
    originals = {r['sample_id']: r for r in responses}
    pending = {}
    for event in events:
        sid = event['sample_id']
        q = expected.get(sid)
        if (q is None or sid not in originals or not is_timeout(event)
                or event['response_sha256'] != digest(originals[sid])
                or event['attempt'] != q['attempt'] or event['question_id'] != q['question_id']
                or event['original_sample_id'] != q['original_sample_id']):
            raise ValueError('Invalid timeout evidence')
        if sid not in done:
            pending[sid] = event
    return pending


def summarize(panel, graded, generated_count):
    by_id = {r['sample_id']: r for r in graded}
    if len(by_id) != len(graded) or not set(by_id).issubset({r['sample_id'] for r in trials(panel)}):
        raise ValueError('Duplicate/unexpected trial in summary')
    questions = []
    for q in panel:
        attempts = [by_id[sid] for a in range(1, 5) if (sid := f'{q["sample_id"]}:try-{a}') in by_id]
        if any(type(a['correct']) is not bool for a in attempts):
            raise ValueError('Unresolved grade cannot be counted as a wrong answer')
        if len(attempts) != ATTEMPTS:
            continue
        correct = sum(a['correct'] for a in attempts)
        row = {**q, 'correct_attempts': correct,
               'first_correct_attempt': next((a['attempt'] for a in attempts if a['correct']), None),
               'attempts': attempts}
        for k in range(1, 5):
            # Standard pass@k estimator from n=4 samples, not just the first k.
            row[f'pass_at_{k}'] = 1 - (math.comb(4 - correct, k) / math.comb(4, k) if 4 - correct >= k else 0)
            row[f'first_{k}_success'] = any(a['correct'] for a in attempts[:k])
        questions.append(row)
    n = len(questions)
    resolved = [a for q in questions for a in q['attempts']]
    summary = {'selected_questions': len(panel), 'completed_questions': n,
               'pending_questions': len(panel) - n, 'expected_attempts': 4 * len(panel),
               'generated_attempts': generated_count, 'graded_attempts': len(graded),
               'complete': n == len(panel),
               'correct_attempt_histogram': {str(c): sum(q['correct_attempts'] == c for q in questions) for c in range(5)},
               'passed_questions': sum(q['correct_attempts'] > 0 for q in questions),
               'correct_attempts': sum(q['correct_attempts'] for q in questions),
               'first_attempt_correct': sum(q['first_1_success'] for q in questions),
               'generated_token_sum': sum(a['generated_tokens'] for a in resolved),
               'chat_end_count': sum(a['normal_chat_end'] for a in resolved),
               'eos_end_count': sum(a['ended_with_eos'] for a in resolved),
               'length_limit_count': sum(a['length_truncated'] for a in resolved),
               'extractable_count': sum(a['extractable'] for a in resolved)}
    for k in range(1, 5):
        summary[f'pass_at_{k}'] = sum(q[f'pass_at_{k}'] for q in questions) / n if n else None
        summary[f'first_{k}_success_rate'] = sum(q[f'first_{k}_success'] for q in questions) / n if n else None
    add_rates(summary)
    return summary, questions


def add_rates(summary):
    n = summary['completed_questions']
    summary['attempt_accuracy'] = summary['correct_attempts'] / (4 * n) if n else None
    summary['first_attempt_accuracy'] = summary['first_attempt_correct'] / n if n else None
    for target, field in [('mean_generated_tokens', 'generated_token_sum'), ('chat_end_rate', 'chat_end_count'),
                          ('eos_end_rate', 'eos_end_count'), ('length_limit_rate', 'length_limit_count'),
                          ('extraction_rate', 'extractable_count')]:
        summary[target] = summary[field] / (4 * n) if n else None


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(text.encode('utf-8'))
    temp.replace(path)


STYLE = '<style>body{max-width:1150px;margin:30px auto;padding:18px;font:16px/1.6 system-ui}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f8;padding:12px}details{margin:14px 0}</style>'


def percent(value):
    return '—' if value is None else f'{value:.2%}'


def batch_report(out, number, plan, panel, responses, grades, pending=None):
    directory = out / 'batches' / batch_name(number)
    summary, questions = summarize(panel, grades, len(responses))
    pending = pending or {}
    counts = Counter(r['original_sample_id'] for r in grades)
    generated_ids = {r['sample_id'] for r in responses}
    generated_questions = [q for q in panel if all(f'{q["sample_id"]}:try-{a}' in generated_ids for a in range(1, 5))]
    correct_ids = {r['original_sample_id'] for r in grades if r['correct']}
    summary.update(generated_questions=len(generated_questions), timeout_attempts=len(pending),
                   timeout_questions=len({r['original_sample_id'] for r in pending.values()}),
                   unprocessed_generated_attempts=len(responses) - len(grades) - len(pending),
                   generated_pass4_lower_count=sum(q['sample_id'] in correct_ids for q in generated_questions),
                   generated_pass4_upper_count=sum(q['sample_id'] in correct_ids or counts[q['sample_id']] < 4
                                                   for q in generated_questions))
    summary.update(batch=number, protocol=PROTOCOL)
    target = directory / 'report'
    write_json(target / 'summary.json', summary)
    write_jsonl(target / 'questions.jsonl', questions)
    references = {r['question_id']: r for r in iter_jsonl(out / 'setup/batches' / batch_name(number) / 'samples.jsonl')}
    by_id = {r['sample_id']: r for r in responses}
    scored = {r['sample_id']: r for r in grades}
    by_question = {q['sample_id']: q for q in panel}
    pending_rows = [{**r, 'question': by_question[r['original_sample_id']]['question'],
                     'gold_answer': by_question[r['original_sample_id']]['gold_answer'],
                     'row_index': by_question[r['original_sample_id']]['row_index'],
                     'batch': number, 'status': 'pending_timeout',
                     'answer_report': f'../batches/{batch_name(number)}/report/report.html#{r["original_sample_id"]}'}
                    for r in pending.values()]
    write_jsonl(target / 'pending_grading.jsonl', pending_rows)
    html = ['<!doctype html><meta charset="utf-8"><title>Base pass@4</title>', STYLE,
            f'<h1>{batch_name(number)} — Base pass@4</h1><p>完成四次判分：{summary["completed_questions"]}/{len(panel)} 题；'
            f'pass@4：{percent(summary["pass_at_4"])}。未完成题目不计入正确率。</p>',
            f'<p>超时待判：{len(pending)} 条回答 / {summary["timeout_questions"]} 道题。超时不算答错。</p>',
            '<p><a href="../../../report/report.html">累计报告</a></p>']
    for q in panel:
        html.append(f'<details id="{q["sample_id"]}"><summary>row {q["row_index"]} · {escape(q["source"])} · '
                    f'{q["reference_characters"]} 字符</summary><h3>题目</h3><pre>{escape(q["question"])}</pre>'
                    f'<h3>参考答案</h3><pre>{escape(str(q["gold_answer"]))}</pre>')
        html.append('<details><summary>清理后的参考解答（未提供给模型）</summary><pre>' +
                    escape(references[q['question_id']]['response']) + '</pre></details>')
        for attempt in range(1, 5):
            sid = f'{q["sample_id"]}:try-{attempt}'
            r, g = by_id.get(sid), scored.get(sid)
            if r is None:
                html.append(f'<p>尝试 {attempt}：尚未完成生成</p>')
                continue
            result = str(g['correct']) if g else ('超时待判' if sid in pending else '未完成判分')
            evidence = g or pending.get(sid)
            html.append(f'<details><summary>尝试 {attempt} · 正确：{result} · {r["generated_tokens"]} tokens · '
                        f'{escape(r["stop_reason"])}</summary><p>seed={r["seed"]}</p><h4>提取答案</h4><pre>'
                        f'{escape(str(evidence["extracted_answer"]) if evidence else "未判分")}</pre>'
                        f'<p>{escape(str(pending[sid]["grading_error"])) if sid in pending else ""}</p>'
                        f'<h4>完整回答</h4><pre>{escape(r["raw_response"])}</pre></details>')
        html.append('</details>')
    atomic_text(target / 'report.html', '\n'.join(html))
    write_json(target / 'manifest.json', {'summary_sha256': file_hash(target / 'summary.json'),
               'questions_sha256': file_hash(target / 'questions.jsonl'),
               'pending_sha256': file_hash(target / 'pending_grading.jsonl'),
               'responses_sha256': file_hash(directory / 'generation/responses.jsonl'),
               'graded_sha256': file_hash(directory / 'grades/graded.jsonl') if (directory / 'grades/graded.jsonl').exists() else None})
    return summary


def grade_batch(out, number, plan, allow_partial=False, check_stop=lambda: None, grader=None,
                retry_timeouts=False, timeout_seconds=15):
    panel, responses = generated_batch(out, number, plan)
    if not allow_partial and len(responses) != 4 * len(panel):
        raise ValueError('Generation incomplete; resume or use --stage grade --allow-partial')
    if not responses:
        return
    directory = out / 'batches' / batch_name(number)
    bind_output(directory / 'grades', {'protocol': PROTOCOL, 'plan_sha256': file_hash(out / 'setup/plan.json'),
                'generation_identity_sha256': file_hash(directory / 'generation/identity.json'),
                'grader_version': plan.get('grading_version', GRADER_VERSION),
                'math_verify_version': importlib.metadata.version('math-verify')})
    path = directory / 'grades/graded.jsonl'
    rows = recover_jsonl(path)
    done = validate_grades(rows, responses, panel)
    deferred = plan.get('grading_policy') == GRADING_POLICY
    if retry_timeouts and not deferred:
        raise ValueError('Migrate to the timeout-aware policy before retrying')
    timeout_path = directory / 'grades/timeouts.jsonl'
    pending = pending_timeouts(recover_jsonl(timeout_path), responses, panel, done)
    expected = {q['sample_id']: q for q in trials(panel)}
    marker = directory / 'grades/complete.json'
    if marker.exists():
        if read_json(marker) != {'responses_sha256': file_hash(directory / 'generation/responses.jsonl'),
                                'graded_sha256': file_hash(path), 'attempts': 4 * len(panel)}:
            raise ValueError('Completed batch changed')
        if len(done) != 4 * len(panel):
            raise ValueError('Completed batch is missing grades')
        if not (directory / 'report/manifest.json').exists():
            batch_report(out, number, plan, panel, responses, rows, pending)
            report(out, plan)
        return
    owned_judge = None
    if grader is None:
        if plan.get('grading_version', GRADER_VERSION) == GRADER_VERSION:
            grader = grade_one
        else:
            from dataset.math_text_grading import MathTextJudge, VERSION
            if plan['grading_version'] != VERSION:
                raise ValueError('Unknown grading version')
            owned_judge = MathTextJudge(timeout=timeout_seconds)
            grader = owned_judge.grade
    try:
        for r in responses:
            check_stop()
            sid = r['sample_id']
            if sid in done:
                continue
            if (sid in pending) != retry_timeouts:
                continue  # Normal resume skips deferred trials; retry only visits those trials.
            q = expected[sid]
            grade = grader(r['raw_response'], q['gold_answer'], 'math')
            result = {k: r[k] for k in ('sample_id', 'question_id', 'seed', 'generated_tokens', 'stop_reason',
                                       'normal_chat_end', 'ended_with_eos', 'length_truncated')}
            result.update(grade, original_sample_id=q['original_sample_id'], attempt=q['attempt'],
                          response_sha256=digest(r), grader_version=plan.get('grading_version', GRADER_VERSION),
                          grading_timeout_seconds=timeout_seconds,
                          grading_pass='retry_timeout' if retry_timeouts else 'initial')
            if result.get('grading_error') is not None or type(result['correct']) is not bool:
                if deferred and is_timeout(result):
                    result.update(timeout_seconds=timeout_seconds, recorded_at=now(), retry=retry_timeouts)
                    append_jsonl(timeout_path, result)
                    pending[sid] = result
                    print(f'DEFER {batch_name(number)} {sid}: timeout {timeout_seconds}s; continuing', flush=True)
                    continue
                append_jsonl(directory / 'grades/errors.jsonl', result)
                raise RuntimeError(f'Grading error for {sid}: {result.get("grading_error")}; saved answers retained')
            append_jsonl(path, result)
            rows.append(result)
            done.add(sid)
            pending.pop(sid, None)
            if len(done) % 20 == 0:
                print(f'GRADE {batch_name(number)} {len(done)}/{4 * len(panel)}', flush=True)
    finally:
        if owned_judge is not None:
            owned_judge.close()
        batch_report(out, number, plan, panel, responses, rows, pending)
        report(out, plan)
    if len(done) == 4 * len(panel):
        write_json(marker, {'responses_sha256': file_hash(directory / 'generation/responses.jsonl'),
                           'graded_sha256': file_hash(path), 'attempts': len(done)})


def report(out, plan):
    summaries, all_questions, pending = [], [], []
    for number in range(1, plan['batches'] + 1):
        folder = out / 'batches' / batch_name(number) / 'report'
        if not (folder / 'manifest.json').exists():
            continue
        manifest = read_json(folder / 'manifest.json')
        if (file_hash(folder / 'summary.json') != manifest['summary_sha256']
                or file_hash(folder / 'questions.jsonl') != manifest['questions_sha256']):
            raise ValueError('Batch report evidence changed')
        summary = read_json(folder / 'summary.json')
        summaries.append(summary)
        if 'pending_sha256' in manifest:
            if file_hash(folder / 'pending_grading.jsonl') != manifest['pending_sha256']:
                raise ValueError('Pending grading evidence changed')
            pending.extend(iter_jsonl(folder / 'pending_grading.jsonl'))
        for q in iter_jsonl(folder / 'questions.jsonl'):
            q.update(batch=number, answer_report=f'../batches/{batch_name(number)}/report/report.html#{q["sample_id"]}')
            all_questions.append(q)
    if len({q['sample_id'] for q in all_questions}) != len(all_questions):
        raise ValueError('Duplicate question across batches')
    total = {'protocol': PROTOCOL, 'model': plan['model'], 'selected_questions': plan['questions'],
             'grading_version': plan.get('grading_version', GRADER_VERSION),
             'grading_policy': plan.get('grading_policy', 'stop-on-error'),
             'completed_questions': len(all_questions), 'pending_questions': plan['questions'] - len(all_questions),
             'expected_attempts': 4 * plan['questions'], 'complete': len(all_questions) == plan['questions'],
             'denominator': 'questions with all four resolved grades; missing questions excluded, never scored zero',
             'pass_at_k_definition': 'mean[1-C(4-c,k)/C(4,k)]; c=correct attempts; pass@4 is any-of-four success',
             'scope': 'random cleaned training-source questions; not held-out benchmark generalization',
             'batches': summaries}
    for field in ('generated_attempts', 'graded_attempts', 'passed_questions', 'correct_attempts',
                  'first_attempt_correct', 'generated_token_sum', 'chat_end_count', 'eos_end_count',
                  'length_limit_count', 'extractable_count'):
        total[field] = sum(s[field] for s in summaries)
    for field in ('generated_questions', 'timeout_attempts', 'timeout_questions', 'unprocessed_generated_attempts',
                  'generated_pass4_lower_count', 'generated_pass4_upper_count'):
        total[field] = sum(s.get(field, 0) for s in summaries)
    total['generation_complete'] = total['generated_attempts'] == total['expected_attempts']
    total['grading_scan_complete'] = total['generation_complete'] and total['unprocessed_generated_attempts'] == 0
    total['grading_coverage'] = total['completed_questions'] / plan['questions']
    total['ungenerated_questions'] = plan['questions'] - total['generated_questions']
    for bound in ('lower', 'upper'):
        total[f'generated_pass4_{bound}'] = (total[f'generated_pass4_{bound}_count'] / total['generated_questions']
                                            if total['generated_questions'] else None)
    n = len(all_questions)
    for k in range(1, 5):
        total[f'pass_at_{k}'] = sum(q[f'pass_at_{k}'] for q in all_questions) / n if n else None
        total[f'first_{k}_success_rate'] = sum(q[f'first_{k}_success'] for q in all_questions) / n if n else None
    total['correct_attempt_histogram'] = dict(Counter(str(q['correct_attempts']) for q in all_questions))
    add_rates(total)
    target = out / 'report'
    write_json(target / 'summary.json', total)
    write_jsonl(target / 'questions.jsonl', all_questions)
    write_jsonl(target / 'pending_grading.jsonl', pending)
    buffer = io.StringIO(newline='')
    fields = ['sample_id', 'row_index', 'source', 'reference_characters', 'batch', 'correct_attempts',
              'first_correct_attempt', 'pass_at_1', 'pass_at_2', 'pass_at_3', 'pass_at_4', 'answer_report']
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
    writer.writeheader()
    writer.writerows(all_questions)
    atomic_text(target / 'questions.csv', buffer.getvalue())
    html = ['<!doctype html><meta charset="utf-8"><title>Math-CoT Base pass@4</title>', STYLE,
            '<h1>Qwen3-4B-Base — Math-CoT pass@4</h1>',
            '<p>判分版本：' + escape(total['grading_version']) + '</p>',
            f'<p>已完成四次判分：{n:,} / {plan["questions"]:,} 题；未完成：{plan["questions"]-n:,}。'
            '每题四次独立采样，pass@4 表示至少一次正确。未完成题目不计入正确率。</p>',
            f'<p>已完成四次生成：{total["generated_questions"]:,} 题；尚未完成生成：{total["ungenerated_questions"]:,} 题；'
            f'超时待判：{total["timeout_attempts"]:,} 条回答 / {total["timeout_questions"]:,} 道题；'
            f'其他已生成待判回答：{total["unprocessed_generated_attempts"]:,} 条。</p>',
            '<p>下表只统计四次判分完整的题目；排除超时题可能造成偏差，并非全部题目的最终正确率。'
            f'在已完成四次生成的 {total["generated_questions"]:,} 题上，pass@4 的保守上下界为 '
            f'{percent(total["generated_pass4_lower"])}–{percent(total["generated_pass4_upper"])}。'
            '已有一次正确的题确定通过；没有已知正确且仍有待判回答的题暂不确定。</p>',
            '<table><tr><th>pass@1</th><th>pass@2</th><th>pass@3</th><th>pass@4</th><th>首次采样正确率</th></tr><tr>' +
            ''.join('<td>' + percent(total[f'pass_at_{k}']) + '</td>' for k in range(1, 5)) +
            '<td>' + percent(total['first_attempt_accuracy']) + '</td></tr></table>',
            '<p>pass@1–3 使用四次采样的组合估计；首次采样正确率只统计第一次回答。'
            '此结果反映 Base 对所选训练来源题目的解题表现。</p>',
            f'<p>正常 EOS：{percent(total["eos_end_rate"])}；chat_end：{percent(total["chat_end_rate"])}；'
            f'截断率：{percent(total["length_limit_rate"])}；答案提取率：{percent(total["extraction_rate"])}。</p>',
            '<p><a href="summary.json">汇总 JSON</a> · <a href="questions.csv">逐题 CSV</a> · '
            '<a href="questions.jsonl">逐题结果与回答位置</a> · <a href="pending_grading.jsonl">超时待判清单</a></p>'
            '<h2>超时待判</h2><ul>' + ''.join(
                f'<li><a href="{escape(r["answer_report"])}">row {r["row_index"]} / 尝试 {r["attempt"]}</a>：'
                f'{escape(str(r["grading_error"]))}</li>' for r in pending) + '</ul><table><tr><th>批次与完整回答</th>'
            '<th>完成题数</th><th>pass@4</th></tr>']
    for s in summaries:
        name = batch_name(s['batch'])
        html.append(f'<tr><td><a href="../batches/{name}/report/report.html">{name}</a></td>'
                    f'<td>{s["completed_questions"]}/{s["selected_questions"]}</td><td>{percent(s["pass_at_4"])}</td></tr>')
    atomic_text(target / 'report.html', '\n'.join(html) + '</table>')
    print(f'REPORT {n}/{plan["questions"]} questions; pass@4={percent(total["pass_at_4"])}; '
          f'pending_timeouts={total["timeout_attempts"]}; {target / "report.html"}', flush=True)
    return total
