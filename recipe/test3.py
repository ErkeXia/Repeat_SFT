"""Three independent attempts per question: durable grading and benchmark reports."""
from collections import Counter
import csv
from html import escape
import io

from grade_transfer import grade_answer
from .common import append_jsonl, digest, file_hash, iter_jsonl, read_json, recover_jsonl, write_json, write_jsonl
from .evaluation import bind_output

TASKS = ('math500', 'gpqa', 'bbh', 'livecodebench')
COUNTS = dict(zip(TASKS, (128, 64, 100, 100)))
PROTOCOL = 'benchmark-first-test3-v1'


def attempts(panel):
    return [{**q, 'sample_id': f'{q["sample_id"]}:try-{a}',
             'original_sample_id': q['sample_id'], 'attempt': a}
            for q in panel for a in (1, 2, 3)]


def epoch_dir(job, task, epoch):
    return job / task / f'epoch-{epoch:03d}'


def completed_generation(directory, panel, epoch):
    source = directory / 'generation'
    log = source / 'responses.jsonl'
    rows = list(iter_jsonl(log))
    expected = {q['sample_id']: q for q in attempts(panel)}
    if (read_json(source / 'complete.json') != {'samples': len(expected), 'responses_sha256': file_hash(log)}
            or len(rows) != len(expected) or {r['sample_id'] for r in rows} != set(expected)):
        raise ValueError('Incomplete/duplicate/changed test@3 generation')
    for row in rows:
        q = expected[row['sample_id']]
        if (row['epoch'] != epoch or row.get('backend') != 'vllm'
                or any(row[k] != q[k] for k in ('question_id', 'task', 'messages', 'gold_answer'))):
            raise ValueError('Generated trial identity changed')
    return rows, expected


def validated_grades(directory, panel, epoch, *, partial=False):
    responses, expected = completed_generation(directory, panel, epoch)
    sources = {r['sample_id']: r for r in responses}
    log = directory / 'grades/graded.jsonl'
    rows = recover_jsonl(log) if partial else list(iter_jsonl(log))
    if not partial and read_json(directory / 'grades/complete.json') != {
            'samples': len(expected), 'graded_sha256': file_hash(log),
            'responses_sha256': file_hash(directory / 'generation/responses.jsonl')}:
        raise ValueError('Completed test@3 grades changed')
    seen = set()
    for row in rows:
        sid = row['sample_id']
        if sid in seen or sid not in expected:
            raise ValueError('Duplicate/unexpected graded attempt')
        q = expected[sid]
        if (row['response_sha256'] != digest(sources[sid]) or row['epoch'] != epoch
                or row['original_sample_id'] != q['original_sample_id'] or row['attempt'] != q['attempt']
                or row['reference_sha256'] != q['reference_sha256']
                or row.get('grading_error') is not None or type(row['correct']) is not bool):
            raise ValueError('Changed/unresolved graded attempt; do not count infrastructure errors as wrong')
        seen.add(sid)
    if not partial and seen != set(expected):
        raise ValueError('Missing test@3 attempts')
    return rows


def grade_epoch(job, task, epoch, panel, panel_dir, plan, judge=None, check_stop=lambda: None):
    directory = epoch_dir(job, task, epoch)
    responses, expected = completed_generation(directory, panel, epoch)
    bind_output(directory / 'grades', {'protocol': PROTOCOL, 'suite_sha256': file_hash(job / 'suite/plan.json'),
                'responses_sha256': file_hash(directory / 'generation/responses.jsonl'),
                'image': plan['image'] if task == 'livecodebench' else None,
                'judge': read_json(job / 'suite/judge.json') if task == 'livecodebench' else None})
    if (directory / 'grades/complete.json').exists():
        return validated_grades(directory, panel, epoch)
    done = {r['sample_id']: r for r in validated_grades(directory, panel, epoch, partial=True)}
    for response in responses:
        check_stop()
        sid = response['sample_id']
        if sid in done:
            continue
        q = expected[sid]
        result = grade_answer(response, q, read_json(panel_dir / q['reference_file']), judge)
        result.update(original_sample_id=q['original_sample_id'], attempt=q['attempt'])
        if result.get('grading_error') is not None or type(result['correct']) is not bool:
            append_jsonl(directory / 'grades/errors.jsonl', result)
            raise RuntimeError(f'Grading failed for {sid}: {result.get("grading_error")}; response retained for retry')
        append_jsonl(directory / 'grades/graded.jsonl', result)
        done[sid] = result
        print(f'grade {task} epoch={epoch} {len(done)}/{len(expected)} try={q["attempt"]} correct={result["correct"]}', flush=True)
    write_json(directory / 'grades/complete.json', {'samples': len(expected),
               'graded_sha256': file_hash(directory / 'grades/graded.jsonl'),
               'responses_sha256': file_hash(directory / 'generation/responses.jsonl')})
    return list(done.values())


def summarize(rows, panel, epoch):
    by_id = {r['sample_id']: r for r in rows}
    expected = attempts(panel)
    if len(rows) != len(expected) or set(by_id) != {q['sample_id'] for q in expected}:
        raise ValueError('Three distinct graded attempts are required for every question')
    samples = []
    for q in panel:
        trials = [by_id[f'{q["sample_id"]}:try-{a}'] for a in (1, 2, 3)]
        if any(type(r['correct']) is not bool for r in trials):
            raise ValueError('Unresolved grading error')
        samples.append({'epoch': epoch, 'task': q['task'], 'sample_id': q['sample_id'],
                        'question': q['question'], 'gold_answer': q['gold_answer'],
                        'source': q['source'], 'first_correct_attempt': next((r['attempt'] for r in trials if r['correct']), None),
                        'test_at_1': trials[0]['correct'], 'test_at_2': any(r['correct'] for r in trials[:2]),
                        'test_at_3': any(r['correct'] for r in trials), 'attempts': trials})
    summary = {'epoch': epoch, 'task': panel[0]['task'], 'questions': len(panel), 'attempts': len(rows)}
    for k in (1, 2, 3):
        summary[f'correct_at_{k}'] = sum(s[f'test_at_{k}'] for s in samples)
        summary[f'accuracy_at_{k}'] = summary[f'correct_at_{k}'] / len(samples)
    summary.update(mean_generated_tokens=sum(r['generated_tokens'] for r in rows) / len(rows),
                   normal_end_rate=sum(r['normal_chat_end'] for r in rows) / len(rows),
                   eos_end_rate=sum(r['ended_with_eos'] for r in rows) / len(rows),
                   length_limit_rate=sum(r['length_truncated'] for r in rows) / len(rows),
                   extraction_rate=sum(r['extractable'] for r in rows) / len(rows),
                   first_correct_attempt_counts=dict(Counter(str(s['first_correct_attempt']) for s in samples)))
    return summary, samples


def report(job, task, epochs, panel):
    """Rebuild partial/final benchmark report from fully committed epoch grades only."""
    summaries, samples, evidence = [], [], {}
    pending_seen = False
    for epoch in epochs:
        directory = epoch_dir(job, task, epoch)
        if not (directory / 'grades/complete.json').exists():
            pending_seen = True
            continue
        if pending_seen:
            raise ValueError('Completed epochs must form the ascending scheduled prefix')
        rows = validated_grades(directory, panel, epoch)
        summary, items = summarize(rows, panel, epoch)
        summaries.append(summary)
        samples.extend(items)
        for name in ('generation/identity.json', 'generation/responses.jsonl', 'generation/complete.json',
                     'grades/identity.json', 'grades/graded.jsonl', 'grades/complete.json'):
            evidence[f'epoch-{epoch:03d}/{name}'] = file_hash(directory / name)
    out = job / task / 'report'
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'summary.json', {'task': task, 'metric': 'test@3: at least one correct answer among three independent attempts',
               'scheduled_epochs': epochs, 'completed_epochs': [s['epoch'] for s in summaries], 'rows': summaries})
    write_jsonl(out / 'samples.jsonl', samples)
    csv_text = io.StringIO(newline='')
    columns = ['epoch','questions','attempts','correct_at_1','accuracy_at_1','correct_at_2','accuracy_at_2',
               'correct_at_3','accuracy_at_3','mean_generated_tokens','normal_end_rate','eos_end_rate','length_limit_rate','extraction_rate']
    writer = csv.DictWriter(csv_text, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(summaries)
    (out / 'accuracy.csv').write_text(csv_text.getvalue(), encoding='utf-8')
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">', f'<title>{escape(task)} test@3</title>',
            '<style>body{max-width:1200px;margin:2em auto;font:16px/1.6 sans-serif}td,th{padding:.5em;border:1px solid #ccc}'
            'table{border-collapse:collapse}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:1em 0}</style>',
            f'<h1>{escape(task)} — test@3</h1><p>三次独立采样中任意一次正确，计为该题正确。没有答案或失败反馈给下一次采样。'
            '每次均最多 8192 token；长度、结束、提取指标按全部采样次数统计。未完成节点不计入。</p>',
            f'<p>完成节点 {len(summaries)}/{len(epochs)}。<a href="accuracy.csv">CSV</a> · '
            '<a href="summary.json">JSON</a> · <a href="samples.jsonl">全部逐题、逐次记录</a></p>',
            '<table><tr><th>epoch</th><th>题数</th><th>首次正确率</th><th>test@2</th><th>test@3</th>'
            '<th>test@3 正确数</th><th>平均 token</th><th>chat_end 结束率</th><th>截断率</th><th>提取率</th></tr>']
    for s in summaries:
        html.append(f'<tr><td>{s["epoch"]}</td><td>{s["questions"]}</td>' +
                    ''.join(f'<td>{s[k]:.2%}</td>' for k in ('accuracy_at_1','accuracy_at_2','accuracy_at_3')) +
                    f'<td>{s["correct_at_3"]}</td><td>{s["mean_generated_tokens"]:.1f}</td>' +
                    ''.join(f'<td>{s[k]:.2%}</td>' for k in ('normal_end_rate','length_limit_rate','extraction_rate')) + '</tr>')
    html.append('</table><h2>逐题与全部回答</h2>')
    for s in samples:
        html.append(f'<details><summary>epoch {s["epoch"]} · {escape(s["sample_id"])} · '
                    f'首次正确尝试：{s["first_correct_attempt"]}</summary><h3>题目</h3><pre>{escape(s["question"])}</pre>'
                    f'<h3>参考答案</h3><pre>{escape(str(s["gold_answer"]))}</pre>')
        for r in s['attempts']:
            html.append(f'<details><summary>尝试 {r["attempt"]} · 正确 {r["correct"]} · {r["generated_tokens"]} tokens · '
                        f'{escape(r["stop_reason"])}</summary><p>seed={r["seed"]}</p>'
                        f'<h4>提取答案</h4><pre>{escape(str(r["extracted_answer"]))}</pre>'
                        f'<h4>完整回答</h4><pre>{escape(r["raw_response"])}</pre></details>')
        html.append('</details>')
    (out / 'report.html').write_text('\n'.join(html) + '</html>\n', encoding='utf-8')
    write_json(out / 'manifest.json', {'suite_sha256': file_hash(job / 'suite/plan.json'), 'evidence': evidence,
               'files': {n: file_hash(out / n) for n in ('summary.json','samples.jsonl','accuracy.csv','report.html')}})
    return len(summaries) == len(epochs)
