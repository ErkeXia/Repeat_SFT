"""Merge error-routed annotations and preserve every reply and remaining failure."""
from collections import Counter
import csv
import html
import io
import json

from dataset.action_annotation import atomic_text
from dataset.action_error_routing import current_view, load_plan, reason_codes
from recipe.common import digest, file_hash, iter_jsonl, now, write_json, write_jsonl


def report(out, plan=None):
    plan = plan or load_plan(out)
    states, stages, complete = current_view(out, plan)
    previous = [{**row, 'source_run': row.get('source_run', plan['request']['source'])}
                for row in iter_jsonl(out / 'setup/previous_valid.jsonl')]
    details, added = [], []
    for state in states:
        source, result = state['source'], state['result']
        identity = {k: source.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')}
        history = state['history']
        last_stage = history[-1]['stage_directory'] if history else None
        raw_file = result.get('raw_file')
        if raw_file and last_stage:
            raw_file = last_stage+'/'+raw_file
        record = {**identity, **result, 'status': state['status'], 'route': state['route'],
                  'repair_rounds': sum(h['stage'].startswith('repair-') for h in history),
                  'annotation_passes': sum(h['stage'].startswith('annotation-') for h in history),
                  'source_run': str(out) if history else plan['request']['source'], 'raw_file': raw_file,
                  'history': history, 'previous_invalid_record': source,
                  'previous_record_snapshot': 'setup/samples.jsonl', 'previous_record_sha256': digest(source)}
        details.append(record)
        if state['status'] == 'valid':
            group = {'forbidden_repair': 'repaired_valid', 'formula_reannotation': 'reannotated_valid',
                     'already_valid': 'revalidated_valid'}[state['route']]
            added.append({**identity, **result['annotation'],
                          'content': json.dumps(result['annotation'], ensure_ascii=False),
                          'acceptance_group': group, 'route': state['route'], 'source_run': str(out),
                          'repair_rounds': record['repair_rounds'], 'annotation_passes': record['annotation_passes'],
                          'returned_model': result.get('returned_model'), 'raw_file': raw_file,
                          'routing_evidence': 'report/predictions.jsonl',
                          'previous_record_snapshot': 'setup/samples.jsonl', 'previous_record_sha256': digest(source)})
    invalid = [r for r in details if r['status'] == 'invalid']
    pending = [r for r in details if r['status'] == 'pending']
    merged = previous+added
    rows = merged+invalid+pending
    if (len(previous) != plan['previous_valid'] or len(details) != plan['questions']
            or len(rows) != plan['total_questions'] or len({r['question_id'] for r in rows}) != len(rows)
            or len({r['custom_id'] for r in rows}) != len(rows)
            or any(not r['invalid_reasons'] for r in invalid) or complete and pending):
        raise ValueError('Every source question must appear exactly once; every invalid must have reasons')
    reasons = Counter(code for r in invalid for code in reason_codes(r))
    summary = {'created_at': now(), 'complete': complete, 'questions': plan['total_questions'],
               'previous_valid': len(previous), 'initial_invalid': plan['questions'], 'route_counts': plan['route_counts'],
               'stages': stages, 'newly_valid': len(added),
               'newly_valid_by_route': dict(Counter(r['route'] for r in added)),
               'valid_total': len(merged), 'invalid_total': len(invalid), 'pending_total': len(pending),
               'valid_by_origin': dict(Counter(r['acceptance_group'] for r in merged)),
               'invalid_reason_question_counts': dict(reasons), 'validation_rules': plan['validation_rules'],
               'max_repair_rounds': 2, 'max_annotation_passes': 1,
               'counting_notes': 'Routes are disjoint and frozen from the initial error state. Formula errors take '
                                 'priority over forbidden terms. Error categories can overlap. Newly introduced '
                                 'non-forbidden failures are retained, not automatically sent to another route.',
               'limitations': 'Automatic validity does not verify semantic faithfulness or segmentation quality.'}
    folder, exports = out / 'report', out / 'exports'
    folder.mkdir(exist_ok=True)
    exports.mkdir(exist_ok=True)
    for name, content in {'valid_annotations.jsonl': merged, 'new_valid_annotations.jsonl': added,
                          'invalid_annotations.jsonl': invalid, 'pending_annotations.jsonl': pending}.items():
        write_jsonl(exports / name, content)
    write_jsonl(folder / 'predictions.jsonl', details)
    write_json(folder / 'summary.json', summary)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['question_id', 'row_index', 'route', 'status', 'repair_rounds', 'annotation_passes',
                     'reason_codes', 'invalid_reasons'])
    for r in details:
        writer.writerow([r['question_id'], r.get('row_index'), r['route'], r['status'], r['repair_rounds'],
                         r['annotation_passes'], '|'.join(sorted(reason_codes(r))), ' | '.join(r['invalid_reasons'])])
    atomic_text(folder / 'routing_index.csv', buffer.getvalue())
    atomic_text(folder / 'invalid_reasons.txt', '\n\n'.join(
        f'question_id={r["question_id"]}; row_index={r.get("row_index")}; route={r["route"]}\n'
        + '\n'.join('- '+e for e in r['invalid_reasons']) for r in invalid)+'\n')
    names = ('valid_annotations.jsonl', 'new_valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl')
    write_json(exports / 'manifest.json', {'protocol': 'actions15-error-routed-valid-invalid-v1',
               'parent_job_id': plan['job_id'], 'created_at': now(), 'complete': complete,
               'source_run': plan['request']['source'], 'questions': plan['total_questions'],
               'valid_total': len(merged), 'invalid_total': len(invalid), 'pending_total': len(pending),
               'files': {name: file_hash(exports / name) for name in names}})
    esc = lambda value: html.escape(str(value))
    def block(title, value):
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, indent=2)
        return f'<details><summary>{esc(title)}</summary><pre>{esc(value)}</pre></details>'
    cases = []
    for r in details:
        cases.append(f'<section><h2>row {esc(r.get("row_index"))}: {esc(r["status"])}</h2>'
                     f'<p>{esc(r["question_id"])} · {esc(r["route"])}</p>'
                     + block('当前错误详情（pending 时为上次错误）', r['failure_details'])
                     + block('原题', r['question']) + block('完整参考解答', r['response'])
                     + block('本次处理前的 annotation', r['previous_invalid_record']['routing_initial_result']['annotation'])
                     + block('当前 annotation', r['annotation'])
                     + ''.join(block(f'{h["stage"]}：完整 content、reasoning_content、原始 API 返回及校验', h['result'])
                               for h in r['history']) + '</section>')
    reason_rows = ''.join(f'<tr><td>{esc(k)}</td><td>{v}</td></tr>' for k, v in reasons.most_common())
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>剩余错误分流处理报告</title>'
            '<style>body{font:16px/1.65 system-ui;max-width:1200px;margin:30px auto;padding:0 20px}'
            'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd4df;padding:10px}'
            'section{border-top:2px solid #cbd4df;margin-top:30px;padding:16px 0}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:14px}'
            'details{margin:12px 0}summary{cursor:pointer;font-weight:600}</style>'
            '<h1>禁词修复 / 数字与公式重新标注</h1>'
            f'<p>{"已完成" if complete else "进行中"}：原 valid {len(previous)}；新增 valid {len(added)}。</p>'
            f'<p><b>合并 valid {len(merged)}；invalid {len(invalid)}</b>；pending {len(pending)}；'
            f'总计 {plan["total_questions"]}。</p>'
            '<p>两条处理路径互斥。仅禁词最多修复两轮；数字/公式重新标注一次。其他失败保留并说明原因。'
            '下方展示本次处理涉及的所有题目及每次完整回复。错误类型按题计数，不同类型可能重叠。</p>'
            f'<table><tr><th>仍 invalid 的原因</th><th>题数</th></tr>{reason_rows}</table>'
            '<p><a href="../exports/valid_annotations.jsonl">完整 valid 合集</a> · '
            '<a href="../exports/invalid_annotations.jsonl">所有 invalid</a> · '
            '<a href="invalid_reasons.txt">逐题失败原因</a> · <a href="routing_index.csv">逐题索引</a></p>'
            + block('完整统计', summary) + ''.join(cases) + '</html>')
    atomic_text(folder / 'report.html', page)
    print(f'{"FINAL" if complete else "PROGRESS"} valid={len(merged)}; invalid={len(invalid)}; '
          f'pending={len(pending)}; newly_valid={len(added)}; total={plan["total_questions"]}; {folder / "report.html"}', flush=True)
    return summary
