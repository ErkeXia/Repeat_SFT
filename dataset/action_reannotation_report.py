"""Merge inherited valid annotations and one-pass successes; explain every remaining failure."""
from collections import Counter
import csv
import html
import io
import json

from dataset.action_annotation import atomic_text
from dataset.action_reannotation import collected, load_plan
from recipe.common import digest, file_hash, iter_jsonl, now, write_json, write_jsonl

REASON_LABELS = {'api_error': 'API 请求错误', 'incomplete_response': '截断或异常结束',
                 'structure_error': 'JSON、字段、action 或步骤 ID 错误', 'forbidden_terms': '含禁词',
                 'word_count': '描述为空或超过 50 词', 'formula_or_number': '含数字、公式或运算符',
                 'single_sentence': '单句或标点格式错误', 'narrator_reference': '含禁止的叙述表达',
                 'unresolved': '模型返回 unresolved', 'missing_response': 'Batch 终止后仍缺少响应'}


def detail_record(row, result):
    return {**{k: row.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')},
            **result, 'annotation_passes': 1, 'description_repairs': 0,
            'previous_invalid_record': row, 'previous_record_sha256': digest(row),
            'previous_record_snapshot': 'setup/samples.jsonl'}


def accepted_record(row, result, out):
    return {**{k: row.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')},
            **result['annotation'], 'content': result['content'], 'acceptance_group': 'reannotated_valid',
            'source_run': str(out), 'annotation_passes': 1, 'description_repairs': 0,
            'returned_model': result.get('returned_model'), 'raw_file': result.get('raw_file'),
            'previous_record_snapshot': 'setup/samples.jsonl', 'previous_record_sha256': digest(row)}


def report(out, plan=None):
    plan = plan or load_plan(out)
    rows, results, complete = collected(out, plan)
    previous = list(iter_jsonl(out / 'setup/previous_valid.jsonl'))
    previous = [{**r, 'source_run': r.get('source_run', plan['request']['source'])} for r in previous]
    counts = Counter(r['status'] for r in results)
    merged = previous + [accepted_record(row, result, out) for row, result in zip(rows, results) if result['resolved']]
    details = [detail_record(row, result) for row, result in zip(rows, results)]
    invalid = [r for r in details if r['status'] == 'invalid']
    pending = [r for r in details if r['status'] == 'pending']
    ids = [r['question_id'] for r in merged+invalid+pending]
    if (len(previous) != plan['previous_valid'] or len(ids) != len(set(ids)) or len(ids) != plan['total_questions']
            or any(not r['invalid_reasons'] for r in invalid) or complete and pending):
        raise ValueError('Merge must contain every question exactly once, and every invalid needs a reason')
    reasons = Counter(code for r in invalid for code in {e['code'] for e in r['failure_details']})
    origins = Counter(r['acceptance_group'] for r in merged)
    summary = {'created_at': now(), 'complete': complete, 'questions': plan['total_questions'],
               'previous_valid': len(previous), 'selected_for_reannotation': len(rows),
               'received': sum(r['received'] for r in results), 'newly_valid_after_reannotation': counts['valid'],
               'valid_total': len(merged), 'invalid_total': len(invalid), 'pending_total': len(pending),
               'valid_by_origin': dict(origins), 'invalid_reason_question_counts': dict(reasons),
               'annotation_passes': 1, 'description_repairs': 0, 'validation_rules': plan['validation_rules'],
               'counting_notes': 'Only the source invalid set is reannotated once. Pending results are separate. '
                                 'Failure categories may overlap. All resolved and unresolved source questions '
                                 'are retained exactly once across valid/invalid/pending exports.',
               'limitations': 'Automatic validity does not verify semantic faithfulness or segmentation quality.'}
    folder, exports = out / 'report', out / 'exports'
    folder.mkdir(exist_ok=True)
    exports.mkdir(exist_ok=True)
    write_jsonl(exports / 'valid_annotations.jsonl', merged)
    write_jsonl(exports / 'new_valid_annotations.jsonl', (r for r in merged if r['acceptance_group'] == 'reannotated_valid'
                                                       and r['source_run'] == str(out)))
    write_jsonl(exports / 'invalid_annotations.jsonl', invalid)
    write_jsonl(exports / 'pending_annotations.jsonl', pending)
    write_jsonl(folder / 'predictions.jsonl', details)
    write_json(folder / 'summary.json', summary)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['question_id', 'custom_id', 'row_index', 'status', 'reason_codes', 'invalid_reasons', 'finish_reason'])
    for r in details:
        writer.writerow([r['question_id'], r['custom_id'], r.get('row_index'), r['status'],
                         '|'.join(sorted({e['code'] for e in r['failure_details']})),
                         ' | '.join(r['invalid_reasons']), r.get('finish_reason')])
    atomic_text(folder / 'reannotation_index.csv', buffer.getvalue())
    explanations = []
    for r in invalid:
        explanations.append(f'question_id={r["question_id"]}; row_index={r.get("row_index")}\n'
                            + '\n'.join('- '+reason for reason in r['invalid_reasons']))
    atomic_text(folder / 'invalid_reasons.txt', '\n\n'.join(explanations)+'\n')
    names = ('valid_annotations.jsonl', 'new_valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl')
    write_json(exports / 'manifest.json', {'protocol': 'actions15-reannotated-valid-invalid-v1', 'parent_job_id': plan['job_id'],
               'created_at': now(), 'complete': complete, 'source_run': plan['request']['source'],
               'questions': plan['total_questions'], 'valid_total': len(merged), 'invalid_total': len(invalid),
               'pending_total': len(pending), 'files': {name: file_hash(exports / name) for name in names}})
    esc = lambda value: html.escape(str(value))
    def block(title, value):
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, indent=2)
        return f'<details><summary>{esc(title)}</summary><pre>{esc(value)}</pre></details>'
    reason_rows = ''.join(f'<tr><td>{esc(REASON_LABELS.get(k, k))}</td><td>{v}</td></tr>' for k, v in reasons.most_common())
    cases = []
    for r in invalid:
        cases.append(f'<section><h2>row {esc(r.get("row_index"))}</h2><p>{esc(r["question_id"])}</p><ul>'
                     + ''.join(f'<li>{esc(reason)}</li>' for reason in r['invalid_reasons']) + '</ul>'
                     + block('精确错误（含步骤位置和禁词）', r['failure_details'])
                     + block('原题', r['question']) + block('完整参考解答', r['response'])
                     + block('新标注完整回复 content', r.get('content'))
                     + block('平台返回的完整 reasoning_content', r.get('reasoning_content'))
                     + block('完整原始 API 返回', r.get('raw_response'))
                     + block('Batch 状态及平台错误', r.get('batch_state')) + '</section>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>剩余 invalid 重新标注报告</title>'
            '<style>body{font:16px/1.65 system-ui;max-width:1200px;margin:30px auto;padding:0 20px}'
            'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd4df;padding:10px}'
            'section{border-top:2px solid #cbd4df;margin-top:30px;padding:16px 0}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:14px}'
            'details{margin:12px 0}summary{cursor:pointer;font-weight:600}</style>'
            '<h1>剩余 invalid：重新标注一次，不做修复</h1>'
            f'<p>{"已完成" if complete else "进行中"}：原有 valid {len(previous)}；重新标注 {len(rows)} 题；'
            f'新增 valid {counts["valid"]}。</p><p><b>合并 valid {len(merged)}，invalid {len(invalid)}</b>，'
            f'pending {len(pending)}；总计 {plan["total_questions"]}。</p>'
            '<p>下面逐题列出所有仍 invalid 的新回复和精确原因。错误类型按题去重，不同类型可以重叠。'
            '通过自动校验不代表逻辑框架已经人工确认。</p>'
            f'<table><thead><tr><th>失败类型</th><th>题数</th></tr></thead><tbody>{reason_rows}</tbody></table>'
            '<p><a href="../exports/valid_annotations.jsonl">合并 valid 合集</a> · '
            '<a href="../exports/invalid_annotations.jsonl">全部 invalid</a> · '
            '<a href="invalid_reasons.txt">逐题原因文本</a> · <a href="reannotation_index.csv">逐题索引</a></p>'
            + block('完整汇总数据', summary) + ''.join(cases) + '</html>')
    atomic_text(folder / 'report.html', page)
    print(f'{"FINAL" if complete else "PROGRESS"} valid={len(merged)}; invalid={len(invalid)}; '
          f'pending={len(pending)}; newly_valid={counts["valid"]}; total={plan["total_questions"]}; '
          f'{folder / "report.html"}', flush=True)
    return summary
