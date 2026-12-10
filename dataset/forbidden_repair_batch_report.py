"""Complete valid/invalid exports and an auditable summary of the two-pass repair."""
from collections import Counter
import csv
import html
import io
import json

from dataset.action_annotation import atomic_text
from dataset.forbidden_repair_batch import ORIGINS, current_view, load_plan
from recipe.common import digest, file_hash, now, write_json, write_jsonl


def record(state):
    source = state['source']
    return {**{k: source.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')},
            'status': state['status'], 'resolved': state['resolved'], 'origin_category': state['origin_category'],
            'annotation': state['annotation'], 'content': state['content'],
            'initial_annotation': source['annotation'], 'initial_group': source['partition_group'],
            'initial_validation_errors': source['validation_errors'],
            'description_errors': state['description_errors'], 'structure_errors': state['structure_errors'],
            'repair_guard_errors': state['repair_guard_errors'], 'last_round': state['last_round'],
            'invalid_group': state['invalid_group'] if state['status'] == 'invalid' else None,
            'source_snapshot': 'setup/samples.jsonl', 'source_record_sha256': digest(source),
            'repair_history': state['history']}


def valid_record(state):
    source = state['source']
    return {**{k: source.get(k) for k in ('custom_id', 'question_id', 'sample_id', 'row_index', 'question', 'response')},
            **state['annotation'], 'acceptance_group': state['origin_category'], 'repair_round': state['last_round'],
            'content': state['content'], 'source_snapshot': 'setup/samples.jsonl',
            'source_record_sha256': digest(source), 'repair_evidence': [
                {'round': h['round'], 'directory': h['round_directory'], 'raw_file': h['result']['raw_file'],
                 'resolved': h['result']['resolved']} for h in state['history']]}


def report(out, plan=None):
    plan = plan or load_plan(out)
    states, rounds, complete = current_view(out, plan)
    ids = [s['source']['question_id'] for s in states]
    if len(ids) != len(set(ids)) or len(ids) != plan['questions']:
        raise ValueError('Cannot publish a merged dataset with duplicate/missing questions')
    counts = Counter(s['status'] for s in states)
    origins = Counter(s['origin_category'] for s in states if s['resolved'])
    groups = Counter(s['invalid_group'] for s in states if s['status'] == 'invalid')
    errors, forbidden = Counter(), Counter()
    for s in states:
        if s['status'] != 'invalid':
            continue
        errors.update({e['code'] for e in s['description_errors']})
        forbidden.update({term.lower() for e in s['description_errors'] if e['code'] == 'forbidden_terms'
                          for term in e.get('found', [])})
    if (counts['valid'] + counts['invalid'] + counts['pending'] != plan['questions']
            or sum(origins.values()) != counts['valid'] or set(origins) - set(ORIGINS)):
        raise ValueError('Invalid merge accounting')
    if complete and counts['pending']:
        raise ValueError('Complete export still contains pending questions')
    summary = {'created_at': now(), 'complete': complete, 'questions': plan['questions'],
               'valid_total': counts['valid'], 'invalid_total': counts['invalid'], 'pending_total': counts['pending'],
               'valid_by_origin': {key: origins[key] for key in ORIGINS}, 'origin_basis': plan['origin_basis'],
               'initial_groups': plan['initial_groups'], 'rounds': rounds,
               'newly_repaired': sum(s['resolved'] and s['last_round'] > 0 for s in states),
               'previously_repaired_valid': sum(s['resolved'] and s['last_round'] == 0
                                               and s['origin_category'] == 'repaired_valid' for s in states),
               'invalid_groups': dict(groups), 'invalid_description_error_question_counts': dict(errors),
               'invalid_forbidden_term_question_counts': dict(forbidden.most_common()),
               'validation_rules': plan['validation_rules'],
               'counting_notes': 'One record per original question. The three validity origins are exclusive. '
                                 'Unresolved, missing terminal results and API errors count as invalid. '
                                 'Pending questions are separate until all eligible repair rounds finish.',
               'limitations': 'Automatic validity does not establish semantic fidelity; manually inspect '
                              'the returned descriptions and preserved control-flow structure.'}
    folder, exports = out / 'report', out / 'exports'
    folder.mkdir(exist_ok=True)
    exports.mkdir(exist_ok=True)
    write_jsonl(folder / 'predictions.jsonl', (record(s) for s in states))
    write_jsonl(exports / 'valid_annotations.jsonl', (valid_record(s) for s in states if s['status'] == 'valid'))
    write_jsonl(exports / 'invalid_annotations.jsonl', (record(s) for s in states if s['status'] == 'invalid'))
    write_jsonl(exports / 'pending_annotations.jsonl', (record(s) for s in states if s['status'] == 'pending'))
    index = io.StringIO(newline='')
    writer = csv.writer(index)
    writer.writerow(['question_id', 'custom_id', 'row_index', 'status', 'origin_category', 'last_round',
                     'invalid_group', 'description_error_codes', 'structure_errors', 'repair_guard_errors'])
    for s in states:
        source = s['source']
        writer.writerow([source['question_id'], source['custom_id'], source.get('row_index'), s['status'],
                         s['origin_category'], s['last_round'], s['invalid_group'] if s['status'] == 'invalid' else '',
                         '|'.join(sorted({e['code'] for e in s['description_errors']})),
                         ' | '.join(s['structure_errors']), ' | '.join(s['repair_guard_errors'])])
    atomic_text(folder / 'index.csv', index.getvalue())
    write_json(folder / 'summary.json', summary)
    names = ('valid_annotations.jsonl', 'invalid_annotations.jsonl', 'pending_annotations.jsonl')
    write_json(exports / 'manifest.json', {'protocol': 'actions15-final-valid-invalid-v1',
               'parent_job_id': plan['job_id'], 'created_at': now(), 'complete': complete,
               'questions': plan['questions'], 'valid_total': counts['valid'], 'invalid_total': counts['invalid'],
               'pending_total': counts['pending'], 'files': {name: file_hash(exports / name) for name in names}})
    esc = lambda value: html.escape(str(value))
    origin_labels = {'initial_valid': '原本 valid', 'revalidated_valid': '重新校验后 valid',
                     'repaired_valid': '修改后 valid（含此前已有的修复）'}
    origin_rows = ''.join(f'<tr><td>{origin_labels[k]}</td><td>{origins[k]}</td></tr>' for k in ORIGINS)
    round_rows = ''.join(f'<tr><td>{r["round"]}</td><td>{r["input_questions"]}</td><td>{r["received"]}</td>'
                         f'<td>{r["repaired"]}</td><td>{r["only_forbidden_remaining"]}</td>'
                         f'<td>{r["non_forbidden_failure"]}</td><td>{r["pending"]}</td></tr>' for r in rounds)
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>两轮禁词修复：合并结果</title><style>'
            'body{font:16px/1.7 system-ui;max-width:1100px;margin:32px auto;padding:0 20px}'
            'table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #ccd5de;padding:10px}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:16px}</style>'
            '<h1>两轮禁词修复：合并结果</h1>'
            f'<p>{"已完成" if complete else "进行中，以下为当前统计"}：共 {plan["questions"]} 题，'
            f'<b>valid {counts["valid"]}，invalid {counts["invalid"]}</b>，等待 {counts["pending"]}。</p>'
            f'<table><thead><tr><th>valid 来源</th><th>题数</th></tr></thead><tbody>{origin_rows}</tbody></table>'
            '<p>优先使用旧任务保存的首轮校验对照表区分原本 valid 与放宽规则后 valid；'
            f'本次来源依据：{esc(plan["origin_basis"])}。</p>'
            '<table><thead><tr><th>轮次</th><th>输入</th><th>实际返回</th><th>修复通过</th><th>仅禁词残留</th>'
            f'<th>其他失败（含缺失）</th><th>等待</th></tr></thead><tbody>{round_rows}</tbody></table>'
            '<p>第一轮全部终止并收齐文件后才启动第二轮；第二轮只处理最新结果仍仅有禁词问题的题目。'
            '步骤结构改动、其他描述错误、API/JSON/截断/缺失不自动进入第二轮。第二轮后不再追加第三轮。</p>'
            '<p><a href="../exports/valid_annotations.jsonl">完整 valid 合集</a> · '
            '<a href="../exports/invalid_annotations.jsonl">完整 invalid 合集</a> · '
            '<a href="predictions.jsonl">所有题目及完整修复历史</a> · <a href="index.csv">逐题索引</a></p>'
            '<p>原题、参考解答、初始标注、两轮完整返回及精确报错均保留在 JSONL 和 rounds 目录。'
            '自动通过不代表语义已经人工确认。</p>'
            f'<details><summary>完整统计 JSON</summary><pre>{esc(json.dumps(summary, ensure_ascii=False, indent=2))}</pre></details></html>')
    atomic_text(folder / 'report.html', page)
    print(f'{"FINAL" if complete else "PROGRESS"} valid={counts["valid"]}; invalid={counts["invalid"]}; '
          f'pending={counts["pending"]}; total={plan["questions"]}; {folder / "report.html"}', flush=True)
    return summary
