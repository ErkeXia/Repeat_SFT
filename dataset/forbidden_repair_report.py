"""Standalone HTML and machine-readable before/after evidence for the repair pilot."""
from __future__ import annotations

from collections import Counter
import csv
import html
import io
import json

from dataset.action_annotation import atomic_text
from dataset.forbidden_repair import load_job, result_record
from recipe.common import iter_jsonl, now, read_json, write_json, write_jsonl


def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def escaped(value):
    return html.escape(str(value))


def details(title, value):
    text = value if isinstance(value, str) else pretty(value)
    return f'<details><summary>{escaped(title)}</summary><pre>{escaped(text)}</pre></details>'


def step_changes(result):
    before = result['original_annotation']['steps']
    candidate = result['annotation']
    after = candidate['steps'] if candidate and isinstance(candidate.get('steps'), list) else []
    changes = []
    for i in range(max(len(before), len(after))):
        old = before[i] if i < len(before) else None
        new = after[i] if i < len(after) else None
        old_desc = old.get('desc') if isinstance(old, dict) else None
        new_desc = new.get('desc') if isinstance(new, dict) else None
        changes.append({'custom_id': result['custom_id'], 'question_id': result['question_id'],
                        'position': i+1, 'flagged': i+1 in result['flagged_step_ids'],
                        'before': old, 'after': new, 'changed': old != new if candidate else None,
                        'before_words': len(old_desc.split()) if isinstance(old_desc, str) else None,
                        'after_words': len(new_desc.split()) if isinstance(new_desc, str) else None,
                        'before_errors': [e for e in result['original_description_errors'] if e['step_id'] == i+1],
                        'after_errors': [e for e in result['description_errors'] if e['step_id'] == i+1]})
    return changes


def report(out, plan=None):
    plan = plan or load_job(out)
    config = read_json(out / 'setup/config.json')
    samples = list(iter_jsonl(out / 'setup/samples.jsonl'))
    requests = {r['custom_id']: r for r in iter_jsonl(out / 'setup/requests.jsonl')}
    results, changes = [], []
    for row in samples:
        path = out / 'raw' / f'{row["custom_id"]}.json'
        result = result_record(row, read_json(path) if path.exists() else None, plan['labels'], out)
        results.append(result)
        changes.extend(step_changes(result))
    received = [r for r in results if r['received']]
    repaired = [r for r in results if r['resolved']]
    codes, terms = Counter(), Counter()
    for result in received:
        codes.update({e['code'] for e in result['description_errors']})
        terms.update({word.lower() for e in result['description_errors'] if e['code'] == 'forbidden_terms'
                      for word in e.get('found', [])})
    summary = {'created_at': now(), 'eligible_questions': plan['eligible_questions'], 'selected': len(samples),
               'received': len(received), 'pending': len(samples)-len(received), 'repaired': len(repaired),
               'invalid_received': len(received)-len(repaired),
               'repair_rate_of_received': len(repaired)/len(received) if received else None,
               'api_error_questions': sum(bool(r.get('provider_error')) or r.get('http_status') != 200 for r in received),
               'structure_error_questions': sum(bool(r['structure_errors']) for r in received),
               'protected_field_change_questions': sum(bool(r['repair_guard_errors']) for r in received),
               'description_error_questions': sum(bool(r['description_errors']) for r in received),
               'description_error_question_counts': dict(codes), 'remaining_forbidden_question_counts': dict(terms),
               'flagged_steps': sum(len(r['flagged_step_ids']) for r in results),
               'model': config['model'], 'enable_thinking': config['enable_thinking'],
               'thinking_budget': config.get('thinking_budget'), 'max_tokens': config['max_tokens'],
               'seed': plan['request']['seed'], 'validation_rules': plan['validation_rules'],
               'limitations': 'Passing automatic checks is not a semantic-fidelity judgment. '
                              'Bare-verb style, domain neutrality beyond the forbidden list, and preservation '
                              'of structural meaning require human review. Error categories can overlap. '
                              'Only complete stop responses with unchanged protected fields are accepted.'}
    directory = out / 'report'
    directory.mkdir(exist_ok=True)
    write_json(directory / 'summary.json', summary)
    write_jsonl(directory / 'predictions.jsonl', results)
    write_jsonl(directory / 'step_changes.jsonl', changes)
    write_jsonl(directory / 'repaired_annotations.jsonl', [
        {'question_id': r['question_id'], 'custom_id': r['custom_id'], 'source_custom_id': r['source_custom_id'],
         'row_index': r['row_index'], 'question': r['question'], 'response': r['response'],
         **r['annotation'], 'repair_raw_file': r['raw_file']} for r in repaired])
    write_jsonl(directory / 'needs_review.jsonl', [r for r in results if not r['resolved']])
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['question_id', 'position', 'flagged', 'changed', 'action_before', 'action_after',
                     'desc_before', 'desc_after', 'words_before', 'words_after', 'errors_after'])
    for change in changes:
        old, new = change['before'], change['after']
        old = old if isinstance(old, dict) else {}
        new = new if isinstance(new, dict) else {}
        writer.writerow([change['question_id'], change['position'], change['flagged'], change['changed'],
                         old.get('action'), new.get('action'), old.get('desc'), new.get('desc'),
                         change['before_words'], change['after_words'], pretty(change['after_errors'])])
    atomic_text(directory / 'step_changes.csv', buffer.getvalue())
    cards, index = [], []
    for number, result in enumerate(results, 1):
        status = '已修复' if result['resolved'] else '仍不合格' if result['received'] else '等待响应'
        index.append(f'<li><a href="#q{number}">{number}. row {escaped(result["row_index"])} — {status}</a></li>')
        rows = []
        for change in step_changes(result):
            old, new = change['before'], change['after']
            old = old if isinstance(old, dict) else {}
            new = new if isinstance(new, dict) else {}
            def cell(step, words, errors):
                return (f'<b>{escaped(step.get("action", "—"))}</b>'
                        f'<p class="desc">{escaped(step.get("desc", "—"))}</p>'
                        f'<small>{escaped(words)} words</small>'
                        + (f'<pre class="error">{escaped(pretty(errors))}</pre>' if errors else ''))
            flag = '允许修改' if change['flagged'] else '必须原样保留'
            changed = '已变化' if change['changed'] else '未变化' if change['changed'] is False else '未返回'
            rows.append(f'<tr><td>{change["position"]}<br>{flag}<br>{changed}</td>'
                        f'<td>{cell(old, change["before_words"], change["before_errors"])}</td>'
                        f'<td>{cell(new, change["after_words"], change["after_errors"])}</td></tr>')
        issues = {'structure_errors': result['structure_errors'], 'repair_guard_errors': result['repair_guard_errors'],
                  'description_errors': result['description_errors'], 'provider_error': result.get('provider_error')}
        metadata = {k: result.get(k) for k in ('finish_reason', 'returned_model', 'usage', 'raw_file')}
        cards.append(f'<section id="q{number}"><h2>{number}. row {escaped(result["row_index"])} — {status}</h2>'
                     f'<p>Question ID: <code>{escaped(result["question_id"])}</code></p>'
                     + details('题目与完整参考解答', {'question': result['question'], 'response': result['response']})
                     + f'<table><thead><tr><th>步骤位置</th><th>修复前</th><th>修复后（失败候选也保留）</th></tr></thead>'
                       f'<tbody>{"".join(rows)}</tbody></table>'
                     + details('完整校验结果', issues) + details('模型、停止原因和 token 用量', metadata)
                     + details('完整请求（system prompt + 原 steps + 精准报错）', requests[result['custom_id']]['body'])
                     + details('原 annotation 完整文本', result['original_content'])
                     + details('模型完整回复正文 content', result['content'] or '')
                     + details('模型返回的完整 reasoning_content（平台未返回则为空）', result['reasoning_content'] or '')
                     + details('原始 API 返回记录', result['raw_response']) + '</section>')
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>仅禁词修复试跑报告</title><style>'
                'body{font:16px/1.6 system-ui,sans-serif;max-width:1450px;margin:32px auto;padding:0 20px;background:#f4f6f9;color:#172332}'
                'section{background:white;padding:24px;margin:24px 0;border:1px solid #d8dfe7;border-radius:10px}'
                'table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{padding:12px;border:1px solid #d8dfe7;vertical-align:top;overflow-wrap:anywhere}'
                'th:first-child{width:110px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f3f6;padding:12px;font-size:13px}'
                'details{margin:14px 0}summary{cursor:pointer;font-weight:600}.desc{white-space:pre-wrap}.error{color:#922b21}'
                'a{color:#13589d}code{overflow-wrap:anywhere}small{color:#556476}</style>'
                '<h1>仅禁词修复试跑报告</h1>'
                f'<p>候选池 {summary["eligible_questions"]} 题；抽取 {summary["selected"]} 题；'
                f'已返回 {summary["received"]}，修复通过 {summary["repaired"]}，'
                f'仍不合格 {summary["invalid_received"]}，等待 {summary["pending"]}。</p>'
                f'<p>模型 {escaped(config["model"])}；thinking={config["enable_thinking"]}；'
                f'max_tokens={config["max_tokens"]}；seed={summary["seed"]}。</p>'
                '<p>通过表示自动校验通过；逻辑框架、语义是否保持请对照逐步骤检查。错误类型可重叠。'
                '本报告包含全部选中题目的文本及完整回复，可单独下载。原始流片段保存在 attempts/ 中。</p>'
                + details('汇总数据和校验规则', summary) + f'<ol>{"".join(index)}</ol>' + ''.join(cards) + '</html>')
    atomic_text(directory / 'report.html', document)
    print(f'REPAIR {summary["received"]}/{summary["selected"]}; repaired={summary["repaired"]}; '
          f'invalid={summary["invalid_received"]}; pending={summary["pending"]}; {directory / "report.html"}', flush=True)
    return summary
