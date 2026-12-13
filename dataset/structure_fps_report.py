"""MATH500 Pass@4 reports and portable two-machine comparison. No GPU dependencies."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.base_pass4 import ATTEMPTS, summarize
from dataset.curated_benchmark_report import STYLE, atomic_text, csv_file
from recipe.common import digest, read_json, write_json, write_jsonl

PROTOCOL = 'structure-fps-math500-pass4-v1'
PARTS = {1: ['k04-m80', 'k08-m40'], 2: ['k16-m20', 'k32-m10']}
EPOCHS = [30, 1, 3, 5, 7, 9, 13, 19, 25]
QUESTIONS = 128


def schedule(part):
    return [(group, epoch) for group in PARTS[part] for epoch in EPOCHS]


def page(title):
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title>{STYLE}<style>body{{max-width:1450px}}'
            'thead th{white-space:nowrap}strong{color:#00665d}summary{cursor:pointer}'
            'tbody tr:hover{background:#f0f9f8}td{white-space:nowrap}</style><body>'
            f'<h1>{escape(title)}</h1>'
            '<p>每题独立采样四次，任意一次正确即通过 Pass@4。Pass@1–3 按四次结果中所有等大小子集估计。'
            '首次正确率只看第一次。长度、结束和提取率按全部回答统计，EOS 包括聊天结束符和 Base EOS。</p>')


def metrics(rows, links=False):
    headers = ['配置', 'Epoch', '题数', '首次正确率', 'Pass@1', 'Pass@2', 'Pass@3', 'Pass@4',
               '通过题数', '平均 token', 'EOS 率', 'Chat end 率', '截断率', '提取率', '答对 0/1/2/3/4 次的题数']
    table = ['<div class="scroll"><table><thead><tr>', *(f'<th>{h}</th>' for h in headers), '</tr></thead><tbody>']
    for r in sorted(rows, key=lambda row: (row['epoch'], row['group'])):
        group, epoch = escape(r['group']), r['epoch']
        label = f'<a href="../{group}/epoch-{epoch:03d}/report/report.html">{epoch}</a>' if links else str(epoch)
        values = [group, label, r['completed_questions'], f"{r['first_attempt_accuracy']:.2%}",
                  *(f"{r[f'pass_at_{k}']:.2%}" for k in (1, 2, 3)), f"<strong>{r['pass_at_4']:.2%}</strong>",
                  r['passed_questions'], f"{r['mean_generated_tokens']:.1f}",
                  *(f'{r[field]:.2%}' for field in ('eos_end_rate', 'chat_end_rate', 'length_limit_rate', 'extraction_rate')),
                  ' / '.join(str(r['correct_attempt_histogram'][str(n)]) for n in range(5))]
        table.append('<tr>' + ''.join(f'<td>{value}</td>' for value in values) + '</tr>')
    return ''.join(table) + '</tbody></table></div>'


def epoch_report(folder, group, epoch, panel, responses, grades):
    stats, questions = summarize(panel, grades, len(responses))
    if not stats['complete'] or len(responses) != ATTEMPTS * len(panel):
        raise ValueError('An incomplete epoch cannot enter the MATH500 report')
    row = {'group': group, 'epoch': epoch, **stats}
    raw = {r['sample_id']: r for r in responses}
    html = [page(f'MATH500 · {group} · Epoch {epoch}'), metrics([row]),
            '<p><a href="samples.jsonl">逐题记录</a> · <a href="../generation/responses.jsonl">原始回答与 token ID</a>'
            ' · <a href="../grades/graded.jsonl">逐次判分</a></p><h2>题目与四次回答</h2>']
    for i, q in enumerate(questions, 1):
        q.update(group=group, epoch=epoch)
        html.append(f'<details id="{escape(q["sample_id"])}"><summary>第 {i} 题 · 答对 {q["correct_attempts"]}/4 · '
                    f'{escape(q["question"][:90])}</summary><pre>{escape(q["question"])}</pre>'
                    f'<h4>参考答案</h4><pre>{escape(str(q["gold_answer"]))}</pre>')
        for a in q['attempts']:
            a['raw_response'] = raw[a['sample_id']]['raw_response']
            html.append(f'<details><summary>第 {a["attempt"]} 次 · {"正确" if a["correct"] else "错误"} · '
                        f'{a["generated_tokens"]} tokens · {escape(a["stop_reason"])}</summary>'
                        f'<p>seed={a["seed"]} · {escape(a["extraction_method"])}</p>'
                        f'<h4>提取答案</h4><pre>{escape(str(a["extracted_answer"]))}</pre>'
                        f'<h4>完整回答</h4><pre>{escape(a["raw_response"])}</pre></details>')
        html.append('</details>')
    write_jsonl(folder / 'samples.jsonl', questions)
    write_json(folder / 'summary.json', row)
    atomic_text(folder / 'report.html', ''.join(html) + '</body></html>\n')
    return row


def overview(out, parts, common, rows, sources):
    """Only completed nodes enter rows. Keep the comparison small enough to copy between VMs."""
    groups = [g for p in parts for g in PARTS[p]]
    expected = [pair for p in parts for pair in schedule(p)]
    if [(r['group'], r['epoch']) for r in rows] != expected[:len(rows)]:
        raise ValueError('Results must follow the scheduled group and epoch order')
    n = common['questions']
    if any(not r['complete'] or r['completed_questions'] != n or r['graded_attempts'] != n * ATTEMPTS
           or r['generated_attempts'] != n * ATTEMPTS or r['pass_at_4'] != r['passed_questions'] / n for r in rows):
        raise ValueError('Incomplete or inconsistent Pass@4 totals')
    title = 'MATH500 · Pass@4 · ' + (f'Part {parts[0]}' if len(parts) == 1 else '四组对比')
    summary = {'protocol': PROTOCOL, 'parts': parts, 'groups': groups, 'epochs': EPOCHS, 'common': common,
               'complete': len(rows) == len(expected), 'sources': sources, 'rows': rows}
    write_json(out / 'summary.json', {**summary, 'summary_sha256': digest(summary)})
    csv_file(out / 'accuracy.csv', [{**{k: v for k, v in row.items() if k != 'correct_attempt_histogram'},
              **{f'correct_{k}_times': v for k, v in row['correct_attempt_histogram'].items()}} for row in rows])
    html = [page(title), f'<p>已完成 {len(rows)}/{len(expected)} 个节点 · 每组 {n} 道固定题 · '
            f'执行顺序 {" → ".join(map(str, EPOCHS))}。下表按 epoch 升序排列。</p>',
            '<p><a href="summary.json">汇总 JSON</a> · <a href="accuracy.csv">指标 CSV</a></p>',
            '<h2>Pass@4 对比</h2><div class="scroll"><table><thead><tr><th>Epoch</th>',
            *(f'<th>{g}</th>' for g in groups), '</tr></thead><tbody>']
    lookup = {(r['group'], r['epoch']): r for r in rows}
    for epoch in sorted(EPOCHS):
        html.append(f'<tr><td>{epoch}</td>')
        for group in groups:
            r = lookup.get((group, epoch))
            html.append(f'<td>{r["pass_at_4"]:.2%} ({r["passed_questions"]}/{n})</td>' if r else '<td>待完成</td>')
        html.append('</tr>')
    html.append('</tbody></table></div><h2>逐节点指标</h2>')
    html.append('<p>点击 Epoch 查看每道题的四次回答。</p>' if len(parts) == 1
                else '<p>逐题回答保存在对应机器的分组报告中。</p>')
    html.append(metrics(rows, links=len(parts) == 1))
    for part, src in sources.items():
        html.append(f'<p>Part {escape(part)} · {escape(src["gpu"])} · 评测计划 {escape(src["plan_sha256"][:12])}</p>')
    atomic_text(out / 'report.html', ''.join(html) + '</body></html>\n')
    return summary


def merge(paths, out):
    """Combine just the two small completed summaries, without models or the training dataset."""
    parts = {}
    for path in paths:
        data = read_json(path)
        if data.pop('summary_sha256', None) != digest(data) or data['protocol'] != PROTOCOL:
            raise ValueError(f'Changed or incompatible summary: {path}')
        if data['parts'] not in ([1], [2]) or not data['complete'] or data['epochs'] != EPOCHS:
            raise ValueError(f'Expected a complete single-part summary: {path}')
        part = data['parts'][0]
        if [(r['group'], r['epoch']) for r in data['rows']] != schedule(part):
            raise ValueError(f'Incomplete schedule: {path}')
        parts[part] = data
    if set(parts) != {1, 2} or parts[1]['common'] != parts[2]['common']:
        raise ValueError('Need distinct parts with identical MATH500 panel, Base, training and evaluation settings')
    left, right = (parts[p]['sources'][str(p)] for p in (1, 2))
    if any(left[k] != right[k] for k in ('prompts_sha256', 'eos_id', 'end_id', 'math_verify')):
        raise ValueError('Different prompt tokens, stop tokens or math-verify versions across machines')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Choose a new output directory: {out}')
    return overview(out, [1, 2], parts[1]['common'], parts[1]['rows'] + parts[2]['rows'],
                    {**parts[1]['sources'], **parts[2]['sources']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merge', type=Path, nargs=2, required=True, metavar=('PART1_JSON', 'PART2_JSON'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    merge(args.merge, args.out)
    print(f"Four configurations complete: {(args.out / 'report.html').resolve()}")
