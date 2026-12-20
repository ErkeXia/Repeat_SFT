"""MATH500 Pass@4 reports and portable multi-machine comparison. No GPU dependencies."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.base_pass4 import ATTEMPTS, summarize
from dataset.curated_benchmark_report import STYLE, atomic_text, csv_file
from dataset.prepare_math500_level5 import SIZE as LEVEL5_SIZE, SUBJECTS
from recipe.common import digest, read_json, write_json, write_jsonl

PROTOCOL = 'structure-fps-math500-pass4-v1'
PARTS = {1: ['k04-m80', 'k08-m40'], 2: ['k16-m20', 'k32-m10']}
A100_K32 = 'a100-k32-m10'
A100_EXTRA = 'a100-extra'
# Shortest mean outputs first in the previous Level 5 run. Each pair is one
# distinct LoRA adapter. A Cartesian product would add two unwanted epoch 30s.
EXTRA_NODES = (
    ('k32-m10', 30), ('k32-m10', 5), ('k16-m20', 30), ('k08-m40', 5), ('k16-m20', 5),
    ('k08-m40', 13), ('k32-m10', 13), ('k04-m80', 13), ('k16-m20', 13), ('k04-m80', 5),
)
LEVEL5_PAIR = {'a100': ['k04-m80', 'k08-m40', 'k32-m10'], '5090': ['k16-m20']}
LEVEL5_JOBS = {**LEVEL5_PAIR, A100_EXTRA: PARTS[1] + PARTS[2]}
JOBS = {**PARTS, A100_K32: ['k32-m10'], **LEVEL5_JOBS}
EPOCHS = [30, 1, 3, 5, 7, 9, 13, 19, 25]
QUESTIONS = 128


def schedule(part):
    if part == A100_EXTRA:
        return list(EXTRA_NODES)
    return [(group, epoch) for group in JOBS[part] for epoch in EPOCHS]


def job_epochs(part):
    return sorted({e for _, e in EXTRA_NODES}) if part == A100_EXTRA else EPOCHS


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


def subject_stats(questions):
    result = {}
    for subject, n in SUBJECTS.items():
        hits = [q['correct_attempts'] for q in questions if q['original']['subject'] == subject]
        if len(hits) != n:
            raise ValueError(f'Incomplete Level 5 subject: {subject}')
        passed = sum(c > 0 for c in hits)
        result[subject] = {'questions': n, 'passed_questions': passed, 'correct_attempts': sum(hits),
                           'pass_at_4': passed / n, 'pass_at_1': sum(hits) / (ATTEMPTS * n)}
    return result


def subject_table(out, rows):
    records = []
    html = ['<h2>各题型 Pass@4</h2><p><a href="by_subject.csv">按题型下载 Pass@1 和 Pass@4</a></p>',
            '<div class="scroll"><table><thead><tr><th>配置</th><th>Epoch</th>',
            *(f'<th>{escape(s)}</th>' for s in SUBJECTS), '</tr></thead><tbody>']
    for row in sorted(rows, key=lambda r: (r['epoch'], r['group'])):
        html.append(f'<tr><td>{escape(row["group"])}</td><td>{row["epoch"]}</td>')
        for subject in SUBJECTS:
            stats = row['by_subject'][subject]
            records.append({'group': row['group'], 'epoch': row['epoch'], 'subject': subject, **stats})
            html.append(f'<td>{stats["pass_at_4"]:.2%} ({stats["passed_questions"]}/{stats["questions"]})</td>')
        html.append('</tr>')
    csv_file(out / 'by_subject.csv', records)
    return ''.join(html) + '</tbody></table></div>'


def epoch_report(folder, group, epoch, panel, responses, grades, *, level5=False):
    stats, questions = summarize(panel, grades, len(responses))
    if not stats['complete'] or len(responses) != ATTEMPTS * len(panel):
        raise ValueError('An incomplete epoch cannot enter the MATH500 report')
    row = {'group': group, 'epoch': epoch, **stats}
    raw = {r['sample_id']: r for r in responses}
    title = 'MATH500 Level 5' if level5 else 'MATH500'
    html = [page(f'{title} · {group} · Epoch {epoch}'), metrics([row])]
    if level5:
        row['by_subject'] = subject_stats(questions)
        html.append(subject_table(folder, [row]))
    html.append('<p><a href="samples.jsonl">逐题记录</a> · <a href="../generation/responses.jsonl">原始回答与 token ID</a>'
                ' · <a href="../grades/graded.jsonl">逐次判分</a></p><h2>题目与四次回答</h2>')
    for i, q in enumerate(questions, 1):
        q.update(group=group, epoch=epoch)
        subject = escape(q['original']['subject']) + ' · ' if level5 else ''
        html.append(f'<details id="{escape(q["sample_id"])}"><summary>第 {i} 题 · {subject}答对 {q["correct_attempts"]}/4 · '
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
    groups = [g for p in parts for g in JOBS[p]]
    level5 = parts[0] in LEVEL5_JOBS
    if level5:
        if (common.get('math500_level') != 5 or common['questions'] != LEVEL5_SIZE
                or common.get('subjects') != SUBJECTS or common['attempts'] != ATTEMPTS):
            raise ValueError('Expected the complete MATH500 Level 5 panel')
        groups.sort()
    extra = parts == [A100_EXTRA]
    epochs = job_epochs(parts[0])
    expected = schedule(parts[0]) if len(parts) == 1 else [(g, e) for g in groups for e in epochs]
    if [(r['group'], r['epoch']) for r in rows] != expected[:len(rows)]:
        raise ValueError('Results must follow the scheduled group and epoch order')
    n = common['questions']
    if any(not r['complete'] or r['completed_questions'] != n or r['graded_attempts'] != n * ATTEMPTS
           or r['generated_attempts'] != n * ATTEMPTS or r['pass_at_4'] != r['passed_questions'] / n for r in rows):
        raise ValueError('Incomplete or inconsistent Pass@4 totals')
    label = '四组对比' if len(parts) > 1 else ('A100 · k32-m10' if parts == [A100_K32] else f'Part {parts[0]}')
    if level5 and len(parts) == 1:
        label = parts[0].upper()
    if extra:
        label = f'A100 补测 · {len(expected)} 个节点 · 采样种子 {common["generation"]["seed"]}'
    title = ('MATH500 Level 5' if level5 else 'MATH500') + ' · Pass@4 · ' + label
    summary = {'protocol': PROTOCOL, 'parts': parts, 'groups': groups, 'epochs': epochs, 'common': common,
               'complete': len(rows) == len(expected), 'sources': sources, 'rows': rows}
    if extra:
        summary['nodes'] = [list(node) for node in expected]
    write_json(out / 'summary.json', {**summary, 'summary_sha256': digest(summary)})
    csv_file(out / 'accuracy.csv', [{**{k: v for k, v in row.items() if k not in ('correct_attempt_histogram', 'by_subject')},
              **{f'correct_{k}_times': v for k, v in row['correct_attempt_histogram'].items()}} for row in rows])
    order = (' → '.join(f'{g} E{e}' for g, e in expected) if extra else ' → '.join(map(str, epochs)))
    html = [page(title), f'<p>已完成 {len(rows)}/{len(expected)} 个节点 · 每组 {n} 道固定题 · '
            f'执行顺序 {order}。下表按 epoch 升序排列。</p>',
            '<p><a href="summary.json">汇总 JSON</a> · <a href="accuracy.csv">指标 CSV</a></p>',
            '<h2>Pass@4 对比</h2><div class="scroll"><table><thead><tr><th>Epoch</th>',
            *(f'<th>{g}</th>' for g in groups), '</tr></thead><tbody>']
    lookup = {(r['group'], r['epoch']): r for r in rows}
    for epoch in sorted(epochs):
        html.append(f'<tr><td>{epoch}</td>')
        for group in groups:
            if (group, epoch) not in expected:
                html.append('<td>未安排</td>')
                continue
            r = lookup.get((group, epoch))
            html.append(f'<td>{r["pass_at_4"]:.2%} ({r["passed_questions"]}/{n})</td>' if r else '<td>待完成</td>')
        html.append('</tr>')
    html.append('</tbody></table></div><h2>逐节点指标</h2>')
    html.append('<p>点击 Epoch 查看每道题的四次回答。</p>' if len(parts) == 1
                else '<p>逐题回答保存在对应机器的分组报告中。</p>')
    html.append(metrics(rows, links=len(parts) == 1))
    if level5:
        html.append(subject_table(out, rows))
    for part, src in sources.items():
        engine = src.get('engine', common['engine'])
        name = part.upper() if part in LEVEL5_JOBS else ('A100' if part == A100_K32 else f'Part {escape(part)}')
        included = '、'.join(src.get('groups', groups))
        html.append(f'<p>{name} · {escape(included)} · {escape(src["gpu"])} · 并发 {engine["max_num_seqs"]} · '
                    f'显存预算 {engine["gpu_memory_utilization"]:.0%} · 评测计划 {escape(src["plan_sha256"][:12])}</p>')
        if src.get('skipped_nodes'):
            html.append(f'<p>Part 2 中已有的 {src["skipped_nodes"]} 个 k32-m10 节点未纳入。'
                        '本表中 k32-m10 的全部结果来自 A100 的独立任务。</p>')
    atomic_text(out / 'report.html', ''.join(html) + '</body></html>\n')
    return summary


def merge(paths, out):
    """Merge a complete Level 5 pair or the original two/three-machine 128-question run."""
    parts = {}
    for path in paths:
        data = read_json(path)
        if data.pop('summary_sha256', None) != digest(data) or data['protocol'] != PROTOCOL:
            raise ValueError(f'Changed or incompatible summary: {path}')
        if len(data['parts']) != 1 or data['parts'][0] not in JOBS or data['epochs'] != EPOCHS:
            raise ValueError(f'Expected a single-job summary: {path}')
        part = data['parts'][0]
        if part in parts or data['groups'] != JOBS[part] or set(data['sources']) != {str(part)}:
            raise ValueError(f'Duplicate or unexpected source: {path}')
        expected = schedule(part)
        actual = [(r['group'], r['epoch']) for r in data['rows']]
        if actual != expected[:len(actual)] or data['complete'] != (actual == expected):
            raise ValueError(f'Inconsistent schedule: {path}')
        parts[part] = data
    level5 = bool(parts.keys() & LEVEL5_JOBS.keys())
    split = A100_K32 in parts
    order = list(LEVEL5_PAIR) if level5 else ([1, 2, A100_K32] if split else [1, 2])
    if level5 and set(parts) != set(LEVEL5_PAIR):
        raise ValueError('Level 5 requires exactly one a100 and one 5090 summary. Do not mix with 128-question jobs.')
    if not level5 and (set(parts) != set(order) or parts[1]['common'] != parts[2]['common']):
        raise ValueError('Need distinct parts with identical MATH500 panel, Base, training and evaluation settings')
    common = parts[order[0]]['common']
    if split or level5:
        # Only the scheduling and memory budgets may differ. Keep full settings in each source.
        def shared(config):
            return {**config, 'engine': {k: v for k, v in config['engine'].items()
                                         if k not in ('max_num_seqs', 'gpu_memory_utilization')}}

        common = shared(common)
        if any(shared(parts[p]['common']) != common for p in order[1:]):
            raise ValueError('A100 requires identical inputs, sampling, grading and non-scheduling engine settings')
    sources, rows = {}, []
    reference = parts[order[0]]['sources'][str(order[0])]
    for part in order:
        data = parts[part]
        src = data['sources'][str(part)]
        if any(src[k] != reference[k] for k in ('prompts_sha256', 'eos_id', 'end_id', 'math_verify')):
            raise ValueError('Different prompt tokens, stop tokens or math-verify versions across machines')
        groups = JOBS[part][:1] if split and part == 2 else JOBS[part]
        count = len(groups) * len(EPOCHS)
        if len(data['rows']) < count:
            raise ValueError(f'Incomplete schedule for {groups}: need {count} completed nodes')
        rows.extend(data['rows'][:count])
        sources[str(part)] = {**src, 'groups': groups, 'engine': data['common']['engine'],
                              'skipped_nodes': len(data['rows']) - count}
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Choose a new output directory: {out}')
    if level5:
        # Present the four K values in order without changing the per-model epoch schedule.
        rows.sort(key=lambda r: r['group'])
        return overview(out, order, common, rows, sources)
    return overview(out, [1, 2], common, rows, sources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merge', type=Path, nargs='+', required=True, metavar='SUMMARY_JSON',
                        help='Level 5 a100 and 5090, or original Part 1, Part 2 and optional A100 k32.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    merge(args.merge, args.out)
    print(f"Four configurations complete: {(args.out / 'report.html').resolve()}")
