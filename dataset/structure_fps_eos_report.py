"""Paired end-of-answer metrics and a self-contained report for the K=4 training run."""
from __future__ import annotations

from html import escape
from statistics import fmean, median

from dataset.curated_benchmark_report import STYLE, atomic_text, csv_file
from recipe.common import write_json

PROBS = ('p_im_end', 'p_endoftext', 'p_stop')


def summarize(rows, ids):
    stats = {'epoch': rows[0]['epoch'], 'samples': len(rows)}
    for key in PROBS:
        stats['mean_' + key] = fmean(r[key] for r in rows)
        stats['median_' + key] = median(r[key] for r in rows)
    for name, token_id in ids.items():
        stats['targets_' + name] = sum(r['target_id'] == token_id for r in rows)
        stats['median_rank_' + name] = median(r['rank_' + name] for r in rows)
        stats['top1_' + name] = sum(r['top1_id'] == token_id for r in rows)
    stats['im_end_preferred'] = sum(r['p_im_end'] > r['p_endoftext'] for r in rows)
    return stats


def compare(out, selected, before, after, ids, seed):
    pairs = []
    for source, a, b in zip(selected, before, after, strict=True):
        if (a['epoch'] != 0 or b['epoch'] != 30 or a['sample_id'] != source['sample_id']
                or any(a[k] != b[k] for k in ('sample_id', 'question_id', 'prefix_sha256', 'target_id'))):
            raise ValueError('Cannot compare different training samples, prefixes or checkpoints')
        pair = {k: a[k] for k in ('row_index', 'cluster_rank', 'sample_id', 'question_id',
                                   'target', 'target_id', 'target_position')}
        for key in (*PROBS, 'rank_im_end', 'rank_endoftext', 'top1_id'):
            pair['e0_' + key], pair['e30_' + key] = a[key], b[key]
        for key in PROBS:
            pair['delta_' + key] = b[key] - a[key]
        pairs.append(pair)
    stats = [summarize(rows, ids) for rows in (before, after)]
    changes = {k: {'mean_delta': fmean(p['delta_' + k] for p in pairs),
                   'increased': sum(p['delta_' + k] > 0 for p in pairs),
                   'decreased': sum(p['delta_' + k] < 0 for p in pairs)} for k in PROBS}
    switches = sum(a['p_endoftext'] > a['p_im_end'] and b['p_endoftext'] < b['p_im_end']
                   for a, b in zip(before, after))
    result = {'seed': seed, 'paired_samples': len(pairs), 'stop_ids': ids, 'epochs': stats,
              'changes': changes, 'preference_endoftext_to_im_end': switches}
    csv_file(out / 'comparison.csv', pairs)
    write_json(out / 'summary.json', result)
    atomic_text(out / 'report.html', report(result, selected, before, after))


def report(result, selected, before, after):
    def pct(value):
        return f'{value * 100:.5g}%'

    stats = result['epochs']
    n = result['paired_samples']
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>K=4 训练解答结束符概率</title>', STYLE,
            '<style>summary{cursor:pointer}th{white-space:nowrap}.wide{overflow:auto}'
            'h2{margin-top:1.8em}td{font-variant-numeric:tabular-nums}</style><body>',
            '<h1>训练解答末尾的结束符概率</h1>',
            f'<p>K=4，M=80 · 每簇 50 条 · 配对 {n} 题 · 抽样 seed {result["seed"]}</p>',
            '<p>给定训练时的完整提示和参考解答，预测紧随其后的一个 token。使用全词表原始概率。'
            'P(stop) 是两种结束符的概率之和。此处没有进行自由生成。</p>',
            '<h2>训练前后对比</h2><div class="wide"><table><thead><tr><th>概率</th>'
            '<th>Epoch 0 均值</th><th>Epoch 30 均值</th><th>变化（百分点）</th>'
            '<th>Epoch 0 中位数</th><th>Epoch 30 中位数</th><th>上升题数</th><th>下降题数</th></tr></thead><tbody>']
    for key in PROBS:
        diff = result['changes'][key]
        html.append(f'<tr><td>P({key[2:]})</td>'
                    + ''.join(f'<td>{pct(s["mean_" + key])}</td>' for s in stats)
                    + f'<td>{diff["mean_delta"] * 100:+.5g}</td>'
                    + ''.join(f'<td>{pct(s["median_" + key])}</td>' for s in stats)
                    + f'<td>{diff["increased"]}</td><td>{diff["decreased"]}</td></tr>')
    html.append('</tbody></table></div><h2>词表排名与偏好</h2>'
                '<p>排名从 1 开始，同分并列。Top 1 统计全词表 argmax 直接选中该 token 的题数。</p>'
                '<div class="wide"><table><tr><th>Token</th><th>ID</th><th>训练目标次数</th>'
                '<th>Epoch 0 排名中位数</th><th>Epoch 30 排名中位数</th><th>Epoch 0 Top 1</th>'
                '<th>Epoch 30 Top 1</th></tr>')
    for name, idx in result['stop_ids'].items():
        html.append(f'<tr><td>&lt;|{name}|&gt;</td><td>{idx}</td><td>{stats[0]["targets_" + name]}</td>'
                    + ''.join(f'<td>{s["median_rank_" + name]:g}</td>' for s in stats)
                    + ''.join(f'<td>{s["top1_" + name]}</td>' for s in stats) + '</tr>')
    html.append(f'</table></div><p>两种结束符中，im_end 概率较高的题数从 {stats[0]["im_end_preferred"]} '
                f'变为 {stats[1]["im_end_preferred"]}。其中 {result["preference_endoftext_to_im_end"]} 题'
                '从偏好 endoftext 转为偏好 im_end。</p><h2>逐题对照</h2>'
                '<p>箭头两侧依次为 epoch 0 和 30。展开题号可查看训练输入与处理后的完整解答。</p>')
    for source, a, b in zip(selected, before, after):
        html.append(f'<details><summary>row {int(a["row_index"])} · 簇 {a["cluster_rank"]} · '
                    + '　'.join(f'{k[2:]} {pct(a[k])} → {pct(b[k])}' for k in PROBS)
                    + '</summary><p>实际目标 &lt;|' + a['target'] + '|&gt;</p>'
                    '<table><tr><th>Epoch</th><th>im_end 排名</th><th>endoftext 排名</th><th>Top 1</th></tr>')
        for r in (a, b):
            html.append(f'<tr><td>{r["epoch"]}</td><td>{r["rank_im_end"]}</td><td>{r["rank_endoftext"]}</td>'
                        f'<td>{r["top1_id"]} · <code>{escape(repr(r["top1_token"]))}</code></td></tr>')
        html.append('</table><h3>训练提示</h3>')
        html.extend(f'<pre>{escape(m["content"])}</pre>' for m in source['messages'])
        html.append(f'<h3>训练解答</h3><pre>{escape(source["response"])}</pre></details>')
    return ''.join(html) + '</body></html>'
