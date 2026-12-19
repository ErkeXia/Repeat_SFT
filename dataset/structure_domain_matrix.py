"""Join the 5000 Ward assignments to the full math topic run and export two 32 × 6 matrices."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from html import escape
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.math_topics import POOL_SIZE, TAXONOMY
from recipe.common import file_hash, iter_jsonl, read_json, write_json
from recipe.paths import artifact_path

POOL = 'runs/structure-fps-endoftext-320x30-s42/bundle/pool/samples.jsonl'
RESULTS = 'runs/math-topics-5000-s42/report/results.jsonl'
OUT = 'artifacts/structure-domain-32x6-s42'
DOMAINS = tuple(d for d in TAXONOMY if d != 'Other')
RANKS = range(1, 33)
UNLABELED = ('no_question', 'invalid_output', 'api_error', 'missing_response')


def cluster_id(rank):
    return f't040-c{rank:03d}'


def read_clusters(path):
    """The original size ranking is frozen before label exclusions or core/FPS filtering."""
    members, indices, ranks = {}, set(), set()
    for row in iter_jsonl(path):
        qid, index = row['question_id'], row['row_index']
        if not isinstance(qid, str) or not qid or qid in members or type(index) is not int or index in indices:
            raise ValueError(f'Invalid or duplicate pool question_id / row_index: {qid} / {index}')
        # The compact pool/verification.jsonl also stores the original rank, at the top level.
        info = row.get('structure_fps', row)
        rank = info.get('cluster_rank')
        if (type(rank) is not int or not 1 <= rank <= 40
                or info.get('cluster_id', cluster_id(rank)) != cluster_id(rank)
                or info.get('in_top32', rank in RANKS) != (rank in RANKS)):
            raise ValueError(f'Invalid t=40 cluster assignment for {qid}')
        members[qid] = (index, rank)
        indices.add(index)
        ranks.add(rank)
    if len(members) != POOL_SIZE or ranks != set(range(1, 41)):
        raise ValueError('Expected the full 5000-question Ward pool with all 40 original ranks')
    return members


def aggregate(pool, results):
    members = read_clusters(pool)
    bins = {rank: Counter() for rank in RANKS}
    seen = set()
    pending = outside = 0
    for label in iter_jsonl(results):
        qid = label['question_id']
        if qid in seen or qid not in members:
            raise ValueError(f'Duplicate or unexpected annotation question_id: {qid}')
        seen.add(qid)
        index, rank = members[qid]
        if label['row_index'] != index:
            raise ValueError(f'Annotation row_index mismatch for {qid}')
        if 'status' not in label:
            raise ValueError('Use report/results.jsonl with all 5000 statuses, including unlabeled questions.')
        status = label['status']
        if status == 'pending':
            pending += 1
            continue
        if status == 'labeled':
            key = label['domain']
            if key not in TAXONOMY:
                raise ValueError(f'Unknown primary domain for {qid}: {key}')
        elif status in UNLABELED:
            key = status
        else:
            raise ValueError(f'Unknown annotation status for {qid}: {status}')
        if rank in RANKS:
            bins[rank][key] += 1
        else:
            outside += 1
    if len(seen) != len(members):
        raise ValueError(f'Missing {len(members)-len(seen)} questions. Use the full report/results.jsonl.')
    if pending:
        raise ValueError(f'{pending} annotations still pending. Wait for the full run, then rerun this command.')

    counts, percentages, coverage = [], [], []
    for rank, bucket in bins.items():
        cid = cluster_id(rank)
        values = {domain: bucket[domain] for domain in DOMAINS}
        n = sum(values.values())
        counts.append({'cluster_id': cid, **values})
        percentages.append({'cluster_id': cid, **{d: 100 * v / n if n else None for d, v in values.items()}})
        coverage.append({'cluster_id': cid, 'cluster_size': sum(bucket.values()), 'included': n,
                         **{key: bucket[key] for key in ('Other', *UNLABELED)}})

    totals = {key: sum(row[key] for row in coverage) for key in coverage[0] if key != 'cluster_id'}
    summary = {'pool_size': len(members), 'outside_top32': outside, 'top32': totals.pop('cluster_size'),
               **totals, 'domain_counts': {d: sum(row[d] for row in counts) for d in DOMAINS},
               'zero_denominator_clusters': [r['cluster_id'] for r in coverage if not r['included']]}
    return counts, percentages, coverage, summary


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.6f}' if isinstance(v, float) else v for k, v in row.items()})


STYLE = """
body{margin:0 auto;padding:24px;max-width:1100px;background:#f5f7fa;color:#143346;font:16px/1.55 system-ui,sans-serif}
h1{font-size:26px;margin:0}h2{font-size:20px;margin:24px 0 6px}p{margin:8px 0;color:#405969}
a{color:#075c8b}a+a{margin-left:18px}.panel{max-height:76vh;overflow:auto;border:1px solid #d6e0e6;border-radius:10px}
table{border-collapse:separate;border-spacing:0;table-layout:fixed;min-width:870px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 4px;text-align:center;border:1px solid #fff}th{background:#fff}
thead th{position:sticky;top:0;z-index:2;background:#162f43;color:white;font-size:14px}
th:first-child{position:sticky;left:0;width:145px}thead th:first-child{z-index:3}
tbody th{font-size:14px;z-index:1}small{font-weight:400;display:block;color:#547184}
tbody tr:hover>*{box-shadow:inset 0 2px #cf932b,inset 0 -2px #cf932b}
@media print{.panel{max-height:none;overflow:visible}table{min-width:0}th,td{padding:1px}h2{break-before:page}h2:first-of-type{break-before:auto}}
"""


def html_report(counts, percentages, coverage, summary):
    title = '推理结构与数学领域'
    excluded = sum(summary[k] for k in UNLABELED)
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{title}</title><style>{STYLE}</style><body><h1>{title}</h1>',
            f'<p>Ward 切分为 40 簇，按原始题量保留前 32 簇。共 {summary["top32"]:,} 题，'
            f'计入 {summary["included"]:,} 题，排除 Other {summary["Other"]} 题和未分类 {excluded} 题。</p>',
            '<p>每行编号下方显示计入题数 / 原簇题数。鼠标悬停可同时查看题数和占比。</p>',
            '<nav><a href="#counts">题目数量</a><a href="#shares">簇内占比</a></nav>']
    maximum = max(row[d] for row in counts for d in DOMAINS)
    for percent in (False, True):
        if percent:
            page.append('<h2 id="shares">簇内占比</h2><p>每格题数除以该行六个领域的总题数。'
                        '颜色由浅至深表示 0% 至 100%。无可用标签时显示 —。</p>')
        else:
            page.append(f'<h2 id="counts">题目数量</h2><p>颜色由浅至深表示 0 至 {maximum} 题。</p>')
        page.append('<div class="panel"><table><thead><tr><th>结构簇</th>'
                    + ''.join(f'<th scope="col">{escape(d)}</th>' for d in DOMAINS)
                    + '</tr></thead><tbody>')
        for nums, shares, info in zip(counts, percentages, coverage):
            cid, n = info['cluster_id'], info['included']
            page.append(f'<tr><th scope="row">{cid}<small>{n} / {info["cluster_size"]}</small></th>')
            for domain in DOMAINS:
                value, share = nums[domain], shares[domain]
                pct = '—' if share is None else f'{share:.2f}%'
                intensity = (share or 0) / 100 if percent else value / max(1, maximum)
                light = 98 - 70 * intensity
                color = 'black' if light > 37 else 'white'
                style = f'background:hsl(193 64% {light:.1f}%);color:{color}'
                tip = f'{cid} · {escape(domain)} · {value}/{n} 题 · {pct}'
                page.append(f'<td style="{style}" title="{tip}">{pct if percent else value}</td>')
            page.append('</tr>')
        page.append('</tbody></table></div>')
    return '\n'.join(page) + '</body></html>\n'


def print_tables(counts, percentages):
    headings = ('Algebra', 'Geometry', 'NumberTh', 'Discrete', 'ProbStat', 'Pre/Calc')
    for title, rows in [('Question counts', counts), ('Within-cluster percentages', percentages)]:
        print(f'\n{title}')
        print(f'{"Cluster":<12}' + ''.join(f'{h:>10}' for h in headings))
        for row in rows:
            values = [row[d] for d in DOMAINS]
            cells = ['-' if x is None else f'{x:.2f}%' if isinstance(x, float) else str(x) for x in values]
            print(f'{row["cluster_id"]:<12}' + ''.join(f'{cell:>10}' for cell in cells))


def export(pool, results, out, *, show_tables=False):
    for path in (pool, results):
        if not path.is_file():
            raise FileNotFoundError(f'Missing input: {path}')
    sources = {k: {'path': str(p), 'sha256': file_hash(p)} for k, p in [('pool', pool), ('results', results)]}
    counts, percentages, coverage, summary = aggregate(pool, results)
    if file_hash(results) != sources['results']['sha256']:
        raise ValueError('The annotation report was updated while reading. Run again when it is complete.')
    summary['sources'] = sources
    summary['script_sha256'] = file_hash(Path(__file__))
    if out.exists():
        previous = read_json(out / 'summary.json') if (out / 'summary.json').is_file() else {}
        files = previous.pop('files', {})
        if previous != summary:
            raise ValueError(f'Existing output differs. Use a new --out directory: {out}')
        for name in ('counts.csv', 'row_percent.csv', 'coverage.csv', 'report.html'):
            if not (out / name).is_file() or file_hash(out / name) != files.get(name):
                raise ValueError(f'Existing {name} missing or changed. Use a new --out directory.')
        summary['files'] = files
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix='.matrix-') as tmp:
            stage = Path(tmp) / 'tables'
            stage.mkdir()
            write_csv(stage / 'counts.csv', counts)
            write_csv(stage / 'row_percent.csv', percentages)
            write_csv(stage / 'coverage.csv', coverage)
            (stage / 'report.html').write_text(html_report(counts, percentages, coverage, summary), encoding='utf-8')
            summary['files'] = {p.name: file_hash(p) for p in stage.iterdir()}
            write_json(stage / 'summary.json', summary)
            stage.rename(out)
    if show_tables:
        print_tables(counts, percentages)
    print(f'32 x 6 | top32={summary["top32"]} included={summary["included"]} '
          f'Other={summary["Other"]} unclassified={sum(summary[k] for k in UNLABELED)} '
          f'outside_top32={summary["outside_top32"]}')
    print(out / 'report.html')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', default=POOL, help='Full pool/samples.jsonl or pool/verification.jsonl')
    parser.add_argument('--results', default=RESULTS, help='Full annotation report/results.jsonl including failures')
    parser.add_argument('--out', default=OUT)
    parser.add_argument('--print-tables', action='store_true', help='Also display both matrices in this terminal')
    args = parser.parse_args()
    try:
        export(artifact_path(args.pool), artifact_path(args.results), artifact_path(args.out),
               show_tables=args.print_tables)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
