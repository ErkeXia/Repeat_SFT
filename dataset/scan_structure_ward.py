"""CPU Ward scan over structure embeddings, with strict cluster-size counts and membership exports."""
from __future__ import annotations

import argparse
import csv
from html import escape
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from scipy.cluster.hierarchy import cut_tree, fcluster, is_valid_linkage, linkage, num_obs_linkage

from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

PROTOCOL = 'structure-sample-ward-scan-v1'
CODE = ('dataset/__init__.py', 'dataset/scan_structure_ward.py', 'recipe/__init__.py',
        'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def versions():
    return {'numpy': np.__version__, 'scipy': scipy.__version__}


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with tmp.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with tmp.open('wb') as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def check_files(folder, files):
    for name, sha in files.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Frozen/saved file changed: {name}')


def validate_vectors(values, n, dimension):
    if values.shape != (n, dimension) or values.dtype != np.float32 or dimension < 1:
        raise ValueError('Unexpected structure embedding shape or dtype')
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values.astype(np.float64), axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError('Use the saved finite, L2-normalized structure vectors; no automatic rescaling is applied')


def read_index(path, n):
    rows = list(iter_jsonl(path))
    seen = set()
    for i, row in enumerate(rows):
        qid = row.get('question_id')
        if (type(row.get('matrix_row')) is not int or row['matrix_row'] != i
                or not isinstance(qid, str) or not qid.strip() or qid in seen):
            raise ValueError('Sample index is duplicated or not aligned with matrix rows')
        seen.add(qid)
    if len(rows) != n:
        raise ValueError('Sample index and structure embedding row counts differ')
    return rows


def load_plan(out):
    plan = read_json(out / 'setup/plan.json')
    if plan['identity'] != digest(plan['spec']) or plan['spec']['protocol'] != PROTOCOL:
        raise ValueError('Ward scan plan changed or has a different protocol')
    check_files(out / 'setup', plan['spec']['files'])
    return plan


def prepare(out, source, request):
    out, source = Path(out).resolve(), Path(source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate output directory to preserve the embedding run')
    ts, n = request['t_values'], request['expected_questions']
    if (request['criterion'] not in ('count', 'distance') or not ts or ts != sorted(set(ts))
            or any(type(t) is not int for t in ts) or request['size_threshold'] < 0 or n < 2):
        raise ValueError('Invalid criterion, integer scan range, sample count or size threshold')
    if request['criterion'] == 'count' and (min(ts) < 2 or max(ts) > n) or min(ts) < 0:
        raise ValueError('Count cuts require 2 <= t <= N; distance cuts require t >= 0')
    if (out / 'setup').exists():
        plan = load_plan(out)
        if plan['spec']['request'] != request or plan['spec']['versions'] != versions():
            raise ValueError('Resume settings/software changed; use original settings or a new --out')
        return plan
    complete_path = source / 'complete.json'
    marker = read_json(complete_path)
    summary = read_json(source / 'summary.json')
    job = read_json(source / 'embedding/job.json')
    if (marker.get('questions') != n or summary.get('questions') != n or job['spec'].get('questions') != n
            or job.get('identity') != digest(job['spec']) or marker.get('job_identity') != job['identity']
            or summary.get('job_identity') != job['identity'] or summary.get('plan_identity') != marker['plan_identity']
            or job['spec'].get('plan_identity') != marker['plan_identity']):
        raise ValueError('Embedding completion, job and summary identities/counts differ')
    names = ('structure_embeddings.npy', 'sample_index.jsonl', 'summary.json')
    for name in names:
        if file_hash(source / name) != marker['files'].get(name):
            raise ValueError(f'Embedding file differs from its completion manifest: {name}')
    dimension = summary['embedding_dimension']
    if job['spec'].get('dimension') != dimension:
        raise ValueError('Embedding dimension metadata differs')
    values = np.load(source / 'structure_embeddings.npy', allow_pickle=False, mmap_mode='r')
    validate_vectors(values, n, dimension)
    read_index(source / 'sample_index.jsonl', n)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.prepare-ward-') for p in out.iterdir()):
        raise ValueError('Output contains files without a valid setup; choose a new --out')
    source_hashes = {name: file_hash(source / name) for name in (*names, 'complete.json', 'embedding/job.json')}
    with tempfile.TemporaryDirectory(prefix='.prepare-ward-', dir=out) as tmp:
        stage = Path(tmp) / 'setup'
        stage.mkdir()
        for name in names:
            shutil.copyfile(source / name, stage / name)
        write_json(stage / 'source_complete.json', marker)
        write_json(stage / 'source_embedding_job.json', job)
        for name in CODE:
            target = stage / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        for name, sha in source_hashes.items():
            if file_hash(source / name) != sha:
                raise ValueError('Source embedding artifacts changed during preparation')
        if any(file_hash(stage / name) != source_hashes[name] for name in names):
            raise ValueError('Frozen source copy differs from verified embedding artifacts')
        spec = {'protocol': PROTOCOL, 'request': request, 'questions': n, 'dimension': dimension,
                'versions': versions(), 'source_sha256': source_hashes, 'source_embedding_job_identity': job['identity'],
                'method': 'ward', 'metric': 'euclidean', 'leaf_weight': 'one equally weighted question per input row',
                'preprocessing': 'Saved normalized structure vectors cast to float64 without scaling or dimensionality reduction',
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        plan = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
        write_json(stage / 'plan.json', plan)
        stage.rename(out / 'setup')
    print(f'PREPARED N={n}; dimension={dimension}; criterion={request["criterion"]}; t={ts}; size>{request["size_threshold"]}', flush=True)
    return plan


def ward_tree(out, plan, check_stop):
    path, meta_path = out / 'ward_linkage.npy', out / 'ward_tree.json'
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta['plan_identity'] != plan['identity'] or file_hash(path) != meta['sha256']:
            raise ValueError('Saved Ward tree changed or belongs to another plan')
        tree = np.load(path, allow_pickle=False)
    else:
        check_stop()
        values = np.load(out / 'setup/structure_embeddings.npy', allow_pickle=False)
        validate_vectors(values, plan['spec']['questions'], plan['spec']['dimension'])
        print(f'WARD building one tree on CPU: {values.shape[0]} samples x {values.shape[1]} dimensions', flush=True)
        start = time.monotonic()
        # Direct observation vectors with Euclidean distance: the metric required by Ward.
        tree = linkage(values.astype(np.float64), method='ward', metric='euclidean', optimal_ordering=False)
        seconds = time.monotonic()-start
        is_valid_linkage(tree, throw=True)
        save_array(path, tree)
        write_json(meta_path, {'plan_identity': plan['identity'], 'sha256': file_hash(path),
                              'seconds': seconds, 'method': 'ward', 'metric': 'euclidean',
                              'questions': plan['spec']['questions'], 'max_height': float(tree[-1, 2]),
                              'versions': versions()})
        print(f'WARD saved; seconds={seconds:.1f}; max_height={tree[-1, 2]:.6f}', flush=True)
    is_valid_linkage(tree, throw=True)
    if num_obs_linkage(tree) != plan['spec']['questions']:
        raise ValueError('Ward tree leaf count differs from sample count')
    check_stop()
    return tree


def cut_labels(tree, ts, criterion):
    if criterion == 'count':
        # n_clusters cuts give exactly t clusters even when merge heights tie.
        return cut_tree(tree, n_clusters=ts)
    if criterion == 'distance':
        return np.column_stack([fcluster(tree, t=t, criterion='distance') for t in ts])
    raise ValueError('Unknown cut criterion')


def summarize_cut(raw_labels, t, threshold, criterion):
    labels = np.asarray(raw_labels)
    if labels.ndim != 1 or not len(labels) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected one integer cluster label per question')
    groups = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        groups.append({'tree_cut_label': int(label), 'size': len(members), 'first_matrix_row': int(members[0])})
    groups.sort(key=lambda g: (-g['size'], g['first_matrix_row']))
    ranked = np.empty(len(labels), dtype=np.int32)
    for rank, group in enumerate(groups, 1):
        group.update(cluster_rank=rank, cluster_id=f't{t:03d}-c{rank:03d}', size_gt_threshold=group['size'] > threshold)
        ranked[labels == group['tree_cut_label']] = rank
    sizes = np.array([g['size'] for g in groups])
    if criterion == 'count' and len(groups) != t:
        raise ValueError(f'Expected exactly {t} clusters, obtained {len(groups)}')
    large_samples = int(sizes[sizes > threshold].sum())
    stats = {'t': t, 'criterion': criterion, 'size_threshold': threshold, 'actual_clusters': len(groups),
             'clusters_gt_threshold': int((sizes > threshold).sum()), 'clusters_eq_threshold': int((sizes == threshold).sum()),
             'samples_in_gt_threshold': large_samples, 'fraction_in_gt_threshold': large_samples/len(labels),
             'smallest_cluster': int(sizes.min()), 'median_cluster': float(np.median(sizes)),
             'largest_cluster': int(sizes.max()), 'questions': len(labels)}
    return stats, groups, ranked


def cut_folder(out, t):
    return out / 'cuts' / f't{t:03d}'


def read_cut(out, plan, t):
    folder = cut_folder(out, t)
    if not (folder / 'complete.json').exists():
        return None
    marker = read_json(folder / 'complete.json')
    if marker['plan_identity'] != plan['identity'] or marker['t'] != t:
        raise ValueError('Saved cut belongs to another plan')
    check_files(folder, marker['files'])
    return read_json(folder / 'clusters.json')


def write_cut(out, plan, index, t, raw_labels):
    request = plan['spec']['request']
    stats, groups, ranked = summarize_cut(raw_labels, t, request['size_threshold'], request['criterion'])
    folder = cut_folder(out, t)
    folder.mkdir(parents=True, exist_ok=True)
    data = {'summary': stats, 'clusters': groups,
            'cluster_ids': 'Size rank within this t only; the same c number at another t need not denote the same cluster'}
    write_json(folder / 'clusters.json', data)
    save_array(folder / 'labels.npy', ranked)
    write_jsonl(folder / 'members.jsonl', ({'matrix_row': row['matrix_row'], 'question_id': row['question_id'],
                 'row_index': row.get('row_index'), 'cluster_id': groups[int(rank)-1]['cluster_id'],
                 'cluster_rank': int(rank), 'cluster_size': groups[int(rank)-1]['size'],
                 'size_gt_threshold': groups[int(rank)-1]['size_gt_threshold']} for row, rank in zip(index, ranked)))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(groups[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(groups)
    atomic_text(folder / 'cluster_sizes.csv', buffer.getvalue())
    write_json(folder / 'complete.json', {'plan_identity': plan['identity'], 't': t,
               'files': {name: file_hash(folder / name) for name in ('clusters.json', 'labels.npy', 'members.jsonl', 'cluster_sizes.csv')}})
    return data


def report(out, plan, cuts):
    request = plan['spec']['request']
    threshold, criterion = request['size_threshold'], request['criterion']
    rows = [cuts[t]['summary'] for t in request['t_values'] if t in cuts]
    complete = len(rows) == len(request['t_values'])
    summary = {'created_at': now(), 'complete': complete, 'criterion': criterion, 't_values': request['t_values'],
               'completed_t': [r['t'] for r in rows], 'questions': plan['spec']['questions'],
               'dimension': plan['spec']['dimension'], 'size_rule': f'size > {threshold}', 'method': 'ward', 'metric': 'euclidean',
               'source': request['source'], 'plan_identity': plan['identity'], 'rows': rows,
               'ward_tree': read_json(out / 'ward_tree.json'), 'versions': plan['spec']['versions']}
    write_json(out / 'scan_summary.json', summary)
    if rows:
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(out / 'scan_summary.csv', buf.getvalue())
    body, distributions = [], []
    for row in rows:
        t = row['t']
        body.append(f'<tr><td>{t}</td><td>{row["actual_clusters"]}</td><td><b>{row["clusters_gt_threshold"]}</b></td>'
                    f'<td>{row["samples_in_gt_threshold"]}</td><td>{row["fraction_in_gt_threshold"]:.2%}</td>'
                    f'<td>{row["smallest_cluster"]}</td><td>{row["largest_cluster"]}</td>'
                    f'<td><a href="cuts/t{t:03d}/members.jsonl">题目归属</a></td></tr>')
        cluster_rows = ''.join(f'<tr><td>{g["cluster_id"]}</td><td>{g["size"]}</td>'
                               f'<td>{"是" if g["size_gt_threshold"] else "否"}</td></tr>' for g in cuts[t]['clusters'])
        distributions.append(f'<details><summary>t={t}：所有簇的大小，按样本数降序</summary>'
                             f'<table><tr><th>簇 ID</th><th>样本数</th><th>&gt;{threshold}</th></tr>{cluster_rows}</table></details>')
    meaning = '目标簇数（每种切分恰好 t 个簇）' if criterion == 'count' else 'Ward 距离／树高度阈值（允许合并高度不大于 t）'
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>结构向量 Ward 切分扫描</title>'
            '<style>body{max-width:1150px;margin:30px auto;padding:0 16px;font:16px/1.65 system-ui}'
            'table{width:100%;border-collapse:collapse;margin:15px 0}th,td{border:1px solid #ccd4df;padding:8px}'
            'details{margin:18px 0}summary{cursor:pointer;font-weight:600}</style>'
            '<h1>结构向量 Ward 切分扫描</h1>'
            f'<p>{"已完成" if complete else "进行中"}：{len(rows)}/{len(request["t_values"])} 种切分；'
            f'{plan["spec"]["questions"]} 道题，{plan["spec"]["dimension"]} 维结构向量。</p>'
            f'<p><b>t 表示：{meaning}。</b>统计严格使用 size &gt; {threshold}；恰好 {threshold} 条不计入。</p>'
            '<p>同一棵 Ward 树；欧氏距离，每题一个等权叶节点。向量使用已保存的 L2 归一化结果。</p>'
            f'<p>源任务：{escape(request["source"])}</p>'
            '<p><a href="scan_summary.csv">汇总 CSV</a> · <a href="scan_summary.json">汇总 JSON</a></p>'
            f'<table><tr><th>t</th><th>实际簇数</th><th>样本数 &gt;{threshold} 的簇数</th><th>这些簇包含的题数</th>'
            '<th>题目覆盖率</th><th>最小簇</th><th>最大簇</th><th>详情</th></tr>' + ''.join(body) + '</table>'
            '<p>每个 t 下簇 ID 的 c 部分按簇大小排序，编号不用于跨 t 追踪同一簇。</p>' + ''.join(distributions) + '</html>')
    atomic_text(out / 'report.html', page)
    return summary


def run(out, plan, check_stop=lambda: None):
    if plan['spec']['versions'] != versions():
        raise ValueError('Clustering software versions changed; restore them or use a new --out')
    if (out / 'complete.json').exists():
        marker = read_json(out / 'complete.json')
        if marker['plan_identity'] != plan['identity']:
            raise ValueError('Completed scan identity changed')
        check_files(out, marker['files'])
        print(f'ALREADY COMPLETE: {out / "report.html"}', flush=True)
        return read_json(out / 'scan_summary.json')
    tree = ward_tree(out, plan, check_stop)
    index = read_index(out / 'setup/sample_index.jsonl', plan['spec']['questions'])
    request = plan['spec']['request']
    cuts = {t: data for t in request['t_values'] if (data := read_cut(out, plan, t)) is not None}
    report(out, plan, cuts)
    pending = [t for t in request['t_values'] if t not in cuts]
    if pending:
        check_stop()
        labels = cut_labels(tree, pending, request['criterion'])
        for column, t in enumerate(pending):
            check_stop()
            cuts[t] = write_cut(out, plan, index, t, labels[:, column])
            row = cuts[t]['summary']
            print(f'SCAN criterion={request["criterion"]} t={t}; clusters={row["actual_clusters"]}; '
                  f'size>{request["size_threshold"]}={row["clusters_gt_threshold"]}; '
                  f'covered={row["samples_in_gt_threshold"]}/{row["questions"]}', flush=True)
            report(out, plan, cuts)
    check_stop()
    columns = [np.load(cut_folder(out, t) / 'labels.npy', allow_pickle=False) for t in request['t_values']]
    save_array(out / 'labels_by_t.npy', np.column_stack(columns))
    summary = report(out, plan, cuts)
    files = ['ward_linkage.npy', 'ward_tree.json', 'scan_summary.json', 'scan_summary.csv', 'report.html', 'labels_by_t.npy']
    for t in request['t_values']:
        folder = cut_folder(out, t)
        names = ['complete.json', *read_json(folder / 'complete.json')['files']]
        files.extend((folder / name).relative_to(out).as_posix() for name in names)
    write_json(out / 'complete.json', {'plan_identity': plan['identity'], 'created_at': now(),
               'files': {name: file_hash(out / name) for name in files}})
    print(f'COMPLETE {len(cuts)} cuts; {out / "scan_summary.csv"}; {out / "report.html"}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='runs/actions15-sample-embeddings-v1')
    p.add_argument('--out', default='runs/actions15-structure-ward-t36-50-v1')
    p.add_argument('--criterion', choices=('count', 'distance'), default='count', help='Meaning of t: exact cluster count or Ward height')
    p.add_argument('--t-min', type=int, default=36)
    p.add_argument('--t-max', type=int, default=50)
    p.add_argument('--step', type=int, default=1)
    p.add_argument('--size-threshold', type=int, default=100, help='Count clusters with size STRICTLY GREATER than this value')
    p.add_argument('--expected-questions', type=int, default=5000)
    p.add_argument('--stage', choices=('all', 'prepare'), default='all')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.step <= 0 or args.t_min > args.t_max:
        p.error('Use a positive step and t-min <= t-max')
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            run(out, load_plan(out), pipeline.check_stop)
        return
    source, out = artifact_path(args.source), artifact_path(args.out)
    request = {'source': str(source), 'criterion': args.criterion, 't_values': list(range(args.t_min, args.t_max+1, args.step)),
               'size_threshold': args.size_threshold, 'expected_questions': args.expected_questions}
    with Pipeline(out) as pipeline:
        prepare(out, source, request)
        if args.stage == 'prepare':
            return
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/scan_structure_ward.py', '--worker', out], code)


if __name__ == '__main__':
    main()
