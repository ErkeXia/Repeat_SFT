"""Export the largest saved Ward clusters and their nearest-centroid sample cores on CPU."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from html import escape
import io
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from dataset import scan_structure_ward as ward
from dataset.sample_embeddings import structure_text, verify_setup
from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

PROTOCOL = 'structure-ward-centroid-cores-v1'
CODE = ('dataset/__init__.py', 'dataset/select_structure_cores.py', 'dataset/scan_structure_ward.py',
        'dataset/sample_embeddings.py', 'recipe/__init__.py', 'recipe/common.py',
        'recipe/paths.py', 'recipe/pipeline.py')
BUNDLE_FILES = ('samples.jsonl', 'annotations.jsonl', 'sample_index.jsonl', 'structure_embeddings.npy')


def keep_count(size, fraction):
    fraction = Fraction(fraction)
    if size < 1 or not 0 < fraction <= 1:
        raise ValueError('Use a nonempty cluster and 0 < keep-fraction <= 1')
    # Exact rational arithmetic avoids rounding 0.6 * N slightly above an integer.
    return (size * fraction.numerator + fraction.denominator - 1) // fraction.denominator


def rank_by_centroid(values, source_rows, fraction):
    rows = np.asarray(source_rows, dtype=np.int64)
    if rows.ndim != 1 or not len(rows) or len(np.unique(rows)) != len(rows):
        raise ValueError('Expected unique, nonempty source matrix rows')
    points = np.asarray(values[rows], dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite structure vectors')
    centroid = points.mean(axis=0)
    distances = np.linalg.norm(points-centroid, axis=1)
    order = np.lexsort((rows, distances))
    return centroid, rows[order], distances[order], keep_count(len(rows), fraction)


def separate_output(out, *sources):
    for source in sources:
        if out == source or out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError('Use an independent --out outside all source directories')


def load_plan(out):
    plan = read_json(out / 'setup/plan.json')
    if plan.get('identity') != digest(plan['spec']) or plan['spec']['protocol'] != PROTOCOL:
        raise ValueError('Centroid selection plan changed')
    ward.check_files(out / 'setup', plan['spec']['files'])
    return plan


def checked_cut(scan, plan, t, top):
    request = plan['spec']['request']
    if request['criterion'] != 'count' or t not in request['t_values']:
        raise ValueError('Use a saved count cut with the requested t, not a Ward height cut')
    data = ward.read_cut(scan, plan, t)
    if data is None:
        raise ValueError(f't={t} is not complete; finish that cut with scan_structure_ward.py first')
    if data['summary']['actual_clusters'] != t or data['summary']['criterion'] != 'count':
        raise ValueError('Saved cut does not contain exactly t clusters')
    labels = np.load(ward.cut_folder(scan, t) / 'labels.npy', allow_pickle=False)
    n = plan['spec']['questions']
    if (labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer)
            or not np.array_equal(np.unique(labels), np.arange(1, t+1))):
        raise ValueError('Invalid size-ranked cut labels')
    groups = data['clusters']
    if len(groups) != t:
        raise ValueError('Cluster metadata and labels disagree')
    for rank, group in enumerate(groups, 1):
        members = np.flatnonzero(labels == rank)
        if (group['cluster_rank'] != rank or group['cluster_id'] != f't{t:03d}-c{rank:03d}'
                or group['size'] != len(members) or group['first_matrix_row'] != int(members[0])):
            raise ValueError('Cluster size/rank metadata and labels disagree')
    if groups != sorted(groups, key=lambda g: (-g['size'], g['first_matrix_row'])):
        raise ValueError('Cluster IDs must be ranked by descending size, then first matrix row')
    if not 1 <= top <= t:
        raise ValueError('Use 1 <= top-clusters <= t')
    return data, labels


def prepare(out, request, check_stop=lambda: None):
    out, scan = Path(out).resolve(), Path(request['scan_run']).resolve()
    separate_output(out, scan)
    keep_count(1, request['keep_fraction'])
    if (out / 'setup').exists():
        plan = load_plan(out)
        if plan['spec']['request'] != request or plan['spec']['numpy_version'] != np.__version__:
            raise ValueError('Resume settings/software changed; use the original settings or a new --out')
        return plan
    scan_plan = ward.load_plan(scan)
    cut, labels = checked_cut(scan, scan_plan, request['t'], request['top_clusters'])
    n, dimension = scan_plan['spec']['questions'], scan_plan['spec']['dimension']
    index = ward.read_index(scan / 'setup/sample_index.jsonl', n)
    values = np.load(scan / 'setup/structure_embeddings.npy', allow_pickle=False)
    ward.validate_vectors(values, n, dimension)

    embedding = Path(request['embedding_run'] or scan_plan['spec']['request']['source']).resolve()
    embedding_plan = verify_setup(embedding)
    original = read_json(scan / 'setup/source_complete.json')
    if embedding_plan['identity'] != original['plan_identity']:
        raise ValueError('Embedding text inputs do not belong to the scanned structure vectors')
    source = Path(request['source_run'] or embedding_plan['spec']['request']['source_run']).resolve()
    separate_output(out, embedding, source)
    valid_path, manifest_path = source / 'exports/valid_annotations.jsonl', source / 'exports/manifest.json'
    valid_sha, manifest_sha = file_hash(valid_path), file_hash(manifest_path)
    expected = embedding_plan['spec']['source_sha256']
    if valid_sha != expected['source_valid'] or manifest_sha != expected['source_manifest']:
        raise ValueError('Original annotation/solution export differs from the one used for embeddings')
    manifest = read_json(manifest_path)
    if (manifest.get('complete') is not True or manifest.get('questions') != n
            or manifest.get('valid_total') != n or manifest.get('invalid_total') != 0
            or manifest.get('pending_total') != 0 or manifest['files'].get('valid_annotations.jsonl') != valid_sha):
        raise ValueError('Original source must be a completed all-valid export matching the embeddings')
    original_rows = {}
    for row in iter_jsonl(valid_path):
        check_stop()
        qid = row.get('question_id')
        if not isinstance(qid, str) or not qid or qid in original_rows:
            raise ValueError('Duplicate/missing question_id in the original source')
        original_rows[qid] = row
    inputs = list(iter_jsonl(embedding / 'setup/inputs.jsonl'))
    if len(inputs) != n or set(original_rows) != {r['question_id'] for r in index}:
        raise ValueError('Original texts and structure vector sample identities differ')
    samples = []
    for i, (entry, item) in enumerate(zip(index, inputs)):
        check_stop()
        qid = entry['question_id']
        source_row = original_rows[qid]
        if (item['matrix_row'] != i or item['question_id'] != qid or source_row.get('status') != 'ok'
                or source_row.get('unresolved_reason') is not None
                or item['annotation'] != source_row['steps']
                or item['context_text'] != source_row['question']
                or item['row_index'] != entry.get('row_index') or item['row_index'] != source_row.get('row_index')
                or structure_text(item['annotation'], qid) != item['structure_text']):
            raise ValueError(f'{qid}: original texts/annotations do not match the embedded inputs')
        if not isinstance(source_row.get('response'), str) or not source_row['response'].strip():
            raise ValueError(f'{qid}: original reference solution is missing')
        if labels[i] <= request['top_clusters']:
            sample = {key: source_row[key] for key in ('question_id', 'row_index', 'custom_id', 'sample_id',
                       'question', 'response', 'answer', 'reference_answer') if key in source_row}
            sample.update(source_matrix_row=i, annotation=item['annotation'], structure_text=item['structure_text'])
            samples.append(sample)

    cut_dir = ward.cut_folder(scan, request['t'])
    watched = {scan / 'setup/plan.json': file_hash(scan / 'setup/plan.json'),
               cut_dir / 'complete.json': file_hash(cut_dir / 'complete.json'),
               embedding / 'setup/plan.json': file_hash(embedding / 'setup/plan.json'),
               embedding / 'setup/inputs.jsonl': embedding_plan['spec']['files']['inputs.jsonl'],
               valid_path: valid_sha, manifest_path: manifest_sha}
    copies = {scan / 'setup/structure_embeddings.npy': 'structure_embeddings.npy',
              scan / 'setup/sample_index.jsonl': 'sample_index.jsonl', cut_dir / 'labels.npy': 'labels.npy'}
    watched[scan / 'setup/structure_embeddings.npy'] = scan_plan['spec']['files']['structure_embeddings.npy']
    watched[scan / 'setup/sample_index.jsonl'] = scan_plan['spec']['files']['sample_index.jsonl']
    watched[cut_dir / 'labels.npy'] = read_json(cut_dir / 'complete.json')['files']['labels.npy']
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.prepare-core-') for p in out.iterdir()):
        raise ValueError('Output already contains other files; choose a new --out')
    with tempfile.TemporaryDirectory(prefix='.prepare-core-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        for path, name in copies.items():
            shutil.copyfile(path, stage / name)
            if file_hash(stage / name) != watched[path]:
                raise ValueError('Source changed while copying')
        write_jsonl(stage / 'samples.jsonl', samples)
        write_json(stage / 'source_scan_plan.json', scan_plan)
        write_json(stage / 'source_cut.json', cut)
        write_json(stage / 'source_cut_complete.json', read_json(cut_dir / 'complete.json'))
        write_json(stage / 'source_embedding_plan.json', embedding_plan)
        write_json(stage / 'source_export_manifest.json', manifest)
        for name in CODE:
            target = stage / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        if any(file_hash(path) != sha for path, sha in watched.items()):
            raise ValueError('Source changed during preparation; rerun after its writer stops')
        spec = {'protocol': PROTOCOL, 'request': request, 'numpy_version': np.__version__,
                'questions': n, 'dimension': dimension, 'selected_questions': len(samples),
                'clusters': cut['clusters'][:request['top_clusters']],
                'scan_plan_identity': scan_plan['identity'], 'embedding_plan_identity': embedding_plan['identity'],
                'sources': {'scan_run': str(scan), 'embedding_run': str(embedding), 'source_run': str(source)},
                'source_sha256': {str(path): sha for path, sha in watched.items()},
                'centroid': 'Arithmetic mean of ALL original unit structure vectors in each selected cluster; float64; no renormalization',
                'distance': 'Euclidean distance to the original full-cluster centroid; float64',
                'selection': 'Smallest distances; ceil(cluster_size * keep_fraction) per cluster; ties by source_matrix_row',
                'row_order': 'cluster size rank ascending, then centroid distance ascending, then source_matrix_row',
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        plan = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
        write_json(stage / 'plan.json', plan)
        check_stop()
        stage.rename(out / 'setup')
    print(f'PREPARED t={request["t"]}; largest {request["top_clusters"]} clusters; {len(samples)}/{n} samples; '
          f'keep={request["keep_fraction"]}', flush=True)
    return plan


def export_bundle(folder, records, values):
    rows = [{**record, 'matrix_row': i} for i, record in enumerate(records)]
    write_jsonl(folder / 'samples.jsonl', rows)
    write_jsonl(folder / 'annotations.jsonl', ({'question_id': r['question_id'], 'annotation': r['annotation']} for r in rows))
    keys = ('matrix_row', 'source_matrix_row', 'question_id', 'row_index', 'cluster_id', 'cluster_rank',
            'distance_rank', 'distance_to_centroid', 'kept_in_core')
    write_jsonl(folder / 'sample_index.jsonl', ({k: r.get(k) for k in keys} for r in rows))
    ward.save_array(folder / 'structure_embeddings.npy', values[[r['source_matrix_row'] for r in rows]])


def read_cluster(out, plan, group):
    folder = out / 'clusters' / group['cluster_id']
    if not (folder / 'complete.json').exists():
        return None
    marker = read_json(folder / 'complete.json')
    if marker['plan_identity'] != plan['identity'] or marker['cluster_id'] != group['cluster_id']:
        raise ValueError('Saved cluster belongs to another selection')
    ward.check_files(folder, marker['files'])
    return read_json(folder / 'summary.json')


def write_cluster(out, plan, group, labels, values, samples):
    folder = out / 'clusters' / group['cluster_id']
    centroid, members, distances, k = rank_by_centroid(values, np.flatnonzero(labels == group['cluster_rank']),
                                                     plan['spec']['request']['keep_fraction'])
    records = [{**samples[int(i)], 'cluster_id': group['cluster_id'], 'cluster_rank': group['cluster_rank'],
                'distance_rank': rank, 'distance_to_centroid': float(distance), 'kept_in_core': rank <= k}
               for rank, (i, distance) in enumerate(zip(members, distances), 1)]
    summary = {'cluster_id': group['cluster_id'], 'cluster_rank': group['cluster_rank'],
               'all_count': len(records), 'core_count': k, 'excluded_count': len(records)-k,
               'actual_keep_fraction': k/len(records), 'centroid_norm': float(np.linalg.norm(centroid)),
               'nearest_distance': float(distances[0]), 'core_cutoff_distance': float(distances[k-1]),
               'farthest_distance': float(distances[-1]),
               'ties_at_cutoff': int((distances == distances[k-1]).sum())}
    export_bundle(folder / 'all', records, values)
    export_bundle(folder / 'core', records[:k], values)
    ward.save_array(folder / 'centroid.npy', centroid)
    write_json(folder / 'summary.json', summary)
    names = ['centroid.npy', 'summary.json', *(f'{part}/{name}' for part in ('all', 'core') for name in BUNDLE_FILES)]
    write_json(folder / 'complete.json', {'plan_identity': plan['identity'], 'cluster_id': group['cluster_id'],
               'files': {name: file_hash(folder / name) for name in names}})
    return summary


def report(out, plan, summaries, finished=False):
    request = plan['spec']['request']
    summary = {'plan_identity': plan['identity'], 'complete': finished and len(summaries) == request['top_clusters'],
               't': request['t'], 'top_clusters': request['top_clusters'], 'completed_clusters': len(summaries),
               'keep_fraction': request['keep_fraction'], 'rounding': 'ceil per cluster',
               'source_questions': plan['spec']['questions'], 'selected_questions': plan['spec']['selected_questions'],
               'excluded_cluster_questions': plan['spec']['questions']-plan['spec']['selected_questions'],
               'exported_all_count': sum(r['all_count'] for r in summaries),
               'exported_core_count': sum(r['core_count'] for r in summaries),
               'centroid': plan['spec']['centroid'], 'distance': plan['spec']['distance'], 'clusters': summaries}
    write_json(out / 'summary.json', summary)
    if summaries:
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
        ward.atomic_text(out / 'cluster_summary.csv', buffer.getvalue())
    body = ''.join(f'<tr><td>{r["cluster_id"]}</td><td>{r["all_count"]}</td><td>{r["core_count"]}</td>'
                   f'<td>{r["excluded_count"]}</td><td>{r["core_cutoff_distance"]:.6f}</td>'
                   f'<td><a href="clusters/{r["cluster_id"]}/all/samples.jsonl">全部</a> · '
                   f'<a href="clusters/{r["cluster_id"]}/core/samples.jsonl">最近样本</a></td></tr>' for r in summaries)
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>结构质心选样</title>'
            '<style>body{max-width:1000px;margin:30px auto;padding:0 20px;font:16px/1.7 system-ui}'
            'table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:8px}</style>'
            f'<h1>t={request["t"]}：最大的 {request["top_clusters"]} 个簇及其核心样本</h1>'
            f'<p>{"已完成" if summary["complete"] else "进行中"}：{len(summaries)}/{request["top_clusters"]} 簇；'
            f'导出全部 {summary["exported_all_count"]} 题，最近样本 {summary["exported_core_count"]} 题。</p>'
            f'<p>每簇保留比例 {escape(request["keep_fraction"])}，人数向上取整。质心是该簇全部原结构向量的均值，'
            '不重新归一化；按欧氏距离升序，同距离按原矩阵行号排序。</p>'
            '<p>该筛选表示结构上更靠近簇中心，不代表已经验证解答质量。</p>'
            '<p><a href="cluster_summary.csv">簇统计 CSV</a> · <a href="summary.json">汇总 JSON</a></p>'
            '<table><tr><th>簇</th><th>全部样本</th><th>保留样本</th><th>剔除样本</th><th>保留距离上界</th>'
            '<th>样本文件</th></tr>'+body+'</table></html>')
    ward.atomic_text(out / 'report.html', page)
    return summary


def run(out, plan, check_stop=lambda: None):
    if plan['spec']['numpy_version'] != np.__version__:
        raise ValueError('NumPy version changed; restore it or use a new output directory')
    if (out / 'complete.json').exists():
        marker = read_json(out / 'complete.json')
        if marker['plan_identity'] != plan['identity']:
            raise ValueError('Completed selection identity changed')
        ward.check_files(out, marker['files'])
        print(f'ALREADY COMPLETE: {out / "report.html"}', flush=True)
        return read_json(out / 'summary.json')
    values = np.load(out / 'setup/structure_embeddings.npy', allow_pickle=False)
    labels = np.load(out / 'setup/labels.npy', allow_pickle=False)
    samples = {r['source_matrix_row']: r for r in iter_jsonl(out / 'setup/samples.jsonl')}
    summaries = []
    for group in plan['spec']['clusters']:
        check_stop()
        result = read_cluster(out, plan, group)
        if result is None:
            result = write_cluster(out, plan, group, labels, values, samples)
        summaries.append(result)
        print(f'CLUSTER {group["cluster_id"]}: all={result["all_count"]}; core={result["core_count"]}; '
              f'cutoff={result["core_cutoff_distance"]:.6f}', flush=True)
        report(out, plan, summaries)
    check_stop()
    for source_part, target_part in (('all', 'all_selected'), ('core', 'core_selected')):
        records = [r for group in plan['spec']['clusters']
                   for r in iter_jsonl(out / 'clusters' / group['cluster_id'] / source_part / 'samples.jsonl')]
        export_bundle(out / target_part, records, values)
    centroids = np.stack([np.load(out / 'clusters' / g['cluster_id'] / 'centroid.npy', allow_pickle=False)
                          for g in plan['spec']['clusters']])
    ward.save_array(out / 'centroids.npy', centroids)
    write_jsonl(out / 'centroid_index.jsonl', ({'matrix_row': i, **row} for i, row in enumerate(summaries)))
    summary = report(out, plan, summaries, finished=True)
    files = ['summary.json', 'cluster_summary.csv', 'report.html', 'centroids.npy', 'centroid_index.jsonl',
             *(f'{part}/{name}' for part in ('all_selected', 'core_selected') for name in BUNDLE_FILES)]
    for group in plan['spec']['clusters']:
        folder = out / 'clusters' / group['cluster_id']
        files.extend((folder / name).relative_to(out).as_posix()
                     for name in ('complete.json', *read_json(folder / 'complete.json')['files']))
    write_json(out / 'complete.json', {'plan_identity': plan['identity'], 'created_at': now(),
               'files': {name: file_hash(out / name) for name in files}})
    print(f'COMPLETE all={summary["exported_all_count"]}; core={summary["exported_core_count"]}; {out}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan-run', default='runs/actions15-structure-ward-t36-50-v1')
    p.add_argument('--out', default='artifacts/actions15-ward40-top32-core60-v1')
    p.add_argument('--t', type=int, default=40, help='Saved exact cluster count cut')
    p.add_argument('--top-clusters', type=int, default=32, help='Number of largest clusters to retain')
    p.add_argument('--keep-fraction', default='0.6', help='Fraction retained separately within every cluster; rounded up')
    p.add_argument('--embedding-run', help='Override the original embedding location if it was moved')
    p.add_argument('--source-run', help='Override the final valid annotation source location if it was moved')
    p.add_argument('--stage', choices=('all', 'prepare'), default='all')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        fraction = str(Fraction(args.keep_fraction))
        keep_count(1, fraction)
    except (ValueError, ZeroDivisionError):
        p.error('Use 0 < keep-fraction <= 1, e.g. 0.6')
    if not 1 <= args.top_clusters <= args.t:
        p.error('Use 1 <= top-clusters <= t')
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            run(out, load_plan(out), pipeline.check_stop)
        return
    out = artifact_path(args.out)
    request = {'scan_run': str(artifact_path(args.scan_run)), 't': args.t, 'top_clusters': args.top_clusters,
               'keep_fraction': fraction, 'embedding_run': str(artifact_path(args.embedding_run)) if args.embedding_run else None,
               'source_run': str(artifact_path(args.source_run)) if args.source_run else None}
    separate_output(out, *(Path(request[k]) for k in ('scan_run', 'embedding_run', 'source_run') if request[k]))
    with Pipeline(out) as pipeline:
        prepare(out, request, pipeline.check_stop)
        if args.stage == 'prepare':
            return
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/select_structure_cores.py', '--worker', out], code)


if __name__ == '__main__':
    main()
