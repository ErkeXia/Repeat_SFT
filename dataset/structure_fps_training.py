"""Frozen four-group SFT inputs: saved structural cores, context FPS, original Base protocol."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from html import escape
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

from dataset import select_structure_cores as cores
from dataset import scan_structure_ward as ward
from dataset.likelihood_training import tree_hashes, verify_bundle
from dataset.sample_embeddings import verify_setup
from recipe.adapters import validate_finetuning
from recipe.common import (ROOT, digest, file_hash, iter_jsonl, now, read_json,
                           snapshot_code, write_json, write_jsonl)
from recipe.data import MATH_SUFFIX, OverlapIndex
from recipe.encoding import encode_example, inspect_example, question_id
from recipe.resume import verify_run_inputs
from recipe.transfer_eval import load_panel

PROTOCOL = 'structure-context-fps-four-groups-320x30-lora-v1'
GROUPS = {'k04-m80': (4, 80), 'k08-m40': (8, 40), 'k16-m20': (16, 20), 'k32-m10': (32, 10)}
SIZE, EPOCH_COUNT, MAX_LENGTH = 320, 30, 10240
EPOCHS = [*range(11), *range(13, 30, 3), 30]
UPDATES = SIZE * EPOCH_COUNT
EXTRA_CODE = ('__init__.py', 'structure_fps_training.py', 'train_structure_fps.py', 'structure_fps_endoftext.py',
              'select_structure_cores.py', 'scan_structure_ward.py', 'sample_embeddings.py',
              'train_likelihood_extremes.py', 'likelihood_training.py', 'likelihood_utils.py',
              'STRUCTURE_FPS_TRAINING.md')


def freeze_code(stage):
    snapshot_code(stage / 'code')
    for name in EXTRA_CODE:
        target = stage / 'code/dataset' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'dataset' / name, target)


def training_config(original):
    config = deepcopy(original)
    validate_finetuning(config['finetuning'])
    if config['finetuning']['base_quantization'] != 'none':
        raise ValueError('Use the previous BF16 Base + LoRA protocol, without base quantization')
    config.update(expected_train_size=SIZE, epochs=EPOCH_COUNT, checkpoint_epochs=EPOCHS.copy(),
                  recovery_every_steps=SIZE, keep_recovery=2)
    return config


def fps_order(points, source_rows, count, check_stop=lambda: None):
    """Euclidean FPS, seeded by farthest-from-context-mean; ties use source row."""
    points = np.asarray(points, dtype=np.float64)
    rows = np.asarray(source_rows, dtype=np.int64)
    if (points.ndim != 2 or rows.shape != (len(points),) or len(set(rows.tolist())) != len(rows)
            or not 1 <= count <= len(points) or not np.isfinite(points).all()):
        raise ValueError('Invalid FPS inputs or insufficient distinct samples')
    order = np.argsort(rows, kind='stable')
    points, rows = points[order], rows[order]
    offset = points-points.mean(axis=0)
    center_d2 = np.einsum('ij,ij->i', offset, offset)
    nearest = np.full(len(rows), np.inf)
    available = np.ones(len(rows), dtype=bool)
    result = []
    for rank in range(1, count+1):
        check_stop()
        scores = center_d2 if rank == 1 else nearest
        index = int(np.argmax(np.where(available, scores, -np.inf)))
        result.append({'source_matrix_row': int(rows[index]), 'fps_rank': rank,
                       'distance_to_context_centroid': float(np.sqrt(center_d2[index])),
                       'nearest_previous_distance': None if rank == 1 else float(np.sqrt(nearest[index]))})
        available[index] = False
        offset = points-points[index]
        nearest = np.minimum(nearest, np.einsum('ij,ij->i', offset, offset))
    return result


def read_sources(request):
    core_root = Path(request['cores'])
    core_plan = cores.load_plan(core_root)
    cfg = core_plan['spec']['request']
    if cfg['t'] != 40 or cfg['top_clusters'] != 32 or Fraction(cfg['keep_fraction']) != Fraction(3, 5):
        raise ValueError('Use the completed t=40, largest-32, nearest-60% structural core export')
    marker = read_json(core_root / 'complete.json')
    if marker['plan_identity'] != core_plan['identity']:
        raise ValueError('Core export completion belongs to another plan')
    ward.check_files(core_root, marker['files'])
    root = Path(request['embedding_run'] or core_plan['spec']['sources']['embedding_run'])
    ep = verify_setup(root)
    complete = read_json(root / 'complete.json')
    job = read_json(root / 'embedding/job.json')
    original_scan = read_json(core_root / 'setup/source_scan_plan.json')
    n, dimension = core_plan['spec']['questions'], core_plan['spec']['dimension']
    if (ep['identity'] != core_plan['spec']['embedding_plan_identity']
            or complete['plan_identity'] != ep['identity'] or complete['questions'] != n
            or job['identity'] != digest(job['spec']) or complete['job_identity'] != job['identity']
            or job['identity'] != original_scan['spec']['source_embedding_job_identity']
            or job['spec']['plan_identity'] != ep['identity']
            or job['spec']['dimension'] != dimension or job['spec']['questions'] != n):
        raise ValueError('Context and structure embeddings do not share the same input identities')
    names = ('context_embeddings.npy', 'sample_index.jsonl')
    ward.check_files(root, {name: complete['files'][name] for name in names})
    if file_hash(root / 'sample_index.jsonl') != file_hash(core_root / 'setup/sample_index.jsonl'):
        raise ValueError('Context and structural source indexes differ')
    vectors = np.load(root / 'context_embeddings.npy', allow_pickle=False)
    ward.validate_vectors(vectors, n, dimension)
    index = ward.read_index(root / 'sample_index.jsonl', n)
    inputs = list(iter_jsonl(root / 'setup/inputs.jsonl'))
    if len(inputs) != n:
        raise ValueError('Embedding text input count differs from the matrix')
    rows = list(iter_jsonl(core_root / 'core_selected/samples.jsonl'))
    seen, seen_rows = set(), set()
    for row in rows:
        i = row['source_matrix_row']
        if (type(i) is not int or not 0 <= i < n or i in seen_rows
                or row['question_id'] in seen or not row['kept_in_core']
                or not 1 <= row['cluster_rank'] <= 32
                or row['cluster_id'] != f't040-c{row["cluster_rank"]:03d}'
                or row['question_id'] != index[i]['question_id']
                or row['row_index'] != index[i]['row_index']
                or inputs[i]['matrix_row'] != i or inputs[i]['question_id'] != row['question_id']
                or inputs[i]['context_text'] != row['question'] or inputs[i]['annotation'] != row['annotation']):
            raise ValueError('Core text/vector identity or cluster membership mismatch')
        seen.add(row['question_id'])
        seen_rows.add(i)
    counts = Counter(r['cluster_rank'] for r in rows)
    expected = {r['cluster_rank']: r['core_count'] for r in read_json(core_root / 'summary.json')['clusters']}
    if counts != expected or set(counts) != set(range(1, 33)):
        raise ValueError('Core pool is incomplete')
    watched = {core_root / 'complete.json': file_hash(core_root / 'complete.json'),
               core_root / 'setup/plan.json': file_hash(core_root / 'setup/plan.json'),
               core_root / 'core_selected/samples.jsonl': marker['files']['core_selected/samples.jsonl'],
               root / 'setup/plan.json': file_hash(root / 'setup/plan.json'),
               root / 'setup/inputs.jsonl': ep['spec']['files']['inputs.jsonl'],
               root / 'complete.json': file_hash(root / 'complete.json'),
               root / 'embedding/job.json': file_hash(root / 'embedding/job.json'),
               **{root / name: complete['files'][name] for name in names}}
    return rows, vectors, index, core_plan, root, watched


def candidate_row(core):
    qid = question_id(core['question'])
    if qid != core['question_id'] or not isinstance(core['response'], str) or not core['response'].strip():
        raise ValueError('Question identity changed or reference solution is empty')
    return {'question_id': qid, 'sample_id': digest([qid, core['response']]), 'row_index': core['row_index'],
            **({'assistant_end_token': core['assistant_end_token']} if 'assistant_end_token' in core else {}),
            'question': core['question'], 'response': core['response'],
            'answer': core.get('answer', core.get('reference_answer')), 'source': 'jasonrqh/Math-CoT-20k',
            'messages': [{'role': 'user', 'content': core['question']+MATH_SUFFIX}],
            'annotation': core['annotation'],
            'structure_fps': {k: core[k] for k in ('cluster_id', 'cluster_rank', 'source_matrix_row',
                                                   'distance_rank', 'distance_to_centroid')}}


def eligible_candidates(rows, tokenizer, references, check_stop=lambda: None):
    overlap = OverlapIndex(references)
    candidates, audit = {}, []
    for number, core in enumerate(rows, 1):
        check_stop()
        row = candidate_row(core)
        item = {'question_id': row['question_id'], 'row_index': row['row_index'],
                'source_matrix_row': core['source_matrix_row'], 'cluster_rank': core['cluster_rank']}
        match = overlap.match(row)
        if match:
            item.update(eligible=False, reason='holdout_or_benchmark_overlap', overlap=match)
        else:
            encoded = encode_example(tokenizer, row, sys.maxsize)
            total, supervised = len(encoded['input_ids']), encoded['supervised_tokens']
            item.update(n_tokens=total, n_supervised=supervised, eligible=total <= MAX_LENGTH,
                        reason=None if total <= MAX_LENGTH else 'over_length')
            if total <= MAX_LENGTH:
                row.update(n_tokens=total, n_supervised=supervised)
                candidates[core['source_matrix_row']] = row
        audit.append(item)
        if number % 100 == 0 or number == len(rows):
            print(f'ELIGIBILITY {number}/{len(rows)}; usable={len(candidates)}', flush=True)
    return candidates, audit


def quota_report(candidates, core_plan):
    counts = Counter(row['structure_fps']['cluster_rank'] for row in candidates.values())
    requirements = {rank: max(m for k, m in GROUPS.values() if rank <= k) for rank in range(1, 33)}
    rows = [{'cluster_id': g['cluster_id'], 'cluster_rank': g['cluster_rank'], 'original_cluster_size': g['size'],
             'eligible_core_size': counts[g['cluster_rank']], 'required_for_largest_prefix': requirements[g['cluster_rank']],
             'sufficient': counts[g['cluster_rank']] >= requirements[g['cluster_rank']]}
            for g in core_plan['spec']['clusters']]
    return {'all_sufficient': all(r['sufficient'] for r in rows), 'clusters': rows}


def select_groups(candidates, vectors, check_stop=lambda: None):
    sequences = {}
    for rank in range(1, 33):
        members = sorted(i for i, row in candidates.items() if row['structure_fps']['cluster_rank'] == rank)
        required = max(m for k, m in GROUPS.values() if rank <= k)
        sequences[rank] = fps_order(vectors[members], members, required, check_stop)
        print(f'FPS t040-c{rank:03d}: {required}/{len(members)} candidates', flush=True)
    groups = {}
    for name, (k, m) in GROUPS.items():
        selected = []
        for rank in range(1, k+1):
            for picked in sequences[rank][:m]:
                row = deepcopy(candidates[picked['source_matrix_row']])
                row['structure_fps'].update(picked)
                selected.append(row)
        if len(selected) != SIZE or len({r['question_id'] for r in selected}) != SIZE:
            raise ValueError(f'{name}: expected 320 distinct training questions')
        groups[name] = selected
    return groups, sequences


def review_html(groups, quotas, config):
    body = ''.join(f'<tr><td>{name}</td><td>{GROUPS[name][0]}</td><td>{GROUPS[name][1]}</td><td>{len(rows)}</td>'
                   f'<td>{sum(r["n_supervised"] for r in rows)/len(rows):.1f}</td>'
                   f'<td><a href="prepared/{name}/train.jsonl">完整训练数据</a></td></tr>' for name, rows in groups.items())
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>结构簇与题干 FPS 四组训练</title>'
            '<style>body{max-width:1000px;margin:30px auto;font:16px/1.7 system-ui}td,th{padding:8px;border:1px solid #ccc}'
            'table{border-collapse:collapse;width:100%}</style><h1>结构簇与题干 FPS：四组各 320 条</h1>'
            '<p>每组从相同 Base 新建 LoRA，独立训练 30 轮。按原始簇大小取前 K 个簇，'
            '在其结构核心样本中检查训练资格，再按 context 向量做 FPS；同簇共用采样序列的前缀。</p>'
            f'<p>学习率 {config["learning_rate"]}；seed={config["seed"]}；检查点 {escape(str(EPOCHS))}。</p>'
            '<table><tr><th>组</th><th>K</th><th>M</th><th>总数</th><th>平均监督 token</th><th>数据</th></tr>'
            +body+'</table><p><a href="preflight.json">各簇数量检查</a> · '
            '<a href="candidate_audit.jsonl">逐样本资格记录</a> · <a href="selection.json">FPS 顺序与组间重合</a></p></html>')


def prepare(out, request, check_stop=lambda: None):
    out = Path(out).resolve()
    if (out / 'bundle').exists():
        plan = verify_bundle(out)
        if plan['protocol'] != PROTOCOL or plan['request'] != request:
            raise ValueError('Different experiment inputs; repeat the original command or choose a new --out')
        return plan
    if 'endoftext_from' in request:
        from dataset.structure_fps_endoftext import prepare_variant
        return prepare_variant(out, request, check_stop)
    baseline, panel_root = Path(request['base_run']), Path(request['panel_dir'])
    cores.separate_output(out, baseline, panel_root, Path(request['cores']))
    allowed = {'pipeline.lock'}
    for name in ('preflight.json', 'progress.json'):
        if (out / name).exists():
            old = read_json(out / name)
            if old.get('protocol') != PROTOCOL or old.get('request') != request:
                raise ValueError('Existing output belongs to another request')
            allowed.add(name)
            if name == 'preflight.json':
                allowed.add('candidate_audit.jsonl')
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name not in allowed and not p.name.startswith('.prepare-fps-') for p in out.iterdir()):
        raise ValueError('Output is not an empty FPS experiment; use a new --out')

    metadata = verify_run_inputs(baseline)
    identity_keys = ('config', 'model', 'data_files', 'tokenizer_files', 'semantics')
    if metadata['config_sha256'] != digest({k: metadata[k] for k in identity_keys}):
        raise ValueError('Original training configuration/data identity changed')
    model, semantics = metadata['model'], metadata['semantics']
    if (model['id'] != 'Qwen/Qwen3-4B-Base' or not re.fullmatch('[0-9a-f]{40}', model['revision'])
            or metadata['max_length'] != MAX_LENGTH or semantics.get('batch_size') != 1
            or semantics.get('gradient_accumulation_steps') != 1 or semantics.get('dtype') != 'bfloat16'
            or semantics.get('full_parameter') is not False):
        raise ValueError('Use the original pinned Qwen Base BF16 LoRA run, batch 1 and 10,240-token limit')
    config = training_config(metadata['config'])
    transfer, transfer_manifest = load_panel(panel_root)
    if set(r['task'] for r in transfer) != {'bbh', 'livecodebench'}:
        raise ValueError('--panel-dir must contain the existing BBH/LiveCodeBench evaluation panel')
    references = [r for name in ('holdout.jsonl', 'panel.jsonl', 'overlap_references.jsonl')
                  for r in iter_jsonl(baseline / 'data' / name)] + transfer
    references = list({r['question_id']: {k: r[k] for k in ('sample_id', 'question_id', 'question')}
                       for r in references}.values())
    rows, context, index, core_plan, embedding_root, watched = read_sources(request)
    cores.separate_output(out, embedding_root)
    watched.update({baseline / 'run.json': file_hash(baseline / 'run.json'),
                    **{baseline / 'data' / k: v for k, v in metadata['data_files'].items()},
                    **{baseline / 'tokenizer' / k: v for k, v in metadata['tokenizer_files'].items()},
                    panel_root / 'manifest.json': file_hash(panel_root / 'manifest.json'),
                    **{panel_root / k: v for k, v in transfer_manifest['files'].items()}})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(baseline / 'tokenizer', local_files_only=True)
    candidates, audit = eligible_candidates(rows, tokenizer, references, check_stop)
    quotas = {'protocol': PROTOCOL, 'request': request, **quota_report(candidates, core_plan),
              'core_pool_size': len(rows), 'eligible_pool_size': len(candidates),
              'excluded_by_reason': dict(Counter(r['reason'] for r in audit if not r['eligible']))}
    write_json(out / 'preflight.json', quotas)
    write_jsonl(out / 'candidate_audit.jsonl', audit)
    if not quotas['all_sufficient']:
        missing = [f'{r["cluster_id"]}: {r["eligible_core_size"]}/{r["required_for_largest_prefix"]}'
                   for r in quotas['clusters'] if not r['sufficient']]
        raise ValueError('Insufficient eligible core samples; no model loaded and no training started: '
                         + '; '.join(missing) + f'. See {out / "preflight.json"}')
    groups, sequences = select_groups(candidates, context, check_stop)
    selection = {'groups': {name: {'K': GROUPS[name][0], 'M': GROUPS[name][1], 'size': len(selected),
                  'mean_total_tokens': sum(r['n_tokens'] for r in selected)/SIZE,
                  'mean_supervised_tokens': sum(r['n_supervised'] for r in selected)/SIZE,
                  'max_total_tokens': max(r['n_tokens'] for r in selected),
                  'selected': [{'question_id': r['question_id'], 'sample_id': r['sample_id'],
                                'row_index': r['row_index'], **r['structure_fps']} for r in selected]}
                  for name, selected in groups.items()}, 'fps_sequences': sequences,
                 'overlap_counts': {a: {b: len({r['question_id'] for r in groups[a]} & {r['question_id'] for r in groups[b]})
                                       for b in groups} for a in groups},
                 'cluster_selection': 'First K original size-ranked clusters; never replace an undersized cluster',
                 'candidate_selection': 'Saved core only; full chat length <=10240; exclude holdout and four-benchmark overlap',
                 'fps': 'Euclidean on saved unit context vectors; first farthest from eligible context mean; '
                        'then maximize minimum distance to selected points; ties by original matrix row; shared prefixes'}
    with tempfile.TemporaryDirectory(prefix='.prepare-fps-', dir=out) as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        write_json(stage / 'config.json', config)
        write_json(stage / 'source_run.json', metadata)
        write_json(stage / 'source_core_plan.json', core_plan)
        write_json(stage / 'source_embedding_complete.json', read_json(embedding_root / 'complete.json'))
        write_json(stage / 'transfer_manifest.json', transfer_manifest)
        write_json(stage / 'preflight.json', quotas)
        write_json(stage / 'selection.json', selection)
        write_jsonl(stage / 'candidate_audit.jsonl', audit)
        write_jsonl(stage / 'core_samples.jsonl', rows)
        write_jsonl(stage / 'source_sample_index.jsonl', index)
        shutil.copyfile(embedding_root / 'context_embeddings.npy', stage / 'context_embeddings.npy')
        if file_hash(stage / 'context_embeddings.npy') != watched[embedding_root / 'context_embeddings.npy']:
            raise ValueError('Context vectors changed during copying')
        for name, selected in groups.items():
            check_stop()
            target = stage / 'prepared' / name
            target.mkdir(parents=True)
            for filename in ('holdout.jsonl', 'panel.jsonl', 'chat_template.jinja'):
                shutil.copyfile(baseline / 'data' / filename, target / filename)
                if file_hash(target / filename) != metadata['data_files'][filename]:
                    raise ValueError(f'Original input changed during copying: {filename}')
            write_jsonl(target / 'overlap_references.jsonl', references)
            shutil.copytree(baseline / 'tokenizer', target / 'tokenizer')
            if tree_hashes(target / 'tokenizer') != metadata['tokenizer_files']:
                raise ValueError('Tokenizer changed during copying')
            write_jsonl(target / 'train.jsonl', selected)
            inspections = [inspect_example(tokenizer, row, encode_example(tokenizer, row, MAX_LENGTH)) for row in selected[:3]]
            write_jsonl(target / 'inspection.jsonl', inspections)
            write_jsonl(target / 'annotations.jsonl', ({'question_id': r['question_id'], 'annotation': r['annotation']} for r in selected))
            write_jsonl(target / 'selection_index.jsonl', ({'matrix_row': i, 'question_id': r['question_id'],
                         **r['structure_fps']} for i, r in enumerate(selected)))
            ward.save_array(target / 'context_embeddings.npy', context[[r['structure_fps']['source_matrix_row'] for r in selected]])
            write_json(target / 'manifest.json', {'format_version': 1,
                'arguments': {'max_length': MAX_LENGTH, 'train_size': SIZE}, 'model': model,
                'sources': {'core_plan_identity': core_plan['identity'], 'base_run': str(baseline)},
                'selection': selection['groups'][name], 'stats': {'train': SIZE}, 'files': tree_hashes(target)})
        ward.atomic_text(stage / 'review.html', review_html(groups, quotas, config))
        freeze_code(stage)
        plan = {'protocol': PROTOCOL, 'created_at': now(), 'request': request, 'config': config, 'model': model,
                'max_length': MAX_LENGTH, 'updates_per_group': UPDATES, 'group_order': list(GROUPS),
                'groups': selection['groups'], 'numpy_version': np.__version__,
                'initialization': 'Each group starts pinned Base + fresh LoRA with the same seed; no cross-group continuation',
                'source_sha256': {str(path): sha for path, sha in watched.items()}, 'files': tree_hashes(stage)}
        plan['identity'] = digest(plan)
        write_json(stage / 'plan.json', plan)
        if any(file_hash(path) != sha for path, sha in watched.items()):
            raise ValueError('Source artifacts changed while constructing the four training sets')
        check_stop()
        stage.rename(out / 'bundle')
    return verify_bundle(out)
