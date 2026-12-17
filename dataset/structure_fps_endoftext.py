"""Derive an EOS ablation from the frozen 5k annotation pool and the actual FPS training lists."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from dataset import scan_structure_ward as ward
from dataset import select_structure_cores as cores
from dataset import structure_fps_training as fps
from dataset.likelihood_training import tree_hashes, verify_bundle
from dataset.train_likelihood_extremes import check_run
from recipe.common import (digest, file_hash, iter_jsonl, now, read_json, validate_prepared,
                           write_json, write_jsonl)
from recipe.encoding import BASE_EOS, CHAT_END, assistant_end_token, encode_example, inspect_example

POOL_SIZE = 5000


def check_swap(tokenizer, row):
    """Validate the exact one-token difference, even for pool rows over the SFT length cap."""
    if assistant_end_token(row) != CHAT_END:
        raise ValueError('Expected an original im_end training row')
    old = encode_example(tokenizer, row, sys.maxsize)
    new = encode_example(tokenizer, dict(row, assistant_end_token=BASE_EOS), sys.maxsize)
    pos = old['assistant_end']
    old_id = tokenizer.convert_tokens_to_ids(CHAT_END)
    new_id = tokenizer.convert_tokens_to_ids(BASE_EOS)
    for key in ('input_ids', 'labels'):
        a, b = old[key], new[key]
        if a[pos] != old_id or b[pos] != new_id or a[:pos] != b[:pos] or a[pos+1:] != b[pos+1:]:
            raise ValueError(f'{row["sample_id"]}: incorrect end replacement in {key}')
    if any(old[k] != new[k] for k in ('prompt_length', 'assistant_end', 'supervised_tokens', 'attention_mask')):
        raise ValueError(f'{row["sample_id"]}: changed prompt or supervision boundary')
    return len(new['input_ids']), new['supervised_tokens'], pos


def full_source(root, core_plan, source):
    """Recover the original responses for all 40 clusters, including the eight outside the core export."""
    spec = core_plan['spec']
    embedding = read_json(root / 'setup/source_embedding_plan.json')
    if (embedding['identity'] != spec['embedding_plan_identity']
            or digest(embedding['spec']) != embedding['identity'] or spec['questions'] != POOL_SIZE):
        raise ValueError('Wrong embedding plan or sample count')
    original = source / 'exports/valid_annotations.jsonl'
    manifest = source / 'exports/manifest.json'
    hashes = embedding['spec']['source_sha256']
    if file_hash(original) != hashes['source_valid'] or file_hash(manifest) != hashes['source_manifest']:
        raise ValueError('Use the exact completed annotation export used for embeddings')
    rows = {}
    for row in iter_jsonl(original):
        key = row['question_id']
        if key in rows or row['status'] != 'ok' or row.get('unresolved_reason') is not None:
            raise ValueError(f'Duplicate or unresolved annotation: {key}')
        rows[key] = row
    if len(rows) != POOL_SIZE:
        raise ValueError('Full annotation pool incomplete')
    return rows


def copy_scan(pool, plan, labels):
    """The t=40 export already has all assignments. Also carry over other saved cuts when present."""
    scan = Path(plan['spec']['sources']['scan_run'])
    if not (scan / 'complete.json').is_file():
        return [40]
    marker = read_json(scan / 'complete.json')
    if marker['plan_identity'] != plan['spec']['scan_plan_identity']:
        raise ValueError('Saved Ward scan does not match the original clusters')
    names = ('ward_linkage.npy', 'ward_tree.json', 'labels_by_t.npy', 'scan_summary.json', 'scan_summary.csv')
    for name in names:
        shutil.copyfile(scan / name, pool / name)
    ward.check_files(pool, {name: marker['files'][name] for name in names})
    ts = read_json(pool / 'scan_summary.json')['t_values']
    matrix = np.load(pool / 'labels_by_t.npy', allow_pickle=False)
    if matrix.shape != (POOL_SIZE, len(ts)) or not np.array_equal(matrix[:, ts.index(40)], labels):
        raise ValueError('Ward scan labels are not aligned with the frozen t=40 cut')
    return ts


def make_pool(stage, root, source, plan, tokenizer, check_stop):
    pool = stage / 'pool'
    pool.mkdir()
    original = full_source(root, plan, source)
    index = ward.read_index(stage / 'source_sample_index.jsonl', POOL_SIZE)
    if file_hash(stage / 'source_sample_index.jsonl') != file_hash(root / 'setup/sample_index.jsonl'):
        raise ValueError('Original structure and context matrix row orders differ')
    for name in ('labels.npy', 'structure_embeddings.npy', 'source_cut.json'):
        shutil.copyfile(root / 'setup' / name, pool / name)
    for name in ('centroids.npy', 'centroid_index.jsonl'):
        shutil.copyfile(root / name, pool / name)
    labels = np.load(pool / 'labels.npy', allow_pickle=False)
    if (labels.shape != (POOL_SIZE,) or set(labels.tolist()) != set(range(1, 41))
            or plan['spec']['request']['t'] != 40 or plan['spec']['request']['top_clusters'] != 32):
        raise ValueError('Expected the original t=40, top-32 selection')
    cuts = copy_scan(pool, plan, labels)
    selected = {r['source_matrix_row']: r for r in iter_jsonl(root / 'all_selected/samples.jsonl')}
    audit = {r['source_matrix_row']: r for r in iter_jsonl(stage / 'candidate_audit.jsonl')}
    groups = defaultdict(list)
    chosen = {}
    selection = read_json(stage / 'selection.json')
    for group in fps.GROUPS:
        for entry in selection['groups'][group]['selected']:
            groups[entry['source_matrix_row']].append(group)
    sequence = {r['source_matrix_row']: r for order in selection['fps_sequences'].values() for r in order}
    checks = []

    def generate():
        for i, item in enumerate(index):
            check_stop()
            qid = item['question_id']
            row = original[qid]
            rank = int(labels[i])
            saved = selected.get(i)
            if (row['row_index'] != item['row_index'] or (saved is not None) != (rank <= 32)
                    or (saved and (saved['question_id'] != qid or saved['cluster_rank'] != rank
                                   or saved['question'] != row['question'] or saved['response'] != row['response']
                                   or saved['annotation'] != row['steps']))):
                raise ValueError(f'Original membership, text or annotation mismatch at matrix row {i}')
            core = bool(saved and saved['kept_in_core'])
            if core != (i in audit) or (core and audit[i]['question_id'] != qid):
                raise ValueError(f'Core/eligibility mismatch at matrix row {i}')
            sample = fps.candidate_row(dict(row, annotation=row['steps'], source_matrix_row=i,
                cluster_rank=rank, cluster_id=f't040-c{rank:03d}',
                distance_rank=saved['distance_rank'] if saved else None,
                distance_to_centroid=saved['distance_to_centroid'] if saved else None))
            length, count, pos = check_swap(tokenizer, sample)
            sample.update(n_tokens=length, n_supervised=count, assistant_end_token=BASE_EOS)
            if i in sequence:
                sample['structure_fps'].update(sequence[i])
            if i in groups:
                # Compare the complete training row, including the original prompt and FPS distances.
                chosen[i] = digest(sample)
            sample['structure_fps'].update(kept_in_core=core, in_top32=rank <= 32,
                eligible_for_fps=audit[i]['eligible'] if core else None, selected_groups=groups.get(i, []))
            sample['annotation_sample_id'] = row.get('sample_id')
            checks.append({'source_matrix_row': i, 'question_id': qid, 'sample_id': sample['sample_id'],
                           'row_index': row['row_index'], 'target_position': pos, 'n_tokens': length,
                           'n_supervised': count, 'cluster_rank': rank, 'kept_in_core': core})
            if (i+1) % 100 == 0 or i+1 == POOL_SIZE:
                print(f'VERIFIED {i+1}/{POOL_SIZE} · one supervised end token changed per row', flush=True)
            yield sample

    write_jsonl(pool / 'samples.jsonl', generate())
    write_jsonl(pool / 'verification.jsonl', checks)
    return chosen, {'samples': len(checks), 'verified_single_token_changes': len(checks), 'ward_cuts': cuts,
                    'old_token': CHAT_END, 'old_id': tokenizer.convert_tokens_to_ids(CHAT_END),
                    'new_token': BASE_EOS, 'new_id': tokenizer.convert_tokens_to_ids(BASE_EOS),
                    'within_length_limit': sum(c['n_tokens'] <= fps.MAX_LENGTH for c in checks),
                    'top32': len(selected), 'core': len(audit), 'unique_in_groups': len(chosen)}


def convert_group(stage, group, tokenizer, chosen, selection):
    folder = stage / 'prepared' / group
    manifest = validate_prepared(folder)
    rows = [dict(r, assistant_end_token=BASE_EOS) for r in iter_jsonl(folder / 'train.jsonl')]
    if (len(rows) != fps.SIZE or len({r['question_id'] for r in rows}) != fps.SIZE
            or [r['sample_id'] for r in rows] != [s['sample_id'] for s in selection['selected']]
            or any(chosen.get(r['structure_fps']['source_matrix_row']) != digest(r) for r in rows)):
        raise ValueError(f'{group}: original training content or FPS order disagrees with the verified pool')
    write_jsonl(folder / 'train.jsonl', rows)
    write_jsonl(folder / 'inspection.jsonl', (inspect_example(tokenizer, r, encode_example(tokenizer, r, fps.MAX_LENGTH))
                                              for r in rows[:3]))
    manifest['arguments']['assistant_end_token'] = BASE_EOS
    for name in ('train.jsonl', 'inspection.jsonl'):
        manifest['files'][name] = file_hash(folder / name)
    write_json(folder / 'manifest.json', manifest)
    validate_prepared(folder)
    print(f'INHERITED {group}: {len(rows)} identical samples in original order', flush=True)
    return rows


def prepare_variant(out, request, check_stop=lambda: None):
    from transformers import AutoTokenizer

    experiment = Path(request['endoftext_from'])
    base = experiment / 'bundle'
    original = verify_bundle(experiment)
    if (original['protocol'] != fps.PROTOCOL or original['group_order'] != list(fps.GROUPS)
            or 'endoftext_from' in original['request']):
        raise ValueError('Use the original four-group FPS experiment as --endoftext-from')
    root = Path(request['cores'] or original['request']['cores'])
    cores_plan = cores.load_plan(root)
    source = Path(request['source_run'] or cores_plan['spec']['sources']['source_run'])
    cores.separate_output(out, experiment, root, source)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name not in ('pipeline.lock', 'progress.json') and not p.name.startswith('.prepare-eos-')
           for p in out.iterdir()):
        raise ValueError('Choose a fresh --out for the endoftext experiment')
    marker = read_json(root / 'complete.json')
    if (cores_plan != read_json(base / 'source_core_plan.json')
            or marker['plan_identity'] != cores_plan['identity']
            or file_hash(root / 'core_selected/samples.jsonl') != file_hash(base / 'core_samples.jsonl')):
        raise ValueError('Core selection differs from the original training experiment')
    ward.check_files(root, marker['files'])
    first = base / 'prepared' / next(iter(fps.GROUPS)) / 'tokenizer'
    tokenizer_files = tree_hashes(first)
    for group in fps.GROUPS:
        if (experiment / group / 'run.json').exists():
            check_run(experiment, group, original)
        if tree_hashes(base / 'prepared' / group / 'tokenizer') != tokenizer_files:
            raise ValueError('The original groups have different tokenizers')
    tokenizer = AutoTokenizer.from_pretrained(first, local_files_only=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-eos-', dir=out) as tmp:
        stage = Path(tmp) / 'bundle'
        # Reuse only data, never checkpoint weights, recoveries or the old training code.
        shutil.copytree(base, stage, ignore=shutil.ignore_patterns('code', 'plan.json'))
        ward.check_files(stage, {name: sha for name, sha in original['files'].items() if not name.startswith('code/')})
        chosen, summary = make_pool(stage, root, source, cores_plan, tokenizer, check_stop)
        write_jsonl(stage / 'core_samples.jsonl', (dict(r, assistant_end_token=BASE_EOS)
                    for r in iter_jsonl(base / 'core_samples.jsonl')))
        groups = {}
        for group in fps.GROUPS:
            check_stop()
            groups[group] = convert_group(stage, group, tokenizer, chosen, original['groups'][group])
        summary.update(groups={g: len(rows) for g, rows in groups.items()}, original_identity=original['identity'])
        write_json(stage / 'pool/summary.json', summary)
        page = fps.review_html(groups, read_json(stage / 'preflight.json'), original['config'])
        ward.atomic_text(stage / 'review.html', page.replace('</h1>', '</h1><p>沿用原始分组与顺序。'
                         '仅将助手解答结束符替换为 &lt;|endoftext|&gt;。<a href="pool/summary.json">逐题核对汇总</a></p>'))
        fps.freeze_code(stage)
        plan = dict(original, request=request, created_at=now(), endoftext=summary,
                    source_experiment_request=original['request'], files=tree_hashes(stage))
        plan.pop('identity')
        plan['identity'] = digest(plan)
        write_json(stage / 'plan.json', plan)
        check_stop()
        stage.rename(out / 'bundle')
    return verify_bundle(out)
