"""VM action embeddings -> normalized action means -> Euclidean Ward candidates."""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from dataset.action_vectors import aggregate_actions, export_reports, read_steps, unit_vectors, ward_cuts
from recipe.common import digest, environment, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline

PROTOCOL = 'qwen3-open-actions-ward-v1'
CODE = ('dataset/__init__.py', 'dataset/cluster_open_actions.py', 'dataset/action_vectors.py',
        'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')


def checked_files(root, files):
    for name, sha in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Frozen file changed: {name}')


def save_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temp.open('wb') as f:
        np.save(f, values, allow_pickle=False)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def verify_setup(out):
    plan = read_json(out / 'setup/plan.json')
    if plan['identity'] != digest(plan['spec']) or plan['spec']['protocol'] != PROTOCOL:
        raise ValueError('Action clustering plan changed')
    checked_files(out / 'setup', plan['spec']['files'])
    return plan


def prepare(out, source, request):
    source = source / 'extracted_250.jsonl' if source.is_dir() else source
    if out == source.parent or source.is_relative_to(out):
        raise ValueError('Use a separate output directory')
    if (out / 'setup').exists():
        plan = verify_setup(out)
        if plan['spec']['request'] != request:
            raise ValueError('Resume arguments changed; use the original command or a new --out')
        return plan
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.setup-partial-') for p in out.iterdir()):
        raise ValueError('Output contains artifacts without a valid setup')
    stage = out / ('.setup-partial-' + uuid.uuid4().hex)
    stage.mkdir()
    copied = stage / ('input' + source.suffix.lower())
    shutil.copy2(source, copied)
    _, steps = read_steps(copied, request['expected_questions'])
    actions = {s['normalized_action'] for s in steps}
    if len(actions) < max(request['clusters']):
        raise ValueError(f'Only {len(actions)} distinct actions; cannot cut {max(request["clusters"])} clusters')
    write_jsonl(stage / 'steps.jsonl', steps)
    for name in CODE:
        target = stage / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    spec = {'protocol': PROTOCOL, 'request': request, 'questions': len({s['question_id'] for s in steps}),
            'steps': len(steps), 'unique_actions': len(actions), 'source_sha256': file_hash(copied),
            'text_format': 'Action: {original open_action}\nDescription: {original desc}; no extra task instruction',
            'name_normalization': 'collapse Unicode whitespace, trim, casefold; preserve punctuation',
            'algorithm': 'L2 each occurrence; average all occurrences per name; L2 mean; Ward Euclidean on unique names',
            'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
    plan = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
    write_json(stage / 'plan.json', plan)
    stage.rename(out / 'setup')
    print(f'Prepared {len(steps)} steps / {len(actions)} normalized actions', flush=True)
    return plan


def embedding_versions():
    return {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'huggingface-hub', 'numpy')}


def embedding_job(out, plan):
    folder = out / 'embedding'; folder.mkdir(exist_ok=True)
    path = folder / 'job.json'
    if path.exists():
        job = read_json(path)
        if job['identity'] != digest(job['spec']) or job['spec']['plan_identity'] != plan['identity']:
            raise ValueError('Embedding job changed')
        return job
    from huggingface_hub import HfApi
    settings = plan['spec']['request']
    revision = settings['revision']
    if not re.fullmatch('[0-9a-f]{40}', revision):
        revision = HfApi().model_info(settings['model'], revision=revision).sha
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Model revision did not resolve to an immutable commit')
    spec = {'plan_identity': plan['identity'], 'model': settings['model'], 'revision': revision,
            'pooling': 'last nonpadding token', 'dtype': 'bfloat16', 'attention': 'sdpa',
            'versions': embedding_versions(), 'normalization': 'L2 float64 then float32 persisted',
            'batch_size': settings['batch_size'], 'step_count': plan['spec']['steps']}
    job = {'identity': digest(spec), 'spec': spec}
    write_json(path, job)
    write_json(folder / 'environment.json', environment())
    return job


def load_chunks(out, job):
    folder, found = out / 'embedding/chunks', {}
    spec = job['spec']
    expected = {i: min(i + spec['batch_size'], spec['step_count']) for i in range(0, spec['step_count'], spec['batch_size'])}
    dimension = None
    for marker in sorted(folder.glob('*.json')):
        record = read_json(marker)
        start = record['start']
        if (start not in expected or start in found or record['stop'] != expected[start]
                or record['job_identity'] != job['identity'] or marker.name != f'batch-{start:06d}.json'):
            raise ValueError('Unexpected embedding chunk')
        payload = marker.with_suffix('.npy')
        if file_hash(payload) != record['sha256']:
            raise ValueError('Embedding chunk damaged')
        vectors = np.load(payload, allow_pickle=False)
        if (vectors.ndim != 2 or len(vectors) != record['stop'] - start or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
            raise ValueError('Invalid normalized step embeddings')
        if dimension is not None and vectors.shape[1] != dimension:
            raise ValueError('Embedding dimension changed between chunks')
        dimension = vectors.shape[1]
        found[start] = vectors
    return found


def embed_batches(out, job, texts, encode, check_stop=lambda: None):
    """Atomic chunk commits; an interrupted, uncommitted payload can be retried."""
    done = load_chunks(out, job)
    size = job['spec']['batch_size']
    if len(texts) != job['spec']['step_count']:
        raise ValueError('Embedding text count changed')
    for start in range(0, len(texts), size):
        check_stop()
        if start in done:
            continue
        stop = min(start + size, len(texts))
        values = unit_vectors(encode(texts[start:stop])).astype(np.float32)
        if len(values) != stop - start:
            raise ValueError('Embedding output count changed')
        if done and values.shape[1] != next(iter(done.values())).shape[1]:
            raise ValueError('Embedding dimension changed on resume')
        payload = out / f'embedding/chunks/batch-{start:06d}.npy'
        save_array(payload, values)
        write_json(payload.with_suffix('.json'), {'job_identity': job['identity'], 'start': start,
                   'stop': stop, 'sha256': file_hash(payload)})
        done[start] = values
        print(f'EMBED {sum(len(v) for v in done.values())}/{len(texts)} steps', flush=True)
    return np.concatenate([done[i] for i in sorted(done)])


def embed(out, plan, steps, check_stop):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    job = embedding_job(out, plan)
    if job['spec']['versions'] != embedding_versions():
        raise ValueError('Embedding software versions changed; restore them or use a new output')
    cached = load_chunks(out, job)
    if sum(len(v) for v in cached.values()) == len(steps):
        return job, np.concatenate([cached[i] for i in sorted(cached)])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use the VM CUDA GPU with BF16 support')
    model_name, revision = job['spec']['model'], job['spec']['revision']
    config = AutoConfig.from_pretrained(model_name, revision=revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side='left', trust_remote_code=False)
    texts = [s['embedding_text'] for s in steps]
    token_rows = []
    cap = min(plan['spec']['request']['max_tokens'], config.max_position_embeddings)
    for i, text in enumerate(texts):
        check_stop()
        ids = tokenizer(text, truncation=False)['input_ids']
        if not ids or len(ids) > cap:
            raise ValueError(f'Step {i} has {len(ids)} tokens, limit {cap}; no silent truncation')
        token_rows.append({'step_index': i, 'input_ids': ids})
    token_path = out / 'embedding/input_tokens.jsonl'
    if token_path.exists() and list(iter_jsonl(token_path)) != token_rows:
        raise ValueError('Tokenized inputs changed on resume')
    write_jsonl(token_path, token_rows)
    write_json(out / 'embedding/model_config.json', config.to_dict())
    write_json(out / 'embedding/runtime.json', {'gpu': torch.cuda.get_device_name(0), 'versions': embedding_versions()})
    check_stop()
    model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=False,
                                     torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    def encode(batch):
        values = tokenizer(batch, padding=True, truncation=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            hidden = model(**values, use_cache=False).last_hidden_state
            # Left padding ensures the final position is the final real token.
            if not bool(values['attention_mask'][:, -1].all()):
                raise ValueError('Expected left padding and a real final token')
            return hidden[:, -1].float().cpu().numpy()
    try:
        result = embed_batches(out, job, texts, encode, check_stop)
    finally:
        del model
        torch.cuda.empty_cache()
    return job, result


def cluster(out, plan, job, steps, vectors):
    import scipy
    if job['spec']['plan_identity'] != plan['identity']:
        raise ValueError('Vectors belong to another source')
    identity = {'plan_identity': plan['identity'], 'embedding_job_identity': job['identity'],
                'numpy_version': np.__version__, 'scipy_version': scipy.__version__}
    path = out / 'clustering_identity.json'
    if path.exists() and read_json(path) != identity:
        raise ValueError('Clustering software/inputs changed; restore them or use a new output')
    write_json(path, identity)
    actions, means = aggregate_actions(steps, vectors)
    tree, reports = ward_cuts(actions, means, plan['spec']['request']['clusters'])
    save_array(out / 'step_embeddings.npy', vectors)
    save_array(out / 'action_embeddings.npy', means)
    save_array(out / 'ward_linkage.npy', tree)
    write_jsonl(out / 'actions.jsonl', actions)
    summary = {'plan_identity': plan['identity'], 'embedding_job_identity': job['identity'],
               'questions': plan['spec']['questions'], 'steps': len(steps), 'unique_actions': len(actions),
               'embedding_dimension': means.shape[1], 'model': job['spec']['model'], 'revision': job['spec']['revision'],
               'cluster_counts': list(reports), 'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
               'linkage': 'ward', 'metric': 'euclidean', 'frequency_weighting': 'occurrences in action mean; one point per name in Ward',
               'representatives': 'top two distinct desc strings by cosine to normalized action mean; step order breaks ties'}
    export_reports(out / 'reports', actions, tree, reports, summary)
    write_json(out / 'complete.json', {'plan_identity': plan['identity'], 'embedding_job_identity': job['identity'],
               'steps': len(steps), 'actions': len(actions),
               'files': {p.relative_to(out).as_posix(): file_hash(p) for p in
                         [out / 'step_embeddings.npy', out / 'action_embeddings.npy', out / 'ward_linkage.npy',
                          out / 'actions.jsonl', *(p for p in (out / 'reports').rglob('*') if p.is_file())]}})
    print(f'Finished: {out / "reports/index.html"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='artifacts/extracted_250/extracted_250.jsonl')
    p.add_argument('--out', default='runs/actions-250-qwen3-4b-ward-v1')
    p.add_argument('--model', choices=['Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Embedding-4B', 'Qwen/Qwen3-Embedding-8B'], default='Qwen/Qwen3-Embedding-4B')
    p.add_argument('--revision', default='main')
    p.add_argument('--clusters', default='20,21,22,23,24,25')
    p.add_argument('--expected-questions', type=int, default=250)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--stage', choices=['all', 'prepare', 'embed', 'cluster'], default='all')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    counts = sorted(set(int(x) for x in args.clusters.split(',')))
    if not counts or min(counts) < 2 or min(args.batch_size, args.max_tokens, args.expected_questions) < 1:
        p.error('Invalid cluster counts/batch size/token limit/question count')
    if os.name != 'posix':
        raise RuntimeError('Execute on the Linux VM. Local tests use synthetic vectors only.')
    configure_runtime()
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            plan = verify_setup(out)
            steps = list(iter_jsonl(out / 'setup/steps.jsonl'))
            if args.stage == 'cluster':
                job = read_json(out / 'embedding/job.json')
                if job['identity'] != digest(job['spec']):
                    raise ValueError('Embedding job changed')
                chunks = load_chunks(out, job)
                if sum(len(v) for v in chunks.values()) != len(steps):
                    raise ValueError('Embeddings incomplete; resume all/embed first')
                vectors = np.concatenate([chunks[i] for i in sorted(chunks)])
            else:
                job, vectors = embed(out, plan, steps, pipeline.check_stop)
            pipeline.check_stop()
            if args.stage in ('all', 'cluster'):
                cluster(out, plan, job, steps, vectors)
        return
    source, out = artifact_path(args.input), artifact_path(args.out)
    request = {'input': str(source), 'model': args.model, 'revision': args.revision, 'clusters': counts,
               'expected_questions': args.expected_questions, 'batch_size': args.batch_size, 'max_tokens': args.max_tokens}
    with Pipeline(out) as pipeline:
        prepare(out, source, request)
        if args.stage == 'prepare':
            return
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/cluster_open_actions.py',
                         '--worker', out, '--stage', args.stage], code)


if __name__ == '__main__':
    main()
