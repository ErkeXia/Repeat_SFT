"""VM: one normalized structure vector and one original-question vector per sample."""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.sample_embeddings import (DIMENSION, VIEWS, check_complete, embed_batches, finalize, load_chunks,
                                       prepare, tokenized_inputs, validate_job, verify_setup)
from recipe.common import append_jsonl, digest, environment, iter_jsonl, now, read_json, write_json
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline


def embedding_versions():
    return {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'huggingface-hub', 'numpy')}


def embedding_job(out, plan, *, versions=None, resolve_revision=None):
    path = out / 'embedding/job.json'
    if path.exists():
        job = read_json(path)
        validate_job(job, plan)
        return job
    reference, request = plan['spec']['model_reference'], plan['spec']['request']
    revision = reference['revision']
    if not re.fullmatch('[0-9a-f]{40}', revision):
        if resolve_revision is None:
            from huggingface_hub import HfApi
            resolve_revision = lambda model, rev: HfApi().model_info(model, revision=rev).sha
        revision = resolve_revision(reference['model'], revision)
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Embedding revision must resolve to an immutable model commit')
    spec = {'plan_identity': plan['identity'], 'model': reference['model'], 'revision': revision,
            'dimension': DIMENSION, 'questions': plan['spec']['questions'], 'views': list(VIEWS),
            'pooling': 'last nonpadding token', 'dtype': 'bfloat16', 'attention': 'sdpa',
            'normalization': 'Independent L2 per sample per view, computed in float64 and saved in float32',
            'versions': versions if versions is not None else embedding_versions(),
            **{k: request[k] for k in ('batch_size', 'max_tokens', 'max_batch_tokens')}}
    job = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
    write_json(path, job)
    return job


def embed(out, plan, check_stop):
    configure_runtime()
    job = embedding_job(out, plan)
    if check_complete(out, plan, job):
        return job
    cached = {view: load_chunks(out, job, view) for view in VIEWS}
    if all(sum(len(v) for v in chunks.values()) == plan['spec']['questions'] for chunks in cached.values()):
        return job  # All GPU work survived; only final assembly may remain.
    if job['spec']['versions'] != embedding_versions():
        raise ValueError('Embedding software versions changed; restore them or use a new --out')
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use the VM GPU environment with CUDA and BF16 support')
    model_name, revision = job['spec']['model'], job['spec']['revision']
    print(f'LOAD {model_name}@{revision}; BF16; SDPA; two sample views', flush=True)
    config = AutoConfig.from_pretrained(model_name, revision=revision, trust_remote_code=False)
    if config.hidden_size != DIMENSION:
        raise ValueError('Unexpected Qwen3-Embedding-4B hidden dimension')
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side='left', trust_remote_code=False)
    rows = list(iter_jsonl(out / 'setup/inputs.jsonl'))
    # Check every complete input before downloading/loading the model weights.
    tokens = tokenized_inputs(out, job, rows, tokenizer, config.max_position_embeddings, check_stop)
    write_json(out / 'embedding/model_config.json', config.to_dict())
    append_jsonl(out / 'embedding/runtime.jsonl', {'at': now(), 'gpu': torch.cuda.get_device_name(0),
                                                 'versions': embedding_versions(), 'environment': environment()})
    check_stop()
    model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=False,
                                     torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    def encode(batch):
        inputs = tokenizer.pad([{'input_ids': r['input_ids'], 'attention_mask': [1]*len(r['input_ids'])}
                                for r in batch], padding=True, return_tensors='pt').to(model.device)
        if not bool(inputs['attention_mask'][:, -1].all()):
            raise ValueError('Expected left padding with a real token at the final position')
        with torch.inference_mode():
            hidden = model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            return hidden[:, -1].float().cpu().numpy()
    try:
        for view in VIEWS:
            embed_batches(out, job, view, tokens[view], encode, check_stop)
    finally:
        del model
        torch.cuda.empty_cache()
    return job


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', default='artifacts/actions15-final5000/annotations.jsonl')
    p.add_argument('--source-run', default='runs/actions15-final-two-v1', help='Final complete valid run with original questions')
    p.add_argument('--out', default='runs/actions15-sample-embeddings-v1')
    reference = p.add_mutually_exclusive_group()
    reference.add_argument('--embedding-run', help='Prior action-clustering run; reuse its exact model commit')
    reference.add_argument('--revision', help='Explicit model revision; without either option main is resolved once and pinned')
    p.add_argument('--expected-questions', type=int, default=5000)
    p.add_argument('--batch-size', type=int, default=16, help='Maximum samples per saved batch')
    p.add_argument('--max-batch-tokens', type=int, default=8192, help='Padded-token budget per GPU forward; long individual texts stay whole')
    p.add_argument('--max-tokens', type=int, default=32768, help='Maximum tokens per complete text; overlong inputs fail without truncation')
    p.add_argument('--stage', choices=('all', 'prepare', 'assemble'), default='all')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.expected_questions, args.batch_size, args.max_tokens, args.max_batch_tokens) < 1:
        p.error('Counts and limits must be positive')
    if args.stage == 'all' and os.name != 'posix':
        raise RuntimeError('Run embeddings on the Linux VM. Local verification uses synthetic vectors only.')
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            plan = verify_setup(out)
            job = read_json(out / 'embedding/job.json') if args.stage == 'assemble' else embed(out, plan, pipeline.check_stop)
            pipeline.check_stop()
            finalize(out, plan, job)
        return
    annotations, source_run, out = artifact_path(args.annotations), artifact_path(args.source_run), artifact_path(args.out)
    reference_run = artifact_path(args.embedding_run) if args.embedding_run else None
    request = {'annotations': str(annotations), 'source_run': str(source_run),
               'embedding_run': str(reference_run) if reference_run else None, 'revision': args.revision,
               'expected_questions': args.expected_questions, 'batch_size': args.batch_size,
               'max_batch_tokens': args.max_batch_tokens, 'max_tokens': args.max_tokens}
    with Pipeline(out) as pipeline:
        prepare(out, annotations, source_run, request, pipeline.check_stop)
        if args.stage == 'prepare':
            return
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/embed_sample_views.py',
                         '--worker', out, '--stage', args.stage], code)


if __name__ == '__main__':
    main()
