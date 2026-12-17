"""Measure both next-token stop probabilities on 200 frozen K=4 training answers."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import math
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.structure_fps_eos_report import compare, summarize
from recipe.adapters import adapter_spec
from recipe.common import (append_jsonl, checkpoint_path, digest, environment, file_hash, iter_jsonl,
                           read_json, recover_jsonl, seed_everything, snapshot_code, write_json, write_jsonl)
from recipe.encoding import encode_example
from recipe.evaluation import bind_output
from recipe.modeling import causal_model, load_model
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline
from recipe.replay import IDENTITY_KEYS
from recipe.resume import verify_run_inputs

DEFAULT_RUN = 'runs/structure-fps-320x30-s42/k04-m80'
EPOCHS = (0, 30)
TOKENS = ('im_end', 'endoftext')
EXTRA_CODE = ('__init__.py', 'evaluate_structure_fps_eos.py', 'structure_fps_eos_report.py',
              'curated_benchmark_report.py')


def select_training_rows(rows, seed):
    # train.jsonl is ordered by cluster and then by FPS rank. A prefix would omit a cluster.
    ranks = [r['structure_fps']['cluster_rank'] for r in rows]
    if (Counter(ranks) != {1: 80, 2: 80, 3: 80, 4: 80}
            or any(len({r[key] for r in rows}) != 320 for key in ('sample_id', 'question_id'))):
        raise ValueError('Expected the 320 distinct K=4, M=80 training rows')
    rng = random.Random(seed)
    indices = [i for k in range(1, 5)
               for i in rng.sample([j for j, rank in enumerate(ranks) if rank == k], 50)]
    return [rows[i] for i in sorted(indices)]


def check_run(run):
    meta = verify_run_inputs(run)
    cfg = meta['config']
    if (digest({k: meta[k] for k in IDENTITY_KEYS}) != meta['config_sha256']
            or 'train.jsonl' not in meta['data_files'] or not meta['tokenizer_files']
            or cfg['expected_train_size'] != 320 or cfg['epochs'] != 30
            or meta['model']['id'] != 'Qwen/Qwen3-4B-Base' or cfg['finetuning']['base_quantization'] != 'none'):
        raise ValueError('Expected the original 320 × 30 Qwen3-4B-Base BF16 LoRA training run')
    checkpoints = {}
    for epoch in EPOCHS:
        path = checkpoint_path(run, epoch)
        marker = read_json(path / 'complete.json')
        if marker['config_sha256'] != meta['config_sha256'] or marker['step'] != epoch * 320:
            raise ValueError(f'Wrong training run or update step for {path}')
        adapter_spec(path, finetuning=cfg['finetuning'], base_model=meta['model'])
        checkpoints[str(epoch)] = file_hash(path / 'complete.json')
    return meta, checkpoints


def stop_ids(tokenizer):
    ids = {}
    for name in TOKENS:
        text = f'<|{name}|>'
        token_id = tokenizer.convert_tokens_to_ids(text)
        if type(token_id) is not int or tokenizer.decode([token_id], skip_special_tokens=False) != text:
            raise ValueError(f'Invalid stop token in the training tokenizer: {text}')
        ids[name] = token_id
    if len(set(ids.values())) != 2 or ids['endoftext'] != tokenizer.eos_token_id:
        raise ValueError('Expected separate Qwen chat end and Base EOS tokens')
    return ids


def training_prefix(tokenizer, row, max_length, ids):
    encoded = encode_example(tokenizer, row, max_length)
    if (encoded is None or len(encoded['input_ids']) != row['n_tokens']
            or encoded['supervised_tokens'] != row['n_supervised']):
        raise ValueError(f'Training encoding changed for {row["sample_id"]}')
    # Inspect labels, not input_ids: a user turn ends with a masked im_end too.
    names = {value: name for name, value in ids.items()}
    positions = [i for i, label in enumerate(encoded['labels']) if label in names]
    pos = encoded['assistant_end']
    if (positions != [pos] or pos <= encoded['prompt_length']
            or encoded['input_ids'][pos] != encoded['labels'][pos]):
        raise ValueError(f'Expected one supervised assistant stop for {row["sample_id"]}')
    prefix = encoded['input_ids'][:pos]  # No target token, template trailer or padding.
    info = {k: row[k] for k in ('sample_id', 'question_id', 'row_index')}
    info.update(cluster_rank=row['structure_fps']['cluster_rank'], target=names[encoded['labels'][pos]],
                target_id=encoded['labels'][pos], target_position=pos, prefix_sha256=digest(prefix))
    return info, prefix


def prepare(run, out, seed, tokenizer, meta, checkpoints, check_stop):
    ids = stop_ids(tokenizer)
    selected = select_training_rows(list(iter_jsonl(run / 'data/train.jsonl')), seed)
    cases = []
    for row in selected:
        check_stop()
        cases.append(training_prefix(tokenizer, row, meta['max_length'], ids))
    setup = out / 'setup'
    if not setup.exists() and any(p.name != 'pipeline.lock' for p in out.iterdir()):
        raise ValueError(f'Unrelated files in {out}. Use a fresh --out directory.')
    bind_output(setup, {
        'protocol': 'structure-fps-train200-eos-v1', 'run': str(run), 'run_sha256': file_hash(run / 'run.json'),
        'train_sha256': meta['data_files']['train.jsonl'], 'model': meta['model'], 'stop_ids': ids,
        'seed': seed, 'per_cluster': 50, 'epochs': list(EPOCHS), 'checkpoint_sha256': checkpoints,
        'samples': [info for info, _ in cases], 'scripts': {n: file_hash(ROOT / 'dataset' / n) for n in EXTRA_CODE},
    })
    samples = setup / 'train.jsonl'
    if samples.exists():
        if list(iter_jsonl(samples)) != selected:
            raise ValueError('Saved training sample selection changed')
    else:
        write_jsonl(samples, selected)
    if not (setup / 'code').exists():
        snapshot_code(setup / 'code')
    (setup / 'code/dataset').mkdir(exist_ok=True)
    for name in EXTRA_CODE:
        target = setup / 'code/dataset' / name
        if not target.exists():
            shutil.copy2(ROOT / 'dataset' / name, target)
    if not (setup / 'environment.json').exists():
        write_json(setup / 'environment.json', environment())
    print(f'TRAIN {len(selected)}/320, seed={seed}, stop_ids={ids}, '
          f'targets={dict(Counter(info["target"] for info, _ in cases))}', flush=True)
    return ids, cases, selected


def score_prefix(model, prefix, ids):
    """Evaluate p(token | exact training prefix) with one full-vocabulary projection."""
    import torch
    with torch.inference_mode():
        qwen = causal_model(model)  # Includes PEFT's injected LoRA projections.
        tokens = torch.tensor([prefix], device=next(qwen.parameters()).device, dtype=torch.long)
        hidden = qwen.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                            use_cache=False).last_hidden_state
        logits = qwen.lm_head(hidden[:, -1, :])[0].double()
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite next-token logits')
        # Normalize over the entire vocabulary, with no sampling parameters or stop processors.
        logp = logits.log_softmax(dim=-1)
        result = {'top1_id': int(logits.argmax())}
        for name, idx in ids.items():
            result['logp_' + name] = float(logp[idx])
            result['p_' + name] = math.exp(result['logp_' + name])
            result['rank_' + name] = 1 + int((logits > logits[idx]).sum())
        result['p_stop'] = result['p_im_end'] + result['p_endoftext']
        return result


def evaluate_epoch(run, out, epoch, meta, tokenizer, ids, cases, check_stop):
    path = out / f'epoch-{epoch:03d}'
    log = path / 'samples.jsonl'
    scores = recover_jsonl(log)
    if len(scores) > len(cases) or any(
            r['epoch'] != epoch or any(r[k] != v for k, v in info.items())
            for r, (info, _) in zip(scores, cases)):
        raise ValueError(f'Saved scores do not match the fixed sample order at {path}')
    print(f'EPOCH {epoch} saved={len(scores)}/{len(cases)}', flush=True)
    if len(scores) < len(cases):
        import torch
        check_stop()
        cfg = meta['config']
        seed_everything(cfg['seed'], cfg['deterministic'])
        model = load_model(checkpoint_path(run, epoch), attention=cfg['attention_implementation'],
                           finetuning=cfg['finetuning'], base_model=meta['model'])
        model.eval()
        for info, prefix in cases[len(scores):]:
            check_stop()
            row = dict(info, epoch=epoch, **score_prefix(model, prefix, ids))
            row['top1_token'] = tokenizer.decode([row['top1_id']], skip_special_tokens=False)
            append_jsonl(log, row)
            scores.append(row)
            print(f'epoch={epoch} {len(scores)}/{len(cases)} row={row["row_index"]} '
                  f'p_im_end={row["p_im_end"]:.6g} p_endoftext={row["p_endoftext"]:.6g} '
                  f'p_stop={row["p_stop"]:.6g}', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = summarize(scores, ids)
    write_json(path / 'summary.json', summary)
    print(f'MEAN epoch={epoch} P(im_end)={summary["mean_p_im_end"]:.8g} '
          f'P(endoftext)={summary["mean_p_endoftext"]:.8g} P(stop)={summary["mean_p_stop"]:.8g}', flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=DEFAULT_RUN, help='Original K=4, M=80 LoRA run')
    parser.add_argument('--seed', type=int, default=42, help='Random selection within each cluster')
    parser.add_argument('--out', help='Default: RUN/evaluations/eos-train200-s{seed}-v1')
    parser.add_argument('--prepare-only', action='store_true', help='Verify and encode without loading weights')
    args = parser.parse_args()
    configure_runtime()
    from transformers import AutoTokenizer
    run = artifact_path(args.run)
    meta, checkpoints = check_run(run)
    out = artifact_path(args.out) if args.out else run / 'evaluations' / f'eos-train200-s{args.seed}-v1'
    print(f'Output: {out}', flush=True)
    with Pipeline(out) as job:
        tokenizer = AutoTokenizer.from_pretrained(run / 'tokenizer', local_files_only=True)
        ids, cases, selected = prepare(run, out, args.seed, tokenizer, meta, checkpoints, job.check_stop)
        if args.prepare_only:
            return
        before, after = [evaluate_epoch(run, out, e, meta, tokenizer, ids, cases, job.check_stop) for e in EPOCHS]
        compare(out, selected, before, after, ids, args.seed)
        print(f'COMPLETE {len(selected)} paired training answers. Report: {out / "report.html"}', flush=True)


if __name__ == '__main__':
    main()
