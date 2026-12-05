"""VM: Base conditional likelihood of the frozen pass@4 reference solutions."""
from __future__ import annotations

import argparse
import asyncio
import csv
from html import escape
import importlib.metadata
import io
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.likelihood_utils import describe, encode_full, extract_logprobs, load_scores, save_score
from dataset.prepare_base_pass4 import as_question, validate_sample, verify_selection
from dataset.report_likelihood import aggregate, write_text
from recipe.common import append_jsonl, digest, environment, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.encoding import inspect_example
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline

PROTOCOL = 'pass4-cleaned-reference-base-likelihood-v1'
CODE_FILES = ('dataset/__init__.py', 'dataset/score_pass4_references.py', 'dataset/likelihood_utils.py',
              'dataset/prepare_base_pass4.py', 'dataset/report_likelihood.py', 'recipe/common.py',
              'recipe/data.py', 'recipe/encoding.py', 'recipe/paths.py', 'recipe/pipeline.py')


def versions():
    found = {n: importlib.metadata.version(n) for n in ('vllm', 'torch', 'transformers', 'numpy')}
    if found['vllm'] != '0.11.0':
        raise ValueError('Use the existing vllm==0.11.0 environment')
    return found


def checked_files(root, files):
    for name, sha in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Frozen input/code changed: {name}')


def verify_job(out):
    setup = out / 'setup'
    job = read_json(setup / 'job.json')
    if (job['identity'] != digest(job['spec']) or job['spec']['protocol'] != PROTOCOL
            or read_json(setup / 'complete.json') != {'job_sha256': file_hash(setup / 'job.json')}):
        raise ValueError('Likelihood job identity changed')
    checked_files(setup, job['spec']['files'])
    return job


def reference_rows(setup, limit=None):
    _, panel = verify_selection(setup / 'selection')
    seen_rows, seen_ids = set(), set()
    count = 0
    for i, row in enumerate(iter_jsonl(setup / 'selection/samples.jsonl')):
        validate_sample(row)
        if i >= len(panel) or as_question(row) != panel[i]:
            raise ValueError('Reference text does not match the frozen pass@4 question')
        if row['row_index'] in seen_rows or row['question_id'] in seen_ids:
            raise ValueError('Duplicate question or original row in pass@4 selection')
        seen_rows.add(row['row_index']); seen_ids.add(row['question_id'])
        count += 1
        if limit is None or i < limit:
            yield row
    if count != len(panel) or limit is not None and limit > count:
        raise ValueError('Reference count differs from the selected questions')


def prepare(out, source, request, check_stop=lambda: None):
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate output directory outside the pass@4 run')
    if (out / 'setup').exists():
        job = verify_job(out)
        if job['spec']['request'] != request:
            raise ValueError('Resume arguments changed; repeat the same command or use a new --out')
        return job
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.setup-partial-') for p in out.iterdir()):
        raise ValueError('Nonempty likelihood output has no recognized setup')
    source_setup = source / 'setup'
    plan = read_json(source_setup / 'plan.json')
    if (read_json(source_setup / 'complete.json') != {'plan_sha256': file_hash(source_setup / 'plan.json')}
            or plan['protocol'] != 'cleaned-math-cot-base-pass4-v1'
            or plan['model_mode'] != 'base_only_no_adapter'):
        raise ValueError('Expected a verified Base pass@4 run')
    checked_files(source_setup, plan['files'])
    model = plan['model']
    if model['id'] != 'Qwen/Qwen3-4B-Base' or not re.fullmatch('[0-9a-f]{40}', model['revision']):
        raise ValueError('Expected pinned Qwen3-4B-Base without an adapter')
    # The run's setup is immutable. Never read or modify its live generation/grade logs.
    stage = out / ('.setup-partial-' + uuid.uuid4().hex)
    stage.mkdir()
    shutil.copytree(source_setup / 'selection', stage / 'selection')
    shutil.copytree(source_setup / 'tokenizer', stage / 'tokenizer')
    shutil.copy2(source_setup / 'plan.json', stage / 'source_plan.json')
    rows = list(reference_rows(stage, request['limit']))
    if len(rows) != (request['limit'] or plan['questions']):
        raise ValueError('Requested reference count differs from source plan')
    check_stop()
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model['id'], revision=model['revision'], trust_remote_code=False)
    if config.model_type != 'qwen3':
        raise ValueError('Expected dense Qwen3')
    write_json(stage / 'base_config.json', config.to_dict())
    for name in CODE_FILES:
        target = stage / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    spec = {'protocol': PROTOCOL, 'request': request, 'model': model, 'versions': versions(),
            'selected_rows': len(rows), 'source_questions': plan['questions'], 'adapter': None, 'dtype': 'bfloat16',
            'context_length': int(config.max_position_embeddings),
            'semantics': 'P(cleaned reference solution + im_end | question chat prompt); teacher forcing; excludes prompt and trailing newline',
            'ranking': 'mean_logprob descending; original row_index ascending for ties',
            'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
    job = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
    write_json(stage / 'job.json', job)
    write_json(stage / 'complete.json', {'job_sha256': file_hash(stage / 'job.json')})
    check_stop()
    stage.rename(out / 'setup')
    write_json(out / 'environment.json', environment())
    return job


def description(row, encoded, position):
    # The cleaned bundle omits publisher metadata retained by the raw-corpus scorer.
    canonical = {**row, 'original_metadata': row.get('original_metadata') or {}}
    return {**describe(canonical, encoded), 'selection_position': position,
            'pass4_sample_id': 'math-cot-pass4-' + row['question_id']}


def prepare_index(out, job, rows, tokenizer, check_stop=lambda: None):
    marker = out / 'prepared.json'
    if marker.exists():
        saved = read_json(marker)
        if saved['job_identity'] != job['identity'] or saved['index_sha256'] != file_hash(out / 'index.jsonl'):
            raise ValueError('Tokenization index changed')
        index = list(iter_jsonl(out / 'index.jsonl'))
        if [r['sample_id'] for r in rows] != [r['sample_id'] for r in index]:
            raise ValueError('Tokenization index does not match references')
        return index
    index, inspections = [], []
    for i, row in enumerate(rows):
        check_stop()
        encoded = encode_full(tokenizer, row, job['spec']['context_length'])
        index.append(description(row, encoded, i))
        if i < 3:
            inspections.append(inspect_example(tokenizer, row, encoded))
        if (i + 1) % 100 == 0:
            print(f'PREPARE REFERENCES {i+1}/{len(rows)}', flush=True)
    write_jsonl(out / 'index.jsonl', index)
    write_jsonl(out / 'inspection.jsonl', inspections)
    write_json(marker, {'job_identity': job['identity'], 'index_sha256': file_hash(out / 'index.jsonl'),
                        'rows': len(rows), 'max_total_tokens': max(r['total_tokens'] for r in index)})
    return index


def build_report(out, job, rows, index, scores=None):
    if scores is None:
        scores = load_scores(out, job, index)
    ranked = [{**r, 'rank': i+1} for i, r in enumerate(sorted(scores.values(), key=lambda r: (-r['mean_logprob'], r['row_index'])))]
    summary = {'job_identity': job['identity'], 'model': job['spec']['model'], 'selected_rows': len(rows),
               'scored_rows': len(scores), 'complete': len(scores) == len(rows),
               'metric': 'normalized_likelihood = exp(mean assistant-token logprob); NOT solving accuracy',
               'all': aggregate(ranked) if ranked else None, 'top100': aggregate(ranked[:100]) if ranked else None,
               'bottom100': aggregate(ranked[-100:]) if ranked else None,
               'highest': ranked[0] if ranked else None, 'lowest': ranked[-1] if ranked else None}
    target = out / 'report'
    target.mkdir(exist_ok=True)
    write_json(target / 'summary.json', summary)
    write_jsonl(target / 'scores.jsonl', ranked)
    buffer = io.StringIO(newline='')
    fields = ['rank', 'row_index', 'question_id', 'sample_id', 'pass4_sample_id', 'source', 'n_tokens',
              'mean_nll', 'mean_logprob', 'normalized_likelihood', 'sum_logprob', 'sequence_log10_likelihood',
              'perplexity', 'end_token_logprob', 'token_file']
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
    writer.writeheader(); writer.writerows(ranked)
    write_text(target / 'scores.csv', buffer.getvalue())
    body = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>参考解答似然度</title>',
            '<style>body{max-width:1100px;margin:30px auto;font:16px/1.6 sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}</style>',
            f'<h1>Base 对清理后参考解答的条件似然度</h1><p>完成 {len(scores):,}/{len(rows):,} 条；'
            '仅统计助手的推理、最终答案和结束符。题目不计分。归一化似然为 token 概率的几何平均，并非解题正确率。</p>',
            '<p><a href="scores.csv">逐题 CSV</a> · <a href="scores.jsonl">逐题 JSONL</a> · '
            '<a href="summary.json">汇总</a> · <a href="../setup/selection/samples.jsonl">全部题目与清理后参考解答</a></p>',
            '<table><tr><th>范围</th><th>条数</th><th>平均归一化似然</th><th>平均 NLL</th></tr>']
    for key, title in [('all', '全部已完成'), ('top100', '似然最高至多100条'), ('bottom100', '似然最低至多100条')]:
        s = summary[key]
        if s:
            body.append(f'<tr><td>{title}</td><td>{s["count"]}</td><td>{s["mean_normalized_likelihood"]:.6f}</td><td>{s["mean_nll"]:.6f}</td></tr>')
    body.append('</table><p>未完成的样本不计入统计；样本不足200条时最高/最低组可能重叠。</p>')
    examples = {r['row_index']: r for r in ranked[:100] + ranked[-100:]}
    original = {r['row_index']: r for r in rows}
    for r in sorted(examples.values(), key=lambda r: r['rank']):
        row = original[r['row_index']]
        body.append(f'<details><summary>排名 {r["rank"]} · row {r["row_index"]} · {r["n_tokens"]} tokens · '
                    f'似然 {r["normalized_likelihood"]:.6f}</summary><p>question_id: {r["question_id"]}</p>'
                    f'<h3>题目</h3><pre>{escape(row["question"])}</pre><h3>数据集短答案</h3><pre>{escape(str(row["answer"]))}</pre>'
                    f'<h3>本次评分的完整清理后参考解答</h3><pre>{escape(row["response"])}</pre></details>')
    write_text(target / 'report.html', '\n'.join(body) + '</html>')
    if summary['complete']:
        write_json(out / 'complete.json', {'job_identity': job['identity'], 'samples': len(rows),
                   'records': {p.name: file_hash(p) for p in sorted((out / 'records').glob('*.json'))}})
    print(f'LIKELIHOOD REPORT {len(scores)}/{len(rows)}: {target / "report.html"}', flush=True)
    return summary


async def score_pending(engine, sampling, out, job, rows, tokenizer, index, done):
    expected = {r['row_index']: r for r in index}
    pending = iter((i, row) for i, row in enumerate(rows) if row['row_index'] not in done)
    started, initial = time.monotonic(), len(done)
    async def worker():
        for i, row in pending:
            encoded = encode_full(tokenizer, row, job['spec']['context_length'])
            desc = description(row, encoded, i)
            if desc != expected[row['row_index']]:
                raise ValueError('Scoring tokenization differs from prepared index')
            rid = f'reference-{row["row_index"]}'
            try:
                final = None
                async for result in engine.generate({'prompt_token_ids': encoded['input_ids']}, sampling, rid):
                    if result.finished:
                        final = result
                if final is None:
                    raise ValueError('vLLM returned no completed prompt logprobs')
                score = save_score(out, job['identity'], desc, encoded, extract_logprobs(final, encoded))
            except BaseException:
                try:
                    await asyncio.wait_for(engine.abort(rid), timeout=5)
                except Exception:
                    pass
                raise
            done[row['row_index']] = score
            eta = (len(rows) - len(done)) * (time.monotonic() - started) / (len(done) - initial)
            print(f'REFERENCE SCORE {len(done)}/{len(rows)} row={row["row_index"]} tokens={score["n_tokens"]} '
                  f'nll={score["mean_nll"]:.6f} likelihood={score["normalized_likelihood"]:.6f} eta={eta/3600:.2f}h', flush=True)
            write_json(out / 'progress.json', {'completed': len(done), 'total': len(rows), 'updated_at': now(), 'eta_seconds': eta})
            if len(done) % 100 == 0:
                build_report(out, job, rows, index, done)
    tasks = [asyncio.create_task(worker()) for _ in range(job['spec']['request']['concurrency'])]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def execute(out, job, rows, tokenizer, index, done):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support is required')
    spec, engine, stopped = job['spec'], None, []
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    def stop(signum):
        if not stopped:
            stopped.append(signum)
            print('Stopping reference likelihood; committed rows retained. Repeat the command to resume.', flush=True)
            task.cancel()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop, signum)
    try:
        settings = spec['request']
        options = {'model': spec['model']['id'], 'revision': spec['model']['revision'],
                   'tokenizer': str(out / 'setup/tokenizer'), 'trust_remote_code': False, 'dtype': 'bfloat16',
                   'tensor_parallel_size': 1, 'enable_lora': False, 'enable_prefix_caching': False,
                   'enable_chunked_prefill': True, 'enforce_eager': True, 'max_model_len': spec['context_length'],
                   'max_num_seqs': settings['concurrency'], 'max_num_batched_tokens': settings['max_num_batched_tokens'],
                   'gpu_memory_utilization': settings['gpu_memory_utilization'], 'generation_config': 'vllm', 'seed': 42}
        write_json(out / 'engine_options.json', options)
        append_jsonl(out / 'engine_startups.jsonl', {'timestamp': now(), 'options': options,
                     'gpu': torch.cuda.get_device_name(0), 'already_completed': len(done)})
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
        # Score observed prompt tokens. The single output token is discarded.
        sampling = SamplingParams(prompt_logprobs=0, max_tokens=1, temperature=1.0, top_p=1.0,
                                  top_k=-1, min_p=0.0, repetition_penalty=1.0, ignore_eos=True,
                                  detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
        await score_pending(engine, sampling, out, job, rows, tokenizer, index, done)
    except asyncio.CancelledError:
        if stopped:
            return 128 + stopped[0]
        raise
    finally:
        if engine is not None:
            engine.shutdown()
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pass4-run', default='runs/math-cot-base-pass4-10000-s42-timeouts-v1')
    p.add_argument('--out', default='runs/math-cot-pass4-reference-likelihood-s42')
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--max-num-batched-tokens', type=int, default=1024)
    p.add_argument('--gpu-memory-utilization', type=float, default=.85)
    p.add_argument('--limit', type=int, help='Smoke only: score first N selected references in a separate output directory')
    p.add_argument('--stage', choices=['all', 'prepare', 'report'], default='all')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    if (args.concurrency < 1 or args.max_num_batched_tokens < args.concurrency
            or not 0 < args.gpu_memory_utilization < 1 or args.limit is not None and args.limit < 1):
        p.error('Invalid concurrency/token budget/memory fraction/limit')
    if os.name != 'posix':
        raise RuntimeError('Run this scorer on the Linux VM; offline tests need no model')
    configure_runtime()
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            job = verify_job(out)
            rows = list(reference_rows(out / 'setup', job['spec']['request']['limit']))
            if args.stage == 'report':
                saved = read_json(out / 'prepared.json')
                if saved['job_identity'] != job['identity'] or saved['index_sha256'] != file_hash(out / 'index.jsonl'):
                    raise ValueError('Prepared index changed')
                build_report(out, job, rows, list(iter_jsonl(out / 'index.jsonl')))
                return
            if versions() != job['spec']['versions']:
                raise ValueError('Scoring environment changed; resume with the original versions')
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(out / 'setup/tokenizer', local_files_only=True)
            index = prepare_index(out, job, rows, tokenizer, pipeline.check_stop)
            if args.stage == 'prepare':
                print(f'Reference supervision inspection: {out / "inspection.jsonl"}', flush=True)
                return
            done = load_scores(out, job, index)
            pipeline.check_stop()
            print(f'Retained reference likelihoods: {len(done)}/{len(rows)}', flush=True)
            try:
                if len(done) < len(rows):
                    status = asyncio.run(execute(out, job, rows, tokenizer, index, done))
                    if status:
                        raise SystemExit(status)
            finally:
                build_report(out, job, rows, index, done)
        return
    out, source = artifact_path(args.out), artifact_path(args.pass4_run)
    request = {'pass4_run': str(source), 'limit': args.limit, 'concurrency': args.concurrency,
               'max_num_batched_tokens': args.max_num_batched_tokens, 'gpu_memory_utilization': args.gpu_memory_utilization}
    with Pipeline(out) as pipeline:
        if args.stage == 'report' and not (out / 'setup').exists():
            raise ValueError('No likelihood job to report')
        prepare(out, source, request, pipeline.check_stop)
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/score_pass4_references.py',
                         '--worker', out, '--stage', args.stage], code)


if __name__ == '__main__':
    main()
