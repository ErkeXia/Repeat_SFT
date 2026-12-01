"""SERVER: MATH500 -> GPQA -> BBH -> LCB; ascending epochs; vLLM test@3."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from html import escape
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_vllm import configure_vllm_runtime, runtime_identity
from recipe.adapters import adapter_spec
from recipe.common import (checkpoint_path, digest, environment, file_hash, iter_jsonl, now, read_json,
                           snapshot_code, write_json)
from recipe.evaluation import bind_output
from recipe.lcb_docker import DEFAULT_IMAGE, DockerJudge
from recipe.math_eval import freeze_panel
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import LOCK_ENV, Pipeline
from recipe.replay import evaluation_epochs
from recipe.resume import verified_code, verify_run_inputs
from recipe.storage import GIB, require_free_space
from recipe.test3 import (COUNTS, PROTOCOL, TASKS, attempts, epoch_dir, grade_epoch, report, validated_grades)
from recipe.transfer_eval import load_panel, partition
from recipe.vllm_generation import completed_rows, engine_options, generate_epoch, sampling_options, validate_config
from dataset.evaluate_likelihood_extremes import freeze_transfer, overlap_checks
from dataset.likelihood_training import tree_hashes

DEFAULT_EPOCHS = '0,1,2,3,4,5,6,7,8,16'
EXTRA_CODE = ('__init__.py', 'evaluate_edited_high100.py', 'evaluate_likelihood_extremes.py',
              'likelihood_training.py', 'likelihood_utils.py', 'EDITED_HIGH100_BENCHMARKS.md')


def epochs_from(value):
    epochs = [int(v.strip()) for v in value.split(',')]
    if not epochs or min(epochs) < 0 or len(epochs) != len(set(epochs)):
        raise ValueError('Epochs must be unique nonnegative integers')
    return sorted(epochs)


def panel_for(job, task):
    directory = job / 'suite' / ('math-panel' if task in ('math500', 'gpqa') else 'transfer-panel')
    panel, _ = load_panel(directory)
    return [q for q in panel if q['task'] == task], directory


def verify(job):
    suite = job / 'suite'
    if read_json(suite / 'complete.json') != {'plan_sha256': file_hash(suite / 'plan.json')}:
        raise ValueError('Frozen suite plan changed')
    plan = read_json(suite / 'plan.json')
    if plan['protocol'] != PROTOCOL or plan['tasks'] != list(TASKS):
        raise ValueError('Unexpected evaluation protocol')
    verified_code(suite / 'code', plan['code_sha256'])
    for name, expected in plan['files'].items():
        path = (suite / name).resolve()
        if not path.is_relative_to(suite.resolve()) or file_hash(path) != expected:
            raise ValueError(f'Frozen evaluation inputs changed: {name}')
    run = Path(plan['run'])
    meta = verify_run_inputs(run)
    if file_hash(run / 'run.json') != plan['run_sha256']:
        raise ValueError('Run metadata changed')
    for epoch, expected in plan['checkpoints'].items():
        checkpoint = checkpoint_path(run, int(epoch))
        if file_hash(checkpoint / 'complete.json') != expected:
            raise ValueError(f'Checkpoint changed: {epoch}')
        adapter_spec(checkpoint, finetuning=meta['config']['finetuning'], base_model=meta['model'])
    return plan


def prepare(run, source, job, args):
    epochs = epochs_from(args.epochs)
    if (job / 'suite').exists():
        plan = verify(job)
        if (plan['run'] != str(run) or plan['panel_source'] != str(source) or plan['epochs'] != epochs
                or args.image and args.image != plan['image_requested']
                or args.judge_config and read_json(args.judge_config) != read_json(job / 'suite/judge.json')):
            raise ValueError('Resume inputs differ; use the original command or a new --job-name')
        return plan
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.suite-partial-') for p in job.iterdir()):
        raise ValueError('Use a new empty job directory')
    meta = verify_run_inputs(run)
    if meta.get('replay') or meta['config']['finetuning']['base_quantization'] != 'none':
        raise ValueError('Expected a standard BF16 LoRA training run')
    if not set(epochs) <= set(evaluation_epochs(meta)):
        raise ValueError('Requested epochs were not saved; do not silently skip missing checkpoints')
    checkpoints = {}
    for epoch in epochs:
        checkpoint = checkpoint_path(run, epoch)
        marker = read_json(checkpoint / 'complete.json')
        if (marker['config_sha256'] != meta['config_sha256']
                or marker['step'] != epoch * meta['config']['expected_train_size']):
            raise ValueError('Checkpoint belongs to another training trajectory')
        adapter_spec(checkpoint, finetuning=meta['config']['finetuning'], base_model=meta['model'])
        checkpoints[str(epoch)] = file_hash(checkpoint / 'complete.json')
    math = list(iter_jsonl(run / 'data/panel.jsonl'))
    transfer, _ = load_panel(source)
    partition(transfer)
    if Counter(q['task'] for q in math + transfer) != COUNTS:
        raise ValueError('Expected fixed 128 MATH500 + 64 GPQA + 100 BBH + 100 LCB questions')
    audit = overlap_checks({'train': list(iter_jsonl(run / 'data/train.jsonl'))}, math, transfer)['train']
    if audit['matches']:
        raise ValueError(f'Training/evaluation overlap: {audit["matches"][:3]}')
    import math_verify  # Fail early; dependency errors must not be counted as incorrect answers.
    judge = DockerJudge(args.image or DEFAULT_IMAGE, read_json(args.judge_config or ROOT / 'configs/lcb_grading.json'))
    preflight = judge.preflight()
    generation = read_json(ROOT / 'configs/generation.json')
    engine = validate_config(read_json(ROOT / 'configs/vllm.json'))
    if (generation['max_new_tokens'], generation['temperature'], generation['top_p'], generation['top_k']) != (8192, .6, .95, 20):
        raise ValueError('Expected existing 8192/.6/.95/20 sampling protocol')
    require_free_space(job, 10 * GIB)
    stage = job / ('.suite-partial-' + uuid.uuid4().hex)
    stage.mkdir()
    code_hash = snapshot_code(stage / 'code')
    for name in EXTRA_CODE:
        target = stage / 'code/dataset' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / 'dataset' / name, target)
    training_sha = meta['data_files']['train.jsonl']
    freeze_panel(run / 'data/panel.jsonl', stage / 'math-panel', training_sha)
    freeze_transfer(source, stage / 'transfer-panel', training_sha, audit)
    write_json(stage / 'overlap.json', audit)
    write_json(stage / 'judge.json', judge.config)
    plan = {'protocol': PROTOCOL, 'created_at': now(), 'run': str(run), 'run_sha256': file_hash(run / 'run.json'),
            'panel_source': str(source), 'epochs': epochs, 'tasks': list(TASKS), 'counts': COUNTS,
            'checkpoints': checkpoints, 'generation': generation, 'engine': engine,
            'image_requested': args.image or DEFAULT_IMAGE, 'image': judge.image, 'preflight': preflight,
            'code_sha256': code_hash, 'attempts_per_question': 3, 'responses': sum(COUNTS.values()) * len(epochs) * 3,
            'strategy': 'all three independent attempts concurrently; no feedback; at most eight active requests',
            'seed_policy': 'stable_seed(generation.seed, original_sample_id + :try-N); same trial seed across epochs',
            'epoch_zero': 'pinned Base with no LoRA request', 'files': tree_hashes(stage)}
    write_json(stage / 'plan.json', plan)
    write_json(stage / 'complete.json', {'plan_sha256': file_hash(stage / 'plan.json')})
    stage.rename(job / 'suite')
    return verify(job)


def evidence(job, task, plan):
    files = {}
    panel, _ = panel_for(job, task)
    for epoch in plan['epochs']:
        directory = epoch_dir(job, task, epoch)
        validated_grades(directory, panel, epoch)
        for rel in ('generation/identity.json', 'generation/responses.jsonl', 'generation/complete.json',
                    'grades/identity.json', 'grades/graded.jsonl', 'grades/complete.json'):
            files[f'epoch-{epoch:03d}/{rel}'] = file_hash(directory / rel)
    for name in ('report.html', 'summary.json', 'accuracy.csv', 'samples.jsonl', 'manifest.json'):
        files['report/' + name] = file_hash(job / task / 'report' / name)
    return files


def task_complete(job, task, plan):
    marker = job / task / 'complete.json'
    if not marker.exists():
        return False
    if read_json(marker) != {'suite_sha256': file_hash(job / 'suite/plan.json'), 'files': evidence(job, task, plan)}:
        raise ValueError(f'Completed benchmark evidence changed: {task}')
    return True


def overview(job, plan):
    html = ['<!doctype html><meta charset="utf-8"><title>四任务 test@3</title><h1>四任务 test@3</h1>',
            '<p>任务依次完成，节点升序。每题三次独立采样，至少一次正确即通过。</p><ul>']
    for task in TASKS:
        path = job / task / 'report/summary.json'
        count = len(read_json(path)['completed_epochs']) if path.exists() else 0
        html.append(f'<li>{escape(task)}：{count}/{len(plan["epochs"])} 节点' +
                    (f' · <a href="{task}/report/report.html">报告</a>' if path.exists() else '') + '</li>')
    (job / 'report.html').write_text('\n'.join(html) + '</ul>', encoding='utf-8')


def execute(job, plan, pipeline, report_only=False):
    for task in TASKS:
        pipeline.check_stop()
        if report_only:
            panel, _ = panel_for(job, task)
            report(job, task, plan['epochs'], panel)
            continue
        if not task_complete(job, task, plan):
            write_json(job / 'progress.json', {'stage': 'benchmark', 'task': task, 'epochs': plan['epochs']})
            print(f'BENCHMARK {TASKS.index(task)+1}/4: {task}; epochs={plan["epochs"]}; test@3', flush=True)
            code = job / 'suite/code'
            pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/evaluate_edited_high100.py',
                             '--worker', job, '--task', task], code)
            if not task_complete(job, task, plan):
                raise RuntimeError(f'Benchmark incomplete: {task}; restart the same command')
        overview(job, plan)
        print(f'BENCHMARK SAVED: {job / task / "report/report.html"}', flush=True)
    overview(job, plan)
    if not report_only:
        write_json(job / 'complete.json', {'suite_sha256': file_hash(job / 'suite/plan.json'),
                   'benchmarks': {t: file_hash(job / t / 'complete.json') for t in TASKS}})
        write_json(job / 'progress.json', {'stage': 'complete'})


async def grade_child(job, task, epoch):
    code = job / 'suite/code'
    options = {'pass_fds': (int(os.environ[LOCK_ENV]),)} if os.name == 'posix' and LOCK_ENV in os.environ else {}
    child = await asyncio.create_subprocess_exec(sys.executable, '-B', '-u',
                str(code / 'dataset/evaluate_edited_high100.py'), '--worker', str(job),
                '--task', task, '--grade-epoch', str(epoch), cwd=code, **options)
    try:
        result = await child.wait()
        if result:
            raise RuntimeError(f'Grading exited {result}; saved answers retained')
    finally:
        if child.returncode is None:
            child.terminate()
            await child.wait()


async def run_epochs(job, task, plan, prepared, engine_factory, lora_factory, sampling_factory, output_kind,
                     grader=grade_child):
    """Keep one Base engine per benchmark; fully grade each epoch before advancing."""
    engine = None
    panel, _ = panel_for(job, task)
    expanded = attempts(panel)
    try:
        for epoch in plan['epochs']:
            directory = epoch_dir(job, task, epoch)
            out = directory / 'generation'
            bind_output(out, {'suite_sha256': file_hash(job / 'suite/plan.json'), 'task': task, 'epoch': epoch,
                        'checkpoint_sha256': plan['checkpoints'][str(epoch)], 'settings': plan['generation'],
                        'selected_ids': [r['sample_id'] for r in expanded], 'backend': 'vllm',
                        'backend_config': prepared['identity'], 'base_only': epoch == 0})
            done = completed_rows(out, expanded, prepared['prompts'], epoch, plan['generation'],
                                  prepared['eos_id'], prepared['end_id'])
            if len(done) != len(expanded):
                if engine is None:
                    engine = engine_factory(prepared['options'])
                    print(f'vLLM Base loaded once for {task}; concurrency=8; three trials per question', flush=True)
                # Epoch zero uses exactly Base; later epochs load the saved adapter.
                lora = None if epoch == 0 else lora_factory(f'epoch-{epoch:03d}', epoch + 1,
                                  str(checkpoint_path(Path(plan['run']), epoch)))
                await generate_epoch(engine, lora, expanded, prepared['prompts'], out, epoch,
                                     plan['generation'], prepared['tokenizer'], prepared['eos_id'], prepared['end_id'],
                                     sampling_factory, output_kind, f'{task} test@3 (attempts)')
            else:
                write_json(out / 'complete.json', {'samples': len(expanded), 'responses_sha256': file_hash(out / 'responses.jsonl')})
            await grader(job, task, epoch)
            report(job, task, plan['epochs'], panel)
            print(f'{task} epoch={epoch} report updated: {job / task / "report/report.html"}', flush=True)
        write_json(job / task / 'complete.json', {'suite_sha256': file_hash(job / 'suite/plan.json'),
                   'files': evidence(job, task, plan)})
    finally:
        if engine is not None:
            engine.shutdown()


async def task_worker(job, task, plan):
    configure_vllm_runtime()
    from transformers import AutoConfig, AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    run = Path(plan['run'])
    metadata = verify_run_inputs(run)
    tokenizer = AutoTokenizer.from_pretrained(run / 'tokenizer', local_files_only=True)
    all_panel = [q for t in TASKS for q in panel_for(job, t)[0]]
    all_prompts = {q['sample_id']: tokenizer.apply_chat_template(q['messages'], tokenize=True, add_generation_prompt=True)
                   for q in all_panel}
    config = AutoConfig.from_pretrained(metadata['model']['id'], revision=metadata['model']['revision'], trust_remote_code=False)
    if config.model_type != 'qwen3':
        raise ValueError('Expected dense Qwen3')
    options = engine_options(metadata, plan['engine'], all_prompts, config.max_position_embeddings, plan['generation'])
    end, eos = tokenizer.convert_tokens_to_ids('<|im_end|>'), tokenizer.eos_token_id
    if type(end) is not int or type(eos) is not int or tokenizer.decode([end], skip_special_tokens=False) != '<|im_end|>':
        raise ValueError('Missing Qwen EOS/chat-end tokens')
    sampling_options(plan['generation'], eos, end)
    panel, _ = panel_for(job, task)
    prepared = {'options': options, 'tokenizer': tokenizer, 'eos_id': eos, 'end_id': end,
                'prompts': {r['sample_id']: all_prompts[r['original_sample_id']] for r in attempts(panel)},
                'identity': {'options': options, 'runtime': runtime_identity(), 'base_config_sha256': digest(config.to_dict())}}
    write_json(job / task / 'environment.json', environment())
    running, loop = asyncio.current_task(), asyncio.get_running_loop()
    stopped = []
    def stop(signum):
        if not stopped:
            stopped.append(signum)
            print('Stopping test@3; completed attempts/grades retained; unfinished requests restart on resume.', flush=True)
            running.cancel()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop, signum)
    try:
        await run_epochs(job, task, plan, prepared,
                         lambda opts: AsyncLLM.from_engine_args(AsyncEngineArgs(**opts)),
                         LoRARequest, SamplingParams, RequestOutputKind.FINAL_ONLY)
    except asyncio.CancelledError:
        if stopped:
            raise SystemExit(128 + stopped[0])
        raise
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', default='runs/edited-high-100x16-s42/train')
    p.add_argument('--panel-dir', default='artifacts/transfer-s2026')
    p.add_argument('--job-name', default='four-benchmarks-test3-v1')
    p.add_argument('--epochs', default=DEFAULT_EPOCHS, help='Saved checkpoints only; always ascending')
    p.add_argument('--image')
    p.add_argument('--judge-config')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--report-only', action='store_true')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    p.add_argument('--task', choices=TASKS, help=argparse.SUPPRESS)
    p.add_argument('--grade-epoch', type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if os.name != 'posix':
        raise RuntimeError('Run on Linux VM; local tests require no models/GPU/Docker')
    configure_runtime()
    if args.worker:
        job = Path(args.worker).resolve()
        with Pipeline(job, inherited=True) as pipeline:
            plan = verify(job)
            if args.grade_epoch is not None:
                if args.task is None or args.grade_epoch not in plan['epochs']:
                    raise ValueError('Unscheduled grading task/epoch')
                def stop(signum, _frame):
                    raise SystemExit(128 + signum)
                for s in (signal.SIGTERM, signal.SIGINT):
                    signal.signal(s, stop)
                panel, directory = panel_for(job, args.task)
                if args.task == 'math500':
                    import math_verify
                judge = DockerJudge(plan['image']['id'], read_json(job / 'suite/judge.json')) if args.task == 'livecodebench' else None
                grade_epoch(job, args.task, args.grade_epoch, panel, directory, plan, judge)
            elif args.task:
                asyncio.run(task_worker(job, args.task, plan))
            else:
                execute(job, plan, pipeline, args.report_only)
        return
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.job_name):
        p.error('Invalid job name')
    run, source = artifact_path(args.run), artifact_path(args.panel_dir)
    job = (run / 'postprocess' / args.job_name).resolve()
    if job.parent != (run / 'postprocess').resolve():
        p.error('Output escapes run/postprocess')
    with Pipeline(job) as pipeline:
        if args.report_only and not (job / 'suite').exists():
            raise ValueError('No existing evaluation to report')
        plan = prepare(run, source, job, args)
        print(f'{list(TASKS)}; epochs={plan["epochs"]}; total attempts={plan["responses"]}', flush=True)
        if args.prepare_only:
            return
        code = job / 'suite/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/evaluate_edited_high100.py', '--worker', job,
                         *(['--report-only'] if args.report_only else [])], code)


if __name__ == '__main__':
    main()
