"""VM: Qwen3-4B-Base solves selected Math-CoT questions four times with vLLM."""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.base_pass4 import (PROTOCOL, GRADING_POLICY, batch_name, batch_panel, generation_identity,
                               grade_batch, report, trials)
from dataset.prepare_base_pass4 import as_question, verify_selection
from dataset.math_text_grading import VERSION as GRADING_VERSION, preflight
from generate_vllm import configure_vllm_runtime, runtime_identity
from recipe.common import digest, environment, file_hash, iter_jsonl, now, read_json, snapshot_code, write_json, write_jsonl
from recipe.evaluation import bind_output
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import LOCK_ENV, Pipeline
from recipe.resume import verified_code, verify_run_inputs
from recipe.storage import GIB, require_free_space
from recipe.vllm_generation import completed_rows, engine_options, generate_epoch, sampling_options, validate_config

EXTRA_CODE = ('__init__.py', 'evaluate_base_pass4.py', 'base_pass4.py', 'prepare_base_pass4.py',
              'math_text_grading.py', 'BASE_PASS4.md')


def verify_setup(out):
    setup = out / 'setup'
    if read_json(setup / 'complete.json') != {'plan_sha256': file_hash(setup / 'plan.json')}:
        raise ValueError('Frozen pass@4 plan changed')
    plan = read_json(setup / 'plan.json')
    if plan['protocol'] != PROTOCOL or plan['model_mode'] != 'base_only_no_adapter' or plan['attempts_per_question'] != 4:
        raise ValueError('Unexpected pass@4 protocol')
    verified_code(setup / 'code', plan['code_sha256'])
    for name, sha in plan['files'].items():
        path = (setup / name).resolve()
        if not path.is_relative_to(setup.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Frozen input changed: {name}')
    return plan


def prepare(out, selection, base_run, batch_size=100, config=None, engine_config=None):
    if not 1 <= batch_size <= 250:
        raise ValueError('--batch-size must be 1..250 to bound response/grade memory')
    if (out / 'setup').exists():
        plan = verify_setup(out)
        if plan['source_paths'] != {'selection': str(selection), 'base_run': str(base_run)} or plan['batch_size'] != batch_size:
            raise ValueError('Resume source paths or batch size changed; use original arguments')
        for path, key in ((config, 'generation'), (engine_config, 'engine')):
            if path and read_json(path) != plan[key]:
                raise ValueError('Resume settings changed; use a new --out')
        return plan
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.setup-partial-') for p in out.iterdir()):
        raise ValueError('Nonempty output has no recognized setup')
    selection_meta, panel = verify_selection(selection)
    metadata = verify_run_inputs(base_run)
    model = metadata['model']
    if model['id'] != 'Qwen/Qwen3-4B-Base' or not re.fullmatch('[0-9a-f]{40}', model['revision']):
        raise ValueError('Expected a pinned Qwen/Qwen3-4B-Base revision from --base-run')
    settings = read_json(config or ROOT / 'configs/generation.json')
    sampling_options(settings, 151643, 151645)
    engine = validate_config(read_json(engine_config or ROOT / 'configs/vllm.json'))
    require_free_space(out, 20 * GIB)
    stage = out / ('.setup-partial-' + uuid.uuid4().hex)
    stage.mkdir()
    shutil.copytree(selection, stage / 'selection')
    shutil.copytree(base_run / 'tokenizer', stage / 'tokenizer')
    write_json(stage / 'base_run.json', metadata)
    batches = 0
    source_iter = iter(iter_jsonl(selection / 'samples.jsonl'))
    for start in range(0, len(panel), batch_size):
        batches += 1
        subset = panel[start:start + batch_size]
        references = [next(source_iter) for _ in subset]
        if [as_question(r) for r in references] != subset:
            raise ValueError('Frozen panel differs from selected reference samples')
        folder = stage / 'batches' / batch_name(batches)
        write_jsonl(folder / 'panel.jsonl', subset)
        write_jsonl(folder / 'samples.jsonl', references)
    if next(source_iter, None) is not None:
        raise ValueError('Extra selected reference samples')
    files = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}
    code_sha = snapshot_code(stage / 'code')
    for name in EXTRA_CODE:
        target = stage / 'code/dataset' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'dataset' / name, target)
        files[target.relative_to(stage).as_posix()] = file_hash(target)
    plan = {'protocol': PROTOCOL, 'created_at': now(), 'model_mode': 'base_only_no_adapter', 'model': model,
            'grading_version': GRADING_VERSION,
            'grading_policy': GRADING_POLICY,
            'source_paths': {'selection': str(selection), 'base_run': str(base_run)},
            'source_run_sha256': file_hash(base_run / 'run.json'),
            'selection_manifest_sha256': file_hash(selection / 'manifest.json'), 'selection_config': selection_meta['config'],
            'questions': len(panel), 'attempts_per_question': 4, 'total_attempts': len(panel) * 4,
            'batch_size': batch_size, 'batches': batches, 'generation': settings, 'engine': engine,
            'strategy': 'all four independent trials; eight active requests; no feedback or early success skipping',
            'seed_policy': 'stable_seed(generation.seed, question_id-based sample_id + :try-N)',
            'prompt_policy': 'original question-only messages; never append reference response or short answer',
            'files': files, 'code_sha256': code_sha}
    write_json(stage / 'plan.json', plan)
    write_json(stage / 'complete.json', {'plan_sha256': file_hash(stage / 'plan.json')})
    stage.rename(out / 'setup')
    return plan


def generation_inputs(out, plan):
    from transformers import AutoConfig, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(out / 'setup/tokenizer', local_files_only=True)
    config = AutoConfig.from_pretrained(plan['model']['id'], revision=plan['model']['revision'], trust_remote_code=False)
    if config.model_type != 'qwen3':
        raise ValueError('Expected dense Qwen3')
    eos, end = tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')
    if type(eos) is not int or type(end) is not int or tokenizer.decode([end], skip_special_tokens=False) != '<|im_end|>':
        raise ValueError('Missing Qwen EOS/chat-end tokens')
    prompts = {}
    for number in range(1, plan['batches'] + 1):
        for q in batch_panel(out, number):
            prompts[q['sample_id']] = tokenizer.apply_chat_template(q['messages'], tokenize=True, add_generation_prompt=True)
    options = engine_options(read_json(out / 'setup/base_run.json'), plan['engine'], prompts,
                             config.max_position_embeddings, plan['generation'], base_only=True)
    identity = {'protocol': PROTOCOL, 'plan_sha256': file_hash(out / 'setup/plan.json'), 'model': plan['model'],
                'base_only': True, 'options': options, 'runtime': {**runtime_identity(), 'adapter_compute_dtype': None},
                'eos_id': eos, 'end_id': end, 'prompts_sha256': digest(prompts), 'base_config_sha256': digest(config.to_dict())}
    runtime = out / 'runtime'
    bind_output(runtime, identity)
    expected = {}
    for number in range(1, plan['batches'] + 1):
        part = {q['sample_id']: prompts[q['sample_id']] for q in batch_panel(out, number)}
        path = runtime / 'prompts' / (batch_name(number) + '.json')
        if path.exists() and read_json(path) != part:
            raise ValueError('Saved prompt tokens changed')
        if not path.exists():
            write_json(path, part)
        expected[path.relative_to(runtime).as_posix()] = file_hash(path)
    marker = {'identity_sha256': file_hash(runtime / 'identity.json'), 'files': expected}
    if (runtime / 'complete.json').exists() and read_json(runtime / 'complete.json') != marker:
        raise ValueError('Runtime prompt files changed')
    write_json(runtime / 'complete.json', marker)
    if not (runtime / 'environment.json').exists():
        write_json(runtime / 'environment.json', environment())
    return {'options': options, 'tokenizer': tokenizer, 'prompts': prompts, 'eos_id': eos, 'end_id': end}


def verify_runtime(out):
    runtime = out / 'runtime'
    marker = read_json(runtime / 'complete.json')
    if marker['identity_sha256'] != file_hash(runtime / 'identity.json'):
        raise ValueError('Generation runtime identity changed')
    for name, sha in marker['files'].items():
        path = (runtime / name).resolve()
        if not path.is_relative_to(runtime.resolve()) or file_hash(path) != sha:
            raise ValueError('Generation prompt tokens changed')


async def grade_child(out, number):
    code = out / 'setup/code'
    options = {'pass_fds': (int(os.environ[LOCK_ENV]),)} if os.name == 'posix' and LOCK_ENV in os.environ else {}
    child = await asyncio.create_subprocess_exec(sys.executable, '-B', '-u',
        str(code / 'dataset/evaluate_base_pass4.py'), '--worker', str(out), '--grade-batch', str(number), cwd=code, **options)
    try:
        if await child.wait():
            raise RuntimeError(f'Grading failed in {batch_name(number)}; saved generation is retained')
    finally:
        if child.returncode is None:
            child.terminate()
            await child.wait()


def finish_reporting(out, plan):
    summary = report(out, plan)
    if summary['complete']:
        write_json(out / 'complete.json', {'plan_sha256': file_hash(out / 'setup/plan.json'),
                   'summary_sha256': file_hash(out / 'report/summary.json'), 'questions': plan['questions']})
    status = 'complete' if summary['complete'] else (
        'generation_complete_pending_grading' if summary['grading_scan_complete'] else 'partial_report')
    write_json(out / 'progress.json', {'stage': status, 'timeout_attempts': summary['timeout_attempts'],
               'completed_questions': summary['completed_questions'], 'total_questions': plan['questions']})
    return summary


async def run_batches(out, plan, prepared, engine_factory, sampling_factory, output_kind,
                      with_grading=True, grader=grade_child):
    engine = None
    try:
        for number in range(1, plan['batches'] + 1):
            panel = batch_panel(out, number)
            expanded = trials(panel)
            prompts = {q['sample_id']: prepared['prompts'][q['original_sample_id']] for q in expanded}
            destination = out / 'batches' / batch_name(number) / 'generation'
            bind_output(destination, generation_identity(out, number, plan, panel))
            done = completed_rows(destination, expanded, prompts, 0, plan['generation'],
                                  prepared['eos_id'], prepared['end_id'])
            write_json(out / 'progress.json', {'stage': 'generation', 'batch': number, 'total_batches': plan['batches'],
                       'completed_attempts_in_batch': len(done), 'expected_attempts_in_batch': len(expanded)})
            if len(done) != len(expanded):
                if engine is None:
                    engine = engine_factory(prepared['options'])
                    print('vLLM Base loaded once; LoRA disabled; concurrency=8; four attempts/question', flush=True)
                await generate_epoch(engine, None, expanded, prompts, destination, 0, plan['generation'],
                    prepared['tokenizer'], prepared['eos_id'], prepared['end_id'], sampling_factory, output_kind,
                    f'BASE pass@4 batch={number}/{plan["batches"]}')
            else:
                write_json(destination / 'complete.json', {'samples': len(expanded),
                           'responses_sha256': file_hash(destination / 'responses.jsonl')})
            if with_grading:
                write_json(out / 'progress.json', {'stage': 'grading', 'batch': number, 'total_batches': plan['batches']})
                await grader(out, number)
        if with_grading:
            summary = finish_reporting(out, plan)
            if not summary['complete'] and not (plan.get('grading_policy') == GRADING_POLICY
                                                and summary['grading_scan_complete']):
                raise RuntimeError('Missing fully graded questions; resume the same job')
            if summary['timeout_attempts']:
                print(f'Generation finished; {summary["timeout_attempts"]} timed-out answers await CPU retry. '
                      'See report/pending_grading.jsonl; use --stage retry-timeouts.', flush=True)
        else:
            write_json(out / 'progress.json', {'stage': 'generation_complete'})
    finally:
        if engine is not None:
            engine.shutdown()


async def generation_worker(out, plan, with_grading, check_stop=lambda: None):
    configure_vllm_runtime()
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    prepared = generation_inputs(out, plan)
    check_stop()
    task, loop, stopped = asyncio.current_task(), asyncio.get_running_loop(), []
    def stop(signum):
        if not stopped:
            stopped.append(signum)
            print('Stopping pass@4; completed answers/grades retained; unfinished requests restart on resume.', flush=True)
            task.cancel()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop, signum)
    try:
        await run_batches(out, plan, prepared, lambda opts: AsyncLLM.from_engine_args(AsyncEngineArgs(**opts)),
                          SamplingParams, RequestOutputKind.FINAL_ONLY, with_grading=with_grading)
    except asyncio.CancelledError:
        if stopped:
            raise SystemExit(128 + stopped[0])
        raise
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', default='artifacts/math-cot-pass4-10000-s42')
    p.add_argument('--base-run', default='runs/random-lora-s42')
    p.add_argument('--out', default='runs/math-cot-base-pass4-10000-s42')
    p.add_argument('--batch-size', type=int, default=100, help='Questions per reporting batch; not GPU concurrency')
    p.add_argument('--config', type=Path)
    p.add_argument('--engine-config', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--stage', choices=['all', 'generate', 'grade', 'report', 'retry-timeouts'], default='all')
    p.add_argument('--grading-timeout', type=float, default=60, help='Seconds per operation for --stage retry-timeouts only')
    p.add_argument('--allow-partial', action='store_true', help='Grade completed attempts even within unfinished batches')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    p.add_argument('--grade-batch', type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 0 < args.grading_timeout <= 600:
        p.error('--grading-timeout must be >0 and <=600 seconds')
    if os.name != 'posix':
        raise RuntimeError('Run inference on the Linux VM. Local preparation/tests do not need a GPU.')
    configure_runtime()
    if args.worker:
        out = Path(args.worker).resolve()
        with Pipeline(out, inherited=True) as pipeline:
            plan = verify_setup(out)
            if plan.get('grading_version') == GRADING_VERSION and args.stage != 'report':
                preflight(out, list(iter_jsonl(out / 'setup/selection/panel.jsonl')), pipeline.check_stop)
            if args.grade_batch is not None or args.stage in ('grade', 'retry-timeouts'):
                verify_runtime(out)
                numbers = [args.grade_batch] if args.grade_batch is not None else range(1, plan['batches'] + 1)
                for number in numbers:
                    if not 1 <= number <= plan['batches']:
                        raise ValueError('Unscheduled batch')
                    pipeline.check_stop()
                    if not (out / 'batches' / batch_name(number) / 'generation/responses.jsonl').exists():
                        if args.allow_partial or args.stage == 'retry-timeouts':
                            continue
                        raise ValueError(f'{batch_name(number)} has no generated answers')
                    grade_batch(out, number, plan, args.allow_partial or args.stage == 'retry-timeouts', pipeline.check_stop,
                                retry_timeouts=args.stage == 'retry-timeouts',
                                timeout_seconds=args.grading_timeout if args.stage == 'retry-timeouts' else 15)
                if args.grade_batch is None:
                    finish_reporting(out, plan)
            elif args.stage == 'report':
                report(out, plan)
            else:
                if args.stage == 'all' and plan.get('grading_version') == GRADING_VERSION:
                    # Regrade ALL saved answers before importing vLLM or touching CUDA.
                    if (out / 'runtime/complete.json').exists():
                        verify_runtime(out)
                        for number in range(1, plan['batches'] + 1):
                            pipeline.check_stop()
                            if (out / 'batches' / batch_name(number) / 'generation/responses.jsonl').exists():
                                grade_batch(out, number, plan, True, pipeline.check_stop)
                        finish_reporting(out, plan)
                    pipeline.check_stop()
                asyncio.run(generation_worker(out, plan, args.stage == 'all', pipeline.check_stop))
        return
    out, selection, base_run = artifact_path(args.out), artifact_path(args.selection), artifact_path(args.base_run)
    with Pipeline(out) as pipeline:
        if args.stage in ('grade', 'report', 'retry-timeouts') and not (out / 'setup').exists():
            raise ValueError('No existing experiment to grade/report')
        plan = prepare(out, selection, base_run, args.batch_size, args.config, args.engine_config)
        print(f'BASE pass@4: {plan["questions"]} questions; {plan["total_attempts"]} attempts; '
              f'{plan["batches"]} batches; output={out}', flush=True)
        if args.prepare_only:
            return
        if args.stage in ('all', 'grade', 'retry-timeouts'):
            import math_verify
            if importlib.metadata.version('math-verify') != '0.8.0':
                raise RuntimeError('Use pinned math-verify==0.8.0')
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/evaluate_base_pass4.py',
                         '--worker', out, '--stage', args.stage,
                         '--grading-timeout', args.grading_timeout,
                         *(['--allow-partial'] if args.allow_partial else [])], code)


if __name__ == '__main__':
    main()
