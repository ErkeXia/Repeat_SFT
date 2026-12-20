"""Run structure/FPS MATH500 Pass@4 on the fixed 128 questions or all 134 Level 5 questions."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.base_pass4 import ATTEMPTS, trials, validate_grades
from dataset import prepare_math500_level5 as level5
from dataset.structure_fps_report import (A100_EXTRA, A100_K32, JOBS, LEVEL5_JOBS, PARTS, PROTOCOL, QUESTIONS,
                                          epoch_report, job_epochs, overview, schedule)
from generate_vllm import configure_vllm_runtime, runtime_identity
from recipe.adapters import adapter_spec
from recipe.common import (append_jsonl, checkpoint_path, digest, environment, file_hash, iter_jsonl, now,
                           read_json, recover_jsonl, snapshot_code, stable_seed, write_json, write_jsonl)
from recipe.data import OverlapIndex
from recipe.evaluation import bind_output
from recipe.grading import GRADER_VERSION, grade_one
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import LOCK_ENV, Pipeline
from recipe.replay import IDENTITY_KEYS, tree_hashes
from recipe.resume import verified_code, verify_run_inputs
from recipe.vllm_generation import completed_rows, engine_options, generate_epoch, sampling_options, validate_config

EXTRA_CODE = ('__init__.py', 'evaluate_structure_fps.py', 'structure_fps_report.py',
              'base_pass4.py', 'curated_benchmark_report.py', 'run_structure_fps_math500.sh',
              'prepare_math500_level5.py')
A100_DEFAULTS = {'max_num_seqs': 16, 'gpu_memory_utilization': 0.94}
A100_JOBS = (A100_K32, 'a100', A100_EXTRA)
EXTRA_SEED = 314160


def inputs(experiment, part, level5_dir=None):
    """Verify only the requested runs, without requiring the training bundle or optimizer."""
    runs, common, panel = {}, None, None
    if part in LEVEL5_JOBS:
        selected = level5.load_panel(level5_dir or artifact_path(level5.DEFAULT_DIR))
        by_id = {q['question_id']: q for q in selected}
    elif level5_dir is not None:
        raise ValueError('A Level 5 panel requires the Level 5 schedule')
    for group in JOBS[part]:
        run = experiment / group
        epochs = [e for g, e in schedule(part) if g == group]
        meta = verify_run_inputs(run)
        cfg = meta['config']
        if (meta.get('replay') or cfg['expected_train_size'] != 320 or cfg['epochs'] != 30
                or cfg['finetuning']['base_quantization'] != 'none'
                or meta['model']['id'] != 'Qwen/Qwen3-4B-Base'
                or digest({k: meta[k] for k in IDENTITY_KEYS}) != meta['config_sha256']
                or not set(epochs) <= set(cfg['checkpoint_epochs'])):
            raise ValueError(f'{group}: expected the original 320 × 30 BF16 LoRA run with all requested epochs')
        k, m = (int(item[1:]) for item in group.split('-'))
        train = list(iter_jsonl(run / 'data/train.jsonl'))
        if (Counter(r['structure_fps']['cluster_rank'] for r in train) != {i: m for i in range(1, k + 1)}
                or len({r['question_id'] for r in train}) != 320):
            raise ValueError(f'{group}: training rows do not match the K/M configuration')
        math = [q for q in iter_jsonl(run / 'data/panel.jsonl') if q['task'] == 'math500']
        if len(math) != QUESTIONS or any(len({q[key] for q in math}) != QUESTIONS
                                         for key in ('sample_id', 'question_id')):
            raise ValueError(f'{group}: expected {QUESTIONS} distinct MATH500 questions')
        if part in LEVEL5_JOBS:
            # The FPS run retained all benchmark question IDs but only 128 full MATH500 records.
            references = {q['question_id'] for q in iter_jsonl(run / 'data/overlap_references.jsonl')}
            if not by_id.keys() <= references or any(
                    by_id.get(q['question_id']) != q for q in math if q['original']['level'] == 5):
                raise ValueError(f'{group}: Level 5 panel does not match the original benchmark records')
            math = selected
        index = OverlapIndex(train)
        if any(index.match(q) for q in math):
            raise ValueError(f'{group}: training/MATH500 overlap')
        shared = {'model': meta['model'], 'training': cfg, 'tokenizer_sha256': digest(meta['tokenizer_files']),
                  'panel_sha256': digest(math), 'questions': len(math), 'attempts': ATTEMPTS}
        if part in LEVEL5_JOBS:
            shared.update(math500_level=5, subjects=level5.SUBJECTS)
        if common is not None and shared != common:
            raise ValueError('Different MATH500 questions, tokenizer, Base or training configuration')
        common, panel = shared, math
        markers = {}
        for epoch in epochs:
            path = checkpoint_path(run, epoch)
            marker = read_json(path / 'complete.json')
            if marker['config_sha256'] != meta['config_sha256'] or marker['step'] != epoch * 320:
                raise ValueError(f'{group}: wrong run or update step at epoch {epoch}')
            adapter_spec(path, finetuning=cfg['finetuning'], base_model=meta['model'])
            markers[str(epoch)] = file_hash(path / 'complete.json')
        runs[group] = {'run_sha256': file_hash(run / 'run.json'), 'checkpoints': markers}
    return runs, common, panel


def frozen(job):
    suite = job / 'suite'
    if read_json(suite / 'complete.json') != {'plan_sha256': file_hash(suite / 'plan.json')}:
        raise ValueError('Frozen evaluation plan changed')
    plan = read_json(suite / 'plan.json')
    part = plan['part']
    if (plan['protocol'] != PROTOCOL or plan['groups'] != JOBS[part] or plan['epochs'] != job_epochs(part)
            or (part == A100_EXTRA and plan.get('nodes') != [list(node) for node in schedule(part)])):
        raise ValueError('Unexpected evaluation schedule')
    verified_code(suite / 'code', plan['code_sha256'])
    for name, sha in plan['files'].items():
        if file_hash(suite / name) != sha:
            raise ValueError(f'Frozen evaluation file changed: {name}')
    return plan


def prepare(job, experiment, part, *, concurrency=None, gpu_memory_utilization=None, level5_dir=None, seed=None):
    requested = {k: v for k, v in (('max_num_seqs', concurrency), ('gpu_memory_utilization', gpu_memory_utilization))
                 if v is not None}
    if requested and part not in A100_JOBS:
        raise ValueError('Engine overrides are only supported for A100 jobs')
    if seed is not None and (part != A100_EXTRA or not 0 <= seed < 2**32):
        raise ValueError('--seed requires --level5 a100-extra and an unsigned 32-bit integer')
    runs, shared, panel = inputs(experiment, part, level5_dir)
    if (job / 'suite').exists():
        plan = frozen(job)
        if (part != plan['part'] or str(experiment) != plan['experiment'] or runs != plan['runs']
                or any(plan['common'][key] != value for key, value in shared.items())):
            raise ValueError('Different runs or inputs on resume. Choose another --job-name.')
        if any(plan['common']['engine'][k] != v for k, v in requested.items()):
            raise ValueError('Engine settings differ from the frozen job. Omit overrides or use a new --job-name.')
        if seed is not None and seed != plan['common']['generation']['seed']:
            raise ValueError('Seed differs from the frozen job. Omit --seed or use a new --job-name.')
        return plan
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.stage-') for p in job.iterdir()):
        raise ValueError('Nonempty output without a frozen suite. Choose another --job-name.')
    generation = read_json(ROOT / 'configs/generation.json')
    if part == A100_EXTRA:
        shared['previous_seed'] = generation['seed']
        generation['seed'] = EXTRA_SEED if seed is None else seed
    engine = validate_config(read_json(ROOT / 'configs/vllm.json'))
    if part in A100_JOBS:
        engine.update(A100_DEFAULTS, **requested)
        validate_config(engine, concurrency=engine['max_num_seqs'])
    if (generation['max_new_tokens'], generation['temperature'], generation['top_p'], generation['top_k']) != (8192, .6, .95, 20):
        raise ValueError('Expected 8192-token, temperature .6, top-p .95, top-k 20 sampling')
    trial_ids = [q['sample_id'] for q in trials(panel)]
    seeds = {stable_seed(generation['seed'], sid) for sid in trial_ids}
    if len(seeds) != len(trial_ids):
        raise ValueError('Trial seeds collided')
    if part == A100_EXTRA and any(stable_seed(shared['previous_seed'], sid) in seeds for sid in trial_ids):
        raise ValueError('New trial seeds overlap the original Level 5 seeds. Choose a different --seed.')
    shared.update(generation=generation, engine=engine, grader=GRADER_VERSION,
                  seed_policy='stable_seed(seed, sample_id + :try-N), paired across groups and epochs')
    with tempfile.TemporaryDirectory(dir=job, prefix='.stage-') as tmp:
        stage = Path(tmp) / 'suite'
        code_sha = snapshot_code(stage / 'code')
        (stage / 'code/dataset').mkdir()
        for name in EXTRA_CODE:
            shutil.copyfile(ROOT / 'dataset' / name, stage / 'code/dataset' / name)
        write_jsonl(stage / 'math500.jsonl', panel)
        plan = {'protocol': PROTOCOL, 'created_at': now(), 'experiment': str(experiment),
                'part': part, 'groups': JOBS[part], 'epochs': job_epochs(part), 'runs': runs, 'common': shared,
                'code_sha256': code_sha, 'files': tree_hashes(stage)}
        if part == A100_EXTRA:
            plan['nodes'] = [list(node) for node in schedule(part)]
        write_json(stage / 'plan.json', plan)
        write_json(stage / 'complete.json', {'plan_sha256': file_hash(stage / 'plan.json')})
        stage.rename(job / 'suite')
    return frozen(job)


def node_path(job, group, epoch):
    return job / group / f'epoch-{epoch:03d}'


def generation_inputs(job, plan, panel):
    configure_vllm_runtime()
    import math_verify  # Fail before any GPU work if the CPU grader is missing.
    from transformers import AutoConfig, AutoTokenizer
    common = plan['common']
    run = Path(plan['experiment']) / plan['groups'][0]
    meta = read_json(run / 'run.json')
    tokenizer = AutoTokenizer.from_pretrained(run / 'tokenizer', local_files_only=True)
    eos, end = tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')
    if type(eos) is not int or type(end) is not int or tokenizer.decode([end], skip_special_tokens=False) != '<|im_end|>':
        raise ValueError('Invalid chat-end/EOS token')
    sampling_options(common['generation'], eos, end)
    config = AutoConfig.from_pretrained(meta['model']['id'], revision=meta['model']['revision'], trust_remote_code=False)
    if config.model_type != 'qwen3':
        raise ValueError('Expected Qwen3-4B-Base')
    prompts = {q['sample_id']: tokenizer.apply_chat_template(q['messages'], tokenize=True, add_generation_prompt=True)
               for q in panel}
    options = engine_options(meta, common['engine'], prompts, config.max_position_embeddings, common['generation'],
                             concurrency=common['engine']['max_num_seqs'])
    identity = {'runtime': runtime_identity(), 'options': options, 'math_verify': importlib.metadata.version('math-verify'),
                'prompts_sha256': digest(prompts), 'base_config_sha256': digest(config.to_dict()),
                'eos_id': eos, 'end_id': end}
    bind_output(job / 'runtime', identity)
    if not (job / 'runtime/environment.json').exists():
        write_json(job / 'runtime/environment.json', environment())
    return {'options': options, 'tokenizer': tokenizer, 'eos_id': eos, 'end_id': end,
            'prompts': {q['sample_id']: prompts[q['original_sample_id']] for q in trials(panel)}}


def load_generation(node, panel, epoch):
    source = node / 'generation'
    count = ATTEMPTS * len(panel)
    if read_json(source / 'complete.json') != {'samples': count, 'responses_sha256': file_hash(source / 'responses.jsonl')}:
        raise ValueError(f'Incomplete or changed generation: {node}')
    rows = list(iter_jsonl(source / 'responses.jsonl'))
    expected = {r['sample_id']: r for r in trials(panel)}
    if len(rows) != count or {r['sample_id'] for r in rows} != set(expected):
        raise ValueError('Expected exactly four distinct trials per question')
    for row in rows:
        q = expected[row['sample_id']]
        if (row['epoch'] != epoch or row['backend'] != 'vllm'
                or any(row[k] != q[k] for k in ('task', 'question_id', 'messages', 'gold_answer'))):
            raise ValueError('Wrong generated question or epoch')
    return rows, expected


def grade_epoch(node, panel, group, epoch, check_stop=lambda: None):
    """Independent CPU process, with a durable grade for each completed request."""
    responses, expected = load_generation(node, panel, epoch)
    folder = node / 'grades'
    bind_output(folder, {'protocol': PROTOCOL, 'group': group, 'epoch': epoch, 'grader': GRADER_VERSION,
                         'generation_sha256': file_hash(node / 'generation/identity.json'),
                         'responses_sha256': file_hash(node / 'generation/responses.jsonl')})
    path = folder / 'graded.jsonl'
    done = validate_grades(recover_jsonl(path), responses, panel)
    for response in responses:
        check_stop()
        sid = response['sample_id']
        if sid in done:
            continue
        q = expected[sid]
        grade = grade_one(response['raw_response'], q['gold_answer'], 'math500')
        grade.update({k: response[k] for k in ('sample_id', 'question_id', 'epoch', 'seed', 'generated_tokens',
                                                'stop_reason', 'normal_chat_end', 'ended_with_eos', 'length_truncated')})
        grade.update(group=group, original_sample_id=q['original_sample_id'], attempt=q['attempt'],
                     response_sha256=digest(response), grader_version=GRADER_VERSION)
        if grade.get('grading_error') is not None or type(grade['correct']) is not bool:
            append_jsonl(folder / 'errors.jsonl', grade)
            raise RuntimeError(f'Unresolved grade for {sid}: {grade["grading_error"]}. Saved responses retained.')
        append_jsonl(path, grade)
        done.add(sid)
        if len(done) % 32 == 0 or len(done) == len(expected):
            print(f'GRADE {group} epoch={epoch} {len(done)}/{len(expected)}', flush=True)
    write_json(folder / 'complete.json', {'graded_sha256': file_hash(path), 'samples': len(done)})


EVIDENCE = ('generation/identity.json', 'generation/responses.jsonl', 'generation/complete.json',
            'grades/identity.json', 'grades/graded.jsonl', 'grades/complete.json')


def commit_epoch(job, panel, group, epoch, rebuild=False):
    node = node_path(job, group, epoch)
    marker = node / 'complete.json'
    source = {'plan_sha256': file_hash(job / 'suite/plan.json'), 'group': group, 'epoch': epoch,
              'files': {name: file_hash(node / name) for name in EVIDENCE}}
    report = node / 'report'
    if marker.exists():
        saved = read_json(marker)
        if saved['source'] != source:
            raise ValueError(f'Completed generation or grading changed: {node}')
        if not rebuild:
            if tree_hashes(report) != saved['report']:
                raise ValueError(f'Report changed: {node}. Use --report-only to rebuild it.')
            return read_json(report / 'summary.json')
    responses, _ = load_generation(node, panel, epoch)
    grades = list(iter_jsonl(node / 'grades/graded.jsonl'))
    if (read_json(node / 'grades/complete.json') != {'graded_sha256': source['files']['grades/graded.jsonl'],
                                                    'samples': len(responses)}
            or len(validate_grades(grades, responses, panel)) != len(responses)
            or any(r['group'] != group or r['epoch'] != epoch for r in grades)):
        raise ValueError(f'Invalid or incomplete grades: {node}')
    row = epoch_report(report, group, epoch, panel, responses, grades,
                       level5=read_json(job / 'suite/plan.json')['part'] in LEVEL5_JOBS)
    write_json(marker, {'source': source, 'report': tree_hashes(report)})
    return row


def saved_rows(job, plan, panel, rebuild=False):
    rows = []
    for i, (group, epoch) in enumerate(schedule(plan['part'])):
        node = node_path(job, group, epoch)
        if (node / 'complete.json').exists() or (node / 'grades/complete.json').exists():
            if len(rows) != i:
                raise ValueError('Saved nodes do not follow the required schedule')
            rows.append(commit_epoch(job, panel, group, epoch, rebuild))
    if (job / 'complete.json').exists() and len(rows) != len(schedule(plan['part'])):
        raise ValueError('Final job lost previously completed nodes')
    return rows


def update_overview(job, plan, rows):
    part = plan['part']
    runtime = read_json(job / 'runtime/identity.json')
    source = {'plan_sha256': file_hash(job / 'suite/plan.json'), 'gpu': runtime['runtime']['gpu'],
              'versions': runtime['runtime']['versions'],
              **{k: runtime[k] for k in ('prompts_sha256', 'eos_id', 'end_id', 'math_verify')}}
    result = overview(job / 'report', [part], plan['common'], rows, {str(part): source})
    if result['complete']:
        write_json(job / 'complete.json', {'plan_sha256': source['plan_sha256'],
                   'summary_sha256': file_hash(job / 'report/summary.json'), 'nodes': len(rows)})
        write_json(job / 'progress.json', {'status': 'complete', 'nodes': len(rows)})
    print(f'REPORT part={part} {len(rows)}/{len(schedule(part))} nodes; {job / "report/report.html"}', flush=True)


async def grade_child(job, index):
    code = job / 'suite/code'
    child = await asyncio.create_subprocess_exec(
        sys.executable, '-B', '-u', str(code / 'dataset/evaluate_structure_fps.py'),
        '--worker', str(job), '--grade-index', str(index), cwd=code, pass_fds=(int(os.environ[LOCK_ENV]),))
    try:
        if await child.wait():
            raise RuntimeError('Grading failed. Repeat the same command to resume from saved answers.')
    finally:
        if child.returncode is None:
            child.terminate()
            await child.wait()


async def overlap(generation, grading):
    """Cancel the other stage promptly on a signal or failure in either stage."""
    tasks = [asyncio.create_task(coro) for coro in (generation, grading)]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run_nodes(job, plan, panel, rows, prepared, engine_factory, lora_factory, sampling_factory,
                    output_kind, grader=grade_child):
    """Keep one pinned Base, use distinct adapter IDs even for the same epoch in different groups."""
    part = plan['part']
    nodes = schedule(part)
    expanded = trials(panel)
    settings = plan['common']['generation']
    concurrency = plan['common']['engine']['max_num_seqs']
    engine = None
    start = len(rows)

    async def grade_and_publish(index):
        group, epoch = nodes[index]
        await grader(job, index)
        if part == A100_EXTRA:
            # Reading responses and writing the full HTML must not block vLLM's event loop.
            row = await asyncio.to_thread(commit_epoch, job, panel, group, epoch)
        else:
            row = commit_epoch(job, panel, group, epoch)
        rows.append(row)
        print(f'DONE {group} epoch={epoch} Pass@4={row["pass_at_4"]:.2%} '
              f'({row["passed_questions"]}/{len(panel)})', flush=True)
        update_overview(job, plan, rows)

    try:
        for i in range(start, len(nodes)):
            group, epoch = nodes[i]
            node = node_path(job, group, epoch)
            out = node / 'generation'
            ckpt = checkpoint_path(Path(plan['experiment']) / group, epoch)
            expected = plan['runs'][group]['checkpoints'][str(epoch)]
            if file_hash(ckpt / 'complete.json') != expected:
                raise ValueError(f'Checkpoint changed: {ckpt}')
            status = {'part': part, 'group': group, 'epoch': epoch, 'node': i + 1, 'total_nodes': len(nodes)}
            print(f'NODE {i+1}/{len(nodes)} part={part} group={group} epoch={epoch} MATH500 Pass@4', flush=True)
            write_json(job / 'progress.json', {**status, 'status': 'generating'})
            bind_output(out, {'protocol': PROTOCOL, 'plan_sha256': file_hash(job / 'suite/plan.json'),
                        'group': group, 'epoch': epoch, 'checkpoint_sha256': expected, 'settings': settings,
                        'runtime_sha256': file_hash(job / 'runtime/identity.json'), 'backend': 'vllm',
                        'selected_ids': [r['sample_id'] for r in expanded]})
            done = completed_rows(out, expanded, prepared['prompts'], epoch, settings,
                                  prepared['eos_id'], prepared['end_id'])
            grade_previous = part == A100_EXTRA and i > start
            if len(done) < len(expanded):
                if engine is None:
                    engine = engine_factory(prepared['options'])
                adapter = lora_factory(f'{group}-epoch-{epoch:03d}', i + 1, str(ckpt))
                generation = generate_epoch(engine, adapter, expanded, prepared['prompts'], out, epoch, settings,
                                            prepared['tokenizer'], prepared['eos_id'], prepared['end_id'],
                                            sampling_factory, output_kind, f'part={part} {group} MATH500 pass@4',
                                            concurrency=concurrency)
                if grade_previous:
                    await overlap(generation, grade_and_publish(i - 1))
                else:
                    await generation
            else:
                if not (out / 'complete.json').exists():
                    write_json(out / 'complete.json', {'samples': len(done), 'responses_sha256': file_hash(out / 'responses.jsonl')})
                if grade_previous:
                    await grade_and_publish(i - 1)
            # Keep grading ordered, including the final node when there is no more generation.
            if part != A100_EXTRA or i + 1 == len(nodes):
                write_json(job / 'progress.json', {**status, 'status': 'grading'})
                await grade_and_publish(i)
    finally:
        if engine is not None:
            engine.shutdown()


async def generate(job, plan, panel, rows):
    prepared = generation_inputs(job, plan, panel)
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    stopped = []

    def stop(signum):
        if not stopped:
            stopped.append(signum)
            print('Stopping. Completed trials and grades are retained. Repeat the same command to resume.', flush=True)
            task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop, sig)
    try:
        await run_nodes(job, plan, panel, rows, prepared,
                        lambda opts: AsyncLLM.from_engine_args(AsyncEngineArgs(**opts)),
                        LoRARequest, SamplingParams, RequestOutputKind.FINAL_ONLY)
    except asyncio.CancelledError:
        if stopped:
            raise SystemExit(128 + stopped[0])
        raise
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


def worker(job, grade_index, report_only):
    with Pipeline(job, inherited=True) as pipeline:
        plan = frozen(job)
        panel = list(iter_jsonl(job / 'suite/math500.jsonl'))
        nodes = schedule(plan['part'])
        if grade_index is not None:
            import math_verify
            group, epoch = nodes[grade_index]
            grade_epoch(node_path(job, group, epoch), panel, group, epoch, pipeline.check_stop)
            return
        rows = saved_rows(job, plan, panel, rebuild=report_only)
        if rows:
            update_overview(job, plan, rows)
        if report_only or len(rows) == len(nodes):
            if not rows:
                print('No fully graded MATH500 epoch yet.')
            return
        pipeline.check_stop()
        asyncio.run(generate(job, plan, panel, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default='runs/structure-fps-320x30-s42')
    jobs = parser.add_mutually_exclusive_group()
    jobs.add_argument('--part', type=int, choices=PARTS, help='1: k04-m80 then k08-m40; 2: k16-m20 then k32-m10')
    jobs.add_argument('--a100-k32', action='store_const', dest='part', const=A100_K32,
                      help='Only k32-m10, using a separate A100 40 GB job directory')
    jobs.add_argument('--level5', dest='part', choices=LEVEL5_JOBS,
                      help='134 questions. 5090: k16. a100: k04, k08, k32. a100-extra: 10 selected checkpoints.')
    parser.add_argument('--seed', type=int, help=f'New a100-extra jobs only. Default sampling seed {EXTRA_SEED}.')
    parser.add_argument('--level5-dir', help=f'Exported Level 5 directory (default {level5.DEFAULT_DIR})')
    parser.add_argument('--concurrency', type=int, help='A100 only, maximum simultaneous requests (default 16)')
    parser.add_argument('--gpu-memory-utilization', type=float, help='A100 only, vLLM memory fraction (default 0.94)')
    parser.add_argument('--job-name', help='Separate output directory under postprocess/ for a new run')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='Verify and freeze inputs without GPU work')
    modes.add_argument('--report-only', action='store_true', help='Rebuild reports for fully graded nodes without inference')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--grade-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.grade_index, args.report_only)
        return
    is_level5 = args.part in LEVEL5_JOBS
    if args.job_name is None and args.part == A100_EXTRA:
        args.job_name = 'math500-level5-pass4-extra-v1'
    if args.job_name is None:
        args.job_name = 'math500-level5-pass4-v1' if is_level5 else 'math500-pass4-v1'
    if args.part is None or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.job_name):
        parser.error('Specify --part, --a100-k32 or --level5 and a valid --job-name')
    if args.level5_dir and not is_level5:
        parser.error('--level5-dir requires --level5')
    if args.seed is not None and (args.part != A100_EXTRA or args.report_only or not 0 <= args.seed < 2**32):
        parser.error('--seed requires --level5 a100-extra and an unsigned 32-bit integer, without --report-only')
    if (args.concurrency is not None or args.gpu_memory_utilization is not None) and (
            args.part not in A100_JOBS or args.report_only):
        parser.error('Engine overrides require an A100 job and cannot be used with --report-only')
    if os.name != 'posix' and not args.prepare_only:
        parser.error('Launch on a Linux VM with the vLLM environment')
    configure_runtime()
    experiment = artifact_path(args.experiment)
    folder = f'part-{args.part}' if args.part in PARTS else args.part
    job = experiment / 'postprocess' / args.job_name / folder
    if not experiment.is_dir() or not job.resolve().is_relative_to(experiment):
        parser.error('Missing experiment or invalid postprocess path')
    if args.report_only and not (job / 'suite').is_dir():
        parser.error('No evaluation to report for this part')
    with Pipeline(job) as pipeline:
        plan = frozen(job) if args.report_only else prepare(
            job, experiment, args.part, concurrency=args.concurrency, gpu_memory_utilization=args.gpu_memory_utilization,
            level5_dir=artifact_path(args.level5_dir) if args.level5_dir else None, seed=args.seed)
        if plan['part'] != args.part:
            raise ValueError('Wrong part')
        engine = plan['common']['engine']
        if is_level5:
            print(f'MATH500 Level 5: {plan["common"]["questions"]} questions, '
                  f'panel_sha256={plan["common"]["panel_sha256"]}', flush=True)
        sequence = (' -> '.join(f'{g}@{e}' for g, e in plan['nodes']) if args.part == A100_EXTRA
                    else f'{" -> ".join(plan["groups"])}; epochs={plan["epochs"]}')
        print(f'PART {args.part}: {sequence}; seed={plan["common"]["generation"]["seed"]}; '
              f'{len(schedule(args.part)) * plan["common"]["questions"] * ATTEMPTS} attempts; concurrency={engine["max_num_seqs"]}; '
              f'gpu_memory_utilization={engine["gpu_memory_utilization"]}; {job}', flush=True)
        if args.prepare_only:
            return
        code = job / 'suite/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/evaluate_structure_fps.py',
                         '--worker', job, *(['--report-only'] if args.report_only else [])], code)


if __name__ == '__main__':
    main()
