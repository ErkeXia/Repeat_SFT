"""SERVER: prepare four 320-example context-FPS groups and train independent Base LoRA runs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.structure_fps_training import EPOCHS, GROUPS, PROTOCOL, SIZE, UPDATES, prepare
from dataset.likelihood_training import verify_bundle
from dataset.train_likelihood_extremes import check_run, command_for
from dataset.select_structure_cores import separate_output
from recipe.common import append_jsonl, file_hash, now, read_json, recover_jsonl, write_json
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline
from recipe.replay import validate_checkpoint


def training_complete(out, group, plan):
    run = out / group
    if not (run / 'run.json').exists():
        return False
    metadata = check_run(out, group, plan)
    if not (run / 'checkpoints/epoch-030/complete.json').exists():
        return False
    for epoch in EPOCHS:
        validate_checkpoint(run / 'checkpoints' / f'epoch-{epoch:03d}', metadata, epoch * SIZE)
    return True


def execute(out, plan, pipeline, stop_after=None):
    if plan['protocol'] != PROTOCOL or plan['group_order'] != list(GROUPS):
        raise ValueError('Unexpected four-group training plan')
    recover_jsonl(out / 'commands.jsonl')
    finished = []
    for group in GROUPS:
        pipeline.check_stop()
        if not training_complete(out, group, plan):
            command = command_for(out, group, plan)
            if stop_after is not None:
                command += ['--stop-after', str(stop_after)]
            append_jsonl(out / 'commands.jsonl', {'timestamp': now(), 'job_identity': plan['identity'],
                                                  'group': group, 'command': list(map(str, command))})
            write_json(out / 'progress.json', {'protocol': PROTOCOL, 'request': plan['request'], 'status': 'running',
                       'active_group': group, 'completed_groups': finished, 'job_identity': plan['identity']})
            print(f'TRAIN {len(finished)+1}/4 {group}: 320 x 30 = {UPDATES} updates; {out / group}', flush=True)
            pipeline.invoke(command, out / 'bundle/code')
            pipeline.check_stop()
            if not training_complete(out, group, plan):
                write_json(out / 'progress.json', {'protocol': PROTOCOL, 'request': plan['request'], 'status': 'paused',
                           'active_group': group, 'completed_groups': finished, 'job_identity': plan['identity']})
                print('Paused; repeat the launcher without --stop-after to resume this group and continue the remaining groups.', flush=True)
                return False
        else:
            print(f'SKIP {group}: all requested checkpoints already complete', flush=True)
        finished.append(group)
    result = {'job_identity': plan['identity'], 'groups': finished, 'epochs': EPOCHS, 'updates_per_group': UPDATES,
              'checkpoint_markers': {f'{g}/{e}': file_hash(out / g / 'checkpoints' / f'epoch-{e:03d}' / 'complete.json')
                                     for g in GROUPS for e in EPOCHS}}
    if (out / 'complete.json').exists() and read_json(out / 'complete.json') != result:
        raise ValueError('Previously completed checkpoint markers changed')
    write_json(out / 'complete.json', result)
    write_json(out / 'progress.json', {'protocol': PROTOCOL, 'request': plan['request'], 'status': 'complete',
               'completed_groups': finished, 'job_identity': plan['identity'], 'total_updates': 4 * UPDATES})
    print(f'COMPLETE 4 independent LoRA runs; {4 * UPDATES} updates; {out}', flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cores', help='Saved Ward core export. End-of-text variants use the original path by default.')
    p.add_argument('--base-run', help='Inherit actual pinned Base, LR, LoRA, seed and tokenizer')
    p.add_argument('--embedding-run', help='Override the original dual-embedding run location if moved')
    p.add_argument('--panel-dir')
    p.add_argument('--endoftext-from', help='Reproduce a saved FPS selection, changing only the supervised assistant end')
    p.add_argument('--source-run', help='Moved full annotation export for --endoftext-from')
    p.add_argument('--out')
    p.add_argument('--prepare-only', action='store_true', help='Freeze all four datasets/config/code; do not load model weights')
    p.add_argument('--stop-after', type=int, help='Pause the first unfinished group at this absolute update; omit on resume')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.endoftext_from and (args.base_run or args.embedding_run or args.panel_dir):
        p.error('--endoftext-from inherits the Base, vectors and panels from the frozen experiment')
    if args.source_run and not args.endoftext_from:
        p.error('--source-run is only for a moved annotation export with --endoftext-from')
    if args.stop_after is not None and not 1 <= args.stop_after <= UPDATES:
        p.error(f'Use 1 <= stop-after <= {UPDATES}')
    if os.name != 'posix' and not args.worker and not args.prepare_only:
        raise RuntimeError('Run actual training on the Linux VM; local tests use synthetic inputs only')
    if not args.worker:
        configure_runtime()
    default = 'runs/structure-fps-endoftext-320x30-s42' if args.endoftext_from else 'runs/structure-fps-320x30-s42'
    out = Path(args.worker).resolve() if args.worker else artifact_path(args.out or default)
    if args.worker:
        request = None
    elif args.endoftext_from:
        request = {'endoftext_from': str(artifact_path(args.endoftext_from)),
                   'cores': str(artifact_path(args.cores)) if args.cores else None,
                   'source_run': str(artifact_path(args.source_run)) if args.source_run else None}
    else:
        request = {'cores': str(artifact_path(args.cores or 'artifacts/actions15-ward40-top32-core60-v1')),
                   'base_run': str(artifact_path(args.base_run or 'runs/random-lora-s42')),
                   'embedding_run': str(artifact_path(args.embedding_run)) if args.embedding_run else None,
                   'panel_dir': str(artifact_path(args.panel_dir or 'artifacts/transfer-s2026'))}
    if request:
        separate_output(out, *(Path(value) for value in request.values() if value))
    with Pipeline(out, inherited=bool(args.worker)) as pipeline:
        try:
            if args.worker:
                plan = verify_bundle(out)
                request = plan['request']
                execute(out, plan, pipeline, args.stop_after)
                return
            plan = prepare(out, request, pipeline.check_stop)
            if 'endoftext_from' in request:
                print(f'End-of-text pool: {out / "bundle/pool/samples.jsonl"}', flush=True)
            config = plan['config']
            print(f'Four datasets ready: {out / "bundle/prepared"}\n'
                  f'Fresh Base: {plan["model"]}; LoRA={config["finetuning"]}\n'
                  f'LR={config["learning_rate"]}; warmup={config["warmup_steps"]}; seed={config["seed"]}\n'
                  f'Checkpoints={EPOCHS}; review={out / "bundle/review.html"}', flush=True)
            if args.prepare_only:
                return
            command = [sys.executable, '-B', '-u', out / 'bundle/code/dataset/train_structure_fps.py', '--worker', out]
            if args.stop_after is not None:
                command += ['--stop-after', str(args.stop_after)]
            pipeline.invoke(command, out / 'bundle/code')
        except BaseException as exc:
            if not (out / 'complete.json').exists():
                progress = read_json(out / 'progress.json') if (out / 'progress.json').exists() else {}
                progress.update(protocol=PROTOCOL, request=request, timestamp=now(), error=str(exc),
                                status='paused' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed')
                write_json(out / 'progress.json', progress)
            raise


if __name__ == '__main__':
    main()
