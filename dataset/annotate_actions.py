"""Qwen3.7-plus thinking: fixed 30-row pilot, then 5,000-row file Batch annotation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipe.paths import artifact_path
from recipe.pipeline import Pipeline
from dataset.action_annotation import CONFIG, GOLD, PROMPTS, load_job, prepare, report, results_with_retries
from dataset.action_annotation_api import collect_existing, require_collected_terminal, run_batch, run_pilot
from dataset.action_annotation_repair import overlay_repairs, run_description_repairs
from dataset.action_annotation_revalidate import revalidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for mode in ('pilot', 'batch'):
        s = sub.add_parser(f'prepare-{mode}', help='Offline only: freeze inputs and write requests')
        s.add_argument('--out', required=True)
        s.add_argument('--source', default=str(GOLD) if mode == 'pilot' else 'artifacts/math-cot-pass4-selected5000-s42/samples.jsonl')
        s.add_argument('--config', type=Path, default=CONFIG)
        s.add_argument('--prompt-dir', type=Path, default=PROMPTS)
        s.add_argument('--seed', type=int, default=42)
        if mode == 'pilot': s.add_argument('--count', type=int, default=30)
    s = sub.add_parser('pilot', help='Call the real-time streaming API for the prepared pilot only')
    s.add_argument('--job', required=True)
    s.add_argument('--concurrency', type=int, default=2)
    s.add_argument('--retry-failed', action='store_true', help='Archive and explicitly re-request invalid/unresolved outputs')
    s = sub.add_parser('batch', help='Upload JSONL files, create/reconcile remote Batch jobs, download results')
    s.add_argument('--job', required=True)
    s.add_argument('--wait', action='store_true', help='Poll until all remote batches reach a terminal status')
    s.add_argument('--poll-seconds', type=int, default=60)
    s.add_argument('--adopt', action='append', default=[], metavar='PART=BATCH_ID')
    s.add_argument('--retry-submission', action='append', default=[], metavar='PART',
                   help='Only after independently confirming the previously ambiguous submission did not create a job')
    s.add_argument('--no-description-repair', action='store_true', help='Collect original Batch only; skip automatic description repair')
    s = sub.add_parser('repair-descriptions', help='Resume bounded description-only file Batch repair after the original Batch is collected')
    s.add_argument('--job', required=True)
    s.add_argument('--wait', action='store_true')
    s.add_argument('--poll-seconds', type=int, default=60)
    s = sub.add_parser('report', help='Offline: re-parse saved outputs and rebuild HTML/JSON/CSV')
    s.add_argument('--job', required=True)
    s.add_argument('--retry-job', action='append', help='Merge saved results from retry jobs without altering raw evidence; repeatable')
    s = sub.add_parser('collect-existing', help='Only reconcile/download existing Batch jobs and repairs; never create jobs')
    s.add_argument('--job', required=True)
    s.add_argument('--wait', action='store_true')
    s.add_argument('--poll-seconds', type=int, default=60)
    s.add_argument('--confirm-unsubmitted', action='append', default=[], metavar='REPAIRS/ROUND/PART',
                   help='Only after confirming with the platform that an ambiguous submission created no batch')
    s.add_argument('--adopt', action='append', default=[], metavar='REPAIRS/ROUND/PART=BATCH_ID',
                   help='Collect a known existing Batch ID; validate its input file and never submit replacements')
    s = sub.add_parser('revalidate', help='Reuse saved first-pass annotations; optionally repair descriptions in a NEW run')
    s.add_argument('--job', required=True, help='Original annotation job; old repairs/retries are ignored')
    s.add_argument('--out', required=True, help='Separate output directory; source reports remain unchanged')
    s.add_argument('--repair', action='store_true', help='After offline revalidation, submit only remaining description errors for repair')
    s.add_argument('--wait', action='store_true', help='With --repair, wait for the new repair batches to finish')
    s.add_argument('--poll-seconds', type=int, default=60)
    s = sub.add_parser('retry-batch', help='Offline: prepare a NEW file Batch job containing only unresolved/invalid/missing rows')
    s.add_argument('--job', required=True)
    s.add_argument('--out', required=True)
    args = p.parse_args()
    out = artifact_path(args.out if args.command.startswith('prepare-') or args.command == 'revalidate' else args.job)
    if args.command == 'revalidate':
        source_job = artifact_path(args.job)
        if out == source_job or out.is_relative_to(source_job) or source_job.is_relative_to(out):
            raise ValueError('Use a separate sibling --out for revalidation')
    with Pipeline(out) as pipeline:
        if args.command.startswith('prepare-'):
            mode = args.command.removeprefix('prepare-')
            # Repository gold is explicit; production data and output paths resolve onto /data.
            source = Path(args.source) if Path(args.source).is_absolute() else artifact_path(args.source)
            plan = prepare(out, source, mode, getattr(args, 'count', 5000), args.seed, args.config,
                           args.prompt_dir, expected=250 if mode == 'pilot' else 5000)
            print(f'PREPARED {plan["questions"]} questions; {len(plan["parts"])} files; '
                  f'{sum(p["bytes"] for p in plan["parts"])/1024**2:.1f} MiB; {out}', flush=True)
        elif args.command == 'pilot':
            run_pilot(out, args.concurrency, args.retry_failed, pipeline.check_stop)
        elif args.command == 'batch':
            adopts = dict(pair.split('=', 1) for pair in args.adopt)
            done = run_batch(out, pipeline.check_stop, args.wait, args.poll_seconds, args.retry_submission, adopts)
            plan = load_job(out)
            if done and not args.no_description_repair and plan.get('description_repair_max_rounds', 0):
                run_description_repairs(out, pipeline.check_stop, args.wait, args.poll_seconds)
        elif args.command == 'repair-descriptions':
            run_description_repairs(out, pipeline.check_stop, args.wait, args.poll_seconds)
        elif args.command == 'report':
            report(out, [artifact_path(p) for p in args.retry_job] if args.retry_job else None)
        elif args.command == 'collect-existing':
            collect_existing(out, pipeline.check_stop, args.wait, args.poll_seconds, args.confirm_unsubmitted,
                             adopts=dict(pair.split('=', 1) for pair in args.adopt))
        elif args.command == 'revalidate':
            revalidate(source_job, out, pipeline.check_stop)
            report(out)
            if args.repair:
                run_description_repairs(out, pipeline.check_stop, args.wait, args.poll_seconds)
        else:
            plan = load_job(out)
            if plan['mode'] != 'batch': raise ValueError('Use pilot --retry-failed for pilot jobs')
            for part in plan['parts']:
                require_collected_terminal(out, part)
            rows, _, results, _ = results_with_retries(out, plan)
            results, _ = overlay_repairs(out, plan, rows, results)
            ids = {r['custom_id'] for r in rows if r['custom_id'] not in results or not results[r['custom_id']]['resolved']}
            if not ids:
                print('No failed/unresolved/missing rows remain. No retry job created.')
                return
            target = artifact_path(args.out)
            if target == out or target.is_relative_to(out) or out.is_relative_to(target):
                raise ValueError('Use a separate sibling directory for retry jobs')
            with Pipeline(target):
                prepared = prepare(target, out / 'setup/samples.jsonl', 'batch', len(ids),
                                   config_path=out / 'setup/config.json', prompt_dir=out / 'setup',
                                   expected=len(rows), parent=out, selected_ids=ids)
            print(f'RETRY PREPARED {prepared["questions"]} rows at {target}; submit with batch --job ... --wait')


if __name__ == '__main__':
    main()
