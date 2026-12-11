"""Reannotate only final invalid questions once with Qwen, then merge valid/invalid exports."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.action_reannotation import CONFIG, PROMPTS, prepare, run
from dataset.action_reannotation_report import report
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run'):
        p = sub.add_parser(command)
        p.add_argument('--source', required=True, help='Completed two-pass repair run with exports/manifest.json')
        p.add_argument('--out', required=True, help='Separate new output directory')
        p.add_argument('--expected-count', type=int, default=5000)
        p.add_argument('--thinking', choices=('on', 'off'), default='on')
        p.add_argument('--thinking-budget', type=int)
        p.add_argument('--max-tokens', type=int)
        p.add_argument('--config', type=Path, default=CONFIG)
        p.add_argument('--prompt-dir', type=Path, default=PROMPTS)
        if command == 'run':
            p.add_argument('--wait', action='store_true', help='Keep collecting until every Batch is terminal')
            p.add_argument('--poll-seconds', type=int, default=60)
            p.add_argument('--retry-submission', action='append', default=[], metavar='part-0001')
            p.add_argument('--adopt', action='append', default=[], metavar='part-0001=BATCH_ID')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command != 'report' and args.thinking == 'off' and args.thinking_budget is not None:
        parser.error('--thinking-budget only applies to --thinking on')
    adopts = {}
    if args.command == 'run':
        if args.poll_seconds < 10:
            parser.error('--poll-seconds must be >=10')
        for item in args.adopt:
            if '=' not in item:
                parser.error('--adopt requires part-0001=BATCH_ID')
            name, ident = item.split('=', 1)
            if name in adopts or not ident:
                parser.error('Duplicate or empty --adopt entry')
            adopts[name] = ident
    out = artifact_path(args.out)
    with Pipeline(out) as pipeline:
        if args.command == 'report':
            report(out)
            return
        plan = prepare(out, artifact_path(args.source), expected_count=args.expected_count,
                       thinking=args.thinking == 'on', config_path=args.config, prompt_dir=args.prompt_dir,
                       thinking_budget=args.thinking_budget, max_tokens=args.max_tokens, check_stop=pipeline.check_stop)
        if args.command == 'prepare':
            report(out, plan)
        else:
            run(out, plan, pipeline.check_stop, wait_all=args.wait, poll_seconds=args.poll_seconds,
                retry_submissions=args.retry_submission, adopts=adopts)


if __name__ == '__main__':
    main()
