"""Select up to 30 forbidden-term-only annotations, repair via API, and retain complete replies."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.action_annotation import CONFIG
from dataset.action_annotation_api import make_client, pilot_one
from dataset.forbidden_repair import PROMPT, load_job, prepare
from dataset.forbidden_repair_report import report
from recipe.common import iter_jsonl, read_json
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline


def run(out, plan, concurrency, check_stop, client=None):
    if not 1 <= concurrency <= 8:
        raise ValueError('concurrency must be 1..8')
    requests = list(iter_jsonl(out / 'setup/requests.jsonl'))
    config = read_json(out / 'setup/config.json')
    def check_api_failure(request):
        path = out / 'raw' / f'{request["custom_id"]}.json'
        if not path.exists():
            return
        raw = read_json(path)
        status = (raw.get('response') or {}).get('status_code')
        if status in (400, 401, 403, 404, 422):
            raise RuntimeError(f'API rejected request (HTTP {status}); full error retained at {path}. '
                               'No mode/model fallback was used. Fix configuration and use a new --out.')
    report(out, plan)
    for request in requests:
        check_api_failure(request)  # A previous parameter rejection must not trigger more paid calls.
    pending = [r for r in requests if not (out / 'raw' / f'{r["custom_id"]}.json').exists()]
    if not pending:
        return
    client = client or make_client(config)
    try:
        # The first selected question doubles as a real parameter check, without an extra request.
        if len(pending) == len(requests):
            first = pending.pop(0)
            pilot_one(out, first, client, config, check_stop, retries=1)
            report(out, plan)
            check_api_failure(first)
        iterator, active = iter(pending), {}
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            def launch():
                check_stop()
                request = next(iterator, None)
                if request:
                    active[pool.submit(pilot_one, out, request, client, config, check_stop, retries=1)] = request
            for _ in range(concurrency):
                launch()
            while active:
                check_stop()
                done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    request = active.pop(future)
                    future.result()
                    report(out, plan)
                    check_api_failure(request)
                for _ in done:
                    launch()
    finally:
        report(out, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run'):
        p = sub.add_parser(command)
        p.add_argument('--source', required=True, help='Completed relaxed parent run OR allow-the-problem partition directory')
        p.add_argument('--out', required=True, help='New pilot directory on the data volume')
        p.add_argument('--count', type=int, default=30)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--thinking', choices=('on', 'off'), default='on')
        p.add_argument('--thinking-budget', type=int, help='Thinking token budget, used only with --thinking on')
        p.add_argument('--max-tokens', type=int)
        p.add_argument('--config', type=Path, default=CONFIG)
        p.add_argument('--prompt', type=Path, default=PROMPT)
        p.add_argument('--concurrency', type=int, default=2, help='Concurrent streaming requests after the first question')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    args = parser.parse_args()
    out = artifact_path(args.out)
    with Pipeline(out) as pipeline:
        if args.command == 'report':
            report(out)
            return
        if args.thinking == 'off' and args.thinking_budget is not None:
            parser.error('--thinking-budget only applies to --thinking on')
        if not 1 <= args.concurrency <= 8:
            parser.error('--concurrency must be 1..8')
        plan = prepare(out, artifact_path(args.source), count=args.count, seed=args.seed,
                       thinking=args.thinking == 'on', config_path=args.config,
                       thinking_budget=args.thinking_budget, max_tokens=args.max_tokens, prompt_path=args.prompt)
        pipeline.check_stop()
        if args.command == 'prepare':
            report(out, plan)
        else:
            run(out, plan, args.concurrency, pipeline.check_stop)


if __name__ == '__main__':
    main()
