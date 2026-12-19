"""A100 host, CPU only. Pilot 200 question-only labels, then explicitly opt in to the 5000-question run."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import math_topics as topics
from dataset.action_annotation_api import (TERMINAL, download_result, make_client, require_collected_terminal,
                                           sleep_checked, state_path, submit_part)
from dataset.action_reannotation import retry_read
from dataset.math_topic_report import report
from recipe.common import (append_jsonl, digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl)
from recipe.paths import artifact_path
from recipe.pipeline import Pipeline

SOURCE = 'runs/structure-fps-endoftext-320x30-s42/bundle/pool/samples.jsonl'
PROTOCOL = 'math-topics-question-only-v1'


def load_plan(out):
    plan = read_json(out / 'setup/plan.json')
    if plan['protocol'] != PROTOCOL or plan['taxonomy'] != topics.TAXONOMY:
        raise ValueError('Incompatible math topic job or taxonomy')
    for name, sha in plan['files'].items():
        if file_hash(out / 'setup' / name) != sha:
            raise ValueError(f'Frozen input changed: {name}')
    return plan


def collected(out, plan, *, parse_reply=topics.parse_reply):
    """Match response IDs within each part. Resolve a missing response only after downloading all output/error files."""
    folder = out / 'setup'
    samples = list(iter_jsonl(folder / 'samples.jsonl'))
    reused = {r['custom_id']: r['label'] for r in iter_jsonl(folder / 'reused.jsonl')}
    expected = [cid for part in plan['parts'] for cid in part['ids']] + list(reused)
    if (len(samples) != plan['questions'] or len(expected) != len(set(expected))
            or set(expected) != {r['custom_id'] for r in samples if r['question']}):
        raise ValueError('Question IDs do not match the frozen request set')
    labels = dict(reused)
    finished = set()
    for part in plan['parts']:
        path = state_path(out, part)
        state = read_json(path) if path.exists() else {}
        if state.get('remote', {}).get('status') not in TERMINAL:
            continue
        try:
            require_collected_terminal(out, part)
        except ValueError:
            continue  # Interrupted during download. Resume will finish and verify both files.
        finished.add(part['name'])
        ids = set(part['ids'])
        for kind in ('output', 'error'):
            if not state['remote'].get(f'{kind}_file_id'):
                continue
            raw_path = out / 'downloads' / part['name'] / f'{kind}.jsonl'
            for raw in iter_jsonl(raw_path):
                cid = raw.get('custom_id')
                if cid not in ids or cid in labels:
                    raise ValueError(f'Duplicate or unexpected response ID in {raw_path}: {cid}')
                labels[cid] = parse_reply(raw)
        for cid in ids - labels.keys():
            labels[cid] = {'status': 'missing_response', 'error': f'Missing response in {part["name"]}'}
    rows = []
    for sample in samples:
        cid = sample['custom_id']
        label = labels.get(cid, {'status': 'pending' if sample['question'] else 'no_question'})
        review = label['status'] != 'pending' and bool(
            label['status'] != 'labeled' or sample['input_flags'] or label['model_review']
            or label['alternative_topic_id'] or label['topic_id'] == 'O01')
        rows.append({**sample, **label, 'needs_review': review, 'reused_from_pilot': cid in reused})
    return rows, finished


def prepare(out, mode, source, seed, pilot, check_stop):
    out.mkdir(parents=True, exist_ok=True)
    spec = {'mode': mode, 'source': str(source), 'seed': seed, 'pilot': str(pilot) if pilot else None}
    if (out / 'setup').exists():
        plan = load_plan(out)
        if plan['spec'] != spec:
            raise ValueError('Different source, seed, pilot or mode. Choose a new --out directory.')
        return plan
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.prepare-topics-') for p in out.iterdir()):
        raise ValueError('Choose a fresh topic job directory')
    if not source.is_file():
        raise FileNotFoundError(f'Missing 5000-question pool: {source}. Use --source to specify the actual samples.jsonl.')
    cfg = topics.config()
    pool = topics.read_pool(source, check_stop)
    pool_hash = digest(pool)
    pilot_rows = topics.pilot_sample(pool, seed)
    reused = {}
    if mode == 'pilot':
        rows = pilot_rows
    elif mode == 'full' and pilot:
        rows = pool
        parent = load_plan(pilot)
        if (parent['spec']['mode'] != 'pilot' or parent['spec']['seed'] != seed or parent['pool_hash'] != pool_hash
                or parent['system_hash'] != digest(topics.SYSTEM) or read_json(pilot / 'setup/config.json') != cfg
                or list(iter_jsonl(pilot / 'setup/samples.jsonl')) != pilot_rows):
            raise ValueError('Pilot pool, sample, prompt or configuration changed. Start a new pilot.')
        previous, done = collected(pilot, parent)
        if len(done) != len(parent['parts']) or not any(r['status'] == 'labeled' for r in previous):
            raise ValueError('Finish the pilot and review its labels before running full')
        for r in previous:
            if r['status'] == 'labeled':
                reused[r['custom_id']] = {k: r[k] for k in ('status', 'topic_id', 'domain', 'topic',
                                                            'alternative_topic_id', 'reason', 'model_review')}
    else:
        raise ValueError('Full annotation requires a completed --pilot directory')
    new = [r for r in rows if r['question'] and r['custom_id'] not in reused]
    with tempfile.TemporaryDirectory(dir=out, prefix='.prepare-topics-') as work:
        setup = Path(work) / 'setup'
        setup.mkdir()
        write_json(setup / 'config.json', cfg)
        (setup / 'system_prompt.txt').write_text(topics.SYSTEM, encoding='utf-8', newline='\n')
        write_jsonl(setup / 'samples.jsonl', rows)
        write_jsonl(setup / 'reused.jsonl', ({'custom_id': cid, 'label': label} for cid, label in reused.items()))
        parts = topics.write_requests(setup / 'requests', new, cfg)
        for name in ('annotate_math_topics.py', 'math_topics.py', 'math_topic_report.py'):
            (setup / 'code').mkdir(exist_ok=True)
            shutil.copyfile(ROOT / 'dataset' / name, setup / 'code' / name)
        plan = {'protocol': PROTOCOL, 'job_id': 'topic-' + uuid.uuid4().hex[:16], 'created_at': now(),
                'spec': spec, 'taxonomy': topics.TAXONOMY, 'system_hash': digest(topics.SYSTEM),
                'pool_hash': pool_hash, 'pool_size': len(pool), 'pool_no_question': sum(not r['question'] for r in pool),
                'questions': len(rows), 'requests': len(new), 'reused': len(reused), 'parts': parts,
                'files': {p.relative_to(setup).as_posix(): file_hash(p) for p in setup.rglob('*') if p.is_file()}}
        write_json(setup / 'plan.json', plan)
        check_stop()
        setup.rename(out / 'setup')
    return plan


def run(out, plan, check_stop, *, offline=False, once=False, poll_seconds=60, adopts=None, retries=(), client=None):
    names = {p['name'] for p in plan['parts']}
    if not set(adopts or {}) <= names or not set(retries) <= names:
        raise ValueError('Unknown Batch part in --adopt or --retry-submission')
    rows, finished = collected(out, plan)
    report(out, plan, rows)
    if offline or finished == names:
        return
    cfg = read_json(out / 'setup/config.json')
    client = client or make_client(cfg)
    for part in plan['parts']:
        check_stop()
        if part['name'] in finished:
            continue
        state = submit_part(out, part, plan, client, cfg, check_stop,
                            part['name'] in retries, (adopts or {}).get(part['name']))
        print(f'BATCH {part["name"]} {state["batch_id"]} {state["status"]}', flush=True)

    while True:
        changed = False
        for part in plan['parts']:
            check_stop()
            name = part['name']
            if name in finished:
                continue
            state = read_json(state_path(out, part))
            remote = retry_read(lambda: client.batches.retrieve(state['batch_id']).model_dump(mode='json'),
                                out, cfg, check_stop, f'status {name}')
            if remote.get('input_file_id') != state['input_file_id']:
                raise ValueError(f'Input file mismatch in {name}')
            state.update(status=remote['status'], remote=remote, last_poll=now())
            write_json(state_path(out, part), state)
            append_jsonl(out / 'events.jsonl', {'at': now(), 'part': name, 'remote': remote})
            print(f'BATCH {name} {remote["status"]} {remote.get("request_counts")}', flush=True)
            if remote['status'] in TERMINAL:
                for kind in ('output', 'error'):
                    fid = remote.get(f'{kind}_file_id')
                    if fid:
                        retry_read(lambda: download_result(out, part, kind, fid, client, state),
                                   out, cfg, check_stop, f'download {name}/{kind}')
                changed = True
        if changed:
            rows, finished = collected(out, plan)
            report(out, plan, rows)
        if once or finished == names:
            return
        sleep_checked(poll_seconds, check_stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('pilot', 'full'):
        sub = commands.add_parser(command)
        if command == 'full':
            sub.add_argument('--pilot', required=True, help='Completed and reviewed pilot directory')
        else:
            sub.add_argument('--seed', type=int, default=42)
        sub.add_argument('--source', help='The exact 5000-question samples.jsonl')
        sub.add_argument('--out')
        sub.add_argument('--prepare-only', action='store_true', help='Offline preview, no upload or API key')
        sub.add_argument('--once', action='store_true', help='Submit/resume, poll once and exit')
        sub.add_argument('--poll-seconds', type=int, default=60)
        sub.add_argument('--adopt', action='append', default=[], metavar='PART=BATCH_ID')
        sub.add_argument('--retry-submission', action='append', default=[], metavar='PART')
    commands.add_parser('report', help='Rebuild from saved downloads without network access').add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'report':
        out = artifact_path(args.out)
        plan = load_plan(out)
        with Pipeline(out) as pipeline:
            run(out, plan, pipeline.check_stop, offline=True)
        return
    if args.poll_seconds < 10:
        parser.error('--poll-seconds must be at least 10')
    adopts = {}
    for item in args.adopt:
        name, _, bid = item.partition('=')
        if not bid or name in adopts:
            parser.error('Use --adopt PART=BATCH_ID once per part')
        adopts[name] = bid
    pilot = artifact_path(args.pilot) if args.command == 'full' else None
    parent = load_plan(pilot)['spec'] if pilot else None
    seed = parent['seed'] if pilot else args.seed
    source = artifact_path(args.source or (parent['source'] if pilot else SOURCE))
    size = '5000' if pilot else 'pilot200'
    out = artifact_path(args.out or f'runs/math-topics-{size}-s{seed}')
    with Pipeline(out) as pipeline:
        plan = prepare(out, args.command, source, seed, pilot, pipeline.check_stop)
        print(f'{args.command} pool={plan["pool_size"]} selected={plan["questions"]} '
              f'reused={plan["reused"]} requests={plan["requests"]} parts={len(plan["parts"])}', flush=True)
        run(out, plan, pipeline.check_stop, offline=args.prepare_only, once=args.once,
            poll_seconds=args.poll_seconds, adopts=adopts, retries=args.retry_submission)


if __name__ == '__main__':
    main()
