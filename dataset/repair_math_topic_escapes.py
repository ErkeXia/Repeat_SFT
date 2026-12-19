"""Offline repair of invalid JSON escapes in a completed math-topic file Batch."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import annotate_math_topics as job
from dataset import math_topics as topics
from dataset.math_topic_report import report
from recipe.common import file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.paths import artifact_path

SOURCE = 'runs/math-topics-5000-s42'
OUT = 'runs/math-topics-5000-s42-repaired-v1'
INVALID_ESCAPE = r'Invalid \escape'


def is_candidate(row):
    return row['status'] == 'invalid_output' and row.get('error', '').startswith(INVALID_ESCAPE)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON keys in model reply')
    return obj


def repair_reply(raw):
    """Only insert a backslash at a decoder-reported invalid escape. Keep valid escapes intact."""
    candidate = deepcopy(raw)
    message = candidate['response']['body']['choices'][0]['message']
    content = message['content']
    positions = []
    audit = {'original_content': content, 'inserted_at_original_offsets': positions}
    try:
        while True:
            try:
                json.loads(content, object_pairs_hook=unique_keys)
                break
            except json.JSONDecodeError as exc:
                if exc.msg != INVALID_ESCAPE or content[exc.pos:exc.pos+1] != '\\':
                    raise
                positions.append(exc.pos - len(positions))
                content = content[:exc.pos] + '\\' + content[exc.pos:]
        if not positions:
            raise ValueError('No invalid JSON escape found')
        message['content'] = content
        parsed = topics.parse_reply(candidate)
        if parsed['status'] != 'labeled':
            raise ValueError(parsed['error'])
        parsed['reason'].encode('utf-8')  # Reject unpaired surrogates before publishing any files.
    except ValueError as exc:
        return None, {**audit, 'candidate_content': content, 'repaired': False, 'repair_error': str(exc)}
    # Some literal TeX commands start like legal JSON escapes (\frac, \beta, \to, ...).
    # Preserve those bytes, but flag decoded control characters for manual inspection.
    controls = any(ord(c) < 32 for c in parsed['reason'])
    return parsed, {**audit, 'candidate_content': content, 'repaired': True,
                    'topic_id': parsed['topic_id'], 'domain': parsed['domain'], 'reason_control_chars': controls}


def recover(source):
    plan = job.load_plan(source)
    saved = list(iter_jsonl(source / 'report/results.jsonl'))
    original = {r['custom_id']: r for r in saved}
    if len(original) != len(saved) or len(saved) != plan['questions']:
        raise ValueError('Expected one original result per question')
    if any(r['status'] == 'pending' for r in saved):
        raise ValueError('Original annotation is still pending. Finish collecting it first.')
    targets = {cid for cid, row in original.items() if is_candidate(row)}
    audits = {}

    def parse(raw):
        cid = raw['custom_id']
        label = topics.parse_reply(raw)
        if cid not in targets:
            return label
        if not is_candidate(label):
            raise ValueError(f'Original reply no longer matches the reported escape error: {cid}')
        fixed, detail = repair_reply(raw)
        before = original[cid]
        audits[cid] = {'custom_id': cid, 'question_id': before['question_id'], 'row_index': before['row_index'],
                       'original_error': before['error'], **detail}
        return fixed or label

    # Replay only archived files. This checks part membership, terminal states and download hashes,
    # retains the reused pilot labels, and applies the original review rules to recovered labels.
    replay, finished = job.collected(source, plan, parse_reply=parse)
    if len(finished) != len(plan['parts']) or set(audits) != targets:
        raise ValueError('Missing, incomplete or modified Batch downloads. Check the original job directory.')
    by_id = {r['custom_id']: r for r in replay}
    if len(by_id) != len(replay) or by_id.keys() != original.keys():
        raise ValueError('Archived replies and report have different question IDs')
    rows = []
    for cid, before in original.items():
        after = by_id[cid]
        if cid in audits and audits[cid]['repaired']:
            if any(after.get(key) != value for key, value in before.items()
                   if key not in ('status', 'error', 'needs_review')):
                raise ValueError(f'Question metadata mismatch: {cid}')
            after['escape_repaired'] = True
            if audits[cid]['reason_control_chars']:
                after.update(reason_control_chars=True, needs_review=True)
            rows.append(after)
        else:
            if before != after:
                raise ValueError(f'Archived reply disagrees with original result: {cid}')
            rows.append(before)
    audit = sorted(audits.values(), key=lambda a: a['row_index'])
    before_counts = Counter(r['status'] for r in saved)
    after_counts = Counter(r['status'] for r in rows)
    repaired = sum(a['repaired'] for a in audit)
    stats = {'total': len(rows), 'labeled_before': before_counts['labeled'], 'attempted': len(audit),
             'repaired': repaired, 'unresolved': len(audit) - repaired, 'labeled_after': after_counts['labeled'],
             'remaining_unlabeled': len(rows) - after_counts['labeled'],
             'status_before': dict(before_counts), 'status_after': dict(after_counts),
             'control_char_reviews': sum(a.get('reason_control_chars', False) for a in audit)}
    return plan, rows, audit, stats


def run(source, out, *, dry_run=False):
    source, out = source.resolve(), out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Keep the repaired output separate from the original job')
    plan, rows, audit, stats = recover(source)
    for entry in audit:
        outcome = entry.get('topic_id') or entry['repair_error']
        print(f'Row {entry["row_index"]:5d}  {outcome}  insertions={len(entry["inserted_at_original_offsets"])}')
    print(f'{"PREVIEW" if dry_run else "OFFLINE"} attempted={stats["attempted"]} repaired={stats["repaired"]} '
          f'unresolved={stats["unresolved"]} labeled={stats["labeled_before"]} -> {stats["labeled_after"]} '
          f'of {stats["total"]} remaining_unlabeled={stats["remaining_unlabeled"]} '
          f'control_char_reviews={stats["control_char_reviews"]}')
    if dry_run:
        return stats

    inputs = {'source': str(source), 'plan_sha256': file_hash(source / 'setup/plan.json'),
              'results_sha256': file_hash(source / 'report/results.jsonl'),
              'code': {f: file_hash(ROOT / 'dataset' / f) for f in
                       ('repair_math_topic_escapes.py', 'annotate_math_topics.py', 'math_topics.py', 'math_topic_report.py')}}
    if out.exists():
        manifest = read_json(out / 'manifest.json') if (out / 'manifest.json').is_file() else {}
        if manifest.get('inputs') != inputs or manifest.get('stats') != stats:
            raise ValueError(f'Different existing output at {out}. Use a fresh --out.')
        for name, sha in manifest['files'].items():
            if file_hash(out / 'report' / name) != sha:
                raise ValueError(f'Existing report changed: {name}. Use a fresh --out.')
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix='.topic-repair-') as tmp:
            stage = Path(tmp) / 'job'
            folder = stage / 'report'
            report(stage, plan, rows, repair_stats=stats)
            write_jsonl(folder / 'escape_repairs.jsonl', audit)
            write_jsonl(folder / 'remaining_unlabeled.jsonl', (r for r in rows if r['status'] != 'labeled'))
            write_json(stage / 'manifest.json', {'created_at': now(), 'inputs': inputs, 'stats': stats,
                       'files': {f.name: file_hash(f) for f in folder.iterdir()}})
            stage.rename(out)
    print(f'REPORT {out / "report/report.html"}')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=SOURCE, help='Original completed annotation job with Batch downloads')
    parser.add_argument('--out', default=OUT, help='Separate output directory')
    parser.add_argument('--dry-run', action='store_true', help='Validate and preview changes without writing files')
    args = parser.parse_args()
    try:
        run(artifact_path(args.source), artifact_path(args.out), dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
