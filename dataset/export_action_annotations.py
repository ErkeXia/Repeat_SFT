"""Export only question_id and the unchanged step_id/action/desc annotation list."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipe.common import file_hash, iter_jsonl, read_json, write_jsonl
from recipe.paths import artifact_path


def export_annotations(source, out, expected_count=5000):
    source, out = Path(source).resolve(), Path(out).resolve()
    manifest_path = source / 'exports/manifest.json'
    input_path = source / 'exports/valid_annotations.jsonl'
    if out == source or out.is_relative_to(source):
        raise ValueError('Choose an output outside the source run to preserve its results')
    if expected_count <= 0:
        raise ValueError('expected_count must be positive')
    manifest_sha = file_hash(manifest_path)
    manifest = read_json(manifest_path)
    if (manifest.get('complete') is not True or manifest.get('pending_total') != 0
            or manifest.get('invalid_total') != 0 or manifest.get('questions') != expected_count
            or manifest.get('valid_total') != expected_count):
        raise ValueError(f'Expected a complete run with exactly {expected_count} valid questions and no invalid/pending')
    input_sha = file_hash(input_path)
    if manifest.get('files', {}).get('valid_annotations.jsonl') != input_sha:
        raise ValueError('Source valid_annotations.jsonl differs from its export manifest')

    records, seen, total_steps = [], set(), 0
    for row in iter_jsonl(input_path):
        qid = row.get('question_id')
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError(f'Missing/duplicate question_id: {qid}')
        if row.get('status') != 'ok' or row.get('unresolved_reason') is not None:
            raise ValueError(f'{qid}: source annotation is not resolved')
        steps = row.get('steps')
        if not isinstance(steps, list) or not steps:
            raise ValueError(f'{qid}: expected a nonempty steps list')
        annotation = []
        for position, step in enumerate(steps, 1):
            if (not isinstance(step, dict) or type(step.get('step_id')) is not int or step['step_id'] != position
                    or not isinstance(step.get('action'), str) or not step['action'].strip()
                    or not isinstance(step.get('desc'), str) or not step['desc'].strip()):
                raise ValueError(f'{qid}: invalid step_id/action/desc at position {position}')
            # Copy values verbatim, retaining input question order and step order.
            annotation.append({key: step[key] for key in ('step_id', 'action', 'desc')})
        records.append({'question_id': qid, 'annotation': annotation})
        seen.add(qid)
        total_steps += len(annotation)
    if len(records) != expected_count:
        raise ValueError(f'Expected {expected_count} unique questions, found {len(records)}')
    if file_hash(input_path) != input_sha or file_hash(manifest_path) != manifest_sha:
        raise ValueError('Source changed during export; wait until its writer stops and rerun')
    if out.exists():
        if not out.is_file() or list(iter_jsonl(out)) != records:
            raise FileExistsError(f'Output already contains different data; choose a new --out: {out}')
        state = 'Already exported'
    else:
        write_jsonl(out, records)
        state = 'Exported'
    print(f'{state}: {len(records)} questions; {total_steps} steps; {out}', flush=True)
    return {'questions': len(records), 'steps': total_steps, 'out': str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Completed run containing exports/valid_annotations.jsonl')
    parser.add_argument('--out', required=True, help='Standalone JSONL file outside the source run')
    parser.add_argument('--expected-count', type=int, default=5000)
    args = parser.parse_args()
    export_annotations(artifact_path(args.source), artifact_path(args.out), args.expected_count)


if __name__ == '__main__':
    main()
