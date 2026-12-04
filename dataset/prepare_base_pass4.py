"""CPU-only: freeze random distinct questions from a cleaned Math-CoT bundle."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from recipe.encoding import normalize_question, question_id

PROTOCOL = 'cleaned-math-cot-base-pass4-selection-v1'


def validate_sample(row):
    qid = question_id(row['question'])
    if row['question_id'] != qid or row['sample_id'] != digest([qid, row['response']]):
        raise ValueError('Cleaned sample text/identity changed')
    messages = row['messages']
    if ([m['role'] for m in messages] not in (['user'], ['system', 'user'])
            or normalize_question(row['question']) not in normalize_question(messages[-1]['content'])):
        raise ValueError('Expected original question-only messages; no assistant/reference turn')
    if any(t in m['content'] for m in messages for t in ('<|im_start|>', '<|im_end|>', '<|endoftext|>')):
        raise ValueError('Reserved chat token in prompt')
    if not str(row['answer']).strip() or row['answer'] is None:
        raise ValueError('Missing reference answer')


def as_question(row):
    # Reference response is saved separately and NEVER added to model messages.
    return {'sample_id': 'math-cot-pass4-' + row['question_id'], 'question_id': row['question_id'],
            'task': 'math', 'dataset': 'jasonrqh/Math-CoT-20k', 'question': row['question'],
            'gold_answer': row['answer'], 'messages': row['messages'], 'source': row['source'],
            'row_index': row['row_index'], 'reference_sample_id': row['sample_id'],
            'reference_characters': len(row['response']), 'curation_flags': row.get('curation', {}).get('flags', [])}


def verify_selection(out):
    out = Path(out)
    manifest = read_json(out / 'manifest.json')
    if manifest['protocol'] != PROTOCOL:
        raise ValueError('Not a cleaned Math-CoT pass@4 selection')
    for name, sha in manifest['files'].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Selection file changed: {name}')
    panel = list(iter_jsonl(out / 'panel.jsonl'))
    n = manifest['config']['size']
    if len(panel) != n or len({q['question_id'] for q in panel}) != n:
        raise ValueError('Selection does not contain the requested distinct questions')
    return manifest, panel


def prepare_selection(cleaned_dir, out, size=10000, seed=42, min_chars=5000, max_chars=30000):
    cleaned_dir, out = Path(cleaned_dir).resolve(), Path(out).resolve()
    if not (0 < size and 0 <= min_chars <= max_chars):
        raise ValueError('Require positive size and 0 <= min-chars <= max-chars')
    if out == cleaned_dir or cleaned_dir.is_relative_to(out):
        raise ValueError('Output may not replace/contain the input directory')
    source = cleaned_dir / 'cleaned.jsonl'
    summary = read_json(cleaned_dir / 'summary.json')
    sha = file_hash(source)
    if not summary.get('complete') or sha != summary['files']['cleaned.jsonl']:
        raise ValueError('Cleaning is incomplete or cleaned.jsonl changed')
    config = {'size': size, 'seed': seed, 'min_characters': min_chars, 'max_characters': max_chars,
              'length_unit': 'Python len(response), including whitespace/tags; inclusive bounds',
              'source_sha256': sha}
    if out.exists():
        manifest, _ = verify_selection(out)
        if manifest['config'] != config:
            raise ValueError('Selection options/source changed; use a new --out')
        return manifest
    candidates, conflicts = {}, set()
    total = eligible = 0
    for row in iter_jsonl(source):
        total += 1
        validate_sample(row)
        if not min_chars <= len(row['response']) <= max_chars:
            continue
        eligible += 1
        qid = row['question_id']
        info = {k: row[k] for k in ('sample_id', 'question_id', 'row_index', 'answer', 'source')}
        if qid in candidates:
            if candidates[qid]['answer'] != row['answer']:
                conflicts.add(qid)
            if (row['row_index'], row['sample_id']) < (candidates[qid]['row_index'], candidates[qid]['sample_id']):
                candidates[qid] = info
        else:
            candidates[qid] = info
    if total != summary['counts']['cleaned']:
        raise ValueError('Cleaned count differs from summary')
    for qid in conflicts:
        del candidates[qid]
    population = sorted(candidates.values(), key=lambda r: (r['row_index'], r['sample_id']))
    if len(population) < size:
        raise ValueError(f'Only {len(population)} eligible distinct questions, need {size}')
    chosen = random.Random(seed).sample(population, size)
    wanted = {r['sample_id'] for r in chosen}
    samples = {r['sample_id']: r for r in iter_jsonl(source) if r['sample_id'] in wanted}
    if len(samples) != size:
        raise ValueError('Selected source samples missing')
    selected = [samples[r['sample_id']] for r in chosen]
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.with_name('.' + out.name + '.partial-' + uuid.uuid4().hex)
    stage.mkdir()
    write_jsonl(stage / 'samples.jsonl', selected)
    write_jsonl(stage / 'panel.jsonl', [as_question(r) for r in selected])
    write_json(stage / 'selection.json', {'selected': chosen,
               'source_counts': dict(Counter(r['source'] for r in selected)),
               'character_counts': {'min': min(len(r['response']) for r in selected),
                                    'max': max(len(r['response']) for r in selected),
                                    'mean': sum(len(r['response']) for r in selected) / size}})
    for relative in ('dataset/prepare_base_pass4.py', 'recipe/common.py', 'recipe/encoding.py'):
        target = stage / 'code' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_text(encoding='utf-8').encode('utf-8'))
    manifest = {'protocol': PROTOCOL, 'created_at': now(), 'config': config,
                'source_path': str(source), 'cleaning_summary_sha256': file_hash(cleaned_dir / 'summary.json'),
                'cleaned_rows': total, 'eligible_rows': eligible, 'eligible_distinct_questions': len(population),
                'conflicting_gold_questions_excluded': sorted(conflicts),
                'deduplication': 'normalized question_id; retain smallest eligible row_index; exclude conflicting short answers',
                'sampling': 'uniform without replacement over distinct eligible questions; Python Random(seed)',
                'evaluation_scope': 'training-source ability probe; no additional holdout/benchmark exclusion; not a held-out benchmark',
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
    write_json(stage / 'manifest.json', manifest)
    # Atomic directory commit. A simultaneous creator cannot overwrite a nonempty bundle.
    stage.rename(out)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cleaned-dir', type=Path, default=ROOT / 'dataset/math-cot-20k/processed/first-correct-v1')
    p.add_argument('--out', type=Path, default=ROOT / 'dataset/math-cot-20k/processed/base-pass4-10000-s42')
    p.add_argument('--size', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-chars', type=int, default=5000)
    p.add_argument('--max-chars', type=int, default=30000)
    args = p.parse_args()
    manifest = prepare_selection(args.cleaned_dir, args.out, args.size, args.seed, args.min_chars, args.max_chars)
    print(f'Selected {manifest["config"]["size"]}/{manifest["eligible_distinct_questions"]} distinct questions; '
          f'seed={args.seed}; {args.out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
