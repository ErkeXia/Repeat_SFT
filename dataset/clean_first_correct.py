"""Clean a LOCAL Math-CoT parquet/JSONL; append-only, resumable CPU processing."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from html import escape
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.first_correct import VERSION, AnswerMatcher, clean_response
from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, read_json, write_json
from recipe.data import adapt_sft
from recipe.pipeline import Pipeline


def raw_rows(path):
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()
    elif path.suffix.lower() == '.jsonl':
        yield from iter_jsonl(path)
    else:
        raise ValueError('Input must be a local .parquet or .jsonl file')


def recover_records(path):
    """Streaming recovery, preserving a torn final write without copying the corpus."""
    if not path.exists():
        return 0
    count, end = 0, 0
    with path.open('rb') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                backup = path.with_name(path.name + '.torn-' + uuid.uuid4().hex)
                backup.write_bytes(line)
                break
            record = json.loads(line)
            checksum = record.pop('record_sha256')
            if record['row_index'] != count or checksum != digest(record):
                raise ValueError(f'Corrupt/duplicate/out-of-order ledger record {count}')
            end, count = stream.tell(), count + 1
    if end != path.stat().st_size:
        with path.open('r+b') as stream:
            stream.truncate(end)
    return count


def tokenizer_identity(directory):
    if directory is None:
        return None
    directory = directory.resolve(strict=True)
    files = {p.name: file_hash(p) for p in sorted(directory.iterdir())
             if p.is_file() and p.suffix in ('.json', '.jinja', '.model', '.txt')}
    if not files:
        raise ValueError('No tokenizer files found in --tokenizer-dir')
    return {'files': files}


def load_tokenizer(directory):
    if directory is None:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)


def make_record(raw, index, matcher, tokenizer=None):
    # Accept the original HF schema and existing adapted training JSONL.
    adapted = 'messages' in raw and 'sample_id' in raw
    parent = dict(raw) if adapted else adapt_sft(raw, index)
    response, audit = clean_response(parent['response'], parent['answer'], matcher)
    audit.update(original_words=len(parent['response'].split()),
                 edited_words=len(response.split()) if response is not None else None)
    cleaned = None
    counts = {'response_tokens': None, 'reasoning_tokens': None,
              'supervised_tokens': None, 'total_tokens': None}
    if response is not None:
        cleaned = {k: parent[k] for k in ('question_id', 'question', 'answer', 'source', 'messages')}
        cleaned.update(row_index=parent.get('row_index', index), response=response,
                       sample_id=digest([parent['question_id'], response]))
        if tokenizer is not None:
            from recipe.encoding import encode_example
            encoded = encode_example(tokenizer, cleaned, max_length=10**9)
            counts.update(response_tokens=len(tokenizer.encode(response, add_special_tokens=False)),
                          reasoning_tokens=len(tokenizer.encode(response.split('</think>')[0].split('<think>')[1],
                                                               add_special_tokens=False)),
                          supervised_tokens=encoded['supervised_tokens'], total_tokens=len(encoded['input_ids']))
        cleaned['curation'] = {'protocol': VERSION, 'original_sample_id': parent['sample_id'],
                               'original_response_sha256': digest(parent['response']),
                               'ledger_row_index': index, 'match_method': audit['match_method'],
                               'flags': audit['flags'], 'lengths': counts}
        # Never copy old lengths, likelihoods or advantage scores onto the new response.
    result = {'row_index': index, 'source_row_index': parent.get('row_index', index),
              'question_id': parent['question_id'], 'original': raw,
              'cleaned': cleaned, 'audit': audit, 'lengths': counts}
    result['record_sha256'] = digest(result)
    return result


def export(out, expected):
    counts, reasons, flags, sources, methods = (Counter() for _ in range(5))
    original_chars = edited_chars = removed_chars = 0
    previews = {'cleaned': [], 'review': []}
    names = ['cleaned.jsonl', 'review.jsonl', 'index.csv', 'preview.html']
    temporary = {name: out / (name + '.tmp') for name in names}
    with temporary['cleaned.jsonl'].open('w', encoding='utf-8', newline='\n') as good, \
            temporary['review.jsonl'].open('w', encoding='utf-8', newline='\n') as review, \
            temporary['index.csv'].open('w', encoding='utf-8', newline='') as index:
        columns = ['row_index', 'source_row_index', 'question_id', 'source', 'status', 'reason',
                   'match_method', 'selected_box_index', 'matched_inside_think', 'flags',
                   'original_characters', 'edited_characters', 'removed_tail_characters',
                   'original_words', 'edited_words', 'response_tokens', 'reasoning_tokens',
                   'supervised_tokens', 'total_tokens']
        writer = csv.DictWriter(index, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for record in iter_jsonl(out / 'records.jsonl'):
            a, sample = record['audit'], record['cleaned']
            status = a['status']
            counts[status] += 1
            flags.update(a['flags'])
            original = record['original']
            source = original.get('data_source', original.get('source', 'unknown'))
            sources[source] += 1
            if sample is not None:
                good.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
                methods[a['match_method']] += 1
                original_chars += a['original_characters']
                edited_chars += a['edited_characters']
                removed_chars += a['removed_tail_characters']
            else:
                review.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                reasons[a['reason']] += 1
            row = {key: a.get(key) for key in columns}
            row.update({key: record[key] for key in ('row_index', 'source_row_index', 'question_id')})
            row.update(record['lengths'])
            row.update(source=source, flags=';'.join(a['flags']))
            writer.writerow(row)
            if len(previews[status]) < 12:
                previews[status].append(record)
    if sum(counts.values()) != expected:
        raise ValueError('Ledger row count differs from completed input count')
    summary = {'protocol': VERSION, 'complete': True, 'total': expected,
               'counts': dict(counts), 'review_reasons': dict(reasons), 'flags': dict(flags),
               'sources': dict(sources), 'match_methods': dict(methods),
               'cleaned_rows_original_characters': original_chars,
               'cleaned_rows_edited_characters': edited_chars,
               'removed_tail_characters': removed_chars,
               'note': 'Automatic reference-answer matching; does not certify reasoning. '
                       'No token lengths are inferred from characters or publisher lengths.'}
    html = ['<!doctype html><meta charset="utf-8"><title>First correct boxed answer</title>',
            '<style>body{max-width:1100px;margin:32px auto;font:16px system-ui;padding:16px}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f8;padding:18px}'
            'details{margin:18px 0}h2{margin-top:36px}</style>',
            '<h1>First correct boxed answer</h1><p>Preview: first 12 cleaned and first 12 review rows. '
            'Full originals, edits and decisions: records.jsonl. All lengths below are characters.</p>',
            '<pre>' + escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre>']
    for status, records in previews.items():
        html.append('<h2>' + status + '</h2>')
        for r in records:
            raw, a = r['original'], r['audit']
            html.append(f'<details><summary>row {r["source_row_index"]}: '
                        f'{escape(str(a.get("reason") or a.get("match_method")))}; '
                        f'{a["original_characters"]} → {a["edited_characters"]}</summary>')
            for label, value in [('Question', raw['question']), ('Reference', raw['answer']),
                                 ('Decision', json.dumps(a, ensure_ascii=False, indent=2)),
                                 ('Original', raw['response']),
                                 ('Edited', r['cleaned']['response'] if r['cleaned'] else '(unchanged; review)')]:
                html.append('<h3>' + label + '</h3><pre>' + escape(str(value)) + '</pre>')
            html.append('</details>')
    temporary['preview.html'].write_bytes(('\n'.join(html) + '\n').encode('utf-8'))
    for name, temp in temporary.items():
        os.replace(temp, out / name)
    summary['files'] = {name: file_hash(out / name) for name in names}
    write_json(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'dataset/math-cot-20k/raw/Math-CoT-20k.parquet')
    parser.add_argument('--out', type=Path, default=ROOT / 'dataset/math-cot-20k/processed/first-correct-v1')
    parser.add_argument('--matcher', choices=['math-verify', 'literal'], default='math-verify')
    parser.add_argument('--timeout', type=int, default=3, help='Seconds per symbolic comparison, isolated CPU worker')
    parser.add_argument('--tokenizer-dir', type=Path, help='Optional LOCAL tokenizer; never downloads anything')
    parser.add_argument('--limit', type=int, help='Only process the first N rows, for smoke tests')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.timeout < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--timeout and --limit must be positive')
    source, out = args.source.resolve(strict=True), args.out.resolve()
    if source.is_relative_to(out):
        raise ValueError('Source must be outside the output directory')
    package_names = ['math-verify', 'latex2sympy2_extended', 'sympy'] if args.matcher == 'math-verify' else []
    if source.suffix.lower() == '.parquet':
        package_names.append('pyarrow')
    if args.tokenizer_dir is not None:
        package_names.extend(['transformers', 'tokenizers'])
    packages = {name: importlib.metadata.version(name) for name in package_names}
    code = {str(p.relative_to(ROOT)): digest(p.read_text(encoding='utf-8')) for p in
            [Path(__file__), ROOT / 'dataset/first_correct.py', ROOT / 'recipe/data.py',
             ROOT / 'recipe/encoding.py', ROOT / 'recipe/common.py', ROOT / 'recipe/pipeline.py']}
    config = {'protocol': VERSION, 'source_sha256': file_hash(source),
              'matcher': args.matcher, 'timeout': args.timeout, 'limit': args.limit,
              'tokenizer': tokenizer_identity(args.tokenizer_dir), 'packages': packages, 'code': code}
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(f'Output already exists. Use --resume or a new directory: {out}')
    with Pipeline(out) as pipeline:
        manifest = out / 'manifest.json'
        if manifest.exists():
            if read_json(manifest)['config'] != config:
                raise ValueError('Source, code, dependencies or options changed; use a new output directory')
        else:
            if any(p.name != 'pipeline.lock' for p in out.iterdir()):
                raise ValueError('Nonempty output has no manifest; use a new directory')
            write_json(manifest, {'config': config, 'source_path': str(source)})
            for relative in code:
                target = out / 'code' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / relative).read_text(encoding='utf-8').encode('utf-8'))
        ledger = out / 'records.jsonl'
        done = recover_records(ledger)
        if (out / 'summary.json').exists():
            summary = read_json(out / 'summary.json')
            if summary['total'] != done or any(file_hash(out / name) != sha for name, sha in summary['files'].items()):
                raise ValueError('Completed outputs changed; inspect before continuing')
            print(f'Already complete: {done} rows; {out / "summary.json"}', flush=True)
            return
        matcher = AnswerMatcher(args.matcher, args.timeout)
        tokenizer = load_tokenizer(args.tokenizer_dir)
        try:
            matcher.start()  # Fail early if symbolic dependencies are missing.
            print(f'CPU cleaning; resume after {done} rows; no model/data downloads.', flush=True)
            total = 0
            for index, raw in enumerate(raw_rows(source)):
                if args.limit is not None and index >= args.limit:
                    break
                total = index + 1
                pipeline.check_stop()
                if index < done:
                    continue
                record = make_record(raw, index, matcher, tokenizer)
                append_jsonl(ledger, record)
                if total % 100 == 0 or total == done + 1:
                    print(f'Processed {total}; last={record["audit"]["status"]}', flush=True)
            if done > total:
                raise ValueError('Resume ledger is longer than the input')
            pipeline.check_stop()
            summary = export(out, total)
            print(json.dumps({'out': str(out), 'total': total, **summary['counts']}, ensure_ascii=False), flush=True)
        finally:
            matcher.close()


if __name__ == '__main__':
    main()
