"""Frozen, aligned structure/question inputs and resumable normalized sample vectors."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

import numpy as np

from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'actions15-sample-views-v1'
MODEL = 'Qwen/Qwen3-Embedding-4B'
DIMENSION = 2560
VIEWS = ('structure', 'context')
CODE = ('dataset/__init__.py', 'dataset/embed_sample_views.py', 'dataset/sample_embeddings.py',
        'recipe/__init__.py', 'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py')
TEXT_FORMAT = 'Step {step_id} | Action: {action} | Description: {desc}'


def checked_files(folder, files):
    for name, sha in files.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Frozen file changed: {name}')


def verify_setup(out):
    plan = read_json(out / 'setup/plan.json')
    if plan['identity'] != digest(plan['spec']) or plan['spec']['protocol'] != PROTOCOL:
        raise ValueError('Sample embedding plan changed')
    checked_files(out / 'setup', plan['spec']['files'])
    return plan


def structure_text(steps, qid):
    if not isinstance(steps, list) or not steps:
        raise ValueError(f'{qid}: expected a nonempty ordered annotation list')
    lines = []
    for position, step in enumerate(steps, 1):
        if (not isinstance(step, dict) or set(step) != {'step_id', 'action', 'desc'}
                or type(step['step_id']) is not int or step['step_id'] != position):
            raise ValueError(f'{qid}: invalid or unordered step at position {position}')
        for key in ('action', 'desc'):
            value = step[key]
            if not isinstance(value, str) or not value.strip() or '\n' in value or '\r' in value:
                raise ValueError(f'{qid}: {key} must be nonempty and fit on a single line')
        lines.append(TEXT_FORMAT.format(**step))
    return '\n'.join(lines)


def read_inputs(annotations, source_run, expected, check_stop):
    manifest_path = source_run / 'exports/manifest.json'
    valid_path = source_run / 'exports/valid_annotations.jsonl'
    hashes = {'annotations': file_hash(annotations), 'source_manifest': file_hash(manifest_path),
              'source_valid': file_hash(valid_path)}
    manifest = read_json(manifest_path)
    if (manifest.get('complete') is not True or manifest.get('pending_total') != 0 or manifest.get('invalid_total') != 0
            or manifest.get('questions') != expected or manifest.get('valid_total') != expected):
        raise ValueError(f'Use a completed source run with all {expected} questions valid')
    if manifest.get('files', {}).get('valid_annotations.jsonl') != hashes['source_valid']:
        raise ValueError('Source valid file differs from its export manifest')
    questions = {}
    for row in iter_jsonl(valid_path):
        check_stop()
        qid = row.get('question_id')
        if not isinstance(qid, str) or not qid.strip() or qid in questions:
            raise ValueError(f'Missing/duplicate source question_id: {qid}')
        question = row.get('question')
        if (row.get('status') != 'ok' or row.get('unresolved_reason') is not None
                or not isinstance(question, str) or not question.strip()):
            raise ValueError(f'{qid}: missing original question or source annotation is not valid')
        steps = row.get('steps')
        structure_text(steps, qid)
        questions[qid] = {'question': question, 'row_index': row.get('row_index'), 'steps': steps}
    rows, seen = [], set()
    for record in iter_jsonl(annotations):
        check_stop()
        if not isinstance(record, dict) or set(record) != {'question_id', 'annotation'}:
            raise ValueError('Use the compact question_id/annotation JSONL from export_action_annotations.py')
        qid = record['question_id']
        if not isinstance(qid, str) or qid not in questions or qid in seen:
            raise ValueError(f'Duplicate/unmatched annotation question_id: {qid}')
        steps = record['annotation']
        text = structure_text(steps, qid)
        source = questions[qid]
        if steps != source['steps']:
            raise ValueError(f'{qid}: compact annotation differs from the final valid annotation')
        rows.append({'matrix_row': len(rows), 'question_id': qid, 'row_index': source['row_index'],
                     'annotation': steps, 'step_count': len(steps),
                     'structure_text': text, 'context_text': source['question']})
        seen.add(qid)
    if len(rows) != expected or seen != set(questions):
        raise ValueError(f'Expected exactly {expected} matching, unique questions in both inputs; got {len(rows)}')
    if hashes != {'annotations': file_hash(annotations), 'source_manifest': file_hash(manifest_path),
                  'source_valid': file_hash(valid_path)}:
        raise ValueError('Source changed during input preparation; wait for its writer to stop')
    return rows, hashes, manifest


def model_reference(request):
    prior = request.get('embedding_run')
    if not prior:
        return {'model': MODEL, 'revision': request.get('revision') or 'main', 'origin': 'requested'}, None
    path = Path(prior) / 'embedding/job.json'
    old = read_json(path)
    spec = old['spec']
    if (old.get('identity') != digest(spec) or spec.get('model') != MODEL
            or not re.fullmatch('[0-9a-f]{40}', str(spec.get('revision', '')))
            or spec.get('pooling') != 'last nonpadding token' or spec.get('dtype') != 'bfloat16'
            or spec.get('attention') != 'sdpa'):
        raise ValueError('Prior embedding job must be the Qwen3-Embedding-4B BF16/SDPA last-token configuration')
    return {'model': MODEL, 'revision': spec['revision'], 'origin': 'prior_action_embedding_job',
            'prior_job_path': str(path), 'prior_job_sha256': file_hash(path), 'prior_job_identity': old['identity']}, old


def prepare(out, annotations, source_run, request, check_stop=lambda: None):
    out, annotations, source_run = Path(out).resolve(), Path(annotations).resolve(), Path(source_run).resolve()
    if out == source_run or out.is_relative_to(source_run) or annotations.is_relative_to(out) or source_run.is_relative_to(out):
        raise ValueError('Use an independent output directory, separate from the source run and annotations')
    if min(request[k] for k in ('expected_questions', 'batch_size', 'max_tokens', 'max_batch_tokens')) <= 0:
        raise ValueError('Question count, batch size and token limits must be positive')
    if request.get('embedding_run') and request.get('revision'):
        raise ValueError('Choose either --embedding-run or --revision')
    if (out / 'setup').exists():
        plan = verify_setup(out)
        if plan['spec']['request'] != request:
            raise ValueError('Resume settings changed; use the original command or a new --out')
        return plan
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.prepare-views-') for p in out.iterdir()):
        raise ValueError('Output contains files without a valid setup; use a separate output directory')
    rows, hashes, source_manifest = read_inputs(annotations, source_run, request['expected_questions'], check_stop)
    reference, old_job = model_reference(request)
    with tempfile.TemporaryDirectory(prefix='.prepare-views-', dir=out) as temp:
        stage = Path(temp) / 'setup'
        stage.mkdir()
        write_jsonl(stage / 'inputs.jsonl', rows)
        write_jsonl(stage / 'inspection.jsonl', rows[:3])
        write_json(stage / 'source_export_manifest.json', source_manifest)
        if old_job is not None:
            write_json(stage / 'prior_embedding_job.json', old_job)
        for name in CODE:
            target = stage / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        spec = {'protocol': PROTOCOL, 'request': request, 'model_reference': reference,
                'questions': len(rows), 'source_sha256': hashes,
                'structure_format': TEXT_FORMAT+'; one line per step, joined with LF; no trailing LF',
                'context_format': 'Original question field verbatim; no response, annotation, instruction, or chat template',
                'row_order': 'Compact annotation file order; original questions joined by question_id',
                'normalization': 'Each complete sample/view encoded once, last-token pooling, then independent L2',
                'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        plan = {'identity': digest(spec), 'created_at': now(), 'spec': spec}
        write_json(stage / 'plan.json', plan)
        stage.rename(out / 'setup')
    print(f'PREPARED {len(rows)} questions; 2 views; model={reference["model"]}; revision={reference["revision"]}', flush=True)
    return plan


def save_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('wb') as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def validate_job(job, plan):
    if job['identity'] != digest(job['spec']) or job['spec']['plan_identity'] != plan['identity']:
        raise ValueError('Embedding job changed or belongs to different inputs')


def validate_vectors(values, count, dimension):
    if (values.shape != (count, dimension) or values.dtype != np.float32 or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values.astype(np.float64), axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError('Invalid embedding shape, dtype or unit norm')


def load_chunks(out, job, view):
    if view not in VIEWS:
        raise ValueError('Unknown embedding view')
    spec, found = job['spec'], {}
    expected = {i: min(i+spec['batch_size'], spec['questions']) for i in range(0, spec['questions'], spec['batch_size'])}
    for marker in sorted((out / 'embedding' / view / 'chunks').glob('*.json')):
        record = read_json(marker)
        start = record['start']
        if (start not in expected or start in found or record['stop'] != expected[start]
                or record['view'] != view or record['job_identity'] != job['identity']
                or marker.name != f'batch-{start:06d}.json'):
            raise ValueError('Unexpected or mismatched embedding chunk')
        payload = marker.with_suffix('.npy')
        if file_hash(payload) != record['sha256']:
            raise ValueError(f'Embedding chunk damaged: {payload}')
        values = np.load(payload, allow_pickle=False)
        validate_vectors(values, record['stop']-start, spec['dimension'])
        found[start] = values
    return found


def tokenized_inputs(out, job, rows, tokenizer, context_limit, check_stop=lambda: None):
    cap = min(job['spec']['max_tokens'], context_limit)
    path = out / 'embedding/tokenization.json'
    if path.exists():
        token_plan = read_json(path)
        if token_plan['job_identity'] != job['identity'] or token_plan['cap'] != cap:
            raise ValueError('Tokenized input settings changed')
        checked_files(out / 'embedding', token_plan['files'])
        result = {view: list(iter_jsonl(out / 'embedding' / f'{view}_tokens.jsonl')) for view in VIEWS}
    else:
        result, errors = {}, []
        for view in VIEWS:
            result[view] = []
            for index, row in enumerate(rows):
                check_stop()
                ids = tokenizer(row[f'{view}_text'], truncation=False, add_special_tokens=True)['input_ids']
                if not ids or len(ids) > cap:
                    errors.append({'view': view, 'matrix_row': index, 'question_id': row['question_id'],
                                   'tokens': len(ids), 'limit': cap})
                result[view].append({'matrix_row': index, 'question_id': row['question_id'], 'input_ids': ids})
                if (index+1) % 500 == 0 or index+1 == len(rows):
                    print(f'TOKENIZE {view} {index+1}/{len(rows)}', flush=True)
        if errors:
            write_jsonl(out / 'embedding/length_errors.jsonl', errors)
            raise ValueError(f'{len(errors)} empty/overlong inputs; no text truncated. See embedding/length_errors.jsonl')
        for view in VIEWS:
            write_jsonl(out / 'embedding' / f'{view}_tokens.jsonl', result[view])
        write_json(path, {'job_identity': job['identity'], 'cap': cap, 'add_special_tokens': True,
                         'truncation': False, 'files': {f'{view}_tokens.jsonl': file_hash(out / 'embedding' / f'{view}_tokens.jsonl')
                                                       for view in VIEWS}})
    for view, tokens in result.items():
        if len(tokens) != len(rows):
            raise ValueError('Tokenized question count changed')
        for index, (row, token) in enumerate(zip(rows, tokens)):
            ids = token['input_ids']
            if (token['matrix_row'] != index or token['question_id'] != row['question_id']
                    or not ids or len(ids) > cap or any(type(i) is not int or i < 0 for i in ids)):
                raise ValueError('Invalid or misaligned tokenized input')
    return result


def padded_batches(records, budget):
    """Bound padded tokens per forward; a single complete long input is never split."""
    batch, longest = [], 0
    for row in records:
        length = len(row['input_ids'])
        if batch and max(longest, length)*(len(batch)+1) > budget:
            yield batch
            batch, longest = [], 0
        batch.append(row)
        longest = max(longest, length)
    if batch:
        yield batch


def embed_batches(out, job, view, tokens, encode, check_stop=lambda: None):
    spec = job['spec']
    if len(tokens) != spec['questions'] or [r['matrix_row'] for r in tokens] != list(range(spec['questions'])):
        raise ValueError('Embedding token rows do not match the frozen sample order')
    done = load_chunks(out, job, view)
    print(f'EMBED {view}: resumed {sum(len(v) for v in done.values())}/{len(tokens)} samples', flush=True)
    for start in range(0, len(tokens), spec['batch_size']):
        check_stop()
        if start in done:
            continue
        stop = min(start+spec['batch_size'], len(tokens))
        parts = []
        for batch in padded_batches(tokens[start:stop], spec['max_batch_tokens']):
            check_stop()
            values = np.asarray(encode(batch), dtype=np.float64)
            if values.shape != (len(batch), spec['dimension']) or not np.isfinite(values).all():
                raise ValueError('Invalid encoder output shape or nonfinite vector')
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if np.any(norms < 1e-12):
                raise ValueError('Zero/near-zero vector cannot be L2 normalized')
            parts.append((values/norms).astype(np.float32))
        vectors = np.concatenate(parts)
        validate_vectors(vectors, stop-start, spec['dimension'])
        payload = out / 'embedding' / view / 'chunks' / f'batch-{start:06d}.npy'
        save_array(payload, vectors)
        write_json(payload.with_suffix('.json'), {'job_identity': job['identity'], 'view': view, 'start': start,
                   'stop': stop, 'sha256': file_hash(payload)})
        done[start] = vectors
        print(f'EMBED {view} {sum(len(v) for v in done.values())}/{len(tokens)} samples', flush=True)
    return np.concatenate([done[i] for i in sorted(done)])


def check_complete(out, plan, job):
    path = out / 'complete.json'
    if not path.exists():
        return False
    marker = read_json(path)
    if marker['plan_identity'] != plan['identity'] or marker['job_identity'] != job['identity']:
        raise ValueError('Completed embeddings belong to another job')
    checked_files(out, marker['files'])
    for view in VIEWS:
        values = np.load(out / f'{view}_embeddings.npy', allow_pickle=False, mmap_mode='r')
        validate_vectors(values, plan['spec']['questions'], job['spec']['dimension'])
    return True


def finalize(out, plan, job):
    validate_job(job, plan)
    if check_complete(out, plan, job):
        print(f'ALREADY COMPLETE: {out}', flush=True)
        return read_json(out / 'summary.json')
    rows = list(iter_jsonl(out / 'setup/inputs.jsonl'))
    token_plan = read_json(out / 'embedding/tokenization.json')
    tokens = tokenized_inputs(out, job, rows, None, token_plan['cap'])
    statistics = {}
    for view in VIEWS:
        chunks = load_chunks(out, job, view)
        if sum(len(v) for v in chunks.values()) != plan['spec']['questions']:
            raise ValueError(f'{view} embeddings are incomplete; resume --stage all first')
        values = np.concatenate([chunks[i] for i in sorted(chunks)])
        validate_vectors(values, len(rows), job['spec']['dimension'])
        save_array(out / f'{view}_embeddings.npy', values)
        norms = np.linalg.norm(values.astype(np.float64), axis=1)
        lengths = np.array([len(r['input_ids']) for r in tokens[view]])
        statistics[view] = {'shape': list(values.shape), 'dtype': str(values.dtype),
                            'norm_min': float(norms.min()), 'norm_max': float(norms.max()),
                            'tokens_min': int(lengths.min()), 'tokens_mean': float(lengths.mean()),
                            'tokens_p95': float(np.quantile(lengths, .95)), 'tokens_max': int(lengths.max())}
    index = [{**{k: row[k] for k in ('matrix_row', 'question_id', 'row_index', 'step_count')},
              'structure_tokens': len(tokens['structure'][i]['input_ids']),
              'context_tokens': len(tokens['context'][i]['input_ids'])} for i, row in enumerate(rows)]
    write_jsonl(out / 'sample_index.jsonl', index)
    summary = {'created_at': now(), 'questions': len(rows), 'embedding_dimension': job['spec']['dimension'],
               'model': job['spec']['model'], 'revision': job['spec']['revision'], 'views': statistics,
               'pooling': job['spec']['pooling'], 'normalization': job['spec']['normalization'],
               'structure_format': plan['spec']['structure_format'], 'context_format': plan['spec']['context_format'],
               'index': 'sample_index.jsonl', 'texts': 'setup/inputs.jsonl', 'plan_identity': plan['identity'],
               'job_identity': job['identity'], 'versions': job['spec']['versions']}
    write_json(out / 'summary.json', summary)
    files = ['structure_embeddings.npy', 'context_embeddings.npy', 'sample_index.jsonl', 'summary.json',
             'embedding/tokenization.json', 'embedding/structure_tokens.jsonl', 'embedding/context_tokens.jsonl']
    write_json(out / 'complete.json', {'plan_identity': plan['identity'], 'job_identity': job['identity'],
               'questions': len(rows), 'files': {name: file_hash(out / name) for name in files}})
    print(f'COMPLETE {len(rows)} questions; structure/context shape=({len(rows)}, {job["spec"]["dimension"]}); {out}', flush=True)
    return summary
