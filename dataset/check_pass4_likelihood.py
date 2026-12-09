"""Read-only CPU audit of saved likelihoods for the exact pass@4 references."""
from pathlib import Path
import math

from dataset.score_pass4_references import PROTOCOL, reference_rows, verify_job
from recipe.common import digest, file_hash, iter_jsonl, now, read_json


def discover(roots, explicit=()):
    """Bounded discovery: each root itself and its immediate job directories."""
    jobs = {Path(p).resolve() for p in explicit}
    for root in roots:
        root = Path(root).resolve()
        if (root / 'setup/job.json').is_file():
            jobs.add(root)
        jobs.update(p.parent.parent for p in root.glob('*/setup/job.json'))
    return sorted(jobs)


def inspect_job(path, expected, model, check_stop=lambda: None):
    result = {'path': str(path), 'expected_questions': len(expected), 'scored_rows': None,
              'all_questions_scored': False}
    try:
        raw = read_json(path / 'setup/job.json')
        if raw.get('spec', {}).get('protocol') != PROTOCOL:
            return {**result, 'status': 'different_protocol',
                    'protocol': raw.get('spec', {}).get('protocol'),
                    'note': 'Not the cleaned pass@4 reference-solution likelihood job'}
        job = verify_job(path)
        spec = job['spec']
        result.update(job_identity=job['identity'], requested_rows=spec['selected_rows'],
                      original_request=spec['request'], report=str(path / 'report/report.html'))
        if spec['model'] != model or spec.get('adapter') is not None:
            return {**result, 'status': 'different_model'}
        # Compare content and identities, not directory names or report totals.
        full_references = list(reference_rows(path / 'setup'))
        actual = {r['question_id']: digest(r) for r in full_references}
        if actual != expected:
            return {**result, 'status': 'different_references',
                    'note': 'Question set or cleaned reference/prompt text differs'}
        limit = spec['request']['limit']
        selected = full_references if limit is None else full_references[:limit]
        if len(selected) != spec['selected_rows']:
            raise ValueError('Requested reference count mismatch')
        prepared = path / 'prepared.json'
        record_paths = sorted((path / 'records').glob('*.json'))
        if not prepared.exists():
            if record_paths:
                raise ValueError('Score records exist without a prepared index')
            return {**result, 'status': 'prepared_only', 'scored_rows': 0,
                    'note': 'Frozen setup exists; no committed scores found'}
        marker = read_json(prepared)
        if marker['job_identity'] != job['identity'] or marker['index_sha256'] != file_hash(path / 'index.jsonl'):
            raise ValueError('Prepared index identity/hash mismatch')
        index = list(iter_jsonl(path / 'index.jsonl'))
        if (len(index) != len(selected)
                or any((a['row_index'], a['question_id'], a['sample_id']) !=
                       (b['row_index'], b['question_id'], b['sample_id']) for a, b in zip(index, selected))):
            raise ValueError('Index refers to different reference solutions')
        by_row = {r['row_index']: r for r in index}
        if len(by_row) != len(index):
            raise ValueError('Duplicate row in likelihood index')
        seen, hashes = set(), {}
        for p in record_paths:
            check_stop()
            score = read_json(p)
            row = score['row_index']
            if row in seen or row not in by_row or p.name != f'row-{row:05d}.json':
                raise ValueError(f'Unexpected/duplicate likelihood record: {p.name}')
            if score['job_identity'] != job['identity'] or any(score.get(k) != v for k, v in by_row[row].items()):
                raise ValueError(f'Record/index identity mismatch: {p.name}')
            if (type(score['n_tokens']) is not int or score['n_tokens'] <= 0
                    or not math.isfinite(score['mean_logprob']) or score['mean_logprob'] > 0
                    or not math.isclose(score['normalized_likelihood'], math.exp(score['mean_logprob']), abs_tol=1e-12)):
                raise ValueError(f'Invalid likelihood metrics: {p.name}')
            if score['token_file'] != f'tokens/row-{row:05d}.npz':
                raise ValueError('Unexpected token file path')
            if file_hash(path / score['token_file']) != score['token_sha256']:
                raise ValueError(f'Missing/damaged token payload: {p.name}')
            seen.add(row)
            hashes[p.name] = file_hash(p)
        # A running scorer may have added atomic records while we inspected them.
        if record_paths != sorted((path / 'records').glob('*.json')):
            return {**result, 'status': 'changed_during_check', 'scored_rows': len(seen),
                    'note': 'New results arrived during the check; rerun the audit for a consistent count'}
        complete = path / 'complete.json'
        finalized = complete.exists()
        if finalized and read_json(complete) != {'job_identity': job['identity'], 'samples': len(selected), 'records': hashes}:
            raise ValueError('Completion marker does not match saved scores')
        if finalized and len(seen) != len(selected):
            raise ValueError('Finalized job is missing scores')
        all_scored = len(seen) == len(expected)
        if all_scored:
            status = 'complete' if finalized else 'all_scores_saved_report_not_finalized'
        elif len(seen) == len(selected):
            status = 'limited_subset_complete'
        else:
            status = 'partial' if seen else 'prepared_only'
        return {**result, 'status': status, 'scored_rows': len(seen),
                'missing_from_full_selection': len(expected) - len(seen),
                'all_questions_scored': all_scored, 'complete_marker_present': finalized,
                'verification': 'frozen reference text/model; index/record identity; token file SHA256. '
                                'Does not recompute model probabilities or decode NPZ arrays.'}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {**result, 'status': 'invalid_or_unreadable', 'error': f'{type(exc).__name__}: {exc}'}


def audit(run, roots, explicit=(), check_stop=lambda: None):
    run = Path(run).resolve()
    plan = read_json(run / 'setup/plan.json')
    if read_json(run / 'setup/complete.json') != {'plan_sha256': file_hash(run / 'setup/plan.json')}:
        raise ValueError('Source pass@4 plan changed')
    path = run / 'setup/selection/samples.jsonl'
    if file_hash(path) != plan['files']['selection/samples.jsonl']:
        raise ValueError('Source references changed')
    rows = list(iter_jsonl(path))
    expected = {r['question_id']: digest(r) for r in rows}
    if len(expected) != len(rows) or len(rows) != plan['questions']:
        raise ValueError('Duplicate/missing source references')
    jobs = []
    for candidate in discover(roots, explicit):
        check_stop()
        print(f'CHECK LIKELIHOOD {candidate}', flush=True)
        jobs.append(inspect_job(candidate, expected, plan['model'], check_stop))
    matching = [r for r in jobs if r['status'] in ('complete', 'all_scores_saved_report_not_finalized',
                                                 'limited_subset_complete', 'partial', 'prepared_only')]
    complete = [r['path'] for r in matching if r['all_questions_scored']]
    status = ('complete_found' if complete else 'matching_job_found_incomplete' if matching else
              'unconfirmed_check_errors' if any(r['status'] in ('invalid_or_unreadable', 'changed_during_check') for r in jobs)
              else 'not_found_in_searched_paths')
    return {'checked_at': now(), 'source_run': str(run), 'expected_questions': len(rows), 'model': plan['model'],
            'semantics': 'Base likelihood of cleaned reference solutions, not the four generated answers',
            'status': status, 'complete_jobs': complete, 'jobs': jobs,
            'search_roots': [str(Path(r).resolve()) for r in roots], 'explicit_dirs': [str(Path(r).resolve()) for r in explicit],
            'search_scope': 'Each root itself plus immediate child jobs at */setup/job.json; no filesystem-wide search',
            'note': 'Not found means no compatible result in the searched paths; it does not prove the job was never run.'}
