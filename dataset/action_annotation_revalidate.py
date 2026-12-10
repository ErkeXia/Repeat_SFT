"""Offline, immutable revalidation of saved annotations; never request new annotations."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from recipe.common import digest, file_hash, iter_jsonl, now, read_json, write_json, write_jsonl
from dataset.action_annotation_validation import RELAXED, validation_rules


def existing_jobs(job):
    """The original job plus its explicitly registered retries and repair rounds."""
    from dataset.action_annotation import load_job
    root = Path(job).resolve()
    queue, seen = [root], set()
    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        plan = load_job(current)
        yield current, plan
        retries = current / 'report/retry_sources.json'
        if retries.exists():
            queue.extend(Path(p).resolve() for p in read_json(retries))
        queue.extend(p.parent.parent for p in sorted((current / 'repairs').glob('round-*/setup/manifest.json')))


def submission_issue(job, part):
    """None for an unsubmitted or fully collected part; otherwise retain the ambiguity."""
    from dataset.action_annotation_api import require_collected_terminal, state_path
    path = state_path(job, part)
    state = read_json(path) if path.exists() else {}
    if state.get('confirmed_unsubmitted') and not state.get('batch_id'):
        return None
    if not state.get('batch_id') and not state.get('submission_intent'):
        return None
    try:
        require_collected_terminal(job, part)
        return None
    except ValueError as exc:
        return {'job': str(job), 'part': part['name'], 'batch_id': state.get('batch_id'),
                'input_file_id': state.get('input_file_id'), 'reason': str(exc)}


def revalidate(job, out, check_stop=lambda: None):
    """Snapshot selected saved raw results and compare rules without touching source reports."""
    from dataset.action_annotation import ROOT, load_job, response_record, results_with_retries
    from dataset.action_annotation_api import require_collected_terminal
    from dataset.action_annotation_repair import overlay_repairs
    job, out = Path(job).resolve(), Path(out).resolve()
    if job == out or job.is_relative_to(out) or out.is_relative_to(job):
        raise ValueError('Use a separate sibling --out; source evidence must stay intact')
    plan = load_job(job)
    if plan['mode'] != 'batch' or plan.get('task') == 'description_repair':
        raise ValueError('Revalidate the original file-Batch annotation job, not an individual repair round')
    request = {'source_job': str(job), 'source_job_id': plan['job_id'], 'annotation_schema': RELAXED}
    if (out / 'setup/manifest.json').exists():
        existing = load_job(out)
        if existing.get('task') != 'revalidation' or existing['request'] != request:
            raise ValueError('Existing output has different inputs; choose a new --out')
        print('Reusing the frozen revalidation snapshot; later source results require a new --out.', flush=True)
        return existing
    if (out / 'setup').exists():
        raise ValueError('Incomplete setup exists; retain it and choose a new --out')
    for part in plan['parts']:
        require_collected_terminal(job, part)
    rows, initial, selected, _ = results_with_retries(job, plan)
    selected, histories = overlay_repairs(job, plan, rows, selected)
    unsettled = [issue for source, other in existing_jobs(job)
                 for part in other['parts'] if (issue := submission_issue(source, part))]

    # Read each provider file only once. Keep the returned JSON content and API metadata unchanged.
    wanted = defaultdict(set)
    for cid, result in selected.items():
        raw_path = Path(result['raw_file'])
        wanted[raw_path if raw_path.is_absolute() else job / raw_path].add(cid)
    imported, provenance = {}, {}
    for path, ids in wanted.items():
        check_stop()
        before = file_hash(path)
        records = [read_json(path)] if path.suffix == '.json' else iter_jsonl(path)
        for record in records:
            cid = record.get('custom_id')
            if cid not in ids:
                continue
            if cid in imported:
                raise ValueError(f'Duplicate selected provider result: {cid}')
            imported[cid] = record
            provenance[cid] = {'raw_file': str(path), 'file_sha256': before,
                               'record_sha256': digest(record)}
        if file_hash(path) != before:
            raise ValueError(f'Source changed while being read: {path}; stop the source writer and retry')
    if set(imported) != set(selected):
        raise ValueError('Some selected annotations cannot be found in their saved provider files')

    counters, comparison = Counter(), []
    for row in rows:
        check_stop()
        cid = row['custom_id']
        old = selected.get(cid)
        if old:
            new = response_record(imported[cid], plan['labels'], row['response'], RELAXED)
            if new['content'] != old['content']:
                raise ValueError(f'Selected annotation differs from saved evidence: {cid}')
            counters['old_invalid'] += not old['automated_valid']
            counters['new_invalid'] += not new['automated_valid']
            counters['became_valid'] += not old['automated_valid'] and new['automated_valid']
            counters['became_invalid'] += old['automated_valid'] and not new['automated_valid']
            counters['repair_eligible'] += new['description_repair_eligible']
        else:
            new = None
        comparison.append({'custom_id': cid, 'question_id': row['question_id'], 'row_index': row['row_index'],
                           'old_valid': old['automated_valid'] if old else None,
                           'new_valid': new['automated_valid'] if new else None,
                           'old_errors': old['validation_errors'] if old else ['No returned result'],
                           'new_errors': new['validation_errors'] if new else ['No returned result'],
                           'source': provenance.get(cid), 'source_repair_history': histories.get(cid, [])})
    summary = {k: counters[k] for k in ('old_invalid', 'new_invalid', 'became_valid', 'became_invalid', 'repair_eligible')}
    summary.update(source_job=str(job), source_job_id=plan['job_id'],
                   old_schema=plan.get('annotation_schema', 'legacy-v1'), new_schema=RELAXED,
                   received=len(selected), missing=len(rows)-len(selected),
                   original_first_pass_received=len(initial),
                   original_first_pass_invalid=sum(not r['automated_valid'] for r in initial.values()),
                   already_saved_repair_questions=sum(any(h['accepted'] for h in hs) for hs in histories.values()),
                   unsettled_source_repairs=unsettled,
                   scope='Same selected saved text under old/new rules, before any new description repair.')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.revalidate-', dir=out) as temp:
        stage = Path(temp)
        for name in ('samples.jsonl', 'config.json', 'system_prompt.txt', 'user_prompt.txt'):
            shutil.copyfile(job / 'setup' / name, stage / name)
        if (job / 'setup/gold.jsonl').exists():
            shutil.copyfile(job / 'setup/gold.jsonl', stage / 'gold.jsonl')
        write_json(stage / 'source_manifest.json', plan)
        write_json(stage / 'validation_rules.json', validation_rules(RELAXED))
        write_jsonl(stage / 'imported_results.jsonl', (imported[r['custom_id']] for r in rows if r['custom_id'] in imported))
        write_jsonl(stage / 'revalidation_comparison.jsonl', comparison)
        for rel in ('dataset/annotate_actions.py', 'dataset/action_annotation.py', 'dataset/action_annotation_api.py',
                    'dataset/action_annotation_validation.py', 'dataset/action_annotation_repair.py',
                    'dataset/action_annotation_revalidate.py', 'recipe/common.py', 'recipe/paths.py', 'recipe/pipeline.py'):
            target = stage / 'code' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        result = {'protocol': 'qwen-actions15-v1', 'created_at': now(), 'job_id': uuid.uuid4().hex,
                  'task': 'revalidation', 'mode': 'batch', 'parts': [], 'questions': len(rows),
                  'request': request, 'source_path': str(job / 'setup/samples.jsonl'),
                  'labels': plan['labels'], 'annotation_schema': RELAXED,
                  'description_repair_max_rounds': read_json(stage / 'config.json').get('description_repair_max_rounds', 2),
                  'fewshot_overlap': plan.get('fewshot_overlap', 0), 'git_commit': git.stdout.strip() or None,
                  'revalidation': summary,
                  'files': {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob('*') if p.is_file()}}
        check_stop()
        write_json(stage / 'manifest.json', result)
        stage.rename(out / 'setup')
    print(f'REVALIDATED {len(selected)}/{len(rows)} saved annotations: '
          f'old_invalid={summary["old_invalid"]}; new_invalid={summary["new_invalid"]}; '
          f'description_repair_eligible={summary["repair_eligible"]}; no API requests made.', flush=True)
    if unsettled:
        print('Earlier submissions are unresolved. The report is available, but new paid repairs are blocked; '
              'collect-existing on the source, then revalidate into a new output directory.', flush=True)
    return result
