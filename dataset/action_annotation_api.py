"""Qianwen streaming pilot and durable file-Batch submission/poll/download."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import time
import uuid

from recipe.common import append_jsonl, file_hash, now, read_json, write_json
from dataset.action_annotation import collected, load_job, report, response_record

TERMINAL = {'completed', 'failed', 'expired', 'cancelled', 'canceled'}


def make_client(config):
    key = os.environ.get(config['api_key_env'], '').strip()
    if not key:
        raise RuntimeError(f'Set {config["api_key_env"]} in the VM environment; the checked-in key is intentionally empty')
    from openai import OpenAI
    # Batch creation is never automatically retried: a lost response may already have created a paid job.
    return OpenAI(api_key=key, base_url=config['base_url'], max_retries=0, timeout=config['timeout_seconds'])


def safe_error(exc, config):
    text = str(exc)
    key = os.environ.get(config['api_key_env'], '')
    if key: text = text.replace(key, '[REDACTED]')
    return {'type': type(exc).__name__, 'message': text, 'status_code': getattr(exc, 'status_code', None)}


def sleep_checked(seconds, check_stop):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        check_stop()
        time.sleep(min(1, max(0, end-time.monotonic())))


def pilot_one(job, request, client, config, check_stop, retries=3):
    cid = request['custom_id']
    target = job / 'raw' / f'{cid}.json'
    if target.exists(): return
    for attempt in range(retries):
        check_stop()
        attempt_dir = job / 'attempts' / cid / uuid.uuid4().hex
        attempt_dir.mkdir(parents=True)
        write_json(attempt_dir / 'started.json', {'at': now(), 'custom_id': cid})
        body = dict(request['body'])
        extra = {k: body.pop(k) for k in ('enable_thinking', 'thinking_budget') if k in body}
        text, reasoning, finish, usage, returned_model, response_id = [], [], None, None, None, None
        try:
            with client.chat.completions.create(**body, extra_body=extra, stream=True,
                                                stream_options={'include_usage': True}) as stream:
                with (attempt_dir / 'chunks.jsonl').open('a', encoding='utf-8', newline='\n') as log:
                    for chunk in stream:
                        check_stop()
                        data = chunk.model_dump(mode='json')
                        log.write(json.dumps(data, ensure_ascii=False) + '\n')
                        log.flush()
                        response_id = data.get('id') or response_id
                        returned_model = data.get('model') or returned_model
                        usage = data.get('usage') or usage
                        for choice in data.get('choices') or []:
                            if choice.get('index', 0) != 0: continue
                            delta = choice.get('delta') or {}
                            if delta.get('content'): text.append(delta['content'])
                            if delta.get('reasoning_content'): reasoning.append(delta['reasoning_content'])
                            finish = choice.get('finish_reason') or finish
            raw = {'custom_id': cid, 'saved_at': now(), 'attempt_directory': str(attempt_dir.relative_to(job)),
                   'response': {'status_code': 200, 'body': {'id': response_id, 'model': returned_model,
                       'choices': [{'index': 0, 'finish_reason': finish, 'message': {
                           'role': 'assistant', 'content': ''.join(text), 'reasoning_content': ''.join(reasoning)}}],
                       'usage': usage}}}
            write_json(target, raw)
            return
        except Exception as exc:
            error = safe_error(exc, config)
            write_json(attempt_dir / 'error.json', error)
            status = error['status_code']
            transient = status in (408, 409, 429) or (isinstance(status, int) and status >= 500) or type(exc).__name__ in ('APITimeoutError', 'APIConnectionError')
            if transient and attempt + 1 < retries:
                sleep_checked(min(30, 2**(attempt+1)), check_stop)
                continue
            write_json(target, {'custom_id': cid, 'saved_at': now(), 'error': error,
                                'response': {'status_code': status},
                                'attempt_directory': str(attempt_dir.relative_to(job))})
            if status in (401, 403, 404):
                raise RuntimeError(f'API access failed ({status}); see {attempt_dir / "error.json"}') from None
            return


def run_pilot(job, concurrency, retry_failed, check_stop, client=None):
    job = Path(job)
    plan = load_job(job)
    if plan['mode'] != 'pilot': raise ValueError('Use file Batch for the 5,000-row job')
    if not 1 <= concurrency <= 30: raise ValueError('concurrency must be 1..30')
    config = read_json(job / 'setup/config.json')
    client = client or make_client(config)
    rows, existing = collected(job, plan)
    if retry_failed:
        for cid, result in existing.items():
            if not result['resolved']:
                dest = job / 'attempts' / cid / ('previous-result-' + uuid.uuid4().hex + '.json')
                dest.parent.mkdir(parents=True, exist_ok=True)
                (job / 'raw' / f'{cid}.json').rename(dest)
    pending = []
    for part in plan['parts']:
        with (job / 'setup' / part['file']).open(encoding='utf-8') as f:
            for line in f:
                request = json.loads(line)
                if not (job / 'raw' / f'{request["custom_id"]}.json').exists(): pending.append(request)
    iterator = iter(pending)
    active = {}
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            def launch():
                check_stop()
                request = next(iterator, None)
                if request:
                    future = pool.submit(pilot_one, job, request, client, config, check_stop)
                    active[future] = request['custom_id']
            for _ in range(concurrency): launch()
            while active:
                check_stop()
                done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    cid = active.pop(future)
                    future.result()
                    print(f'PILOT saved {cid}', flush=True)
                    report(job)
                    launch()
    finally:
        report(job)


def state_path(job, part):
    return job / 'batch_state' / f'{part["name"]}.json'


def require_collected_terminal(job, part):
    path = state_path(job, part)
    state = read_json(path) if path.exists() else {}
    remote = state.get('remote', {})
    if remote.get('status') not in TERMINAL:
        raise ValueError('Collect terminal status for ALL original parts before preparing retries')
    for kind in ('output', 'error'):
        fid = remote.get(f'{kind}_file_id')
        info = state.get('downloads', {}).get(kind, {})
        path = job / 'downloads' / part['name'] / f'{kind}.jsonl'
        if fid and (info.get('file_id') != fid or not path.exists() or file_hash(path) != info.get('sha256')):
            raise ValueError('Resume batch to download all existing remote results before retrying inference')


def submit_part(job, part, plan, client, config, check_stop, retry_submission=False, adopt=None):
    path = state_path(job, part)
    state = read_json(path) if path.exists() else {'part': part['name']}
    name = f'actions-{plan["job_id"]}-{part["name"]}'
    if 'input_file_id' not in state:
        check_stop()
        with (job / 'setup' / part['file']).open('rb') as f:
            obj = client.files.create(file=f, purpose='batch')
        state['input_file_id'] = obj.id
        state['uploaded_at'] = now()
        write_json(path, state)
    if adopt:
        remote = client.batches.retrieve(adopt).model_dump(mode='json')
        if remote['input_file_id'] != state['input_file_id']:
            raise ValueError('Adopted batch refers to a different input file')
        if state.get('batch_id') and state['batch_id'] != adopt:
            raise ValueError('This part already belongs to another batch')
        state['batch_id'] = adopt
        state['status'] = remote['status']
        write_json(path, state)
    if state.get('batch_id'): return state
    if state.get('submission_intent'):
        check_stop()
        # Search on resume before making ANY new create request. Listing may be eventually consistent.
        matches = [b.model_dump(mode='json') for b in client.batches.list(limit=100,
                   extra_query={'input_file_ids': state['input_file_id']})
                   if b.input_file_id == state['input_file_id'] and (b.metadata or {}).get('ds_name') == name]
        if len(matches) == 1:
            state['batch_id'], state['status'] = matches[0]['id'], matches[0]['status']
            write_json(path, state)
            return state
        if matches or not retry_submission:
            raise RuntimeError(f'{part["name"]}: ambiguous previous submission ({len(matches)} matches). '
                               'Rerun later or use --adopt PART=BATCH_ID. Only after verifying no job exists, '
                               'use --retry-submission PART; no automatic duplicate paid submission.')
        append_jsonl(job / 'events.jsonl', {'at': now(), 'event': 'explicit_resubmit_after_empty_lookup', 'part': part['name']})
    check_stop()
    state['submission_intent'] = now()
    write_json(path, state)
    try:
        obj = client.batches.create(input_file_id=state['input_file_id'], endpoint=config['batch_endpoint'],
                                    completion_window=config['completion_window'], metadata={'ds_name': name})
    except Exception as exc:
        append_jsonl(job / 'events.jsonl', {'at': now(), 'part': part['name'], 'error': safe_error(exc, config)})
        raise RuntimeError(f'{part["name"]}: submission interrupted/rejected; intent saved, rerun to reconcile') from None
    state['batch_id'], state['status'] = obj.id, obj.status
    write_json(path, state)
    return state


def download_result(job, part, kind, fid, client, state):
    path = job / 'downloads' / part['name'] / f'{kind}.jsonl'
    info = state.setdefault('downloads', {}).get(kind)
    if info and info['file_id'] != fid:
        raise ValueError('Remote result file ID changed; refusing to overwrite saved evidence')
    if path.exists() and info:
        if file_hash(path) != info['sha256']: raise ValueError('Saved result file changed')
        return False
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.partial-' + uuid.uuid4().hex)
        with client.files.with_streaming_response.content(fid) as response:
            response.stream_to_file(temp)
        # Validate every line before marking the download complete; IDs checked by collected().
        with temp.open(encoding='utf-8') as f:
            for line in f:
                if line.strip(): json.loads(line)
        temp.replace(path)
    state['downloads'][kind] = {'file_id': fid, 'sha256': file_hash(path)}
    write_json(state_path(job, part), state)
    return True


def collect_existing(job, check_stop, wait_all=False, poll_seconds=60, confirm_unsubmitted=(), client=None, adopts=None):
    """Reconcile/download already submitted jobs only. Never upload files or create batches."""
    from contextlib import nullcontext
    from dataset.action_annotation_revalidate import existing_jobs, submission_issue
    from recipe.pipeline import Pipeline
    job = Path(job).resolve()
    if poll_seconds < 10:
        raise ValueError('Use a polling interval >=10 seconds')
    jobs = list(existing_jobs(job))
    def key(path, part):
        prefix = path.relative_to(job).as_posix() if path.is_relative_to(job) else str(path)
        return part['name'] if prefix == '.' else prefix + '/' + part['name']
    names = {key(path, part) for path, plan in jobs for part in plan['parts']}
    if not set(confirm_unsubmitted) <= names or not set(adopts or {}) <= names:
        raise ValueError('Unknown part; use repairs/round-01/part-0001, for example')
    pending = False
    for source, plan in jobs:
        if plan['mode'] != 'batch':
            continue
        config = read_json(source / 'setup/config.json')
        # The CLI owns the parent lock. A nested repair might also have been launched independently.
        with (nullcontext(None) if source == job else Pipeline(source)) as child:
            def stop():
                check_stop()
                if child: child.check_stop()
            for part in plan['parts']:
                stop()
                ident = key(source, part)
                adopt = (adopts or {}).get(ident)
                if not submission_issue(source, part) and not adopt:
                    continue
                client = client or make_client(config)
                path = state_path(source, part)
                state = read_json(path) if path.exists() else {}
                if adopt:
                    remote = client.batches.retrieve(adopt).model_dump(mode='json')
                    if not state.get('input_file_id') or remote.get('input_file_id') != state['input_file_id']:
                        raise ValueError('Adopted batch refers to a different input file')
                    if state.get('batch_id') and state['batch_id'] != adopt:
                        raise ValueError('This part already belongs to another batch')
                    state.update(batch_id=adopt, status=remote['status'])
                    state.pop('confirmed_unsubmitted', None)
                    write_json(path, state)
                if not state.get('batch_id'):
                    name = f'actions-{plan["job_id"]}-{part["name"]}'
                    matches = [b.model_dump(mode='json') for b in client.batches.list(
                        limit=100, extra_query={'input_file_ids': state['input_file_id']})
                        if b.input_file_id == state['input_file_id'] and (b.metadata or {}).get('ds_name') == name]
                    if len(matches) == 1:
                        state['batch_id'], state['status'] = matches[0]['id'], matches[0]['status']
                        write_json(path, state)
                    elif not matches and ident in confirm_unsubmitted:
                        state['confirmed_unsubmitted'] = {'at': now(), 'lookup_matches': 0,
                                                          'operator_confirmed': True}
                        write_json(path, state)
                        print(f'COLLECT {ident}: confirmed no existing batch; no replacement submitted.', flush=True)
                        continue
                    else:
                        raise RuntimeError(f'{ident}: earlier submission is ambiguous ({len(matches)} matches). '
                                           'No new job was submitted. If the platform confirms no batch exists, '
                                           f'repeat collect-existing with --confirm-unsubmitted {ident}. '
                                           'If a batch exists, retain its ID and reconcile/adopt that existing job.')
                while True:
                    stop()
                    remote = client.batches.retrieve(state['batch_id']).model_dump(mode='json')
                    if remote.get('input_file_id') != state['input_file_id']:
                        raise ValueError('Remote input file identity mismatch')
                    state.update(status=remote['status'], last_poll=now(), remote=remote)
                    write_json(path, state)
                    print(f'COLLECT {ident}: {state["batch_id"]} {state["status"]}', flush=True)
                    if remote['status'] in TERMINAL:
                        for kind in ('output', 'error'):
                            fid = remote.get(f'{kind}_file_id')
                            if fid: download_result(source, part, kind, fid, client, state)
                        break
                    if not wait_all:
                        pending = True
                        break
                    sleep_checked(poll_seconds, stop)
    print('COLLECT finished; no files uploaded and no new Batch jobs created.', flush=True)
    return not pending


def run_batch(job, check_stop, wait_all=False, poll_seconds=60, retry_submissions=(), adopts=None, client=None):
    job = Path(job)
    plan = load_job(job)
    if plan['mode'] != 'batch': raise ValueError('This is not a file Batch job')
    if plan.get('task') == 'revalidation':
        raise ValueError('This job reuses saved annotations. Use repair-descriptions, not batch; '
                         'the original annotation requests will never be resubmitted.')
    if poll_seconds < 10: raise ValueError('Use a polling interval >=10 seconds')
    names = {p['name'] for p in plan['parts']}
    if not set(retry_submissions) <= names or not set(adopts or {}) <= names:
        raise ValueError('Unknown part name')
    config = read_json(job / 'setup/config.json')
    client = client or make_client(config)
    for part in plan['parts']:
        check_stop()
        state = submit_part(job, part, plan, client, config, check_stop,
                            part['name'] in retry_submissions, (adopts or {}).get(part['name']))
        print(f'BATCH {part["name"]}: {state["batch_id"]} {state["status"]}', flush=True)
    while True:
        terminal = 0
        changed = not (job / 'report/summary.json').exists()
        for part in plan['parts']:
            check_stop()
            path = state_path(job, part)
            state = read_json(path)
            remote = client.batches.retrieve(state['batch_id']).model_dump(mode='json')
            if remote.get('input_file_id') != state['input_file_id']:
                raise ValueError('Remote input file identity mismatch')
            changed |= state.get('status') != remote['status'] and remote['status'] in TERMINAL
            state['status'] = remote['status']
            state['last_poll'] = now()
            state['remote'] = remote
            write_json(path, state)
            append_jsonl(job / 'events.jsonl', {'at': now(), 'part': part['name'], 'remote': remote})
            print(f'BATCH {part["name"]}: {remote["status"]}; {remote.get("request_counts")}', flush=True)
            if remote['status'] in TERMINAL:
                terminal += 1
                for kind in ('output', 'error'):
                    fid = remote.get(f'{kind}_file_id')
                    if fid: changed |= download_result(job, part, kind, fid, client, state)
        if changed: report(job)
        if terminal == len(plan['parts']) or not wait_all:
            if terminal == len(plan['parts']):
                print('All remote jobs are terminal. Inspect report/needs_review.jsonl before treating the dataset as complete.', flush=True)
            return terminal == len(plan['parts'])
        sleep_checked(poll_seconds, check_stop)
