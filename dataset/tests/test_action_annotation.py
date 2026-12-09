"""Offline regression tests. Mock API only: never upload data or consume API credits."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from dataset import action_annotation as a
from dataset import action_annotation_api as api
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl


class Object(SimpleNamespace):
    def model_dump(self, **_): return vars(self)


class BatchClient:
    def __init__(self, fail_after_create=False, request_to_raw=None):
        self.uploads, self.creates, self.downloads = 0, 0, 0
        self.jobs, self.inputs = {}, {}
        self.fail_after_create = fail_after_create
        self.request_to_raw = request_to_raw or (lambda r: raw(r['custom_id']))
        self.files = SimpleNamespace(create=self.upload,
                                     with_streaming_response=SimpleNamespace(content=self.content))
        self.batches = SimpleNamespace(create=self.create, retrieve=lambda ident: self.jobs[ident],
                                       list=lambda **_: list(self.jobs.values()))

    def upload(self, file, purpose):
        assert purpose == 'batch'
        self.uploads += 1
        ident = f'file-{self.uploads}'
        self.inputs[ident] = file.read().decode('utf-8')
        return Object(id=ident)

    def create(self, **kw):
        self.creates += 1
        ident = f'batch-{self.creates}'
        obj = Object(id=ident, status='completed', input_file_id=kw['input_file_id'], metadata=kw['metadata'],
                     output_file_id=f'output-{self.creates}', error_file_id=None,
                     request_counts={'total': len(self.inputs[kw['input_file_id']].splitlines())})
        self.jobs[ident] = obj
        if self.fail_after_create:
            self.fail_after_create = False
            raise TimeoutError('Create response lost AFTER remote accepted it')
        return obj

    def content(self, ident):
        client = self
        job = self.jobs['batch-' + ident.split('-')[-1]]
        class Download:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def stream_to_file(self, path):
                client.downloads += 1
                rows = [json.loads(line) for line in client.inputs[job.input_file_id].splitlines()]
                # Reverse ordering tests custom_id joins rather than positional matching.
                write_jsonl(path, [client.request_to_raw(r) for r in reversed(rows)])
        return Download()


LABELS = a.labels_from_prompt((a.PROMPTS / 'system_prompt.txt').read_text(encoding='utf-8-sig'))
QUOTES = ['First establish the governing relations.', 'Next explore the available alternatives.',
          'Finally verify the proposed result.']


def annotation():
    return {'status': 'ok', 'unresolved_reason': None,
            'segments': [{'step_id': i+1, 'start_quote': q} for i, q in enumerate(QUOTES)], 'steps': [
        {'step_id': i+1, 'action': LABELS[i],
         'desc': 'Evaluate the available relations and identify a useful structural transition for the subsequent derivation.'}
        for i in range(3)]}


def raw(cid, text=None, finish='stop'):
    return {'custom_id': cid, 'response': {'status_code': 200, 'body': {
        'model': 'qwen3.7-plus', 'usage': {'prompt_tokens': 100, 'completion_tokens': 40, 'total_tokens': 140},
        'choices': [{'finish_reason': finish, 'message': {'content': text or json.dumps(annotation()),
                                                        'reasoning_content': 'provider thinking output'}}]}}}


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.jsonl'
        self.rows = [{'question_id': f'q-{i}', 'sample_id': f's-{i}', 'row_index': i,
                      'question': f'Question {i}', 'response': '<think>'+' '.join(QUOTES)+'</think> Final Answer',
                      'steps': annotation()['steps']} for i in range(12)]
        self.rows[0]['row_index'] = 20144
        write_jsonl(self.source, self.rows)
        self.config = read_json(a.CONFIG)
        self.config['batch_max_requests'] = 3
        self.config_path = self.root / 'config.json'
        write_json(self.config_path, self.config)

    def prepare(self, name='job', mode='batch', source=None, **kw):
        out = self.root / name
        plan = a.prepare(out, source or self.source, mode, count=5, expected=12,
                         config_path=self.config_path, **kw)
        return out, plan

    def test_prompt_copied_unchanged_and_pilot_excludes_fewshot(self):
        job, plan = self.prepare(mode='pilot')
        other, _ = self.prepare(name='same-selection', mode='pilot')
        rows = list(iter_jsonl(job / 'setup/samples.jsonl'))
        self.assertEqual(rows, list(iter_jsonl(other / 'setup/samples.jsonl')))
        self.assertEqual(len(rows), 5)
        self.assertFalse(any(r['fewshot_overlap'] for r in rows))
        self.assertEqual(file_hash(a.PROMPTS / 'system_prompt.txt'), file_hash(job / 'setup/system_prompt.txt'))
        requests = [r for p in plan['parts'] for r in iter_jsonl(job / 'setup' / p['file'])]
        for req, row in zip(requests, rows):
            self.assertEqual(req['body']['messages'][1]['content'],
                             (a.PROMPTS / 'user_prompt.txt').read_text(encoding='utf-8').format(**row))
            self.assertNotIn('steps', req['body'])
            self.assertTrue(req['body']['enable_thinking'])
            self.assertNotIn('extra_body', req['body'])
            self.assertNotIn('stream', req['body'])

    def test_frozen_setup_resume_and_tampering(self):
        job, plan = self.prepare()
        self.assertEqual(plan['job_id'], self.prepare()[1]['job_id'])
        with (job / 'setup/user_prompt.txt').open('a') as f: f.write('changed')
        with self.assertRaisesRegex(ValueError, 'Frozen file'): a.load_job(job)

    def test_split_byte_limits_include_utf8(self):
        self.config['batch_max_requests'] = 500
        self.config['batch_max_bytes'] = 85000
        write_json(self.config_path, self.config)
        job, plan = self.prepare()
        for p in plan['parts']:
            path = job / 'setup' / p['file']
            self.assertLessEqual(path.stat().st_size, 85000)
            self.assertEqual(p['bytes'], path.stat().st_size)
        self.assertEqual(sum(p['count'] for p in plan['parts']), 12)

    def test_validation_no_fence_repair_unknown_labels_and_truncation(self):
        text = json.dumps(annotation())
        obj, errors, warnings = a.validate_content(text, LABELS, schema=a.SEGMENTS)
        self.assertFalse(errors)
        self.assertTrue(a.validate_content('```json\n'+text+'\n```', LABELS, schema=a.SEGMENTS)[1])
        bad = annotation(); bad['steps'][0]['action'] = 'invented'
        self.assertTrue(a.validate_content(json.dumps(bad), LABELS, schema=a.SEGMENTS)[1])
        bad = annotation(); bad['steps'][0]['desc'] += ' triangle 42'
        self.assertTrue(a.validate_content(json.dumps(bad), LABELS, schema=a.SEGMENTS)[1])
        self.assertFalse(a.response_record(raw('x', finish='length'), LABELS, schema=a.SEGMENTS)['resolved'])
        self.assertTrue(a.validate_content('{"status":"ok","status":"unresolved"}', LABELS)[1])

    def test_sequence_alignment_handles_different_step_counts(self):
        r = a.sequence_metrics(['a', 'b', 'c'], ['a', 'c'])
        self.assertEqual(r['edit_distance'], 1)
        self.assertAlmostEqual(r['normalized_similarity'], 2/3)
        self.assertIn(('b', '<missing>'), r['aligned_pairs'])

    def test_batch_upload_download_and_restart_without_resubmitting(self):
        job, plan = self.prepare()
        client = BatchClient()
        api.run_batch(job, lambda: None, client=client)
        before = (client.uploads, client.creates, client.downloads)
        api.run_batch(job, lambda: None, client=client)
        self.assertEqual(before, (client.uploads, client.creates, client.downloads))
        summary = read_json(job / 'report/summary.json')
        self.assertEqual(summary['resolved'], 12)
        self.assertEqual(summary['pending'], 0)

    def test_lost_create_response_reconciles_existing_remote_job(self):
        job, plan = self.prepare()
        client = BatchClient(fail_after_create=True)
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            api.run_batch(job, lambda: None, client=client)
        api.run_batch(job, lambda: None, client=client)
        self.assertEqual(client.creates, len(plan['parts']))

    def test_unknown_submission_not_automatically_recreated(self):
        job, plan = self.prepare()
        client = BatchClient()
        part = plan['parts'][0]
        write_json(api.state_path(job, part), {'input_file_id': 'uploaded', 'submission_intent': 'before-crash'})
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            api.submit_part(job, part, plan, client, self.config, lambda: None)
        self.assertEqual(client.creates, 0)

    def test_pilot_metrics_denominators_and_escaped_html(self):
        job, plan = self.prepare(mode='pilot')
        rows = list(iter_jsonl(job / 'setup/samples.jsonl'))
        write_json(job / 'raw' / f'{rows[0]["custom_id"]}.json', raw(rows[0]['custom_id']))
        write_json(job / 'raw' / f'{rows[1]["custom_id"]}.json', raw(rows[1]['custom_id'], '<script>bad</script>'))
        result = a.report(job)
        self.assertEqual(result['received'], 2)
        self.assertEqual(result['pending'], 3)
        self.assertEqual(result['agreement']['exact_rate_received'], .5)
        self.assertEqual(result['agreement']['exact_rate_resolved'], 1)
        page = (job / 'report/samples' / f'{rows[1]["custom_id"]}.html').read_text(encoding='utf-8')
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)

    def test_pilot_stream_thinking_and_resume(self):
        job, plan = self.prepare(mode='pilot')
        calls = []
        class Stream:
            def __enter__(self): return iter([
                Object(id='resp', model='qwen3.7-plus', choices=[{'index': 0, 'delta': {'reasoning_content': 'Thinking...'}}]),
                Object(id='resp', model='qwen3.7-plus', usage={'total_tokens': 20},
                       choices=[{'index': 0, 'delta': {'content': json.dumps(annotation())}, 'finish_reason': 'stop'}])])
            def __exit__(self, *_): pass
        def create(**kw):
            self.assertTrue(kw['extra_body']['enable_thinking']); self.assertTrue(kw['stream'])
            calls.append(kw)
            return Stream()
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        api.run_pilot(job, 2, False, lambda: None, client)
        api.run_pilot(job, 2, False, lambda: None, client)
        self.assertEqual(len(calls), 5)
        rows, results = a.collected(job, plan)
        self.assertTrue(all(r['reasoning_content'] == 'Thinking...' for r in results.values()))

    def test_retry_only_failed_and_merge_preserves_original_raw(self):
        job, plan = self.prepare()
        client = BatchClient()
        api.run_batch(job, lambda: None, client=client)
        first = job / 'downloads' / plan['parts'][0]['name'] / 'output.jsonl'
        records = list(iter_jsonl(first))
        records[0] = raw(records[0]['custom_id'], finish='length')
        write_jsonl(first, records)
        # Test fixture intentionally changes the provider result BEFORE creating the retry snapshot.
        state = read_json(api.state_path(job, plan['parts'][0]))
        state['downloads']['output']['sha256'] = file_hash(first)
        write_json(api.state_path(job, plan['parts'][0]), state)
        before = file_hash(first)
        retry = self.root / 'retry'
        a.prepare(retry, job / 'setup/samples.jsonl', 'batch', 1, config_path=job / 'setup/config.json',
                  prompt_dir=job / 'setup', expected=12, parent=job, selected_ids={records[0]['custom_id']})
        api.run_batch(retry, lambda: None, client=BatchClient())
        merged = a.report(job, [retry])
        self.assertEqual(merged['resolved'], 12)
        self.assertEqual(file_hash(first), before)
        self.assertEqual(a.report(job)['resolved'], 12)

    def test_retry_requires_downloading_already_generated_remote_answers(self):
        job, plan = self.prepare()
        part = plan['parts'][0]
        write_json(api.state_path(job, part), {'status': 'completed',
                   'remote': {'status': 'completed', 'output_file_id': 'saved-on-server'}})
        with self.assertRaisesRegex(ValueError, 'download all existing'):
            api.require_collected_terminal(job, part)

    def test_changed_downloaded_results_are_detected(self):
        job, plan = self.prepare()
        api.run_batch(job, lambda: None, client=BatchClient())
        first = job / 'downloads' / plan['parts'][0]['name'] / 'output.jsonl'
        with first.open('a') as f: f.write('\n')
        with self.assertRaisesRegex(ValueError, 'result file changed'):
            a.report(job)

    def test_duplicate_batch_result_is_not_silently_counted_twice(self):
        job, plan = self.prepare()
        row = next(iter_jsonl(job / 'setup/samples.jsonl'))
        write_jsonl(job / 'downloads/part-0001/output.jsonl', [raw(row['custom_id']), raw(row['custom_id'])])
        with self.assertRaisesRegex(ValueError, 'Duplicate'): a.report(job)


if __name__ == '__main__':
    unittest.main()
