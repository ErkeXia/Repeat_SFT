"""Offline tests: one fresh annotation only, full provenance, safe merge and resumable Batch reads."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import action_reannotation as a
from dataset import reannotate_invalid_actions as cli
from dataset.action_reannotation_report import report
from dataset.action_annotation_validation import RELAXED, validate_annotation
from dataset.tests.test_action_annotation import BatchClient, LABELS, annotation, raw
from dataset.tests.test_forbidden_repair_pilot import GOOD, source_row
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl


class MockBatch(BatchClient):
    def __init__(self, *, delay=False, fail_after_create=False):
        super().__init__(fail_after_create=fail_after_create)
        self.delay, self.calls, self.seen = delay, [], Counter()
        self.generated = {}

    def create(self, **kw):
        obj = super().create(**kw)
        if self.delay:
            obj.status = 'in_progress'
        return obj

    def answer(self, request):
        self.calls.append(request)
        cid = request['custom_id']
        i = int(cid.split('-')[-1])
        self.seen[cid] += 1
        obj = annotation()
        obj.pop('segments')
        finish = 'stop'
        if i == 2:  # Fresh segmentation may change step count and action labels.
            obj['steps'][0]['action'] = LABELS[8]
            obj['steps'].append({'step_id': 4, 'action': LABELS[12], 'desc': 'Review the established reasoning.'})
        if i == 3:
            obj['steps'][0]['desc'] = 'Derive 2 quadratic candidate values using the established relations.'
        if i == 4:
            return raw(cid, '```json\n<script>bad</script>\n```')
        if i == 5:
            obj = {'status': 'unresolved', 'unresolved_reason': 'Retained text is too short.', 'steps': []}
        if i == 6:
            finish = 'length'
        if i == 7:
            return {'custom_id': cid, 'error': {'message': 'Provider rejected this request'},
                    'response': {'status_code': 400}}
        if i == 8:
            return None
        if i == 9:
            obj['steps'][0]['desc'] = 'Evaluate the problem and derive a result.'
            obj['segments'] = [{'step_id': 999, 'start_quote': 'not a reference quote'}]
        if i == 10:
            obj['steps'][0]['desc'] = ' '.join(['Derive']*51)+'.'
        return raw(cid, json.dumps(obj), finish)

    def content(self, ident):
        client = self
        job = self.jobs['batch-' + ident.split('-')[-1]]
        class Download:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def stream_to_file(self, path):
                client.downloads += 1
                if ident not in client.generated:
                    requests = [json.loads(line) for line in client.inputs[job.input_file_id].splitlines()]
                    answers = [client.answer(r) for r in reversed(requests)]
                    client.generated[ident] = [r for r in answers if r is not None]
                write_jsonl(path, client.generated[ident])
        return Download()


class ReannotationTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.out = self.root / 'completed-two-pass', self.root / 'reannotated'
        self.rows = [source_row(i, GOOD if i < 2 else 'Evaluate the remaining quadratic relation.') for i in range(11)]
        self.valid = [{**{k: r[k] for k in ('custom_id', 'question_id', 'row_index', 'question', 'response')},
                       **r['annotation'], 'content': r['content'],
                       'acceptance_group': 'initial_valid' if i == 0 else 'revalidated_valid',
                       'source_snapshot': 'setup/samples.jsonl', 'repair_evidence': []}
                      for i, r in enumerate(self.rows[:2])]
        self.invalid = [{**r, 'status': 'invalid', 'resolved': False,
                         'prior_error_marker': 'PRIOR-ANNOTATION-AND-ERRORS-MUST-NOT-BE-SENT'} for r in self.rows[2:]]
        self.save_source()
        self.config = read_json(a.CONFIG)
        self.config['batch_max_requests'] = 3
        self.config_path = self.root / 'config.json'
        write_json(self.config_path, self.config)

    def save_source(self, complete=True, pending=None):
        write_jsonl(self.source / 'setup/samples.jsonl', self.rows)
        write_json(self.source / 'setup/manifest.json', {'job_id': 'previous-job', 'questions': len(self.rows),
                   'labels': LABELS, 'files': {'samples.jsonl': file_hash(self.source / 'setup/samples.jsonl')}})
        files = {'valid_annotations.jsonl': self.valid, 'invalid_annotations.jsonl': self.invalid,
                 'pending_annotations.jsonl': pending or []}
        for name, rows in files.items():
            write_jsonl(self.source / 'exports' / name, rows)
        write_json(self.source / 'exports/manifest.json', {'protocol': 'actions15-final-valid-invalid-v1',
                   'parent_job_id': 'previous-job', 'complete': complete, 'questions': len(self.rows),
                   'valid_total': len(self.valid), 'invalid_total': len(self.invalid), 'pending_total': len(pending or []),
                   'files': {name: file_hash(self.source / 'exports' / name) for name in files}})

    def prepare(self, **kw):
        return a.prepare(self.out, self.source, expected_count=len(self.rows), config_path=self.config_path, **kw)

    def execute(self, plan, client, **kw):
        return a.run(self.out, plan, lambda: None, client=client, poll_seconds=10, **kw)

    def test_only_invalid_is_annotated_once_then_merged_with_precise_failure_reasons(self):
        before = file_hash(self.source / 'exports/valid_annotations.jsonl')
        plan = self.prepare()
        client = MockBatch()
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(set(client.seen), {r['custom_id'] for r in self.invalid})
        self.assertEqual(set(client.seen.values()), {1})
        self.assertEqual(client.creates, 3)
        for req in client.calls:
            body = req['body']
            self.assertEqual([m['role'] for m in body['messages']], ['system', 'user'])
            user = body['messages'][1]['content']
            row = next(r for r in self.invalid if r['custom_id'] == req['custom_id'])
            self.assertIn(row['question'], user)
            self.assertIn(row['response'], user)
            self.assertNotIn('PRIOR-ANNOTATION-AND-ERRORS-MUST-NOT-BE-SENT', user)
            self.assertNotIn('validation_errors', user)
            self.assertNotIn('"steps":', user)
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (4, 7, 0))
        self.assertEqual(summary['newly_valid_after_reannotation'], 2)
        self.assertEqual(summary['description_repairs'], 0)
        self.assertTrue(summary['complete'])
        valid = list(iter_jsonl(self.out / 'exports/valid_annotations.jsonl'))
        bad = list(iter_jsonl(self.out / 'exports/invalid_annotations.jsonl'))
        self.assertEqual(len({r['question_id'] for r in valid+bad}), 11)
        for old in self.valid:
            merged = next(r for r in valid if r['custom_id'] == old['custom_id'])
            self.assertEqual({k: merged[k] for k in old}, old)
            self.assertEqual(merged['source_run'], str(self.source))
        new = next(r for r in valid if r['custom_id'] == 'old-2')
        self.assertEqual(len(new['steps']), 4)
        self.assertEqual(new['acceptance_group'], 'reannotated_valid')
        reasons = {r['custom_id']: {e['code'] for e in r['failure_details']} for r in bad}
        for cid, expected in {'old-3': {'forbidden_terms', 'formula_or_number'}, 'old-4': {'structure_error'},
                              'old-5': {'unresolved'}, 'old-6': {'incomplete_response'}, 'old-7': {'api_error'},
                              'old-8': {'missing_response'}, 'old-10': {'word_count'}}.items():
            self.assertTrue(expected <= reasons[cid])
        for r in bad:
            self.assertTrue(r['invalid_reasons'])
            self.assertIn('previous_invalid_record', r)
            if r['received'] and r.get('http_status') == 200:
                self.assertEqual(r['reasoning_content'], 'provider thinking output')
        page = (self.out / 'report/report.html').read_text(encoding='utf-8')
        self.assertIn('provider thinking output', page)
        self.assertNotIn('<script>bad</script>', page)
        self.assertIn('&lt;script&gt;bad&lt;/script&gt;', page)
        self.assertEqual(before, file_hash(self.source / 'exports/valid_annotations.jsonl'))
        self.assertFalse((self.out / 'repairs').exists())
        self.assertFalse((self.out / 'rounds').exists())
        calls = (client.creates, client.uploads, client.downloads)
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(calls, (client.creates, client.uploads, client.downloads))

    def test_waits_for_source_to_finish_and_rejects_bad_source_integrity(self):
        self.save_source(complete=False, pending=[self.invalid[0]])
        with self.assertRaisesRegex(ValueError, 'not complete'):
            self.prepare()
        self.assertFalse((self.out / 'setup').exists())
        self.save_source()
        write_jsonl(self.source / 'exports/invalid_annotations.jsonl', self.invalid[:-1])
        with self.assertRaisesRegex(ValueError, 'Source export changed'):
            self.prepare()
        self.invalid.append(self.invalid[0])
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'Duplicate/mismatched'):
            self.prepare()

    def test_source_question_reference_identity_and_old_valid_checks(self):
        self.invalid[0]['response'] += ' Changed reference.'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            self.prepare()
        self.invalid[0]['response'] = self.rows[2]['response']
        self.valid[0]['steps'] = deepcopy(self.valid[0]['steps'])
        self.valid[0]['steps'][0]['desc'] = 'Evaluate a quadratic relation.'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'Previously valid row'):
            self.prepare()

    def test_pending_and_lost_submission_resume_without_reannotation_of_saved_results(self):
        plan = self.prepare()
        client = MockBatch(delay=True)
        self.assertFalse(self.execute(plan, client))
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (2, 0, 9))
        for obj in client.jobs.values():
            obj.status = 'completed'
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, 3)
        other = self.root / 'lost-submit'
        p = a.prepare(other, self.source, expected_count=11, config_path=self.config_path)
        client2 = MockBatch(fail_after_create=True)
        with self.assertRaisesRegex(RuntimeError, 'submission interrupted'):
            a.run(other, p, lambda: None, client=client2, wait_all=True)
        self.assertTrue(a.run(other, p, lambda: None, client=client2, wait_all=True))
        self.assertEqual(client2.creates, 3)

    def test_status_connection_error_retries_reads_without_creating_extra_batches(self):
        plan = self.prepare()
        client = MockBatch()
        class APIConnectionError(Exception): pass
        reads = 0
        def retrieve(ident):
            nonlocal reads
            reads += 1
            if reads == 1:
                raise APIConnectionError('SSL EOF')
            return client.jobs[ident]
        client.batches.retrieve = retrieve
        with patch.object(a, 'sleep_checked') as sleep:
            self.assertTrue(self.execute(plan, client, wait_all=True))
        sleep.assert_called_once()
        self.assertEqual(client.creates, 3)
        self.assertEqual(sum(client.seen.values()), 9)
        events = list(iter_jsonl(self.out / 'events.jsonl'))
        self.assertEqual(sum(e.get('event') == 'retry_read' for e in events), 1)

    def test_read_retry_is_bounded_and_does_not_retry_auth_or_validation_errors(self):
        class APIConnectionError(Exception): pass
        count = 0
        def broken():
            nonlocal count
            count += 1
            raise APIConnectionError('offline')
        with patch.object(a, 'sleep_checked'):
            with self.assertRaises(APIConnectionError):
                a.retry_read(broken, self.out, self.config, lambda: None, 'status')
        self.assertEqual(count, 4)
        error = RuntimeError('invalid key')
        error.status_code = 401
        with patch.object(a, 'sleep_checked') as sleep:
            with self.assertRaises(RuntimeError):
                a.retry_read(lambda: (_ for _ in ()).throw(error), self.out, self.config, lambda: None, 'status')
            sleep.assert_not_called()

    def test_frozen_plan_off_mode_and_zero_invalid_need_no_calls(self):
        plan = self.prepare(thinking=False)
        req = next(iter_jsonl(self.out / 'setup' / plan['parts'][0]['file']))
        self.assertFalse(req['body']['enable_thinking'])
        self.assertNotIn('thinking_budget', req['body'])
        self.assertEqual(read_json(self.out / 'setup/config.json')['description_repair_max_rounds'], 0)
        with self.assertRaisesRegex(ValueError, 'different source/config'):
            self.prepare(thinking=True)
        self.rows = self.rows[:2]
        self.invalid = []
        self.save_source()
        other = self.root / 'no-invalid'
        p = a.prepare(other, self.source, expected_count=2, config_path=self.config_path)
        with patch.object(a, 'make_client', side_effect=AssertionError('No API needed')):
            self.assertTrue(a.run(other, p, lambda: None, wait_all=True))
        self.assertEqual(read_json(other / 'report/summary.json')['valid_total'], 2)

    def test_prompt_preserves_taxonomy_and_example_steps_with_current_rules(self):
        old = (a.ROOT / 'dataset/prompts/actions15-qwen37-v2/system_prompt.txt').read_text(encoding='utf-8-sig')
        new = (a.PROMPTS / 'system_prompt.txt').read_text(encoding='utf-8-sig')
        self.assertEqual(old.split('CLOSED ACTION TAXONOMY')[1].split('FIELD REQUIREMENTS')[0],
                         new.split('CLOSED ACTION TAXONOMY')[1].split('FIELD REQUIREMENTS')[0])
        self.assertNotIn('start_quote', new)
        self.assertNotIn('12\u201322', new)
        self.assertIn('at most 50', new)
        for before, after in zip(old.split('Output JSON:\n')[1:], new.split('Output JSON:\n')[1:]):
            b = json.JSONDecoder().raw_decode(before)[0]
            n = json.JSONDecoder().raw_decode(after)[0]
            self.assertEqual(b['steps'], n['steps'])
            self.assertNotIn('segments', n)
            checks = validate_annotation(json.dumps(n), LABELS, schema=RELAXED, allow_problem=True)
            self.assertFalse(checks['structure_errors'] or checks['description_errors'])

    def test_accepts_real_two_pass_exports_without_modifying_them(self):
        from dataset import forbidden_repair_batch as previous
        parent = self.root / 'original-recheck'
        write_json(parent / 'setup/manifest.json', {'annotation_schema': RELAXED, 'labels': LABELS,
                                                   'questions': len(self.rows)})
        write_jsonl(parent / 'setup/samples.jsonl', self.rows)
        write_jsonl(parent / 'report/predictions.jsonl', self.rows)
        source = self.root / 'actual-two-pass'
        p = previous.prepare(source, parent, expected_count=11, config_path=self.config_path)
        errors = BatchClient(request_to_raw=lambda req: {'custom_id': req['custom_id'],
                            'error': {'message': 'Earlier repair failed'}, 'response': {'status_code': 400}})
        self.assertTrue(previous.run(source, p, lambda: None, client=errors, wait_all=True))
        before = file_hash(source / 'exports/manifest.json')
        out = self.root / 'from-actual-export'
        plan = a.prepare(out, source, expected_count=11, config_path=self.config_path)
        self.assertEqual(plan['previous_valid'], 2)
        self.assertEqual(plan['questions'], 9)
        self.assertTrue(a.run(out, plan, lambda: None, client=MockBatch(), wait_all=True))
        self.assertEqual(read_json(out / 'report/summary.json')['valid_total'], 4)
        self.assertEqual(before, file_hash(source / 'exports/manifest.json'))

    def test_cli_prepare_report_offline_and_download_integrity(self):
        argv = ['reannotate_invalid_actions.py', 'prepare', '--source', str(self.source), '--out', str(self.out),
                '--expected-count', '11', '--config', str(self.config_path)]
        with patch.object(a, 'make_client', side_effect=AssertionError('Offline command')):
            with patch('sys.argv', argv): cli.main()
            with patch('sys.argv', ['reannotate_invalid_actions.py', 'report', '--out', str(self.out)]): cli.main()
        plan = a.load_plan(self.out)
        self.execute(plan, MockBatch(), wait_all=True)
        path = self.out / 'downloads/part-0001/output.jsonl'
        rows = list(iter_jsonl(path))
        write_jsonl(path, rows+[rows[0]])
        with self.assertRaisesRegex(ValueError, 'Saved Batch result changed'):
            report(self.out, plan)
        state_path = self.out / 'batch_state/part-0001.json'
        state = read_json(state_path)
        state['downloads']['output']['sha256'] = file_hash(path)
        write_json(state_path, state)
        with self.assertRaisesRegex(ValueError, 'Duplicate/unexpected Batch response'):
            report(self.out, plan)


if __name__ == '__main__':
    unittest.main()
