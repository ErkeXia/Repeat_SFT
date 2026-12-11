"""Offline routing, two-pass guards, paid-request deduplication and merged export tests."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import action_error_routing as a
from dataset import action_reannotation as previous
from dataset import route_invalid_actions as cli
from dataset.action_error_routing_report import report
from dataset.action_reannotation_report import detail_record
from dataset.tests.test_action_annotation import LABELS, annotation, raw
from dataset.tests.test_action_reannotation import MockBatch
from dataset.tests.test_forbidden_repair_pilot import GOOD, source_row
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl


class RoutedBatch(MockBatch):
    def answer(self, req):
        self.calls.append(req)
        cid = req['custom_id']
        i = int(cid.split('-')[-1])
        self.seen[cid] += 1
        user = req['body']['messages'][1]['content']
        repair = user.startswith('Repair only')
        if i == 11:
            return {'custom_id': cid, 'error': {'message': 'Provider failed'}, 'response': {'status_code': 500}}
        if i == 12:
            return None
        if repair:
            obj = {'steps': json.loads(user.split('\n\n', 1)[1])['steps']}
            obj['steps'][0]['desc'] = GOOD
            if i == 3 and self.seen[cid] == 1 or i == 10:
                obj['steps'][0]['desc'] = 'Evaluate the quadratic relation.'
            if i == 4:
                obj['steps'][0]['desc'] = 'Derive 2 candidate values from the relations.'
            if i == 5:
                obj['steps'][1]['action'] = LABELS[8]
        else:
            obj = annotation()
            obj.pop('segments')
            if i == 6:
                obj['steps'].append({'step_id': 4, 'action': LABELS[12], 'desc': 'Verify the result.'})
            if i == 7:
                obj['steps'][0]['desc'] = 'Evaluate the quadratic relation.'
        return raw(cid, json.dumps(obj))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.out = self.root / 'reannotated', self.root / 'routed'
        self.rows = [source_row(i, GOOD if i < 2 else 'Evaluate the quadratic relation.') for i in range(13)]
        self.valid = [{**{k: r[k] for k in ('custom_id', 'question_id', 'row_index', 'question', 'response')},
                       **r['annotation'], 'content': r['content'], 'acceptance_group': 'initial_valid'}
                      for r in self.rows[:2]]
        self.invalid = []
        for row in self.rows[2:]:
            i = row['row_index']
            obj = deepcopy(row['annotation'])
            if i == 6:
                obj['steps'][0]['desc'] = 'Evaluate 2 quadratic relations.'
            if i == 7:
                obj['steps'][0]['desc'] = 'Evaluate 2 available relations.'
            if i == 8:
                obj['steps'][0]['desc'] = ' '.join(['Evaluate']*51)+'.'
            response = raw(row['custom_id'], json.dumps(obj))
            if i == 9:
                response['response']['status_code'] = 400
                response['error'] = {'message': 'Prior API failure'}
            result = previous.evaluate_response(row, response, LABELS, self.source)
            self.assertFalse(result['resolved'])
            self.invalid.append(detail_record(row, result))
        self.config = read_json(a.CONFIG)
        self.config['batch_max_requests'] = 3
        self.config_path = self.root / 'config.json'
        write_json(self.config_path, self.config)
        self.save_source()

    def save_source(self, complete=True):
        write_jsonl(self.source / 'setup/samples.jsonl', self.rows[2:])
        write_jsonl(self.source / 'setup/previous_valid.jsonl', self.valid)
        write_json(self.source / 'setup/manifest.json', {'job_id': 'fresh-annotation-job',
                   'questions': len(self.rows)-len(self.valid), 'total_questions': len(self.rows), 'labels': LABELS,
                   'files': {name: file_hash(self.source / 'setup' / name)
                             for name in ('samples.jsonl', 'previous_valid.jsonl')}})
        files = {'valid_annotations.jsonl': self.valid, 'invalid_annotations.jsonl': self.invalid,
                 'pending_annotations.jsonl': []}
        for name, rows in files.items():
            write_jsonl(self.source / 'exports' / name, rows)
        write_json(self.source / 'exports/manifest.json', {'protocol': 'actions15-reannotated-valid-invalid-v1',
                   'parent_job_id': 'fresh-annotation-job', 'complete': complete, 'questions': len(self.rows),
                   'valid_total': len(self.valid), 'invalid_total': len(self.invalid), 'pending_total': 0,
                   'files': {name: file_hash(self.source / 'exports' / name) for name in files}})

    def prepare(self, **kw):
        return a.prepare(self.out, self.source, expected_count=len(self.rows), config_path=self.config_path, **kw)

    def execute(self, plan, client, **kw):
        return a.run(self.out, plan, lambda: None, client=client, poll_seconds=10, **kw)

    def test_routes_are_disjoint_then_merge_preserves_every_question_and_raw_reply(self):
        before = file_hash(self.source / 'exports/valid_annotations.jsonl')
        plan = self.prepare()
        self.assertEqual(plan['route_counts'], {'forbidden_repair': 7, 'formula_reannotation': 2, 'keep_invalid': 2})
        client = RoutedBatch()
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.seen, Counter({f'old-{i}': 2 if i in (3, 10) else 1 for i in (2, 3, 4, 5, 6, 7, 10, 11, 12)}))
        for req in client.calls:
            cid = req['custom_id']
            user = req['body']['messages'][1]['content']
            if cid in ('old-6', 'old-7'):
                self.assertIn('[Question]', user)
                self.assertIn('[Reference Solution]', user)
                self.assertNotIn('validation_errors', user)
                self.assertNotIn('"steps":', user)
            else:
                self.assertIn('validation_errors', user)
                self.assertNotIn('[Reference Solution]', user)
        summary = read_json(self.out / 'report/summary.json')
        self.assertTrue(summary['complete'])
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (5, 8, 0))
        self.assertEqual(summary['newly_valid_by_route'], {'forbidden_repair': 2, 'formula_reannotation': 1})
        valid = list(iter_jsonl(self.out / 'exports/valid_annotations.jsonl'))
        invalid = list(iter_jsonl(self.out / 'exports/invalid_annotations.jsonl'))
        self.assertEqual(len({r['custom_id'] for r in valid+invalid}), 13)
        for old in self.valid:
            new = next(r for r in valid if r['custom_id'] == old['custom_id'])
            self.assertEqual({k: new[k] for k in old}, old)
        self.assertEqual(len(next(r for r in valid if r['custom_id'] == 'old-6')['steps']), 4)
        failed = {r['custom_id']: r for r in invalid}
        for cid, code in {'old-4': 'formula_or_number', 'old-5': 'repair_guard', 'old-7': 'forbidden_terms',
                          'old-8': 'word_count', 'old-9': 'api_error', 'old-10': 'forbidden_terms',
                          'old-11': 'api_error', 'old-12': 'missing_response'}.items():
            self.assertIn(code, a.reason_codes(failed[cid]))
            self.assertTrue(failed[cid]['invalid_reasons'])
        details = list(iter_jsonl(self.out / 'report/predictions.jsonl'))
        repaired = next(r for r in details if r['custom_id'] == 'old-3')
        self.assertEqual(len(repaired['history']), 2)
        self.assertEqual(repaired['reasoning_content'], 'provider thinking output')
        self.assertEqual(repaired['history'][0]['result']['raw_response']['custom_id'], 'old-3')
        self.assertTrue((self.out / repaired['raw_file']).exists())
        page = (self.out / 'report/report.html').read_text(encoding='utf-8')
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertEqual(before, file_hash(self.source / 'exports/valid_annotations.jsonl'))
        calls = (client.creates, client.uploads, client.downloads)
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(calls, (client.creates, client.uploads, client.downloads))

    def test_running_stages_resume_without_resubmission_or_premature_second_round(self):
        plan = self.prepare()
        client = RoutedBatch(delay=True)
        self.assertFalse(self.execute(plan, client))
        self.assertEqual(client.creates, 4)
        self.assertFalse((self.out / 'stages/repair-02/setup').exists())
        s = read_json(self.out / 'report/summary.json')
        self.assertEqual((s['valid_total'], s['invalid_total'], s['pending_total']), (2, 2, 9))
        self.assertFalse(self.execute(plan, client))
        self.assertEqual(client.creates, 4)
        client.delay = False
        for job in client.jobs.values():
            job.status = 'completed'
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, 5)

    def test_lost_create_response_reconciles_the_paid_batch(self):
        plan = self.prepare()
        client = RoutedBatch(fail_after_create=True)
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            self.execute(plan, client)
        self.assertEqual(client.creates, 1)
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, 5)

    def test_frozen_setup_rejects_changes_and_off_mode_covers_both_routes(self):
        plan = self.prepare(thinking=False)
        states, _, _ = a.current_view(self.out, plan)
        for name in ('repair-01', 'annotation-01'):
            sp = a.prepare_stage(self.out, plan, name, states)
            for part in sp['parts']:
                path = a.stage_path(self.out, name) / 'setup' / part['file']
                self.assertLessEqual(path.stat().st_size, self.config['batch_max_bytes'])
                for req in iter_jsonl(path):
                    self.assertFalse(req['body']['enable_thinking'])
                    self.assertNotIn('thinking_budget', req['body'])
        self.assertEqual(self.prepare(thinking=False)['job_id'], plan['job_id'])
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare(thinking=True)
        with (self.out / 'setup/repair_system.txt').open('a') as f:
            f.write('changed')
        with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
            a.load_plan(self.out)

    def test_incomplete_source_duplicates_and_reference_mismatches_are_rejected(self):
        self.save_source(complete=False)
        with self.assertRaisesRegex(ValueError, 'not complete'):
            self.prepare()
        self.invalid[0]['question'] = 'Wrong question'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'mismatched exported'):
            self.prepare()
        self.invalid[0]['question'] = self.rows[2]['question']
        self.invalid[-1] = self.invalid[0]
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'Duplicate/mismatched'):
            self.prepare()

    def test_no_target_errors_need_no_api_calls(self):
        self.rows = self.rows[:2]
        self.invalid = []
        self.save_source()
        plan = self.prepare()
        with patch.object(a, 'make_client', side_effect=AssertionError('No API needed')):
            self.assertTrue(a.run(self.out, plan, lambda: None))
        self.assertEqual(read_json(self.out / 'report/summary.json')['valid_total'], 2)

    def test_changed_or_duplicate_download_is_not_silently_accepted(self):
        plan = self.prepare()
        self.execute(plan, RoutedBatch(), wait_all=True)
        target = a.stage_path(self.out, 'annotation-01')
        path = target / 'downloads/part-0001/output.jsonl'
        rows = list(iter_jsonl(path))
        write_jsonl(path, rows+[rows[0]])
        with self.assertRaisesRegex(ValueError, 'Saved Batch result changed'):
            report(self.out, plan)
        state_path = target / 'batch_state/part-0001.json'
        state = read_json(state_path)
        state['downloads']['output']['sha256'] = file_hash(path)
        write_json(state_path, state)
        with self.assertRaisesRegex(ValueError, 'Duplicate/unexpected'):
            report(self.out, plan)

    def test_offline_cli_prepares_requests_reports_and_never_calls_api(self):
        argv = ['route_invalid_actions.py', 'prepare', '--source', str(self.source), '--out', str(self.out),
                '--expected-count', '13', '--config', str(self.config_path)]
        with patch.object(a, 'make_client', side_effect=AssertionError('Offline command')):
            with patch('sys.argv', argv):
                cli.main()
            with patch('sys.argv', ['route_invalid_actions.py', 'report', '--out', str(self.out)]):
                cli.main()
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual(summary['route_counts']['formula_reannotation'], 2)
        self.assertFalse(summary['complete'])

    def test_real_reannotation_export_is_accepted_without_all_dataset_in_samples(self):
        # Build a genuine preceding-stage report, including a newly accepted sample absent
        # from previous_valid.jsonl. Only its full union with samples.jsonl covers the dataset.
        from dataset.tests.test_action_reannotation import ReannotationTests
        fixture = ReannotationTests()
        fixture.setUp()
        try:
            p = fixture.prepare()
            fixture.execute(p, MockBatch(), wait_all=True)
            out = self.root / 'real-source'
            plan = a.prepare(out, fixture.out, expected_count=11, config_path=self.config_path)
            self.assertEqual(plan['previous_valid'], 4)
            self.assertEqual(plan['route_counts'], {'formula_reannotation': 1, 'keep_invalid': 6})
            self.assertTrue(a.run(out, plan, lambda: None, client=RoutedBatch(), wait_all=True))
            self.assertEqual(read_json(out / 'report/summary.json')['valid_total'], 5)
        finally:
            fixture.doCleanups()

    def test_transient_poll_failure_retries_reads_without_creating_more_jobs(self):
        plan = self.prepare()
        client = RoutedBatch()
        original = client.batches.retrieve
        calls = 0
        class APIConnectionError(Exception):
            pass
        def retrieve(ident):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise APIConnectionError('Temporary SSL EOF')
            return original(ident)
        client.batches.retrieve = retrieve
        with patch.object(previous, 'sleep_checked') as sleep:
            self.assertTrue(self.execute(plan, client, wait_all=True))
        sleep.assert_called_once()
        self.assertEqual(client.creates, 5)


if __name__ == '__main__':
    unittest.main()
