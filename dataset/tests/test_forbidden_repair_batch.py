"""Offline end-to-end tests of two-pass Batch selection, merging and recovery."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import forbidden_repair_batch as batch
from dataset import repair_forbidden_all as cli
from dataset.action_annotation_validation import RELAXED, validate_annotation
from dataset.forbidden_repair_batch_report import report
from dataset.tests.test_action_annotation import BatchClient, LABELS, annotation, raw
from dataset.tests.test_forbidden_repair_pilot import GOOD, BAD, source_row
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl


class MockBatch(BatchClient):
    def __init__(self, *, delay=False, fail_after_create=False):
        super().__init__(fail_after_create=fail_after_create)
        self.seen = Counter()
        self.generated = {}
        self.requests = []
        self.delay = delay

    def create(self, **kw):
        obj = super().create(**kw)
        if self.delay:
            obj.status = 'in_progress'
        return obj

    def answer(self, request):
        cid = request['custom_id']
        i = int(cid.split('-')[-1])
        self.seen[cid] += 1
        turn = self.seen[cid]
        self.requests.append((turn, request))
        text = request['body']['messages'][1]['content']
        payload = json.loads(text[text.index('{'):])
        obj = {'steps': payload['steps']}
        for error in payload['validation_errors']:
            obj['steps'][error['step_id']-1]['desc'] = GOOD
        finish = 'stop'
        if i in (4, 5) and turn == 1 or i == 5:
            obj['steps'][0]['desc'] = 'Derive a geometric relation using the remaining constraints.'
        if i == 6:
            obj['steps'][0]['desc'] = 'Resolve the remaining quadratic relation in 2 stages.'
        if i == 7:
            obj['steps'][0]['action'] = LABELS[6]
        if i == 8:
            return {'custom_id': cid, 'error': {'message': 'API failure'}, 'response': {'status_code': 400}}
        if i == 9:
            return raw(cid, 'not JSON')
        if i == 11:
            return None
        if i == 14 and turn == 1:
            obj['steps'][1]['desc'] = 'Evaluate the remaining quadratic relation and retain a consistent candidate.'
        if i == 15:
            finish = 'length'
        if i == 16:
            obj['steps'][0]['desc'] = ' '.join(['Resolve']*51)+'.'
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


class TwoPassTests(unittest.TestCase):
    def setUp(self):
        (batch.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=batch.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.out = self.root / 'source', self.root / 'two-pass'
        self.rows = [source_row(i) for i in range(18)]
        self.rows[0] = source_row(0, GOOD)
        self.rows[1] = source_row(1, 'Resolve the available relations.')  # <12 words, newly accepted earlier
        self.rows[2] = source_row(2, 'Evaluate the problem and derive a structural result.')
        self.rows[10] = source_row(10, BAD.replace('the quadratic', 'the solver quadratic'))
        unresolved = {'status': 'unresolved', 'unresolved_reason': 'Cannot annotate', 'steps': []}
        self.replace_annotation(12, unresolved)
        self.rows[13] = source_row(13, 'Resolve the available relations!')
        obj = deepcopy(self.rows[14]['annotation'])
        obj['steps'][1]['desc'] = BAD
        self.replace_annotation(14, obj)
        self.rows[17] = source_row(17, GOOD)
        self.rows[17]['initial_annotation'] = source_row(17)['annotation']
        self.rows[17]['repair_history'] = [{'accepted': True, 'resolved': True}]
        self.save_source()
        self.config = read_json(batch.CONFIG)
        self.config['batch_max_requests'] = 4
        self.config_path = self.root / 'config.json'
        write_json(self.config_path, self.config)

    def replace_annotation(self, i, obj):
        text = json.dumps(obj)
        checks = validate_annotation(text, LABELS, schema=RELAXED)
        errors = checks['structure_errors'] + [e['message'] for e in checks['description_errors']]
        self.rows[i].update(content=text, **checks, validation_errors=errors,
                            automated_valid=not errors, resolved=not errors and obj['status'] == 'ok')

    def save_source(self):
        write_json(self.source / 'setup/manifest.json', {'annotation_schema': RELAXED, 'labels': LABELS,
                                                       'questions': len(self.rows)})
        write_jsonl(self.source / 'setup/samples.jsonl', self.rows)
        write_jsonl(self.source / 'report/predictions.jsonl', self.rows)
        write_jsonl(self.source / 'setup/revalidation_comparison.jsonl', [
            {'custom_id': r['custom_id'], 'question_id': r['question_id'], 'old_valid': i == 0,
             'new_valid': r['automated_valid']} for i, r in enumerate(self.rows)])

    def prepare(self, **kw):
        return batch.prepare(self.out, self.source, expected_count=len(self.rows), config_path=self.config_path, **kw)

    def execute(self, plan, client, **kw):
        return batch.run(self.out, plan, lambda: None, client=client, poll_seconds=10, **kw)

    def test_two_rounds_select_only_latest_forbidden_and_merge_every_question(self):
        source_hash = file_hash(self.source / 'report/predictions.jsonl')
        plan = self.prepare()
        client = MockBatch()
        self.assertTrue(self.execute(plan, client, wait_all=True))
        summary = read_json(self.out / 'report/summary.json')
        self.assertTrue(summary['complete'])
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (7, 11, 0))
        self.assertEqual(summary['valid_by_origin'], {'initial_valid': 1, 'revalidated_valid': 2, 'repaired_valid': 4})
        self.assertEqual(summary['newly_repaired'], 3)
        self.assertEqual(summary['previously_repaired_valid'], 1)
        self.assertEqual([r['input_questions'] for r in summary['rounds']], [11, 3])
        self.assertEqual([r['repaired'] for r in summary['rounds']], [1, 2])
        self.assertEqual(summary['rounds'][0]['missing'], 1)
        self.assertEqual(summary['rounds'][0]['non_forbidden_failure'], 7)
        self.assertEqual({cid for cid, n in client.seen.items() if n == 2}, {'old-4', 'old-5', 'old-14'})
        self.assertFalse((self.out / 'rounds/round-03').exists())
        valid = list(iter_jsonl(self.out / 'exports/valid_annotations.jsonl'))
        invalid = list(iter_jsonl(self.out / 'exports/invalid_annotations.jsonl'))
        self.assertEqual({r['question_id'] for r in valid+invalid}, {r['question_id'] for r in self.rows})
        self.assertEqual(len(valid)+len(invalid), len(self.rows))
        unchanged = {r['custom_id']: r for r in valid}
        for i in (0, 1, 2, 17):
            self.assertEqual(unchanged[f'old-{i}']['steps'], self.rows[i]['annotation']['steps'])
        row = next(r for r in invalid if r['custom_id'] == 'old-5')
        self.assertEqual(len(row['repair_history']), 2)
        self.assertEqual(row['repair_history'][1]['result']['reasoning_content'], 'provider thinking output')
        self.assertIn('geometric', row['repair_history'][1]['result']['content'])
        first, second = [r for turn, r in client.requests if r['custom_id'] == 'old-14']
        payload = json.loads(second['body']['messages'][1]['content'].split('\n\n', 1)[1])
        self.assertEqual({e['step_id'] for e in payload['validation_errors']}, {2})
        self.assertEqual(payload['steps'][0]['desc'], GOOD)
        self.assertEqual(source_hash, file_hash(self.source / 'report/predictions.jsonl'))
        page = (self.out / 'report/report.html').read_text(encoding='utf-8')
        self.assertIn('valid 7，invalid 11', page)
        calls = (client.creates, client.uploads, client.downloads)
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(calls, (client.creates, client.uploads, client.downloads))

    def test_round_two_barrier_and_pending_are_not_final_invalid(self):
        plan = self.prepare()
        client = MockBatch(delay=True)
        self.assertFalse(self.execute(plan, client))
        self.assertFalse((self.out / 'rounds/round-02/setup').exists())
        summary = read_json(self.out / 'report/summary.json')
        self.assertFalse(summary['complete'])
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (4, 3, 11))
        states, _, _ = batch.current_view(self.out, plan)
        with self.assertRaisesRegex(ValueError, 'ALL first-round'):
            batch.prepare_round(self.out, plan, 2, states)
        client.delay = False
        for obj in client.jobs.values():
            obj.status = 'completed'
        creates = client.creates
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, creates+1)  # only the one round-two part is new

    def test_partial_first_round_cannot_start_second_even_with_retry_candidates_ready(self):
        plan = self.prepare()
        client = MockBatch(delay=True)
        self.execute(plan, client)
        # The first file includes old-4 and old-5, which will need a second pass.
        client.jobs['batch-1'].status = 'completed'
        self.assertFalse(self.execute(plan, client))
        self.assertGreater(read_json(self.out / 'report/summary.json')['rounds'][0]['only_forbidden_remaining'], 0)
        self.assertFalse((self.out / 'rounds/round-02').exists())
        self.assertEqual(client.creates, 3)

    def test_cancelled_remote_batches_leave_missing_rows_invalid_and_do_not_repair_again(self):
        plan = self.prepare()
        client = MockBatch(delay=True)
        self.execute(plan, client)
        for remote in client.jobs.values():
            remote.status = 'cancelled'
            remote.output_file_id = None
        self.assertTrue(self.execute(plan, client, wait_all=True))
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (4, 14, 0))
        self.assertEqual(summary['rounds'][0]['missing'], 11)
        self.assertEqual(client.creates, 3)
        self.assertFalse((self.out / 'rounds/round-02').exists())

    def test_lost_create_response_is_reconciled_without_duplicate_submission(self):
        plan = self.prepare()
        client = MockBatch(fail_after_create=True)
        with self.assertRaisesRegex(RuntimeError, 'submission interrupted'):
            self.execute(plan, client, wait_all=True)
        self.assertEqual(client.creates, 1)
        self.assertFalse(read_json(self.out / 'report/summary.json')['complete'])
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, 4)  # 3 first-round parts + 1 second-round part
        self.assertEqual(sum(client.seen.values()), 14)

    def test_no_eligible_rows_need_no_api_and_finished_run_resumes_offline(self):
        self.rows = [self.rows[i] for i in (0, 1, 2, 10, 12, 13, 17)]
        self.save_source()
        plan = self.prepare(thinking=False)
        with patch.object(batch, 'make_client', side_effect=AssertionError('No paid calls needed')):
            self.assertTrue(batch.run(self.out, plan, lambda: None, wait_all=True))
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual(summary['valid_total']+summary['invalid_total'], 7)
        self.assertEqual(summary['rounds'], [])

    def test_first_round_success_does_not_launch_empty_second_round(self):
        self.rows = [self.rows[0], self.rows[3]]
        self.save_source()
        plan = self.prepare()
        client = MockBatch()
        self.assertTrue(self.execute(plan, client, wait_all=True))
        self.assertEqual(client.creates, 1)
        self.assertFalse((self.out / 'rounds/round-02').exists())
        self.assertEqual(read_json(self.out / 'report/summary.json')['valid_total'], 2)

    def test_frozen_input_checks_and_source_identity(self):
        write_jsonl(self.source / 'report/predictions.jsonl', self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'Incomplete parent report'):
            self.prepare()
        self.save_source()
        plan = self.prepare()
        write_jsonl(self.source / 'report/predictions.jsonl', [])
        self.assertEqual(self.prepare(), plan)  # resume uses snapshot, not a rewritten source report
        with self.assertRaisesRegex(ValueError, 'Different source/config'):
            self.prepare(thinking=False)
        write_json(self.out / 'setup/config.json', {'modified': True})
        with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
            batch.load_plan(self.out)

    def test_off_mode_prompt_is_identical_to_pilot_and_strict_steps_protocol(self):
        plan = self.prepare(thinking=False)
        states, _, _ = batch.current_view(self.out, plan)
        rp = batch.prepare_round(self.out, plan, 1, states)
        target = batch.round_path(self.out, 1)
        request = next(iter_jsonl(target / 'setup' / rp['parts'][0]['file']))
        self.assertFalse(request['body']['enable_thinking'])
        self.assertNotIn('thinking_budget', request['body'])
        self.assertEqual(request['body']['messages'][0]['content'], batch.PROMPT.read_text(encoding='utf-8-sig'))
        self.assertEqual(request['method'], 'POST')
        self.assertEqual(request['url'], '/v1/chat/completions')

    def test_duplicate_and_changed_downloads_are_rejected(self):
        plan = self.prepare()
        client = MockBatch()
        self.execute(plan, client, wait_all=True)
        target = batch.round_path(self.out, 1)
        rp = batch.load_plan(target, batch.ROUND_PROTOCOL)
        part = rp['parts'][0]
        path = target / 'downloads' / part['name'] / 'output.jsonl'
        rows = list(iter_jsonl(path))
        write_jsonl(path, rows+[rows[0]])
        with self.assertRaisesRegex(ValueError, 'Saved Batch result changed'):
            batch.current_view(self.out, plan)
        state_file = batch.state_path(target, part)
        state = read_json(state_file)
        state['downloads']['output']['sha256'] = file_hash(path)
        write_json(state_file, state)
        with self.assertRaisesRegex(ValueError, 'Duplicate/unexpected Batch response'):
            batch.current_view(self.out, plan)

    def test_cli_prepare_and_report_are_offline(self):
        args = ['repair_forbidden_all.py', 'prepare', '--source', str(self.source), '--out', str(self.out),
                '--expected-count', str(len(self.rows)), '--config', str(self.config_path)]
        with patch.object(batch, 'make_client', side_effect=AssertionError('Unexpected paid call')):
            with patch('sys.argv', args):
                cli.main()
            with patch('sys.argv', ['repair_forbidden_all.py', 'report', '--out', str(self.out)]):
                cli.main()
        self.assertEqual(read_json(self.out / 'report/summary.json')['pending_total'], 11)


if __name__ == '__main__':
    unittest.main()
