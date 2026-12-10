"""Offline tests: no model downloads, API calls, credentials, or paid requests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import forbidden_repair as core
from dataset import repair_forbidden_pilot as cli
from dataset.action_annotation_validation import RELAXED, validate_annotation
from dataset.forbidden_repair_report import report
from dataset.partition_action_annotations import partition
from dataset.tests.test_action_annotation import LABELS, annotation, raw, Object
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl

GOOD = 'Evaluate the available relations and identify a useful structural transition for the subsequent derivation.'
BAD = 'Evaluate the quadratic denominator and identify a useful structural transition for the subsequent derivation.'


def source_row(i, desc=BAD):
    obj = annotation()
    obj['steps'][0]['desc'] = desc
    content = json.dumps(obj)
    checks = validate_annotation(content, LABELS, schema=RELAXED)
    errors = checks['structure_errors'] + [e['message'] for e in checks['description_errors']]
    return {'custom_id': f'old-{i}', 'question_id': f'q-{i:04d}', 'row_index': i,
            'question': f'Original question {i} <script>test</script>', 'response': f'Full reference solution {i}.',
            'content': content, **checks, 'resolved': not errors, 'automated_valid': not errors,
            'structurally_valid': not checks['structure_errors'], 'finish_reason': 'stop',
            'validation_errors': errors}


class Client:
    def __init__(self, status=None, finish='stop', fail_midstream=False):
        self.calls = []
        self.status, self.finish, self.fail_midstream = status, finish, fail_midstream
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.status:
            exc = RuntimeError('enable_thinking parameter rejected')
            exc.status_code = self.status
            raise exc
        user = kwargs['messages'][1]['content']
        payload = json.loads(user[user.index('{'):])
        for error in payload['validation_errors']:
            payload['steps'][error['step_id']-1]['desc'] = GOOD
        text = json.dumps({'steps': payload['steps']}, ensure_ascii=False)
        finish, fail_midstream = self.finish, self.fail_midstream
        class Stream:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def __iter__(self):
                yield Object(id='mock-id', model='qwen3.7-plus', choices=[{'index': 0, 'delta': {
                    'reasoning_content': 'Complete provider reasoning.'}, 'finish_reason': None}])
                yield Object(id='mock-id', choices=[{'index': 0, 'delta': {'content': text}, 'finish_reason': finish}])
                if fail_midstream:
                    raise RuntimeError('stream disconnected after content')
                yield Object(choices=[], usage={'prompt_tokens': 111, 'completion_tokens': 222, 'total_tokens': 333})
        return Stream()


class ForbiddenRepairTests(unittest.TestCase):
    def setUp(self):
        (core.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=core.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'source'
        self.rows = [source_row(i) for i in range(35)]
        self.rows += [source_row(35, GOOD), source_row(36, BAD.replace('the quadratic', 'the solver quadratic')),
                      source_row(37, BAD + ' '.join(['extra']*51)),
                      source_row(38, 'Evaluate the problem and derive a structural result.'), source_row(39)]
        self.rows[0] = source_row(0, 'Evaluate the problem using quadratic relations and derive a structural result.')
        self.rows[-1]['provider_error'] = {'message': 'transport failed'}
        self.save_parent()

    def save_parent(self):
        write_json(self.source / 'setup/manifest.json', {'annotation_schema': RELAXED, 'labels': LABELS,
                                                       'questions': len(self.rows)})
        write_jsonl(self.source / 'setup/samples.jsonl', self.rows)
        write_jsonl(self.source / 'report/predictions.jsonl', self.rows)

    def prepare(self, name='pilot', **kwargs):
        out = self.root / name
        plan = core.prepare(out, self.source, **kwargs)
        return out, plan

    def test_pool_is_only_forbidden_and_on_off_sample_same_30(self):
        before = file_hash(self.source / 'report/predictions.jsonl')
        out, plan = self.prepare()
        other, other_plan = self.prepare('off', thinking=False)
        self.assertEqual(plan['eligible_questions'], 35)
        self.assertEqual(plan['selected_questions'], 30)
        self.assertEqual(read_json(out / 'setup/selected_ids.json'), read_json(other / 'setup/selected_ids.json'))
        self.assertEqual(len(list(iter_jsonl(out / 'setup/eligible_pool.jsonl'))), 35)
        rows = list(iter_jsonl(out / 'setup/eligible_pool.jsonl'))
        self.assertIn('q-0000', [r['question_id'] for r in rows])  # the problem is allowed
        self.assertNotIn('q-0039', [r['question_id'] for r in rows])  # API failure cannot enter pool
        req_on = next(iter_jsonl(out / 'setup/requests.jsonl'))['body']
        req_off = next(iter_jsonl(other / 'setup/requests.jsonl'))['body']
        self.assertTrue(req_on['enable_thinking'])
        self.assertEqual(req_on['thinking_budget'], 4096)
        self.assertFalse(req_off['enable_thinking'])
        self.assertNotIn('thinking_budget', req_off)
        self.assertEqual(req_on['messages'], req_off['messages'])
        self.assertNotIn('Full reference solution', req_on['messages'][1]['content'])
        self.assertEqual(before, file_hash(self.source / 'report/predictions.jsonl'))
        self.assertEqual(core.load_job(other), other_plan)

    def test_partition_input_and_parent_choose_same_questions(self):
        export = self.root / 'partition'
        partition(self.source, export, expected_count=len(self.rows))
        original, _ = self.prepare(count=5)
        other = self.root / 'from-partition'
        core.prepare(other, export, count=5)
        self.assertEqual(read_json(original / 'setup/selected_ids.json'), read_json(other / 'setup/selected_ids.json'))

    def test_source_and_frozen_config_checks(self):
        out, _ = self.prepare(count=5)
        core.prepare(out, self.source, count=5)  # safe idempotent prepare
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            core.prepare(out, self.source, count=5, thinking=False)
        write_json(out / 'setup/config.json', {'modified': True})
        with self.assertRaisesRegex(ValueError, 'Frozen pilot input'):
            core.load_job(out)
        write_jsonl(self.source / 'report/predictions.jsonl', self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'Incomplete source report'):
            self.prepare('partial', count=1)

    def test_insufficient_pool_and_oversized_pilot_fail_before_api(self):
        with self.assertRaisesRegex(ValueError, '1..30'):
            self.prepare(count=31)
        self.rows = self.rows[:2]
        self.save_parent()
        with self.assertRaisesRegex(ValueError, 'fewer than'):
            self.prepare(count=3)

    def test_steps_only_guard_and_description_validation(self):
        out, _ = self.prepare(count=1)
        row = next(iter_jsonl(out / 'setup/samples.jsonl'))
        good = {'steps': deepcopy(row['annotation']['steps'])}
        good['steps'][0]['desc'] = GOOD
        def result(obj, finish='stop'):
            text = obj if isinstance(obj, str) else json.dumps(obj)
            return core.result_record(row, raw(row['custom_id'], text, finish), LABELS, out)
        accepted = result(good)
        self.assertTrue(accepted['resolved'])
        self.assertEqual(accepted['annotation']['segments'], row['annotation']['segments'])
        for mutate in ('action', 'id', 'unflagged', 'count', 'order', 'extra_step_key'):
            bad = deepcopy(good)
            if mutate == 'action': bad['steps'][0]['action'] = LABELS[5]
            if mutate == 'id': bad['steps'][0]['step_id'] = 2
            if mutate == 'unflagged': bad['steps'][1]['desc'] = 'Verify the proposed result.'
            if mutate == 'count': bad['steps'].pop()
            if mutate == 'order': bad['steps'].reverse()
            if mutate == 'extra_step_key': bad['steps'][0]['explanation'] = 'extra'
            with self.subTest(mutate=mutate):
                checked = result(bad)
                self.assertFalse(checked['resolved'])
                self.assertTrue(checked['repair_guard_errors'])
        for text in ('```json\n{}\n```', '{"steps":[],"steps":[]}', '{"steps": NaN}',
                     json.dumps({'status': 'ok', **good})):
            self.assertTrue(result(text)['structure_errors'])
        for desc, error in [('Derive a polynomial expression.', 'forbidden_terms'),
                            ('Derive 2 candidate values.', 'formula_or_number'),
                            ('Verify the model using the available relations.', 'narrator_reference'),
                            ('Derive a result. Verify it.', 'single_sentence'),
                            (' '.join(['Evaluate']*51)+'.', 'word_count')]:
            bad = deepcopy(good)
            bad['steps'][0]['desc'] = desc
            self.assertIn(error, [e['code'] for e in result(bad)['description_errors']])
        self.assertFalse(result(good, 'length')['resolved'])

    def test_streaming_report_preserves_full_reply_and_resume_skips_completed(self):
        out, plan = self.prepare(count=3, thinking=False)
        client = Client()
        cli.run(out, plan, 2, lambda: None, client=client)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(client.calls[0]['extra_body'], {'enable_thinking': False})
        cli.run(out, plan, 2, lambda: None, client=client)
        self.assertEqual(len(client.calls), 3)
        summary = read_json(out / 'report/summary.json')
        self.assertEqual(summary['repaired'], 3)
        rows = list(iter_jsonl(out / 'report/predictions.jsonl'))
        for row in rows:
            self.assertEqual(row['reasoning_content'], 'Complete provider reasoning.')
            self.assertEqual(row['usage']['total_tokens'], 333)
            self.assertEqual(json.loads(row['content']), row['returned_steps_object'])
            self.assertTrue((out / row['raw_response']['attempt_directory'] / 'chunks.jsonl').exists())
        document = (out / 'report/report.html').read_text(encoding='utf-8')
        self.assertIn('Complete provider reasoning.', document)
        self.assertIn('Full reference solution', document)
        self.assertNotIn('<script>test</script>', document)
        self.assertIn('&lt;script&gt;test&lt;/script&gt;', document)
        self.assertEqual(len(list(iter_jsonl(out / 'report/repaired_annotations.jsonl'))), 3)

    def test_http_rejection_stops_after_first_selected_question_and_is_not_retried(self):
        out, plan = self.prepare(count=4, thinking=False)
        client = Client(status=400)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
            cli.run(out, plan, 2, lambda: None, client=client)
        self.assertEqual(len(client.calls), 1)
        summary = read_json(out / 'report/summary.json')
        self.assertEqual(summary['api_error_questions'], 1)
        self.assertEqual(summary['pending'], 3)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
            cli.run(out, plan, 2, lambda: None, client=client)
        self.assertEqual(len(client.calls), 1)

    def test_truncated_reply_remains_invalid_and_full_partial_content_is_retained(self):
        out, plan = self.prepare(count=1)
        cli.run(out, plan, 1, lambda: None, client=Client(finish='length'))
        result = next(iter_jsonl(out / 'report/predictions.jsonl'))
        self.assertFalse(result['resolved'])
        self.assertIsNotNone(result['returned_steps_object'])
        failed, plan2 = self.prepare('disconnected', count=1)
        cli.run(failed, plan2, 1, lambda: None, client=Client(fail_midstream=True))
        result = next(iter_jsonl(failed / 'report/predictions.jsonl'))
        self.assertFalse(result['resolved'])
        self.assertEqual(result['reasoning_content'], 'Complete provider reasoning.')
        self.assertIsNotNone(result['returned_steps_object'])
        self.assertEqual(read_json(failed / 'report/summary.json')['api_error_questions'], 1)

    def test_interrupt_and_resume_keep_saved_results(self):
        out, plan = self.prepare(count=2)
        client = Client()
        # Leave one completed response, representing a stop before the next request was launched.
        request = next(iter_jsonl(out / 'setup/requests.jsonl'))
        cli.pilot_one(out, request, client, read_json(out / 'setup/config.json'), lambda: None, retries=1)
        sha = file_hash(out / 'raw' / f'{request["custom_id"]}.json')
        report(out, plan)
        self.assertEqual(read_json(out / 'report/summary.json')['pending'], 1)
        cli.run(out, plan, 1, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(sha, file_hash(out / 'raw' / f'{request["custom_id"]}.json'))

    def test_midstream_interrupt_retains_chunks_and_restarts_only_unfinished_request(self):
        out, plan = self.prepare(count=1)
        client = Client()
        calls = 0
        def stop_after_one_chunk():
            nonlocal calls
            calls += 1
            if calls == 3:  # request start, first chunk, then stop before recording second chunk
                raise SystemExit(130)
        with self.assertRaises(SystemExit):
            cli.run(out, plan, 1, stop_after_one_chunk, client=client)
        self.assertEqual(len(list((out / 'raw').glob('*.json'))), 0)
        chunks = list((out / 'attempts').rglob('chunks.jsonl'))
        self.assertEqual(len(chunks), 1)
        saved = chunks[0].read_bytes()
        self.assertIn(b'Complete provider reasoning.', saved)
        self.assertEqual(read_json(out / 'report/summary.json')['pending'], 1)
        cli.run(out, plan, 1, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(chunks[0].read_bytes(), saved)
        self.assertEqual(len(list((out / 'attempts').rglob('chunks.jsonl'))), 2)
        self.assertEqual(read_json(out / 'report/summary.json')['repaired'], 1)

    def test_cli_prepare_and_report_are_offline(self):
        out = self.root / 'cli'
        args = ['repair_forbidden_pilot.py', 'prepare', '--source', str(self.source), '--out', str(out),
                '--count', '2', '--thinking', 'off']
        with patch.object(cli, 'make_client', side_effect=AssertionError('Offline commands must not call the API')):
            with patch('sys.argv', args):
                cli.main()
            with patch('sys.argv', ['repair_forbidden_pilot.py', 'report', '--out', str(out)]):
                cli.main()
        self.assertEqual(read_json(out / 'report/summary.json')['pending'], 2)


if __name__ == '__main__':
    unittest.main()
