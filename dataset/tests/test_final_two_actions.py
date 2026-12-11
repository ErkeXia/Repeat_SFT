"""Offline tests of the two-case patch contract, source checks, merge and streaming resume."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import repair_final_two_actions as a
from dataset.tests.test_action_annotation import LABELS, Object, annotation, raw
from recipe.common import file_hash, iter_jsonl, read_json, write_json, write_jsonl

GOOD = 'Compare the complementary alternatives and retain the restriction required for the subsequent inference.'


class Client:
    def __init__(self, *, bad=False, disconnect=False, status=None):
        self.calls = []
        self.bad, self.disconnect, self.status = bad, disconnect, status
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if self.status:
            exc = RuntimeError('Request rejected')
            exc.status_code = self.status
            raise exc
        data = json.loads(kw['messages'][1]['content'].split('\n\n', 1)[1])
        text = json.dumps({'edits': [{'step_id': i, 'desc': 'Compare 2 alternatives modulo the required state.'
                                    if self.bad else GOOD} for i in data['allowed_step_ids']]})
        disconnect = self.disconnect
        class Stream:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def __iter__(self):
                yield Object(id='mock', model='qwen3.7-plus', choices=[{'index': 0, 'delta': {
                    'reasoning_content': 'Complete provider reasoning.'}, 'finish_reason': None}])
                yield Object(id='mock', choices=[{'index': 0, 'delta': {'content': text[:20]}, 'finish_reason': None}])
                yield Object(id='mock', choices=[{'index': 0, 'delta': {'content': text[20:]}, 'finish_reason': 'stop'}])
                if disconnect:
                    raise RuntimeError('stream disconnected after content')
                yield Object(choices=[], usage={'prompt_tokens': 123, 'completion_tokens': 45, 'total_tokens': 168})
        return Stream()


class FinalTwoTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.out = self.root / 'routed', self.root / 'final-two'
        self.valid = []
        for i in range(3):
            obj = annotation()
            self.valid.append({'custom_id': f'valid-{i}', 'question_id': f'valid-q-{i}', 'row_index': i,
                               'question': f'Question {i}', 'response': f'Reference {i}', **obj,
                               'content': json.dumps(obj), 'acceptance_group': 'initial_valid'})
        self.invalid = []
        for qid, spec in a.TARGETS.items():
            obj = annotation()
            if spec['row_index'] == 3437:
                obj['steps'][0]['desc'] = 'Translate condition 1 into a useful structural relation.'
                obj['steps'][1]['desc'] = 'Compare condition 2 with the available restrictions.'
            else:
                obj['steps'] += [{'step_id': i, 'action': LABELS[8], 'desc': GOOD} for i in (4, 5)]
                descs = ['Derive an algebraic relation for the remaining alternatives.',
                         'Compare the candidates modulo 2 to check compatibility.',
                         'Restrict the cases modulo 2 to exclude incompatible candidates.',
                         'Verify that the remaining case has offset 1.']
                for i, desc in enumerate(descs):
                    obj['steps'][i]['desc'] = desc
            cid = f'action-row-{spec["row_index"]}'
            text = json.dumps(obj)
            self.invalid.append({'custom_id': cid, 'question_id': qid, 'row_index': spec['row_index'],
                'question': 'Original question <script>quoted</script>', 'response': 'Full reference with 1 and 2 for context.',
                'annotation': obj, 'content': text, 'status': 'invalid', 'resolved': False,
                'route': 'formula_reannotation', 'raw_response': raw(cid, text)})
        self.save_source()

    def save_source(self, complete=True):
        # Model a source whose input snapshot covers both old valid and newly processed rows.
        write_jsonl(self.source / 'setup/previous_valid.jsonl', self.valid[:2])
        write_jsonl(self.source / 'setup/samples.jsonl', self.valid[2:]+self.invalid)
        write_json(self.source / 'setup/manifest.json', {'protocol': 'actions15-error-routing-v1',
            'job_id': 'source-job', 'total_questions': 5, 'questions': 3, 'labels': LABELS,
            'files': {name: file_hash(self.source / 'setup' / name)
                      for name in ('samples.jsonl', 'previous_valid.jsonl')}})
        files = {'valid_annotations.jsonl': self.valid, 'invalid_annotations.jsonl': self.invalid,
                 'pending_annotations.jsonl': []}
        for name, rows in files.items():
            write_jsonl(self.source / 'exports' / name, rows)
        write_json(self.source / 'exports/manifest.json', {'protocol': 'actions15-error-routed-valid-invalid-v1',
            'parent_job_id': 'source-job', 'complete': complete, 'questions': 5, 'valid_total': 3,
            'invalid_total': 2, 'pending_total': 0,
            'files': {name: file_hash(self.source / 'exports' / name) for name in files}})

    def prepare(self, **kw):
        return a.prepare(self.out, self.source, expected_count=5, **kw)

    def test_two_specific_requests_and_full_success_merge_preserve_protected_fields(self):
        before = file_hash(self.source / 'exports/valid_annotations.jsonl')
        plan = self.prepare()
        client = Client()
        a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)
        for call, source in zip(client.calls, self.invalid):
            self.assertTrue(call['stream'])
            payload = json.loads(call['messages'][1]['content'].split('\n\n', 1)[1])
            self.assertEqual(payload['current_annotation'], source['annotation'])
            self.assertEqual(payload['reference_context']['reference_solution'], source['response'])
            self.assertEqual(payload['allowed_step_ids'], [1, 2] if source['row_index'] == 3437 else [1, 2, 3, 4])
        valid = list(iter_jsonl(self.out / 'exports/valid_annotations.jsonl'))
        self.assertEqual(len(valid), 5)
        for old in self.valid:
            new = next(r for r in valid if r['custom_id'] == old['custom_id'])
            self.assertEqual({k: new[k] for k in old}, old)
        for old in self.invalid:
            new = next(r for r in valid if r['custom_id'] == old['custom_id'])
            candidate = json.loads(new['content'])
            allowed = [1, 2] if old['row_index'] == 3437 else [1, 2, 3, 4]
            self.assertFalse(a.repair_guard(old['annotation'], candidate, allowed))
            self.assertEqual(candidate['segments'], old['annotation']['segments'])
        records = list(iter_jsonl(self.out / 'report/predictions.jsonl'))
        self.assertTrue(all(r['reasoning_content'] == 'Complete provider reasoning.' for r in records))
        self.assertTrue(all(r['raw_response']['response']['body']['usage']['completion_tokens'] == 45 for r in records))
        self.assertEqual(len(list((self.out / 'attempts').rglob('chunks.jsonl'))), 2)
        page = (self.out / 'report/report.html').read_text(encoding='utf-8')
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertEqual(file_hash(self.source / 'exports/valid_annotations.jsonl'), before)
        a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)

    def test_patch_schema_rejects_missing_extra_duplicate_or_boolean_ids_and_extra_fields(self):
        original = self.invalid[0]['annotation']
        valid = {'edits': [{'step_id': i, 'desc': GOOD} for i in (1, 2)]}
        cases = [[], valid['edits'][:1], valid['edits']*2,
                 valid['edits']+[{'step_id': 3, 'desc': GOOD}],
                 [{'step_id': True, 'desc': GOOD}, valid['edits'][1]],
                 [{**valid['edits'][0], 'action': LABELS[0]}, valid['edits'][1]]]
        for edits in cases:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                a.apply_patch_object(json.dumps({'edits': edits}), original, [1, 2])
        for text in ('```json\n'+json.dumps(valid)+'\n```', '{"edits":[],"edits":[]}', '{"edits":NaN}'):
            with self.assertRaises(ValueError):
                a.apply_patch_object(text, original, [1, 2])

    def test_invalid_patch_is_not_accepted_or_retried_and_all_reasons_are_retained(self):
        plan = self.prepare()
        client = Client(bad=True)
        a.run(self.out, plan, lambda: None, client=client)
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['valid_total'], summary['invalid_total'], summary['pending_total']), (3, 2, 0))
        self.assertEqual(summary['invalid_reason_question_counts'], {'formula_or_number': 2, 'forbidden_terms': 2})
        self.assertTrue(all(r['invalid_reasons'] for r in iter_jsonl(self.out / 'exports/invalid_annotations.jsonl')))
        a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)

    def test_interrupt_after_one_saved_answer_resumes_only_the_other(self):
        plan = self.prepare()
        client = Client()
        first = self.out / 'raw' / (self.invalid[0]['custom_id']+'.json')
        def check_stop():
            if first.exists():
                raise SystemExit(143)
        with self.assertRaises(SystemExit):
            a.run(self.out, plan, check_stop, client=client)
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['valid_total'], summary['pending_total']), (4, 1))
        sha = file_hash(first)
        a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(file_hash(first), sha)

    def test_partial_stream_is_preserved_and_cannot_be_accepted_as_valid(self):
        plan = self.prepare()
        client = Client(disconnect=True)
        a.run(self.out, plan, lambda: None, client=client)
        rows = list(iter_jsonl(self.out / 'report/predictions.jsonl'))
        self.assertTrue(all(r['content'].startswith('{"edits":') for r in rows))
        self.assertTrue(all(r['reasoning_content'] == 'Complete provider reasoning.' for r in rows))
        self.assertTrue(all(not r['resolved'] and r['invalid_reasons'] for r in rows))
        a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 2)

    def test_source_target_or_error_mismatch_and_pending_source_are_rejected(self):
        self.save_source(complete=False)
        with self.assertRaisesRegex(ValueError, 'completed'):
            self.prepare()
        self.invalid[0]['question_id'] = 'different-question'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'exactly the two'):
            self.prepare()
        self.invalid[0]['question_id'] = next(iter(a.TARGETS))
        obj = self.invalid[0]['annotation']
        obj['steps'][0]['desc'] = 'Translate condition 9 into a useful structural relation.'
        self.invalid[0]['content'] = json.dumps(obj)
        self.invalid[0]['raw_response'] = raw(self.invalid[0]['custom_id'], self.invalid[0]['content'])
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'errors differ'):
            self.prepare()

    def test_off_mode_frozen_inputs_and_offline_cli(self):
        argv = ['repair_final_two_actions.py', 'prepare', '--source', str(self.source), '--out', str(self.out),
                '--expected-count', '5', '--thinking', 'off']
        with patch.object(a, 'make_client', side_effect=AssertionError('No API in prepare/report')):
            with patch('sys.argv', argv):
                a.main()
            with patch('sys.argv', ['repair_final_two_actions.py', 'report', '--out', str(self.out)]):
                a.main()
        for req in iter_jsonl(self.out / 'setup/requests.jsonl'):
            self.assertFalse(req['body']['enable_thinking'])
            self.assertNotIn('thinking_budget', req['body'])
        plan = self.prepare(thinking=False)
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare(thinking=True)
        with (self.out / 'setup/system_prompt.txt').open('a') as f:
            f.write('changed')
        with self.assertRaisesRegex(ValueError, 'Frozen repair input changed'):
            a.load_plan(self.out)
        self.assertEqual(plan['questions'], 2)

    def test_api_parameter_rejection_stops_before_the_second_paid_call(self):
        plan = self.prepare()
        client = Client(status=400)
        with self.assertRaisesRegex(RuntimeError, 'API rejected'):
            a.run(self.out, plan, lambda: None, client=client)
        with self.assertRaisesRegex(RuntimeError, 'API rejected'):
            a.run(self.out, plan, lambda: None, client=client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(read_json(self.out / 'report/summary.json')['pending_total'], 1)


if __name__ == '__main__':
    unittest.main()
