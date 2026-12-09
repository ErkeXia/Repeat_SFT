"""Offline end-to-end repair tests: no network, credentials or model downloads."""
from copy import deepcopy
import json
from pathlib import Path
import signal
import unittest
from unittest.mock import patch

from dataset import action_annotation as a, action_annotation_api as api
from dataset import action_annotation_repair as repair
from dataset.action_annotation_validation import SEGMENTS, LEGACY, repair_guard, validate_annotation
from dataset.tests import test_action_annotation as fixtures
from dataset.tests.test_action_annotation import BatchClient, LABELS, QUOTES, annotation, raw
from recipe.common import file_hash, iter_jsonl, read_json, write_json

GOOD = annotation()['steps'][0]['desc']
BAD = GOOD.replace('available relations', 'quadratic denominator')


class RepairTests(unittest.TestCase):
    setUp = fixtures.AnnotationTests.setUp
    prepare = fixtures.AnnotationTests.prepare

    def job_client(self, initial=None, fix=None):
        job, plan = self.prepare()
        rows = list(iter_jsonl(job / 'setup/samples.jsonl'))
        positions = {r['custom_id']: i for i, r in enumerate(rows)}
        repair_requests = []
        def factory(request):
            messages = request['body']['messages']
            cid = request['custom_id']
            if messages[1]['role'] == 'assistant':
                repair_requests.append(request)
                obj = json.loads(messages[1]['content'])
                if fix:
                    obj = fix(obj, len(repair_requests), request)
                else:
                    for step in obj['steps']:
                        if step['desc'] != GOOD: step['desc'] = GOOD
                return raw(cid, json.dumps(obj))
            obj = annotation()
            if initial:
                return initial(positions[cid], obj, cid)
            if positions[cid] == 0: obj['steps'][0]['desc'] = BAD
            return raw(cid, json.dumps(obj))
        return job, plan, BatchClient(request_to_raw=factory), repair_requests

    def test_complete_fewshots_pass_new_schema_and_no_one_step_normal_example(self):
        text = (a.PROMPTS / 'system_prompt.txt').read_text(encoding='utf-8')
        self.assertIn('Do not merge distinct episodes solely to meet a step-count target.', text)
        self.assertNotIn('(hard maximum: 10 steps)', text)
        footer = text.split('OUTPUT FORMAT\n', 1)[1]
        self.assertIn('complete Output JSON objects', footer)
        self.assertNotIn('"step_id": 1', footer)
        for example in text.split('[FEW-SHOT EXAMPLE ')[1:]:
            source, answer = example.split('Output JSON:', 1)
            reference = source.split('Input Reference Solution:', 1)[1].strip()
            obj, _ = json.JSONDecoder().raw_decode(answer.lstrip())
            result = validate_annotation(json.dumps(obj), LABELS, reference, SEGMENTS)
            self.assertEqual(result['structure_errors'], [])
            self.assertEqual(result['description_errors'], [])

    def test_more_than_ten_steps_is_valid_and_anchors_are_checked(self):
        obj = annotation()
        obj['steps'] = [dict(obj['steps'][0], step_id=i) for i in range(1, 13)]
        obj['segments'] = [{'step_id': i, 'start_quote': f'Begin distinct episode number {i} now.'}
                           for i in range(1, 13)]
        reference = ' '.join(s['start_quote'] for s in obj['segments'])
        self.assertFalse(a.validate_content(json.dumps(obj), LABELS, reference, SEGMENTS)[1])
        obj['segments'][1]['start_quote'] = obj['segments'][0]['start_quote']
        self.assertTrue(a.validate_content(json.dumps(obj), LABELS, reference, SEGMENTS)[1])
        obj['segments'].pop()
        self.assertTrue(a.validate_content(json.dumps(obj), LABELS, reference, SEGMENTS)[1])

    def test_unresolved_segments_and_legacy_schema(self):
        obj = {'status': 'unresolved', 'unresolved_reason': 'Only a direct result is retained.',
               'segments': [], 'steps': []}
        self.assertFalse(a.validate_content(json.dumps(obj), LABELS, '', SEGMENTS)[1])
        old = annotation(); old.pop('segments')
        old['steps'][0]['desc'] = BAD  # Newly listed words do not retroactively reject v1 runs.
        self.assertFalse(a.validate_content(json.dumps(old), LABELS, schema=LEGACY)[1])
        self.assertTrue(a.validate_content(json.dumps(old), LABELS, schema=SEGMENTS)[1])

    def test_legacy_frozen_job_without_schema_keeps_old_validation(self):
        job, plan = self.prepare(prompt_dir=a.ROOT / 'dataset/prompts/actions15-qwen37-v1')
        plan.pop('annotation_schema')
        plan.pop('description_repair_max_rounds')
        write_json(job / 'setup/manifest.json', plan)
        def original_output(request):
            obj = annotation(); obj.pop('segments')
            return raw(request['custom_id'], json.dumps(obj))
        client = BatchClient(request_to_raw=original_output)
        api.run_batch(job, lambda: None, client=client)
        summary = a.report(job)
        self.assertEqual(summary['resolved'], 12)
        self.assertFalse(summary['description_repair']['enabled'])

    def test_all_forbidden_terms_and_exact_steps_are_reported(self):
        obj = annotation(); obj['steps'][1]['desc'] = BAD
        r = a.response_record(raw('x', json.dumps(obj)), LABELS, ' '.join(QUOTES), SEGMENTS)
        self.assertTrue(r['description_repair_eligible'])
        errors = r['description_errors']
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]['step_id'], 2)
        self.assertEqual(errors[0]['found'], ['quadratic', 'denominator'])
        self.assertEqual(r['structure_errors'], [])

    def test_repair_guard_protects_everything_except_flagged_descriptions(self):
        original = annotation(); original['steps'][0]['desc'] = BAD
        fixed = deepcopy(original); fixed['steps'][0]['desc'] = GOOD
        self.assertFalse(repair_guard(original, fixed, {1}))
        for change in ('action', 'anchor', 'unflagged', 'count', 'id', 'status', 'extra'):
            obj = deepcopy(fixed)
            if change == 'action': obj['steps'][0]['action'] = LABELS[4]
            if change == 'anchor': obj['segments'][0]['start_quote'] = QUOTES[1]
            if change == 'unflagged': obj['steps'][1]['desc'] = GOOD.replace('Evaluate', 'Inspect')
            if change == 'count': obj['steps'].pop()
            if change == 'id': obj['steps'][0]['step_id'] = 4
            if change == 'status': obj['status'] = 'unresolved'
            if change == 'extra': obj['extra'] = 'not allowed'
            with self.subTest(change=change):
                self.assertTrue(repair_guard(original, obj, {1}))

    def test_only_description_errors_are_repaired_with_counts_and_originals_preserved(self):
        def initial(i, obj, cid):
            if i == 0: obj['steps'][0]['desc'] = BAD
            if i == 1: obj['steps'][1]['desc'] = 'Compute the result.'
            if i == 2: obj.pop('segments')
            if i == 3: obj['steps'][0]['action'] = 'invented'
            return raw(cid, json.dumps(obj), 'length' if i == 4 else 'stop')
        job, plan, client, requests = self.job_client(initial)
        api.run_batch(job, lambda: None, client=client)
        originals = {p: file_hash(p) for p in (job / 'downloads').glob('*/*.jsonl')}
        repair.run_description_repairs(job, lambda: None, client=client)
        counts = read_json(job / 'report/summary.json')['description_repair']
        self.assertEqual(counts['initial_invalid'], 5)
        self.assertEqual(counts['initial_description_only_failed'], 2)
        self.assertEqual(counts['initial_structural_or_api_failed'], 3)
        self.assertEqual(counts['repaired_questions'], 2)
        self.assertEqual(counts['remaining_description_failed'], 0)
        self.assertEqual(len(requests), 2)
        self.assertTrue(any('quadratic' in r['body']['messages'][-1]['content'] for r in requests))
        self.assertTrue(any('word_count' in r['body']['messages'][-1]['content'] for r in requests))
        self.assertEqual({p: file_hash(p) for p in originals}, originals)
        self.assertEqual(read_json(job / 'report/summary.json')['resolved'], 9)
        self.assertEqual(len(list(iter_jsonl(job / 'report/description_failures_initial.jsonl'))), 2)
        before = client.creates, client.uploads, client.downloads
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual((client.creates, client.uploads, client.downloads), before)
        self.assertEqual(a.report(job)['description_repair']['repaired_questions'], 2)

    def test_two_round_limit_and_no_repeated_submission_after_exhaustion(self):
        job, plan, client, requests = self.job_client(fix=lambda obj, *_: obj)
        api.run_batch(job, lambda: None, client=client)
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(len(requests), 2)
        summary = read_json(job / 'report/summary.json')['description_repair']
        self.assertEqual(summary['repaired_questions'], 0)
        self.assertEqual(summary['remaining_description_only_failed'], 1)
        before = client.creates
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(client.creates, before)

    def test_structure_changing_repair_is_rejected_then_retry_uses_original(self):
        def fix(obj, attempt, _):
            self.assertEqual(obj['steps'][0]['action'], LABELS[0])
            obj['steps'][0]['desc'] = GOOD
            if attempt == 1: obj['steps'][0]['action'] = LABELS[4]
            return obj
        job, plan, client, _ = self.job_client(fix=fix)
        api.run_batch(job, lambda: None, client=client)
        repair.run_description_repairs(job, lambda: None, client=client)
        s = read_json(job / 'report/summary.json')['description_repair']
        self.assertEqual(s['rejected_structure_changes'], 1)
        self.assertEqual(s['repaired_questions'], 1)
        outcome = next(iter_jsonl(job / 'report/description_repair_outcomes.jsonl'))
        self.assertEqual([h['accepted'] for h in outcome['history']], [False, True])

    def test_second_round_receives_partial_fix_and_remaining_errors(self):
        def fix(obj, attempt, request):
            if attempt == 2:
                self.assertEqual(obj['steps'][0]['desc'], 'Compute the result.')
                self.assertIn('word_count', request['body']['messages'][-1]['content'])
                self.assertNotIn('forbidden_terms', request['body']['messages'][-1]['content'])
            obj['steps'][0]['desc'] = 'Compute the result.' if attempt == 1 else GOOD
            return obj
        job, plan, client, _ = self.job_client(fix=fix)
        api.run_batch(job, lambda: None, client=client)
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(a.report(job)['description_repair']['repaired_questions'], 1)

    def test_lost_repair_submission_resumes_without_new_paid_job(self):
        job, plan, client, _ = self.job_client()
        api.run_batch(job, lambda: None, client=client)
        client.fail_after_create = True
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            repair.run_description_repairs(job, lambda: None, client=client)
        created = client.creates
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(client.creates, created)
        self.assertEqual(a.report(job)['description_repair']['repaired_questions'], 1)

    def test_general_retry_report_includes_its_completed_description_repairs(self):
        def initial(i, obj, cid):
            return raw(cid, json.dumps(obj), 'length' if i == 0 else 'stop')
        job, plan, client, _ = self.job_client(initial)
        api.run_batch(job, lambda: None, client=client)
        row = next(iter_jsonl(job / 'setup/samples.jsonl'))
        retry = self.root / 'retry'
        a.prepare(retry, job / 'setup/samples.jsonl', 'batch', 1,
                  config_path=job / 'setup/config.json', prompt_dir=job / 'setup',
                  expected=12, parent=job.resolve(), selected_ids={row['custom_id']})
        def factory(request):
            obj = annotation()
            if request['body']['messages'][1]['role'] != 'assistant':
                obj['steps'][0]['desc'] = BAD
            return raw(request['custom_id'], json.dumps(obj))
        retry_client = BatchClient(request_to_raw=factory)
        api.run_batch(retry, lambda: None, client=retry_client)
        repair.run_description_repairs(retry, lambda: None, client=retry_client)
        self.assertEqual(a.report(job, [retry])['resolved'], 12)

    def test_repair_waits_for_all_original_parts_and_downloads(self):
        job, _, client, _ = self.job_client()
        with self.assertRaisesRegex(ValueError, 'terminal status'):
            repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(client.creates, 0)

    def test_cli_automatically_runs_repairs_after_original_batch(self):
        from dataset.annotate_actions import main
        job, _, client, requests = self.job_client()
        with patch('sys.argv', ['annotate_actions.py', 'batch', '--job', str(job), '--wait']), \
             patch.object(api, 'make_client', return_value=client):
            main()
        self.assertEqual(len(requests), 1)
        self.assertEqual(a.report(job)['description_repair']['repaired_questions'], 1)

    def test_nested_repair_lock_keeps_interrupt_resumable(self):
        job, _, client, _ = self.job_client()
        api.run_batch(job, lambda: None, client=client)
        def interrupt(target, check_stop, *args, **kwargs):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            check_stop()
        with patch.object(api, 'run_batch', side_effect=interrupt):
            with self.assertRaises(SystemExit):
                repair.run_description_repairs(job, lambda: None, client=client)
        self.assertTrue((job / 'repairs/round-01/setup/manifest.json').exists())
        repair.run_description_repairs(job, lambda: None, client=client)
        self.assertEqual(a.report(job)['description_repair']['repaired_questions'], 1)


if __name__ == '__main__':
    unittest.main()
