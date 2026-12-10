"""Offline revalidation/repair regression tests; fake Batch client, no API credentials."""
import json
import unittest
from unittest.mock import patch

from dataset import action_annotation as a, action_annotation_api as api
from dataset import action_annotation_repair as repair
from dataset.action_annotation_revalidate import revalidate
from dataset.action_annotation_validation import RELAXED, SEGMENTS, validate_annotation
from dataset.tests import test_action_annotation as fixtures
from dataset.tests.test_action_annotation import BatchClient, LABELS, QUOTES, annotation, raw
from recipe.common import file_hash, iter_jsonl, read_json

GOOD = annotation()['steps'][0]['desc']
BAD = GOOD.replace('available relations', 'quadratic denominator')


class RevalidationTests(unittest.TestCase):
    setUp = fixtures.AnnotationTests.setUp
    prepare = fixtures.AnnotationTests.prepare

    def completed(self, factory=None):
        source, plan = self.prepare()
        positions = {r['custom_id']: i for i, r in enumerate(iter_jsonl(source / 'setup/samples.jsonl'))}
        def generate(request):
            cid = request['custom_id']
            if request['body']['messages'][1]['role'] == 'assistant':
                obj = json.loads(request['body']['messages'][1]['content'])
                for s in obj['steps']:
                    if s['desc'] == BAD: s['desc'] = GOOD
                return raw(cid, json.dumps(obj))
            return factory(positions[cid], cid) if factory else raw(cid)
        client = BatchClient(request_to_raw=generate)
        api.run_batch(source, lambda: None, client=client)
        return source, plan, client

    def test_relaxed_quotes_optional_and_nonempty_desc_up_to_fifty_words(self):
        obj = annotation()
        obj['segments'][0]['start_quote'] = 'not in original'
        obj['segments'][1]['start_quote'] = ' '.join(['long'] * 60)
        obj['steps'][0]['desc'] = 'Review the derivation.'
        obj['steps'][1]['desc'] = 'Inspect ' + ' '.join(['available'] * 48) + ' alternatives.'
        old = validate_annotation(json.dumps(obj), LABELS, ' '.join(QUOTES), SEGMENTS)
        self.assertTrue(old['structure_errors'])
        self.assertTrue(old['description_errors'])
        new = validate_annotation(json.dumps(obj), LABELS, ' '.join(QUOTES), RELAXED)
        self.assertEqual(new['structure_errors'], [])
        self.assertEqual(new['description_errors'], [])
        obj.pop('segments')
        self.assertEqual(validate_annotation(json.dumps(obj), LABELS, '', RELAXED)['structure_errors'], [])
        obj['steps'][1]['desc'] = 'Inspect ' + ' '.join(['available'] * 49) + ' alternatives.'
        errors = validate_annotation(json.dumps(obj), LABELS, '', RELAXED)['description_errors']
        self.assertEqual(errors[0]['code'], 'word_count')
        self.assertEqual(errors[0]['maximum'], 50)
        obj['steps'][1]['desc'] = ''
        self.assertTrue(validate_annotation(json.dumps(obj), LABELS, '', RELAXED)['description_errors'])

    def test_offline_import_new_counts_only_flagged_repairs_and_immutable_source(self):
        def original(i, cid):
            obj = annotation()
            if i in (0, 1): obj['segments'][0]['start_quote'] = 'An absent quote.'
            if i == 1: obj['steps'][0]['desc'] = BAD
            if i == 2: obj['steps'][0]['desc'] = 'Inspect ' + ' '.join(['available'] * 35) + ' alternatives.'
            if i == 3: obj['steps'][0]['desc'] = 'Review the derivation.'
            if i == 4: obj['steps'][0]['action'] = 'invented'
            return raw(cid, json.dumps(obj), 'length' if i == 5 else 'stop')
        source, _, client = self.completed(original)
        source_hashes = {p: file_hash(p) for p in source.rglob('*') if p.is_file()}
        out = self.root / 'relaxed'
        with patch.object(api, 'make_client', side_effect=AssertionError('Offline means no API')):
            plan = revalidate(source, out)
            first = a.report(out)
        self.assertEqual(plan['revalidation']['old_invalid'], 6)
        self.assertEqual(plan['revalidation']['new_invalid'], 3)
        self.assertEqual(plan['revalidation']['became_valid'], 3)
        self.assertEqual(first['description_repair']['initial_description_only_failed'], 1)
        self.assertEqual(len(list(iter_jsonl(out / 'setup/imported_results.jsonl'))), 12)
        before = client.creates
        repair.run_description_repairs(out, lambda: None, client=client)
        self.assertEqual(client.creates, before + 1)
        final = a.report(out)
        self.assertEqual(final['invalid'], 2)
        self.assertEqual(final['description_repair']['repaired_questions'], 1)
        req = next(iter_jsonl(out / 'repairs/round-01/setup/requests/part-0001.jsonl'))
        self.assertIn('at most 50', req['body']['messages'][0]['content'])
        self.assertNotIn('of 12-22', req['body']['messages'][0]['content'])
        self.assertIn('quadratic', req['body']['messages'][-1]['content'])
        self.assertEqual({p: file_hash(p) for p in source_hashes}, source_hashes)
        predictions = list(iter_jsonl(out / 'report/predictions.jsonl'))
        repaired = next(r for r in predictions if r['row_index'] == 1)
        self.assertEqual(repaired['annotation']['segments'][0]['start_quote'], 'An absent quote.')
        self.assertEqual(repaired['annotation']['steps'][0]['action'], LABELS[0])
        self.assertEqual(len(repaired['annotation']['steps']), 3)
        before = client.creates, client.uploads, client.downloads
        repair.run_description_repairs(out, lambda: None, client=client)
        self.assertEqual((client.creates, client.uploads, client.downloads), before)
        self.assertEqual(revalidate(source, out)['job_id'], plan['job_id'])

    def test_revalidation_cannot_send_original_batch_and_tampering_is_detected(self):
        source, _, client = self.completed()
        out = self.root / 'relaxed'
        revalidate(source, out)
        before = client.creates
        with self.assertRaisesRegex(ValueError, 'repair-descriptions'):
            api.run_batch(out, lambda: None, client=client)
        self.assertEqual(client.creates, before)
        with (out / 'setup/imported_results.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'Frozen file'):
            a.report(out)
        with self.assertRaisesRegex(ValueError, 'separate sibling'):
            revalidate(source, source)

    def test_reuse_completed_old_repairs_and_count_separately_from_new_repairs(self):
        def original(i, cid):
            obj = annotation()
            if i == 0: obj['steps'][0]['desc'] = BAD
            return raw(cid, json.dumps(obj))
        source, _, client = self.completed(original)
        repair.run_description_repairs(source, lambda: None, client=client)
        out = self.root / 'relaxed'
        plan = revalidate(source, out)
        self.assertEqual(plan['revalidation']['original_first_pass_invalid'], 1)
        self.assertEqual(plan['revalidation']['old_invalid'], 0)
        self.assertEqual(plan['revalidation']['already_saved_repair_questions'], 1)
        before = client.creates
        repair.run_description_repairs(out, lambda: None, client=client)
        self.assertEqual(client.creates, before)
        self.assertEqual(a.report(out)['description_repair']['repaired_questions'], 0)

    def test_lost_old_submission_collected_without_creating_then_reused(self):
        def original(i, cid):
            obj = annotation()
            if i == 0: obj['steps'][0]['desc'] = BAD
            return raw(cid, json.dumps(obj))
        source, _, client = self.completed(original)
        client.fail_after_create = True
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            repair.run_description_repairs(source, lambda: None, client=client)
        blocked = self.root / 'before-collection'
        revalidate(source, blocked)
        self.assertEqual(len(a.report(blocked)['revalidation']['unsettled_source_repairs']), 1)
        before = client.creates, client.uploads
        with self.assertRaisesRegex(RuntimeError, 'No new repair'):
            repair.run_description_repairs(blocked, lambda: None, client=client)
        self.assertTrue(api.collect_existing(source, lambda: None, client=client))
        self.assertEqual((client.creates, client.uploads), before)
        out = self.root / 'after-collection'
        plan = revalidate(source, out)
        self.assertEqual(plan['revalidation']['unsettled_source_repairs'], [])
        self.assertEqual(plan['revalidation']['new_invalid'], 0)

    def test_zero_lookup_does_not_automatically_resubmit(self):
        def original(i, cid):
            obj = annotation()
            if i == 0: obj['steps'][0]['desc'] = BAD
            return raw(cid, json.dumps(obj))
        source, _, client = self.completed(original)
        with patch.object(client.batches, 'create', side_effect=TimeoutError('No response')):
            with self.assertRaisesRegex(RuntimeError, 'intent saved'):
                repair.run_description_repairs(source, lambda: None, client=client)
        before = client.creates, client.uploads
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            api.collect_existing(source, lambda: None, client=client)
        api.collect_existing(source, lambda: None, client=client,
                             confirm_unsubmitted=['repairs/round-01/part-0001'])
        self.assertEqual((client.creates, client.uploads), before)
        out = self.root / 'after-confirmed-empty'
        self.assertEqual(revalidate(source, out)['revalidation']['unsettled_source_repairs'], [])
        repair.run_description_repairs(out, lambda: None, client=client)
        self.assertEqual(a.report(out)['resolved'], 12)

    def test_adopt_existing_old_repair_without_listing_or_new_submission(self):
        def original(i, cid):
            obj = annotation()
            if i == 0: obj['steps'][0]['desc'] = BAD
            return raw(cid, json.dumps(obj))
        source, _, client = self.completed(original)
        client.fail_after_create = True
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            repair.run_description_repairs(source, lambda: None, client=client)
        before = client.creates, client.uploads
        remote_id = f'batch-{client.creates}'
        with patch.object(client.batches, 'list', side_effect=AssertionError('No listing needed')):
            api.collect_existing(source, lambda: None, client=client,
                                 adopts={'repairs/round-01/part-0001': remote_id})
        self.assertEqual((client.creates, client.uploads), before)
        self.assertEqual(revalidate(source, self.root / 'adopted')['revalidation']['new_invalid'], 0)

    def test_relaxed_repairs_still_reject_deletion_of_original_segments(self):
        def original(i, cid):
            obj = annotation()
            if i == 0:
                obj['steps'][0]['desc'] = BAD
                obj['segments'][0]['start_quote'] = 'An absent quote.'
            return raw(cid, json.dumps(obj))
        source, _, _ = self.completed(original)
        out = self.root / 'relaxed'
        revalidate(source, out)
        calls = []
        def edit(request):
            obj = json.loads(request['body']['messages'][1]['content'])
            self.assertIn('segments', obj)
            calls.append(request)
            obj['steps'][0]['desc'] = GOOD
            if len(calls) == 1: obj.pop('segments')
            return raw(request['custom_id'], json.dumps(obj))
        repair.run_description_repairs(out, lambda: None, client=BatchClient(request_to_raw=edit))
        summary = a.report(out)['description_repair']
        self.assertEqual(summary['rejected_structure_changes'], 1)
        self.assertEqual(summary['repaired_questions'], 1)

    def test_import_requires_original_results_downloaded_and_cli_is_offline(self):
        source, _ = self.prepare()
        with self.assertRaisesRegex(ValueError, 'terminal status'):
            revalidate(source, self.root / 'not-ready')
        api.run_batch(source, lambda: None, client=BatchClient())
        from dataset.annotate_actions import main
        out = self.root / 'cli-view'
        with patch('sys.argv', ['annotate_actions.py', 'revalidate', '--job', str(source), '--out', str(out)]), \
             patch.object(api, 'make_client', side_effect=AssertionError('Unexpected API')):
            main()
        self.assertEqual(read_json(out / 'report/summary.json')['resolved'], 12)


if __name__ == '__main__':
    unittest.main()
