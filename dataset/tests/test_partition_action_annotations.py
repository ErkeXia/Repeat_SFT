"""Offline acceptance-rule and dataset partition tests; no API or model downloads."""
import json
import unittest
from unittest.mock import patch

from dataset import action_annotation as a, action_annotation_api as api
from dataset.action_annotation_validation import RELAXED, validate_annotation, validation_rules
from dataset.partition_action_annotations import main, partition, recheck
from dataset.tests import test_action_annotation as fixtures
from dataset.tests.test_action_annotation import LABELS, annotation, raw
from recipe.common import file_hash, iter_jsonl, read_json, write_jsonl


class PartitionTests(unittest.TestCase):
    setUp = fixtures.AnnotationTests.setUp

    def source_job(self):
        job = self.root / 'recheck'
        plan = a.prepare(job, self.source, 'batch', count=12, expected=12,
                         config_path=self.config_path, annotation_schema=RELAXED)
        rows = list(iter_jsonl(job / 'setup/samples.jsonl'))
        records = {}
        for i, row in enumerate(rows):
            obj = annotation()
            if i:
                obj['steps'][0]['desc'] = 'Review the problem.'
            if i == 2:
                obj['steps'][0]['desc'] = 'Examine THE PROBLEM and reconsider the problem.'
            if i == 3:
                obj['steps'][0]['desc'] = 'Compare the problem with a quadratic representation.'
            if i == 4:
                obj['steps'][0]['desc'] = 'Ask the solver to verify the problem.'
            if i == 5:
                obj['steps'][0]['desc'] = 'Ask the model to inspect the problem and the denominator.'
            if i == 8:
                obj = {'status': 'unresolved', 'unresolved_reason': 'Insufficient reasoning retained.',
                       'steps': [], 'segments': []}
            if i == 10:
                obj['steps'][0]['action'] = 'Invented label'
            if i == 11:
                obj['steps'][0]['desc'] = 'Review the problem ' + 'available ' * 48 + 'relations.'
            result = raw(row['custom_id'], json.dumps(obj), finish='length' if i == 7 else 'stop')
            if i == 6:
                result['response']['status_code'] = 500
                result['error'] = {'message': 'Provider failed'}
            records[row['custom_id']] = result
        for part in plan['parts']:
            write_jsonl(job / 'downloads' / part['name'] / 'output.jsonl', [records[cid] for cid in part['ids']])
        a.report(job)
        predictions = list(iter_jsonl(job / 'report/predictions.jsonl'))
        guarded = predictions[9]
        msg = 'Repair changed protected fields: action was modified'
        guarded['repair_guard_errors'] = [msg]
        guarded['structure_errors'].append(msg)
        guarded['validation_errors'].append(msg)
        guarded.update(automated_valid=False, resolved=False, structurally_valid=False, description_repair_eligible=False)
        write_jsonl(job / 'report/predictions.jsonl', predictions)
        return job, predictions

    def test_only_the_problem_is_relaxed_and_old_rules_are_unchanged(self):
        obj = annotation()
        obj['steps'][0]['desc'] = 'Ask the solver, the model and the author to inspect THE PROBLEM.'
        old = validate_annotation(json.dumps(obj), LABELS, schema=RELAXED)
        new = validate_annotation(json.dumps(obj), LABELS, schema=RELAXED, allow_problem=True)
        self.assertEqual(old['description_errors'][0]['found'], ['the solver', 'the model', 'the author', 'THE PROBLEM'])
        self.assertEqual(new['description_errors'][0]['found'], ['the solver', 'the model', 'the author'])
        self.assertFalse(validation_rules(RELAXED)['allow_the_problem'])
        self.assertTrue(validation_rules(RELAXED, allow_problem=True)['allow_the_problem'])
        obj['steps'][0]['desc'] = 'Review the problem.'
        self.assertTrue(validate_annotation(json.dumps(obj), LABELS, schema=RELAXED)['description_errors'])
        self.assertFalse(validate_annotation(json.dumps(obj), LABELS, schema=RELAXED, allow_problem=True)['description_errors'])

    def test_partition_conserves_questions_preserves_text_and_excludes_other_errors(self):
        job, predictions = self.source_job()
        original_files = {p: file_hash(p) for p in job.rglob('*') if p.is_file()}
        out = self.root / 'partition'
        with patch.object(api, 'make_client', side_effect=AssertionError('No API calls')):
            summary = partition(job, out, expected_count=12)
        self.assertEqual(summary['already_valid'], 1)
        self.assertEqual(summary['newly_accepted_the_problem'], 2)
        self.assertEqual(summary['usable_total'], 3)
        self.assertEqual(summary['remaining_total'], 9)
        self.assertEqual(summary['remaining_groups'], {'forbidden_only': 1, 'forbidden_and_other_description': 1,
                         'other_description': 2, 'api_or_structure': 4, 'unresolved': 1})
        self.assertEqual(summary['remaining_narrator_reference_question_counts'], {'the solver': 1, 'the model': 1})
        usable = list(iter_jsonl(out / 'usable_annotations.jsonl'))
        remaining = list(iter_jsonl(out / 'remaining.jsonl'))
        self.assertEqual(len(list(iter_jsonl(out / 'accepted_the_problem.jsonl'))), 2)
        self.assertEqual(len({r['custom_id'] for r in usable + remaining}), 12)
        by_id = {r['custom_id']: r for r in predictions}
        for r in usable:
            old = by_id[r['custom_id']]
            for field in ('question', 'response', 'content'):
                self.assertEqual(r[field], old[field])
            self.assertEqual(r['steps'], old['annotation']['steps'])
            self.assertEqual(r['segments'], old['annotation']['segments'])
        groups = [r for p in (out / 'remaining_by_reason').glob('*.jsonl') for r in iter_jsonl(p)]
        self.assertEqual({r['custom_id'] for r in groups}, {r['custom_id'] for r in remaining})
        self.assertEqual(len(groups), len(remaining))
        self.assertEqual({p: file_hash(p) for p in original_files}, original_files)

    def test_api_truncation_and_repair_guard_are_not_waived(self):
        _, records = self.source_job()
        for i in (6, 7, 9, 10):
            result = recheck(records[i], LABELS)
            self.assertFalse(result['resolved'])
            self.assertEqual(result['partition_group'], 'api_or_structure')
            self.assertTrue(result['structure_errors'])
        self.assertIn('word_count', {e['code'] for e in recheck(records[11], LABELS)['description_errors']})
        self.assertIn('forbidden_terms', {e['code'] for e in recheck(records[3], LABELS)['description_errors']})

    def test_existing_snapshot_is_reused_and_changed_inputs_are_not_overwritten(self):
        job, records = self.source_job()
        out = self.root / 'partition'
        first = partition(job, out, expected_count=12)
        hashes = {p: file_hash(p) for p in out.rglob('*') if p.is_file()}
        self.assertEqual(partition(job, out, expected_count=12), first)
        self.assertEqual({p: file_hash(p) for p in hashes}, hashes)
        records[0]['returned_model'] = 'changed'
        write_jsonl(job / 'report/predictions.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            partition(job, out, expected_count=12)
        self.assertEqual({p: file_hash(p) for p in hashes}, hashes)

    def test_rejects_duplicates_missing_records_and_mismatched_text(self):
        job, records = self.source_job()
        path = job / 'report/predictions.jsonl'
        for name, bad in [('duplicate', records + records[:1]), ('missing', records[:-1])]:
            write_jsonl(path, bad)
            out = self.root / name
            with self.assertRaises(ValueError):
                partition(job, out, expected_count=12)
            self.assertFalse(out.exists())
        records[0]['response'] = 'A different solution'
        write_jsonl(path, records)
        with self.assertRaisesRegex(ValueError, 'mismatched report question'):
            partition(job, self.root / 'mismatched', expected_count=12)

    def test_cli_is_offline_and_default_requires_full_5000_parent(self):
        job, _ = self.source_job()
        out = self.root / 'cli'
        with self.assertRaisesRegex(ValueError, 'Expected 5000'):
            partition(job, out)
        with patch('sys.argv', ['partition_action_annotations.py', '--job', str(job), '--out', str(out),
                                '--expected-count', '12']), \
             patch.object(api, 'make_client', side_effect=AssertionError('No API calls')):
            main()
        self.assertEqual(read_json(out / 'summary.json')['usable_total'], 3)
        with self.assertRaisesRegex(ValueError, 'separate output'):
            partition(job, job, expected_count=12)


if __name__ == '__main__':
    unittest.main()
