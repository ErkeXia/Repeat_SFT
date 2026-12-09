"""Offline checks for reference identity, taxonomy mapping and preservation."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from dataset import build_action_calibration as builder
from recipe.common import digest, file_hash, iter_jsonl, read_json, write_jsonl
from recipe.data import adapt_sft


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        (builder.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=builder.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.out = self.root / 'source', self.root / 'out'
        self.taxonomy = read_json(builder.DEFAULT_TAXONOMY)
        self.samples = [adapt_sft({'question': f'Compute {i}+1.', 'answer': str(i + 1),
                                  'response': '<think>\n先尝试。 Derive once. Check once.\n</think>\n'
                                              f'Final Answer: \\boxed{{{i+1}}}', 'data_source': 'fixture'}, i)
                        for i in range(2)]
        self.annotations = [{'id': s['sample_id'], 'question_id': s['question_id'], 'row_index': s['row_index'],
                             'steps': [{'step_id': 1, 'open_action': ' Case   Decomposition ', 'desc': 'Split alternatives.'},
                                       {'step_id': 2, 'open_action': 'CASE\tEVALUATION', 'desc': 'Evaluate each alternative.'},
                                       {'step_id': 3, 'open_action': 'Explicit Verification', 'desc': 'Check the result.'}]}
                            for s in self.samples]
        self.save()

    def save(self):
        write_jsonl(self.source / 'samples.jsonl', self.samples)
        write_jsonl(self.source / 'extracted_250.jsonl', self.annotations)

    def records(self):
        return builder.make_records(self.samples, self.annotations, self.taxonomy, 2)

    def test_user_mapping_all_42_actions_and_exact_15_labels(self):
        mapping, fallback = builder.taxonomy_index(self.taxonomy)
        self.assertEqual(len(mapping), 42)
        self.assertEqual(len(self.taxonomy['actions']), 15)
        self.assertEqual(fallback['action_id'], 'A15')
        self.assertEqual(mapping['recursive descent']['action_id'], 'A02')
        self.assertEqual(mapping['transformation preconditions']['action_id'], 'A04')
        self.assertEqual(mapping['boundary matching']['action_id'], 'A06')
        self.assertEqual(mapping['scope verification']['action_id'], 'A12')
        self.assertEqual(mapping['approximation refinement']['action_id'], 'A14')

    def test_original_steps_descriptions_and_adjacent_same_labels_preserved(self):
        records = self.records()
        for row, sample, annotation in zip(records, self.samples, self.annotations):
            self.assertEqual(row['response'], sample['response'])
            self.assertEqual(row['action_sequence'], ['A07', 'A07', 'A12'])
            self.assertEqual(len(row['steps']), 3)
            self.assertEqual([s['desc'] for s in row['steps']], [s['desc'] for s in annotation['steps']])
            span = row['trace_span_in_response']
            self.assertEqual(row['reasoning_trace'], row['response'][span['start']:span['end']])
            self.assertEqual(row['trace_sha256'], digest(row['reasoning_trace'].encode('utf-8')))
            self.assertNotIn('Final Answer', row['reasoning_trace'])
            self.assertTrue(all(s['span'] is None for s in row['steps']))

    def test_unknown_name_is_other_and_explicitly_flagged(self):
        self.annotations[0]['steps'][0]['open_action'] = 'Unmapped structural action'
        self.save()
        result = builder.build(self.source, self.out, expected_questions=2)
        self.assertEqual(result['unknown_actions'], {'unmapped structural action': 1})
        record = next(iter_jsonl(self.out / 'gold.jsonl'))
        self.assertEqual(record['steps'][0]['action_id'], 'A15')
        self.assertEqual(record['steps'][0]['mapping_status'], 'unmapped_fallback_review_required')

    def test_output_counts_hidden_labels_idempotency_and_source_immutability(self):
        before = {p.name: file_hash(p) for p in self.source.iterdir()}
        summary = builder.build(self.source, self.out, expected_questions=2)
        self.assertEqual(summary['questions'], 2)
        self.assertEqual(summary['steps'], 6)
        self.assertEqual(summary['action_counts'][6]['steps'], 4)
        self.assertEqual(summary['action_counts'][6]['questions'], 2)
        self.assertEqual(summary['action_counts'][14]['steps'], 0)
        for row in iter_jsonl(self.out / 'inputs.jsonl'):
            self.assertNotIn('steps', row)
            self.assertNotIn('gold_answer', row)
            self.assertNotIn('action_sequence', row)
        hashes = {p.relative_to(self.out): file_hash(p) for p in self.out.rglob('*') if p.is_file()}
        self.assertEqual(summary, builder.build(self.source, self.out, expected_questions=2))
        self.assertEqual(hashes, {p.relative_to(self.out): file_hash(p) for p in self.out.rglob('*') if p.is_file()})
        self.assertEqual(before, {p.name: file_hash(p) for p in self.source.iterdir()})
        (self.out / 'gold.jsonl').write_text('tampered', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'calibration changed'):
            builder.build(self.source, self.out, expected_questions=2)

    def test_duplicate_missing_misaligned_or_changed_annotations_rejected(self):
        original = deepcopy(self.annotations)
        modifications = [lambda: self.annotations.append(self.annotations[0]),
                         lambda: self.annotations[1].update(original[0]),
                         lambda: self.annotations[0].update(id='incorrect'),
                         lambda: self.annotations[0]['steps'][1].update(step_id=1),
                         lambda: self.annotations[0]['steps'][0].update(desc='')]
        for mutate in modifications:
            self.annotations = deepcopy(original)
            mutate()
            with self.assertRaises(ValueError):
                self.records()
        self.annotations = original
        self.samples[0]['response'] += 'changed'
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            self.records()

    def test_inputs_changed_never_overwrite_existing_calibration(self):
        builder.build(self.source, self.out, expected_questions=2)
        before = file_hash(self.out / 'gold.jsonl')
        self.annotations[0]['steps'][0]['desc'] = 'Updated annotation.'
        self.save()
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            builder.build(self.source, self.out, expected_questions=2)
        self.assertEqual(before, file_hash(self.out / 'gold.jsonl'))
        builder.build(self.source, self.out.with_name('out-v2'), expected_questions=2)


if __name__ == '__main__':
    unittest.main()
