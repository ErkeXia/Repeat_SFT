"""Offline tests: text integrity, answer matching and interrupted corpus recovery."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset.first_correct import AnswerMatcher, clean_response, scan_boxes
from dataset.clean_first_correct import make_record, recover_records
from recipe.common import append_jsonl, digest


def raw(response, answer='2'):
    return {'question': 'What is one plus one?', 'answer': answer, 'response': response,
            'data_source': 'test', 'response_length': 99999, 'advantage': .7}


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.matcher = AnswerMatcher('literal')

    def test_first_correct_not_first_box_or_substring(self):
        text = r'<think>Try \boxed{12}. Wrong. Then \boxed{2} dollars. But wait, repeat \boxed{2}.</think>Again.'
        edited, audit = clean_response(text, '2', self.matcher)
        self.assertIn(r'\boxed{12}', edited)
        self.assertIn(r'\boxed{2} dollars.', edited)
        self.assertNotIn('But wait', edited)
        self.assertNotIn('Again', edited)
        self.assertEqual(audit['selected_box_index'], 1)
        self.assertIn('earlier_unmatched_boxes', audit['flags'])
        self.assertEqual(edited.count('<think>'), 1)
        self.assertEqual(edited.count('</think>'), 1)
        self.assertNotIn('stop thinking', edited)

    def test_fraction_nested_braces_escaped_set(self):
        boxes, bad = scan_boxes(r'\boxed{\frac{1}{2}} then \fbox{\{1,2\}} and \boxed{')
        self.assertEqual([b['content'] for b in boxes], [r'\frac{1}{2}', r'\{1,2\}'])
        self.assertEqual(len(bad), 1)

    def test_units_and_display_are_not_cut(self):
        text = '<think>Derive it.\n\nThe length is \\[\\boxed{2}\\] centimeters. Recompute it.</think>End'
        edited, _ = clean_response(text, '2', self.matcher)
        self.assertIn(r'The length is \[\boxed{2}\] centimeters.', edited)
        self.assertNotIn('Recompute', edited)

    def test_multiline_display_closer(self):
        text = '<think>Work.\n\n\\[\n\\boxed{2}\n\\]\n\nRecalculate.</think>End'
        edited, _ = clean_response(text, '2', self.matcher)
        self.assertIn('\\boxed{2}\n\\]', edited)
        self.assertNotIn('Recalculate', edited)

    def test_constant_after_box(self):
        edited, _ = clean_response(r'<think>Integrate. Thus $\boxed{x^2} + C$. Check again.</think>End', 'x^2', self.matcher)
        self.assertIn(r'$\boxed{x^2} + C$.', edited)
        self.assertNotIn('Check again', edited)

    def test_stray_dollar_cannot_pull_in_next_thought(self):
        text = '<think>A stray $ formula.\n\nThe answer is \\boxed{2}.\n\nBut let me check: $x=2$.</think>End'
        edited, audit = clean_response(text, '2', self.matcher)
        self.assertIsNotNone(edited)
        self.assertNotIn('But let me check', edited)
        self.assertIn('unbalanced_reasoning_math_delimiters', audit['flags'])

    def test_inline_final_heading_not_duplicated(self):
        text = '<think>Derive.\n\n**Final Answer:** $\\boxed{2}$.\n\nCheck again.</think>End'
        edited, _ = clean_response(text, '2', self.matcher)
        self.assertEqual(edited.count('Final Answer'), 1)
        self.assertNotIn('Check again', edited)

    def test_late_broken_box_does_not_hide_early_answer(self):
        edited, audit = clean_response(r'<think>Result \boxed{2}. Wait, \boxed{</think>End', '2', self.matcher)
        self.assertIsNotNone(edited)
        self.assertIn('malformed_original_box', audit['flags'])

    def test_empty_placeholder_skipped(self):
        edited, audit = clean_response(r'<think>Use \boxed{} format. Answer \boxed{2}.</think>End', '2', self.matcher)
        self.assertIsNotNone(edited)
        self.assertEqual(audit['selected_box_index'], 1)

    def test_after_think_does_not_invent_an_earlier_cut(self):
        edited, audit = clean_response(r'<think>Answer 2. Legitimate check.</think>Derive again: \boxed{2}. More.', '2', self.matcher)
        self.assertIn('Legitimate check.', edited)
        self.assertIn('Derive again:', edited)
        self.assertNotIn('More.', edited)
        self.assertIn('matched_box_after_think', audit['flags'])

    def test_multiple_answers_same_sentence_review(self):
        edited, audit = clean_response(r'<think>We get \boxed{2} and \boxed{3}.</think>End', '2', self.matcher)
        self.assertIsNone(edited)
        self.assertEqual(audit['reason'], 'multiple_boxes_in_same_sentence')

    def test_no_match_or_broken_structure_keeps_original(self):
        for text in (r'<think>\boxed{12}</think>', r'<think>\boxed{2}'):
            record = make_record(raw(text), 0, self.matcher)
            self.assertIsNone(record['cleaned'])
            self.assertEqual(record['original']['response'], text)

    def test_identity_and_lengths_are_not_reused(self):
        record = make_record(raw(r'<think>Work. Result \boxed{2}.</think>Repeat'), 0, self.matcher)
        sample = record['cleaned']
        self.assertNotIn('response_length', sample)
        self.assertNotIn('advantage', sample)
        self.assertTrue(all(x is None for x in record['lengths'].values()))
        self.assertNotEqual(sample['sample_id'], sample['curation']['original_sample_id'])
        self.assertEqual(sample['sample_id'], digest([sample['question_id'], sample['response']]))


class SymbolicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = AnswerMatcher()
        cls.matcher.start()

    @classmethod
    def tearDownClass(cls):
        cls.matcher.close()

    def test_equivalent_fraction_and_expression(self):
        self.assertTrue(self.matcher.compare(r'\frac{1}{2}', '0.5')[0])
        self.assertTrue(self.matcher.compare(r'\frac{n(n-1)}{4}', r'\frac{n^2-n}{4}')[0])

    def test_not_partial_or_changed_variable(self):
        for gold, prediction in [('12', '2'), ('1,3', '3'), ('x+1', 'y+1'), ('2', '2,3')]:
            self.assertFalse(self.matcher.compare(gold, prediction)[0], (gold, prediction))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def test_torn_tail_and_corrupt_complete_line(self):
        path = self.path / 'records.jsonl'
        record = make_record(raw(r'<think>\boxed{2}.</think>'), 0, AnswerMatcher('literal'))
        append_jsonl(path, record)
        with path.open('ab') as f:
            f.write(b'{"incomplete":')
        self.assertEqual(recover_records(path), 1)
        self.assertTrue(list(self.path.glob('records.jsonl.torn-*')))
        self.assertTrue(path.read_bytes().endswith(b'\n'))
        append_jsonl(path, record)  # complete duplicate must fail, not be discarded
        with self.assertRaises(ValueError):
            recover_records(path)

    def test_cli_resume_from_completed_prefix_and_source_guard(self):
        source, out = self.path / 'input.jsonl', self.path / 'output'
        rows = [raw(r'<think>Work. \boxed{2}.</think>Repeat') for _ in range(3)]
        source.write_bytes(('\n'.join(json.dumps(r) for r in rows) + '\n').encode())
        command = [sys.executable, '-B', str(ROOT / 'dataset/clean_first_correct.py'),
                   '--source', str(source), '--out', str(out), '--matcher', 'literal']
        def invoke(extra=(), ok=True):
            result = subprocess.run(command + list(extra), capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        invoke()
        uninterrupted = (out / 'records.jsonl').read_bytes()
        clean = (out / 'cleaned.jsonl').read_bytes()
        self.assertNotIn(b'\r\n', clean)
        # Simulate interruption after first committed row and a torn second row.
        (out / 'summary.json').unlink()
        (out / 'records.jsonl').write_bytes(uninterrupted.splitlines(keepends=True)[0] + b'{"torn')
        invoke(['--resume'])
        self.assertEqual((out / 'records.jsonl').read_bytes(), uninterrupted)
        self.assertEqual((out / 'cleaned.jsonl').read_bytes(), clean)
        invoke(['--resume'])
        invoke(ok=False)  # explicit resume is required
        source.write_bytes(source.read_bytes() + b'\n')
        invoke(['--resume'], ok=False)


if __name__ == '__main__':
    unittest.main()
