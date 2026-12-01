"""Answer boundaries that must not lose sentence suffixes or other subanswers."""
from fractions import Fraction
import math
import unittest

from dataset.stop_after_answer import (HEADING, OUTPUT, REVIEW, STOP, boxes, edit,
                                       validate_bundle, validate_response)
from recipe.common import iter_jsonl, read_json


class FirstAnswerTests(unittest.TestCase):
    def test_nested_and_escaped_braces(self):
        text = r'\boxed{\left\{\frac{1}{2},3\right\}} then \boxed{}'
        self.assertEqual([b['content'] for b in boxes(text)], [r'\left\{\frac{1}{2},3\right\}', ''])
        with self.assertRaisesRegex(ValueError, 'Unclosed'):
            boxes(r'\boxed{\frac{1}{2}')

    def test_first_answer_keeps_whole_sentence_and_units(self):
        raw = {'response': '<think>\nThe ratio is computed.\n\n**Final Answer**\n'
               r'The top is moving at $\boxed{\dfrac{3}{4}}$ meters per second.'
               '\n\nBut wait, let me check again.\n</think>\n'
               r'Repeating everything. \boxed{\dfrac{3}{4}}'}
        text, audit = edit(raw)
        validate_response(text)
        self.assertTrue(text.endswith(r'The top is moving at $\boxed{\dfrac{3}{4}}$ meters per second.' + '\n'))
        self.assertNotIn('But wait', text)
        self.assertNotIn('Repeating', text)
        self.assertIn(STOP + '\n</think>', text)
        self.assertEqual(len(audit['retained_boxes']), 1)

    def test_box_outside_think_requires_review_of_earlier_conclusion(self):
        raw = {'response': '<think>\nThe answer is 4. Recheck it.\n</think>\n' + r'\boxed{4}'}
        with self.assertRaisesRegex(ValueError, 'review earlier'):
            edit(raw)
        text, _ = edit(raw, {'reason_end_after': 'The answer is 4.', 'final': r'\boxed{4}'})
        validate_response(text)
        self.assertNotIn('Recheck', text)

    def test_integral_constant_outside_box_is_part_of_first_sentence(self):
        raw = {'response': '<think>\nSubstitute u=ln x.\n\n**Final Answer**\n'
               r'The integral is \boxed{\frac{(\ln x)^2}{2}} + C. However, let me reconsider.'
               '\n</think>\n' + r'\boxed{\frac{(\ln x)^2}{2}+C}'}
        text, _ = edit(raw)
        validate_response(text)
        self.assertTrue(text.endswith(r'The integral is \boxed{\frac{(\ln x)^2}{2}} + C.' + '\n'))
        self.assertNotIn('However', text)

    def test_all_subanswers_in_first_block_are_retained(self):
        raw = {'response': '<think>\nSolve three parts.\n\n**Final Answers:**\n'
               'a) \\boxed{1}\n\nb) \\boxed{2}\n\nc) \\boxed{3}\n\n'
               'Now solve again.\n</think>\n\\boxed{3}'}
        text, _ = edit(raw, {'last_box_index': 2})
        validate_response(text)
        self.assertEqual([b['content'] for b in boxes(text)], ['1', '2', '3'])
        self.assertNotIn('Now solve again', text)
        self.assertEqual(len(list(HEADING.finditer(text))), 1)

    def test_actual_200_membership_texts_spans_and_manual_exceptions(self):
        self.assertEqual(validate_bundle(), {'high': 100, 'low': 100, 'validated': 200})
        originals = {r['row_index']: r for r in iter_jsonl(OUTPUT / 'originals.jsonl')}
        reviews = read_json(REVIEW)['decisions']
        audits = {a['row_index']: a for a in iter_jsonl(OUTPUT / 'edits.jsonl')}
        rows = [r for g in ('high','low') for r in iter_jsonl(OUTPUT / g / 'train.jsonl')]
        for row in rows:
            index = row['row_index']
            expected, _ = edit(originals[index]['raw_record'], reviews.get(str(index)))
            self.assertEqual(row['response'], expected)
            self.assertLess(len(row['response']), len(originals[index]['raw_record']['response']))
            self.assertNotIn('response_length', row['original_metadata'])
            self.assertNotIn('advantage', row['original_metadata'])
            if audits[index]['differing_box_contents']:
                self.assertIn('different_boxes_review', reviews[str(index)])
        by_id = {r['row_index']:r for r in rows}
        self.assertEqual([len(boxes(by_id[i]['response'])) for i in (9801,12433,17413)], [3,3,3])
        self.assertIn('and B is the liar.', by_id[506]['response'])
        self.assertIn(r'\dfrac{(\ln x)^2}{2} + C', by_id[7463]['response'])
        self.assertTrue(by_id[16190]['response'].endswith('meters per second.\n'))

    def test_reviewed_arithmetic_and_full_solution_set(self):
        from functools import reduce
        self.assertEqual([reduce(math.gcd, values) for values in
                          ([51425,13310], [353430,530145,165186], [81719,52003,33649,30107])], [605,189,23])
        self.assertEqual(Fraction(423134*846267-423133,423133*846267+423134), 1)
        self.assertEqual(Fraction(52367-35367,47633+35367), Fraction(17,83))
        self.assertEqual(sum(Fraction(7,(2+7*k)*(9+7*k)) for k in range(10)), Fraction(35,72))
        for x,y in ((Fraction(63,2),Fraction(21,2)), (20,22), (28,7), (Fraction(33,2),Fraction(37,2))):
            self.assertEqual(x*x+y*y-48*x-29*y+714, 0)
            self.assertEqual(2*x*y-29*x-48*y+756, 0)


if __name__ == '__main__':
    unittest.main()
