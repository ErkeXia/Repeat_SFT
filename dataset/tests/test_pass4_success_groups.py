"""Offline fixtures: exact success buckets, incomplete grades and immutable exports."""
from copy import deepcopy
from pathlib import Path
import unittest

from dataset import export_pass4_success_groups as export
from dataset.tests import test_base_pass4 as fixtures
from recipe.common import append_jsonl, digest, file_hash, iter_jsonl, read_json, write_jsonl


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.Pass4Tests('test_selection_repeatable_distinct_and_reference_not_in_prompt')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.plan = self.fixture.prepare(size=12)
        self.fixture.run_fake(fixtures.Engine(), with_grading=True)
        self.run = self.fixture.out
        self.out = self.fixture.root / 'groups'
        self.panels = []
        self.full_grades = {}
        counts = [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]
        for number in range(1, 4):
            panel = fixtures.grading.batch_panel(self.run, number)
            self.panels.extend(panel)
            grade_path = self.run / 'batches' / fixtures.grading.batch_name(number) / 'grades/graded.jsonl'
            grades = {r['sample_id']: r for r in iter_jsonl(grade_path)}
            kept = []
            for index, q in enumerate(panel, start=(number - 1) * 4):
                for attempt in range(1, 5):
                    row = deepcopy(grades[f'{q["sample_id"]}:try-{attempt}'])
                    row['correct'] = attempt <= counts[index]
                    self.full_grades[row['sample_id']] = row
                    # These three incomplete questions have 1, 2, 3 KNOWN successes.
                    if index < 9 or attempt != 4:
                        kept.append(row)
            write_jsonl(grade_path, kept)
            grade_path.with_name('complete.json').unlink()
        # A stale report still says everything is complete. A historical timeout
        # already resolved in graded.jsonl must not exclude a completed question.
        timeout = deepcopy(self.full_grades[f'{self.panels[1]["sample_id"]}:try-1'])
        timeout.update(correct=None, grading_error='TimeoutError: old resolved timeout')
        append_jsonl(self.run / 'batches/batch-0001/grades/timeouts.jsonl', timeout)

    def hashes(self, directory):
        return {p.relative_to(directory).as_posix(): file_hash(p)
                for p in directory.rglob('*') if p.is_file()}

    def test_exact_groups_preserve_reference_all_answers_and_source(self):
        before = self.hashes(self.run)
        summary = export.export_groups(self.run, self.out)
        self.assertEqual(summary['correct_attempt_histogram'], {'0': 1, '1': 2, '2': 2, '3': 2, '4': 2})
        self.assertEqual(summary['completed_questions'], 9)
        self.assertEqual(summary['excluded_incomplete_questions'], 3)
        self.assertEqual(summary['ungraded_generated_attempts'], 3)
        self.assertEqual(summary['exported_questions'], 6)
        source_refs = {r['question_id']: r for r in iter_jsonl(self.run / 'setup/selection/samples.jsonl')}
        for count in (1, 2, 3):
            folder = self.out / f'correct-{count}'
            refs = list(iter_jsonl(folder / 'samples.jsonl'))
            results = list(iter_jsonl(folder / 'results.jsonl'))
            responses = {r['sample_id']: r for r in iter_jsonl(folder / 'responses.jsonl')}
            self.assertEqual(len(refs), 2)
            self.assertEqual(len(responses), 8)
            for reference, q in zip(refs, results):
                self.assertEqual(reference, source_refs[q['question_id']])
                self.assertEqual(q['correct_attempts'], count)
                self.assertEqual(sum(a['correct'] for a in q['attempts']), count)
                for a in q['attempts']:
                    self.assertEqual(a['response_sha256'], digest(responses[a['sample_id']]))
        excluded = list(iter_jsonl(self.out / 'excluded_incomplete.jsonl'))
        self.assertEqual([q['known_correct_attempts'] for q in excluded], [1, 2, 3])
        self.assertTrue(all(q['missing_grade_attempts'] == [4] for q in excluded))
        self.assertEqual(before, self.hashes(self.run))

    def test_repeat_is_idempotent_source_change_requires_new_directory(self):
        summary = export.export_groups(self.run, self.out)
        hashes = self.hashes(self.out)
        self.assertEqual(summary, export.export_groups(self.run, self.out))
        self.assertEqual(hashes, self.hashes(self.out))
        q = self.panels[9]
        append_jsonl(self.run / 'batches/batch-0003/grades/graded.jsonl',
                     self.full_grades[f'{q["sample_id"]}:try-4'])
        with self.assertRaisesRegex(ValueError, 'File changed'):
            export.export_groups(self.run, self.out)
        self.assertEqual(hashes, self.hashes(self.out))
        updated = export.export_groups(self.run, self.out.with_name('groups-v2'))
        self.assertEqual(updated['groups']['correct-1'], 3)
        self.assertEqual(updated['completed_questions'], 10)

    def test_duplicate_null_wrong_hash_and_malformed_log_rejected(self):
        path = self.run / 'batches/batch-0001/grades/graded.jsonl'
        original = path.read_bytes()
        rows = list(iter_jsonl(path))
        invalid_rows = [rows + [rows[0]], [{**rows[0], 'correct': None}] + rows[1:],
                        [{**rows[0], 'response_sha256': 'wrong'}] + rows[1:]]
        for invalid in invalid_rows:
            with self.subTest(invalid=invalid[0]):
                write_jsonl(path, invalid)
                with self.assertRaises(ValueError):
                    export.export_groups(self.run, self.out)
                self.assertFalse(self.out.exists())
                self.assertEqual(list(iter_jsonl(path)), invalid)
        path.write_bytes(original + b'{"torn":')
        with self.assertRaises(ValueError):
            export.export_groups(self.run, self.out)
        self.assertEqual(path.read_bytes(), original + b'{"torn":')
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob('.groups-partial-*')))

    def test_no_grades_yet_exports_empty_groups_and_excludes_every_question(self):
        for path in (self.run / 'batches').glob('*/grades/graded.jsonl'):
            path.unlink()
        summary = export.export_groups(self.run, self.out)
        self.assertEqual(summary['completed_questions'], 0)
        self.assertEqual(summary['excluded_incomplete_questions'], 12)
        self.assertEqual(summary['groups'], {'correct-1': 0, 'correct-2': 0, 'correct-3': 0})
        for count in (1, 2, 3):
            self.assertEqual((self.out / f'correct-{count}/samples.jsonl').read_bytes(), b'')

    def test_changed_reference_or_output_is_rejected(self):
        export.export_groups(self.run, self.out)
        (self.out / 'correct-1/samples.jsonl').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'File changed'):
            export.export_groups(self.run, self.out)
        reference = self.run / 'setup/batches/batch-0001/samples.jsonl'
        reference.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
            export.export_groups(self.run, self.out.with_name('new-groups'))

    def test_interrupt_does_not_publish_partial_output(self):
        before = self.hashes(self.run)
        def stop():
            raise SystemExit(130)
        with self.assertRaises(SystemExit):
            export.export_groups(self.run, self.out, stop)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob('.groups-partial-*')))
        self.assertEqual(before, self.hashes(self.run))


if __name__ == '__main__':
    unittest.main()
