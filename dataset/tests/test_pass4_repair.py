"""CPU-only: text answers, immutable migration, regrading and future continuation."""
import asyncio
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import repair_base_pass4 as repair
from dataset import evaluate_base_pass4 as runner
from dataset import base_pass4 as grading
from dataset.math_text_grading import MathTextJudge, VERSION, preflight
from dataset.tests import test_base_pass4 as fixtures
from dataset.tests.test_base_pass4 import Engine, fake_grade
from recipe.common import ROOT, file_hash, iter_jsonl, read_json, write_json, write_jsonl


class TextGraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.judge = MathTextJudge()
    @classmethod
    def tearDownClass(cls):
        cls.judge.close()

    def test_chinese_label_exact_formatted_and_wrong_answers(self):
        for text in (r'\boxed{丙}', r'\boxed{\text{ 丙 }}', r'\boxed{\mathrm{丙}}'):
            result = self.judge.grade(text, '丙', 'math')
            self.assertTrue(result['correct'])
            self.assertIsNone(result['grading_error'])
            self.assertEqual(result['answer_comparison'], 'text')
        for text in (r'\boxed{乙}', r'\boxed{甲或丙}', r'\boxed{C}', r'<think>\boxed{丙}'):
            self.assertFalse(self.judge.grade(text, '丙', 'math')['correct'])

    def test_numerical_equivalence_and_non_substring_matching(self):
        self.assertTrue(self.judge.grade(r'\boxed{0.5}', r'\frac{1}{2}', 'math')['correct'])
        self.assertTrue(self.judge.grade(r'\boxed{\frac{n^2-n}{4}}', r'\frac{n(n-1)}{4}', 'math')['correct'])
        self.assertFalse(self.judge.grade(r'\boxed{12}', '2', 'math')['correct'])
        self.assertFalse(self.judge.grade(r'\boxed{3}', '1,3', 'math')['correct'])
        self.assertFalse(self.judge.grade(r'\boxed{y}', 'x', 'math')['correct'])
        self.assertTrue(self.judge.grade(r'\boxed{\text{YES}}', 'Yes', 'math')['correct'])
        self.assertIsNone(self.judge.grade(r'\boxed{1}', r'\frac{', 'math')['correct'])

    def test_preflight_all_references_and_resume_without_gpu(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp') as temp:
            out = Path(temp)
            panel = [{'sample_id': 'a', 'gold_answer': '丙'}, {'sample_id': 'b', 'gold_answer': r'\frac{1}{2}'}]
            preflight(out, panel, judge=self.judge)
            s = read_json(out / 'reference_preflight/summary.json')
            self.assertEqual((s['math'], s['text'], s['unresolved']), (1, 1, []))
            with patch.object(self.judge, 'reference_mode', side_effect=AssertionError('Rechecked complete preflight')):
                preflight(out, panel, judge=self.judge)
            with self.assertRaises(ValueError):
                preflight(out, panel + [{'sample_id': 'c', 'gold_answer': '4'}], judge=self.judge)
        with tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp') as temp:
            with self.assertRaises(ValueError):
                preflight(Path(temp), [{'sample_id': 'bad', 'gold_answer': r'\frac{'}], judge=self.judge)
            self.assertFalse((Path(temp) / 'reference_preflight/complete.json').exists())


class MigrationTests(unittest.TestCase):
    # Reuse small run/engine fixtures without inheriting/re-running their tests.
    def setUp(self):
        self.fixture = fixtures.Pass4Tests('test_pass_k_math_and_incomplete_questions')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.plan = self.fixture.prepare()
        self.source = self.fixture.out
        self.target = self.fixture.root / 'repair-v2'
        self.target.mkdir()
        # Model the v1 run without the new grading-version field.
        self.fixture.plan.pop('grading_version', None)
        write_json(self.source / 'setup/plan.json', self.fixture.plan)
        write_json(self.source / 'setup/complete.json', {'plan_sha256': file_hash(self.source / 'setup/plan.json')})
        self.fixture.run_fake(Engine())
        # Simulate an old completed grade/report; migration must leave it untouched.
        grading.grade_batch(self.source, 1, self.fixture.plan, grader=fake_grade)

    def hashes(self, root):
        return repair.tree_hashes(root)

    def test_copies_answers_not_grades_then_continues_only_missing_requests(self):
        # Drop the final batch from SOURCE fixture to model unseen future questions.
        # These are tiny test fixtures, not user data.
        import shutil
        folder = (self.source / 'batches/batch-0003').resolve()
        self.assertTrue(folder.is_relative_to(self.fixture.root))
        shutil.rmtree(folder)
        before = self.hashes(self.source)
        plan = repair.migrate(self.source, self.target)
        self.assertEqual(before, self.hashes(self.source))
        self.assertEqual(plan['grading_version'], VERSION)
        self.assertEqual(read_json(self.target / 'migration.json')['imported_attempts'], 32)
        for number in (1, 2):
            name = grading.batch_name(number)
            self.assertEqual(file_hash(self.source / 'batches' / name / 'generation/responses.jsonl'),
                             file_hash(self.target / 'batches' / name / 'generation/responses.jsonl'))
            self.assertFalse((self.target / 'batches' / name / 'grades').exists())
        self.assertEqual(repair.migrate(self.source, self.target), plan)
        # The migrated runtime accepts the SAME pinned model, prompts, settings and seeds.
        prepared = runner.generation_inputs(self.target, plan)
        engine = Engine()
        async def grade(out, number):
            grading.grade_batch(out, number, plan, grader=fake_grade)
        from types import SimpleNamespace
        asyncio.run(runner.run_batches(self.target, plan, prepared, lambda _: engine,
                                      SimpleNamespace, 'FINAL', grader=grade))
        self.assertEqual(len(engine.requests), 8)
        self.assertEqual(read_json(self.target / 'report/summary.json')['completed_questions'], 10)
        self.assertEqual(read_json(self.target / 'report/summary.json')['grading_version'], VERSION)
        self.assertEqual(before, self.hashes(self.source))

    def test_torn_tail_is_repaired_only_in_copy_and_bad_identity_is_rejected(self):
        folder = self.source / 'batches/batch-0003/generation'
        folder.joinpath('complete.json').unlink()
        log = folder / 'responses.jsonl'
        rows = list(iter_jsonl(log))
        write_jsonl(log, rows[:1])
        with log.open('ab') as f:
            f.write(b'{"incomplete')
        before = self.hashes(self.source)
        plan = repair.migrate(self.source, self.target)
        self.assertEqual(before, self.hashes(self.source))
        copied = self.target / 'batches/batch-0003/generation'
        self.assertEqual(len(list(iter_jsonl(copied / 'responses.jsonl'))), 1)
        self.assertTrue(list(copied.glob('responses.jsonl.torn-*')))
        self.assertEqual(read_json(self.target / 'migration.json')['imported_attempts'], 33)
        # Complete hashes and IDs are checked, not merely rebound.
        identity = read_json(folder / 'identity.json')
        identity['base_only'] = False
        write_json(folder / 'identity.json', identity)
        other = self.fixture.root / 'bad-import'
        with self.assertRaises(ValueError):
            repair.migrate(self.source, other)

    def test_atomic_install_resumes_after_a_partial_directory_commit(self):
        original = Path.rename
        triggered = False
        def fail_runtime(path, target):
            nonlocal triggered
            if path.name == 'runtime' and Path(target) == self.target / 'runtime' and not triggered:
                triggered = True
                raise OSError('simulated interruption during install')
            return original(path, target)
        with patch.object(Path, 'rename', fail_runtime):
            with self.assertRaises(OSError):
                repair.migrate(self.source, self.target)
        self.assertTrue((self.target / 'setup').exists())
        self.assertTrue((self.target / 'migration_pending.json').exists())
        plan = repair.migrate(self.source, self.target)
        self.assertEqual(plan['grading_version'], VERSION)
        self.assertTrue((self.target / 'migration.json').exists())
        self.assertFalse((self.target / 'migration_pending.json').exists())


if __name__ == '__main__':
    unittest.main()
