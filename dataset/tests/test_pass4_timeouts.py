"""No GPU/network: timeout continuation, honest reports, retries and v2 migration."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import base_pass4 as grading
from dataset import evaluate_base_pass4 as runner
from dataset import repair_base_pass4 as repair
from dataset.math_text_grading import MathTextJudge
from dataset.tests import test_base_pass4 as fixtures
from recipe.common import file_hash, iter_jsonl, read_json, write_json


def timeout_result():
    return {'correct': None, 'extracted_answer': 'x^{2^{2019}}', 'extraction_method': 'boxed',
            'extractable': True, 'grading_error': 'TimeoutError: Mathematical grading operation timed out'}


def slow_worker(pipe):
    import time
    pipe.send(('ready', None))
    pipe.recv()
    time.sleep(10)


class TimeoutTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.Pass4Tests('test_pass_k_math_and_incomplete_questions')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.plan = self.fixture.plan = self.fixture.prepare()
        self.out = self.fixture.out

    def test_timeout_continues_to_last_batch_resume_skips_and_cpu_retry_resolves(self):
        calls = []
        def judge(*args):
            calls.append(args)
            return timeout_result() if len(calls) == 1 else {**fixtures.fake_grade(*args), 'correct': False}
        async def grade(out, number):
            grading.grade_batch(out, number, self.plan, grader=judge)
        prepared = runner.generation_inputs(self.out, self.plan)
        engine = fixtures.Engine()
        asyncio.run(runner.run_batches(self.out, self.plan, prepared, lambda _: engine,
                                      SimpleNamespace, 'FINAL', grader=grade))
        self.assertEqual(len(calls), 40)
        self.assertEqual(len(engine.requests), 40)
        self.assertTrue(engine.closed)
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['completed_questions'], summary['timeout_questions'], summary['timeout_attempts']), (9, 1, 1))
        self.assertEqual((summary['generated_questions'], summary['unprocessed_generated_attempts']), (10, 0))
        self.assertEqual((summary['generated_pass4_lower'], summary['generated_pass4_upper']), (0, .1))
        self.assertTrue(summary['grading_scan_complete'])
        self.assertFalse(summary['complete'])
        self.assertFalse((self.out / 'complete.json').exists())
        self.assertEqual(read_json(self.out / 'progress.json')['stage'], 'generation_complete_pending_grading')
        pending = list(iter_jsonl(self.out / 'report/pending_grading.jsonl'))
        self.assertEqual(len(pending), 1)
        self.assertIn('question', pending[0])
        self.assertIn('gold_answer', pending[0])
        self.assertIn('answer_report', pending[0])
        grades = self.out / 'batches/batch-0001/grades/graded.jsonl'
        before = file_hash(grades)
        def forbidden(*_):
            raise AssertionError('Ordinary resume must skip both resolved and timeout records')
        grading.grade_batch(self.out, 1, self.plan, grader=forbidden)
        self.assertEqual(file_hash(grades), before)
        retries = []
        def retry_timeout(*args):
            retries.append(args)
            return timeout_result()
        grading.grade_batch(self.out, 1, self.plan, grader=retry_timeout, retry_timeouts=True, timeout_seconds=60)
        self.assertEqual(len(retries), 1)
        self.assertEqual(file_hash(grades), before)
        self.assertEqual(len(list(iter_jsonl(self.out / 'report/pending_grading.jsonl'))), 1)
        grading.grade_batch(self.out, 1, self.plan, grader=fixtures.fake_grade, retry_timeouts=True, timeout_seconds=60)
        self.assertTrue(runner.finish_reporting(self.out, self.plan)['complete'])
        self.assertTrue((self.out / 'complete.json').exists())
        self.assertEqual(list(iter_jsonl(self.out / 'report/pending_grading.jsonl')), [])
        events = list(iter_jsonl(self.out / 'batches/batch-0001/grades/timeouts.jsonl'))
        self.assertEqual(len(events), 2)  # History is retained even after resolution.

    def test_interrupted_scan_retains_timeout_and_resumes_remaining_grades(self):
        self.fixture.run_fake(fixtures.Engine())
        calls = []
        def stop():
            calls.append(1)
            if len(calls) == 2:
                raise SystemExit(143)
        with self.assertRaises(SystemExit):
            grading.grade_batch(self.out, 1, self.plan, grader=lambda *_: timeout_result(), check_stop=stop)
        grading.grade_batch(self.out, 1, self.plan, grader=fixtures.fake_grade)
        summary = read_json(self.out / 'batches/batch-0001/report/summary.json')
        self.assertEqual((summary['graded_attempts'], summary['timeout_attempts'], summary['unprocessed_generated_attempts']), (15, 1, 0))

    def test_migrate_v2_preserves_resolved_grades_and_imports_old_timeout(self):
        self.plan.pop('grading_policy')  # Prior v2 stopped and wrote errors.jsonl.
        write_json(self.out / 'setup/plan.json', self.plan)
        write_json(self.out / 'setup/complete.json', {'plan_sha256': file_hash(self.out / 'setup/plan.json')})
        self.fixture.run_fake(fixtures.Engine())
        calls = []
        def old_judge(*args):
            calls.append(args)
            return timeout_result() if len(calls) == 3 else fixtures.fake_grade(*args)
        with self.assertRaises(RuntimeError):
            grading.grade_batch(self.out, 1, self.plan, grader=old_judge)
        grading.grade_batch(self.out, 2, self.plan, grader=fixtures.fake_grade)
        before = repair.tree_hashes(self.out)
        target = self.fixture.root / 'timeout-resume'
        plan = repair.migrate(self.out, target)
        self.assertEqual(before, repair.tree_hashes(self.out))
        self.assertEqual(read_json(target / 'migration.json')['imported_grades'], 18)
        for name in ('batch-0001', 'batch-0002'):
            path = Path('batches') / name / 'grades/graded.jsonl'
            self.assertEqual(file_hash(self.out / path), file_hash(target / path))
        grading.grade_batch(target, 1, plan, grader=fixtures.fake_grade)
        grading.grade_batch(target, 2, plan, grader=lambda *_: self.fail('Completed grades rerun'))
        self.assertEqual(read_json(target / 'report/summary.json')['timeout_attempts'], 1)
        self.assertEqual(before, repair.tree_hashes(self.out))
        # Changed imported timeout evidence cannot silently count as a known pending answer.
        events = target / 'batches/batch-0001/grades/timeouts.jsonl'
        from recipe.common import write_jsonl
        rows = list(iter_jsonl(events)); rows[0]['response_sha256'] = 'bad'
        write_jsonl(events, rows)
        with self.assertRaises(ValueError):
            grading.grade_batch(target, 1, plan, grader=fixtures.fake_grade)

    def test_non_timeout_errors_still_stop_without_a_false_grade(self):
        self.fixture.run_fake(fixtures.Engine())
        result = {**timeout_result(), 'grading_error': 'ValueError: invalid reference'}
        with self.assertRaises(RuntimeError):
            grading.grade_batch(self.out, 1, self.plan, grader=lambda *_: result)
        summary = read_json(self.out / 'report/summary.json')
        self.assertEqual((summary['graded_attempts'], summary['timeout_attempts']), (0, 0))


class WorkerTimeoutTests(unittest.TestCase):
    def test_outer_deadline_kills_worker_and_next_answer_can_be_graded(self):
        judge = MathTextJudge(timeout=.05)
        self.addCleanup(judge.close)
        with patch('dataset.math_text_grading._worker', slow_worker):
            result = judge.grade(r'\boxed{2}', '2', 'math')
        self.assertTrue(grading.is_timeout(result))
        self.assertIsNone(judge.process)
        judge.timeout = 15
        self.assertTrue(judge.grade(r'\boxed{2}', '2', 'math')['correct'])


if __name__ == '__main__':
    unittest.main()
