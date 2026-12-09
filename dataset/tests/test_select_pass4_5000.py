"""Offline selection/audit tests; no real model or network."""
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import os
import subprocess
import sys
import unittest

from dataset import select_pass4_5000 as selector
from dataset import check_pass4_likelihood as checker
from dataset.tests import test_pass4_success_groups as group_fixture
from dataset.tests import test_pass4_likelihood as likelihood_fixture
from recipe.common import append_jsonl, file_hash, iter_jsonl, read_json


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = group_fixture.ExportTests('test_exact_groups_preserve_reference_all_answers_and_source')
        with redirect_stdout(StringIO()):
            self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.run, self.out = self.fixture.run, self.fixture.out.with_name('selected')

    def test_keeps_all_1to3_adds_only_complete_zero_and_preserves_texts(self):
        before = self.fixture.hashes(self.run)
        with redirect_stdout(StringIO()):
            summary = selector.prepare(self.run, self.out, size=7)
        self.assertEqual(summary['kept_correct_1to3'], 6)
        self.assertEqual(summary['sampled_correct_0'], 1)
        self.assertEqual(summary['excluded_incomplete_questions'], 3)
        self.assertEqual(summary['selected_correct_counts'], {'0': 1, '1': 2, '2': 2, '3': 2, '4': 0})
        refs = list(iter_jsonl(self.out / 'samples.jsonl'))
        source_refs = {r['question_id']: r for r in iter_jsonl(self.run / 'setup/selection/samples.jsonl')}
        self.assertEqual(len(refs), 7)
        self.assertEqual(len({r['question_id'] for r in refs}), 7)
        self.assertTrue(all(r == source_refs[r['question_id']] for r in refs))
        self.assertEqual(len(list(iter_jsonl(self.out / 'responses.jsonl'))), 28)
        for c, n in ((0, 1), (1, 2), (2, 2), (3, 2)):
            self.assertEqual(len(list(iter_jsonl(self.out / f'correct-{c}/samples.jsonl'))), n)
        self.assertEqual(before, self.fixture.hashes(self.run))
        hashes = self.fixture.hashes(self.out)
        self.assertEqual(selector.prepare(self.run, self.out, size=7), summary)
        self.assertEqual(hashes, self.fixture.hashes(self.out))
        append_jsonl(self.run / 'batches/batch-0003/grades/graded.jsonl',
                     self.fixture.full_grades[f'{self.fixture.panels[9]["sample_id"]}:try-4'])
        with self.assertRaisesRegex(ValueError, 'File changed'):
            selector.prepare(self.run, self.out, size=7)
        self.assertEqual(hashes, self.fixture.hashes(self.out))

    def test_real_target_5000_reproducible_and_insufficient_pool_rejected(self):
        rows = [{'question_id': f'q{i:05d}', 'correct_attempts': 1 + i % 3 if i < 4200 else 0}
                for i in range(6000)]
        selected = selector.choose(rows, 5000, 42)
        self.assertEqual(len(selected), 5000)
        self.assertEqual(len({r['question_id'] for r in selected}), 5000)
        self.assertTrue({r['question_id'] for r in rows[:4200]}.issubset({r['question_id'] for r in selected}))
        self.assertEqual(sum(r['correct_attempts'] == 0 for r in selected), 800)
        self.assertEqual(selected, selector.choose(rows, 5000, 42))
        self.assertNotEqual(selected, selector.choose(rows, 5000, 43))
        with self.assertRaisesRegex(ValueError, 'exceed target'):
            selector.choose(rows, 4000, 42)
        with self.assertRaisesRegex(ValueError, 'only 1800'):
            selector.choose(rows, 6001, 42)

    def test_failure_and_interruption_never_publish_partial_selection(self):
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, 'only 1'):
            selector.prepare(self.run, self.out, size=8)
        self.assertFalse(self.out.exists())
        def stop():
            raise SystemExit(130)
        with self.assertRaises(SystemExit):
            selector.prepare(self.run, self.out, size=7, check_stop=stop)
        self.assertFalse(self.out.exists())

    def test_cli_standard_library_and_audit_refresh_keeps_selection(self):
        command = [sys.executable, '-B', '-S', str(selector.ROOT / 'dataset/select_pass4_5000.py'),
                   '--run', str(self.run), '--out', str(self.out), '--size', '7']
        env = {**os.environ, 'REPEAT_SFT_ROOT': str(self.fixture.fixture.root), 'PYTHONUTF8': '1'}
        result = subprocess.run(command, env=env, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('SELECTED 7: keep 1..3 = 6; add 0/4 = 1', result.stdout)
        self.assertIn('LIKELIHOOD not_found_in_searched_paths', result.stdout)
        sha = file_hash(self.out / 'samples.jsonl')
        result = subprocess.run(command + ['--check-likelihood-only'], env=env, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sha, file_hash(self.out / 'samples.jsonl'))
        self.assertEqual(len(list((self.out / 'likelihood-checks').glob('*.json'))), 2)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.fixture = likelihood_fixture.Pass4LikelihoodTests('test_exact_reference_selection_nonsequential_ids_and_long_answer')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.source, self.out = self.fixture.source, self.fixture.out

    def check(self):
        with redirect_stdout(StringIO()):
            return checker.audit(self.source, [self.fixture.root])

    def score(self, job, rows, index, fail=None):
        with redirect_stdout(StringIO()):
            asyncio.run(likelihood_fixture.scorer.score_pending(likelihood_fixture.Engine(fail), None,
                        self.out, job, rows, self.fixture.tokenizer, index, {}))

    def test_discovery_not_found_and_setup_only(self):
        self.assertEqual(self.check()['status'], 'not_found_in_searched_paths')
        self.fixture.prepared()
        result = self.check()
        self.assertEqual(result['status'], 'matching_job_found_incomplete')
        self.assertEqual(result['jobs'][0]['status'], 'prepared_only')
        self.assertEqual(result['jobs'][0]['scored_rows'], 0)

    def test_partial_complete_and_damaged_tokens_not_reported_complete(self):
        job, rows, index = self.fixture.prepared()
        with self.assertRaises(RuntimeError):
            self.score(job, rows, index, f'reference-{rows[1]["row_index"]}')
        result = self.check()['jobs'][0]
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['scored_rows'], 1)
        done = likelihood_fixture.load_scores(self.out, job, index)
        with redirect_stdout(StringIO()):
            asyncio.run(likelihood_fixture.scorer.score_pending(likelihood_fixture.Engine(), None,
                        self.out, job, rows, self.fixture.tokenizer, index, done))
        self.assertEqual(self.check()['jobs'][0]['status'], 'all_scores_saved_report_not_finalized')
        with redirect_stdout(StringIO()):
            likelihood_fixture.scorer.build_report(self.out, job, rows, index)
        before = {str(p): file_hash(p) for p in self.out.rglob('*') if p.is_file()}
        self.assertEqual(self.check()['status'], 'complete_found')
        self.assertEqual(self.check()['jobs'][0]['status'], 'complete')
        self.assertEqual(before, {str(p): file_hash(p) for p in self.out.rglob('*') if p.is_file()})
        next((self.out / 'tokens').glob('*.npz')).write_bytes(b'bad')
        self.assertEqual(self.check()['status'], 'unconfirmed_check_errors')
        self.assertFalse(self.check()['jobs'][0]['all_questions_scored'])

    def test_smoke_completion_does_not_count_as_full_and_other_model_rejected(self):
        self.fixture.request['limit'] = 2
        job = likelihood_fixture.scorer.prepare(self.out, self.source, self.fixture.request)
        rows = list(likelihood_fixture.scorer.reference_rows(self.out / 'setup', limit=2))
        index = likelihood_fixture.scorer.prepare_index(self.out, job, rows, self.fixture.tokenizer)
        self.score(job, rows, index)
        with redirect_stdout(StringIO()):
            likelihood_fixture.scorer.build_report(self.out, job, rows, index)
        result = self.check()['jobs'][0]
        self.assertEqual(result['status'], 'limited_subset_complete')
        self.assertFalse(result['all_questions_scored'])
        self.assertEqual(result['scored_rows'], 2)
        expected = {r['question_id']: checker.digest(r)
                    for r in iter_jsonl(self.source / 'setup/selection/samples.jsonl')}
        result = checker.inspect_job(self.out, expected, {'id': 'other', 'revision': 'b' * 40})
        self.assertEqual(result['status'], 'different_model')
        expected[next(iter(expected))] = 'changed_reference_text'
        result = checker.inspect_job(self.out, expected, job['spec']['model'])
        self.assertEqual(result['status'], 'different_references')


if __name__ == '__main__':
    unittest.main()
