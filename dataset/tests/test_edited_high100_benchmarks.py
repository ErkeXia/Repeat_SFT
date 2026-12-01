"""Offline task/epoch order, test@3 metrics, real graders, concurrent resume; no GPU/Docker."""
import asyncio
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import evaluate_edited_high100 as suite
from dataset.tests import test_curated_benchmarks as fixtures
from recipe import test3
from recipe.common import digest, file_hash, iter_jsonl, read_json, stable_seed, write_json
from dataset.likelihood_training import tree_hashes
from test_replay import make_checkpoint


class Tokenizer:
    def __init__(self):
        self.text = {}

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.text.get(i, '' if skip_special_tokens else '<|im_end|>') for i in ids)


class Engine:
    def __init__(self, tokenizer, questions, fail=False):
        self.tokenizer, self.questions, self.fail = tokenizer, questions, fail
        self.requests, self.aborted = [], []
        self.active = self.peak = 0
        self.closed = False

    async def generate(self, prompt, params, request_id, lora_request):
        sid = request_id.split(':', 1)[1]
        q = self.questions[sid]
        self.requests.append((request_id, params.seed, lora_request))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(.001 if q['attempt'] == 1 else .02)
            if self.fail and q['attempt'] > 1:
                raise RuntimeError('synthetic interruption')
            if q['task'] == 'livecodebench':
                text = '```python\nprint(int(input())+1)\n```'
            else:
                text = '\\boxed{' + (str(q['gold_answer']) if q['attempt'] == 2 else 'wrong') + '}'
            token = len(self.tokenizer.text) + 100
            self.tokenizer.text[token] = text
            yield SimpleNamespace(request_id=request_id, prompt_token_ids=prompt['prompt_token_ids'], finished=True,
                  outputs=[SimpleNamespace(token_ids=[token, 2], finish_reason='stop', stop_reason=2)])
        finally:
            self.active -= 1

    async def abort(self, request_id):
        self.aborted.append(request_id)

    def shutdown(self):
        self.closed = True


class Test3Benchmarks(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.CuratedBenchmarkTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.run, self.panel, self.job = self.fixture.run, self.fixture.panel, self.fixture.job
        self.args = SimpleNamespace(epochs=suite.DEFAULT_EPOCHS, image=None, judge_config=None)
        self.judge = self.fixture.judge
        context = patch.object(suite, 'DockerJudge', return_value=self.judge)
        context.start()
        self.addCleanup(context.stop)
        # Old fixture supplies 0 and 16; add the edited experiment's missing nodes.
        metadata = read_json(self.run / 'run.json')
        metadata['config'].update(epochs=16, checkpoint_epochs=[0,1,2,3,4,5,6,7,8,16])
        write_json(self.run / 'run.json', metadata)
        for epoch in range(1,9):
            make_checkpoint(self.run / 'checkpoints' / f'epoch-{epoch:03d}', metadata, epoch)

    def prepare(self):
        self.plan = suite.prepare(self.run, self.panel, self.job, self.args)
        return self.plan

    def test_freezes_exact_panels_defaults_and_11760_attempts(self):
        before = tree_hashes(self.run), tree_hashes(self.panel)
        plan = self.prepare()
        self.assertEqual(plan['tasks'], ['math500','gpqa','bbh','livecodebench'])
        self.assertEqual(plan['epochs'], [0,1,2,3,4,5,6,7,8,16])
        self.assertEqual(plan['responses'], 11760)
        self.assertEqual(plan['generation']['max_new_tokens'], 8192)
        self.assertEqual(plan['engine']['max_num_seqs'], 8)
        for task, count in test3.COUNTS.items():
            panel, _ = suite.panel_for(self.job, task)
            expanded = test3.attempts(panel)
            self.assertEqual(len(expanded), count * 3)
            self.assertEqual(len({q['sample_id'] for q in expanded}), count * 3)
            for q in panel:
                trials = [r for r in expanded if r['original_sample_id'] == q['sample_id']]
                self.assertTrue(all(r['messages'] == q['messages'] for r in trials))
                self.assertEqual(len({stable_seed(plan['generation']['seed'], r['sample_id']) for r in trials}), 3)
        self.assertEqual(before, (tree_hashes(self.run), tree_hashes(self.panel)))
        self.assertEqual(self.prepare(), plan)
        code = self.job / 'suite/code'
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(code / 'dataset/evaluate_edited_high100.py'), '--help'],
                                cwd=code, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_epoch_and_changed_inputs_rejected(self):
        self.args.epochs = '0,9,16'
        with self.assertRaisesRegex(ValueError, 'not saved'):
            self.prepare()
        self.args.epochs = '16,0'
        self.assertEqual(self.prepare()['epochs'], [0,16])
        self.args.epochs = '0,1,16'
        with self.assertRaisesRegex(ValueError, 'inputs differ'):
            self.prepare()

    def run_task(self, task, *, fail=False):
        full_panel, panel_dir = suite.panel_for(self.job, task)
        panel = full_panel[:4]
        questions = {q['sample_id']: q for q in test3.attempts(panel)}
        tokenizer = Tokenizer()
        engine = Engine(tokenizer, questions, fail)
        prompts = {sid: [10 + i // 3] for i, sid in enumerate(questions)}
        prepared = {'tokenizer': tokenizer, 'prompts': prompts, 'end_id': 2, 'eos_id': 3,
                    'options': {}, 'identity': {'synthetic': True}}
        events = []
        async def grader(job, task, epoch):
            events.append(('grade', epoch))
            test3.grade_epoch(job, task, epoch, panel, panel_dir, self.plan,
                             self.judge if task == 'livecodebench' else None)
        with patch.object(suite, 'panel_for', return_value=(panel, panel_dir)):
            asyncio.run(suite.run_epochs(self.job, task, self.plan, prepared, lambda _: engine,
                                         lambda *a: ('lora', a[1]), lambda **kw: SimpleNamespace(**kw), 'FINAL_ONLY', grader))
            self.assertTrue(suite.task_complete(self.job, task, self.plan))
        return engine, panel, events

    def test_concurrent_attempt_resume_base_without_adapter_and_reports(self):
        self.args.epochs = '16,0'
        self.prepare()
        with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
            self.run_task('gpqa', fail=True)
        log = self.job / 'gpqa/epoch-000/generation/responses.jsonl'
        saved = list(iter_jsonl(log))
        self.assertTrue(saved)
        old = {r['sample_id']: digest(r) for r in saved}
        self.assertFalse((self.job / 'gpqa/complete.json').exists())
        engine, panel, events = self.run_task('gpqa')
        self.assertEqual(events, [('grade',0),('grade',16)])
        self.assertLessEqual(engine.peak, 8)
        self.assertGreater(engine.peak, 1)
        self.assertTrue(engine.closed)
        requested = [r[0] for r in engine.requests]
        self.assertTrue(all('epoch-000:' + sid not in requested for sid in old))
        self.assertTrue(all(digest(r) == old[r['sample_id']] for r in iter_jsonl(log) if r['sample_id'] in old))
        self.assertTrue(all(lora is None for rid, seed, lora in engine.requests if rid.startswith('epoch-000:')))
        self.assertTrue(all(lora == ('lora',17) for rid, seed, lora in engine.requests if rid.startswith('epoch-016:')))
        summary = read_json(self.job / 'gpqa/report/summary.json')
        self.assertEqual(summary['completed_epochs'], [0,16])
        self.assertTrue(all(s['accuracy_at_1'] == 0 and s['accuracy_at_2'] == 1 and s['accuracy_at_3'] == 1
                            for s in summary['rows']))
        before = file_hash(log)
        again, _, _ = self.run_task('gpqa')
        self.assertEqual(again.requests, [])
        self.assertEqual(file_hash(log), before)
        html = (self.job / 'gpqa/report/report.html').read_text(encoding='utf-8')
        self.assertIn('完整回答', html)
        self.assertIn('test@3', html)

    def test_all_four_existing_graders_and_no_partial_denominator(self):
        self.args.epochs = '0'
        self.prepare()
        for task in test3.TASKS:
            engine, panel, _ = self.run_task(task)
            rows = test3.validated_grades(test3.epoch_dir(self.job, task, 0), panel, 0)
            with self.assertRaisesRegex(ValueError, 'Three distinct'):
                test3.summarize(rows[:-1], panel, 0)
            summary, samples = test3.summarize(rows, panel, 0)
            self.assertEqual(summary['questions'], 4)
            self.assertEqual(summary['attempts'], 12)
            self.assertEqual(summary['accuracy_at_3'], 1)
            self.assertTrue(all(len(r['attempts']) == 3 for r in samples))
            if task == 'livecodebench':
                self.assertTrue(all(r['public_tests'] > 0 and r['hidden_tests'] > 0 for r in rows))

    def test_benchmark_barrier_order_resume_and_report_only(self):
        self.args.epochs = '0'
        plan = self.prepare()
        done, calls = set(), []
        class Pipeline:
            def check_stop(self): pass
            def invoke(inner, command, code):
                task = command[-1]
                calls.append(task)
                # Fake completion barrier; next benchmark may only start after this returns.
                done.add(task)
                write_json(self.job / task / 'complete.json', {})
        with patch.object(suite, 'task_complete', side_effect=lambda j,t,p: t in done):
            suite.execute(self.job, plan, Pipeline())
            self.assertEqual(calls, list(test3.TASKS))
            suite.execute(self.job, plan, Pipeline())
            self.assertEqual(calls, list(test3.TASKS))
            with patch.object(suite, 'report') as reports:
                suite.execute(self.job, plan, Pipeline(), report_only=True)
                self.assertEqual([c.args[1] for c in reports.call_args_list], list(test3.TASKS))

    def test_grading_failure_preserves_generation_and_retries_only_ungraded(self):
        self.args.epochs = '0'
        self.prepare()
        original = test3.grade_answer
        calls = []
        def flaky(*args, **kwargs):
            calls.append(args[0]['sample_id'])
            if len(calls) == 3:
                return {'correct': None, 'grading_error': 'synthetic infrastructure failure'}
            return original(*args, **kwargs)
        with patch.object(test3, 'grade_answer', side_effect=flaky):
            with self.assertRaisesRegex(RuntimeError, 'Grading failed'):
                self.run_task('gpqa')
        directory = self.job / 'gpqa/epoch-000'
        before = file_hash(directory / 'generation/responses.jsonl')
        self.assertEqual(len(list(iter_jsonl(directory / 'grades/graded.jsonl'))), 2)
        self.assertFalse((directory / 'grades/complete.json').exists())
        engine, _, _ = self.run_task('gpqa')
        self.assertEqual(engine.requests, [])
        self.assertEqual(file_hash(directory / 'generation/responses.jsonl'), before)


if __name__ == '__main__':
    unittest.main()
