"""No models/network/GPU: random selection, pass@4, bounded generation and resume."""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset import prepare_base_pass4 as select
from dataset import evaluate_base_pass4 as runner
from dataset import base_pass4 as grading
from recipe.common import append_jsonl, file_hash, iter_jsonl, read_json, stable_seed, write_json, write_jsonl
from recipe.data import adapt_sft


def sample(i):
    return adapt_sft({'question': f'Compute {i}+1. <script>example</script>', 'answer': str(i + 1),
                      'response': '<think>REFERENCE_ONLY_SECRET ' + str(i) + '</think> final answer',
                      'data_source': 'test'}, i)


class Tokenizer:
    eos_token_id = 3
    def convert_tokens_to_ids(self, _):
        return 2
    def decode(self, ids, **_):
        return '<|im_end|>' if ids == [2] else r'Reason. \boxed{1}<|im_end|>'
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        assert [m['role'] for m in messages] == ['user']
        assert 'REFERENCE_ONLY_SECRET' not in str(messages)
        return [101] + [ord(c) + 100 for c in messages[0]['content']]


class Engine:
    def __init__(self, blocked=False):
        self.blocked = blocked
        self.requests, self.seeds = [], []
        self.active = self.peak = 0
        self.closed = False
    async def generate(self, prompt, params, request_id, lora_request):
        assert lora_request is None
        assert set(prompt) == {'prompt_token_ids'}
        self.requests.append(request_id)
        self.seeds.append(params.seed)
        first = len(self.requests) == 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.blocked and not first:
                await asyncio.Event().wait()
            await asyncio.sleep(0)
            yield SimpleNamespace(request_id=request_id, prompt_token_ids=prompt['prompt_token_ids'], finished=True,
                                  outputs=[SimpleNamespace(token_ids=[7, 2], finish_reason='stop', stop_reason=2)])
        finally:
            self.active -= 1
    async def abort(self, _):
        pass
    def shutdown(self):
        self.closed = True


def fake_grade(text, gold, task):
    assert task == 'math'
    return {'correct': gold == '1', 'extracted_answer': '1', 'extraction_method': 'boxed',
            'extractable': True, 'grading_error': None}


class Pass4Tests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.clean = self.root / 'clean'
        self.rows = [sample(i) for i in range(12)]
        self.write_clean(self.rows)
        self.selection = self.root / 'selection'
        self.base = self.root / 'base'
        write_json(self.base / 'tokenizer/tokenizer_config.json', {'offline_test': True})
        write_jsonl(self.base / 'data/train.jsonl', [sample(0)])
        write_json(self.base / 'run.json', {'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a' * 40},
                   'config': read_json(ROOT / 'configs/baseline.json'),
                   'data_files': {'train.jsonl': file_hash(self.base / 'data/train.jsonl')},
                   'tokenizer_files': {'tokenizer_config.json': file_hash(self.base / 'tokenizer/tokenizer_config.json')}})
        self.out = self.root / 'run'
        self.out.mkdir()
        module = ModuleType('transformers')
        module.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
        module.AutoConfig = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(
            model_type='qwen3', max_position_embeddings=32768,
            to_dict=lambda: {'model_type': 'qwen3', 'max_position_embeddings': 32768}))
        for patcher in [patch.dict(sys.modules, {'transformers': module}),
                        patch.object(runner, 'runtime_identity', return_value={'offline_test': True}),
                        patch.object(runner, 'require_free_space'),
                        patch.object(grading.importlib.metadata, 'version', return_value='0.8.0')]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_clean(self, rows):
        write_jsonl(self.clean / 'cleaned.jsonl', rows)
        write_json(self.clean / 'summary.json', {'complete': True, 'counts': {'cleaned': len(rows)},
                   'files': {'cleaned.jsonl': file_hash(self.clean / 'cleaned.jsonl')}})

    def prepare(self, size=10):
        select.prepare_selection(self.clean, self.selection, size, 42, 0, 1000)
        return runner.prepare(self.out, self.selection, self.base, batch_size=4)

    async def grader(self, out, number):
        grading.grade_batch(out, number, self.plan, grader=fake_grade)

    def run_fake(self, engine, with_grading=False):
        prepared = runner.generation_inputs(self.out, self.plan)
        asyncio.run(runner.run_batches(self.out, self.plan, prepared, lambda _: engine,
                    SimpleNamespace, 'FINAL', with_grading=with_grading, grader=self.grader))

    def test_selection_repeatable_distinct_and_reference_not_in_prompt(self):
        duplicate = deepcopy(self.rows[0]);duplicate['row_index'] = 100
        self.write_clean(self.rows + [duplicate])
        m = select.prepare_selection(self.clean, self.selection, 10, 42, 0, 1000)
        self.assertEqual(m['eligible_rows'], 13)
        self.assertEqual(m['eligible_distinct_questions'], 12)
        self.assertEqual(select.prepare_selection(self.clean, self.selection, 10, 42, 0, 1000), m)
        another = self.root / 'another'
        select.prepare_selection(self.clean, another, 10, 42, 0, 1000)
        self.assertEqual((another / 'panel.jsonl').read_bytes(), (self.selection / 'panel.jsonl').read_bytes())
        _, panel = select.verify_selection(self.selection)
        self.assertEqual(len({r['question_id'] for r in panel}), 10)
        self.assertNotIn('REFERENCE_ONLY_SECRET', str([r['messages'] for r in panel]))
        self.assertIn('REFERENCE_ONLY_SECRET', (self.selection / 'samples.jsonl').read_text())
        with self.assertRaises(ValueError):
            select.prepare_selection(self.clean, self.selection, 10, 43, 0, 1000)
        with self.assertRaises(ValueError):
            select.prepare_selection(self.clean, self.root / 'too-large', 13, 42, 0, 1000)

    def test_inclusive_bounds_and_conflicting_gold_excluded(self):
        conflict = deepcopy(self.rows[0]);conflict['answer'] = 'different';conflict['row_index'] = 99
        self.write_clean(self.rows + [conflict])
        length = len(self.rows[1]['response'])
        m = select.prepare_selection(self.clean, self.selection, 5, 42, length, length)
        self.assertEqual(len(m['conflicting_gold_questions_excluded']), 1)
        self.assertTrue(all(len(r['response']) == length for r in iter_jsonl(self.selection / 'samples.jsonl')))
        self.assertNotIn(self.rows[0]['question_id'], {r['question_id'] for r in iter_jsonl(self.selection / 'panel.jsonl')})

    def test_base_only_frozen_revision_and_input_integrity(self):
        self.plan = self.prepare()
        prepared = runner.generation_inputs(self.out, self.plan)
        self.assertFalse(prepared['options']['enable_lora'])
        self.assertNotIn('max_lora_rank', prepared['options'])
        self.assertEqual(prepared['options']['revision'], 'a' * 40)
        self.assertEqual(prepared['options']['max_num_seqs'], 8)
        self.assertEqual(self.plan['total_attempts'], 40)
        runner.verify_runtime(self.out)
        for q in grading.batch_panel(self.out, 1):
            seeds = {stable_seed(self.plan['generation']['seed'], r['sample_id']) for r in grading.trials([q])}
            self.assertEqual(len(seeds), 4)
        with self.assertRaises(ValueError):
            runner.prepare(self.out, self.selection, self.base, batch_size=5)
        (self.out / 'setup/batches/batch-0001/panel.jsonl').write_text('tampered')
        with self.assertRaises(ValueError):
            runner.verify_setup(self.out)

    def test_interruption_resume_retains_prefix_and_never_reloads_completed_model(self):
        self.plan = self.prepare()
        prepared = runner.generation_inputs(self.out, self.plan)
        blocked = Engine(True)
        async def interrupted():
            task = asyncio.create_task(runner.run_batches(self.out, self.plan, prepared, lambda _: blocked,
                                       SimpleNamespace, 'FINAL', with_grading=False))
            log = self.out / 'batches/batch-0001/generation/responses.jsonl'
            for _ in range(1000):
                if log.exists():break
                await asyncio.sleep(.001)
            self.assertTrue(log.exists())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
        asyncio.run(interrupted())
        self.assertTrue(blocked.closed)
        log = self.out / 'batches/batch-0001/generation/responses.jsonl'
        prefix = log.read_bytes()
        with log.open('ab') as f:f.write(b'{"torn":')
        engine = Engine()
        self.run_fake(engine)
        self.assertEqual(len(engine.requests), 39)
        self.assertLessEqual(engine.peak, 8)
        self.assertTrue(engine.closed)
        self.assertTrue(log.read_bytes().startswith(prefix))
        self.assertTrue(list(log.parent.glob('responses.jsonl.torn-*')))
        hashes = {str(p): file_hash(p) for p in (self.out / 'batches').glob('*/generation/responses.jsonl')}
        prepared = runner.generation_inputs(self.out, self.plan)
        asyncio.run(runner.run_batches(self.out, self.plan, prepared, lambda _: self.fail('Reloaded engine'),
                                      None, None, with_grading=False))
        self.assertEqual(hashes, {p: file_hash(p) for p in hashes})

    def test_partial_grading_report_and_error_not_scored_wrong(self):
        self.plan = self.prepare()
        self.run_fake(Engine())
        # Force an infrastructure/parser failure after one committed grade.
        count = 0
        def fail_after_one(*args):
            nonlocal count
            count += 1
            return fake_grade(*args) if count == 1 else {'correct': None, 'grading_error': 'test failure'}
        with self.assertRaises(RuntimeError):
            grading.grade_batch(self.out, 1, self.plan, grader=fail_after_one)
        gpath = self.out / 'batches/batch-0001/grades/graded.jsonl'
        prefix = gpath.read_bytes()
        s = read_json(self.out / 'report/summary.json')
        self.assertEqual(s['completed_questions'], 0)
        self.assertIsNone(s['pass_at_4'])
        self.assertFalse((gpath.parent / 'complete.json').exists())
        for i in range(1, self.plan['batches'] + 1):
            grading.grade_batch(self.out, i, self.plan, grader=fake_grade)
        self.assertTrue(gpath.read_bytes().startswith(prefix))
        s = grading.report(self.out, self.plan)
        self.assertEqual(s['completed_questions'], 10)
        self.assertTrue(s['complete'])
        self.assertEqual(s['graded_attempts'], 40)
        panel = list(iter_jsonl(self.selection / 'panel.jsonl'))
        expected = sum(q['gold_answer'] == '1' for q in panel) / 10
        self.assertEqual(s['pass_at_4'], expected)
        self.assertEqual(s['attempt_accuracy'], expected)
        html = (self.out / 'batches/batch-0001/report/report.html').read_text(encoding='utf-8')
        self.assertIn('&lt;script&gt;example&lt;/script&gt;', html)
        self.assertNotIn('<script>example</script>', html)
        self.assertIn('REFERENCE_ONLY_SECRET', html)
        before = file_hash(gpath)
        grading.grade_batch(self.out, 1, self.plan, grader=lambda *a: self.fail('Regraded completed trial'))
        self.assertEqual(file_hash(gpath), before)
        runner.finish_reporting(self.out, self.plan)
        self.assertTrue((self.out / 'complete.json').exists())
        self.assertEqual(read_json(self.out / 'progress.json')['stage'], 'complete')

    def test_full_pipeline_one_engine_and_completed_question_reports(self):
        self.plan = self.prepare()
        engine = Engine()
        self.run_fake(engine, with_grading=True)
        self.assertEqual(len(engine.requests), 40)
        self.assertTrue(engine.closed)
        self.assertEqual(read_json(self.out / 'progress.json')['stage'], 'complete')
        self.assertEqual(read_json(self.out / 'complete.json')['questions'], 10)
        self.assertEqual(read_json(self.out / 'report/summary.json')['graded_attempts'], 40)
        for i in range(1, 4):
            self.assertTrue((self.out / 'batches' / grading.batch_name(i) / 'grades/complete.json').exists())

    def test_partial_generation_only_fully_graded_questions_enter_accuracy(self):
        self.plan = self.prepare()
        self.run_fake(Engine())
        folder = self.out / 'batches/batch-0001/generation'
        rows = list(iter_jsonl(folder / 'responses.jsonl'))
        folder.joinpath('complete.json').unlink()
        # Four trials of one question plus one trial of a second question.
        panel = grading.batch_panel(self.out, 1)
        ids = {r['sample_id'] for r in grading.trials(panel[:1])}
        selected = [r for r in rows if r['sample_id'] in ids]
        selected.append(next(r for r in rows if r['sample_id'] not in ids))
        write_jsonl(folder / 'responses.jsonl', selected)
        grading.grade_batch(self.out, 1, self.plan, allow_partial=True, grader=fake_grade)
        s = read_json(self.out / 'report/summary.json')
        self.assertEqual(s['completed_questions'], 1)
        self.assertEqual(s['graded_attempts'], 5)
        self.assertEqual(s['pending_questions'], 9)
        self.assertFalse((folder.parent / 'grades/complete.json').exists())

    def test_pass_k_math_and_incomplete_questions(self):
        panel = [select.as_question(sample(i)) for i in range(6)]
        rows = []
        for c, q in enumerate(panel[:5]):
            for a in range(1, 5):
                rows.append({'sample_id': f'{q["sample_id"]}:try-{a}', 'original_sample_id': q['sample_id'],
                             'attempt': a, 'correct': a <= c, 'generated_tokens': 10,
                             'normal_chat_end': False, 'ended_with_eos': True, 'length_truncated': False,
                             'extractable': True})
        rows.append({**rows[0], 'sample_id': panel[-1]['sample_id'] + ':try-1',
                     'original_sample_id': panel[-1]['sample_id']})
        s, questions = grading.summarize(panel, rows, 21)
        self.assertEqual(s['completed_questions'], 5)
        self.assertEqual(s['pending_questions'], 1)
        self.assertAlmostEqual(s['pass_at_1'], .5)
        self.assertAlmostEqual(s['pass_at_2'], 2/3)
        self.assertAlmostEqual(s['pass_at_3'], .75)
        self.assertAlmostEqual(s['pass_at_4'], .8)
        self.assertAlmostEqual(s['attempt_accuracy'], .5)
        self.assertAlmostEqual(s['first_attempt_accuracy'], .8)
        self.assertEqual(s['eos_end_rate'], 1)
        self.assertEqual(s['chat_end_rate'], 0)
        with self.assertRaises(ValueError):grading.summarize(panel, rows + [rows[0]], 22)


if __name__ == '__main__':
    unittest.main()
