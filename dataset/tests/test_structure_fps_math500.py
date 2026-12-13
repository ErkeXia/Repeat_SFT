"""Offline synthetic LoRA and asynchronous generation. No downloads, Docker, GPU or SSH."""
import asyncio
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import evaluate_structure_fps as runner
from dataset import structure_fps_report as reports
from recipe.common import ROOT, digest, file_hash, iter_jsonl, read_json, stable_seed, write_json, write_jsonl
from recipe.data import adapt_math
from recipe.replay import IDENTITY_KEYS, tree_hashes

sys.path.insert(0, str(ROOT / 'tests'))
from test_replay import make_checkpoint


class Tokenizer:
    def decode(self, ids, **kwargs):
        return r'Answer \boxed{' + str(ids[0]) + '}<|im_end|>'


class Engine:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []
        self.closed = False
        self.active = self.peak = 0

    async def generate(self, prompt, params, request_id, lora_request):
        self.calls.append((request_id, params.seed, lora_request))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            attempt = int(request_id[-1])
            await asyncio.sleep(.02 if attempt == 4 else 0)
            if self.fail and attempt == 4:
                raise RuntimeError('synthetic interruption')
            token = 7 if attempt == 4 and prompt['prompt_token_ids'] == [1] else 8
            yield SimpleNamespace(request_id=request_id, prompt_token_ids=prompt['prompt_token_ids'], finished=True,
                                  outputs=[SimpleNamespace(token_ids=[token, 2], finish_reason='stop', stop_reason=2)])
        finally:
            self.active -= 1

    async def abort(self, request_id):
        pass

    def shutdown(self):
        self.closed = True


class StructurePass4(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def fixture(self, part, size=128):
        panel = [adapt_math({'problem': f'<math> exercise {i}', 'answer': '7'}, i) for i in range(size)]
        for group in reports.PARTS[part]:
            run = self.root / group
            k, m = (int(n[1:]) for n in group.split('-'))
            write_jsonl(run / 'data/train.jsonl', ({'sample_id': str(i), 'question_id': digest(i),
                        'question': f'Separate training problem {i}', 'structure_fps': {'cluster_rank': 1+i//m}}
                        for i in range(k*m)))
            write_jsonl(run / 'data/panel.jsonl', panel + [{'task': 'gpqa', 'sample_id': 'do-not-sample'}])
            write_json(run / 'tokenizer/tokenizer.json', {})
            cfg = read_json(ROOT / 'configs/baseline.json')
            cfg.update(expected_train_size=320, epochs=30, checkpoint_epochs=[*range(11), *range(13, 30, 3), 30])
            meta = {'config': cfg, 'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a'*40}, 'semantics': {},
                    'data_files': tree_hashes(run / 'data'), 'tokenizer_files': tree_hashes(run / 'tokenizer')}
            meta['config_sha256'] = digest({k: meta[k] for k in IDENTITY_KEYS})
            write_json(run / 'run.json', meta)
            for epoch in reports.EPOCHS:
                path = run / f'checkpoints/epoch-{epoch:03d}'
                make_checkpoint(path, meta, epoch)
                (path / 'training_state.pt').unlink()  # Inference-only copy.
        job = self.root / f'part-{part}'
        job.mkdir()
        with patch.object(runner, 'QUESTIONS', size):
            plan = runner.prepare(job, self.root, part)
        return job, plan, panel

    def test_real_panel_size_and_standalone_pair_with_no_other_inputs(self):
        job, plan, panel = self.fixture(2)
        self.assertFalse((self.root / 'k04-m80').exists())
        self.assertEqual(plan['groups'], ['k16-m20', 'k32-m10'])
        self.assertEqual(plan['epochs'], [30, 1, 3, 5, 7, 9, 13, 19, 25])
        self.assertEqual(list(iter_jsonl(job / 'suite/math500.jsonl')), panel)
        self.assertEqual(len(runner.trials(panel)), 512)
        self.assertEqual(len(runner.trials(panel))*len(reports.schedule(2)), 9216)
        code = job / 'suite/code'
        result = subprocess.run([sys.executable, '-B', str(code / 'dataset/evaluate_structure_fps.py'), '--help'],
                                cwd=code, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(runner.prepare(job, self.root, 2), plan)
        (self.root / 'k32-m10/checkpoints/epoch-019/adapter_model.safetensors').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            runner.prepare(job, self.root, 2)

    def run_part(self, fixture, engine, *, grade=None):
        job, plan, panel = fixture
        prepared = {'tokenizer': Tokenizer(), 'options': {}, 'eos_id': 3, 'end_id': 2,
                    'prompts': {f'{q["sample_id"]}:try-{a}': [i+1] for i, q in enumerate(panel) for a in range(1,5)}}
        write_json(job / 'runtime/identity.json', {'runtime': {'gpu': f'test-{plan["part"]}', 'versions': {}},
                                                  'prompts_sha256': digest(prepared['prompts']),
                                                  'eos_id': 3, 'end_id': 2, 'math_verify': 'synthetic'})
        rows = runner.saved_rows(job, plan, panel)

        async def grader(directory, index):
            group, epoch = reports.schedule(plan['part'])[index]
            runner.grade_epoch(runner.node_path(directory, group, epoch), panel, group, epoch)

        with redirect_stdout(io.StringIO()), patch('recipe.grading.math_equal', side_effect=grade or (lambda a, b: a == b)):
            asyncio.run(runner.run_nodes(job, plan, panel, rows, prepared, lambda _: engine, lambda *args: args,
                                        SimpleNamespace, 'FINAL_ONLY', grader))
        return rows

    def test_generation_and_grade_recovery_order_and_combined_reports(self):
        first = self.fixture(1, size=2)
        job, plan, panel = first
        epoch = job / 'k04-m80/epoch-030'
        log = epoch / 'generation/responses.jsonl'
        broken = Engine(fail=True)
        with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
            self.run_part(first, broken)
        self.assertTrue(broken.closed)
        saved = {r['sample_id']: digest(r) for r in iter_jsonl(log)}
        self.assertEqual(len(saved), 6)
        with log.open('ab') as f:
            f.write(b'{"partial":')
        calls = []

        def flaky(gold, text):
            calls.append(text)
            if len(calls) == 3:
                raise RuntimeError('temporary failure')
            return gold == text

        retry = Engine()
        with self.assertRaisesRegex(RuntimeError, 'Unresolved grade'):
            self.run_part(first, retry, grade=flaky)
        self.assertEqual(len(retry.calls), 2)
        self.assertTrue(all(rid.endswith(':try-4') for rid, _, _ in retry.calls))
        self.assertEqual(len(list(iter_jsonl(epoch / 'grades/graded.jsonl'))), 2)
        self.assertFalse((job / 'report/summary.json').exists())
        self.assertFalse((job / 'k04-m80/epoch-001').exists())
        self.assertTrue(all(digest(r) == saved[r['sample_id']] for r in iter_jsonl(log) if r['sample_id'] in saved))
        before = file_hash(log)
        engine = Engine()
        rows = self.run_part(first, engine)
        self.assertEqual(file_hash(log), before)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.peak, 8)
        self.assertEqual(len(engine.calls), 8*17)
        self.assertEqual([(r['group'], r['epoch']) for r in rows],
                         [(g,e) for g in ('k04-m80','k08-m40') for e in (30,1,3,5,7,9,13,19,25)])
        self.assertTrue(all(r['pass_at_1'] == .125 and r['first_attempt_accuracy'] == 0
                            and r['pass_at_4'] == .5 and r['passed_questions'] == 1 for r in rows))
        self.assertEqual(rows[0]['correct_attempt_histogram'], {'0': 1, '1': 1, '2': 0, '3': 0, '4': 0})
        for i, row in enumerate(rows[1:], 1):
            for rid, seed, (name, ident, path) in engine.calls[(i-1)*8:i*8]:
                self.assertEqual(ident, i+1)
                self.assertEqual(name, f'{row["group"]}-epoch-{row["epoch"]:03d}')
                self.assertEqual(Path(path), self.root / row['group'] / 'checkpoints' / f'epoch-{row["epoch"]:03d}')
                self.assertEqual(seed, stable_seed(plan['common']['generation']['seed'], rid.split(':', 1)[1]))
        detail = (epoch / 'report/report.html').read_text(encoding='utf-8')
        self.assertIn('&lt;math&gt;', detail)
        self.assertEqual(detail.count('完整回答'), 8)
        no_work = Engine()
        self.assertEqual(self.run_part(first, no_work), rows)
        self.assertFalse(no_work.calls)
        (epoch / 'report/report.html').unlink()
        self.assertEqual(runner.saved_rows(job, plan, panel, rebuild=True), rows)
        self.assertEqual((epoch / 'report/report.html').read_text(encoding='utf-8'), detail)
        self.assertEqual(file_hash(log), before)
        other = self.fixture(2, size=2)
        self.run_part(other, Engine())
        summaries = [j / 'report/summary.json' for j in (job, other[0])]
        result = reports.merge(summaries[::-1], self.root / 'combined')
        self.assertEqual(len(result['rows']), 36)
        self.assertTrue(result['complete'])
        self.assertIn('k32-m10', (self.root / 'combined/report.html').read_text(encoding='utf-8'))
        wrong = read_json(summaries[1])
        wrong.pop('summary_sha256')
        original = wrong['sources']['2']['prompts_sha256']
        wrong['sources']['2']['prompts_sha256'] = 'changed'
        write_json(summaries[1], {**wrong, 'summary_sha256': digest(wrong)})
        with self.assertRaisesRegex(ValueError, 'prompt tokens'):
            reports.merge(summaries, self.root / 'mismatch')
        wrong['sources']['2']['prompts_sha256'] = original
        wrong['common']['panel_sha256'] = 'mismatch'
        write_json(summaries[1], {**wrong, 'summary_sha256': digest(wrong)})
        with self.assertRaisesRegex(ValueError, 'identical'):
            reports.merge(summaries, self.root / 'mismatch')
        (epoch / 'grades/graded.jsonl').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'generation or grading changed'):
            runner.saved_rows(job, plan, panel)


if __name__ == '__main__':
    unittest.main()
