"""Offline synthetic LoRA and asynchronous generation. No downloads, Docker, GPU or SSH."""
import asyncio
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import evaluate_structure_fps as runner
from dataset import prepare_math500_level5 as level5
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

    def fixture(self, part, size=128, full_math=None):
        if full_math is None:
            panel = [adapt_math({'problem': f'<math> exercise {i}', 'answer': '7'}, i) for i in range(size)]
        else:
            panel = full_math[:35] + full_math[-93:]
        for group in reports.JOBS[part]:
            run = self.root / group
            k, m = (int(n[1:]) for n in group.split('-'))
            write_jsonl(run / 'data/train.jsonl', ({'sample_id': str(i), 'question_id': digest(i),
                        'question': f'Separate training problem {i}', 'structure_fps': {'cluster_rank': 1+i//m}}
                        for i in range(k*m)))
            write_jsonl(run / 'data/panel.jsonl', panel + [{'task': 'gpqa', 'sample_id': 'do-not-sample'}])
            if full_math:
                write_jsonl(run / 'data/overlap_references.jsonl',
                            ({'question_id': q['question_id']} for q in full_math))
            write_json(run / 'tokenizer/tokenizer.json', {})
            cfg = read_json(ROOT / 'configs/baseline.json')
            cfg.update(expected_train_size=320, epochs=30, checkpoint_epochs=[*range(11), *range(13, 30, 3), 30])
            meta = {'config': cfg, 'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a'*40}, 'semantics': {},
                    'data_files': tree_hashes(run / 'data'), 'tokenizer_files': tree_hashes(run / 'tokenizer')}
            meta['config_sha256'] = digest({k: meta[k] for k in IDENTITY_KEYS})
            write_json(run / 'run.json', meta)
            for g, epoch in reports.schedule(part):
                if g != group:
                    continue
                path = run / f'checkpoints/epoch-{epoch:03d}'
                make_checkpoint(path, meta, epoch)
                (path / 'training_state.pt').unlink()  # Inference-only copy.
        job = self.root / f'part-{part}'
        job.mkdir()
        folder = self.root / level5.DEFAULT_DIR if full_math else None
        with patch.object(runner, 'QUESTIONS', size):
            plan = runner.prepare(job, self.root, part, level5_dir=folder)
        if full_math:
            panel = level5.load_panel(folder)
        return job, plan, panel

    def export_level5(self):
        subjects = [s for s, n in level5.SUBJECTS.items() for _ in range(n)]
        math = [adapt_math({'problem': f'Synthetic competition exercise {i}', 'answer': '7',
                            'level': 5 if i < 134 else 4, 'subject': subjects[i] if i < 134 else 'Algebra'}, i)
                for i in range(500)]
        source = self.root / level5.SOURCES[0]
        folder = self.root / level5.DEFAULT_DIR
        write_jsonl(source, [*reversed(math), {'task': 'gpqa', 'sample_id': 'private'}])
        first = level5.export_panel(source, folder)
        self.assertEqual(level5.export_panel(source, folder), first)
        self.assertEqual(level5.load_panel(folder), math[:134])
        return math

    def test_level5_export_rejects_partial_or_changed_data(self):
        math = self.export_level5()
        subset = self.root / 'partial.jsonl'
        write_jsonl(subset, math[:128])
        with self.assertRaisesRegex(ValueError, '500 original'):
            level5.export_panel(subset, self.root / 'other')
        folder = self.root / level5.DEFAULT_DIR
        math[0]['original']['level'] = 4
        with self.assertRaisesRegex(ValueError, 'level'):
            level5.panel_identity(math[:134])
        write_jsonl(folder / 'math500.jsonl', math[:134])
        with self.assertRaisesRegex(ValueError, 'changed'):
            level5.load_panel(folder)

    def test_level5_extra_cli_only_ten_nodes_and_fresh_seeds(self):
        key = reports.A100_EXTRA
        expected = {('k04-m80', 5), ('k04-m80', 13), ('k08-m40', 5), ('k08-m40', 13),
                    ('k16-m20', 5), ('k16-m20', 13), ('k16-m20', 30),
                    ('k32-m10', 5), ('k32-m10', 13), ('k32-m10', 30)}
        self.assertEqual(set(reports.schedule(key)), expected)
        self.assertEqual(len(reports.schedule(key)), 10)
        _, _, panel = self.fixture(key, full_math=self.export_level5())
        old = self.root / 'postprocess/math500-level5-pass4-v1/a100/report/summary.json'
        write_json(old, {'previous': True})
        cmd = [sys.executable, '-B', str(ROOT / 'dataset/evaluate_structure_fps.py'),
               '--experiment', str(self.root), '--level5', 'a100-extra', '--prepare-only']
        env = {**os.environ, 'REPEAT_SFT_ROOT': str(self.root), 'HF_HOME': str(self.root / 'cache')}
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('seed=314160; 5360 attempts; concurrency=16', result.stdout)
        job = self.root / 'postprocess/math500-level5-pass4-extra-v1/a100-extra'
        plan = runner.frozen(job)
        self.assertEqual(plan['epochs'], [5, 13, 30])
        self.assertEqual(plan['nodes'], [list(p) for p in reports.schedule(key)])
        self.assertEqual({(g, int(e)) for g, run in plan['runs'].items() for e in run['checkpoints']}, expected)
        common = plan['common']
        self.assertEqual(common['generation'], {**read_json(ROOT / 'configs/generation.json'), 'seed': 314160})
        self.assertEqual(common['engine']['gpu_memory_utilization'], .94)
        self.assertEqual(common['panel_sha256'], digest(panel))
        self.assertEqual(len({stable_seed(s, q['sample_id']) for s in (314159, 314160)
                              for q in runner.trials(panel)}), 1072)
        folder = self.root / level5.DEFAULT_DIR
        with self.assertRaisesRegex(ValueError, 'Seed differs'):
            runner.prepare(job, self.root, key, level5_dir=folder, seed=42)
        conflict = self.root / 'seed-conflict'
        conflict.mkdir()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            runner.prepare(conflict, self.root, key, level5_dir=folder, seed=314159)
        self.assertEqual(read_json(old), {'previous': True})

    @patch('os.fsync')
    def test_level5_extra_overlapped_grade_interruption_resume_and_reports(self, _):
        key = reports.A100_EXTRA
        fixture = self.fixture(key, full_math=self.export_level5())
        job, plan, panel = fixture
        first, second = reports.schedule(key)[:2]
        log1, log2 = [runner.node_path(job, *node) / 'generation/responses.jsonl' for node in (first, second)]

        async def interrupt_during_second_node(index):
            self.assertEqual(index, 0)
            # The first CPU grading stage and second GPU generation must overlap.
            async def wait_for_answer():
                while not log2.exists():
                    await asyncio.sleep(.001)
            await asyncio.wait_for(wait_for_answer(), timeout=5)
            raise RuntimeError('interrupted grader')

        engine = Engine()
        with self.assertRaisesRegex(RuntimeError, 'interrupted grader'):
            self.run_part(fixture, engine, before_grade=interrupt_during_second_node)
        self.assertTrue(engine.closed)
        self.assertEqual(len(list(iter_jsonl(log1))), 536)
        saved = {row['sample_id'] for row in iter_jsonl(log2)}
        self.assertTrue(0 < len(saved) < 536)
        before = file_hash(log1)
        resumed = Engine()
        rows = self.run_part(fixture, resumed)
        self.assertEqual(file_hash(log1), before)
        self.assertEqual(len(resumed.calls) + len(saved) + 536, 5360)
        self.assertEqual(resumed.peak, 16)
        self.assertTrue(resumed.closed)
        self.assertEqual([(r['group'], r['epoch']) for r in rows], reports.schedule(key))
        for rid, seed, (name, ident, path) in resumed.calls:
            group, epoch = reports.schedule(key)[ident - 1]
            self.assertEqual(name, f'{group}-epoch-{epoch:03d}')
            self.assertEqual(Path(path), self.root / group / f'checkpoints/epoch-{epoch:03d}')
            self.assertEqual(seed, stable_seed(314160, rid.split(':', 1)[1]))
            if ident == 2:
                self.assertNotIn(rid.split(':', 1)[1], saved)
        summary = read_json(job / 'report/summary.json')
        self.assertTrue(summary['complete'])
        self.assertEqual(summary['nodes'], plan['nodes'])
        self.assertEqual(read_json(job / 'complete.json')['nodes'], 10)
        self.assertEqual(len((job / 'report/by_subject.csv').read_text(encoding='utf8').splitlines()), 71)
        html = (job / 'report/report.html').read_text(encoding='utf8')
        self.assertEqual(html.count('未安排'), 2)
        self.assertNotIn('待完成', html)
        self.assertIn('314160', html)
        self.assertEqual(runner.saved_rows(job, plan, panel), rows)
        with self.assertRaisesRegex(ValueError, 'single-job'):
            reports.merge([job / 'report/summary.json'], self.root / 'wrong')

    def test_level5_cli_machine_isolation_and_frozen_worker(self):
        math = self.export_level5()
        env = {**os.environ, 'REPEAT_SFT_ROOT': str(self.root), 'HF_HOME': str(self.root / 'cache')}
        script = ROOT / 'dataset/evaluate_structure_fps.py'
        for machine, groups, attempts, concurrency in (
                ('5090', ['k16-m20'], 4824, 8), ('a100', ['k04-m80', 'k08-m40', 'k32-m10'], 14472, 16)):
            self.fixture(machine, full_math=math)
            cmd = [sys.executable, '-B', str(script), '--experiment', str(self.root),
                   '--level5', machine, '--prepare-only']
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'{attempts} attempts; concurrency={concurrency}', result.stdout)
            job = self.root / 'postprocess/math500-level5-pass4-v1' / machine
            plan = runner.frozen(job)
            self.assertEqual(plan['groups'], groups)
            self.assertEqual(plan['common']['panel_sha256'], digest(math[:134]))
            self.assertEqual(plan['common']['generation'], read_json(ROOT / 'configs/generation.json'))
            self.assertEqual(reports.schedule(machine),
                             [(g, e) for g in groups for e in [30, 1, 3, 5, 7, 9, 13, 19, 25]])
            self.assertEqual(list(iter_jsonl(job / 'suite/math500.jsonl')), math[:134])
            frozen = job / 'suite/code/dataset/evaluate_structure_fps.py'
            self.assertEqual(subprocess.run([sys.executable, '-B', str(frozen), '--help'],
                                            cwd=frozen.parent, capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run(cmd + ['--part', '1'], env=env, capture_output=True).returncode, 2)
        self.assertFalse((self.root / 'postprocess/math500-pass4-v1').exists())

    def test_level5_resume_subjects_and_two_machine_merge(self):
        math = self.export_level5()
        worker = self.fixture('5090', full_math=math)
        job, plan, panel = worker
        self.assertEqual(len(runner.trials(panel)), 536)
        # Real generation, grading, report and recovery paths, with a synthetic GPU for one full node.
        with patch.object(runner, 'schedule', return_value=[('k16-m20', 30)]), patch('os.fsync'):
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                self.run_part(worker, Engine(fail=True))
            saved = list(iter_jsonl(job / 'k16-m20/epoch-030/generation/responses.jsonl'))
            self.assertTrue(saved)
            engine = Engine()
            first, = self.run_part(worker, engine)
            self.assertEqual(len(engine.calls) + len(saved), 536)
            self.assertEqual(self.run_part(worker, Engine()), [first])
        self.assertEqual(first['by_subject']['Intermediate Algebra']['pass_at_4'], 1/36)
        self.assertEqual(first['pass_at_4'], 1/134)
        partial = job / 'report/summary.json'
        self.assertFalse(read_json(partial)['complete'])
        # Synthesize the remaining reports from that node, without 18k more mock requests.
        summaries = {}
        a100 = self.fixture('a100', full_math=math)
        for directory, config, _ in (worker, a100):
            key = config['part']
            src = {**read_json(partial)['sources']['5090'], 'gpu': key}
            rows = [{**first, 'group': g, 'epoch': e} for g, e in reports.schedule(key)]
            reports.overview(directory / 'full', [key], config['common'], rows, {key: src})
            summaries[key] = directory / 'full/summary.json'
        out = self.root / 'combined'
        with self.assertRaisesRegex(ValueError, 'Incomplete schedule'):
            reports.merge([partial, summaries['a100']], out)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            reports.merge([summaries['a100']], out)
        combined = reports.merge(list(summaries.values()), out)
        self.assertEqual(combined['groups'], ['k04-m80', 'k08-m40', 'k16-m20', 'k32-m10'])
        self.assertEqual(len(combined['rows']), 36)
        self.assertTrue(combined['complete'])
        self.assertEqual(len((out / 'by_subject.csv').read_text().splitlines()), 36*7+1)
        self.assertIn('MATH500 Level 5', (out / 'report.html').read_text(encoding='utf-8'))
        self.assertEqual(combined['sources']['a100']['engine']['max_num_seqs'], 16)
        self.assertEqual(combined['sources']['5090']['engine']['max_num_seqs'], 8)
        other = read_json(summaries['5090'])
        other.pop('summary_sha256')
        other['common']['panel_sha256'] = 'changed'
        write_json(summaries['5090'], {**other, 'summary_sha256': digest(other)})
        with self.assertRaisesRegex(ValueError, 'identical'):
            reports.merge(list(summaries.values()), self.root / 'wrong')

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

    def run_part(self, fixture, engine, *, grade=None, before_grade=None):
        job, plan, panel = fixture
        prepared = {'tokenizer': Tokenizer(), 'options': {}, 'eos_id': 3, 'end_id': 2,
                    'prompts': {f'{q["sample_id"]}:try-{a}': [i+1] for i, q in enumerate(panel) for a in range(1,5)}}
        write_json(job / 'runtime/identity.json', {'runtime': {'gpu': f'test-{plan["part"]}', 'versions': {}},
                                                  'prompts_sha256': digest(prepared['prompts']),
                                                  'eos_id': 3, 'end_id': 2, 'math_verify': 'synthetic'})
        rows = runner.saved_rows(job, plan, panel)

        async def grader(directory, index):
            if before_grade is not None:
                await before_grade(index)
            group, epoch = reports.schedule(plan['part'])[index]
            runner.grade_epoch(runner.node_path(directory, group, epoch), panel, group, epoch)

        with redirect_stdout(io.StringIO()), patch('recipe.grading.math_equal', side_effect=grade or (lambda a, b: a == b)):
            asyncio.run(runner.run_nodes(job, plan, panel, rows, prepared, lambda _: engine, lambda *args: args,
                                        SimpleNamespace, 'FINAL_ONLY', grader))
        return rows

    def test_a100_k32_only_with_increased_concurrency_and_frozen_settings(self):
        key = reports.A100_K32
        job, plan, panel = self.fixture(key, size=5)
        self.assertFalse((self.root / 'k16-m20').exists())
        self.assertEqual(list(plan['runs']), ['k32-m10'])
        self.assertEqual(len(reports.schedule(key)) * reports.QUESTIONS * runner.ATTEMPTS, 4608)
        common = plan['common']
        self.assertEqual(common['generation'], read_json(ROOT / 'configs/generation.json'))
        cfg = common['engine']
        self.assertEqual(cfg, {**read_json(ROOT / 'configs/vllm.json'),
                               'max_num_seqs': 16, 'gpu_memory_utilization': .94})
        # Exercise the same engine argument construction as a real worker, without loading HF or CUDA.
        config = SimpleNamespace(model_type='qwen3', max_position_embeddings=32768, to_dict=lambda: {})
        tokenizer = SimpleNamespace(eos_token_id=3, convert_tokens_to_ids=lambda _: 2,
                                    decode=lambda *a, **kw: '<|im_end|>',
                                    apply_chat_template=lambda *a, **kw: [1, 2, 3])
        hf = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: config),
                             AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
        with (patch.dict(sys.modules, transformers=hf, math_verify=SimpleNamespace()),
              patch.object(runner, 'configure_vllm_runtime'), patch.object(runner, 'runtime_identity', return_value={}),
              patch.object(runner, 'environment', return_value={}), patch('importlib.metadata.version', return_value='test')):
            options = runner.generation_inputs(job, plan, panel)['options']
        self.assertEqual((options['max_num_seqs'], options['gpu_memory_utilization']), (16, .94))
        self.assertEqual(options['max_model_len'], 3 + 8192)
        engine = Engine()
        rows = self.run_part((job, plan, panel), engine)
        self.assertEqual(engine.peak, 16)
        self.assertEqual(len(engine.calls), 9 * 5 * 4)
        self.assertEqual([(r['group'], r['epoch']) for r in rows],
                         [('k32-m10', e) for e in (30, 1, 3, 5, 7, 9, 13, 19, 25)])
        progress = read_json(job / 'k32-m10/epoch-030/generation/progress.json')
        self.assertEqual((progress['completed'], progress['concurrency']), (20, 16))
        self.assertEqual(read_json(job / 'complete.json')['nodes'], 9)
        again = Engine()
        self.assertEqual(self.run_part((job, plan, panel), again), rows)
        self.assertEqual(again.calls, [])
        with patch.object(runner, 'QUESTIONS', len(panel)):
            for changes in ({'concurrency': 12}, {'gpu_memory_utilization': .90}):
                with self.assertRaisesRegex(ValueError, 'frozen job'):
                    runner.prepare(job, self.root, key, **changes)
        with self.assertRaisesRegex(ValueError, 'only supported'):
            runner.prepare(job, self.root, 2, concurrency=16)

    def test_a100_prepare_cli_needs_only_k32_and_preserves_custom_settings(self):
        self.fixture(reports.A100_K32)
        cmd = [sys.executable, '-B', str(ROOT / 'dataset/evaluate_structure_fps.py'),
               '--experiment', str(self.root), '--a100-k32', '--prepare-only']
        env = {**os.environ, 'REPEAT_SFT_ROOT': str(self.root), 'HF_HOME': str(self.root / 'cache')}
        for extra in (['--concurrency', '12', '--gpu-memory-utilization', '0.90'], []):
            result = subprocess.run(cmd + extra, env=env, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b'4608 attempts; concurrency=12; gpu_memory_utilization=0.9', result.stdout)
        root = self.root / 'postprocess/math500-pass4-v1'
        self.assertFalse((root / 'part-2').exists())
        self.assertEqual(runner.frozen(root / reports.A100_K32)['groups'], ['k32-m10'])
        conflict = subprocess.run(cmd + ['--part', '2'], env=env, capture_output=True)
        self.assertEqual(conflict.returncode, 2)

    def test_merge_legacy_part2_prefix_and_a100_excludes_overlap(self):
        key = reports.A100_K32
        fixture = self.fixture(key, size=2)
        rows = self.run_part(fixture, Engine())
        a100 = fixture[0] / 'report/summary.json'
        data = read_json(a100)
        common = {**data['common'], 'engine': read_json(ROOT / 'configs/vllm.json')}

        def legacy(part, count):
            out = self.root / f'old-{part}-{count}'
            src = {**data['sources'][key], 'gpu': f'old-{part}'}
            samples = [{**rows[i % 9], 'group': g, 'epoch': e, 'old': True}
                       for i, (g, e) in enumerate(reports.schedule(part)[:count])]
            reports.overview(out, [part], common, samples, {str(part): src})
            return out / 'summary.json'

        first = legacy(1, 18)
        for count in (9, 11, 18):
            second = legacy(2, count)
            result = reports.merge([a100, second, first], self.root / f'combined-{count}')
            self.assertTrue(result['complete'])
            self.assertEqual([(r['group'], r['epoch']) for r in result['rows']],
                             reports.schedule(1) + reports.schedule(2))
            self.assertEqual(result['rows'][27:], rows)
            self.assertEqual(result['sources']['2']['skipped_nodes'], count - 9)
            self.assertEqual(result['sources']['2']['groups'], ['k16-m20'])
            self.assertEqual(result['sources'][key]['engine']['max_num_seqs'], 16)
        with self.assertRaisesRegex(ValueError, 'Incomplete schedule'):
            reports.merge([first, legacy(2, 8), a100], self.root / 'early')
        with self.assertRaisesRegex(ValueError, 'Incomplete schedule'):
            reports.merge([first, legacy(2, 9)], self.root / 'no-a100')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            reports.merge([first, second, a100, a100], self.root / 'duplicate')
        for field, value in [('generation', {'temperature': 0}), ('engine', {'max_num_batched_tokens': 8192})]:
            changed = read_json(a100)
            changed.pop('summary_sha256')
            changed['common'][field].update(value)
            invalid = self.root / 'mismatch.json'
            write_json(invalid, {**changed, 'summary_sha256': digest(changed)})
            with self.assertRaisesRegex(ValueError, 'identical'):
                reports.merge([first, second, invalid], self.root / 'mismatch')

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
