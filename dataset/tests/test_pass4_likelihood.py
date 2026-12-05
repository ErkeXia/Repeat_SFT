"""Offline tests for scoring the exact cleaned references selected by pass@4."""
import asyncio
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import score_pass4_references as scorer
from dataset.likelihood_utils import encode_full, load_scores
from dataset.prepare_base_pass4 import prepare_selection
from dataset.tests.test_likelihood import Tokenizer, output
from recipe.common import ROOT, file_hash, iter_jsonl, read_json, write_json, write_jsonl
from recipe.data import adapt_sft


class Engine:
    def __init__(self, fail_request=None):
        self.calls, self.fail_request = [], fail_request
    async def generate(self, prompt, sampling, rid):
        self.calls.append(rid)
        await asyncio.sleep(0)
        if rid == self.fail_request:
            raise RuntimeError('simulated interruption')
        yield output({'input_ids': prompt['prompt_token_ids']}, -.5)
    async def abort(self, rid):
        pass


class Pass4LikelihoodTests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source, self.out = self.root / 'pass4', self.root / 'likelihood'
        self.out.mkdir()
        self.originals = [adapt_sft({'question': f'{i}+1? <script>test</script>', 'answer': str(i+1),
            'response': '<think>' + ('long reasoning. ' * 900 if i == 0 else 'short reasoning') + '</think>\\boxed{1}',
            'data_source': 'synthetic'}, row_index) for i, row_index in enumerate([512, 99, 15000, 3])]
        for row in self.originals:
            row.pop('original_metadata')  # Actual cleaned bundles have no raw publisher metadata.
        clean = self.root / 'clean'
        write_jsonl(clean / 'cleaned.jsonl', self.originals)
        write_json(clean / 'summary.json', {'complete': True, 'counts': {'cleaned': 4},
                   'files': {'cleaned.jsonl': file_hash(clean / 'cleaned.jsonl')}})
        setup = self.source / 'setup'
        prepare_selection(clean, setup / 'selection', size=4, min_chars=0, max_chars=30000)
        write_json(setup / 'tokenizer/tokenizer_config.json', {'fake': True})
        plan = {'protocol': 'cleaned-math-cot-base-pass4-v1', 'model_mode': 'base_only_no_adapter', 'questions': 4,
                'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a'*40},
                'files': {p.relative_to(setup).as_posix(): file_hash(p) for p in setup.rglob('*') if p.is_file()}}
        write_json(setup / 'plan.json', plan)
        write_json(setup / 'complete.json', {'plan_sha256': file_hash(setup / 'plan.json')})
        self.request = {'pass4_run': str(self.source), 'limit': None, 'concurrency': 1,
                        'max_num_batched_tokens': 1024, 'gpu_memory_utilization': .85}
        transformers = ModuleType('transformers')
        transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(
            model_type='qwen3', max_position_embeddings=32768,
            to_dict=lambda: {'model_type': 'qwen3', 'max_position_embeddings': 32768}))
        for patcher in (patch.dict(sys.modules, {'transformers': transformers}),
                        patch.object(scorer, 'versions', return_value={'vllm': '0.11.0', 'torch': 'test'})):
            patcher.start(); self.addCleanup(patcher.stop)
        self.tokenizer = Tokenizer()

    def prepared(self):
        job = scorer.prepare(self.out, self.source, self.request)
        rows = list(scorer.reference_rows(self.out / 'setup'))
        index = scorer.prepare_index(self.out, job, rows, self.tokenizer)
        return job, rows, index

    def test_exact_reference_selection_nonsequential_ids_and_long_answer(self):
        before = {str(p): file_hash(p) for p in self.source.rglob('*') if p.is_file()}
        job, rows, index = self.prepared()
        source_rows = list(iter_jsonl(self.source / 'setup/selection/samples.jsonl'))
        self.assertEqual(rows, source_rows)
        self.assertEqual({r['row_index'] for r in rows}, {512, 99, 15000, 3})
        self.assertGreater(max(r['total_tokens'] for r in index), 10240)
        for row, desc in zip(rows, index):
            encoded = encode_full(self.tokenizer, row, job['spec']['context_length'])
            self.assertEqual(encoded['supervised_text'], row['response'] + '<|im_end|>')
            self.assertEqual(desc['pass4_sample_id'], 'math-cot-pass4-' + row['question_id'])
            self.assertTrue(all(x == -100 for x in encoded['labels'][:encoded['prompt_length']]))
            self.assertEqual(encoded['labels'][-1], -100)
        self.assertEqual(before, {str(p): file_hash(p) for p in self.source.rglob('*') if p.is_file()})
        self.assertEqual(scorer.prepare(self.out, self.source, self.request), job)
        self.assertEqual(scorer.prepare_index(self.out, job, rows, self.tokenizer), index)
        with self.assertRaisesRegex(ValueError, 'Resume arguments'):
            scorer.prepare(self.out, self.source, {**self.request, 'concurrency': 8})
        changed = deepcopy(job); changed['spec']['context_length'] = 300
        other = self.root / 'small'; other.mkdir()
        with self.assertRaisesRegex(ValueError, 'no sample was truncated'):
            scorer.prepare_index(other, changed, rows, self.tokenizer)

    def test_interrupt_resume_scores_once_and_reports_joinable_metrics(self):
        job, rows, index = self.prepared()
        failing = Engine(fail_request=f'reference-{rows[1]["row_index"]}')
        with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
            asyncio.run(scorer.score_pending(failing, None, self.out, job, rows, self.tokenizer, index, {}))
        done = load_scores(self.out, job, index)
        self.assertEqual(set(done), {rows[0]['row_index']})
        record = self.out / f'records/row-{rows[0]["row_index"]:05d}.json'
        sha = file_hash(record)
        partial = scorer.build_report(self.out, job, rows, index)
        self.assertEqual(partial['scored_rows'], 1)
        self.assertFalse((self.out / 'complete.json').exists())
        engine = Engine()
        asyncio.run(scorer.score_pending(engine, None, self.out, job, rows, self.tokenizer, index, done))
        self.assertEqual(engine.calls, [f'reference-{r["row_index"]}' for r in rows[1:]])
        self.assertEqual(file_hash(record), sha)
        summary = scorer.build_report(self.out, job, rows, index)
        self.assertTrue(summary['complete'])
        self.assertEqual(summary['scored_rows'], 4)
        self.assertAlmostEqual(summary['all']['mean_normalized_likelihood'], math.exp(-.5))
        self.assertEqual(summary['all']['mean_nll'], .5)
        scores = list(iter_jsonl(self.out / 'report/scores.jsonl'))
        self.assertEqual({r['pass4_sample_id'] for r in scores}, {'math-cot-pass4-' + r['question_id'] for r in rows})
        self.assertEqual([r['row_index'] for r in scores], sorted(r['row_index'] for r in rows))
        text = (self.out / 'report/report.html').read_text(encoding='utf-8')
        self.assertNotIn('<script>test</script>', text)
        self.assertIn('&lt;script&gt;test&lt;/script&gt;', text)
        self.assertTrue((self.out / 'complete.json').exists())

    def test_frozen_code_runs_without_repo_and_corruption_is_rejected(self):
        job, rows, index = self.prepared()
        result = subprocess.run([sys.executable, '-B', 'dataset/score_pass4_references.py', '--help'],
                                cwd=self.out / 'setup/code', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--pass4-run', result.stdout)
        source_samples = self.source / 'setup/selection/samples.jsonl'
        source_samples.write_bytes(b'changed')
        self.assertEqual(scorer.verify_job(self.out), job)  # Frozen copy is independent of source.
        (self.out / 'setup/selection/samples.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen input/code'):
            scorer.verify_job(self.out)

    def test_smoke_limit_is_explicit_and_cannot_hide_unexpected_rows(self):
        self.request['limit'] = 2
        job = scorer.prepare(self.out, self.source, self.request)
        rows = list(scorer.reference_rows(self.out / 'setup', 2))
        self.assertEqual(len(rows), 2)
        self.assertEqual(job['spec']['selected_rows'], 2)
        self.assertEqual(job['spec']['source_questions'], 4)
        with self.assertRaises(ValueError):
            list(scorer.reference_rows(self.out / 'setup', 5))


if __name__ == '__main__':
    unittest.main()
