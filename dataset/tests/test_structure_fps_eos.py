"""Offline only. Synthetic training texts, checkpoint fixtures and a tiny random Qwen3."""
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset import evaluate_structure_fps_eos as eos
from recipe.common import ROOT, digest, iter_jsonl, read_json, write_json, write_jsonl
from recipe.encoding import encode_example
from recipe.modeling import attach_adapter
from recipe.replay import IDENTITY_KEYS, tree_hashes

sys.path.insert(0, str(ROOT / 'tests'))
from test_offline import FakeTokenizer
from test_replay import make_checkpoint


def train_row(index):
    question = f'Example <script>{index}</script>'
    row = {'sample_id': str(index), 'question_id': digest(question), 'row_index': index,
           'structure_fps': {'cluster_rank': 1 + index // 80}, 'question': question,
           'messages': [{'role': 'user', 'content': question + ' Actual training prompt.'}],
           'response': '<think>Edited solution.</think>\n' + r'\boxed{4}'}
    encoded = encode_example(FakeTokenizer(), row)
    return dict(row, n_tokens=len(encoded['input_ids']), n_supervised=encoded['supervised_tokens'])


class StopProbeTests(unittest.TestCase):
    def test_seeded_selection_and_supervision(self):
        full = [train_row(i) for i in range(320)]
        rows = eos.select_training_rows(full, 42)
        self.assertEqual(rows, eos.select_training_rows(full, 42))
        self.assertNotEqual(rows, eos.select_training_rows(full, 43))
        self.assertEqual(len(set(r['sample_id'] for r in rows)), 200)
        self.assertEqual([sum(r['row_index']//80 == k for r in rows) for k in range(4)], [50]*4)
        row, tok = rows[0], FakeTokenizer()
        ids = eos.stop_ids(tok)
        info, prefix = eos.training_prefix(tok, row, 10240, ids)
        self.assertEqual(info['target'], 'im_end')
        self.assertEqual(info['target_position'], row['n_tokens'] - 2)
        self.assertEqual(tok.decode(prefix), tok.apply_chat_template(row['messages'], add_generation_prompt=True)
                         + row['response'])
        self.assertEqual(prefix.count(ids['im_end']), 1)  # Only the user's masked delimiter.
        with self.assertRaisesRegex(ValueError, 'encoding changed'):
            eos.training_prefix(tok, row, 10, ids)
        full[2] = full[1]
        with self.assertRaisesRegex(ValueError, 'distinct'):
            eos.select_training_rows(full, 42)

    def test_supervised_base_eos_at_same_boundary(self):
        tok, row = FakeTokenizer(), train_row(3)
        ids = eos.stop_ids(tok)
        old_info, old_prefix = eos.training_prefix(tok, row, 10240, ids)
        row['assistant_end_token'] = '<|endoftext|>'
        info, prefix = eos.training_prefix(tok, row, 10240, ids)
        self.assertEqual(info['target'], 'endoftext')
        self.assertEqual(prefix, old_prefix)
        self.assertEqual(info['prefix_sha256'], old_info['prefix_sha256'])
        self.assertNotIn(ids['endoftext'], prefix)
        encoded = encode_example(tok, row)
        with patch.object(eos, 'encode_example', return_value=encoded):
            encoded['labels'][encoded['assistant_end']] = -100
            with self.assertRaisesRegex(ValueError, 'one supervised'):
                eos.training_prefix(tok, row, 10240, ids)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('peft', 'torch', 'transformers')), 'LoRA deps')
    def test_probability_matches_full_causal_forward_with_lora(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok, row = FakeTokenizer(), train_row(12)
        ids = eos.stop_ids(tok)
        encoded = encode_example(tok, row)
        info, prefix = eos.training_prefix(tok, row, 10240, ids)
        torch.manual_seed(42)
        base = Qwen3ForCausalLM(Qwen3Config(vocab_size=160, hidden_size=32, intermediate_size=48,
                                num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                head_dim=8, bos_token_id=1, eos_token_id=3, pad_token_id=3))
        ft = dict(read_json(ROOT / 'configs/baseline.json')['finetuning'], rank=2, alpha=4)
        model = attach_adapter(base, ft, {'id': 'synthetic', 'revision': 'a'*40}).eval()
        with torch.inference_mode():
            for name, param in model.named_parameters():
                if 'lora_B.' in name:
                    param.normal_(0.0, 0.05)
            logits = model(input_ids=torch.tensor([encoded['input_ids']]), use_cache=False).logits
            gold = logits[0, info['target_position'] - 1].double()
            actual = eos.score_prefix(model, prefix, ids)
        for name, idx in ids.items():
            self.assertAlmostEqual(actual['p_'+name], gold.softmax(-1)[idx].item(), places=7)
            self.assertEqual(actual['rank_'+name], 1 + int((gold > gold[idx]).sum()))
        self.assertAlmostEqual(actual['p_stop'], gold.softmax(-1)[[2, 3]].sum().item(), places=7)
        self.assertEqual(actual['top1_id'], int(gold.argmax()))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch required')
class StopRunTests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(tmp.cleanup)
        self.run_dir = run = Path(tmp.name).resolve() / 'k04-m80'
        self.out = run / 'evaluations/eos-train200-s42-v1'
        write_jsonl(run / 'data/train.jsonl', (train_row(i) for i in range(320)))
        write_jsonl(run / 'data/holdout.jsonl', [{'sample_id': 'never-use'}])
        FakeTokenizer().save_pretrained(run / 'tokenizer')
        cfg = dict(read_json(ROOT / 'configs/baseline.json'), expected_train_size=320,
                   epochs=30, checkpoint_epochs=[0, 30])
        meta = {'config': cfg, 'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a'*40},
                'max_length': 10240, 'data_files': tree_hashes(run / 'data'),
                'tokenizer_files': tree_hashes(run / 'tokenizer'), 'semantics': {}}
        meta['config_sha256'] = digest({k: meta[k] for k in IDENTITY_KEYS})
        write_json(run / 'run.json', meta)
        for epoch in (0, 30):
            make_checkpoint(run / f'checkpoints/epoch-{epoch:03d}', meta, epoch)

    def test_wrong_checkpoint_or_changed_training_text_rejected(self):
        marker = self.run_dir / 'checkpoints/epoch-030/complete.json'
        write_json(marker, dict(read_json(marker), step=1))
        with self.assertRaisesRegex(ValueError, 'update step'):
            eos.check_run(self.run_dir)
        write_jsonl(self.run_dir / 'data/train.jsonl', [train_row(12)])
        with self.assertRaisesRegex(ValueError, 'Frozen run input'):
            eos.check_run(self.run_dir)

    def test_interrupted_and_resumed_two_epoch_cli(self):
        import torch
        run, out = self.run_dir, self.out
        calls = []
        interrupted = False

        def load(path, **kwargs):
            model = torch.nn.Module()
            model.w = torch.nn.Parameter(torch.zeros(1))
            late = path.name == 'epoch-030'

            def forward(input_ids, attention_mask, use_cache):
                nonlocal interrupted
                if late and len(calls) == 206 and not interrupted:
                    interrupted = True
                    raise KeyboardInterrupt()
                calls.append(input_ids.tolist())
                weights = [1, 2, 5, 2] if late else [1, 2, 1, 6]
                return SimpleNamespace(last_hidden_state=torch.tensor([[weights]]).double().log())

            model.model, model.lm_head = forward, torch.nn.Identity()
            return model

        argv = ['evaluate_structure_fps_eos.py', '--run', str(run)]
        tf = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer()))
        with (patch.dict(os.environ, REPEAT_SFT_ROOT=str(run.parent), HF_HOME=str(run.parent / 'hf')),
              patch.dict(sys.modules, transformers=tf), patch.object(sys, 'argv', argv),
              patch.object(eos, 'load_model', side_effect=load) as loader, redirect_stdout(io.StringIO())):
            with patch.object(sys, 'argv', argv + ['--prepare-only']):
                eos.main()
            loader.assert_not_called()
            with self.assertRaises(KeyboardInterrupt):
                eos.main()
            self.assertEqual(len(list(iter_jsonl(out / 'epoch-030/samples.jsonl'))), 6)
            self.assertFalse((out / 'summary.json').exists())
            with (out / 'epoch-030/samples.jsonl').open('ab') as f:
                f.write(b'{"partial":')
            eos.main()
            eos.main()
            self.assertEqual(loader.call_count, 3)
        self.assertEqual(len(calls), 400)
        self.assertEqual(calls[:200], calls[200:])
        self.assertTrue(all(FakeTokenizer().decode(x[0]).endswith(r'\boxed{4}') for x in calls))
        summary = read_json(out / 'summary.json')
        a, b = summary['epochs']
        self.assertEqual(a['targets_im_end'], 200)
        self.assertEqual(b['targets_endoftext'], 0)
        self.assertAlmostEqual(a['mean_p_im_end'], .1)
        self.assertAlmostEqual(a['mean_p_endoftext'], .6)
        self.assertEqual(a['median_rank_im_end'], 3)
        self.assertAlmostEqual(b['mean_p_stop'], .7)
        self.assertEqual(summary['preference_endoftext_to_im_end'], 200)
        with (out / 'comparison.csv').open(encoding='utf-8') as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 200)
        self.assertAlmostEqual(float(pairs[0]['delta_p_im_end']), .4)
        self.assertEqual(len(list(iter_jsonl(out / 'setup/train.jsonl'))), 200)
        page = (out / 'report.html').read_text(encoding='utf-8')
        self.assertEqual(page.count('<details>'), 200)
        self.assertIn('&lt;script&gt;', page)
        self.assertNotIn('<script>', page)


if __name__ == '__main__':
    unittest.main()
