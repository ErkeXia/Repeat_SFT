"""Actual 100 edited texts, synthetic tokenizer/child checkpoints; no downloads/GPU."""
from copy import deepcopy
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from dataset import train_edited_high100 as high
from dataset.likelihood_training import tree_hashes, verify_bundle
from dataset.tests.test_curated_high5 import FAKE_TRAIN
from dataset.tests.test_likelihood import Tokenizer
from recipe.common import ROOT, digest, file_hash, iter_jsonl, read_json, validate_prepared, write_json, write_jsonl
from recipe.data import adapt_sft
from recipe.extension import plan_extension
from recipe.pipeline import Pipeline


class WordTokenizer(Tokenizer):
    """Reversible, compact fake encoding so real long responses fit offline fixtures."""
    def __init__(self):
        self.vocab = dict(self.specials)
        self.reverse = {v: k for k, v in self.vocab.items()}

    def encode(self, text, add_special_tokens=False):
        special = '|'.join(re.escape(s) for s in self.specials)
        result = []
        for part in re.findall(special + r'|\n|[^\S\n]+|[^\s<]+|<', text):
            if part not in self.vocab:
                index = len(self.vocab) + 1
                self.vocab[part] = index
                self.reverse[index] = part
            result.append(self.vocab[part])
        return result

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.reverse[i] for i in ids)


class EditedHighTests(unittest.TestCase):
    def setUp(self):
        temporary = ROOT / '.test_tmp'
        temporary.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary, prefix='edited-high-')
        self.root = Path(self.temp.name).resolve()
        assert self.root.is_relative_to(temporary.resolve())
        self.addCleanup(self.temp.cleanup)
        if os.name == 'nt':
            rename = Path.rename
            def retry(path, target):
                assert path.resolve().is_relative_to(self.root) and Path(target).resolve().is_relative_to(self.root)
                for attempt in range(21):
                    try:
                        return rename(path, target)
                    except PermissionError:
                        if attempt == 20:
                            raise
                        time.sleep(.1)
            context = patch.object(Path, 'rename', retry)
            context.start()
            self.addCleanup(context.stop)
        self.source, self.out = self.root / 'original', self.root / 'edited'
        self.out.mkdir()
        self.config = read_json(ROOT / 'configs/baseline.json')
        # Distinct seed/LR demonstrate inheritance from actual old metadata.
        self.config.update(seed=17, learning_rate=8e-6, expected_train_size=100, epochs=16,
                           checkpoint_epochs=[0, 1, 2, 4, 8, 10, 12, 14, 16], recovery_every_steps=100)
        self.edited = list(iter_jsonl(high.OUTPUT / 'high/train.jsonl'))
        originals = {r['row_index']: adapt_sft(r['raw_record'], r['row_index'])
                     for r in iter_jsonl(high.OUTPUT / 'originals.jsonl') if r['group'] == 'high'}
        self.rows = [originals[r['row_index']] for r in self.edited]
        self.make_source()
        self.before = tree_hashes(self.source)
        self.request = {'source_experiment': str(self.source), 'edited_data': str(high.OUTPUT)}

    def make_source(self):
        bundle = self.source / 'bundle'
        prepared = bundle / 'prepared/high'
        (prepared / 'tokenizer').mkdir(parents=True)
        (prepared / 'tokenizer/test.json').write_text('{}', encoding='utf-8')
        (prepared / 'chat_template.jinja').write_text('offline template', encoding='utf-8')
        write_jsonl(prepared / 'train.jsonl', self.rows)
        for name in ('holdout.jsonl', 'panel.jsonl', 'overlap_references.jsonl'):
            write_jsonl(prepared / name, [])
        model = {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a' * 40}
        write_json(prepared / 'manifest.json', {'model': model, 'arguments': {'max_length': 10240},
                   'files': tree_hashes(prepared)})
        write_json(bundle / 'code/manifest.json', {'code_sha256': 'synthetic-old-code'})
        write_json(bundle / 'config.json', self.config)
        parent = {'protocol': 'likelihood-extremes-lora-100x16-v1', 'config': self.config,
                  'model': model, 'max_length': 10240, 'files': tree_hashes(bundle)}
        parent['identity'] = digest(parent)
        write_json(bundle / 'plan.json', parent)
        run = self.source / 'high'
        (run / 'data').mkdir(parents=True)
        for file in prepared.iterdir():
            if file.is_file():
                shutil.copy2(file, run / 'data' / file.name)
        shutil.copytree(prepared / 'tokenizer', run / 'tokenizer')
        write_json(run / 'run.json', {'config': self.config, 'model': model,
                   'prepared_manifest_sha256': file_hash(prepared / 'manifest.json'),
                   'max_length': 10240, 'code_sha256': 'synthetic-old-code',
                   'data_files': tree_hashes(run / 'data'), 'tokenizer_files': tree_hashes(run / 'tokenizer'),
                   'semantics': {'batch_size': 1, 'gradient_accumulation_steps': 1,
                                 'dtype': 'bfloat16', 'full_parameter': False}})

    def prepare(self):
        tokenizer = WordTokenizer()
        def load(path, **kwargs):
            self.assertEqual(kwargs, {'local_files_only': True})
            self.assertEqual(path, self.source / 'bundle/prepared/high/tokenizer')
            return tokenizer
        module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
        with patch.dict(sys.modules, {'transformers': module}), patch('builtins.print'):
            self.plan = high.prepare(self.out, self.request)
        return self.plan

    def fake_trainer(self):
        code = self.out / 'bundle/code'
        (code / 'train.py').write_text(FAKE_TRAIN, encoding='utf-8')
        manifest = read_json(code / 'manifest.json')
        manifest['files']['train.py'] = file_hash(code / 'train.py')
        manifest['code_sha256'] = digest(manifest['files'])
        write_json(code / 'manifest.json', manifest)
        plan = read_json(self.out / 'bundle/plan.json')
        plan.pop('identity')
        plan['files'] = tree_hashes(self.out / 'bundle')
        plan['files'].pop('plan.json')
        plan['identity'] = digest(plan)
        write_json(self.out / 'bundle/plan.json', plan)
        self.plan = verify_bundle(self.out)

    def test_actual_100_paired_texts_supervision_config_and_source_preserved(self):
        plan = self.prepare()
        expected = deepcopy(self.config)
        expected['checkpoint_epochs'] = [0,1,2,3,4,5,6,7,8,16]
        self.assertEqual(plan['config'], expected)
        self.assertEqual(plan['updates_per_group'], 1600)
        self.assertEqual(self.config['checkpoint_epochs'], [0,1,2,4,8,10,12,14,16])
        prepared = self.out / 'bundle/prepared/train'
        self.assertEqual(validate_prepared(prepared)['stats']['train'], 100)
        rows = list(iter_jsonl(prepared / 'train.jsonl'))
        inspections = list(iter_jsonl(prepared / 'inspection.jsonl'))
        self.assertEqual(len(rows), 100)
        for row, edited, old, inspection in zip(rows, self.edited, self.rows, inspections):
            self.assertEqual({k: v for k, v in row.items() if k not in ('n_tokens', 'n_supervised')}, edited)
            self.assertEqual(row['curation']['original_sample_id'], old['sample_id'])
            self.assertNotEqual(row['sample_id'], old['sample_id'])
            self.assertNotIn('initial_likelihood', row)
            self.assertEqual(row['n_supervised'], inspection['supervised_tokens'])
            self.assertEqual(inspection['supervised_text'], row['response'] + '<|im_end|>')
            self.assertIn('stop thinking.\n</think>', inspection['supervised_text'])
            self.assertNotIn('**Final Answer**', inspection['masked_prompt_text'])
            self.assertEqual(inspection['tail_tokens'][-2]['text'], '<|im_end|>')
            self.assertEqual(inspection['tail_tokens'][-2]['id'], inspection['tail_tokens'][-2]['label'])
            self.assertEqual(inspection['tail_tokens'][-1]['label'], -100)
        self.assertEqual(tree_hashes(self.source), self.before)
        self.assertFalse((self.out / 'train').exists())

    def test_pairing_mismatch_reorder_and_wrong_protocol_rejected(self):
        original = deepcopy(self.rows)
        original[0], original[1] = original[1], original[0]
        with self.assertRaisesRegex(ValueError, 'actual original high training list/order'):
            high.paired_rows(self.edited, original)
        edited = deepcopy(self.edited)
        edited[0]['messages'][0]['content'] += 'changed'
        with self.assertRaisesRegex(ValueError, 'changed original messages'):
            high.paired_rows(edited, self.rows)
        wrong = deepcopy(self.config)
        wrong['epochs'] = 64
        with self.assertRaisesRegex(ValueError, '16 epochs'):
            high.training_config(wrong)

    def test_overlength_and_overlap_fail_without_dropping_rows(self):
        with patch.object(high, 'encode_example', return_value=None):
            with self.assertRaisesRegex(ValueError, 'no truncation or replacement'):
                self.prepare()
        self.assertFalse((self.out / 'bundle').exists())
        with patch.object(high.OverlapIndex, 'match', return_value={'other_id': 'test'}):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                self.prepare()
        self.assertFalse((self.out / 'bundle').exists())

    def test_child_pause_resume_full_milestones_and_future_extension(self):
        self.prepare()
        self.fake_trainer()
        with Pipeline(self.out) as pipeline:
            self.assertFalse(high.execute(self.out, self.plan, pipeline, stop_after=137))
            commands = list(iter_jsonl(self.out / 'commands.jsonl'))
            self.assertIn('--data', commands[-1]['command'])
            self.assertNotIn('--resume', commands[-1]['command'])
            first = tree_hashes(self.out / 'train/checkpoints/epoch-001')
            state = torch.load(self.out / 'train/recovery/step-00000137/training_state.pt', weights_only=False)
            self.assertEqual((state['cursor']['epoch_index'], state['cursor']['position']), (1,37))
            self.assertEqual(state['scheduler']['last_epoch'], 137)
            self.assertIn('rng', state)
            # Resume is self-contained, even when the original source goes away.
            self.source.rename(self.root / 'moved-original')
            self.assertEqual(verify_bundle(self.out), self.plan)
            self.assertTrue(high.execute(self.out, self.plan, pipeline))
            self.assertEqual(tree_hashes(self.out / 'train/checkpoints/epoch-001'), first)
            commands = list(iter_jsonl(self.out / 'commands.jsonl'))
            self.assertIn('--resume', commands[-1]['command'])
            self.assertTrue(commands[-1]['command'][-1].endswith('step-00000137'))
            self.assertTrue(high.execute(self.out, self.plan, pipeline))
            self.assertEqual(list(iter_jsonl(self.out / 'commands.jsonl')), commands)
        self.assertEqual(len(list((self.out / 'train/checkpoints').iterdir())), 10)
        for epoch in high.EPOCHS:
            checkpoint = self.out / 'train/checkpoints' / f'epoch-{epoch:03d}'
            self.assertEqual(read_json(checkpoint / 'complete.json')['step'], epoch * 100)
            self.assertTrue((checkpoint / 'training_state.pt').exists())
        extension = plan_extension(self.out / 'train', self.root / 'extended/train',
                                   additional_epochs=16, checkpoint_every=8)
        self.assertEqual(extension['target_epochs'], [24,32])
        self.assertEqual((extension['start_step'], extension['total_steps'], extension['additional_updates']), (1600,3200,1600))

    def test_frozen_tampering_and_missing_milestone_rejected(self):
        self.prepare()
        self.fake_trainer()
        with Pipeline(self.out) as pipeline:
            self.assertTrue(high.execute(self.out, self.plan, pipeline))
        marker = self.out / 'train/checkpoints/epoch-003/complete.json'
        marker.rename(marker.with_name('saved-marker.json'))
        with self.assertRaises((ValueError, FileNotFoundError)):
            high.training_complete(self.out, self.plan)
        text = self.out / 'bundle/prepared/train/train.jsonl'
        text.write_bytes(text.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            verify_bundle(self.out)

    def test_interrupted_initialization_preserved_and_restart(self):
        self.prepare()
        self.fake_trainer()
        with Pipeline(self.out) as pipeline:
            with patch.dict(os.environ, {'CURATED_TEST_FAIL_INIT': '1'}):
                with self.assertRaises(RuntimeError):
                    high.execute(self.out, self.plan, pipeline)
            self.assertTrue(high.execute(self.out, self.plan, pipeline))
        archived = list((self.out / 'incomplete_initializations').glob('train-*/partial.txt'))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(), 'preserve this attempt')
        self.assertEqual(tree_hashes(self.source), self.before)


if __name__ == '__main__':
    unittest.main()
