"""Small synthetic FPS inventories, including the split MATH500 transfers."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from dataset import check_structure_fps_checkpoints as check
from recipe.common import ROOT, digest, file_hash, read_json, write_json
from recipe.replay import tree_hashes

sys.path.insert(0, str(ROOT / 'tests'))
from test_replay import make_checkpoint


class FPSCheckpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def group(self, name, epochs, *, with_state=False):
        run = self.root / name
        cfg = read_json(ROOT / 'configs/baseline.json')
        cfg.update(expected_train_size=320, epochs=30, checkpoint_epochs=list(check.EPOCHS))
        meta = {'config': cfg, 'model': {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a' * 40},
                'semantics': {}, 'data_files': {'train.jsonl': digest(name)}, 'tokenizer_files': {}}
        meta['config_sha256'] = digest(meta)
        write_json(run / 'run.json', meta)
        for epoch in epochs:
            folder = run / 'checkpoints' / f'epoch-{epoch:03d}'
            make_checkpoint(folder, meta, epoch)
            if with_state:
                with zipfile.ZipFile(folder / 'training_state.pt', 'w') as archive:
                    archive.writestr('training_state/data.pkl', b'synthetic')
            else:
                (folder / 'training_state.pt').unlink()
        return run

    def test_full_read_only_and_optional_experiment_manifest(self):
        hashes = {}
        for group in check.GROUPS:
            run = self.group(group, check.EPOCHS, with_state=True)
            for epoch in check.EPOCHS:
                hashes[f'{group}/{epoch}'] = file_hash(run / f'checkpoints/epoch-{epoch:03d}/complete.json')
        write_json(self.root / 'complete.json', {'checkpoint_markers': hashes})
        before = tree_hashes(self.root)
        with redirect_stdout(io.StringIO()) as output:
            self.assertTrue(check.inventory(self.root))
        self.assertIn('LoRA=72/72  LoRA+State=72/72', output.getvalue())
        self.assertEqual(before, tree_hashes(self.root))
        hashes['k04-m80/0'] = 'wrong'
        cells, _ = check.inspect_group(self.root / 'k04-m80', hashes)
        self.assertEqual(cells[0], '!')

    def test_three_inference_only_groups_do_not_count_as_complete(self):
        for name in ('k04-m80', 'k08-m40', 'k32-m10'):
            self.group(name, check.MATH_EPOCHS)
        with redirect_stdout(io.StringIO()) as output:
            self.assertFalse(check.inventory(self.root))
        self.assertIn('LoRA=27/72  LoRA+State=0/72', output.getvalue())
        self.assertIn('k16-m20  整个模型目录缺失', output.getvalue())
        self.assertIn('epoch 0, 2, 4, 6, 8, 10, 16, 22, 28', output.getvalue())
        self.assertEqual(output.getvalue().count('9/9'), 3)

    def test_corrupt_missing_and_wrong_step_are_isolated(self):
        run = self.group('k16-m20', range(6), with_state=True)
        base = run / 'checkpoints'
        (base / 'epoch-000/adapter_model.safetensors').write_bytes(b'tampered')
        (base / 'epoch-001/training_state.pt').write_bytes(b'truncated')
        (base / 'epoch-002/complete.json').unlink()
        marker = base / 'epoch-003/complete.json'
        write_json(marker, dict(read_json(marker), step=320))
        (base / 'epoch-004/adapter_config.json').unlink()
        cells, _ = check.inspect_group(run, None)
        self.assertEqual(''.join(cells[e] for e in range(7)), '!W!!!S-')
        (run / 'run.json').unlink()
        cells, _ = check.inspect_group(run, None)
        self.assertEqual((cells[5], cells[6]), ('?', '-'))


if __name__ == '__main__':
    unittest.main()
