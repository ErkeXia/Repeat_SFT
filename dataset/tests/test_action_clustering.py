"""No downloads: schema, frequency semantics, normalized means, Ward and resume."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.cluster.hierarchy import linkage
from dataset.action_vectors import (aggregate_actions, canonical_action, export_reports, read_steps,
                                    unit_vectors, ward_cuts)
from dataset import cluster_open_actions as runner
from recipe.common import ROOT, digest, file_hash, read_json, write_json, write_jsonl


class ActionTests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def source(self):
        path = self.root / 'extracted_250.jsonl'
        write_jsonl(path, [{'question_id': 'q1', 'row_index': 42, 'steps': [
            {'step_id': 1, 'open_action': ' Case  Split ', 'desc': 'Separate alternatives.'},
            {'step_id': 2, 'open_action': 'case\tSPLIT', 'desc': 'Enumerate alternatives.'}]},
            {'question_id': 'q2', 'row_index': 7, 'steps': [
            {'step_id': 1, 'open_action': 'CASE split', 'desc': 'Enumerate alternatives.'},
            {'step_id': 2, 'open_action': 'Check', 'desc': 'Check consistency <script>alert(1)</script>.'}]}])
        return path

    def test_schema_raw_embedding_text_and_normalization_frequency(self):
        source, steps = read_steps(self.source(), 2)
        self.assertEqual(len(steps), 4)
        self.assertEqual(len({s['normalized_action'] for s in steps}), 2)
        self.assertEqual(steps[0]['embedding_text'], 'Action:  Case  Split \nDescription: Separate alternatives.')
        self.assertEqual(canonical_action(' X\n Y\t '), 'x y')
        self.assertNotEqual(canonical_action('cross-check'), canonical_action('cross check'))
        actions, vectors = aggregate_actions(steps, [[10, 0], [0, 2], [0, 3], [-1, 0]])
        self.assertEqual(actions[0]['frequency'], 3)
        # Normalize each occurrence first; repeated identical descriptions still count.
        np.testing.assert_allclose(vectors[0], np.array([1, 2]) / np.sqrt(5))
        self.assertEqual(actions[0]['representative_descriptions'][0]['desc'], 'Enumerate alternatives.')
        self.assertEqual(len(actions[0]['representative_descriptions']), 2)
        self.assertEqual(sum(a['frequency'] for a in actions), len(steps))
        with self.assertRaises(ValueError):
            read_steps(source, 250)
        flat = self.root / 'flat.json'
        flat.write_text(json.dumps([{'question_id': s['question_id'], 'step_id': s['step_id'],
                                    'open_action': s['open_action'], 'desc': s['desc']} for s in steps]), encoding='utf-8')
        self.assertEqual(len(read_steps(flat, 2)[1]), 4)

    def test_bad_fields_and_duplicate_identity_fail(self):
        source = self.source()
        records = [json.loads(x) for x in source.read_text().splitlines()]
        records[0]['steps'][1]['step_id'] = 1
        write_jsonl(source, records)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            read_steps(source, 2)
        records[0]['steps'][1]['step_id'] = 2
        records[0]['steps'][1]['desc'] = ' '
        write_jsonl(source, records)
        with self.assertRaisesRegex(ValueError, 'desc'):
            read_steps(source, 2)
        for value in ([[0., 0.]], [[float('nan'), 1.]]):
            with self.assertRaises(ValueError):
                unit_vectors(value)

    def test_exact_20_to_25_cuts_and_frequency_ranked_reports(self):
        _, base = read_steps(self.source(), 2)
        steps = []
        for i in range(42):
            for n in range(i % 5 + 1):
                steps.append({**base[-1], 'normalized_action': f'action-{i:02d}', 'open_action': f'Action-{i:02d}',
                              'step_index': len(steps), 'step_id': len(steps)})
        raw = np.random.default_rng(42).normal(size=(len(steps), 12))
        actions, vectors = aggregate_actions(steps, raw)
        counts = list(range(20, 26))
        tree, cuts = ward_cuts(actions, vectors, counts)
        np.testing.assert_allclose(tree, linkage(vectors, method='ward', metric='euclidean'))
        for k, clusters in cuts.items():
            self.assertEqual(len(clusters), k)
            self.assertEqual(sum(c['step_frequency'] for c in clusters), len(steps))
            self.assertEqual(sum(c['action_count'] for c in clusters), 42)
            frequencies = [c['step_frequency'] for c in clusters]
            self.assertEqual(frequencies, sorted(frequencies, reverse=True))
        export_reports(self.root / 'reports', actions, tree, cuts, {'questions': 2, 'steps': len(steps)})
        html = (self.root / 'reports/k20/report.html').read_text(encoding='utf-8')
        self.assertNotIn('<script>alert(1)</script>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertEqual(len(read_json(self.root / 'reports/k25/clusters.json')['clusters']), 25)
        # Height ties must not silently produce fewer than the requested clusters.
        _, tied = ward_cuts(actions, np.tile([1., 0.], (42, 1)), counts)
        self.assertEqual([len(tied[k]) for k in counts], counts)

    def test_chunk_commit_interruption_resume_and_integrity(self):
        spec = {'step_count': 5, 'batch_size': 2}
        job = {'identity': digest(spec), 'spec': spec}
        calls = []
        def failed_encode(texts):
            calls.append(texts)
            if len(calls) == 2:
                raise RuntimeError('simulated interruption')
            return np.array([[len(t), 1.] for t in texts])
        texts = ['a', 'ab', 'abc', 'abcd', 'abcde']
        with self.assertRaises(RuntimeError):
            runner.embed_batches(self.root, job, texts, failed_encode)
        self.assertEqual(list(runner.load_chunks(self.root, job)), [0])
        original = file_hash(self.root / 'embedding/chunks/batch-000000.npy')
        resumed = []
        def encode(texts):
            resumed.extend(texts)
            return np.array([[len(t), 1.] for t in texts])
        matrix = runner.embed_batches(self.root, job, texts, encode)
        self.assertEqual(resumed, texts[2:])
        self.assertEqual(file_hash(self.root / 'embedding/chunks/batch-000000.npy'), original)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)
        payload = self.root / 'embedding/chunks/batch-000002.npy'
        payload.write_bytes(payload.read_bytes() + b'corrupt')
        with self.assertRaisesRegex(ValueError, 'damaged'):
            runner.load_chunks(self.root, job)

    def test_payload_without_commit_retries_and_snapshot_is_independent(self):
        job = {'identity': 'test', 'spec': {'step_count': 1, 'batch_size': 1}}
        with patch.object(runner, 'write_json', side_effect=OSError('crash before commit')):
            with self.assertRaises(OSError):
                runner.embed_batches(self.root, job, ['text'], lambda _: [[1., 0.]])
        self.assertEqual(runner.load_chunks(self.root, job), {})
        runner.embed_batches(self.root, job, ['text'], lambda _: [[1., 0.]])
        source = self.source()
        out = self.root / 'job'; out.mkdir()
        request = {'clusters': [2], 'expected_questions': 2}
        plan = runner.prepare(out, source, request)
        self.assertEqual(runner.verify_setup(out), plan)
        self.assertEqual(runner.prepare(out, source, request), plan)
        result = subprocess.run([sys.executable, '-B', 'dataset/cluster_open_actions.py', '--help'],
                                cwd=out / 'setup/code', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        source.write_text('source changed', encoding='utf-8')
        self.assertEqual(runner.verify_setup(out), plan)
        (out / 'setup/steps.jsonl').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen file'):
            runner.verify_setup(out)


if __name__ == '__main__':
    unittest.main()
