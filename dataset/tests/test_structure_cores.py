"""Synthetic CPU checks for centroid geometry, identity joins, subset exports and resume."""
import contextlib
from fractions import Fraction
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset import sample_embeddings as embeddings
from dataset import scan_structure_ward as ward
from dataset import select_structure_cores as a
from recipe.common import digest, file_hash, iter_jsonl, read_json, write_json, write_jsonl


class StructureCoreTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source, self.embedding, self.scan, self.out = [self.root / name for name in ('source', 'embedding', 'scan', 'cores')]
        sizes = [12-i//4 for i in range(40)]
        raw_labels = np.repeat(np.arange(40), sizes)
        rng = np.random.default_rng(42)
        points = np.eye(40)[raw_labels] + rng.normal(scale=.002, size=(sum(sizes), 40))
        points = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
        self.n, self.dimension = points.shape
        order = rng.permutation(self.n)
        self.values, self.raw_labels = points[order], raw_labels[order]
        self.original = [{'question_id': f'q-{i:04d}', 'row_index': i+20000, 'status': 'ok', 'unresolved_reason': None,
                          'question': f'Original question {i}?\nKeep whitespace  ', 'response': f'完整参考解答 {i}.\nFinal answer.',
                          'steps': [{'step_id': 1, 'action': 'Strategy Selection & Setup',
                                     'desc': 'Choose a route that preserves all stated conditions.'}]} for i in range(self.n)]
        write_jsonl(self.source / 'exports/valid_annotations.jsonl', self.original[::-1])
        write_json(self.source / 'exports/manifest.json', {'complete': True, 'questions': self.n, 'valid_total': self.n,
                   'invalid_total': 0, 'pending_total': 0,
                   'files': {'valid_annotations.jsonl': file_hash(self.source / 'exports/valid_annotations.jsonl')}})
        annotations = self.root / 'annotations.jsonl'
        write_jsonl(annotations, ({'question_id': self.original[i]['question_id'], 'annotation': self.original[i]['steps']} for i in order))
        with contextlib.redirect_stdout(io.StringIO()):
            ep = embeddings.prepare(self.embedding, annotations, self.source,
                {'annotations': str(annotations), 'source_run': str(self.source), 'embedding_run': None,
                 'revision': 'a'*40, 'expected_questions': self.n, 'batch_size': 16, 'max_tokens': 4096, 'max_batch_tokens': 512})
            inputs = list(iter_jsonl(self.embedding / 'setup/inputs.jsonl'))
            index = [{k: r[k] for k in ('matrix_row', 'question_id', 'row_index', 'step_count')} for r in inputs]
            ward.save_array(self.embedding / 'structure_embeddings.npy', self.values)
            write_jsonl(self.embedding / 'sample_index.jsonl', index)
            spec = {'questions': self.n, 'dimension': self.dimension, 'plan_identity': ep['identity']}
            job = {'identity': digest(spec), 'spec': spec}
            write_json(self.embedding / 'embedding/job.json', job)
            write_json(self.embedding / 'summary.json', {'questions': self.n, 'embedding_dimension': self.dimension,
                       'job_identity': job['identity'], 'plan_identity': ep['identity']})
            names = ('structure_embeddings.npy', 'sample_index.jsonl', 'summary.json')
            write_json(self.embedding / 'complete.json', {'questions': self.n, 'job_identity': job['identity'],
                       'plan_identity': ep['identity'], 'files': {name: file_hash(self.embedding / name) for name in names}})
            self.sp = ward.prepare(self.scan, self.embedding, {'source': str(self.embedding), 'criterion': 'count',
                't_values': [40], 'size_threshold': 100, 'expected_questions': self.n})
            # A committed t=40 cut is sufficient even if the wider scan has not finished.
            ward.write_cut(self.scan, self.sp, index, 40, self.raw_labels)
        self.request = {'scan_run': str(self.scan), 't': 40, 'top_clusters': 32,
                        'keep_fraction': '3/5', 'embedding_run': None, 'source_run': None}

    def prepare(self):
        return a.prepare(self.out, self.request)

    def test_centroid_uses_all_samples_with_exact_ceil_and_deterministic_ties(self):
        values = np.array([[1., 0], [1., 0], [-1., 0], [0, 1.], [0, -1.]])
        centroid, rows, distances, count = a.rank_by_centroid(values, [4, 3, 2, 1, 0], '0.6')
        np.testing.assert_allclose(centroid, [.2, 0])
        self.assertEqual(rows.tolist(), [0, 1, 3, 4, 2])
        np.testing.assert_allclose(distances, [.8, .8, np.sqrt(1.04), np.sqrt(1.04), 1.2])
        self.assertEqual(count, 3)
        self.assertFalse(np.allclose(centroid, values[rows[:count]].mean(axis=0)))
        self.assertEqual(a.keep_count(5, '0.6'), 3)
        self.assertEqual(a.keep_count(101, '0.6'), 61)
        self.assertEqual(a.keep_count(100, '0.6'), 60)
        self.assertEqual(a.keep_count(1, '0.6'), 1)
        centroid, rows, _, _ = a.rank_by_centroid(np.array([[1., 0], [-1., 0]]), [1, 0], '0.6')
        np.testing.assert_array_equal(centroid, [0, 0])
        self.assertEqual(rows.tolist(), [0, 1])
        for fraction in ('0', '-1', '1.01'):
            with self.assertRaises(ValueError):
                a.keep_count(10, fraction)

    def test_top32_full_and_core_bundles_preserve_text_vector_alignment(self):
        source_hash = file_hash(self.source / 'exports/valid_annotations.jsonl')
        plan = self.prepare()
        with patch.object(ward, 'linkage', side_effect=AssertionError('Do not rebuild the tree')):
            result = a.run(self.out, plan)
        labels = np.load(self.scan / 'cuts/t040/labels.npy')
        self.assertEqual(result['selected_questions'], int((labels <= 32).sum()))
        self.assertEqual(len(result['clusters']), 32)
        all_rows = list(iter_jsonl(self.out / 'all_selected/samples.jsonl'))
        core_rows = list(iter_jsonl(self.out / 'core_selected/samples.jsonl'))
        self.assertEqual({r['source_matrix_row'] for r in all_rows}, set(np.flatnonzero(labels <= 32)))
        self.assertEqual(len({r['question_id'] for r in all_rows}), len(all_rows))
        self.assertTrue({r['question_id'] for r in core_rows} < {r['question_id'] for r in all_rows})
        self.assertTrue(all(r['kept_in_core'] for r in core_rows))
        original = {r['question_id']: r for r in self.original}
        for part in ('all_selected', 'core_selected'):
            rows = list(iter_jsonl(self.out / part / 'samples.jsonl'))
            index = list(iter_jsonl(self.out / part / 'sample_index.jsonl'))
            compact = list(iter_jsonl(self.out / part / 'annotations.jsonl'))
            vectors = np.load(self.out / part / 'structure_embeddings.npy')
            for i, (row, entry, annotation) in enumerate(zip(rows, index, compact)):
                self.assertEqual(row['matrix_row'], i)
                self.assertEqual(entry['matrix_row'], i)
                self.assertEqual(row['question_id'], entry['question_id'])
                self.assertEqual(row['response'], original[row['question_id']]['response'])
                self.assertEqual(row['question'], original[row['question_id']]['question'])
                self.assertEqual(row['annotation'], original[row['question_id']]['steps'])
                self.assertEqual(annotation, {'question_id': row['question_id'], 'annotation': row['annotation']})
                np.testing.assert_array_equal(vectors[i], self.values[row['source_matrix_row']])
        centroids = np.load(self.out / 'centroids.npy')
        self.assertEqual(centroids.shape, (32, self.dimension))
        total = 0
        for i, group in enumerate(result['clusters']):
            source_rows = np.flatnonzero(labels == i+1)
            centroid = self.values[source_rows].astype(np.float64).mean(axis=0)
            np.testing.assert_allclose(centroids[i], centroid)
            distances = np.linalg.norm(self.values[source_rows].astype(np.float64)-centroid, axis=1)
            order = sorted(range(len(source_rows)), key=lambda j: (distances[j], source_rows[j]))
            count = (len(source_rows)*3+4)//5
            folder = self.out / 'clusters' / group['cluster_id']
            chosen = list(iter_jsonl(folder / 'core/samples.jsonl'))
            self.assertEqual([r['source_matrix_row'] for r in chosen], source_rows[order[:count]].tolist())
            self.assertEqual(group['core_count'], count)
            total += count
        self.assertEqual(result['exported_core_count'], total)
        self.assertEqual(file_hash(self.source / 'exports/valid_annotations.jsonl'), source_hash)
        self.assertTrue((self.out / 'complete.json').exists())

    def test_resume_preserves_committed_cluster_and_uses_frozen_inputs(self):
        plan = self.prepare()
        first = self.out / 'clusters/t040-c001/complete.json'
        def stop():
            if first.exists():
                raise SystemExit(130)
        with self.assertRaises(SystemExit):
            a.run(self.out, plan, stop)
        self.assertFalse((self.out / 'complete.json').exists())
        sha = file_hash(first)
        (self.source / 'exports/valid_annotations.jsonl').write_text('source changed after freezing', encoding='utf-8')
        resumed = self.prepare()
        with patch.object(a, 'write_cluster', wraps=a.write_cluster) as writes:
            result = a.run(self.out, resumed)
        self.assertEqual(writes.call_count, 31)
        self.assertTrue(result['complete'])
        self.assertEqual(file_hash(first), sha)
        with patch.object(a, 'write_cluster', side_effect=AssertionError('Already complete')):
            a.run(self.out, self.prepare())

    def test_changed_parameters_and_tampered_saved_output_are_rejected(self):
        plan = self.prepare()
        request = {**self.request, 'keep_fraction': str(Fraction('0.7'))}
        with self.assertRaisesRegex(ValueError, 'settings'):
            a.prepare(self.out, request)
        a.run(self.out, plan)
        (self.out / 'core_selected/annotations.jsonl').write_text('damaged', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed'):
            a.run(self.out, self.prepare())

    def test_reject_wrong_cut_or_changed_source_before_exporting(self):
        with self.assertRaisesRegex(ValueError, 'count cut'):
            a.prepare(self.out, {**self.request, 't': 39})
        with self.assertRaisesRegex(ValueError, 'top-clusters'):
            a.prepare(self.out, {**self.request, 'top_clusters': 41})
        distance_plan = {**self.sp, 'spec': {**self.sp['spec'],
                         'request': {**self.sp['spec']['request'], 'criterion': 'distance'}}}
        with self.assertRaisesRegex(ValueError, 'count cut'):
            a.checked_cut(self.scan, distance_plan, 40, 32)
        with (self.source / 'exports/valid_annotations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare()
        self.assertFalse((self.out / 'setup').exists())

    def test_reject_tampered_cut_vectors_or_question_alignment(self):
        label_path = self.scan / 'cuts/t040/labels.npy'
        backup = label_path.read_bytes()
        label_path.write_bytes(b'damaged')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.prepare()
        label_path.write_bytes(backup)
        inputs = self.embedding / 'setup/inputs.jsonl'
        with inputs.open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.prepare()

    def test_cli_executes_the_frozen_worker_without_models_or_downloads(self):
        command = [sys.executable, '-B', '-X', 'utf8', str(a.ROOT / 'dataset/select_structure_cores.py'),
                   '--scan-run', str(self.scan), '--out', str(self.out)]
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stdout+'\n'+result.stderr)
        self.assertIn('COMPLETE all=', result.stdout)
        self.assertTrue(read_json(self.out / 'summary.json')['complete'])
        self.assertTrue((self.out / 'setup/code/dataset/select_structure_cores.py').exists())


if __name__ == '__main__':
    unittest.main()
