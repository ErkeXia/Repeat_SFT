"""Synthetic CPU tests: Ward geometry, exact cuts, strict size boundary and resume."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

from dataset import scan_structure_ward as a
from recipe.common import digest, file_hash, iter_jsonl, read_json, write_json, write_jsonl


def partition(labels):
    return {frozenset(np.flatnonzero(labels == v).tolist()) for v in np.unique(labels)}


class StructureWardTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source, self.out = self.root / 'embeddings', self.root / 'ward'
        self.values = np.random.default_rng(42).normal(size=(60, 6))
        self.values = (self.values/np.linalg.norm(self.values, axis=1, keepdims=True)).astype(np.float32)
        self.index = [{'matrix_row': i, 'question_id': f'q-{i:03d}', 'row_index': 500-i} for i in range(60)]
        self.request = {'source': str(self.source), 'criterion': 'count', 't_values': list(range(36, 51)),
                        'size_threshold': 100, 'expected_questions': 60}
        self.save_source()

    def save_source(self):
        a.save_array(self.source / 'structure_embeddings.npy', self.values)
        write_jsonl(self.source / 'sample_index.jsonl', self.index)
        spec = {'questions': 60, 'dimension': 6, 'plan_identity': 'embedding-plan'}
        job = {'identity': digest(spec), 'spec': spec}
        write_json(self.source / 'embedding/job.json', job)
        write_json(self.source / 'summary.json', {'questions': 60, 'embedding_dimension': 6,
                   'job_identity': job['identity'], 'plan_identity': spec['plan_identity']})
        names = ('structure_embeddings.npy', 'sample_index.jsonl', 'summary.json')
        write_json(self.source / 'complete.json', {'questions': 60, 'job_identity': job['identity'],
                   'plan_identity': spec['plan_identity'], 'files': {name: file_hash(self.source / name) for name in names}})

    def prepare(self):
        return a.prepare(self.out, self.source, self.request)

    def test_one_tree_exact_36_to_50_cuts_and_membership_exports(self):
        plan = self.prepare()
        original = file_hash(self.source / 'structure_embeddings.npy')
        with patch.object(a, 'linkage', wraps=linkage) as call:
            result = a.run(self.out, plan)
            a.run(self.out, plan)
        self.assertEqual(call.call_count, 1)
        np.testing.assert_allclose(np.load(self.out / 'ward_linkage.npy'), linkage(self.values.astype(np.float64), method='ward', metric='euclidean'))
        self.assertTrue(result['complete'])
        self.assertEqual([r['actual_clusters'] for r in result['rows']], list(range(36, 51)))
        self.assertTrue(all(r['clusters_gt_threshold'] == 0 for r in result['rows']))
        matrix = np.load(self.out / 'labels_by_t.npy', allow_pickle=False)
        self.assertEqual(matrix.shape, (60, 15))
        for column, t in enumerate(range(36, 51)):
            folder = a.cut_folder(self.out, t)
            members = list(iter_jsonl(folder / 'members.jsonl'))
            groups = read_json(folder / 'clusters.json')['clusters']
            self.assertEqual(sum(g['size'] for g in groups), 60)
            self.assertEqual([m['question_id'] for m in members], [r['question_id'] for r in self.index])
            self.assertEqual([m['cluster_rank'] for m in members], matrix[:, column].tolist())
            expected = cut_tree(np.load(self.out / 'ward_linkage.npy'), n_clusters=[t])[:, 0]
            self.assertEqual(partition(expected), partition(matrix[:, column]))
        self.assertEqual(file_hash(self.source / 'structure_embeddings.npy'), original)
        self.assertIn('size &gt; 100', (self.out / 'report.html').read_text(encoding='utf-8'))

    def test_strict_greater_than_100_excludes_exactly_100(self):
        labels = np.repeat([0, 1, 2], [101, 100, 99])
        stats, groups, ranked = a.summarize_cut(labels, 3, 100, 'count')
        self.assertEqual(stats['clusters_gt_threshold'], 1)
        self.assertEqual(stats['clusters_eq_threshold'], 1)
        self.assertEqual(stats['samples_in_gt_threshold'], 101)
        self.assertAlmostEqual(stats['fraction_in_gt_threshold'], 101/300)
        self.assertEqual([g['size_gt_threshold'] for g in groups], [True, False, False])
        self.assertEqual(ranked.dtype, np.int32)

    def test_equal_merge_heights_still_produce_exact_requested_cluster_counts(self):
        self.values = np.tile(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32), (60, 1))
        self.save_source()
        result = a.run(self.out, self.prepare())
        self.assertEqual([r['actual_clusters'] for r in result['rows']], list(range(36, 51)))

    def test_distance_cuts_mean_height_not_number_of_clusters(self):
        self.request.update(criterion='distance', t_values=[0, 1, 2, 3, 4, 5], size_threshold=10)
        plan = self.prepare()
        result = a.run(self.out, plan)
        tree = np.load(self.out / 'ward_linkage.npy')
        counts = []
        for row in result['rows']:
            labels = fcluster(tree, t=row['t'], criterion='distance')
            stored = np.load(a.cut_folder(self.out, row['t']) / 'labels.npy')
            self.assertEqual(partition(labels), partition(stored))
            sizes = np.unique(labels, return_counts=True)[1]
            self.assertEqual(row['clusters_gt_threshold'], int((sizes > 10).sum()))
            counts.append(row['actual_clusters'])
        self.assertEqual(counts, sorted(counts, reverse=True))
        # A height exactly equal to the root merge includes that merge.
        labels = a.cut_labels(tree, [float(tree[-1, 2])], 'distance')[:, 0]
        self.assertEqual(len(np.unique(labels)), 1)

    def test_interrupted_scan_resumes_completed_tree_and_cuts(self):
        plan = self.prepare()
        def stop():
            if (a.cut_folder(self.out, 38) / 'complete.json').exists():
                raise SystemExit(143)
        with patch.object(a, 'linkage', wraps=linkage) as call:
            with self.assertRaises(SystemExit):
                a.run(self.out, plan, stop)
            self.assertEqual(read_json(self.out / 'scan_summary.json')['completed_t'], [36, 37, 38])
            self.assertFalse((self.out / 'complete.json').exists())
            tree_hash = file_hash(self.out / 'ward_linkage.npy')
            cut_hash = file_hash(a.cut_folder(self.out, 36) / 'members.jsonl')
            a.run(self.out, plan)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(file_hash(self.out / 'ward_linkage.npy'), tree_hash)
        self.assertEqual(file_hash(a.cut_folder(self.out, 36) / 'members.jsonl'), cut_hash)

    def test_bad_index_hash_and_unnormalized_vectors_fail(self):
        self.index[0]['matrix_row'] = 1
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'not aligned'):
            self.prepare()
        self.index[0]['matrix_row'] = 0
        self.index[1]['question_id'] = self.index[0]['question_id']
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            self.prepare()
        self.index[1]['question_id'] = 'q-001'
        self.values *= 2
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'normalized'):
            self.prepare()
        self.values /= 2
        self.save_source()
        with (self.source / 'structure_embeddings.npy').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'completion manifest'):
            self.prepare()

    def test_snapshot_worker_and_integrity_allow_offline_replay(self):
        plan = self.prepare()
        self.assertEqual(a.load_plan(self.out), plan)
        result = subprocess.run([sys.executable, '-B', 'dataset/scan_structure_ward.py', '--help'],
                                cwd=self.out / 'setup/code', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.source.joinpath('summary.json').write_text('external source changed', encoding='utf-8')
        self.assertEqual(self.prepare(), plan)
        a.run(self.out, plan)
        with (a.cut_folder(self.out, 36) / 'members.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'saved file changed'):
            a.run(self.out, plan)

    def test_changed_scan_settings_or_unfinished_embeddings_are_rejected(self):
        source_marker = self.source / 'complete.json'
        source_marker.rename(self.source / 'unfinished.json')
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        self.source.joinpath('unfinished.json').rename(source_marker)
        self.prepare()
        self.request['criterion'] = 'distance'
        with self.assertRaisesRegex(ValueError, 'Resume settings'):
            self.prepare()


if __name__ == '__main__':
    unittest.main()
