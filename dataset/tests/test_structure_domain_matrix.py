"""Synthetic, offline checks for the 32 × 6 Ward/domain tables."""
import csv
from pathlib import Path
import random
import tempfile
import unittest

from dataset import structure_domain_matrix as matrix
from recipe.common import read_json, write_jsonl


def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class DomainMatrixTests(unittest.TestCase):
    def setUp(self):
        home = matrix.ROOT / '.test_tmp'
        home.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=home)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / 'samples.jsonl'
        self.results = self.root / 'results.jsonl'
        self.out = self.root / 'tables'
        self.members, self.labels = [], []
        for i in range(5000):
            rank = i // 125 + 1
            row = {'question_id': f'question-{i}', 'row_index': 2 * i}
            self.members.append({**row, 'structure_fps': {
                'cluster_rank': rank, 'cluster_id': f't040-c{rank:03d}', 'in_top32': rank <= 32,
                'kept_in_core': i % 2 == 0, 'eligible_for_fps': False, 'selected_groups': []}})
            if i < 100:
                domain = matrix.DOMAINS[i % 6]
            elif i < 250:
                domain = 'Other'
            else:
                domain = 'Algebra' if rank <= 32 else 'Geometry'
            self.labels.append({**row, 'status': 'labeled', 'domain': domain,
                                'alternative_topic_id': 'G02', 'needs_review': True})
        for i, status in enumerate(('invalid_output', 'api_error', 'no_question', 'missing_response'), 100):
            self.labels[i].pop('domain')
            self.labels[i]['status'] = status
        write_jsonl(self.pool, self.members)

    def test_shuffled_join_counts_shares_and_exclusions(self):
        random.Random(42).shuffle(self.labels)
        write_jsonl(self.results, self.labels)
        summary = matrix.export(self.pool, self.results, self.out)
        self.assertEqual(summary['top32'], 4000)
        self.assertEqual(summary['outside_top32'], 1000)
        self.assertEqual(summary['Other'], 146)
        self.assertEqual(summary['included'], 3850)
        self.assertEqual(sum(summary['domain_counts'].values()), 3850)
        self.assertEqual(summary['zero_denominator_clusters'], ['t040-c002'])
        counts = read_table(self.out / 'counts.csv')
        shares = read_table(self.out / 'row_percent.csv')
        coverage = read_table(self.out / 'coverage.csv')
        for table in (counts, shares):
            self.assertEqual(list(table[0]), ['cluster_id', 'Algebra', 'Geometry', 'Number Theory',
                                              'Discrete Mathematics', 'Probability & Statistics',
                                              'Precalculus & Calculus'])
            self.assertEqual([r['cluster_id'] for r in table], [f't040-c{i:03d}' for i in range(1, 33)])
        self.assertEqual([int(counts[0][d]) for d in matrix.DOMAINS], [17, 17, 17, 17, 16, 16])
        self.assertEqual(float(shares[0]['Geometry']), 17)
        self.assertEqual(int(coverage[0]['included']), 100)
        self.assertEqual(int(coverage[0]['Other']), 21)
        for status in matrix.UNLABELED:
            self.assertEqual(int(coverage[0][status]), 1)
        self.assertTrue(all(shares[1][d] == '' for d in matrix.DOMAINS))
        for nums, perc, info in zip(counts, shares, coverage):
            self.assertEqual(sum(int(nums[d]) for d in matrix.DOMAINS), int(info['included']))
            if int(info['included']):
                self.assertAlmostEqual(sum(float(perc[d]) for d in matrix.DOMAINS), 100, places=5)
        self.assertEqual(read_json(self.out / 'summary.json'), summary)
        html = (self.out / 'report.html').read_text(encoding='utf-8')
        self.assertEqual(html.count('<table>'), 2)
        self.assertEqual(html.count('<td '), 2 * 32 * 6)
        self.assertIn('17.00%', html)
        self.assertNotIn('t040-c033', html)
        self.assertEqual(matrix.export(self.pool, self.results, self.out), summary)

    def test_compact_cluster_file_and_rounding(self):
        write_jsonl(self.pool, ({'question_id': r['question_id'], 'row_index': r['row_index'],
                                'cluster_rank': r['structure_fps']['cluster_rank']} for r in self.members))
        self.labels[0]['domain'] = 'Other'
        write_jsonl(self.results, self.labels)
        _, percents, _, _ = matrix.aggregate(self.pool, self.results)
        self.assertAlmostEqual(percents[0]['Algebra'], 100 * 16/99)

    def test_incomplete_and_misaligned_annotations_never_publish(self):
        for change, message in [({'status': 'pending'}, 'pending'), ({'question_id': 'question-0'}, 'Duplicate'),
                                ({'row_index': -1}, 'row_index'), ({'domain': 'Unknown'}, 'Unknown primary')]:
            with self.subTest(change=change):
                write_jsonl(self.results, [self.labels[0], {**self.labels[1], **change}, *self.labels[2:]])
                with self.assertRaisesRegex(ValueError, message):
                    matrix.export(self.pool, self.results, self.out)
                self.assertFalse(self.out.exists())
        write_jsonl(self.results, self.labels[:-1])
        with self.assertRaisesRegex(ValueError, 'Missing 1'):
            matrix.aggregate(self.pool, self.results)

    def test_cluster_metadata_conflicts_are_rejected(self):
        self.members[1]['structure_fps']['cluster_id'] = 't040-c004'
        write_jsonl(self.pool, self.members)
        with self.assertRaisesRegex(ValueError, 'cluster assignment'):
            matrix.read_clusters(self.pool)


if __name__ == '__main__':
    unittest.main()
