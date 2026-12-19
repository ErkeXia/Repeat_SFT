"""Offline regression tests using synthetic question IDs and a local fake Batch client."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import annotate_math_topics as job
from dataset import repair_math_topic_escapes as repair
from dataset import structure_domain_matrix as matrix
from dataset.tests.test_action_annotation import BatchClient, raw
from dataset.tests.test_math_topics import check_stop, response, sample
from recipe.common import file_hash, iter_jsonl, read_json, write_jsonl


BAD = r'{"topic_id":"N01","alternative_topic_id":null,"needs_review":false,"reason":"Check \(n \mid 2^n-1\)."}'


def snapshot(path):
    return {p.relative_to(path): file_hash(p) for p in path.rglob('*') if p.is_file()}


class EscapeRepairTests(unittest.TestCase):
    def setUp(self):
        home = job.ROOT / '.test_tmp'
        home.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=home)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pool = self.root / 'pool.jsonl'
        self.pilot = self.root / 'pilot'
        self.full = self.root / 'full'
        self.out = self.root / 'fixed'

    def test_multiple_escapes_preserve_valid_json_and_raw_bytes(self):
        content = BAD.replace(r'\(n \mid 2^n-1\)', r'\"ok\" \u4e2d \\sqrt{x} \alpha \in \{x\}')
        before = raw('test', content)
        saved = deepcopy(before)
        fixed, audit = repair.repair_reply(before)
        self.assertEqual(fixed['reason'], r'Check "ok" 中 \sqrt{x} \alpha \in \{x\}.')
        self.assertEqual(before, saved)
        self.assertEqual(audit['original_content'], content)
        self.assertFalse(audit['reason_control_chars'])
        offsets = audit['inserted_at_original_offsets']
        self.assertEqual(len(offsets), 4)
        for i in reversed(offsets):
            content = content[:i] + '\\' + content[i:]
        self.assertEqual(audit['candidate_content'], content)

    def test_only_recoverable_valid_labels_are_accepted(self):
        for bad in (BAD[:-1], BAD.replace('N01', 'N11'), BAD.replace('false', '1'),
                    BAD.replace('null', '"N01"'), BAD.replace('"N01"', '"N01","topic_id":"N02"')):
            fixed, audit = repair.repair_reply(raw('test', bad))
            self.assertIsNone(fixed)
            self.assertFalse(audit['repaired'])
            self.assertTrue(audit['repair_error'])
        self.assertFalse(repair.is_candidate({'status': 'invalid_output', 'error': 'finish_reason=length'}))
        self.assertFalse(repair.is_candidate({'status': 'api_error', 'error': repair.INVALID_ESCAPE}))

    def test_full_recovery_and_matrix(self):
        def pool_rows():
            for i in range(5000):
                q = '5. Solution. Missing question' if i == 2655 else f'Which integers divide {i}?'
                yield {**sample(i, q), 'structure_fps': {'cluster_rank': i//125+1}}
        write_jsonl(self.pool, pool_rows())
        pilot = job.prepare(self.pilot, 'pilot', self.pool, 42, None, check_stop)
        fail_id = pilot['parts'][0]['ids'][0]
        job.run(self.pilot, pilot, check_stop,
                client=BatchClient(request_to_raw=lambda r: raw(fail_id, BAD)
                                   if r['custom_id'] == fail_id else response(r)))
        plan = job.prepare(self.full, 'full', self.pool, 42, self.pilot, check_stop)
        self.assertEqual((plan['reused'], plan['requests']), (199, 4800))
        ids = [cid for p in plan['parts'] for cid in p['ids']]

        def reply(req):
            cid = req['custom_id']
            if cid == ids[0]:
                return raw(cid, BAD.replace('Check', r'Check \frac{a}{b}'))
            if cid == ids[1]:
                return raw(cid, BAD.replace('null', '"N02"'))
            if cid in ids[2:19]:
                return raw(cid, BAD)
            return response(req)

        job.run(self.full, plan, check_stop, client=BatchClient(request_to_raw=reply))
        original = snapshot(self.full)
        with patch.object(job, 'make_client', side_effect=AssertionError('API calls forbidden')):
            stats = repair.run(self.full, self.out, dry_run=True)
            self.assertFalse(self.out.exists())
            self.assertEqual(stats, repair.run(self.full, self.out))
            published = snapshot(self.out)
            self.assertEqual(stats, repair.run(self.full, self.out))
            self.assertEqual(snapshot(self.out), published)
        self.assertEqual(snapshot(self.full), original)
        self.assertEqual(stats['status_before'], {'labeled': 4980, 'invalid_output': 19, 'no_question': 1})
        self.assertEqual(stats['status_after'], {'labeled': 4999, 'no_question': 1})
        self.assertEqual(stats['control_char_reviews'], 1)
        report = self.out / 'report'
        self.assertEqual(read_json(report / 'summary.json')['offline_repair'], stats)
        self.assertEqual(len(list(iter_jsonl(report / 'annotations.jsonl'))), 4999)
        self.assertEqual(len(list(iter_jsonl(report / 'escape_repairs.jsonl'))), 19)
        self.assertEqual([r['row_index'] for r in iter_jsonl(report / 'remaining_unlabeled.jsonl')], [2655])
        prior = list(iter_jsonl(self.full / 'report/results.jsonl'))
        rows = list(iter_jsonl(report / 'results.jsonl'))
        self.assertEqual(len(rows), 5000)
        for old, new in zip(prior, rows):
            if old['custom_id'] not in ids[:19]:
                self.assertEqual(old, new)
            else:
                self.assertTrue(new['escape_repaired'])
                self.assertEqual(new['needs_review'], new['custom_id'] in ids[:2])
                self.assertEqual(new['domain'], 'Number Theory')
                self.assertNotIn('error', new)
        self.assertEqual(matrix.aggregate(self.pool, report / 'results.jsonl')[3]['included'], 3999)

    def test_no_overwrite_unresolved_and_tamper_detection(self):
        write_jsonl(self.pool, (sample(i) for i in range(5000)))
        plan = job.prepare(self.pilot, 'pilot', self.pool, 42, None, check_stop)
        ids = plan['parts'][0]['ids']

        def reply(req):
            cid = req['custom_id']
            if cid == ids[0]:
                return raw(cid, BAD.replace('N01', 'X42'))
            if cid == ids[1]:
                return raw(cid, 'unrelated bad JSON')
            return response(req)

        job.run(self.pilot, plan, check_stop, client=BatchClient(request_to_raw=reply))
        with self.assertRaisesRegex(ValueError, 'separate'):
            repair.run(self.pilot, self.pilot / 'report')
        stats = repair.run(self.pilot, self.out)
        self.assertEqual((stats['attempted'], stats['unresolved'], stats['remaining_unlabeled']), (1, 1, 2))
        self.assertEqual(file_hash(self.pilot / 'report/results.jsonl'), file_hash(self.out / 'report/results.jsonl'))
        (self.pilot / 'downloads/part-0001/output.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'downloads'):
            repair.run(self.pilot, self.root / 'another')


if __name__ == '__main__':
    unittest.main()
