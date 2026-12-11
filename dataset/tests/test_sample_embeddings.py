"""No downloads or GPU calls: identity joins, complete texts, unit norms and durable resume."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset import embed_sample_views as runner
from dataset import sample_embeddings as a
from recipe.common import digest, file_hash, iter_jsonl, read_json, write_json, write_jsonl


class Tokenizer:
    def __init__(self):
        self.texts = []

    def __call__(self, text, **kw):
        assert kw == {'truncation': False, 'add_special_tokens': True}
        self.texts.append(text)
        return {'input_ids': [11]+[ord(c) % 97+1 for c in text]+[12]}


def encode(batch):
    return np.array([[sum(r['input_ids']), len(r['input_ids']), r['matrix_row']+1] for r in batch], dtype=float)


class SampleEmbeddingTests(unittest.TestCase):
    def setUp(self):
        (a.ROOT / '.test_tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=a.ROOT / '.test_tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source, self.annotations, self.out = self.root / 'source', self.root / 'annotations.jsonl', self.root / 'vectors'
        self.valid = [{'question_id': f'q-{i}', 'row_index': i+100, 'status': 'ok', 'unresolved_reason': None,
                       'question': f'Original question {i}?\nKeep original whitespace  ',
                       'response': 'PRIVATE_REFERENCE_MUST_NOT_ENTER_EITHER_ENCODER',
                       'steps': [{'step_id': 1, 'action': 'Strategy Selection & Setup', 'desc': f'Choose the suitable approach for case {i}.'},
                                 {'step_id': 2, 'action': 'Explicit & Scope Verification', 'desc': 'Verify the result within the established scope.'}]}
                      for i in range(5)]
        self.order = [3, 1, 4, 0, 2]
        self.compact = [{'question_id': self.valid[i]['question_id'], 'annotation': self.valid[i]['steps']} for i in self.order]
        self.request = {'annotations': str(self.annotations), 'source_run': str(self.source), 'embedding_run': None,
                        'revision': 'a'*40, 'expected_questions': 5, 'batch_size': 2, 'max_tokens': 4096, 'max_batch_tokens': 512}
        self.save_source()

    def save_source(self):
        write_jsonl(self.source / 'exports/valid_annotations.jsonl', self.valid)
        write_json(self.source / 'exports/manifest.json', {'complete': True, 'pending_total': 0, 'invalid_total': 0,
            'questions': 5, 'valid_total': 5, 'files': {'valid_annotations.jsonl': file_hash(self.source / 'exports/valid_annotations.jsonl')}})
        write_jsonl(self.annotations, self.compact)

    def prepare(self):
        return a.prepare(self.out, self.annotations, self.source, self.request)

    def job(self, plan):
        spec = {'plan_identity': plan['identity'], 'model': a.MODEL, 'revision': 'a'*40, 'dimension': 3, 'questions': 5,
                'pooling': 'last nonpadding token', 'normalization': 'L2', 'versions': {'test': 'synthetic'},
                'batch_size': 2, 'max_tokens': 4096, 'max_batch_tokens': 512}
        return {'identity': digest(spec), 'spec': spec}

    def tokenized(self, plan):
        job = self.job(plan)
        rows = list(iter_jsonl(self.out / 'setup/inputs.jsonl'))
        tokenizer = Tokenizer()
        tokens = a.tokenized_inputs(self.out, job, rows, tokenizer, 4096)
        return job, rows, tokenizer, tokens

    def test_whole_ordered_trace_and_exact_question_join_without_reference_contamination(self):
        plan = self.prepare()
        rows = list(iter_jsonl(self.out / 'setup/inputs.jsonl'))
        self.assertEqual([r['question_id'] for r in rows], [f'q-{i}' for i in self.order])
        for row, i in zip(rows, self.order):
            self.assertEqual(row['context_text'], self.valid[i]['question'])
            self.assertEqual(row['structure_text'], '\n'.join(a.TEXT_FORMAT.format(**s) for s in self.valid[i]['steps']))
            self.assertEqual(row['structure_text'].count('\n'), 1)
        self.assertNotIn('PRIVATE_REFERENCE', json.dumps(rows))
        job, _, tokenizer, tokens = self.tokenized(plan)
        self.assertEqual(tokenizer.texts, [r[f'{v}_text'] for v in a.VIEWS for r in rows])
        self.assertEqual(len(tokens['structure']), len(tokens['context']))
        for v in a.VIEWS:
            a.embed_batches(self.out, job, v, tokens[v], encode)
        summary = a.finalize(self.out, plan, job)
        index = list(iter_jsonl(self.out / 'sample_index.jsonl'))
        self.assertEqual([r['question_id'] for r in index], [r['question_id'] for r in rows])
        self.assertEqual([r['matrix_row'] for r in index], list(range(5)))
        for v in a.VIEWS:
            values = np.load(self.out / f'{v}_embeddings.npy', allow_pickle=False)
            expected = encode(tokens[v])
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            np.testing.assert_allclose(values, expected, atol=1e-7)
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)
            self.assertEqual(values.dtype, np.float32)
        self.assertEqual(summary['questions'], 5)
        self.assertEqual(a.finalize(self.out, plan, job), summary)

    def test_bad_question_identity_stale_annotation_and_disordered_steps_fail_before_embedding(self):
        self.compact[0]['question_id'] = 'missing'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            self.prepare()
        self.compact[0]['question_id'] = 'q-3'
        self.compact[-1]['question_id'] = 'q-3'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.prepare()
        self.compact[-1]['question_id'] = 'q-2'
        self.compact[0]['annotation'] = [dict(s) for s in self.compact[0]['annotation']]
        self.compact[0]['annotation'][0]['desc'] = 'A different description.'
        self.save_source()
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare()
        for steps in ([{'step_id': 2, 'action': 'Action', 'desc': 'Description.'}],
                      [{'step_id': True, 'action': 'Action', 'desc': 'Description.'}],
                      [{'step_id': 1, 'action': 'Action', 'desc': 'A line.\nAnother line.'}]):
            with self.assertRaises(ValueError):
                a.structure_text(steps, 'q')

    def test_source_manifest_and_hash_are_checked(self):
        manifest = read_json(self.source / 'exports/manifest.json')
        manifest['pending_total'] = 1
        write_json(self.source / 'exports/manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'completed'):
            self.prepare()
        self.save_source()
        with (self.source / 'exports/valid_annotations.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.prepare()

    def test_reuses_prior_immutable_revision_and_freezes_worker_code(self):
        prior = self.root / 'prior'
        spec = {'model': a.MODEL, 'revision': 'b'*40, 'dtype': 'bfloat16', 'attention': 'sdpa', 'pooling': 'last nonpadding token'}
        write_json(prior / 'embedding/job.json', {'identity': digest(spec), 'spec': spec})
        self.request.update(embedding_run=str(prior), revision=None)
        plan = self.prepare()
        self.assertEqual(plan['spec']['model_reference']['revision'], 'b'*40)
        job = runner.embedding_job(self.out, plan, versions={'test': 'only'},
                                   resolve_revision=lambda *_: self.fail('Pinned prior revision needs no network'))
        self.assertEqual(job['spec']['revision'], 'b'*40)
        self.assertEqual(job['spec']['dimension'], 2560)
        self.annotations.write_text('external source later changed', encoding='utf-8')
        self.assertEqual(self.prepare(), plan)
        result = subprocess.run([sys.executable, '-B', 'dataset/embed_sample_views.py', '--help'],
                                cwd=self.out / 'setup/code', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.out / 'setup/inputs.jsonl').write_text('damaged', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen file'):
            a.verify_setup(self.out)

    def test_unpinned_revision_is_resolved_once_and_resume_settings_cannot_change(self):
        self.request['revision'] = None
        plan = self.prepare()
        resolved = []
        def resolver(model, revision):
            resolved.append((model, revision))
            return 'c'*40
        job = runner.embedding_job(self.out, plan, versions={'test': 'only'}, resolve_revision=resolver)
        self.assertEqual(runner.embedding_job(self.out, plan), job)
        self.assertEqual(resolved, [(a.MODEL, 'main')])
        self.request['batch_size'] += 1
        with self.assertRaisesRegex(ValueError, 'Resume settings'):
            self.prepare()

    def test_token_preflight_lists_overlong_inputs_without_truncation_or_model_calls(self):
        plan = self.prepare()
        job, rows = self.job(plan), list(iter_jsonl(self.out / 'setup/inputs.jsonl'))
        tokenizer = Tokenizer()
        with self.assertRaisesRegex(ValueError, 'no text truncated'):
            a.tokenized_inputs(self.out, job, rows, tokenizer, 1)
        errors = list(iter_jsonl(self.out / 'embedding/length_errors.jsonl'))
        self.assertEqual(len(errors), 10)
        self.assertEqual({e['view'] for e in errors}, set(a.VIEWS))
        self.assertFalse((self.out / 'embedding/tokenization.json').exists())
        self.assertEqual(len(tokenizer.texts), 10)

    def test_token_cache_and_padded_budget_preserve_single_complete_long_texts(self):
        plan = self.prepare()
        job, rows, _, tokens = self.tokenized(plan)
        self.assertEqual(a.tokenized_inputs(self.out, job, rows, None, 4096), tokens)
        groups = list(a.padded_batches([{'input_ids': [1]*n} for n in (2, 3, 9, 2)], 6))
        self.assertEqual([[len(r['input_ids']) for r in group] for group in groups], [[2, 3], [9], [2]])
        with (self.out / 'embedding/context_tokens.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'Frozen file'):
            a.tokenized_inputs(self.out, job, rows, None, 4096)

    def test_interruption_commits_only_finished_batches_and_resumes_views_independently(self):
        plan = self.prepare()
        job, _, _, tokens = self.tokenized(plan)
        calls = []
        def fail(batch):
            calls.extend(r['matrix_row'] for r in batch)
            if batch[0]['matrix_row'] >= 2:
                raise RuntimeError('simulated interruption')
            return encode(batch)
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            a.embed_batches(self.out, job, 'structure', tokens['structure'], fail)
        marker = self.out / 'embedding/structure/chunks/batch-000000.npy'
        sha = file_hash(marker)
        self.assertEqual(set(a.load_chunks(self.out, job, 'structure')), {0})
        resumed = []
        a.embed_batches(self.out, job, 'structure', tokens['structure'],
                        lambda batch: (resumed.extend(r['matrix_row'] for r in batch), encode(batch))[1])
        self.assertEqual(resumed, [2, 3, 4])
        self.assertEqual(sha, file_hash(marker))
        self.assertEqual(a.load_chunks(self.out, job, 'context'), {})
        with self.assertRaisesRegex(ValueError, 'context embeddings are incomplete'):
            a.finalize(self.out, plan, job)
        self.assertFalse((self.out / 'complete.json').exists())
        a.embed_batches(self.out, job, 'context', tokens['context'], encode)
        a.finalize(self.out, plan, job)
        self.assertTrue(a.check_complete(self.out, plan, job))

    def test_uncommitted_payload_retries_and_committed_corruption_is_detected(self):
        plan = self.prepare()
        job, _, _, tokens = self.tokenized(plan)
        with patch.object(a, 'write_json', side_effect=OSError('crash before commit')):
            with self.assertRaises(OSError):
                a.embed_batches(self.out, job, 'structure', tokens['structure'], encode)
        self.assertEqual(a.load_chunks(self.out, job, 'structure'), {})
        a.embed_batches(self.out, job, 'structure', tokens['structure'], encode)
        path = self.out / 'embedding/structure/chunks/batch-000000.npy'
        path.write_bytes(path.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError, 'damaged'):
            a.load_chunks(self.out, job, 'structure')

    def test_bad_vectors_are_rejected_without_committing_them(self):
        plan = self.prepare()
        job, _, _, tokens = self.tokenized(plan)
        for encoder in (lambda batch: np.zeros((len(batch), 3)),
                        lambda batch: np.full((len(batch), 3), np.nan),
                        lambda batch: np.ones((len(batch), 4))):
            with self.assertRaises(ValueError):
                a.embed_batches(self.out, job, 'context', tokens['context'], encoder)
            self.assertEqual(a.load_chunks(self.out, job, 'context'), {})

    def test_accepts_actual_final_two_export_and_compact_projection(self):
        from dataset import repair_final_two_actions as final
        from dataset.export_action_annotations import export_annotations
        from dataset.tests.test_final_two_actions import FinalTwoTests, Client
        fixture = FinalTwoTests()
        fixture.setUp()
        try:
            plan = fixture.prepare()
            final.run(fixture.out, plan, lambda: None, client=Client())
            compact = fixture.root / 'compact.jsonl'
            export_annotations(fixture.out, compact, expected_count=5)
            rows, _, _ = a.read_inputs(compact, fixture.out, 5, lambda: None)
            self.assertEqual(len(rows), 5)
            original = {r['question_id']: r for r in iter_jsonl(fixture.out / 'exports/valid_annotations.jsonl')}
            for row in rows:
                self.assertEqual(row['context_text'], original[row['question_id']]['question'])
                self.assertEqual(row['annotation'], original[row['question_id']]['steps'])
        finally:
            fixture.doCleanups()


if __name__ == '__main__':
    unittest.main()
