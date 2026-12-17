"""CPU/synthetic integration: exact quotas, context FPS, fresh runs, frozen resume and milestones."""
from collections import Counter
import contextlib
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dataset import sample_embeddings as embedding
from dataset import scan_structure_ward as ward
from dataset import select_structure_cores as cores
from dataset import structure_fps_endoftext as variant
from dataset import structure_fps_training as data
from dataset import train_structure_fps as runner
from dataset.likelihood_training import tree_hashes, verify_bundle
from dataset.tests.test_curated_training import FAKE_TRAIN
from dataset.tests.test_likelihood import Tokenizer
from recipe.common import ROOT, digest, file_hash, iter_jsonl, read_json, validate_prepared, write_json, write_jsonl
from recipe.encoding import BASE_EOS, CHAT_END, encode_example, question_id
from recipe.pipeline import Pipeline


class FPSGeometryTests(unittest.TestCase):
    def test_other_ward_cuts_retained_with_original_matrix_order(self):
        tmp_root = ROOT / '.test_tmp'
        tmp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            scan, pool = Path(tmp) / 'scan', Path(tmp) / 'pool'
            pool.mkdir()
            labels = np.arange(variant.POOL_SIZE) % 40 + 1
            all_labels = np.column_stack((labels % 36 + 1, labels, labels % 50 + 1))
            ward.save_array(scan / 'labels_by_t.npy', all_labels)
            ward.save_array(scan / 'ward_linkage.npy', np.zeros((2, 4)))
            write_json(scan / 'scan_summary.json', {'t_values': [36, 40, 50]})
            write_json(scan / 'ward_tree.json', {})
            (scan / 'scan_summary.csv').write_text('test', encoding='utf-8')
            write_json(scan / 'complete.json', {'files': tree_hashes(scan), 'plan_identity': 'test'})
            plan = {'spec': {'sources': {'scan_run': str(scan)}, 'scan_plan_identity': 'test'}}
            self.assertEqual(variant.copy_scan(pool, plan, labels), [36, 40, 50])
            np.testing.assert_array_equal(np.load(pool / 'labels_by_t.npy'), all_labels)
            with self.assertRaisesRegex(ValueError, 'not aligned'):
                variant.copy_scan(pool, plan, labels[::-1])

    def test_endoftext_is_opt_in_and_keeps_user_and_trailing_newline_masked(self):
        tok = Tokenizer()
        tok.eos_token_id = tok.convert_tokens_to_ids(BASE_EOS)
        row = {'messages': [{'role': 'user', 'content': 'Original prompt'}],
               'response': '<think>Original derivation</think>\nFinal answer'}
        old = encode_example(tok, row)
        new = encode_example(tok, dict(row, assistant_end_token=BASE_EOS))
        pos = old['assistant_end']
        self.assertEqual(new['labels'][pos], tok.eos_token_id)
        for name in ('input_ids', 'labels'):
            self.assertEqual([i for i, (a, b) in enumerate(zip(old[name], new[name], strict=True)) if a != b], [pos])
        self.assertTrue(all(x == -100 for x in new['labels'][:new['prompt_length']]))
        self.assertEqual(new['labels'][pos+1:], [-100])
        self.assertEqual(new['rendered_text'], tok.decode(new['input_ids']))
        self.assertEqual(new['supervised_text'], row['response'] + BASE_EOS)
        self.assertEqual(encode_example(tok, row), old)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            encode_example(tok, dict(row, assistant_end_token='eos'))
        with self.assertRaisesRegex(ValueError, 'Reserved'):
            encode_example(tok, dict(row, response='Duplicate'+BASE_EOS, assistant_end_token=BASE_EOS))

    def test_known_fps_order_uses_minimum_distance_and_stable_ties(self):
        # Cardinal directions: first seed ties at all points; source row 0 wins.
        points = np.array([[0., -1], [0., 1], [-1., 0], [1., 0]])
        result = data.fps_order(points, [3, 2, 1, 0], 4)
        self.assertEqual([r['source_matrix_row'] for r in result], [0, 1, 2, 3])
        self.assertIsNone(result[0]['nearest_previous_distance'])
        np.testing.assert_allclose([r['nearest_previous_distance'] for r in result[1:]], [2, np.sqrt(2), np.sqrt(2)])
        duplicates = data.fps_order(np.ones((4, 2))/np.sqrt(2), [30, 10, 20, 0], 4)
        self.assertEqual([r['source_matrix_row'] for r in duplicates], [0, 10, 20, 30])
        self.assertEqual(len(set(r['source_matrix_row'] for r in duplicates)), 4)
        with self.assertRaises(ValueError):
            data.fps_order(points, [3, 2, 1, 0], 5)

    def test_greedy_sequence_matches_independent_pairwise_reference(self):
        rng = np.random.default_rng(19)
        points = rng.normal(size=(37, 9))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        rows = rng.permutation(37)
        order = np.argsort(rows)
        ordered = points[order]
        distances = np.linalg.norm(ordered[:, None, :]-ordered[None, :, :], axis=2)
        expected = [int(np.argmax(np.linalg.norm(ordered-ordered.mean(axis=0), axis=1)))]
        for _ in range(11):
            scores = distances[:, expected].min(axis=1)
            scores[expected] = -1
            expected.append(int(np.argmax(scores)))
        actual = data.fps_order(points, rows, 12)
        self.assertEqual([r['source_matrix_row'] for r in actual], expected)

    def test_filtering_preserves_response_and_excludes_long_or_heldout_samples(self):
        rows = []
        for i in range(3):
            question = 'Distinct example '+digest(i)
            rows.append({'question_id': question_id(question), 'row_index': i, 'question': question,
                         'response': '<think>Original reasoning.</think>\\boxed{2}', 'annotation': [],
                         'source_matrix_row': i, 'cluster_id': 't040-c001', 'cluster_rank': 1,
                         'distance_rank': i+1, 'distance_to_centroid': .1})
        rows[1]['response'] = 'x'*12000
        reference = {'question_id': rows[2]['question_id'], 'sample_id': 'heldout', 'question': rows[2]['question']}
        with patch('builtins.print'):
            candidates, audit = data.eligible_candidates(rows, Tokenizer(), [reference])
        self.assertEqual(set(candidates), {0})
        self.assertEqual(candidates[0]['response'], rows[0]['response'])
        self.assertEqual([r['reason'] for r in audit], [None, 'over_length', 'holdout_or_benchmark_overlap'])
        self.assertGreater(audit[1]['n_tokens'], 10240)


class StructureFPSTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_root = ROOT / '.test_tmp'
        temp_root.mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=temp_root, prefix='structure-fps-')
        cls.root = Path(cls.temp.name).resolve()
        assert cls.root.is_relative_to(temp_root.resolve())
        cls.base, cls.panel, cls.core_root, cls.emb_root = [cls.root / n for n in ('baseline', 'panel', 'cores', 'embedding')]
        with contextlib.redirect_stdout(io.StringIO()):
            cls.build_sources()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def build_sources(cls):
        # Exercise the full 5,000-row pool, including the excluded eight clusters.
        sizes = [180]*4+[160]*4+[140]*8+[120]*16+[75]*8
        raw_labels = np.repeat(np.arange(40), sizes)
        n = len(raw_labels)
        original = []
        for i in range(n):
            question = 'Find the outcome for independent instance '+digest(['question', i])
            original.append({'question_id': question_id(question), 'row_index': i+100,
                             'question': question, 'response': '<think>Original complete reasoning.</think>\n\\boxed{2}',
                             'status': 'ok', 'unresolved_reason': None,
                             'steps': [{'step_id': 1, 'action': 'Strategy Selection & Setup',
                                        'desc': 'Choose a route preserving the stated conditions.'}]})
        source = cls.root / 'annotations'
        write_jsonl(source / 'exports/valid_annotations.jsonl', original[::-1])
        write_json(source / 'exports/manifest.json', {'complete': True, 'pending_total': 0, 'invalid_total': 0,
                   'questions': n, 'valid_total': n,
                   'files': {'valid_annotations.jsonl': file_hash(source / 'exports/valid_annotations.jsonl')}})
        order = np.random.default_rng(17).permutation(n)
        annotations = cls.root / 'annotations.jsonl'
        write_jsonl(annotations, ({'question_id': original[i]['question_id'], 'annotation': original[i]['steps']} for i in order))
        ep = embedding.prepare(cls.emb_root, annotations, source,
                 {'annotations': str(annotations), 'source_run': str(source), 'embedding_run': None,
                  'revision': 'a'*40, 'expected_questions': n, 'batch_size': 16, 'max_tokens': 4096, 'max_batch_tokens': 512})
        cls.structure = np.eye(40, dtype=np.float32)[raw_labels[order]]
        context = np.random.default_rng(43).normal(size=(n, 40))
        cls.context = (context/np.linalg.norm(context, axis=1, keepdims=True)).astype(np.float32)
        ward.save_array(cls.emb_root / 'structure_embeddings.npy', cls.structure)
        ward.save_array(cls.emb_root / 'context_embeddings.npy', cls.context)
        inputs = list(iter_jsonl(cls.emb_root / 'setup/inputs.jsonl'))
        index = [{k: r[k] for k in ('matrix_row', 'question_id', 'row_index', 'step_count')} for r in inputs]
        write_jsonl(cls.emb_root / 'sample_index.jsonl', index)
        spec = {'questions': n, 'dimension': 40, 'plan_identity': ep['identity']}
        job = {'identity': digest(spec), 'spec': spec}
        write_json(cls.emb_root / 'embedding/job.json', job)
        write_json(cls.emb_root / 'summary.json', {'questions': n, 'embedding_dimension': 40,
                   'job_identity': job['identity'], 'plan_identity': ep['identity']})
        names = ('structure_embeddings.npy', 'context_embeddings.npy', 'sample_index.jsonl', 'summary.json')
        write_json(cls.emb_root / 'complete.json', {'questions': n, 'job_identity': job['identity'],
                   'plan_identity': ep['identity'], 'files': {name: file_hash(cls.emb_root / name) for name in names}})
        scan = cls.root / 'ward'
        sp = ward.prepare(scan, cls.emb_root, {'source': str(cls.emb_root), 'criterion': 'count', 't_values': [40],
                          'size_threshold': 100, 'expected_questions': n})
        ward.write_cut(scan, sp, index, 40, raw_labels[order])
        cp = cores.prepare(cls.core_root, {'scan_run': str(scan), 't': 40, 'top_clusters': 32,
                           'keep_fraction': '3/5', 'embedding_run': None, 'source_run': None})
        cores.run(cls.core_root, cp)
        cls.core_rows = list(iter_jsonl(cls.core_root / 'core_selected/samples.jsonl'))

        cls.config = read_json(ROOT / 'configs/baseline.json')
        cls.config.update(seed=17, learning_rate=8e-6)  # Prove actual run settings are inherited.
        model = {'id': 'Qwen/Qwen3-4B-Base', 'revision': 'a'*40}
        (cls.base / 'tokenizer').mkdir(parents=True)
        (cls.base / 'tokenizer/test.json').write_text('{}', encoding='utf-8')
        (cls.base / 'data').mkdir()
        (cls.base / 'data/chat_template.jinja').write_text('synthetic template', encoding='utf-8')
        for name in ('train.jsonl', 'panel.jsonl', 'overlap_references.jsonl'):
            write_jsonl(cls.base / 'data' / name, [])
        first = cls.core_rows[0]
        write_jsonl(cls.base / 'data/holdout.jsonl', [{'sample_id': 'holdout-0', 'question_id': first['question_id'],
                                                    'question': first['question']}])
        write_json(cls.base / 'data/manifest.json', {'model': model, 'arguments': {'max_length': 10240}})
        metadata = {'config': cls.config, 'model': model, 'data_files': tree_hashes(cls.base / 'data'),
                    'tokenizer_files': tree_hashes(cls.base / 'tokenizer'), 'max_length': 10240,
                    'semantics': {'batch_size': 1, 'gradient_accumulation_steps': 1, 'dtype': 'bfloat16', 'full_parameter': False}}
        metadata['config_sha256'] = digest({k: metadata[k] for k in ('config', 'model', 'data_files', 'tokenizer_files', 'semantics')})
        write_json(cls.base / 'run.json', metadata)
        write_json(cls.panel / 'references/test.json', {'test': 'synthetic'})
        write_json(cls.panel / 'plan.json', {'training_sha256': 'old random baseline'})
        panel_rows = []
        for i, (task, prefix) in enumerate((('bbh', 'bbh'), ('livecodebench', 'lcb')), 1):
            row = cls.core_rows[i]
            panel_rows.append({'question': row['question'], 'question_id': row['question_id'],
                               'sample_id': prefix+'-'+row['question_id'], 'task': task, 'subtask': 'boolean_expressions',
                               'reference_file': 'references/test.json', 'reference_sha256': file_hash(cls.panel / 'references/test.json')})
        write_jsonl(cls.panel / 'panel.jsonl', panel_rows)
        write_json(cls.panel / 'manifest.json', {'format_version': 'transfer-panel-v1', 'files': tree_hashes(cls.panel)})
        cls.source_before = {str(p): tree_hashes(p) for p in (cls.base, cls.panel, cls.core_root, cls.emb_root)}

    def setUp(self):
        self.out = self.root / self._testMethodName
        self.request = {'cores': str(self.core_root), 'base_run': str(self.base),
                        'embedding_run': None, 'panel_dir': str(self.panel)}
        self.tokenizer = Tokenizer()

    def prepare(self):
        def load(path, **kw):
            self.assertEqual(Path(path), self.base / 'tokenizer')
            self.assertEqual(kw, {'local_files_only': True})
            return self.tokenizer
        module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
        with patch.dict(sys.modules, {'transformers': module}), patch('builtins.print'):
            self.plan = data.prepare(self.out, self.request)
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

    def test_four_exact_quotas_context_alignment_and_unchanged_training_protocol(self):
        plan = self.prepare()
        expected = deepcopy(self.config)
        expected.update(expected_train_size=320, epochs=30, recovery_every_steps=320, keep_recovery=2,
                        checkpoint_epochs=[0,1,2,3,4,5,6,7,8,9,10,13,16,19,22,25,28,30])
        self.assertEqual(plan['config'], expected)
        self.assertEqual(plan['updates_per_group'], 9600)
        source = {r['question_id']: r for r in self.core_rows}
        selected = {}
        for group, (k, m) in data.GROUPS.items():
            folder = self.out / 'bundle/prepared' / group
            self.assertEqual(validate_prepared(folder)['stats']['train'], 320)
            rows = list(iter_jsonl(folder / 'train.jsonl'))
            selected[group] = rows
            self.assertEqual(len({r['question_id'] for r in rows}), 320)
            self.assertEqual(Counter(r['structure_fps']['cluster_rank'] for r in rows), {rank: m for rank in range(1, k+1)})
            vectors = np.load(folder / 'context_embeddings.npy')
            for i, row in enumerate(rows):
                self.assertEqual(row['response'], source[row['question_id']]['response'])
                self.assertEqual(row['annotation'], source[row['question_id']]['annotation'])
                self.assertTrue(source[row['question_id']]['kept_in_core'])
                np.testing.assert_array_equal(vectors[i], self.context[row['structure_fps']['source_matrix_row']])
            for item in iter_jsonl(folder / 'inspection.jsonl'):
                self.assertTrue(item['supervised_text'].endswith('<|im_end|>'))
                self.assertIn('<think>', item['supervised_text'])
                self.assertNotIn('<think>', item['masked_prompt_text'])
        selection = read_json(self.out / 'bundle/selection.json')
        self.assertEqual(selection['overlap_counts']['k04-m80']['k08-m40'], 160)
        self.assertEqual(selection['overlap_counts']['k04-m80']['k32-m10'], 40)
        self.assertEqual(selection['overlap_counts']['k16-m20']['k32-m10'], 160)
        self.assertEqual(read_json(self.out / 'preflight.json')['excluded_by_reason'], {'holdout_or_benchmark_overlap': 3})
        self.assertEqual(self.source_before, {p: tree_hashes(Path(p)) for p in self.source_before})
        self.assertFalse(any((self.out / g).exists() for g in data.GROUPS))

    def test_endoftext_inherits_full_pool_and_each_frozen_selection(self):
        self.prepare()
        source = self.out / 'bundle'
        original_hashes = tree_hashes(source)
        target_run = self.root / 'runs/structure-fps-endoftext-320x30-s42'
        self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids(BASE_EOS)
        tf = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: self.tokenizer))
        args = ['train_structure_fps.py', '--endoftext-from', str(self.out), '--prepare-only']
        with (patch.dict(sys.modules, {'transformers': tf}), patch('builtins.print'),
              patch.dict(os.environ, REPEAT_SFT_ROOT=str(self.root)), patch.object(sys, 'argv', args),
              patch.object(data, 'select_groups', side_effect=AssertionError('Must not recompute FPS')),
              patch.object(Pipeline, 'invoke', side_effect=AssertionError('Must not start training'))):
            runner.main()
            plan = verify_bundle(target_run)
            runner.main()
        self.assertEqual(verify_bundle(target_run), plan)
        self.assertEqual(tree_hashes(source), original_hashes)
        self.assertEqual(plan['groups'], self.plan['groups'])
        self.assertEqual(plan['config'], self.plan['config'])
        target = target_run / 'bundle'
        for f in ('selection.json', 'source_sample_index.jsonl', 'context_embeddings.npy', 'candidate_audit.jsonl'):
            self.assertEqual(file_hash(source / f), file_hash(target / f))
        samples = list(iter_jsonl(target / 'pool/samples.jsonl'))
        self.assertEqual(len(samples), 5000)
        self.assertEqual(plan['endoftext']['verified_single_token_changes'], 5000)
        labels = np.load(self.core_root / 'setup/labels.npy')
        np.testing.assert_array_equal(np.load(target / 'pool/labels.npy'), labels)
        np.testing.assert_array_equal(np.load(target / 'pool/structure_embeddings.npy'), self.structure)
        core = {r['question_id'] for r in self.core_rows}
        for i, r in enumerate(samples):
            meta = r['structure_fps']
            self.assertEqual(meta['source_matrix_row'], i)
            self.assertEqual(meta['cluster_rank'], labels[i])
            self.assertEqual(meta['kept_in_core'], r['question_id'] in core)
            self.assertEqual(r['assistant_end_token'], BASE_EOS)
        for group in data.GROUPS:
            old, new = (path / 'prepared' / group for path in (source, target))
            manifest = validate_prepared(new)
            self.assertEqual(manifest['arguments']['assistant_end_token'], BASE_EOS)
            for name in ('selection_index.jsonl', 'annotations.jsonl', 'context_embeddings.npy',
                         'holdout.jsonl', 'panel.jsonl', 'chat_template.jinja'):
                self.assertEqual(file_hash(new / name), file_hash(old / name))
            before = list(iter_jsonl(old / 'train.jsonl'))
            after = list(iter_jsonl(new / 'train.jsonl'))
            self.assertEqual(after, [dict(r, assistant_end_token=BASE_EOS) for r in before])
            for r in after:
                saved = samples[r['structure_fps']['source_matrix_row']]
                self.assertIn(group, saved['structure_fps']['selected_groups'])
                self.assertEqual(r['sample_id'], saved['sample_id'])
            for r in iter_jsonl(new / 'inspection.jsonl'):
                self.assertTrue(r['supervised_text'].endswith(BASE_EOS))
                self.assertIn(CHAT_END, r['masked_prompt_text'])
                self.assertNotIn(BASE_EOS, r['masked_prompt_text'])
        self.assertFalse(any((target_run / group).exists() for group in data.GROUPS))
        self.assertEqual(self.source_before, {p: tree_hashes(Path(p)) for p in self.source_before})

    def test_actual_child_pause_resume_all_four_fresh_groups_and_all_milestones(self):
        self.prepare()
        self.fake_trainer()
        with Pipeline(self.out) as pipeline:
            self.assertFalse(runner.execute(self.out, self.plan, pipeline, stop_after=17))
            self.assertFalse((self.out / 'k08-m40').exists())
            first = tree_hashes(self.out / 'k04-m80/checkpoints/epoch-000')
            self.assertTrue(runner.execute(self.out, self.plan, pipeline))
            self.assertEqual(first, tree_hashes(self.out / 'k04-m80/checkpoints/epoch-000'))
            commands = list(iter_jsonl(self.out / 'commands.jsonl'))
            self.assertEqual([r['group'] for r in commands], ['k04-m80', 'k04-m80', 'k08-m40', 'k16-m20', 'k32-m10'])
            self.assertIn('--resume', commands[1]['command'])
            self.assertTrue(commands[1]['command'][-1].endswith('step-00000017'))
            for i in (0, 2, 3, 4):
                self.assertIn('--data', commands[i]['command'])
                self.assertNotIn('--resume', commands[i]['command'])
            self.assertTrue(runner.execute(self.out, self.plan, pipeline))
            self.assertEqual(len(list(iter_jsonl(self.out / 'commands.jsonl'))), 5)
        for group in data.GROUPS:
            for epoch in data.EPOCHS:
                path = self.out / group / 'checkpoints' / f'epoch-{epoch:03d}'
                self.assertEqual(read_json(path / 'complete.json')['step'], epoch*320)
                self.assertTrue((path / 'training_state.pt').exists())

    def test_shortage_reports_before_any_training_and_frozen_bundle_rejects_changes(self):
        original_filter = data.eligible_candidates
        def insufficient(*args, **kw):
            candidates, audit = original_filter(*args, **kw)
            candidates = {i: r for i, r in candidates.items() if r['structure_fps']['cluster_rank'] != 1}
            return candidates, audit
        with patch.object(data, 'eligible_candidates', insufficient):
            with self.assertRaisesRegex(ValueError, 'Insufficient eligible core samples'):
                self.prepare()
        self.assertFalse(read_json(self.out / 'preflight.json')['all_sufficient'])
        self.assertFalse((self.out / 'bundle').exists())
        self.assertFalse(any((self.out / g).exists() for g in data.GROUPS))
        self.prepare()
        with patch.object(data, 'read_sources', side_effect=AssertionError('Resume must use the bundle')):
            self.assertEqual(data.prepare(self.out, self.request), self.plan)
        with self.assertRaisesRegex(ValueError, 'Different experiment'):
            data.prepare(self.out, {**self.request, 'panel_dir': 'changed'})
        with (self.out / 'bundle/prepared/k04-m80/train.jsonl').open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            verify_bundle(self.out)

    def test_context_tampering_and_misalignment_rejected(self):
        path = self.emb_root / 'context_embeddings.npy'
        old = path.read_bytes()
        try:
            path.write_bytes(b'wrong vectors')
            with self.assertRaisesRegex(ValueError, 'changed'):
                data.read_sources(self.request)
        finally:
            path.write_bytes(old)
        job_path, complete_path = self.emb_root / 'embedding/job.json', self.emb_root / 'complete.json'
        original_job, original_complete = job_path.read_bytes(), complete_path.read_bytes()
        try:
            changed = read_json(job_path)
            changed['spec']['revision'] = 'b'*40
            changed['identity'] = digest(changed['spec'])
            write_json(job_path, changed)
            complete = read_json(complete_path)
            complete['job_identity'] = changed['identity']
            write_json(complete_path, complete)
            with self.assertRaisesRegex(ValueError, 'same input identities'):
                data.read_sources(self.request)
        finally:
            job_path.write_bytes(original_job)
            complete_path.write_bytes(original_complete)
        wrong = deepcopy(self.core_rows[0])
        wrong['question'] += ' modified'
        with self.assertRaisesRegex(ValueError, 'identity'):
            data.candidate_row(wrong)

    def test_partial_initialization_is_preserved_and_next_group_still_starts_base(self):
        self.prepare()
        self.fake_trainer()
        with Pipeline(self.out) as pipeline:
            with patch.dict(os.environ, {'CURATED_TEST_FAIL_INIT': '1'}):
                with self.assertRaises(RuntimeError):
                    runner.execute(self.out, self.plan, pipeline)
            self.assertTrue((self.out / 'k04-m80/partial.txt').exists())
            self.assertTrue(runner.execute(self.out, self.plan, pipeline))
        archived = list((self.out / 'incomplete_initializations').glob('k04-m80-*'))
        self.assertEqual(len(archived), 1)
        self.assertTrue((archived[0] / 'partial.txt').exists())
        self.assertTrue((self.out / 'complete.json').exists())


if __name__ == '__main__':
    unittest.main()
