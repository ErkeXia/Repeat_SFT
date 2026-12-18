"""Offline only. The 5000 questions, API client and responses are synthetic."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import annotate_math_topics as job
from dataset import math_topics as topics
from dataset.tests.test_action_annotation import BatchClient, raw
from recipe.common import iter_jsonl, read_json, write_jsonl
from recipe.encoding import question_id


def sample(i, text=None):
    q = text or f'Find the number of arrangements of {i} items. Answer: SECRET_ANSWER'
    return {'question_id': question_id(q), 'question': q, 'row_index': i, 'answer': 'SECRET_SHORT',
            'response': 'SECRET_RESPONSE', 'messages': [{'role': 'user', 'content': 'SECRET_PROMPT'}],
            'structure_fps': {'cluster_id': 'SECRET_CLUSTER'}, 'annotation': 'SECRET_ANNOTATION'}


def response(req, **changes):
    obj = dict(topic_id='D01', alternative_topic_id=None, needs_review=False,
               reason=req['body']['messages'][1]['content'])
    return raw(req['custom_id'], json.dumps({**obj, **changes}))


def check_stop():
    pass


class MathTopicTests(unittest.TestCase):
    def setUp(self):
        temp = job.ROOT / '.test_tmp'
        temp.mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=temp)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = self.root / 'samples.jsonl'
        self.pilot = self.root / 'pilot'
        self.full = self.root / 'full'

    def prepare(self):
        write_jsonl(self.source, (sample(i) for i in range(5000)))
        return job.prepare(self.pilot, 'pilot', self.source, 42, None, check_stop)

    def test_legal_topics_and_question_boundaries(self):
        self.assertEqual((len(topics.TAXONOMY), len(topics.TOPICS)), (7, 25))
        for q in ['Try to answer: Which option is true?', 'Find the solution.', 'Find all solutions.',
                  'Find the answer to the following question.', '2-1']:
            self.assertEqual(topics.question_row(sample(1, q))['question'], q)
        for tail in [' Answer: 42.', '\n## Solution\nsecret', '\n\n**Final Answer**: secret', ' Hint. Try this',
                     '\n\\section*{Answer}\n42', '\nHints:\nsecret', '<think>secret']:
            self.assertEqual(topics.question_row(sample(1, 'How many?' + tail))['question'], 'How many?')
        self.assertFalse(topics.question_row(sample(1, '9. Solution. Let the value be ...'))['question'])
        self.assertIn('check_figure', topics.question_row(sample(1, 'See ![](figure.png)'))['input_flags'])
        with self.assertRaisesRegex(ValueError, '5000'):
            write_jsonl(self.source, [sample(1), sample(1)])
            topics.read_pool(self.source, check_stop)
        with self.assertRaisesRegex(ValueError, 'identity'):
            topics.question_row({**sample(1), 'question': 'Different question'})

    def test_pilot_payload_resume_then_explicit_expansion(self):
        plan = self.prepare()
        self.assertEqual((plan['requests'], len(plan['parts'])), (200, 1))
        requests = self.pilot / 'setup/requests/part-0001.jsonl'
        self.assertNotIn('SECRET', requests.read_text(encoding='utf-8'))
        selected = list(iter_jsonl(self.pilot / 'setup/samples.jsonl'))
        self.assertEqual(selected, topics.pilot_sample(topics.read_pool(self.source, check_stop), 42))
        for r, req in zip(selected, iter_jsonl(requests)):
            self.assertEqual(req['body']['messages'], [{'role': 'system', 'content': topics.SYSTEM},
                                                       {'role': 'user', 'content': r['question']}])
            self.assertEqual(req['body']['enable_thinking'], False)
            self.assertEqual(req['body']['model'], 'qwen3.7-plus')
        with patch.object(job, 'make_client', side_effect=AssertionError('unexpected API')):
            job.run(self.pilot, plan, check_stop, offline=True)
        with self.assertRaisesRegex(ValueError, 'Finish the pilot'):
            job.prepare(self.full, 'full', self.source, 42, self.pilot, check_stop)
        client = BatchClient(fail_after_create=True, request_to_raw=response)
        with self.assertRaisesRegex(RuntimeError, 'intent saved'):
            job.run(self.pilot, plan, check_stop, client=client)
        job.run(self.pilot, job.load_plan(self.pilot), check_stop, client=client)
        job.run(self.pilot, plan, check_stop)  # Completed jobs replay offline without an API key.
        self.assertEqual((client.creates, client.uploads, client.downloads), (1, 1, 1))
        results = list(iter_jsonl(self.pilot / 'report/results.jsonl'))
        self.assertEqual(len(results), 200)
        self.assertTrue(all(r['reason'] == r['question'] and r['topic'] == '组合计数' for r in results))
        self.assertFalse((self.full / 'setup').exists())
        write_jsonl(self.source, (sample(i) for i in reversed(range(5000))))
        full = job.prepare(self.full, 'full', self.source, 42, self.pilot, check_stop)
        self.assertEqual((full['questions'], full['requests'], full['reused']), (5000, 4800, 200))
        self.assertEqual([p['count'] for p in full['parts']], [500]*9 + [300])
        self.assertFalse(set(plan['parts'][0]['ids']) & {cid for p in full['parts'] for cid in p['ids']})
        job.run(self.full, full, check_stop, client=client)
        summary = read_json(self.full / 'report/summary.json')
        self.assertEqual(summary['domain_counts']['Discrete Mathematics'], 5000)
        self.assertEqual(summary['reused_from_pilot'], 200)
        self.assertEqual(len({r['question_id'] for r in iter_jsonl(self.full / 'report/annotations.jsonl')}), 5000)
        self.assertEqual(client.creates, 11)

    def test_running_then_terminal_and_no_question_safety(self):
        write_jsonl(self.source, (sample(i, 'Solution. No stem.' if i == 0 else f'What is {i} plus two?')
                                  for i in range(5000)))
        plan = job.prepare(self.pilot, 'pilot', self.source, 42, None, check_stop)
        client = BatchClient(request_to_raw=response)
        query = client.batches.retrieve

        def in_progress(ident):
            state = query(ident)
            state.status = 'in_progress'
            return state

        client.batches.retrieve = in_progress
        job.run(self.pilot, plan, check_stop, once=True, client=client)
        self.assertEqual(read_json(self.pilot / 'report/summary.json')['pending'], 200)
        self.assertNotIn('No stem', client.inputs['file-1'])
        client.batches.retrieve = query
        client.jobs['batch-1'].status = 'completed'
        job.run(self.pilot, plan, check_stop, client=client)
        self.assertEqual(client.creates, 1)
        self.assertFalse(list(iter_jsonl(self.pilot / 'report/needs_review.jsonl')))
        full = job.prepare(self.full, 'full', self.source, 42, self.pilot, check_stop)
        self.assertEqual(full['requests'], 4799)
        rows, _ = job.collected(self.full, full)
        self.assertEqual([r['row_index'] for r in rows if r['status'] == 'no_question'], [0])

    def test_invalid_answers_are_not_other_and_html_is_escaped(self):
        plan = self.prepare()
        ids = plan['parts'][0]['ids']

        def respond(req):
            cid = req['custom_id']
            if cid == ids[0]:
                return {'custom_id': cid, 'error': {'message': 'failed'}}
            if cid == ids[1]:
                return response(req, topic_id='O01', reason='<script>alert("x")</script>')
            if cid == ids[2]:
                return response(req, alternative_topic_id='P01')
            if cid == ids[3]:
                return response(req, topic_id='A88')
            if cid == ids[4]:
                return raw(cid, 'truncated', finish='length')
            return response(req)

        job.run(self.pilot, plan, check_stop, client=BatchClient(request_to_raw=respond))
        summary = read_json(self.pilot / 'report/summary.json')
        self.assertEqual((summary['labeled'], summary['alternative_labels'], summary['domain_counts']['Other']),
                         (197, 1, 1))
        self.assertEqual(summary['status_counts'], {'api_error': 1, 'invalid_output': 2, 'labeled': 197})
        self.assertEqual(sum(summary['topic_counts'].values()), 197)
        html = (self.pilot / 'report/report.html').read_text(encoding='utf-8')
        self.assertIn('&lt;script&gt;alert', html)
        full = job.prepare(self.full, 'full', self.source, 42, self.pilot, check_stop)
        self.assertEqual(full['requests'], 4803)

    def test_refuse_wrong_pool_and_changed_request_files(self):
        plan = self.prepare()
        job.run(self.pilot, plan, check_stop, client=BatchClient(request_to_raw=response))
        write_jsonl(self.source, (sample(i+1) for i in range(5000)))
        with self.assertRaisesRegex(ValueError, 'Pilot pool'):
            job.prepare(self.full, 'full', self.source, 42, self.pilot, check_stop)
        with self.assertRaisesRegex(ValueError, 'Different source'):
            job.prepare(self.pilot, 'pilot', self.source, 43, None, check_stop)
        (self.pilot / 'setup/requests/part-0001.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
            job.load_plan(self.pilot)


if __name__ == '__main__':
    unittest.main()
