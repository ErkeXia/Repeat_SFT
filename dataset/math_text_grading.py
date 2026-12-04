"""Versioned mathematical/text answer grading; no models or GPU imports."""
from __future__ import annotations

from functools import lru_cache
import logging
import multiprocessing as mp
import re
import unicodedata

from recipe.common import append_jsonl, digest, file_hash, read_json, recover_jsonl, write_json
from recipe.grading import extract_answer

VERSION = 'boxed-final-math-text-v2'


def normalize_text(value):
    """Whole-answer formatting only. Never substring-match or map 丙 to C."""
    text = unicodedata.normalize('NFC', str(value)).strip()
    for _ in range(8):
        before = text
        for left, right in (('$$', '$$'), ('$', '$'), (r'\(', r'\)'), (r'\[', r'\]'), ('**', '**')):
            if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
                text = text[len(left):-len(right)].strip()
                break
        match = re.fullmatch(r'\\(?:text|textbf|mathrm|mathbf|mbox|boxed)\s*\{([^{}]*)\}', text, re.S)
        if match:
            text = match[1].strip()
        if before == text:
            break
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def literal_reference(value):
    text = normalize_text(value)
    if re.fullmatch(r'[\u3400-\u9fff\s，。、；：！？,.!?;:·]+', text):
        return True
    return text.casefold() in {'yes', 'no', 'true', 'false', 'impossible', 'no solution', 'no solutions', 'none'}


def plain_text(value):
    return bool(re.fullmatch(r'[A-Za-z\u3400-\u9fff\s.,;:!?，。、；：！？\-\x27]+', normalize_text(value)))


def _worker(pipe):
    try:
        logging.disable(logging.CRITICAL)
        from math_verify import LatexExtractionConfig, parse, verify
        @lru_cache(maxsize=1024)
        def parsed(value):
            return parse('$' + str(value).strip('$') + '$', extraction_config=[LatexExtractionConfig()],
                         fallback_mode='no_fallback', parsing_timeout=None)
        pipe.send(('ready', None))
        while True:
            command, gold, prediction = pipe.recv()
            try:
                reference = parsed(gold)
                if command == 'parse':
                    result = bool(reference)
                else:
                    if not reference:
                        raise ValueError(f'Unparseable mathematical reference: {gold!r}')
                    predicted = parsed(prediction)
                    result = bool(predicted and verify(reference, predicted, timeout_seconds=None))
                pipe.send((result, None))
            except Exception as exc:
                pipe.send((None, type(exc).__name__ + ': ' + str(exc)[:400]))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(('error', str(exc)))
    finally:
        pipe.close()


class MathTextJudge:
    """Persistent process with an outer timeout (also works on Windows spawn)."""
    def __init__(self, timeout=15):
        self.timeout = timeout
        self.process = self.pipe = None
        self.references = {}

    def start(self):
        if self.process is not None:
            return
        ctx = mp.get_context('spawn')
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(child,), daemon=True)
        self.process.start()
        child.close()
        if not self.pipe.poll(45):
            self.close()
            raise RuntimeError('Mathematical grader startup timed out')
        status, error = self.pipe.recv()
        if status != 'ready':
            self.close()
            raise RuntimeError('Mathematical grader unavailable: ' + str(error))

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.join()
            self.process = None
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None

    def request(self, command, gold, prediction=None):
        self.start()
        self.pipe.send((command, gold, prediction))
        if not self.pipe.poll(self.timeout):
            self.close()
            raise TimeoutError('Mathematical grading operation timed out')
        result, error = self.pipe.recv()
        if error is not None:
            raise ValueError(error)
        return result

    def reference_mode(self, gold):
        key = str(gold)
        if key not in self.references:
            if not normalize_text(gold):
                raise ValueError('Empty reference answer')
            if literal_reference(gold):
                mode = 'text'
            elif self.request('parse', gold):
                mode = 'math'
            elif plain_text(gold):
                mode = 'text'
            else:
                raise ValueError(f'Unresolved reference answer: {gold!r}')
            self.references[key] = mode
        return self.references[key]

    def grade(self, text, gold, task):
        if task != 'math':
            raise ValueError('This version is scoped to the Math-CoT pass@4 experiment')
        extracted, method = extract_answer(text, task)
        result = {'extracted_answer': extracted, 'extraction_method': method,
                  'extractable': extracted is not None, 'correct': False, 'grading_error': None,
                  'answer_comparison': None}
        try:
            mode = self.reference_mode(gold)
            result['answer_comparison'] = mode
            if extracted is not None:
                if mode == 'text':
                    reference, prediction = normalize_text(gold), normalize_text(extracted)
                    if reference.casefold() in {'yes', 'no', 'true', 'false', 'impossible', 'none', 'no solution', 'no solutions'}:
                        reference, prediction = reference.casefold(), prediction.casefold()
                    result['correct'] = reference == prediction
                else:
                    result['correct'] = self.request('equal', gold, extracted)
        except Exception as exc:
            result.update(correct=None, grading_error=type(exc).__name__ + ': ' + str(exc))
        return result


def preflight(out, panel, check_stop=lambda: None, judge=None):
    """Check ALL references before any new GPU work; resume per-question records."""
    identity = {'grader_version': VERSION, 'references_sha256': digest(
        [(q['sample_id'], q['gold_answer']) for q in panel])}
    path = out / 'reference_preflight'
    path.mkdir(parents=True, exist_ok=True)
    if (path / 'identity.json').exists() and read_json(path / 'identity.json') != identity:
        raise ValueError('Reference preflight inputs/version changed')
    write_json(path / 'identity.json', identity)
    log = path / 'references.jsonl'
    records = recover_jsonl(log)
    expected = {q['sample_id']: q for q in panel}
    done = {}
    for record in records:
        sid = record['sample_id']
        if sid in done or sid not in expected or record['gold_answer'] != expected[sid]['gold_answer']:
            raise ValueError('Invalid reference preflight record')
        done[sid] = record
    if (path / 'complete.json').exists():
        if read_json(path / 'complete.json') != {'references_sha256': file_hash(log), 'questions': len(panel)}:
            raise ValueError('Reference preflight changed')
        if len(done) != len(panel) or any(r['error'] for r in records):
            raise ValueError('Invalid successful preflight marker')
        return
    owned = judge is None
    judge = judge or MathTextJudge()
    try:
        if owned:
            judge.start()  # Dependency/startup failures are not 10,000 bad references.
        for q in panel:
            check_stop()
            if q['sample_id'] in done:
                continue
            try:
                mode, error = judge.reference_mode(q['gold_answer']), None
            except Exception as exc:
                mode, error = None, type(exc).__name__ + ': ' + str(exc)
            record = {'sample_id': q['sample_id'], 'row_index': q.get('row_index'),
                      'gold_answer': q['gold_answer'], 'mode': mode, 'error': error}
            append_jsonl(log, record)
            records.append(record)
            done[q['sample_id']] = record
            if len(done) % 250 == 0:
                print(f'REFERENCE PREFLIGHT {len(done)}/{len(panel)}', flush=True)
    finally:
        if owned:
            judge.close()
    errors = [r for r in records if r['error']]
    write_json(path / 'summary.json', {'questions': len(panel), 'checked': len(done),
               'math': sum(r['mode'] == 'math' for r in records), 'text': sum(r['mode'] == 'text' for r in records),
               'unresolved': errors, 'grader_version': VERSION})
    if errors:
        raise ValueError(f'{len(errors)} references require review; no new inference started. See {path / "summary.json"}')
    write_json(path / 'complete.json', {'references_sha256': file_hash(log), 'questions': len(panel)})
