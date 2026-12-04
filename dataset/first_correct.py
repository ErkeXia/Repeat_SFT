"""CPU-only first-correct-box cleaning. No model, tokenizer or network access."""
from __future__ import annotations

from functools import lru_cache
import logging
import multiprocessing as mp
import re

VERSION = "first-correct-box-v1"
HEADING = re.compile(r'(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?Final Answers?:?(?:\*\*)?:?[ \t]*$')


def scan_boxes(text):
    """Balanced braces, including nested fractions and escaped set braces.

    Malformed boxes are recorded separately: a broken later tail must not hide
    a valid earlier answer. Offsets are Python character offsets in the original.
    """
    spans, malformed = [], []
    covered = -1
    for match in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        if match.start() < covered:
            continue
        depth = 1
        for i in range(match.end(), len(text)):
            if text[i] not in '{}':
                continue
            back = i - 1
            while back >= 0 and text[back] == '\\':
                back -= 1
            if (i - back - 1) % 2:
                continue
            depth += 1 if text[i] == '{' else -1
            if depth == 0:
                spans.append({'start': match.start(), 'end': i + 1,
                              'content': text[match.end():i].strip()})
                covered = i + 1
                break
        else:
            malformed.append(match.start())
    return spans, malformed


def normalize(value):
    text = str(value).strip().replace('\u2212', '-').replace('\u00a0', ' ')
    for opening, closing in ((r'\[', r'\]'), (r'\(', r'\)'), ('$$', '$$'), ('$', '$')):
        if text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)].strip()
    boxes, bad = scan_boxes(text)
    if len(boxes) == 1 and not bad and boxes[0]['start'] == 0 and boxes[0]['end'] == len(text):
        text = boxes[0]['content']
    text = re.sub(r'\\(?:left|right)\b', '', text)
    text = text.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac')
    text = re.sub(r'\\(?:textbf|mathbf|mathrm|text)\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\(?:[,;! ]|quad\b|qquad\b)', '', text)
    text = re.sub(r'([_^])\{([a-zA-Z0-9]+)\}', r'\1\2', text)
    return re.sub(r'\s+', '', text)


def _symbolic_worker(connection):
    """Persistent isolated worker: also provides working timeouts on Windows.

    math-verify 0.8's own Windows timeout uses an unpicklable local function.
    Disable its inner timeouts; the parent terminates this process on timeout.
    """
    try:
        logging.disable(logging.CRITICAL)
        from math_verify import LatexExtractionConfig, parse, verify

        @lru_cache(maxsize=512)
        def parsed(value):
            return parse('$' + value.strip('$') + '$',
                         extraction_config=[LatexExtractionConfig()],
                         fallback_mode='no_fallback', parsing_timeout=None)

        connection.send(('ready', None))
        while True:
            pair = connection.recv()
            if pair is None:
                return
            try:
                gold, prediction = (parsed(x) for x in pair)
                correct = bool(gold and prediction and verify(
                    gold, prediction, strict=True, timeout_seconds=None))
                connection.send((correct, None))
            except Exception as exc:
                connection.send((False, type(exc).__name__ + ': ' + str(exc)[:160]))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        connection.send(('error', str(exc)))
    finally:
        connection.close()


class AnswerMatcher:
    def __init__(self, mode='math-verify', timeout=3):
        self.mode, self.timeout = mode, timeout
        self.process = self.connection = None
        self.cache = {}

    def start(self):
        if self.mode != 'math-verify' or self.process is not None:
            return
        ctx = mp.get_context('spawn')
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=_symbolic_worker, args=(child,), daemon=True)
        self.process.start()
        child.close()
        if not self.connection.poll(60):
            self.close()
            raise RuntimeError('math-verify worker startup timed out')
        status, error = self.connection.recv()
        if status != 'ready':
            self.close()
            raise RuntimeError('Install math-verify[antlr4_13_2]==0.8.0: ' + str(error))

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.join()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def compare(self, gold, prediction):
        g, p = normalize(gold), normalize(prediction)
        if not g or not p:
            return False, 'empty', None
        if g == p:
            return True, 'normalized_exact', None
        if self.mode == 'literal':
            return False, 'literal_mismatch', None
        # Never do substring matches or discard members of a multi-answer gold.
        pair = (str(gold).strip(), str(prediction).strip())
        if pair in self.cache:
            return self.cache[pair]
        self.start()
        self.connection.send(pair)
        if not self.connection.poll(self.timeout):
            self.close()
            result = (False, 'math_verify_timeout', 'comparison_timeout')
        else:
            correct, error = self.connection.recv()
            result = (bool(correct), 'math_verify', error)
        if len(self.cache) >= 4096:
            self.cache.clear()
        self.cache[pair] = result
        return result


def math_ranges(text):
    """Find paired math environments, to avoid splitting a sentence inside one."""
    ranges, active = [], None
    for m in re.finditer(r'\\\[|\\\]|\\\(|\\\)|(?<!\\)\$\$|(?<!\\)\$', text):
        token = m.group()
        if active is not None and active[1] == '$' and re.search(r'\n\s*\n', text[active[0]:m.start()]):
            # A stray inline dollar in an earlier paragraph must not wrap a later
            # boxed answer and the next paragraph's first formula into one range.
            active = None
        if active is None:
            if token in (r'\[', r'\(', '$', '$$'):
                active = (m.start(), {r'\[': r'\]', r'\(': r'\)'}.get(token, token))
        elif token == active[1]:
            ranges.append((active[0], m.end()))
            active = None
    return ranges


def answer_end(text, box, limit, spans):
    """Keep the sentence's units/punctuation and math closers, not another thought."""
    after = box['end']
    tail = text[after:limit]
    boundaries = [len(tail)]
    # A new line is a safe outer boundary except for a closing display delimiter.
    newline = re.search(r'\n(?![ \t]*\\[\])])', tail)
    if newline:
        boundaries.append(newline.start())
    restart = re.search(r'\b(?:But\s+wait|However|Let\s+me|Let\s+us|Now\s+let|Alternatively|'
                        r'To\s+(?:check|verify)|Checking|Wait|Double.check)\b', tail, re.I)
    if restart:
        boundaries.append(restart.start())
    # A second boxed answer (possibly a different subpart) is never silently kept.
    later = [b['start'] - after for b in spans if b['start'] >= after]
    if later:
        boundaries.append(min(later))
    boundary = after + min(boundaries)
    ranges = math_ranges(text[:limit])
    for m in re.finditer(r'[.!?](?=\s|$)', text[after:boundary]):
        pos = after + m.start()
        if not any(a <= pos < b for a, b in ranges):
            boundary = after + m.end()
            break
    if later and boundary == after + min(later):
        raise ValueError('multiple_boxes_in_same_sentence')
    # If the box itself is inside a display, retain its closing delimiter.
    for a, b in ranges:
        if a <= box['start'] < b and boundary < b:
            if any(box['end'] <= s['start'] < b for s in spans):
                raise ValueError('multiple_boxes_in_same_math_expression')
            if not re.fullmatch(r'\s*(?:\+\s*C\s*)?(?:\\\]|\\\)|\$\$?)', text[after:b]):
                raise ValueError('ambiguous_math_closer_after_answer')
            boundary = b
    # Very long unpunctuated tails are ambiguous, not a reason to retain 1k of thought.
    if boundary - after > 400:
        raise ValueError('ambiguous_answer_sentence_end')
    return boundary


def clean_response(text, gold, matcher):
    spans, malformed = scan_boxes(text)
    audit = {'status': 'review', 'reason': None, 'flags': [], 'boxes': spans,
             'malformed_box_offsets': malformed, 'comparisons': [],
             'original_characters': len(text), 'edited_characters': None}
    if gold is None or not str(gold).strip():
        audit['reason'] = 'missing_reference'
        return None, audit
    selected = None
    for i, box in enumerate(spans):
        if not box['content']:
            continue
        matched, method, error = matcher.compare(gold, box['content'])
        audit['comparisons'].append({'box_index': i, 'matched': matched,
                                     'method': method, 'error': error})
        if matched:
            selected = i
            break
    if selected is None:
        audit['reason'] = 'no_matching_box' if spans else 'no_complete_box'
        return None, audit
    box = spans[selected]
    audit.update(selected_box_index=selected, match_method=audit['comparisons'][-1]['method'])
    if any(c['error'] for c in audit['comparisons']):
        audit['flags'].append('earlier_match_error_firstness_uncertain')
    if any(b['content'] for b in spans[:selected]):
        audit['flags'].append('earlier_unmatched_boxes')
    if len({normalize(b['content']) for b in spans if b['content']}) > 1:
        audit['flags'].append('multiple_distinct_box_texts')
    if malformed:
        audit['flags'].append('malformed_original_box')
        if any(p < box['end'] for p in malformed):
            audit['reason'] = 'malformed_box_before_cut'
            return None, audit
    if text.count('<think>') != 1 or text.count('</think>') != 1 or not text.lstrip().startswith('<think>'):
        audit['reason'] = 'unexpected_think_structure'
        return None, audit
    opening, closing = text.index('<think>') + 7, text.index('</think>')
    inside = opening <= box['start'] < closing
    if not inside:
        audit['flags'].append('matched_box_after_think')
    try:
        end = answer_end(text, box, closing if inside else len(text), spans)
        if inside:
            start = max(opening, text.rfind('\n\n', opening, box['start']) + 2)
            ranges = math_ranges(text[:end])
            boundaries = [start + m.end() for m in re.finditer(
                r'[.!?]\s+(?=[A-Z])', text[start:box['start']])
                if not any(a <= start + m.start() < b for a, b in ranges)]
            start = boundaries[-1] if boundaries else start
            for a, b in ranges:
                if a < start < b:
                    start = a
            headings = list(HEADING.finditer(text[opening:box['start']]))
            if headings and opening + headings[-1].end() >= start:
                start = opening + headings[-1].start()
            reasoning, final = text[opening:start].strip(), text[start:end].strip()
        else:
            start = closing + len('</think>')
            reasoning, final = text[opening:closing].strip(), text[start:end].strip()
        # Formatting headings are not reasoning. Keep all substantive prefix text.
        reasoning = HEADING.sub('', reasoning).strip()
        final = HEADING.sub('', final).strip()
        final = re.sub(r'^(?:#{1,6}\s*)?(?:\*\*)?Final Answers?:?(?:\*\*)?:?\s+', '', final, flags=re.I)
        if not final or not scan_boxes(final)[0]:
            raise ValueError('empty_final_answer')
        if final.count('$') % 2 or final.count(r'\[') != final.count(r'\]') or final.count(r'\(') != final.count(r'\)'):
            raise ValueError('unbalanced_final_math_delimiters')
        if reasoning.count('$') % 2 or reasoning.count(r'\[') != reasoning.count(r'\]') or reasoning.count(r'\(') != reasoning.count(r'\)'):
            audit['flags'].append('unbalanced_reasoning_math_delimiters')
        if re.search(r'\b(?:if they|but|maybe|perhaps|or in|instead)\b', text[box['end']:end], re.I):
            audit['flags'].append('qualified_answer_tail')
        edited = '<think>\n' + reasoning + '\n</think>\n\n**Final Answer**\n' + final + '\n'
        audit.update(status='cleaned', reason=None, matched_inside_think=inside,
                     reasoning_original_span=[opening, start if inside else closing],
                     final_original_span=[start, end], retained_through=end,
                     removed_tail_characters=len(text) - end,
                     edited_characters=len(edited))
        return edited, audit
    except ValueError as exc:
        audit['reason'] = str(exc)
        return None, audit
