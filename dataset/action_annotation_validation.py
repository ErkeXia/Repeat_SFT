"""Versioned structural checks and precise, repairable description diagnostics."""
from __future__ import annotations

import json
import re

LEGACY = 'legacy-v1'
SEGMENTS = 'segments-v2'
RELAXED = 'relaxed-v3'
LEGACY_FORBIDDEN = (r'triang\w*|circl\w*|angles?|tangen\w*|primes?|integers?|divisor\w*|'
                    r'modulo|remainders?|polynomi\w*|roots?|derivativ\w*|integral\w*|matri(?:x|ces)|'
                    r'vector\w*|probabilit\w*|chessboard\w*|domino\w*|graphs?|vert(?:ex|ices)|'
                    r'sines?|cosines?|logarithm\w*|coordinat\w*|cauchy[–-]schwarz|pigeonhole|vieta')
FORBIDDEN = {
    LEGACY: re.compile(r'\b(?:' + LEGACY_FORBIDDEN + r')\b', re.I),
    SEGMENTS: re.compile(r'\b(?:' + LEGACY_FORBIDDEN +
                         r'|linear\w*|quadratic\w*|cubic\w*|geometric\w*|trigonometric\w*|'
                         r'algebraic\w*|gradient\w*|slopes?|quadrants?|denominators?|numerators?|'
                         r'fraction\w*|am[–-]gm)\b', re.I),
}
FORBIDDEN[RELAXED] = FORBIDDEN[SEGMENTS]


def validation_rules(schema, *, allow_problem=False):
    """Machine-readable rules frozen/reported alongside each annotation view."""
    return {'schema': schema, 'check_start_quote': schema == SEGMENTS,
            'segments_required': schema == SEGMENTS,
            'description_min_words': 1 if schema == RELAXED else 12,
            'description_max_words': 50 if schema == RELAXED else 22,
            'single_sentence_required': schema != LEGACY,
            'forbidden_terms_version': SEGMENTS if schema == RELAXED else schema,
            'allow_the_problem': allow_problem,
            'forbidden_narrator_references': ['the solver', 'the model', 'the author'] +
                                           ([] if allow_problem else ['the problem'])}


def validate_annotation(content, labels, reference=None, schema=LEGACY, *, allow_problem=False):
    if schema not in FORBIDDEN:
        raise ValueError(f'Unsupported annotation schema: {schema}')
    structural, descriptions, warnings = [], [], []
    result = {'annotation': None, 'structure_errors': structural,
              'description_errors': descriptions, 'validation_warnings': warnings}
    try:
        def unique(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f'Duplicate JSON key: {k}')
                obj[k] = v
            return obj
        obj = json.loads(content, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError) as exc:
        structural.append(f'Invalid raw JSON: {exc}')
        return result
    result['annotation'] = obj
    keys = {'status', 'unresolved_reason', 'steps'} | ({'segments'} if schema == SEGMENTS else set())
    allowed_keys = [keys, keys | {'segments'}] if schema == RELAXED else [keys]
    if not isinstance(obj, dict) or set(obj) not in allowed_keys:
        structural.append('Expected exactly ' + ', '.join(sorted(keys)))
        return result
    steps = obj['steps']
    if obj['status'] == 'unresolved':
        if (steps != [] or (schema == SEGMENTS and obj['segments'] != []) or
                not isinstance(obj['unresolved_reason'], str) or not obj['unresolved_reason'].strip()):
            structural.append('Unresolved requires empty steps/segments and a nonempty reason')
        return result
    if obj['status'] != 'ok' or obj['unresolved_reason'] is not None:
        structural.append('Invalid status/unresolved_reason combination')
    if not isinstance(steps, list) or len(steps) < 3 or (schema == LEGACY and len(steps) > 7):
        structural.append('Expected 3–7 steps' if schema == LEGACY else 'Expected at least 3 steps; no hard maximum')
        return result
    if schema == SEGMENTS:
        segments = obj['segments']
        if not isinstance(segments, list) or len(segments) != len(steps):
            structural.append('segments and steps must have the same length')
        else:
            cursor = 0
            for i, segment in enumerate(segments, 1):
                if not isinstance(segment, dict) or set(segment) != {'step_id', 'start_quote'}:
                    structural.append(f'Segment {i}: expected exactly step_id, start_quote')
                    continue
                if type(segment['step_id']) is not int or segment['step_id'] != i:
                    structural.append(f'Segment {i}: nonconsecutive step_id')
                quote = segment['start_quote']
                if not isinstance(quote, str) or not quote.strip():
                    structural.append(f'Segment {i}: start_quote must be a nonempty string')
                    continue
                if not 4 <= len(quote.split()) <= 8:
                    structural.append(f'Segment {i}: start_quote must contain 4–8 whitespace-separated words')
                if reference is not None:
                    pos = reference.find(quote, cursor)
                    if pos < 0:
                        structural.append(f'Segment {i}: start_quote absent verbatim or out of chronological order')
                    else:
                        cursor = pos + 1
            if reference is None:
                warnings.append('Source text unavailable: start_quote locations were not checked')
    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict) or set(step) != {'step_id', 'action', 'desc'}:
            structural.append(f'Step {i}: unexpected fields')
            continue
        if type(step['step_id']) is not int or step['step_id'] != i:
            structural.append(f'Step {i}: nonconsecutive step_id')
        if step['action'] not in labels:
            structural.append(f'Step {i}: unknown action')
        desc = step['desc']
        if not isinstance(desc, str):
            structural.append(f'Step {i}: desc must be a string')
            continue
        def issue(code, message, **details):
            descriptions.append({'step_id': i, 'code': code, 'message': f'Step {i}: {message}', **details})
        count = len(desc.split())
        minimum, maximum = (1, 50) if schema == RELAXED else (12, 22)
        if not minimum <= count <= maximum:
            issue('word_count', f'word count {count} outside {minimum}–{maximum}',
                  actual=count, minimum=minimum, maximum=maximum)
        found = list(dict.fromkeys(re.findall(r'\d+|[=<>^*/\\$]|(?<!\S)[+−-](?!\S)', desc)))
        if found:
            issue('formula_or_number', f'digits/formula/operator detected: {found}', found=found)
        found = list(dict.fromkeys(m.group() for m in FORBIDDEN[schema].finditer(desc)))
        if found:
            issue('forbidden_terms', f'forbidden terms {found}', found=found)
        narrator_pattern = r'\bthe (?:solver|model|author)\b' if allow_problem else r'\bthe (?:solver|model|author|problem)\b'
        found = list(dict.fromkeys(re.findall(narrator_pattern, desc, re.I)))
        if found:
            issue('narrator_reference', f'forbidden narrator reference: {found}', found=found)
        if not re.fullmatch(r'[^.!?\n]+[.]', desc.strip()):
            if schema != LEGACY:
                issue('single_sentence', 'use one sentence ending with one period, without internal sentence terminators/newlines')
            else:
                warnings.append(f'Step {i}: manually check single-sentence punctuation')
    return result


def repair_guard(original, candidate, allowed_step_ids):
    """Accept edits ONLY to desc strings of the explicitly flagged steps."""
    from copy import deepcopy
    if not isinstance(candidate, dict):
        return ['Repair did not return a JSON object']
    masked = deepcopy(candidate)
    if not isinstance(masked.get('steps'), list) or len(masked['steps']) != len(original['steps']):
        return ['Repair changed the number or shape of steps']
    for i, (before, after) in enumerate(zip(original['steps'], masked['steps']), 1):
        if not isinstance(after, dict) or not isinstance(after.get('desc'), str):
            return [f'Repair step {i}: invalid description/step shape']
        if i in allowed_step_ids:
            after['desc'] = before['desc']
    if masked != original:
        return ['Repair changed protected fields: only flagged desc values may change; '
                'segments, status, reason, actions, step IDs/order/count and unflagged descriptions are immutable']
    return []
