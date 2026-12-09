"""Fill the user's three placeholders with full local traces and reviewed annotations."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GOLD = ROOT / 'dataset/math-cot-20k/calibration/actions15-250-v1/gold.jsonl'
TAXONOMY = ROOT / 'dataset/action_taxonomy_15.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    template = (HERE / 'system_prompt.template.txt').read_text(encoding='utf-8-sig')
    annotations = json.loads((HERE / 'annotations.json').read_text(encoding='utf-8'))
    gold = [json.loads(s) for s in GOLD.read_text(encoding='utf-8').splitlines() if s.strip()]
    by_row = {r['row_index']: r for r in gold}
    labels = {a['action_id']: a['action'] for a in json.loads(TAXONOMY.read_text(encoding='utf-8'))['actions']}
    assert len(annotations) == 3 and len({a['row_index'] for a in annotations}) == 3
    assert [a['example_index'] for a in annotations] == [1, 2, 3]
    examples, validation, evidence_lines = [], [], []
    prompt = template
    forbidden = re.compile(r'\b(?:triang\w*|circl\w*|angl\w*|tangent\w*|prim(?:e|es)|integers?|divisors?|modulo|'
                           r'remainder\w*|polynomial\w*|roots?|derivative\w*|integral\w*|matri\w*|vector\w*|'
                           r'probabilit\w*|chessboard\w*|domino\w*|graphs?|vert(?:ex|ices)|sines?|cosines?|'
                           r'logarithm\w*|coordinates?|Cauchy-Schwarz|Pigeonhole|Vieta)\b', re.I)
    for spec in annotations:
        i = spec['example_index']
        source = by_row[spec['row_index']]
        steps, evidence = [], []
        last_anchor = -1
        for position, step in enumerate(spec['steps'], 1):
            desc = step['desc']
            words = desc.split()
            assert 12 <= len(words) <= 22, (i, position, len(words), desc)
            assert desc.isascii() and desc.endswith('.') and desc.count('.') == 1
            assert not re.search(r'[0-9$\\=<>^*/+]', desc) and not re.search(r'(?<!\S)-(?!\S)', desc)
            assert not forbidden.search(desc), (i, position, desc)
            assert not re.search(r'\bthe (?:solver|model|author|problem)\b', desc, re.I)
            assert words[0] in {'Translate', 'Derive', 'Retrace', 'Reinterpret', 'Test', 'Partition', 'Select',
                                'Consider', 'Correct', 'Resolve', 'Substitute', 'Evaluate', 'Introduce', 'Replace', 'Combine', 'Compare'}
            anchor = source['response'].find(step['evidence'])
            assert anchor >= 0 and anchor > last_anchor, (i, position, step['evidence'])
            last_anchor = anchor
            steps.append({'step_id': position, 'action': labels[step['action_id']], 'desc': desc})
            evidence.append({'step_id': position, 'action_id': step['action_id'], 'quote': step['evidence'],
                             'start': anchor, 'end': anchor + len(step['evidence']), 'unit': 'unicode_codepoints'})
            validation.append({'example': i, 'row_index': source['row_index'], 'step_id': position,
                               'action_id': step['action_id'], 'desc_word_count': len(words)})
        assert 3 <= len(steps) <= 7
        output = {'status': 'ok', 'unresolved_reason': None, 'steps': steps}
        replacements = {
            f'<PASTE REAL QUESTION {i} HERE>': source['question'],
            f'<PASTE REAL CLEANED RESPONSE {i} HERE>': source['response'],
            f'<PASTE REAL MAPPED JSON OUTPUT {i} HERE — matching the exact output schema below>':
                json.dumps(output, ensure_ascii=False, indent=2),
            f'[FEW-SHOT EXAMPLE {i} PLACEHOLDER' + (' (OPTIONAL)' if i == 3 else '') + ']': f'[FEW-SHOT EXAMPLE {i}]',
        }
        for old, new in replacements.items():
            assert prompt.count(old) == 1, old
            prompt = prompt.replace(old, new, 1)
        examples.append({'example_index': i, 'row_index': source['row_index'], 'question_id': source['question_id'],
                         'sample_id': source['id'], 'question': source['question'],
                         'reference_solution': source['response'], 'output': output,
                         'trajectory': spec['trajectory'], 'evidence': evidence,
                         'reference_sha256': sha(source['response'].encode()),
                         'original_calibration_actions': source['action_sequence'],
                         'fewshot_actions': [s['action_id'] for s in spec['steps']]})
        evidence_lines.extend([f'EXAMPLE {i}: row={source["row_index"]}, question_id={source["question_id"]}',
                               spec['trajectory'], ''])
        for step, ev in zip(steps, evidence):
            evidence_lines.extend([f'{ev["step_id"]}. {step["action"]}', step['desc'],
                                   f'Evidence at response[{ev["start"]}:{ev["end"]}]:', ev['quote'], ''])
    assert '<PASTE REAL' not in prompt and 'PLACEHOLDER' not in prompt
    # All rule text outside the example block stays unchanged.
    assert prompt.split('REFERENCE EXAMPLES')[0] == template.split('REFERENCE EXAMPLES')[0]
    assert prompt.split('\nOUTPUT FORMAT\n')[1] == template.split('\nOUTPUT FORMAT\n')[1]
    for example in examples:
        assert example['reference_solution'] in prompt
    (HERE / 'system_prompt.txt').write_text(prompt, encoding='utf-8')
    (HERE / 'examples.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in examples), encoding='utf-8')
    (HERE / 'annotation_evidence.txt').write_text('\n'.join(evidence_lines), encoding='utf-8')
    write_json('fewshot_ids.json', {'exclude_from_independent_calibration': [e['question_id'] for e in examples],
               'row_indices': [e['row_index'] for e in examples], 'remaining_calibration_questions': len(gold) - len(examples),
               'reason': 'These traces and labels appear in the system prompt. Do not count them as independent test cases.'})
    write_json('validation.json', {'examples': 3, 'annotated_steps': len(validation), 'checks': validation,
               'all_desc_lengths_valid': True, 'evidence_anchors_in_chronological_order': True,
               'source_questions_and_responses_unmodified': True, 'non_example_prompt_text_unmodified': True,
               'full_prompt_characters': len(prompt), 'full_prompt_utf8_bytes': len(prompt.encode()),
               'token_count': None, 'token_count_note': 'Not estimated using an unrelated tokenizer; no tokenizer/model downloaded.',
               'input_sha256': {'gold': sha(GOLD.read_bytes()), 'taxonomy': sha(TAXONOMY.read_bytes()),
                                'template': sha((HERE / 'system_prompt.template.txt').read_bytes())},
               'system_prompt_sha256': sha((HERE / 'system_prompt.txt').read_bytes())})
    print(f'Written: {HERE / "system_prompt.txt"}')
    print(f'3 complete examples, {len(validation)} steps; {len(prompt):,} characters; {len(prompt.encode()):,} UTF-8 bytes.')


if __name__ == '__main__':
    main()
