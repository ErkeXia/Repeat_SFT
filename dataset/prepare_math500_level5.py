"""Export the complete Level 5 panel from the original VM's archived MATH500 rows."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipe.common import digest, file_hash, iter_jsonl, read_json, write_json, write_jsonl
from recipe.data import adapt_math
from recipe.paths import artifact_path

DEFAULT_DIR = 'artifacts/math500-level5-v1'
SOURCES = ('runs/random-lora-s42/data/overlap_references.jsonl', 'artifacts/data-s42/overlap_references.jsonl')
SUBJECTS = {'Intermediate Algebra': 36, 'Algebra': 30, 'Prealgebra': 19, 'Geometry': 13,
            'Number Theory': 12, 'Precalculus': 12, 'Counting & Probability': 12}
SIZE = sum(SUBJECTS.values())


def panel_identity(panel):
    if (len(panel) != SIZE or len({q['question_id'] for q in panel}) != SIZE
            or len({q['original_row_index'] for q in panel}) != SIZE):
        raise ValueError(f'Expected {SIZE} distinct MATH500 Level 5 questions')
    for q in panel:
        raw = q['original']
        if (raw.get('level') != 5 or not raw.get('answer') or not raw.get('problem')
                or q != adapt_math(raw, q['original_row_index'])):
            raise ValueError(f'Wrong MATH500 level, prompt, answer or identity: {q.get("sample_id")}')
    if Counter(q['original']['subject'] for q in panel) != SUBJECTS:
        raise ValueError('Unexpected MATH500 Level 5 subject counts')
    return {'questions': SIZE, 'level': 5, 'subjects': SUBJECTS, 'panel_sha256': digest(panel)}


def load_panel(folder):
    path = folder / 'math500.jsonl'
    if not path.is_file() or not (folder / 'manifest.json').is_file():
        raise FileNotFoundError(f'Missing panel in {folder}. Run dataset/prepare_math500_level5.py on the '
                                'original VM and copy the complete output directory to this machine.')
    manifest = read_json(folder / 'manifest.json')
    panel = list(iter_jsonl(path))
    if manifest['file_sha256'] != file_hash(path) or manifest['panel'] != panel_identity(panel):
        raise ValueError(f'Level 5 panel changed or transfer incomplete: {folder}')
    return panel


def export_panel(source, out):
    math = [q for q in iter_jsonl(source) if q.get('task') == 'math500']
    if (len(math) != 500 or len({q['question_id'] for q in math}) != 500
            or {q['original_row_index'] for q in math} != set(range(500))):
        raise ValueError('Need all 500 original MATH500 records. Use the initial overlap_references.jsonl, '
                         'not the 128-question panel or the reduced FPS overlap index.')
    panel = sorted((q for q in math if q['original']['level'] == 5), key=lambda q: q['original_row_index'])
    identity = panel_identity(panel)
    if out.exists():
        if load_panel(out) != panel:
            raise ValueError(f'Existing panel differs. Choose a new --out: {out}')
        return identity
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.level5-') as tmp:
        stage = Path(tmp) / 'panel'
        path = stage / 'math500.jsonl'
        write_jsonl(path, panel)
        write_json(stage / 'manifest.json', {'source': str(source), 'source_sha256': file_hash(source),
                                            'panel': identity, 'file_sha256': file_hash(path)})
        stage.rename(out)
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Original overlap_references.jsonl including all 500 MATH500 rows')
    parser.add_argument('--out', default=DEFAULT_DIR)
    args = parser.parse_args()
    candidates = [artifact_path(name) for name in ([args.source] if args.source else SOURCES)]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        parser.error('Missing archived references. Checked ' + ', '.join(map(str, candidates)))
    out = artifact_path(args.out)
    identity = export_panel(source, out)
    print(f'MATH500 Level 5: {SIZE} questions, panel_sha256={identity["panel_sha256"]}')
    print(f'Copy this directory to both inference machines: {out}')


if __name__ == '__main__':
    main()
