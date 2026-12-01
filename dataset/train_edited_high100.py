"""SERVER: edited high-likelihood 100, fresh Base LoRA, 16 epochs; resumable."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipe.adapters import validate_finetuning
from recipe.common import (append_jsonl, digest, file_hash, iter_jsonl, now, read_json,
                           recover_jsonl, snapshot_code, validate_prepared, write_json, write_jsonl)
from recipe.data import OverlapIndex
from recipe.encoding import encode_example, inspect_example
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline
from recipe.replay import validate_checkpoint
from dataset.likelihood_training import tree_hashes, verify_bundle
from dataset.stop_after_answer import OUTPUT, validate_bundle as validate_edits
from dataset.train_likelihood_extremes import check_run, command_for

SIZE = 100
EPOCHS = [*range(9), 16]
UPDATES = SIZE * 16
PROTOCOL = 'edited-high-100x16-lora-v1'
EXTRA_CODE = ('__init__.py', 'train_edited_high100.py', 'stop_after_answer.py',
              'train_likelihood_extremes.py', 'likelihood_training.py', 'likelihood_utils.py',
              'EDITED_HIGH100_TRAINING.md')


def training_config(original):
    """Keep the actual control experiment's seed and all training hyperparameters."""
    config = deepcopy(original)
    validate_finetuning(config['finetuning'])
    if (config['finetuning']['base_quantization'] != 'none'
            or config['epochs'] != 16 or config['expected_train_size'] != SIZE):
        raise ValueError('Expected the original BF16 LoRA high-100 experiment with 16 epochs')
    config['checkpoint_epochs'] = EPOCHS.copy()
    return config


def paired_rows(edited, original):
    if (len(edited) != SIZE or len(original) != SIZE
            or len({r['question_id'] for r in edited}) != SIZE):
        raise ValueError('Expected exactly 100 distinct original high questions and their edits')
    # Preserve order so the same seed shuffles the same questions at every epoch.
    for row, old in zip(edited, original):
        if (row['row_index'] != old['row_index']
                or row['curation']['historical_group'] != 'high'
                or row['curation']['original_sample_id'] != old['sample_id']
                or row['curation']['original_response_sha256'] != digest(old['response'].encode())):
            raise ValueError(f'Edited row {row["row_index"]} does not match the actual original high training list/order')
        for key in ('question', 'question_id', 'messages', 'answer', 'source'):
            if row[key] != old[key]:
                raise ValueError(f'Edited row {row["row_index"]} changed original {key}')
    return deepcopy(edited)


def prepare(out, request, check_stop=lambda: None):
    source, edits = Path(request['source_experiment']), Path(request['edited_data'])
    for path in (source, edits):
        if out.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(out.resolve()):
            raise ValueError('Use a separate output directory, not inside an input or its parent')
    allowed = {'pipeline.lock'}
    if (out / 'progress.json').exists():
        previous = read_json(out / 'progress.json')
        if previous.get('protocol') == PROTOCOL and previous.get('request') == request:
            allowed.add('progress.json')
    if any(p.name not in allowed and not p.name.startswith('.initializing-') for p in out.iterdir()):
        raise ValueError('Output is not an empty edited-high experiment; choose a new --out')
    parent = verify_bundle(source)
    if parent['protocol'] != 'likelihood-extremes-lora-100x16-v1':
        raise ValueError('--source-experiment must be the original high/low 100x16 experiment')
    metadata = check_run(source, 'high', parent)
    semantics = metadata['semantics']
    if (semantics.get('batch_size') != 1 or semantics.get('gradient_accumulation_steps') != 1
            or semantics.get('dtype') != 'bfloat16' or semantics.get('full_parameter') is not False):
        raise ValueError('Original high run must use BF16 LoRA, batch 1, one update per question')
    data = source / 'bundle/prepared/high'
    original = validate_prepared(data)
    model = original['model']
    if (original['arguments']['max_length'] != 10240 or model != parent['model']
            or model['id'] != 'Qwen/Qwen3-4B-Base' or not re.fullmatch(r'[0-9a-f]{40}', model['revision'])):
        raise ValueError('Expected pinned Qwen Base and original 10,240-token context limit')
    config = training_config(metadata['config'])
    print('Checking edited texts against the actual original high-100 training list...', flush=True)
    validate_edits(edits)  # Hash/structure/provenance checks; no dataset or model download.
    edit_manifest_sha = file_hash(edits / 'manifest.json')
    rows = paired_rows(list(iter_jsonl(edits / 'high/train.jsonl')), list(iter_jsonl(data / 'train.jsonl')))
    references = [r for name in ('holdout.jsonl', 'panel.jsonl', 'overlap_references.jsonl')
                  for r in iter_jsonl(data / name)]
    overlap = OverlapIndex(references)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(data / 'tokenizer', local_files_only=True)
    inspections = []
    for row in rows:
        check_stop()
        if overlap.match(row):
            raise ValueError(f'Train/holdout/evaluation overlap: {row["sample_id"]}')
        encoded = encode_example(tokenizer, row, 10240)
        if encoded is None:
            raise ValueError(f'Edited row {row["row_index"]} exceeds 10,240 tokens; no truncation or replacement permitted')
        # Old response scores/lengths describe a different text, never reuse them.
        row.pop('initial_likelihood', None)
        row.update(n_tokens=len(encoded['input_ids']), n_supervised=encoded['supervised_tokens'])
        inspections.append(inspect_example(tokenizer, row, encoded))
    stage = out / ('.initializing-' + uuid.uuid4().hex)
    prepared = stage / 'prepared/train'
    prepared.mkdir(parents=True)
    for name in ('holdout.jsonl', 'panel.jsonl', 'overlap_references.jsonl', 'chat_template.jinja'):
        shutil.copy2(data / name, prepared / name)
        if file_hash(prepared / name) != original['files'][name]:
            raise ValueError(f'Source changed during copying: {name}')
    shutil.copytree(data / 'tokenizer', prepared / 'tokenizer')
    if {'tokenizer/' + k: v for k, v in tree_hashes(prepared / 'tokenizer').items()} != {
            k: v for k, v in original['files'].items() if k.startswith('tokenizer/')}:
        raise ValueError('Source tokenizer changed during copying')
    write_jsonl(prepared / 'train.jsonl', rows)
    write_jsonl(prepared / 'inspection.jsonl', inspections)
    shutil.copy2(data / 'train.jsonl', stage / 'original_high_train.jsonl')
    shutil.copy2(edits / 'manifest.json', stage / 'edited_manifest.json')
    shutil.copy2(edits / 'review_decisions.json', stage / 'review_decisions.json')
    write_jsonl(stage / 'edit_audit.jsonl', [r for r in iter_jsonl(edits / 'edits.jsonl') if r['group'] == 'high'])
    write_json(stage / 'source_plan.json', parent)
    write_json(stage / 'source_run.json', metadata)
    write_json(stage / 'config.json', config)
    selection = {'historical_group': 'high', 'size': SIZE, 'parent_identity': parent['identity'],
                 'edited_manifest_sha256': edit_manifest_sha,
                 'mean_total_tokens': sum(r['n_tokens'] for r in rows) / SIZE,
                 'mean_supervised_tokens': sum(r['n_supervised'] for r in rows) / SIZE,
                 'max_total_tokens': max(r['n_tokens'] for r in rows),
                 'selected': [{k: r[k] for k in ('sample_id', 'question_id', 'row_index', 'n_tokens', 'n_supervised', 'curation')}
                              for r in rows]}
    write_json(stage / 'selection.json', selection)
    write_json(prepared / 'manifest.json', {'format_version': 1,
               'arguments': {**original['arguments'], 'train_size': SIZE}, 'model': model,
               'sources': original.get('sources', {}), 'parent_manifest_sha256': file_hash(data / 'manifest.json'),
               'selection': selection, 'stats': {'train': SIZE}, 'files': tree_hashes(prepared)})
    snapshot_code(stage / 'code')
    (stage / 'code/dataset').mkdir()
    for name in EXTRA_CODE:
        shutil.copy2(ROOT / 'dataset' / name, stage / 'code/dataset' / name)
    plan = {'protocol': PROTOCOL, 'created_at': now(), 'request': request, 'model': model,
            'config': config, 'max_length': 10240, 'updates_per_group': UPDATES, 'selection': selection,
            'initialization': 'fresh pinned Base and newly initialized LoRA; no prior adapter',
            'files': tree_hashes(stage)}
    plan['identity'] = digest(plan)
    write_json(stage / 'plan.json', plan)
    # Detect input changes before publishing; resume subsequently uses only the frozen bundle.
    if verify_bundle(source)['identity'] != parent['identity']:
        raise ValueError('Source experiment changed during preparation')
    if check_run(source, 'high', parent) != metadata:
        raise ValueError('Source run metadata changed during preparation')
    validate_edits(edits)
    if (file_hash(edits / 'manifest.json') != edit_manifest_sha
            or file_hash(stage / 'original_high_train.jsonl') != original['files']['train.jsonl']):
        raise ValueError('Source texts changed during preparation')
    check_stop()
    stage.rename(out / 'bundle')
    return verify_bundle(out)


def training_complete(out, plan):
    run = out / 'train'
    if not (run / 'run.json').exists():
        return False
    metadata = check_run(out, 'train', plan)
    if not (run / 'checkpoints/epoch-016/complete.json').exists():
        return False
    for epoch in EPOCHS:
        validate_checkpoint(run / 'checkpoints' / f'epoch-{epoch:03d}', metadata, epoch * SIZE)
    return True


def execute(out, plan, pipeline, stop_after=None):
    recover_jsonl(out / 'commands.jsonl')
    pipeline.check_stop()
    if not training_complete(out, plan):
        command = command_for(out, 'train', plan)
        if stop_after is not None:
            command += ['--stop-after', str(stop_after)]
        append_jsonl(out / 'commands.jsonl', {'timestamp': now(), 'job_identity': plan['identity'],
                     'group': 'train', 'command': list(map(str, command))})
        write_json(out / 'progress.json', {'status': 'running', 'job_identity': plan['identity'], 'total_steps': UPDATES})
        pipeline.invoke(command, out / 'bundle/code')
        if not training_complete(out, plan):
            write_json(out / 'progress.json', {'status': 'paused', 'job_identity': plan['identity']})
            print('Paused; repeat the same command without --stop-after to resume', flush=True)
            return False
    result = {'job_identity': plan['identity'], 'updates': UPDATES, 'epochs': EPOCHS,
              'checkpoint_markers': {str(e): file_hash(out / 'train/checkpoints' / f'epoch-{e:03d}' / 'complete.json') for e in EPOCHS}}
    if (out / 'complete.json').exists() and read_json(out / 'complete.json') != result:
        raise ValueError('Previously completed checkpoint markers changed')
    write_json(out / 'complete.json', result)
    write_json(out / 'progress.json', {'status': 'complete', 'job_identity': plan['identity'], 'total_steps': UPDATES})
    print(f'Complete: {out / "train"}; checkpoints={EPOCHS}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-experiment', default='runs/likelihood-100x16-s42')
    parser.add_argument('--edited-data', default=str(OUTPUT), help='Edited 100x2 bundle in the repository; only high is trained')
    parser.add_argument('--out', default='runs/edited-high-100x16-s42')
    parser.add_argument('--prepare-only', action='store_true', help='Freeze/inspect the 100 answers with the saved tokenizer, no weights loaded')
    parser.add_argument('--stop-after', type=int, help='Pause at absolute update 1..1600; omit on resume')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stop_after is not None and not 1 <= args.stop_after <= UPDATES:
        parser.error('--stop-after must be between 1 and 1600')
    if os.name != 'posix':
        raise RuntimeError('Run this training experiment on the Linux VM')
    configure_runtime()
    out = Path(args.worker).resolve() if args.worker else artifact_path(args.out)
    with Pipeline(out, inherited=bool(args.worker)) as pipeline:
        try:
            if args.worker:
                execute(out, verify_bundle(out), pipeline, args.stop_after)
                return
            request = {'source_experiment': str(artifact_path(args.source_experiment)),
                       'edited_data': str(Path(args.edited_data).expanduser().resolve())}
            if (out / 'bundle').exists():
                plan = verify_bundle(out)
                if plan['protocol'] != PROTOCOL or plan['request'] != request:
                    raise ValueError('Different experiment/inputs; use the original command or a new --out')
            else:
                plan = prepare(out, request, pipeline.check_stop)
            cfg = plan['config']
            print(f'Edited high: 100 x 16 = {UPDATES} updates; checkpoints={EPOCHS}\n'
                  f'Fresh Base LoRA; seed={cfg["seed"]}; lr={cfg["learning_rate"]}; warmup={cfg["warmup_steps"]}\n'
                  f'Inspection: {out / "bundle/prepared/train/inspection.jsonl"}\nRun: {out / "train"}', flush=True)
            pipeline.check_stop()
            if args.prepare_only:
                return
            code = out / 'bundle/code'
            command = [sys.executable, '-B', '-u', code / 'dataset/train_edited_high100.py', '--worker', out]
            if args.stop_after is not None:
                command += ['--stop-after', str(args.stop_after)]
            pipeline.invoke(command, code)
        except BaseException as exc:
            if not (out / 'complete.json').exists():
                write_json(out / 'progress.json', {'status': 'paused' if isinstance(exc, (SystemExit, KeyboardInterrupt)) else 'failed',
                           'error': str(exc), 'timestamp': now(), 'protocol': PROTOCOL,
                           'request': locals().get('request')})
            raise


if __name__ == '__main__':
    main()
