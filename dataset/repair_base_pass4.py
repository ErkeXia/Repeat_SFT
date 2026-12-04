"""Fork a stopped pass@4 job: preserve old evidence, regrade, then resume generation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.base_pass4 import batch_name, batch_panel, generation_identity, trials
from dataset.evaluate_base_pass4 import EXTRA_CODE, verify_runtime, verify_setup
from dataset.math_text_grading import VERSION
from recipe.common import file_hash, now, read_json, write_json
from recipe.paths import artifact_path, configure_runtime
from recipe.pipeline import Pipeline
from recipe.storage import GIB, require_free_space
from recipe.vllm_generation import completed_rows


def tree_hashes(folder):
    return {p.relative_to(folder).as_posix(): file_hash(p) for p in folder.rglob('*') if p.is_file()}


def finish_install(out):
    """Recover even if interrupted between directory renames; never delete old data."""
    pending = read_json(out / 'migration_pending.json')
    stage = (out / pending['stage']).resolve()
    if stage.parent != out.resolve() or not stage.name.startswith('.repair-partial-'):
        raise ValueError('Invalid migration stage path')
    for name in ('setup', 'runtime', 'batches', 'provenance'):
        source, target = stage / name, out / name
        if source.exists():
            if target.exists():
                raise ValueError(f'Migration target already exists: {target}')
            source.rename(target)
        elif not target.exists():
            raise ValueError(f'Missing migration directory: {name}')
    for name, sha in pending['files'].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or file_hash(path) != sha:
            raise ValueError(f'Migrated file changed: {name}')
    write_json(out / 'migration.json', pending['migration'])
    (out / 'migration_pending.json').unlink()


def migrate(source, out, check_stop=lambda: None):
    """Caller holds both source and destination locks. Source files are read-only."""
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Use a separate sibling output directory, not the old run or its parent/child')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'migration.json').exists():
        migration = read_json(out / 'migration.json')
        if migration['source_run'] != str(source) or migration['grader_version'] != VERSION:
            raise ValueError('Migration source/version changed')
        if file_hash(out / 'setup/plan.json') != migration['new_plan_sha256']:
            raise ValueError('Migrated plan changed')
        return verify_setup(out)
    if (out / 'migration_pending.json').exists():
        if read_json(out / 'migration_pending.json')['migration']['source_run'] != str(source):
            raise ValueError('Pending migration belongs to another source')
        finish_install(out)
        return verify_setup(out)
    if any(p.name != 'pipeline.lock' and not p.name.startswith('.repair-partial-') for p in out.iterdir()):
        raise ValueError('Output is not a fresh repair directory')
    plan = verify_setup(source)
    verify_runtime(source)
    old_runtime = read_json(source / 'runtime/identity.json')
    if (old_runtime['plan_sha256'] != file_hash(source / 'setup/plan.json')
            or old_runtime['code_sha256'] != plan['code_sha256']
            or old_runtime['model'] != plan['model'] or old_runtime['base_only'] is not True
            or old_runtime['options']['enable_lora'] is not False):
        raise ValueError('Source runtime does not belong to the verified Base run')
    # Keep ALL original core generation code. Check interfaces used by the new
    # dataset controller, rather than silently migrating to a different sampler.
    for name in ('recipe/vllm_generation.py', 'recipe/evaluation.py', 'recipe/common.py',
                 'recipe/pipeline.py', 'recipe/grading.py', 'recipe/resume.py', 'generate.py', 'generate_vllm.py'):
        if file_hash(source / 'setup/code' / name) != file_hash(ROOT / name):
            raise ValueError(f'Generation/shared code differs; explicit migration review required: {name}')
    stage = out / ('.repair-partial-' + uuid.uuid4().hex)
    stage.mkdir()
    shutil.copytree(source / 'setup', stage / 'setup')
    shutil.copytree(source / 'runtime', stage / 'runtime')
    (stage / 'batches').mkdir()
    provenance = stage / 'provenance'
    provenance.mkdir()
    shutil.copy2(source / 'setup/plan.json', provenance / 'source_plan.json')
    shutil.copy2(source / 'runtime/identity.json', provenance / 'source_runtime_identity.json')
    shutil.copy2(source / 'runtime/complete.json', provenance / 'source_runtime_complete.json')
    for name in EXTRA_CODE:
        target = stage / 'setup/code/dataset' / name
        shutil.copy2(ROOT / 'dataset' / name, target)
    new_plan = deepcopy(plan)
    new_plan.update(created_at=now(), grading_version=VERSION,
                    migration={'source_run': str(source), 'source_plan_sha256': file_hash(source / 'setup/plan.json'),
                               'policy': 'copy saved generation bytes; discard no source data; regrade every saved attempt',
                               'generation_core_sha256': plan['code_sha256']})
    new_plan['files'] = {p.relative_to(stage / 'setup').as_posix(): file_hash(p)
                         for p in (stage / 'setup').rglob('*') if p.is_file()
                         and p not in (stage / 'setup/plan.json', stage / 'setup/complete.json')}
    write_json(stage / 'setup/plan.json', new_plan)
    write_json(stage / 'setup/complete.json', {'plan_sha256': file_hash(stage / 'setup/plan.json')})
    runtime = {**old_runtime, 'plan_sha256': file_hash(stage / 'setup/plan.json')}
    write_json(stage / 'runtime/identity.json', runtime)
    runtime_marker = read_json(source / 'runtime/complete.json')
    runtime_marker['identity_sha256'] = file_hash(stage / 'runtime/identity.json')
    write_json(stage / 'runtime/complete.json', runtime_marker)
    imported = []
    for number in range(1, plan['batches'] + 1):
        check_stop()
        name = batch_name(number)
        origin = source / 'batches' / name / 'generation'
        if not origin.exists():
            continue
        panel = batch_panel(source, number)
        expected_identity = {**generation_identity(source, number, plan, panel), 'code_sha256': plan['code_sha256']}
        if read_json(origin / 'identity.json') != expected_identity:
            raise ValueError(f'Source generation identity changed: {name}')
        target = stage / 'batches' / name / 'generation'
        shutil.copytree(origin, target)
        original_files = tree_hashes(origin)
        shutil.copy2(origin / 'identity.json', provenance / (name + '.generation-identity.json'))
        prompts = read_json(source / 'runtime/prompts' / (name + '.json'))
        expanded = trials(panel)
        done = completed_rows(target, expanded, {q['sample_id']: prompts[q['original_sample_id']] for q in expanded},
                              0, plan['generation'], old_runtime['eos_id'], old_runtime['end_id'])
        # Only a torn trailing write is repairable, and only in the COPY. Its
        # original bytes remain in source and in the .torn-* copy for inspection.
        write_json(target / 'identity.json', {**generation_identity(stage, number, new_plan, panel),
                                             'code_sha256': plan['code_sha256']})
        response_file = target / 'responses.jsonl'
        imported.append({'batch': number, 'attempts': len(done), 'source_files': original_files,
                         'copied_response_sha256': file_hash(response_file) if response_file.exists() else None})
        print(f'IMPORT {name}: {len(done)} saved answers; old grades retained only in source run', flush=True)
    verify_setup(stage)
    verify_runtime(stage)
    migration = {'source_run': str(source), 'created_at': now(), 'grader_version': VERSION,
                 'source_plan_sha256': file_hash(source / 'setup/plan.json'),
                 'new_plan_sha256': file_hash(stage / 'setup/plan.json'), 'imported': imported,
                 'imported_attempts': sum(x['attempts'] for x in imported),
                 'generation_policy': 'original core code, model, tokenizer, prompts, seeds and sampling settings retained; no answers regenerated during import'}
    write_json(out / 'migration_pending.json', {'stage': stage.name, 'migration': migration, 'files': tree_hashes(stage)})
    finish_install(out)
    return verify_setup(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', default='runs/math-cot-base-pass4-10000-s42')
    p.add_argument('--out', default='runs/math-cot-base-pass4-10000-s42-grader-v2')
    p.add_argument('--stage', choices=['all', 'grade', 'report'], default='all')
    p.add_argument('--prepare-only', action='store_true', help='Copy and verify only; no model/GPU loading')
    args = p.parse_args()
    configure_runtime()
    source, out = artifact_path(args.source_run), artifact_path(args.out)
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source == out or out.is_relative_to(source) or source.is_relative_to(out):
        p.error('Use a separate sibling output directory')
    with Pipeline(out) as pipeline:
        if not (out / 'migration.json').exists():
            # Refuse import while the old task is running. The source lock is
            # released after the immutable copy is committed.
            with Pipeline(source) as old_pipeline:
                require_free_space(out, 20 * GIB)
                def check_stop():
                    pipeline.check_stop()
                    old_pipeline.check_stop()
                plan = migrate(source, out, check_stop)
                check_stop()
        else:
            plan = migrate(source, out, pipeline.check_stop)
        if args.prepare_only:
            return
        import importlib.metadata
        if importlib.metadata.version('math-verify') != '0.8.0':
            raise RuntimeError('Use pinned math-verify==0.8.0')
        code = out / 'setup/code'
        pipeline.invoke([sys.executable, '-B', '-u', code / 'dataset/evaluate_base_pass4.py',
                         '--worker', out, '--stage', args.stage,
                         *(['--allow-partial'] if args.stage == 'grade' else [])], code)


if __name__ == '__main__':
    main()
