"""Read-only inventory of the four 320 x 30 FPS LoRA runs. No GPU or model loading."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.structure_fps_report import EPOCHS as MATH_EPOCHS
from recipe.adapters import adapter_spec
from recipe.common import digest, file_hash, read_json
from recipe.paths import artifact_path
from recipe.replay import IDENTITY_KEYS

EXPERIMENT = 'runs/structure-fps-320x30-s42'
# Keep the original training schedule even on machines with only evaluation files.
GROUPS = ('k04-m80', 'k08-m40', 'k16-m20', 'k32-m10')
EPOCHS = (*range(11), *range(13, 30, 3), 30)
READ_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError)


def run_metadata(run):
    meta = read_json(run / 'run.json')
    if digest({k: meta[k] for k in IDENTITY_KEYS}) != meta['config_sha256']:
        raise ValueError('run.json 配置指纹不符')
    cfg = meta['config']
    if (cfg['expected_train_size'] != 320 or cfg['epochs'] != 30
            or set(cfg['checkpoint_epochs']) != set(EPOCHS)
            or meta['model']['id'] != 'Qwen/Qwen3-4B-Base'):
        raise ValueError('run.json 与原四组 320 × 30 训练计划不符')
    return meta


def check_adapter(path, epoch, meta, markers):
    marker = read_json(path / 'complete.json')
    if marker['step'] != epoch * 320:
        raise ValueError(f'更新步数应为 {epoch * 320}，实际为 {marker["step"]}')
    if marker['config_sha256'] != meta['config_sha256']:
        raise ValueError('checkpoint 与 run.json 的训练指纹不符')
    if markers is not None and file_hash(path / 'complete.json') != markers[f'{path.parents[1].name}/{epoch}']:
        raise ValueError('与实验根目录 complete.json 的记录不符')
    adapter_spec(path, finetuning=meta['config']['finetuning'], base_model=meta['model'])
    return marker


def state_issue(path, marker):
    """Read only the torch.save ZIP directory. Never unpickle training state."""
    state = path / 'training_state.pt'
    try:
        if not state.is_file():
            return '缺少 training_state.pt'
        if not marker.get('has_training_state'):
            return 'complete.json 未声明训练状态'
        with zipfile.ZipFile(state) as archive:
            if not any(Path(i.filename).name == 'data.pkl' and i.file_size for i in archive.infolist()):
                return 'training_state.pt 缺少 data.pkl'
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return f'training_state.pt 无法读取 ({exc})'
    return None


def inspect_group(run, markers):
    cells, issues = {}, {}
    meta = None
    if run.is_dir():
        try:
            meta = run_metadata(run)
        except READ_ERRORS as exc:
            issues[f'无法核对 run.json ({exc})'] = []
    else:
        issues['整个模型目录缺失'] = []
    for epoch in EPOCHS:
        path = run / 'checkpoints' / f'epoch-{epoch:03d}'
        try:
            if not path.is_dir():
                cells[epoch] = '-'
                if run.is_dir():
                    issues.setdefault('缺少 checkpoint 目录', []).append(epoch)
                continue
            if meta is None:
                cells[epoch] = '?'
                continue
            marker = check_adapter(path, epoch, meta, markers)
        except READ_ERRORS as exc:
            cells[epoch] = '!'
            issues.setdefault(f'校验失败 ({exc})', []).append(epoch)
            continue
        issue = state_issue(path, marker)
        cells[epoch] = 'W' if issue else 'S'
        if issue:
            issues.setdefault(issue, []).append(epoch)
    return cells, issues


def inventory(experiment):
    if not experiment.is_dir():
        raise FileNotFoundError(f'找不到实验目录，请检查 --experiment 路径：{experiment}')
    markers = None
    if (experiment / 'complete.json').exists():
        markers = read_json(experiment / 'complete.json')['checkpoint_markers']
    print(f'检查目录 {experiment}')
    print('S = LoRA 校验通过且有训练状态包   W = 仅 LoRA 通过   - = 缺目录   ! = 校验失败   ? = 无法核对')
    print('Group    ' + ''.join(f' {e:02d}' for e in EPOCHS) + '   LoRA  +State  MATH500', flush=True)
    details = []
    adapters = states = 0
    for group in GROUPS:
        cells, issues = inspect_group(experiment / group, markers)
        good = {e for e, cell in cells.items() if cell in ('W', 'S')}
        with_state = sum(cell == 'S' for cell in cells.values())
        math = len(good.intersection(MATH_EPOCHS))
        adapters += len(good)
        states += with_state
        print(f'{group:<9}' + ''.join(f'{cells[e]:>3}' for e in EPOCHS)
              + f'  {len(good):2}/{len(EPOCHS)}   {with_state:2}/{len(EPOCHS)}     {math}/{len(MATH_EPOCHS)}', flush=True)
        for message, epochs in issues.items():
            suffix = '，epoch ' + ', '.join(map(str, epochs)) if epochs else ''
            details.append(f'{group}  {message}{suffix}')
    for line in details:
        print(line)
    total = len(GROUPS) * len(EPOCHS)
    print(f'LoRA={adapters}/{total}  LoRA+State={states}/{total}')
    return adapters == total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default=EXPERIMENT, help='Absolute path or relative to REPEAT_SFT_ROOT')
    args = parser.parse_args()
    try:
        complete = inventory(artifact_path(args.experiment))
    except (*READ_ERRORS, RuntimeError) as exc:
        parser.error(str(exc))
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
