# 原 VM 迁移到 A100 和 5090

以下默认路径都相对于 **`/data/repeat_sft/`**，目标机器沿用相同路径。按实验脚本和此前的任务名整理。以原 VM 实际存在的文件和自定义 `--out` 为准。仓库通过 Git 同步，模型、数据和报告另行传输。

## 优先传输本次 Level 5 推理文件

在原 VM 的仓库根目录执行 `python3 -B dataset/prepare_math500_level5.py` 后再传。两台机器都要 `artifacts/math500-level5-v1/`，以及各自负责的模型。

| 目标 | 原 VM 的训练目录 |
| --- | --- |
| 5090 | `runs/structure-fps-320x30-s42/k16-m20/` |
| A100 | `runs/structure-fps-320x30-s42/k04-m80/` |
| A100 | `runs/structure-fps-320x30-s42/k08-m40/` |
| A100 | `runs/structure-fps-320x30-s42/k32-m10/` |

每个目录都保留 `run.json`、整个 `data/`、整个 `tokenizer/`，以及 `checkpoints/epoch-{030,001,003,005,007,009,013,019,025}/`。检查点中需保留 `complete.json`、LoRA 配置、权重与其他模型文件。仅推理可以跳过 `training_state.pt`。恢复训练时需要它。

两台机器都需能加载 `run.json` 固定版本的 `Qwen/Qwen3-4B-Base`。上次已在这台机器跑过且缓存仍在时可以复用。离线迁移可复制 `.cache/huggingface/hub/models--Qwen--Qwen3-4B-Base/` 整个模型目录，保留 `blobs/` 和 `snapshots/` 间的相对软链接。如果设置了 `HF_HUB_CACHE` 或自定义 `HF_HOME`，以实际缓存为准。不要传整个 `.cache/`、密钥、登录令牌或旧虚拟环境。

### 可选的 rsync 命令

目标机器预先准备好 `/data/repeat_sft/`，且接收用户有写权限。以下命令在原 VM 的 Bash 运行，先把目标用户名、主机名和端口改好。两台机器分别执行一次。已完成的同名文件会跳过，命令不会删除目标机器的文件。

```bash
(
  set -euo pipefail
  cd /data/repeat_sft
  TARGET='用户名@目标主机'
  PORT=22
  MACHINE=a100                 # 发给 5090 时改成 5090
  case "$MACHINE" in
    a100) groups=(k04-m80 k08-m40 k32-m10) ;;
    5090) groups=(k16-m20) ;;
    *) exit 2 ;;
  esac
  files=(artifacts/math500-level5-v1)
  for group in "${groups[@]}"; do
    run="runs/structure-fps-320x30-s42/$group"
    files+=("$run/run.json" "$run/data" "$run/tokenizer")
    for epoch in 030 001 003 005 007 009 013 019 025; do
      files+=("$run/checkpoints/epoch-$epoch")
    done
  done
  # 如需给目标机补 Base 缓存，取消下一行的注释
  # files+=(.cache/huggingface/hub/models--Qwen--Qwen3-4B-Base)
  for path in "${files[@]}"; do
    test -e "$path" || { echo "缺少 $path" >&2; exit 1; }
  done
  rsync -ahR --no-owner --no-group --ignore-existing --exclude=training_state.pt \
    --partial-dir=.rsync-partial --info=progress2 \
    -e "ssh -p $PORT -o ServerAliveInterval=30 -o ServerAliveCountMax=6" \
    -- "${files[@]}" "$TARGET:/data/repeat_sft/"
)
```

两边执行[评测说明中的预检](STRUCTURE_FPS_LEVEL5.md)。若已有文件哈希不符，先检查源和目标的文件版本。`--ignore-existing` 不会修复之前已经存在的损坏文件。可对同一组源路径执行 `rsync -acnRi` 校验差异，保留原来的 SSH 参数和推理时的 `--exclude=training_state.pt`，去掉 `--ignore-existing`。

## A100 长期保留的 5000 条数据和处理结果

优先保留以下目录。保留整个目录方便复用题号索引、矩阵行号、来源哈希、代码快照和完成标记。

| 相对路径 | 用途 |
| --- | --- |
| `artifacts/math-cot-pass4-selected5000-s42/` | 选中的 5000 道题、清理后的解答、答对次数分组、Base 的四次回答、判分与种子 |
| `runs/actions15-final-two-v1/` | 最终完整标注，`exports/valid_annotations.jsonl` 与 `exports/manifest.json` 用于恢复全量样本 |
| `artifacts/actions15-final5000/` | 只含题号和每步 step_id、action、desc 的精简标注 |
| `runs/actions15-sample-embeddings-v1/` | 结构向量、情境向量、原题与标注输入、题号到向量行号的索引 |
| `runs/actions15-structure-ward-t36-50-v1/` | Ward 树、t=36–50 的各个切分、簇标签和统计 |
| `artifacts/actions15-ward40-top32-core60-v1/` | t=40、前 32 簇的成员、质心、最近 60% 核心和筛选记录 |
| `runs/structure-fps-320x30-s42/` | 原四组完整训练。`bundle/` 包含 FPS 顺序、四个训练集、样本筛选记录、代码。四个模型子目录包含日志、全部 checkpoint、恢复点和评测 |
| `runs/structure-fps-endoftext-320x30-s42/` | 如果已生成，含 `bundle/pool/samples.jsonl` 以及复用原映射的 endoftext 对照数据 |
| `runs/random-lora-s42/run.json`、`runs/random-lora-s42/data/`、`runs/random-lora-s42/tokenizer/` | 重新构建训练集所需的原始模型版本、训练配置、模板、holdout 和评测排重记录 |
| `artifacts/transfer-s2026/` | 原 BBH 和 LiveCodeBench 面板，重新按现有 FPS 脚本选择训练数据时用来排重 |
| `artifacts/math500-level5-v1/` | 新导出的 134 题和校验清单 |

仅运行这次推理时，5090 无需这些训练源文件。A100 作长期存档时，建议把 `k16-m20` 也一起保存。原 VM 上没有 5090 生成的逐题记录，若要统一存档，需要再从 5090 复制 `runs/structure-fps-320x30-s42/postprocess/math500-level5-pass4-v1/5090/`。旧评测的 `postprocess/math500-pass4-v1/part-2/` 同理。

### 标注和修复历史

`runs/actions15-*/` 与 `artifacts/actions15-*/` 一起保存即可涵盖标准命名的所有批次和各轮修复，包括试跑和中间报告。主要的父任务和中间结果如下。

```text
runs/actions15-qwen37-selected5000-v2/
runs/actions15-qwen37-selected5000-recheck-v1/
artifacts/actions15-selected5000-allow-problem-v1/
runs/actions15-forbidden-two-pass-v1/
runs/actions15-invalid-reannotate-v1/
runs/actions15-invalid-routed-v1/
runs/actions15-final-two-v1/
```

更早的动作归类材料是 `artifacts/extracted_250/` 和 `runs/actions-250-qwen3-4b-ward-v1/`。若要按同一模型重新计算向量，可一并保留原 embedding 任务和 `.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/`。直接复用已有向量时无需加载 embedding 模型。

### 选出 5000 条之前的材料

需要重做清理、抽样、判分或追查原始似然度时，再按实际存在的目录备份下面这些。`selected5000` 已保留所选 5000 题的四次回答。几个 10000 题任务可能包含重复生成记录，转移前可先查看大小。

```text
artifacts/first-correct-v1/
artifacts/math-cot-pass4-10000-s42/
artifacts/math-cot-pass4-correct-1to3-v1/
runs/math-cot-base-pass4-10000-s42/
runs/math-cot-base-pass4-10000-s42-grader-v2/
runs/math-cot-base-pass4-10000-s42-timeouts-v1/
runs/math-cot-pass4-reference-likelihood-s42/
```

### 在原 VM 统计容量并按需复制到 A100

下方默认只列出实际存在的路径和合计容量，包含完整四组训练、5000 条选样之后的全部标准命名处理目录、标注历史和相关日志。它不包含上面的整套 10000 题历史，也不含模型缓存。检查清单后，如需传输，在同一终端设置 `TARGET` 和 `PORT` 再执行下一段。

```bash
cd /data/repeat_sft
all_paths=(
  artifacts/math500-level5-v1 artifacts/math-cot-pass4-selected5000-s42
  artifacts/actions15-* runs/actions15-*
  artifacts/extracted_250 runs/actions-250-qwen3-4b-ward-v1
  runs/structure-fps-320x30-s42 runs/structure-fps-endoftext-320x30-s42
  runs/random-lora-s42/run.json runs/random-lora-s42/data runs/random-lora-s42/tokenizer
  artifacts/transfer-s2026
  logs/*actions15* logs/*structure-fps* logs/*fps-math500*
)
archives=()
for path in "${all_paths[@]}"; do
  if [[ -e "$path" ]]; then archives+=("$path"); else echo "未找到 $path"; fi
done
if (( ${#archives[@]} )); then du -sch -- "${archives[@]}"; fi
```

```bash
TARGET='用户名@A100主机'
PORT=22
if [[ "$PWD" == /data/repeat_sft ]] && (( ${#archives[@]} )); then
  rsync -ahR --no-owner --no-group --ignore-existing \
    --partial-dir=.rsync-partial --info=progress2 \
    -e "ssh -p $PORT -o ServerAliveInterval=30 -o ServerAliveCountMax=6" \
    -- "${archives[@]}" "$TARGET:/data/repeat_sft/"
fi
```

大规模迁移会保留所有轮次的 `training_state.pt`，因此在先传推理文件后仍可补齐恢复状态。自定义过目录名时需在 `all_paths` 中补上实际路径。旧任务中的绝对路径保持原样，尽量让新机器也使用 `/data/repeat_sft`。跨机器使用已有训练数据和模型时，为新生成任务使用独立目录。原始任务和归档核对完毕前保留原 VM 数据。
