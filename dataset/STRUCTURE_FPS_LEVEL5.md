# 四组 FPS 模型评测全部 MATH500 Level 5

## A100 单机补测 10 个节点

使用原来的 134 道 Level 5 题、相同提示词和采样参数。每道题重新采样四次，即使已经答对也会保留全部四次。主种子从原来的 `314159` 改为 `314160`。预检会确认本轮 536 个逐题尝试种子各不相同，且与上次的 536 个种子没有交集。所有节点共用本轮种子，方便配对比较。只读取原训练目录和题单，不依赖旧的回答文件。

| 模型 | Epoch | 回答数 |
| --- | --- | ---: |
| k04-m80 | 5、13 | 1,072 |
| k08-m40 | 5、13 | 1,072 |
| k16-m20 | 5、13、30 | 1,608 |
| k32-m10 | 5、13、30 | 1,608 |

任务按上次平均生成长度从短到长排，优先产出预计较快的节点。顺序为 K32 E30 → K32 E5 → K16 E30 → K8 E5 → K16 E5 → K8 E13 → K32 E13 → K4 E13 → K16 E13 → K4 E5。实际总耗时取决于本次生成长度和机器吞吐量。单个 vLLM 进程复用一次加载的 Base，依次切换 LoRA，沿用 A100 的 16 并发和 94% 显存预算。在生成下一节点时，CPU 同时判分并发布上一节点的报告。

在已配置的 A100 上运行。沿用原来存放数据、环境和模型缓存的根目录。

```bash
cd /workspace/Repeat_SFT
export REPEAT_SFT_ROOT=/workspace/data/repeat_sft
bash dataset/run_structure_fps_math500.sh --level5 a100-extra --prepare-only
```

确认预检显示 `seed=314160`、`5360 attempts`、`concurrency=16`，在同一终端启动。

```bash
mkdir -p "$REPEAT_SFT_ROOT/logs"
nohup bash dataset/run_structure_fps_math500.sh --level5 a100-extra \
  >> "$REPEAT_SFT_ROOT/logs/fps-level5-a100-extra-v1.log" 2>&1 < /dev/null &
echo "A100 PID=$!"
tail -n 30 -f "$REPEAT_SFT_ROOT/logs/fps-level5-a100-extra-v1.log"
```

每完成一个节点的判分，更新 `$REPEAT_SFT_ROOT/runs/structure-fps-320x30-s42/postprocess/math500-level5-pass4-extra-v1/a100-extra/report/report.html`。同目录的 `summary.json`、`accuracy.csv`、`by_subject.csv` 只统计本轮，未安排的 K4、K8 E30 不计入分母。逐节点的原始回答、token、停止原因、逐次判分和报告保存在相邻的 `<组名>/epoch-XXX/` 下。看到 `REPORT part=a100-extra 10/10 nodes` 即已完成，无需两机合并。

中断后重复相同启动命令，复用本轮已保存的回答和判分。仅需重建已完成节点的报告时使用 `--level5 a100-extra --report-only`。如需另一次独立采样，预检和启动都追加新的 `--seed` 和 `--job-name`。预检只核对原始种子和本次种子，另开任务时自行避免重复使用其他补测的种子。

## 原始两机评测

原 VM 导出一次题单。A100 和 5090 分别运行，之后用两个 `summary.json` 合并。用原来训练好的 `runs/structure-fps-320x30-s42`，无需重训。原 128 题任务的启动方式和结果目录见[旧面板说明](STRUCTURE_FPS_MATH500.md)。

| 机器 | 参数 | 顺序 | 节点数 | 生成次数 | 并发 | vLLM 显存预算 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5090 | `--level5 5090` | 只跑 `k16-m20` | 9 | 4,824 | 8 | 85% |
| A100 | `--level5 a100` | `k04-m80` → `k08-m40` → `k32-m10` | 27 | 14,472 | 16 | 94% |

每个模型依次评测 **30 → 1 → 3 → 5 → 7 → 9 → 13 → 19 → 25**。每个节点完成 134 × 4 = 536 次生成、判分和报告后再进入下一节点。两台机器共 36 个节点，19,296 条回答。每个节点都会重新生成全部 134 题，包括旧面板中已出现过的题目。

沿用训练时保存的同一版本 `Qwen/Qwen3-4B-Base` 和 BF16 LoRA，每台机器用 vLLM 加载一次 Base，逐个切换 adapter。沿用原题加逐步推理和 boxed 提示、原聊天模板、temperature 0.6、top-p 0.95、top-k 20、最多生成 8192 token。遇 `<|im_end|>` 或 Base EOS 停止。每题固定四个尝试种子，由 314159、题目 ID 和尝试序号确定，在四个模型和九个 epoch 间配对。

## 1. 原 VM 导出一次

三台机器先同步同一版仓库。下列命令从仓库根目录运行。导出只需要 Python 标准库。

```bash
export REPEAT_SFT_ROOT=/data/repeat_sft
python3 -B dataset/prepare_math500_level5.py
```

程序先找 `runs/random-lora-s42/data/overlap_references.jsonl`，文件不存在时找 `artifacts/data-s42/overlap_references.jsonl`。可用 `--source` 指定其他完整存档。FPS 各模型的 `data/panel.jsonl` 只有原 128 道数学题，`data/overlap_references.jsonl` 只留了排重字段，两者都不能代替完整存档。

从完整 500 题按原行号导出全部 134 道 Level 5，核验题号、题型数量、提示词和答案。将以下整个目录按相同路径放到两台机器。重复执行只复核已有题单，不覆盖不同版本。

```text
/data/repeat_sft/artifacts/math500-level5-v1/
  math500.jsonl
  manifest.json
```

权重、基座缓存、可续传命令和 5000 题的处理目录见[迁移清单](FPS_A100_MIGRATION.md)。如果这两台机器保留了上次的推理环境和文件，5090 已有 k16，A100 已有 k32，只需补缺少的模型和新题单。

## 2. 两台机器分别检查

使用之前的 [vLLM 环境](../VLLM_EVALUATION.md)。默认 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`。若路径不同，设 `VLLM_PYTHON_BIN`。在 Vast.ai 上如果 `/data` 是普通目录且当前 shell 没有 `VAST_CONTAINERLABEL`，先执行 `export REPEAT_SFT_VAST=1`。在其他平台检查数据盘是否已挂载。

**5090** 上执行

```bash
export REPEAT_SFT_ROOT=/data/repeat_sft
bash dataset/run_structure_fps_math500.sh --level5 5090 --prepare-only
```

**A100** 上执行

```bash
export REPEAT_SFT_ROOT=/data/repeat_sft
bash dataset/run_structure_fps_math500.sh --level5 a100 --prepare-only
```

核对两边 `panel_sha256` 相同，5090 输出 `4824 attempts`，A100 输出 `14472 attempts`。预检校验本机负责的权重、训练数据、排重、题单和配置，冻结代码与输入。预检不分配 GPU，也不会加载或下载 Base。正式推理时需要本机有固定版本的 Base 或能访问该版本。

如 A100 要降低并发或显存预算，在第一次预检时增加 `--concurrency 12 --gpu-memory-utilization 0.90`。已有任务更换参数需另设 `--job-name`，新任务会从头评测。自定义任务名在预检、启动和恢复时保持一致。

## 3. 启动与恢复

**5090** 上执行

```bash
mkdir -p /data/repeat_sft/logs
LOG=/data/repeat_sft/logs/fps-level5-5090.log
nohup bash dataset/run_structure_fps_math500.sh --level5 5090 \
  >> "$LOG" 2>&1 < /dev/null &
echo "5090 PID=$!"
tail -n 20 -f "$LOG"
```

**A100** 上执行

```bash
mkdir -p /data/repeat_sft/logs
LOG=/data/repeat_sft/logs/fps-level5-a100.log
nohup bash dataset/run_structure_fps_math500.sh --level5 a100 \
  >> "$LOG" 2>&1 < /dev/null &
echo "A100 PID=$!"
tail -n 20 -f "$LOG"
```

`Ctrl+C` 只退出上面的 `tail`。暂停推理时对打印的启动器 PID 执行 `kill -TERM 实际PID`。等退出后在同一台机器运行相同启动命令。每条生成、判分分别落盘，只重做尚未落盘的请求。重复启动同一任务会被锁阻止。生成记录发生变化时会停止并报错。两台机器各自结束后自动停止。

## 4. 看结果和合并

默认目录为 `/data/repeat_sft/runs/structure-fps-320x30-s42/postprocess/math500-level5-pass4-v1/`。下方以 A100 为例，5090 对应的子目录名是 `5090`。

```text
a100/
  progress.json                             当前节点与阶段
  suite/math500.jsonl                       134 道原始评测题与答案
  report/report.html                        已完成节点的总览
  report/accuracy.csv                       每个节点的完整指标
  report/by_subject.csv                     七种题型各自的 Pass@1 和 Pass@4
  report/summary.json                       合并用的汇总
  k04-m80/epoch-030/
    generation/responses.jsonl              原始回答、token ID、种子、停止原因
    grades/graded.jsonl                      抽取答案与逐次判分
    report/report.html                       可展开查看四次回答
    report/samples.jsonl                     每道题的四次回答与判分
    report/by_subject.csv                    当前节点的分题型统计
```

每完成一个节点就会更新本机报告。只重建已判完的报告可在任务停止后运行 `bash dataset/run_structure_fps_math500.sh --level5 a100 --report-only`，5090 将参数换成 `5090`。Pass@4 为四次中至少正确一次的题目比例。Pass@1 为所有尝试的正确率，报告也单列首次正确率。

等 A100 完成 27/27、5090 完成 9/9 后，将两台机器对应的 `report/summary.json` 复制到同一台机器，分别重命名为 `level5-a100.json`、`level5-5090.json`。从仓库根目录执行，`--out` 选一个尚未使用的目录。

```bash
python3 -B dataset/structure_fps_report.py \
  --merge level5-a100.json level5-5090.json \
  --out combined-math500-level5-v1
```

合并会核对题单、提示词 token、Base、训练配置、生成参数、结束符和数学判分版本，允许两边的并发与显存预算不同。查看 `combined-math500-level5-v1/report.html`、`accuracy.csv`、`by_subject.csv` 和 `summary.json`。完整合并报告包含 36 个节点、252 行分题型指标。合并仅用两份汇总，原始回答仍在各自机器上。释放机器前若要保留原始回答，请备份整个 `a100/` 和 `5090/` 任务目录。
