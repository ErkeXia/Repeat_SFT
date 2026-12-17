# 结构 FPS 四组模型的 MATH500 Pass@4 评测

本页使用原来的 128 道题。评测全部 134 道 Level 5 请使用 [A100 和 5090 两台机器的独立任务](STRUCTURE_FPS_LEVEL5.md)。

两台 Linux GPU 机器可以各自运行一部分。每部分按顺序测完第一个配置的全部九个 checkpoint，再切换到第二个配置。也可以让第三台 A100 单独接手 Part 2 的第二个配置，5090 测完第一个配置后手动停止。

| 参数 | 先测 | 后测 | 生成回答数 |
| --- | --- | --- | ---: |
| `--part 1` | `k04-m80` | `k08-m40` | 9,216 |
| `--part 2` | `k16-m20` | `k32-m10` | 9,216 |
| `--a100-k32` | `k32-m10` | 无 | 4,608 |

每个配置都按 **30 → 1 → 3 → 5 → 7 → 9 → 13 → 19 → 25** 执行。每个节点先生成、再判分和写报告，完成后才开始下一个节点。

## 准备运行环境

新任务在仓库根目录执行命令。使用[独立的 vLLM 环境](../VLLM_EVALUATION.md)，默认解释器为 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`。如果已装在其他位置，先设置 `export VLLM_PYTHON_BIN=/实际路径/bin/python`。默认数据根目录为 `/data/repeat_sft`，启动脚本也支持指向数据盘的 `/data` 软链接。

**Vast.ai** 上的 `/data` 可以是普通目录。程序通过 [`VAST_CONTAINERLABEL`](https://github.com/vast-ai/docs/blob/main/guides/instances/docker-environment.mdx#predefined-variables) 自动识别实例。如果 SSH 会话没有这个变量，在该终端执行 `export REPEAT_SFT_VAST=1`，再执行下方的检查和启动命令。该设置会传给后台进程。用 `df -h /data` 检查实际可用空间。其他 VM 保留挂载检查。

每台机器只需准备自己负责的[训练目录](STRUCTURE_FPS_TRAINING.md)。`--part 1` 和 `--part 2` 各需要两个目录，`--a100-k32` 只需要 `k32-m10`。以 `k04-m80` 为例，保留下列目录结构。

```text
/data/repeat_sft/runs/structure-fps-320x30-s42/k04-m80/
  run.json
  data/                     整个目录，含固定面板 panel.jsonl
  tokenizer/                整个目录
  checkpoints/
    epoch-030/              包括 complete.json、LoRA 权重和其他模型文件
    epoch-001/
    epoch-003/
    epoch-005/
    epoch-007/
    epoch-009/
    epoch-013/
    epoch-019/
    epoch-025/
```

仅供推理的副本可跳过每个 checkpoint 的 `training_state.pt`。原训练机器保留完整文件以便续训。无需复制 `bundle/`、`recovery/`、其他轮次或 BBH / LiveCodeBench 数据，无需 Docker。每台机器还要能从本机缓存或 Hugging Face 加载 `run.json` 所记版本的 `Qwen/Qwen3-4B-Base`。

## 三台机器分工

原 VM 继续跑 `--part 1`。5090 上正在运行的 `--part 2` 保留原代码和目录。A100 和最终做合并的机器使用支持 `--a100-k32` 的新代码。

### A100 40 GB 单独测 k32-m10

准备好上面的 vLLM 环境、Base 和 `/data/repeat_sft/runs/structure-fps-320x30-s42/k32-m10/` 即可。不需要复制 5090 的 `postprocess/`。先在 A100 上检查文件，输出应只有 `k32-m10`，共 `4608 attempts`。此步不会加载 Base 或验证 GPU 显存。

```bash
export REPEAT_SFT_ROOT=/data/repeat_sft
bash dataset/run_structure_fps_math500.sh --a100-k32 --prepare-only
```

检查通过后启动，A100 可以和 5090 同时执行。

```bash
mkdir -p /data/repeat_sft/logs
LOG=/data/repeat_sft/logs/fps-math500-a100-k32.log
nohup bash dataset/run_structure_fps_math500.sh --a100-k32 \
  >> "$LOG" 2>&1 < /dev/null &
echo "A100 PID=$!"
tail -n 30 -f "$LOG"
```

- 默认按单卡独占配置，最多同时生成 16 条回答，`gpu_memory_utilization=0.94` 是显存预算。实际占用和吞吐量取决于可用显存、输入和输出长度。用 `nvidia-smi` 查看占用。每轮的 `generation/generation_attempts.jsonl` 记录本次生成的 token 数、耗时和每秒生成 token 数。
- 默认报告在 `/data/repeat_sft/runs/structure-fps-320x30-s42/postprocess/math500-pass4-v1/a100-k32-m10/report/report.html`。`REPORT part=a100-k32-m10 9/9 nodes` 表示完成。中断后用原命令继续。只重建已完成节点的报告时用 `--a100-k32 --report-only`。
- 首次预检或启动会冻结配置。恢复时可以省略并发和显存参数。若启动时显存不足，先检查是否还有其他进程占用显存。也可以为新任务追加 `--job-name math500-pass4-a100-v2 --concurrency 12 --gpu-memory-utilization 0.90`，将报告写到新目录。新任务会重新生成回答。

### 5090 何时停止

`--part 2` 的第九个节点是 `k16-m20` 的 epoch 25。等日志出现 `REPORT part=2 9/18 nodes` 或更高进度，表示九个节点都已判分并写入汇总。已进入 `NODE 10/18` 也可以停止。用下列命令确认最新报告和启动器 PID。

```bash
grep '^REPORT part=2 ' /data/repeat_sft/logs/fps-math500-p2.log | tail -n 1
pgrep -af '[e]valuate_structure_fps\.py .*--part[ =]2([[:space:]]|$)'
```

核对是当前任务的 `--part 2` 启动器，然后执行 `kill -TERM PID`，把 PID 换成实际数字。等进程退出后，保留 `part-2/report/summary.json` 和逐题回答。只要 `k16-m20` 九个节点齐全，即使该文件的 `complete` 仍为 `false`，也可以用下面的三份汇总合并。释放临时 VM 前，若要保留完整回答，请另存整个任务输出目录。

## 原有两台机器的启动方式

在第一台机器执行以下命令。`--prepare-only` 先核对这一部分的训练数据、固定面板和权重文件，保存评测计划与代码快照，无需加载模型。检查通过后再执行后台命令。

```bash
bash dataset/run_structure_fps_math500.sh --part 1 --prepare-only
```

```bash
mkdir -p /data/repeat_sft/logs
nohup bash dataset/run_structure_fps_math500.sh --part 1 \
  >> /data/repeat_sft/logs/fps-math500-p1.log 2>&1 < /dev/null &
echo "Part 1 PID=$!"
tail -n 25 -f /data/repeat_sft/logs/fps-math500-p1.log
```

在第二台机器执行以下命令。

```bash
bash dataset/run_structure_fps_math500.sh --part 2 --prepare-only
```

```bash
mkdir -p /data/repeat_sft/logs
nohup bash dataset/run_structure_fps_math500.sh --part 2 \
  >> /data/repeat_sft/logs/fps-math500-p2.log 2>&1 < /dev/null &
echo "Part 2 PID=$!"
tail -n 25 -f /data/repeat_sft/logs/fps-math500-p2.log
```

`NODE 1/18` 表示该机器的第一个检查点。生成日志的 `x/512` 为当前 checkpoint 已完成的回答数。`GRADE` 表示 CPU 判分，`DONE` 显示该节点的 Pass@4，`REPORT` 给出汇总报告路径。`REPORT ... 18/18 nodes` 表示本部分完成。

在 `tail -f` 中按 Ctrl+C 只退出日志查看。要暂停任务，对上面打印的启动器 PID 执行 `kill -TERM PID`。进程退出后，在同一台机器用原来的命令和相同参数重启。已写入的回答和判分会复用，未完成的尝试重新生成。判分异常会写入该节点的 `grades/errors.jsonl` 并停止，已生成的回答会保留，异常不计入错误答案。

所有入口默认使用 `--experiment runs/structure-fps-320x30-s42 --job-name math500-pass4-v1`。想保留旧结果另跑一遍，可换新的 `--job-name`。恢复同一次评测时保持原目录、配置和运行环境，程序会使用原来冻结的代码。

## 评测与报告

- 从各自的 `data/panel.jsonl` 读取固定的 **128 道 MATH500**，沿用其提示词。只评测数学，不跑同文件中的 GPQA。每题始终生成四次，第一次答对也继续采样。每节点 512 条回答，四组共 18,432 条。
- 使用 vLLM 0.11.0，每部分加载一次 BF16 Base，顺序切换 LoRA。原两个部分的并发上限为 8，独立 A100 任务默认为 16。temperature 0.6、top-p 0.95、top-k 20、每次最多 8,192 个新 token。基础 seed 314159，按题号和尝试编号派生。模型之间使用配对的 seed，硬件和调度差异仍可能影响输出。
- 沿用仓库的 MATH500 答案提取和 `math-verify` 判分。**Pass@4** 为四次中至少一次正确的题数除以 128。首次正确率只看第 1 次。Pass@1–3 使用四次结果的所有等大小子集估算。平均长度、EOS 率、聊天结束率、截断率和答案提取率以 512 条回答为分母。
- 每完成一个节点就更新本部分报告。主表按 epoch 升序并排比较各配置，明细表给出每个节点的全部指标及答对 0、1、2、3、4 次的题数。点击明细表的 epoch 可展开查看原题、参考答案和四次完整回答。

以下是 Part 1 的输出结构，Part 2 位于同级 `part-2/`。

```text
/data/repeat_sft/runs/structure-fps-320x30-s42/postprocess/math500-pass4-v1/part-1/
  progress.json
  suite/                               冻结的评测计划、题单和代码
  report/report.html                   本部分汇总
  report/accuracy.csv
  report/summary.json                   合并所需的文件
  k04-m80/epoch-030/
    generation/responses.jsonl          原始回答、输入和生成 token ID、停止原因、seed
    grades/graded.jsonl                 答案提取、判分与回答指纹
    report/report.html                  逐题展开的四次回答
    report/samples.jsonl                逐题完整记录
    report/summary.json                 当前 checkpoint 的指标
  complete.json                         18 个节点全部完成后写入
```

任务停止后，以下命令可只从已完整判分的节点重建报告，第二部分将参数改为 `--part 2`。

```bash
bash dataset/run_structure_fps_math500.sh --part 1 --report-only
```

## 合并四组

### 使用三台机器的结果

把三份汇总放到同一台有新代码的机器上，按下表命名。无需 GPU 或模型权重。

| 来源 | 默认任务目录下的文件 | 复制后的文件名 | 采用的结果 |
| --- | --- | --- | --- |
| 原 VM | `part-1/report/summary.json` | `part1.json` | k04、k08 共 18 个节点 |
| 5090 | `part-2/report/summary.json` | `part2.json` | 只取 k16 的 9 个节点 |
| A100 | `a100-k32-m10/report/summary.json` | `a100.json` | k32 的 9 个节点 |

```bash
python3 -B dataset/structure_fps_report.py \
  --merge part1.json part2.json a100.json \
  --out combined-three-vms
```

打开 `combined-three-vms/report.html`。共 4 个配置 × 9 个节点，每个节点 512 条回答。合并要求题单、Base、训练设置、实际提示词 token、采样、停止符和判分版本一致。仅独立 A100 任务的并发和显存预算允许不同。各来源的实际引擎配置保存在 `summary.json` 的 `sources` 中。若 5090 多跑了 k32，报告中会标出跳过的节点数，原始文件保持不变。

### 使用两份完整报告

等两边都完成，在任一有仓库的机器上放好两份 `part-N/report/summary.json`，分别命名为 `part1.json` 和 `part2.json`。用 Python 3.10 或更高版本在仓库根目录合并，输出目录需为空或尚未创建。

```bash
python3 -B dataset/structure_fps_report.py \
  --merge part1.json part2.json \
  --out /data/repeat_sft/runs/structure-fps-320x30-s42/postprocess/math500-pass4-v1/combined
```

合并会校验两份汇总、固定面板、Base、训练与采样设置、实际提示词 token、停止符和数学判分版本。生成的 `combined/report.html` 将四个配置放在同一张表中，旁边有 `accuracy.csv` 和 `summary.json`。合并无需 GPU 或权重。逐题内容仍由原机器的分组报告提供。
