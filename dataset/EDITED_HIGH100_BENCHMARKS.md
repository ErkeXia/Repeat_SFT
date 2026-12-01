# 改进 high 100 条：按任务顺序做 vLLM test@3

入口 `dataset/run_edited_high100_benchmarks.sh`，默认训练 run 为 `runs/edited-high-100x16-s42/train`。

执行顺序严格如下；一个任务的全部节点完成并保存报告后，再进入下一个任务：

1. MATH500：128 题，epoch **0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 16**。
2. GPQA：64 题，相同节点及顺序。
3. BBH：100 题，相同节点及顺序。
4. LiveCodeBench：100 题，相同节点及顺序。

9–15 轮没有保存权重，因此本次不包含这些节点。epoch 0 使用固定版本的 Base，不加载 adapter；其他节点加载各自 LoRA。题目、提示词、GPQA 选项顺序和参考答案沿用原固定面板，不重新抽样。全部任务开始前检查训练题重合、检查点完整性和 Docker 环境。

## test@3 与采样

每题生成三次**独立回答**，任意一次判对，则该题 test@3 正确。没有把正确答案、前一次回答或判分反馈给模型；不是三轮自我纠错或多数投票。

三次均送入并发队列，总并发 **8 个请求**，每个请求生成一条回答。即便第一次正确，也保留另外两次结果。这样避免逐次等待判分再决定是否重试，代价是始终使用三次生成预算；不保证在所有 GPU 和正确率条件下都比失败后重试更快。每个任务内只初始化一次 Base 引擎，在各 epoch 间切换 adapter；判分使用独立 CPU 子进程，LCB 仍在隔离 Docker 中执行代码。

每次最多 **8,192 个新 token**，temperature **0.6**、top-p **0.95**、top-k **20**，repetition penalty **1.0**。三个尝试分别有稳定、不同的随机种子；同一道题同一尝试在不同 epoch 沿用该种子。vLLM 调度和硬件变化不保证逐位复现，已经完成的回答不会重新生成。

默认共 **392 × 10 × 3 = 11,760 条回答**。报告同时保存首次采样 accuracy、test@2、test@3 和对应正确题数。test@3 的分母是题数，而不是三倍的回答数；与旧单次采样比较时使用首次采样 accuracy，并注意本次种子规则含尝试编号。长度、chat_end 结束率、EOS 结束率、截断率、答案提取率按全部生成回答统计。

判分沿用现有规则：MATH500 数学等价校验，GPQA 最终选项字母，BBH 子任务答案匹配，LCB 提取 Python 代码并通过全部公开/隐藏测试。长度截断与正确性分别记录，截断不自动等于错误。依赖缺失、容器故障或数学判分异常会停止并保留回答，不作为模型答错。

## VM 启动与恢复

先 pull 最新代码。使用已有独立 vLLM 环境和构建通过自检的 `repeat-sft-lcb:py311-v1` 镜像；不必切换当前激活的训练环境，shell 入口会直接调用 vLLM Python。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_edited_high100_benchmarks.sh \
  --run runs/edited-high-100x16-s42/train \
  --panel-dir artifacts/transfer-s2026 \
  --job-name four-benchmarks-test3-v1 \
  >> /data/repeat_sft/logs/edited-high100-test3-v1.log 2>&1 < /dev/null &
echo "评测 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/edited-high100-test3-v1.log
```

默认 Python 为 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`；不同位置可设置 `VLLM_PYTHON_BIN`。`--prepare-only` 只冻结输入/代码并检查依赖和 Docker，不加载模型权重。默认要求全部十个 checkpoint 已完整保存。

每完成**一次尝试**，原始回答、token IDs、seed 和停止原因立即写入并 fsync；判分也逐次写入独立日志。正常停止用 `kill -TERM <评测 PID>`，等待子进程清理退出；`tail -f` 的 Ctrl+C 仅退出日志查看。重启时执行同一命令，已完成尝试保留，未完成请求重新生成，已生成但尚未判分的回答直接判分。同一任务目录有锁防止重复启动。冻结的代码、模型版本、面板和配置用于续跑；更改实验设置请用新 job name。

## 结果路径

所有结果在：

```text
/data/repeat_sft/runs/edited-high-100x16-s42/train/postprocess/four-benchmarks-test3-v1/
  suite/                           冻结代码、四任务面板、参考解答/测试、配置与版本
  report.html                      四任务报告入口
  math500/report/report.html       数学：各 epoch accuracy 表与全部回答
  gpqa/report/report.html
  bbh/report/report.html
  livecodebench/report/report.html
  <任务>/report/accuracy.csv        各节点指标，便于画曲线
  <任务>/report/summary.json
  <任务>/report/samples.jsonl       每题的三次回答、提取答案、判分、token IDs 等
  <任务>/epoch-000/generation/responses.jsonl
  <任务>/epoch-000/grades/graded.jsonl
  <任务>/complete.json             该任务全部节点和报告已完成
  complete.json                    四任务全部完成
```

每个 epoch 生成并判分完毕即更新当前任务的报告，任务结束时成为完整报告。HTML 可展开题目、参考答案、每次尝试和完整回答。报告中的未完成节点不会记为 0 分。

只根据已完成节点重建报告：同一命令去掉 `nohup`、后台重定向，增加 `--report-only`；此模式不加载 GPU 或 Docker，但需要现有输入和 checkpoint 的完整性验证。生成与判分分开保存，以后可直接对原始回答重新判分，无需再次生成。

本地仅做合成引擎/数据的离线测试；真实 vLLM 性能、显存和 Docker 执行仍在 VM 验证。
