# 10,000 道 pass@4 题目的参考解答似然度

本任务计算 **P(清理后参考解答及结束符 | 题目聊天提示词)**。输入来自已有 pass@4 任务冻结的
`setup/selection/samples.jsonl`，使用其中的完整 `response`（推理过程 + 最终答案），不是只使用短 `answer`。
它不评分题目本身，也不评分 Base 自由生成的四个回答。

模型沿用该 pass@4 任务固定的 `Qwen/Qwen3-4B-Base` revision 和 tokenizer，BF16、无 LoRA，
vLLM 0.11.0，默认并发 8、chunked prefill、每批 token budget 1,024、显存比例 0.85。
没有更新权重。每条参考解答只需要评分一次，不需要做四遍。

## 在 VM 运行

本地 push、VM pull 后，在仓库目录执行。使用已有 vLLM 环境，不必先 activate。
同一张 GPU 上正在做 pass@4 推理时，先等其退出或正常暂停，再启动这个评分任务，避免两个引擎争用显存。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_pass4_likelihood.sh \
  --pass4-run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out runs/math-cot-pass4-reference-likelihood-s42 \
  >> /data/repeat_sft/logs/math-cot-pass4-reference-likelihood-s42.log 2>&1 < /dev/null &

echo "似然度 PID=$!"
tail -n 40 -f /data/repeat_sft/logs/math-cot-pass4-reference-likelihood-s42.log
```

`--pass4-run` 也可以指定原始任务或 `...-grader-v2`，只要其完整 `setup` 仍在。
这三份任务的题目与参考解答相同；选择实际存在的一份后，恢复时保持同样的参数。
不需要等待 pass@4 完成全部题目的生成或判分，评分仅依赖它不可变的数据快照。

`VLLM_PYTHON_BIN` 可以覆盖默认 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`。
所有相对输出路径解析到 `/data/repeat_sft`；已有 pass@4 任务目录不会被修改。

可先用独立输出目录验证 4 条：

```bash
bash dataset/run_pass4_likelihood.sh \
  --pass4-run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out runs/math-cot-pass4-reference-likelihood-smoke \
  --limit 4
```

正式运行不加 `--limit`，会评分冻结清单中的全部 10,000 条。
不要把 smoke 输出目录用于正式任务。

## 监督范围和长度

采用真实聊天模板编码。给定题目，以及参考解答前面的 token，计算接下来参考 token 的 log-probability。
只统计助手解答（推理 + 最终答案）及 `<|im_end|>`；用户题目、助手角色头、结束符后的换行不计分。

vLLM 的 `prompt_logprobs` 用于读取这些实际 token 的概率。为结束请求，额外生成的 1 个 token 会丢弃。
这里的 `temperature=1` 不表示在测温度为 1 的解题成功率；读取的是参考 token 的模型概率。

不会应用 SFT 的 10,240-token 过滤，也不会应用自由生成的 8,192-token 上限。
完整“题目 + 参考解答”必须在模型原生上下文内，额外预留 1 token；超长样本会在加载 GPU 权重前报错，
不会悄悄截断或跳过。`--stage prepare` 只冻结数据、加载 tokenizer/config 并做长度和监督范围检查，不加载模型权重。
前 3 条实际监督内容保存在 `inspection.jsonl`。

## 结果与指标

输出根目录：`/data/repeat_sft/runs/math-cot-pass4-reference-likelihood-s42/`。

| 文件 | 内容 |
|---|---|
| `report/report.html` | 当前完成数、全体/最高100/最低100的统计，以及两端样本的完整题目和参考解答 |
| `report/summary.json` | 汇总统计、最大/最小项、是否完成 |
| `report/scores.csv` / `scores.jsonl` | 全部已评分样本的各项指标，按平均 token logprob 从高到低排序 |
| `records/row-XXXXX.json` | 每条已完成结果的原子提交文件 |
| `tokens/row-XXXXX.npz` | 完整输入 token IDs、助手起止位置、逐个助手 token 的 logprob（包括结束符） |
| `setup/selection/samples.jsonl` | 全部所选题目、聊天提示词、短答案、完整清理后参考解答及来源信息 |
| `setup/job.json` / `setup/code/` | 固定模型版本、输入/代码哈希、运行配置和代码快照 |
| `progress.json` / `engine_startups.jsonl` | 最新评分进度、预计剩余时间，以及历次引擎环境信息 |

假设参考解答含结束符共有 N 个被评分 token：

- `sum_logprob`：所有 token logprob 的和，即整段条件 log-likelihood。
- `sequence_log10_likelihood`：整段条件概率的 log10；长解答的原始概率通常极小，用对数保存避免下溢。
- `mean_logprob`：`sum_logprob / N`。
- `mean_nll`：`-mean_logprob`，越低越容易模仿。
- `normalized_likelihood`：`exp(mean_logprob)`，即 token 概率的几何平均，可与以前“70% / 20%”的统计口径对应。
- `perplexity`：`exp(mean_nll)`；`end_token_logprob` 单独记录结束符的概率。

**归一化似然度不是整段解答的概率，也不是解题正确率。** 清理后的参考解答文本已经不同于原始全集，
不能直接复用原始 Math-CoT-20k 全集似然度结果。

结果中的 `question_id` 和 `pass4_sample_id` 可与 pass@4 的 `report/questions.jsonl` 按题关联；
`sample_id` 则标识本次参考解答文本，`row_index` 是原数据集行号。

## 保存、暂停与恢复

每条结果立即保存，先写 token 概率文件，再原子提交 JSON；只跳过通过哈希和 token 对齐校验的已完成记录。
每完成 100 条更新累计报告，正常结束或可处理的异常/停止时也更新。`kill -TERM PID` 可正常停止主进程。
强制 kill 后已提交结果仍在，下次重跑只补未提交样本。

**恢复时重复原命令即可**。输出目录中的冻结代码用于续跑，`git pull` 不会悄悄更换这个任务的评分实现。
模型/数据/评分参数和软件版本必须保持一致；如要换配置，使用新的输出目录。

停止后只重建当前报告（不加载 GPU）：

```bash
bash dataset/run_pass4_likelihood.sh \
  --pass4-run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out runs/math-cot-pass4-reference-likelihood-s42 \
  --stage report
```

## 离线验证

```bash
python -B -m unittest dataset.tests.test_pass4_likelihood dataset.tests.test_likelihood -v
```

用合成数据验证原清单对应、长参考解答不截断、因果 token 对齐、prompt 不计分、结束符计分、
逐条提交/中断恢复、非连续行号、统计指标、冻结代码独立运行，以及内容/文件哈希检查。
本地不下载模型或数据，不运行实际 GPU 推理；真实 vLLM 评分需在 VM 执行。
