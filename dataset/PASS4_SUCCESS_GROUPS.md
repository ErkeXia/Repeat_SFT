# 按四次尝试中的答对次数导出题目

仅纳入四次回答都已保存、四次判分均明确为 `true` / `false` 的题目。
按答对 1 次、2 次、3 次分为三个目录；答对 0 次和 4 次只计数。
有任意一次尚未判分或超时未解决的题目不进入这三个组，即使已知其中一次答对。
历史超时后来已经判定成功时，以 `grades/graded.jsonl` 的判定为准。

在 VM 仓库 `git pull` 后执行；原任务应已退出。程序会取得原任务的锁，防止与推理／重判同时运行。
仅需 Python 标准库，不需要激活 vLLM 环境，不加载模型、不联网、不重新推理或判分。

```bash
python3 -B -u dataset/export_pass4_success_groups.py \
  --run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out artifacts/math-cot-pass4-correct-1to3-v1
```

默认输出到 `/data/repeat_sft/artifacts/math-cot-pass4-correct-1to3-v1/`：

```text
summary.json                 总题数、完整题数、排除数、0–4 次答对分布和三组数量
summary.csv                  0–4 次答对分布（仅完整题目）
excluded_incomplete.jsonl    未完成四次判分的题目及缺少的尝试编号
manifest.json               输入／输出文件 SHA256
export_script.py             导出入口脚本的快照（在仓库中运行原入口）
correct-1/                   答对 1 次的题目
correct-2/                   答对 2 次的题目
correct-3/                   答对 3 次的题目
```

每组包含四个 JSONL 文件：

| 文件 | 内容 |
|---|---|
| `samples.jsonl` | 原样保留的清理后参考样本：题目、短答案、完整参考解答、原始行号和来源 |
| `panel.jsonl` | 评测问题及原提示词，逐题一条 |
| `results.jsonl` | 每题四次判分、正确次数、答案抽取结果和原始批次位置 |
| `responses.jsonl` | 每题全部四次完整生成回答，包括 token IDs、随机种子、停止原因等 |

参考样本的 `sample_id` 和生成回答的 `sample_id` 含义不同。用 `question_id` 关联同一题；
`results.jsonl` 的 `attempts[*].sample_id` 对应 `responses.jsonl` 的 `sample_id`，
`reference_sample_id` 对应 `samples.jsonl` 的 `sample_id`。

终端逐批打印计数，结束时显示三组的最终数量和路径。程序直接读取原始逐条评分，不依赖可能落后的 HTML 报告。
题目分组不受其他题目的超时影响，也不要求整个 batch 的评分全部完成。

导出不改写原始实验结果。新目录在导出完整并通过检查后才发布；普通中断后重跑相同命令即可重新导出，
无需重做推理。已完成的同目录导出会校验后复用；如果后续重判改变了评分，请用新的 `--out`（例如 `...-v2`），保留旧快照。
导出复制的是所选题目的文本和 token 记录，会占用额外空间；不复制模型权重。

离线验证（模拟题目，不下载模型或数据）：

```bash
python -B -m unittest dataset.tests.test_pass4_success_groups -v
```
