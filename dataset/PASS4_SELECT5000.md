# 答对 1–3 次全保留，从 0/4 题目中随机补足 5,000 条

读取已有 pass@4 run 的冻结题目和逐条判分，不重新推理或判分：

1. 仅考虑四次回答与四次明确布尔判分都已保存的题目。
2. 保留答对 1、2、3 次的全部题目。
3. 按 `question_id` 排序四次全部判错的候选池，用 seed=42 无放回随机抽样补足 5,000 条。
4. 答对 4 次、超时待判、缺少任意一次判分的题目不入选。数量不足或 1–3 次组已超目标时明确报错，不偷偷舍弃题目。

0/4 是当前四次采样的判分结果，不等同于模型永远无法解答。保存的训练参考解答仍是原来清理后的数据集 `response`，
不会把 Base 生成的错误回答当作训练目标。这里不额外改变先前的长度过滤规则，也不启动训练。

## VM 执行

本地 push、VM 仓库 pull 后运行。仅需 Python 标准库，CPU 读写，不用激活 vLLM 环境。
pass@4 评分／超时重试应已退出，程序会获取该任务的锁。

```bash
python3 -B -u dataset/select_pass4_5000.py \
  --run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out artifacts/math-cot-pass4-selected5000-s42 \
  --seed 42
```

默认输出：`/data/repeat_sft/artifacts/math-cot-pass4-selected5000-s42/`。

| 文件／目录 | 内容 |
|---|---|
| `samples.jsonl` | 恰好 5,000 条题目、短答案、清理后完整参考解答、来源和原始身份 |
| `panel.jsonl` | 对应题目及原提示词 |
| `results.jsonl` | 每题四次评分、入选原因、答对次数 |
| `responses.jsonl` | 所选题目的全部四次完整生成回答、token IDs、种子、停止原因 |
| `correct-0/1/2/3/` | 每组的 samples、panel、results；其中 0 组仅保存本次抽中的题目 |
| `selection.jsonl` | 最终题目清单、原行号、批次、答对次数和入选原因 |
| `summary.json` | 候选池数量、保留数、随机补充数、各组数量和种子 |
| `excluded_incomplete.jsonl` | 未完成四次判分的题目及缺少的尝试编号 |
| `manifest.json` | 输入输出哈希及实际抽样配置 |
| `likelihood-checks/*.json` | 每次运行新增一个似然度检查报告，保留旧检查记录 |

与先前的三组导出保持相同判分规则，但直接读原始 run，以便同时访问 0/4 候选池。
原始实验及先前导出均保留。若之后补判改变了源评分，使用新的 `--out` 重新选择。
普通中断后重复原命令即可重新执行 CPU 导出；完成的相同选择会校验后复用，不重复采样。
由于复制了完整生成文本和 token，导出会占用额外空间，不复制模型权重。

## 顺便检查 10,000 条参考解答似然度

之前的评分代码是 `dataset/score_pass4_references.py`，约定输出为：
`/data/repeat_sft/runs/math-cot-pass4-reference-likelihood-s42/`。

本程序默认搜索源 run 的同级任务、volume 的 artifacts、volume 和仓库中的
`dataset/math-cot-20k/likelihood`。每个搜索根只查自身和直接子目录的 `setup/job.json`。
它核对完整参考解答／提示词、模型 revision、逐题身份、结果文件和 token 文件 SHA256；
不依据旧 HTML 的计数，也不会把 smoke 的少量样本或原始 20k 未清理解答的评分当作本次 10,000 条结果。
仅核验文件和已存指标，不重新计算概率或解码 NPZ 数组。若仍有结果在写入，会报告本次检查不稳定，之后可重查。

| 状态 | 含义 |
|---|---|
| `complete_found` | 找到同一批题目、同一参考解答和同一 Base 模型的完整结果 |
| `matching_job_found_incomplete` | 找到匹配任务，但没有全部题目的有效评分；查看 jobs 中具体已评分数 |
| `not_found_in_searched_paths` | 在搜索范围内未找到匹配结果，不代表历史上肯定没有跑过 |
| `unconfirmed_check_errors` | 文件损坏／不可读或检查时仍在写入，不能确认完成 |

逐任务还区分 `prepared_only`、`partial`、`limited_subset_complete`、`complete`、
`all_scores_saved_report_not_finalized`（逐题结果已齐全，但完成报告标记未写入）。
`different_references`、`different_model` 和 `different_protocol` 不算这次的有效结果。

自定义目录可以追加到同一条选择命令：

```bash
  --likelihood-dir /data/repeat_sft/runs/你的似然度输出目录
```

或者 `--search-root /data/其他任务父目录`。两个选项都可重复指定。
选择完成后，只刷新检查、不重新导出 5,000 条：

```bash
python3 -B -u dataset/select_pass4_5000.py \
  --run runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --out artifacts/math-cot-pass4-selected5000-s42 \
  --check-likelihood-only
```

检查不会自动启动 GPU 评分。若找到部分任务，应按其原始参数续跑原目录；报告的 `original_request` 保留这些参数。
若未找到，先核对搜索范围。确认需要首次运行时，使用 [原有似然度运行说明](PASS4_REFERENCE_LIKELIHOOD.md)。

本地离线验证：

```bash
python -B -m unittest dataset.tests.test_select_pass4_5000 -v
```
