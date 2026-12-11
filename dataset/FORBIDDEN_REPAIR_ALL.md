# 全量仅禁词修复：两轮文件 Batch，然后合并 valid / invalid

两轮结束后，如果要对剩余 invalid 从原题和参考解答重新做一次完整 annotation、通过后加入 valid 集，使用 [REANNOTATE_INVALID_ACTIONS.md](REANNOTATE_INVALID_ACTIONS.md) 的独立入口。该后续流程不再做描述修复。

入口：`dataset/repair_forbidden_all.py`。使用与 30 题试跑完全相同的 [修复 system prompt](prompts/actions15-delex-repair-v1/system_prompt.txt)，以及 steps-only 返回格式；仍允许 `the problem`、忽略 start_quote、desc 非空且最多 50 词。

## 具体流程

1. 从已完成的 **5000 题父任务报告**读取完整记录（包括 valid 和 invalid），保存输入、代码和配置快照，并按当前规则重新校验。
2. 保留原有 valid；只把错误集合严格等于 `forbidden_terms` 的所有题目送入第一轮**文件 Batch API**，默认每文件最多 500 条。
3. 第一轮全部 Batch 终止、结果文件全部下载后，重新检查每题的最新回复。只有仍然仅有禁词问题、且未改动受保护字段的题目，才进入第二轮。第二轮使用第一轮修改后的 steps 和新的精准报错。
4. 第二轮结束后不再追加第三轮。合并所有通过的 annotation，保存所有未通过的记录，并确认总题数和 ID 无遗漏、无重复。

步骤数量、顺序、ID、action 及未标记 desc 的变化都会拒绝。若第一轮出现新的字数、数字/公式、叙述表达、JSON、截断、API、受保护字段等问题，该题直接归入 invalid，**不会退回原 annotation 再当作“仅禁词”重试**。

API/结构错误、模型 unresolved、终止后仍缺失的响应，也计入 invalid。正在运行的题目单列为 pending；只有流程结束时才满足 `valid + invalid = 5000`。远程任务失败或取消后的缺失结果不会重新提交成第二轮。

这次全量任务以指定的父报告为起点，独立保存到新目录；不会读取或修改旧任务的 Batch 状态，不自动导入 30 题试跑的结果，也不会更改原来的可用合集。

## VM 命令

先 push / 在 VM `git pull`，激活之前安装 `openai` 的环境，并保证 `QIANWEN_API_KEY` 已设置。无需 GPU 或下载模型。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/repair_forbidden_all.py run \
  --source runs/actions15-qwen37-selected5000-recheck-v1 \
  --out runs/actions15-forbidden-two-pass-v1 \
  --thinking on --wait \
  >> /data/repeat_sft/logs/actions15-forbidden-two-pass-v1.log 2>&1 < /dev/null &
echo "修复 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-forbidden-two-pass-v1.log
```

默认沿用 `qwen3.7-plus`、原千文平台地址、thinking budget 4096、max_tokens 8192、temperature 0.2、top_p 0.95，每 60 秒查询一次状态。提供 `--thinking on/off`；off 显式发送 false 且不发送 thinking_budget，平台是否接受取决于模型支持，不自动切换模式。更换模式或配置必须换一个新的输出目录。

**保留 `--wait`**，这样程序会等第一轮完成，自动启动所需的第二轮，并完成合并。没有 `--wait` 时只查询一遍当前进度；若第一轮尚未结束，不会在后台自行启动第二轮。

只想先离线看分类数量：把 `run` 换成 `prepare` 并去掉 `--wait`。之后执行上面的 `run`，即可复用快照。`--source` 必须是含全体 5000 题的父任务目录，不能是仅剩余题目的导出目录、某一修复轮次或 30 题试跑目录。

## 合集与报告

默认输出根目录：

```text
/data/repeat_sft/runs/actions15-forbidden-two-pass-v1/
```

| 文件 | 用途 |
|---|---|
| **`exports/valid_annotations.jsonl`** | 新的完整 valid 合集，含题目、完整参考解答、steps/action/desc、类别和修复证据位置 |
| **`exports/invalid_annotations.jsonl`** | 全部 invalid，含原始 annotation、最新候选、精确报错、每轮完整回复和历史 |
| `exports/pending_annotations.jsonl` | 运行中等待的题目；全部结束后为空 |
| `exports/manifest.json` | `complete`、valid/invalid/pending 题数与合集文件哈希 |
| **`report/summary.json`** | 最终 valid/invalid 数量、三类 valid 的分别计数、两轮输入和成功数、剩余错误分类 |
| **`report/report.html`** | 可单独下载的汇总报告；查看数据文件链接需一并下载相应目录 |
| `report/predictions.jsonl` | 全部 5000 题的当前结果及两轮完整历史，包括返回的 content、reasoning_content、usage、停止原因和校验 |
| `report/index.csv` | 逐题状态、类别、最后轮次、错误索引 |
| `setup/samples.jsonl` | 原始完整 5000 题快照，包含此前修复历史和重新校验记录 |
| `setup/eligible_pool.jsonl` | 本次最初所有仅禁词候选 |
| `setup/system_prompt.txt`、`config.json`、`manifest.json`、`code/` | 实际 prompt、配置、规则、代码版本和快照；不保存 key |
| `rounds/round-01/`、`rounds/round-02/` | 每轮实际输入、请求 JSONL、Batch ID/状态、事件及完整原始 output/error 文件 |

valid 合集的 `acceptance_group` 有三种互斥取值：

- `initial_valid`：原本就通过。优先使用旧任务的 `setup/revalidation_comparison.jsonl` 中首轮判定。
- `revalidated_valid`：不改 annotation 文本，因放宽 start_quote、desc 词数或允许 `the problem` 而通过。
- `repaired_valid`：修改后通过，含本次两轮修复和父报告中此前已有的有效修复；本次新增数另记为 `newly_repaired`。

若源报告没有首轮对照表，第一类以本次重验前父报告已通过的记录为准，报告的 `origin_basis` 会明确标出这个范围，不声称还原了缺失的首轮判定。原 valid annotation 的文字和步骤保持不变。

结束时终端会显示类似：

```text
FINAL valid=...; invalid=...; pending=0; total=5000; .../report/report.html
```

自动通过只证明这些格式/描述规则通过；语义是否保持仍需人工抽查。

## 恢复与离线重建

停止或 VM 重启后，重复完全相同的命令。程序复用本次冻结输入、已提交的 Batch ID 和已下载的结果；已收齐的轮次无需 API，全部完成后再运行也不提交新请求。不会重新标注全部 5000 题。

停止本地等待进程不会取消平台已经接受的 Batch。若提交时丢失响应，恢复会先按 input file 和任务标识查找已提交的任务，避免重复付费提交。只有本次新目录内的状态参与恢复；旧任务的提交异常不影响本次流程。

如果平台查询不能唯一确认某次提交，程序会停止并保留证据。可在确认实际 Batch ID 后，用 `--adopt round-01/part-0001=BATCH_ID` 接回该任务；只有确认平台没有创建任务后，才用 `--retry-submission round-01/part-0001` 重新提交。

在本次运行已停止时，纯离线重新生成报告和合集：

```bash
python -B dataset/repair_forbidden_all.py report \
  --out runs/actions15-forbidden-two-pass-v1
```

本地测试使用模拟 Batch API，覆盖两轮筛选、先收齐第一轮再启动第二轮、分类合并、缺失/取消、重复 ID、原始文件保留、已提交任务恢复及完成后不重复调用。

```bash
python -B -m unittest dataset.tests.test_forbidden_repair_batch
```
