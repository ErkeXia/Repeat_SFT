# 复用 5000 条标注：放宽校验，再修复描述

这套流程直接提取首轮已保存的 5000 条 Qwen annotation，按 `relaxed-v3` 规则重判 valid/invalid，再修复剩余描述问题。旧任务的原始响应和报告保留，旧修复轮次不参与本次流程。

## 新规则

- 不要求 `segments` / `start_quote`；已有这些字段时保留原值，不检查引用长度、逐字匹配、先后顺序或 segment 数量。
- 每个 `desc` 非空、最多 **50 个按空白分隔的词**，取消原来的 12 词下限。
- 保留合法 JSON、字段和 action、连续 step ID、至少 3 步、单句、禁词、数字/公式、叙述者引用及完整响应检查。
- 修复只改报错步骤的 `desc`，保留原意和论证强度；不增删步骤、不改 action、顺序或已有引用，也不改未报错的描述。
- 默认沿用旧任务配置中的最多 2 轮文件 Batch 修复。仍用原来冻结的模型和 thinking 配置；请求中的修复说明改用 50 词新规则。

不合规 JSON、非法 action、输出截断、缺失响应、`unresolved` 等保留在待检查列表，不作为描述问题自动重做标注。

## 在 VM 上运行

在仓库根目录 `git pull`，激活此前装有 `openai` 的环境，并确保 `QIANWEN_API_KEY` 已设置。相对运行路径按现有约定映射到 `/data/repeat_sft/`。

```bash
source /data/repeat_sft/venvs/qwen-annotation/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs
```

直接执行下面一条后台命令，依次完成提取、重验、描述修复和报告。**不需要执行 `collect-existing`，不需要查询或恢复旧修复任务。** 即使旧 `repairs/round-02` 留有提交错误，也不会影响此流程。

```bash
nohup python -B -u dataset/annotate_actions.py revalidate \
  --job runs/actions15-qwen37-selected5000-v2 \
  --out runs/actions15-qwen37-selected5000-recheck-v1 \
  --repair --wait \
  >> /data/repeat_sft/logs/actions15-qwen37-selected5000-recheck-v1.log 2>&1 < /dev/null &
echo "修复 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-qwen37-selected5000-recheck-v1.log
```

程序先读取旧任务 `downloads/` 下的首轮原始响应，检查题目 ID、文件完整性和返回数量。不会读取旧 `repairs/`、旧重试报告，或请求旧 Batch 的状态。若已保存的响应不足预期数量，会明确报告 `N/5000`，不把部分结果当成完整 5000 条。

提取和重验不调用 API、不需要 GPU，立即生成修复前报告。随后只对仍有描述错误的条目发送新的文件 Batch，内容是原 annotation JSON 和精准报错。已通过的样本不发送，不重新划分 5000 条原解答的步骤。

中断后重复同一条命令即可：复用新目录的输入快照和已保存结果，继续本次修复任务。新任务自身仍有恢复和防重复提交机制。两轮后仍不合规的记录留给人工检查。相同 `--out` 不覆盖输入；之前按“合并旧修复结果”方式创建的目录不能混用，本例特意使用新的 `recheck-v1` 目录。

如果只想先离线看数量，去掉 `--repair --wait`：

```bash
python -B -u dataset/annotate_actions.py revalidate \
  --job runs/actions15-qwen37-selected5000-v2 \
  --out runs/actions15-qwen37-selected5000-recheck-v1
```

终端显示 `old_invalid`、`new_invalid`、`description_repair_eligible`。之后可用同一 `--out` 加上 `--repair --wait` 开始修复。

## 查看结果

结果根目录：`/data/repeat_sft/runs/actions15-qwen37-selected5000-recheck-v1/`。

| 文件 | 内容 |
|---|---|
| `report/report.html` | 总报告及逐题页面链接：旧规则失败、重验后失败、实际修复成功、仍失败 |
| `report/summary.json` | 总量、valid/invalid、`revalidation`、`description_repair` 详细计数 |
| `report/revalidation_comparison.jsonl` | 首轮每题旧/新判定、各自报错和原始文件来源 |
| `report/annotations.jsonl` | 新规则下当前合格的完整标注，含原题和完整参考解答 |
| `report/predictions.jsonl` | 全部已返回记录、当前标注、初始错误和修复历史 |
| `report/needs_review.jsonl` | 仍需检查的结构错误、描述错误、缺失或 unresolved |
| `report/description_repair_outcomes.jsonl` | 每题新修复的候选、接受/拒绝原因、最终结果 |
| `setup/imported_results.jsonl` | 重验起点的原始 API 响应快照，文本不改写 |
| `repairs/round-*/` | 新规则下修复请求、平台状态和原始返回，便于恢复 |

报告可以离线随时重建，不调用 API：

```bash
python -B dataset/annotate_actions.py report \
  --job runs/actions15-qwen37-selected5000-recheck-v1
```

`revalidation.became_valid` 只表示规则放宽后通过的数量；`description_repair.repaired_questions` 才是本次 API 修复成功的数量，两者不会混记。校验通过仍不代表逻辑框架经人工确认。

## 本地离线验证

```bash
python -B -m unittest dataset.tests.test_action_annotation \
  dataset.tests.test_action_annotation_repair \
  dataset.tests.test_action_annotation_revalidate
```

测试使用模拟 API，覆盖规则版本隔离、首轮原始结果复用、旧修复状态不干扰新流程、只修复必要项、保护步骤结构、一条命令执行与恢复、拒绝重发完整标注以及原始文件不被覆盖。

## 修复结束后：允许 `the problem`，合并可用标注

使用父任务 **5000 条最终选中的标注**（`report/predictions.jsonl`），只取消 `the problem` 这一项叙述表达限制，大小写不敏感。`the solver`、`the model`、`the author` 及其他禁词、长度、标点、API/结构等检查继续保留。标注文字、action、步骤和原题/解答都不改写。

```bash
python -B -u dataset/partition_action_annotations.py \
  --job runs/actions15-qwen37-selected5000-recheck-v1 \
  --out artifacts/actions15-selected5000-allow-problem-v1
```

这是纯离线整理，不需要 API Key、GPU，也不提交修复请求。无需查询旧 Batch 或重建原报告。终端直接显示原本可用、新增可用、合并可用、剩余数量及各类剩余问题。默认确认输入为完整 5000 题；不会误把某轮 3618 条修复结果当作全体。

输出目录为 `/data/repeat_sft/artifacts/actions15-selected5000-allow-problem-v1/`：

| 文件 | 内容 |
|---|---|
| `usable_annotations.jsonl` | 原本可用 + 取消 `the problem` 后可用的合并集合，保留完整题目、参考解答、steps/action/desc 和原始 annotation JSON |
| `accepted_the_problem.jsonl` | 本次仅因放宽这一项而新增可用的子集 |
| `remaining.jsonl` | 全部剩余记录，含具体报错、原始回答、此前校验及修复历史 |
| `remaining_by_reason/forbidden_only.jsonl` | 只剩禁词问题 |
| `remaining_by_reason/forbidden_and_other_description.jsonl` | 禁词与其他描述问题并存 |
| `remaining_by_reason/other_description.jsonl` | 其他叙述表达、长度、标点、数字/公式等描述问题 |
| `remaining_by_reason/api_or_structure.jsonl` | API、JSON、结构、输出不完整或受保护字段被改动等问题，可能同时含描述错误 |
| `remaining_by_reason/unresolved.jsonl` | 格式合法但模型返回 unresolved 的记录，不混入可用集合 |
| `summary.json` | 精确数量、各类错误涉及的题数、剩余禁词及叙述表达频次 |
| `index.csv` | 5000 道题各自的去向和问题类型，方便筛选 |
| `manifest.json`、`code/` | 输入/输出哈希、采用的规则和代码快照 |

五个剩余分组互斥，数量相加等于 `remaining_total`；错误类型和词的统计按题去重，但不同类型之间可以重叠。如果一句话同时有 `the problem` 和 `quadratic`，只取消前者，仍留在待处理组。被旧修复流程拒绝的候选不会因为这次放宽而被偷偷选入。

原报告保留原规则，新的接受规则写在导出目录的 manifest/summary 中。再次运行同一命令会验证并复用相同快照；输入变动时需使用新的输出目录，不覆盖之前导出的数据。

## 从仅禁词题目中抽 30 道试修复

新的定向修复入口是 `dataset/repair_forbidden_pilot.py`，使用 steps-only prompt，只修改被指出的 `desc`。可直接读取已完成的父报告，或上述离线导出目录；保存全部仅禁词候选、随机抽取的 30 题、完整模型回复和逐步骤对照报告，提供 `--thinking on/off`。

具体命令、输出文件和参数兼容性说明见 [FORBIDDEN_REPAIR_PILOT.md](FORBIDDEN_REPAIR_PILOT.md)。此小试跑不自动修复全部剩余题目，也不查询或恢复旧文件 Batch。

## 全量仅禁词修复与最终合集

使用 [FORBIDDEN_REPAIR_ALL.md](FORBIDDEN_REPAIR_ALL.md) 的 `dataset/repair_forbidden_all.py`：最多两轮文件 Batch，第二轮仅接收第一轮最新结果仍只有禁词问题的题目。最终合并原本 valid、放宽规则后 valid、修改后 valid，另存全部 invalid，并报告二者题数；旧报告保留。

之后可用 [REANNOTATE_INVALID_ACTIONS.md](REANNOTATE_INVALID_ACTIONS.md) 的 `dataset/reannotate_invalid_actions.py` 对最终剩余 invalid 完整重新标注一次：成功加入新 valid 合集，失败逐题记录原因，不再调用描述修复。
