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
