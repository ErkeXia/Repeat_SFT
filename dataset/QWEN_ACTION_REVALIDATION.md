# 复用 5000 条标注：放宽校验，再修复描述

这套流程复用已保存的 Qwen annotation，不重新请求 5000 条完整标注。新目录采用 `relaxed-v3` 校验；旧任务的规则、原始响应和报告保留。

## 新规则

- 不要求 `segments` / `start_quote`；已有这些字段时保留原值，不检查引用长度、逐字匹配、先后顺序或 segment 数量。
- 每个 `desc` 非空、最多 **50 个按空白分隔的词**，取消原来的 12 词下限。
- 保留合法 JSON、字段和 action、连续 step ID、至少 3 步、单句、禁词、数字/公式、叙述者引用及完整响应检查。
- 修复只改报错步骤的 `desc`，保留原意和论证强度；不增删步骤、不改 action、顺序或已有引用，也不改未报错的描述。
- 默认沿用旧任务配置中的最多 2 轮文件 Batch 修复。仍用原来冻结的模型和 thinking 配置；请求中的修复说明改用 50 词新规则。

不合规 JSON、非法 action、输出截断、缺失响应、`unresolved` 等保留在待检查列表，不作为描述问题自动重做标注。

## 在 VM 上运行

在仓库根目录 `git pull`，激活此前装有 `openai` 的环境，并确保 `QIANWEN_API_KEY` 已设置。下面的相对运行路径按现有约定映射到 `/data/repeat_sft/`。

```bash
source /data/repeat_sft/venvs/qwen-annotation/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs
```

### 1. 先核对上次停止时的旧修复提交

之前的报错是修复 Batch 提交中断或被拒绝。提交回执丢失时，平台可能已接收任务。这个新命令只核对已有任务、等待并下载已有结果：**不会上传新请求文件或创建新 Batch，也不会启动尚未提交的旧修复分片**。已收齐的部分会跳过。

```bash
python -B -u dataset/annotate_actions.py collect-existing \
  --job runs/actions15-qwen37-selected5000-v2 \
  --wait
```

如果发现一个已存在的修复 Batch，会自动接续并下载；如果所有已提交部分都已收齐，不需要 API 调用。下载会补入旧任务的 `downloads/`，更新其提交状态，但不重写旧报告或已有响应。

如果显示 `ambiguous (0 matches)`，命令会停止，避免未知提交状态下重复付费。先在平台检查对应任务：

- **平台确认未创建**后，使用错误中给出的分片名（以下为例）：

  ```bash
  python -B -u dataset/annotate_actions.py collect-existing \
    --job runs/actions15-qwen37-selected5000-v2 --wait \
    --confirm-unsubmitted repairs/round-01/part-0001
  ```

- **平台能看到 Batch ID**但列表接口未找到时，绑定已有 ID 并收取，不重提：

  ```bash
  python -B -u dataset/annotate_actions.py collect-existing \
    --job runs/actions15-qwen37-selected5000-v2 --wait \
    --adopt repairs/round-01/part-0001=batch-替换为实际ID
  ```

不要与旧目录的 `batch` / `repair-descriptions` 同时执行；文件锁会拒绝并发写入。

### 2. 离线重验，立即查看新 valid/invalid 数量

```bash
python -B -u dataset/annotate_actions.py revalidate \
  --job runs/actions15-qwen37-selected5000-v2 \
  --out runs/actions15-qwen37-selected5000-relaxed-v3
```

此步骤不调用 API、不需要 GPU。它读取原始响应，以及已登记重试/已收取且通过结构保护的旧修复结果，创建独立快照。终端输出 `old_invalid`、`new_invalid` 和 `description_repair_eligible`，同时生成 HTML 和 JSON 报告。

`old_invalid` / `new_invalid` 比较的是同一份选中标注在两套规则下的结果。如果已完成部分旧修复，这里会复用；真正原始首轮的失败数另外保存在 `original_first_pass_invalid`，避免混淆。

可以先离线重验再核对旧修复，但如果快照记录了未核清的提交，新的付费修复会被拦住。核对收取完成后，使用另一个新 `--out` 重验，以纳入刚下载的内容。相同 `--out` 始终复用同一快照，不悄悄替换其数据。

### 3. 后台修复剩下的描述错误

```bash
nohup python -B -u dataset/annotate_actions.py repair-descriptions \
  --job runs/actions15-qwen37-selected5000-relaxed-v3 \
  --wait \
  >> /data/repeat_sft/logs/actions15-qwen37-selected5000-relaxed-v3.log 2>&1 < /dev/null &
echo "修复 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-qwen37-selected5000-relaxed-v3.log
```

只有此步骤可能新建付费 Batch，内容是仍需修复的标注 JSON 和精准报错。新规则已通过的样本不会发送。若没有可修复项，会直接结束且不创建 API 客户端。

中断后重复这条 `repair-descriptions` 命令：已下载的回答保留，已有 Batch ID / 不明确提交仍按原有机制核对，不自动重复提交。两轮后仍不合规的记录留给人工检查。不要对新目录执行 `batch`，该命令会明确拒绝重新标注。

## 查看结果

结果根目录：`/data/repeat_sft/runs/actions15-qwen37-selected5000-relaxed-v3/`。

| 文件 | 内容 |
|---|---|
| `report/report.html` | 总报告及逐题页面链接：旧规则失败、重验后失败、实际修复成功、仍失败 |
| `report/summary.json` | 总量、valid/invalid、`revalidation`、`description_repair` 详细计数 |
| `report/revalidation_comparison.jsonl` | 每题旧/新判定、各自报错、来源和旧修复记录 |
| `report/annotations.jsonl` | 新规则下当前合格的完整标注，含原题和完整参考解答 |
| `report/predictions.jsonl` | 全部已返回记录、当前标注、初始错误和修复历史 |
| `report/needs_review.jsonl` | 仍需检查的结构错误、描述错误、缺失或 unresolved |
| `report/description_repair_outcomes.jsonl` | 每题新修复的候选、接受/拒绝原因、最终结果 |
| `setup/imported_results.jsonl` | 重验起点的原始 API 响应快照，文本不改写 |
| `repairs/round-*/` | 新规则下修复请求、平台状态和原始返回，便于恢复 |

报告可以离线随时重建，不调用 API：

```bash
python -B dataset/annotate_actions.py report \
  --job runs/actions15-qwen37-selected5000-relaxed-v3
```

`revalidation.became_valid` 只表示规则放宽后通过的数量；`description_repair.repaired_questions` 才是本次 API 修复成功的数量，两者不会混记。校验通过仍不代表逻辑框架经人工确认。

## 本地离线验证

```bash
python -B -m unittest dataset.tests.test_action_annotation \
  dataset.tests.test_action_annotation_repair \
  dataset.tests.test_action_annotation_revalidate
```

测试使用模拟 API，覆盖规则版本隔离、旧结果复用、只修复必要项、保护步骤结构、中断恢复、提交回执丢失后的收取、拒绝重发完整标注以及原始文件不被覆盖。
