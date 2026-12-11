# 对最终剩余 invalid 重新做一次 annotation

重新标注结束后，如果希望将剩余的**禁词问题送去修复、数字／公式问题重新标注**，使用[错误分流入口](ROUTE_INVALID_ACTIONS.md)，其结果会继续合并到完整 valid/invalid 集合。

入口：`dataset/reannotate_invalid_actions.py`。从已经结束的两轮禁词修复任务取出全部 `invalid_annotations.jsonl`，把每题的**原题和完整参考解答**重新发送给 Qwen 做 annotation。每题一个文件 Batch 请求，不附带旧 annotation 或旧报错，不做描述修复、不追加第二轮标注。

旧 valid 的 annotation 原样保留，新标注通过后加入新的合并 valid 集。所有仍 invalid 的题目都写明本次失败原因，保留旧记录、新回复、平台返回的思考内容及 API 元数据。新输出使用独立目录，旧报告和合集不修改。

## 使用的 prompt 和规则

- System prompt：[actions15-qwen37-relaxed-v3/system_prompt.txt](prompts/actions15-qwen37-relaxed-v3/system_prompt.txt)。沿用 v2 的完整 15 类定义、区分规则、三个参考轨迹和示例中的 action/desc；只把输出要求对齐到已确认的宽松规则。
- 不要求 `segments` / `start_quote`；新 prompt 的示例省略它们。若模型仍返回 segments，按现行规则忽略其中引用的校验。
- desc 非空、最多 50 个按空白分隔的词；允许 `the problem`；保留禁词、数字/公式、单句等现行检查。
- 新生成的步骤数和 action 可变化，因为这是重新标注，不使用修复任务的字段保护限制。
- 每个正常 annotation 至少 3 步，优先保留真实逻辑转折，不硬性限制最大步数。无法支持足够结构的输入可返回 unresolved，但会进入 invalid 并保留原因。

User prompt 仍为：

```text
Annotate the following single reference solution according to the system instructions. Output ONLY the raw JSON object.

[Question]
{question}

[Reference Solution]
{response}
```

模型仍为 `qwen3.7-plus`，默认 thinking on、budget 4096、max_tokens 8192、temperature 0.2、top_p 0.95；使用原来的千文平台地址和 `QIANWEN_API_KEY`。`--thinking on/off` 开关保留，off 是否被平台接受由模型能力决定，不自动切换模式。

## 在 VM 运行

先完成两轮修复：源任务 `exports/manifest.json` 必须为 `complete: true`、`pending_total: 0`。程序会自动检查；如果仍有 pending，会在发送 API 请求前停止。`--source` 使用完整任务根目录，不是单个 JSONL 或 report 目录。

把本地新增代码 push，在 VM `git pull` 后激活原来的 `qwen-annotation` 环境，并确认环境变量 `QIANWEN_API_KEY` 已设置。无需 GPU 或下载模型。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/reannotate_invalid_actions.py run \
  --source runs/actions15-forbidden-two-pass-v1 \
  --out runs/actions15-invalid-reannotate-v1 \
  --thinking on --wait \
  >> /data/repeat_sft/logs/actions15-invalid-reannotate-v1.log 2>&1 < /dev/null &
echo "重新标注 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-invalid-reannotate-v1.log
```

保留 `--wait`，程序会查询、收取全部响应并完成最终合并。默认每个 Batch 文件最多 500 道，每 60 秒查询一次。

只想先看会重新标注多少题、检查实际 prompt 和请求，可以把 `run` 换成 `prepare`，并去掉 `--wait`。此阶段完全离线。之后执行上面的 `run` 复用同一输出目录。

## 输出及失败原因

默认根目录：

```text
/data/repeat_sft/runs/actions15-invalid-reannotate-v1/
```

| 文件 | 内容 |
|---|---|
| **`exports/valid_annotations.jsonl`** | 旧 valid + 这次重新标注通过的完整合集 |
| `exports/new_valid_annotations.jsonl` | 仅本次新增 valid |
| **`exports/invalid_annotations.jsonl`** | 本次仍 invalid 的题目、原题/解答、旧记录、新 annotation/完整回复、每项精确失败原因 |
| `exports/pending_annotations.jsonl` | 尚未取得最终结果的题目；完成后为空 |
| `exports/manifest.json` | 合集完整性标记、valid/invalid/pending 数量及文件哈希 |
| **`report/report.html`** | 总数、新增 valid 数，以及每道 invalid 的具体原因、完整参考解答和完整新回复；可单独下载阅读 |
| `report/summary.json` | 汇总数量、来源分类及各类失败涉及题数 |
| **`report/invalid_reasons.txt`** | 每道仍 invalid 的题号和逐项原因，方便直接阅读 |
| `report/reannotation_index.csv` | 本次重新标注题目的逐题状态、错误类型及原因 |
| `report/predictions.jsonl` | 本次所有被重新标注的题目，含成功/失败/等待、完整新回复和旧 invalid 记录 |
| `setup/samples.jsonl` | 全部选中的旧 invalid 记录快照；不会把旧错误发给模型 |
| `setup/previous_valid.jsonl` | 原 valid 文件快照 |
| `setup/system_prompt.txt`、`user_prompt.txt`、`requests/` | 实际使用的 prompt 和全部请求 |
| `setup/config.json`、`manifest.json`、`code/` | 配置、输入哈希、代码版本及快照，不保存 API key |
| `batch_state/`、`downloads/`、`events.jsonl` | 任务 ID、状态、全部原始 output/error 文件、网络重试等记录 |

每个 invalid 都有 `invalid_reasons`（可读说明）和 `failure_details`（结构化报错）；禁词和描述错误注明 `step_id`、实际词或词数。原因包括 JSON/字段/action/步骤 ID 错误、禁词、词数、数字/公式、单句、禁止叙述表达、异常结束/截断、API 错误、unresolved、Batch 终止后缺失响应。

错误类别可以重叠，例如一句描述既有禁词又有数字。同一题只在 invalid 集计数一次。还在等待的条目单列 pending，不提前当作失败。

新通过的条目使用 `acceptance_group: reannotated_valid`，旧 valid 保留原来的来源类别。`source_run` 指明条目中相对证据路径所属的任务；旧条目继续指向旧任务，新条目指向本次任务。原 annotation 文本、步骤和原题/解答保持原值。

最终保证题目 ID 不重复、无遗漏，且 `valid_total + invalid_total = 5000`（默认总量）。自动通过代表当前规则通过，不代表逻辑框架已经人工确认。

## 恢复和网络异常

中断后重复相同命令、使用同一个 `--out`，复用已提交的 Batch 和下载结果；即使新标注仍是禁词问题，也不会自动追加修复或新标注请求。完整结束后再次运行只重建合并结果。

新入口对状态查询和结果下载的临时连接/超时/限流/服务器异常最多尝试 4 次，间隔 2、4、8 秒。这里只重试读取操作，**不会因此重复创建 Batch**。超过次数仍失败时保留状态，之后可以恢复。

提交阶段丢失响应时，沿用已有的 Batch ID / 输入文件核对机制；不盲目重复提交。若需要人工接回平台任务，可使用 `--adopt part-0001=BATCH_ID`；仅在确认平台未创建任务后使用 `--retry-submission part-0001`。停止 VM 进程不等同于取消平台任务。

运行已停止时可纯离线重建报告与合集：

```bash
python -B dataset/reannotate_invalid_actions.py report \
  --out runs/actions15-invalid-reannotate-v1
```

本功能新增独立入口和 prompt，不改动旧两轮修复程序及其冻结输入；新增代码 pull 到 VM 后，旧任务仍可按原命令恢复。

离线测试（模拟 API，不产生费用）：

```bash
python -B -m unittest dataset.tests.test_action_reannotation
```
