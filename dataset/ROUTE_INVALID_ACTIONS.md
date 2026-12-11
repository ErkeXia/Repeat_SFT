# 剩余错误分流：禁词修复，数字／公式重新标注

如果分流后只剩 row 3437 和 row 17333 的数字／禁词问题，可使用[最后两题专项修复](FINAL_TWO_ACTION_REPAIR.md)。它读取本任务的完整导出，只修指定 desc，并生成逐步前后对照。

入口：`dataset/route_invalid_actions.py`。输入是已完成的 `reannotate_invalid_actions.py` 任务根目录，例如 `runs/actions15-invalid-reannotate-v1`。程序读取全部 valid/invalid 导出，重新检查当前回复，然后执行：

| 当前情况 | 本次处理 |
|---|---|
| 只有 `forbidden_terms` | 使用现有定向修复 prompt；最多两轮。第一轮后仍然只有禁词问题的才进入第二轮 |
| 有 `formula_or_number`，同时可能有禁词或其他描述问题 | 使用现有完整 annotation prompt，把原题和完整参考解答发送一次，重新划分步骤和标注 |
| API、结构、截断、缺失回复等问题，或不属于上述两类的描述问题 | 保留为 invalid，并记录具体原因 |
| 原来 valid 的记录 | 保留 annotation 原文，合并进新合集 |

两条处理路径互斥，**数字／公式优先**。报表中 25 个 `forbidden_terms` 和 4 个 `formula_or_number` 可能重叠，不能直接认为是 29 道题。实际人数以本程序输出的 `ROUTES` 和 `report/summary.json` 的 `route_counts` 为准。

本次路由按开始时的错误固定：修复若新引入数字或结构问题，会留在 invalid；重新标注若仍出现禁词，也留在 invalid。不会在两条路径间反复调用模型。

## VM 运行

本地 push、VM pull 后，在工程根目录执行。源任务必须已结束且 `pending_total=0`；程序会核对文件哈希、身份和全量覆盖，不会重跑原有 valid。

```bash
source /data/repeat_sft/venvs/qwen-annotation/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
test -n "${QIANWEN_API_KEY:-}" || { echo '请先设置 QIANWEN_API_KEY'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/route_invalid_actions.py run \
  --source runs/actions15-invalid-reannotate-v1 \
  --out runs/actions15-invalid-routed-v1 \
  --thinking on --wait \
  >> /data/repeat_sft/logs/actions15-invalid-routed-v1.log 2>&1 < /dev/null &
echo "分流处理 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-invalid-routed-v1.log
```

如果之前重新标注任务用了别的目录，只替换 `--source`。`--out` 使用独立目录，旧任务和报告保持原样。

使用文件 **Batch API**、`qwen3.7-plus`；默认 thinking on、thinking_budget 4096、max_tokens 8192、temperature 0.2、top_p 0.95，沿用千文平台地址及 `QIANWEN_API_KEY`，不在文件中保存密钥。可以传 `--thinking off`；不自动切换模型或模式。无需 GPU 或下载模型。

禁词修复沿用 [现有修复 prompt](prompts/actions15-delex-repair-v1/system_prompt.txt)，只允许修改被标记的 desc，保护步骤数、step_id、action、未标记的 desc。重新标注沿用 [宽松版完整 prompt](prompts/actions15-qwen37-relaxed-v3/system_prompt.txt) 和 user prompt，不发送旧 annotation 或错误，允许重新划分步骤。校验仍不要求 start_quote，desc 非空且最多 50 词，允许 `the problem`。

想先离线检查分流人数和实际请求，把 `run` 改为 `prepare`，去掉 `--wait`。它会生成初始两组请求并输出统计，不提交 API。之后用原 `run` 命令继续。

## 输出

默认任务目录：`/data/repeat_sft/runs/actions15-invalid-routed-v1/`。

| 文件 | 内容 |
|---|---|
| `exports/valid_annotations.jsonl` | **全量 valid 合集**：之前 valid + 本次修复或重新标注通过的记录 |
| `exports/new_valid_annotations.jsonl` | 仅本次新增 valid |
| `exports/invalid_annotations.jsonl` | **全部剩余 invalid**，逐题保留原因、原题/参考解答、前次记录、完整新回复和处理历史 |
| `exports/pending_annotations.jsonl` | 仍在等待的题目，完成后为空 |
| `exports/manifest.json` | 完整性标记、总数和导出哈希 |
| `report/report.html` | 合并统计、每道本次处理题目的前后 annotation、每轮完整 content / reasoning_content / API 返回和报错 |
| `report/summary.json` | 路由人数、各阶段状态、新增 valid、最终 valid/invalid/pending 和错误分类数量 |
| `report/invalid_reasons.txt` | 剩余 invalid 的逐题原因 |
| `report/routing_index.csv` | 本次处理题目的路径、状态、修复轮次、重新标注次数和原因 |
| `report/predictions.jsonl` | 本次剩余集合的完整处理记录，包含成功、失败和等待 |
| `setup/` | 原有 valid、原 invalid、分流决定、实际 prompts/config、来源哈希及代码快照 |
| `stages/repair-01/`、`stages/repair-02/` | 禁词修复请求、Batch ID、原始 output/error 文件及事件 |
| `stages/annotation-01/` | 数字／公式重新标注请求及全部 Batch 证据 |

只在有对应样本时创建阶段。原有 valid 保留来源类别；新通过的分别标为 `repaired_valid` 或 `reannotated_valid`，并记录本次 route。

最终检查 **valid + invalid = 5000**（默认总量），每个题号恰好出现一次。运行期间 pending 单列；各错误类别按题统计，可能重叠。规则通过不等同于人工确认语义或步骤划分正确。

## 中断恢复

重复同一命令、使用同一个 `--out` 即可恢复。保存的 Batch ID 和原始下载文件会复用；两条初始路径都会先提交，再收取结果。仅禁词的第二轮须等第一轮全部结果收齐后才会提交。已全部完成时再运行，只根据保存结果重建报告。

状态查询和下载的临时连接、超时或服务器错误会按现有逻辑重试，超过次数则退出并保留状态；**不会因查询失败而重复创建付费 Batch**。提交时若丢失响应，会先核对已有远端任务。需要手动接回任务时，选项写成 `--adopt repair-01/part-0001=BATCH_ID`；仅在平台确认没有任务后使用 `--retry-submission repair-01/part-0001`。阶段名也可以是 `annotation-01` 或 `repair-02`。

程序停止时可离线重建当前报告：

```bash
python -B dataset/route_invalid_actions.py report \
  --out runs/actions15-invalid-routed-v1
```

本次新增独立入口，未修改旧的标注、修复及校验 Python 文件，因此不会改变旧任务的恢复配置。

离线测试（仅模拟 API，不产生费用）：

```bash
python -B -m unittest dataset.tests.test_action_error_routing
```
