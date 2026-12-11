# 最后两题专项修复：数字与禁词

入口：[repair_final_two_actions.py](repair_final_two_actions.py)。独立 prompt：[actions15-final-two-v1/system_prompt.txt](prompts/actions15-final-two-v1/system_prompt.txt)。

程序只处理用户报告中的两道题，按 question_id 核对，不靠文件顺序：

| row_index | question_id | 允许改写的 desc |
|---|---|---|
| 3437 | `7006bb7c0e63210536dc0b31a55d2efa5e2319cefaa14639bfdee7ec3973d252` | 第 1、2 步，分别含数字 `1`、`2` |
| 17333 | `3ea10260899f84fcfbbb046e7ea6b834ded6ffc33439d039f9eb539cd3ea7e71` | 第 1–4 步：`algebraic`、`modulo` 和数字 `1`、`2` |

输入是完成后的 `runs/actions15-invalid-routed-v1`，不需要上传 `invalid_reasons.txt`。程序在 VM 读取两题的实际 annotation、原题和完整参考解答，并重新核对上述报错。若剩余题号、错误或源文件已变化，会在调用 API 前停止，避免修错版本。

## 修复方式

- 把现有 annotation、精确报错、每题单独的指引，以及原题和参考解答作为上下文发给 Qwen。
- 数字若是关系／案例编号，用可区分的结构引用表达；若是具体数值，描述它在推导中的作用。Prompt 明确禁止机械删数字或把具体常数拼成英文来绕过检查。
- `algebraic` 和 `modulo` 按原句操作改成合适的中性描述，保留约束、分类、排除、验证等逻辑作用；不强行套用固定替换句。
- 模型只返回 `{"edits": [{"step_id": 1, "desc": "..."}]}`，其中必须恰好覆盖允许改写的步骤。JSON 的 step_id 保留数字，禁止数字的限制只作用于 desc。
- 程序将新 desc 填入原 annotation。步骤数、顺序、action、其他 desc、status 和已有 segments 原样保留；不重新划分步骤。多余字段、缺失／重复／多余 ID 都不接受。
- 使用原有校验：desc 非空且最多 50 词、单句、禁词／数字／公式检查；允许 `the problem`，不要求 start_quote。不会放宽校验来让这两题通过。

这里只剩两题，使用**普通流式 Chat Completions API**逐题调用，每题一次，不创建文件 Batch。默认仍为 `qwen3.7-plus`、thinking on、thinking_budget 4096、max_tokens 8192、temperature 0.2、top_p 0.95。保留 `--thinking on/off`、`--thinking-budget`、`--max-tokens`，无模型或模式自动切换。

## VM 命令

本地 push、VM pull 后，在工程根目录执行。沿用原来的 `QIANWEN_API_KEY` 环境变量，不把 key 写入文件。

```bash
source /data/repeat_sft/venvs/qwen-annotation/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
test -n "${QIANWEN_API_KEY:-}" || { echo '请先设置 QIANWEN_API_KEY'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/repair_final_two_actions.py run \
  --source runs/actions15-invalid-routed-v1 \
  --out runs/actions15-final-two-v1 \
  --thinking on \
  >> /data/repeat_sft/logs/actions15-final-two-v1.log 2>&1 < /dev/null &
echo "专项修复 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-final-two-v1.log
```

不需要 `--wait`：普通请求会直接等待流式回复。想先离线查看实际 prompt 和上下文，把 `run` 换成 `prepare`；然后执行相同 `run` 命令即可。

## 结果与恢复

结果根目录：`/data/repeat_sft/runs/actions15-final-two-v1/`。

| 文件 | 内容 |
|---|---|
| **`report/report.html`** | 两题逐步骤的原 desc / 新 desc 对照，实际请求、完整回复、平台返回的 reasoning_content、校验结果、原题和完整参考解答 |
| `report/summary.json` | 原 valid、本次通过数及最终 valid/invalid/pending 数量 |
| `report/predictions.jsonl` | 两题完整处理记录、原标注、新候选和原始 API 返回 |
| `report/step_changes.jsonl` | 逐步骤变动及前后错误 |
| `report/invalid_reasons.txt` | 剩余失败的具体原因 |
| **`exports/valid_annotations.jsonl`** | 旧 valid + 本次通过的记录；两题都通过时应有 5000 条 |
| `exports/new_valid_annotations.jsonl` | 仅本次修好的题目 |
| `exports/invalid_annotations.jsonl` | 本次仍失败的记录及原因 |
| `exports/pending_annotations.jsonl` | 还未取得最终回复的题目 |
| `setup/` | 原始输入、完整实际请求、prompt、配置、来源哈希及代码快照 |
| `raw/`、`attempts/` | 完整 API 回复、原始流片段和失败记录 |

自动通过只说明满足现行规则；报告中的逐步对照用于进一步核对语义是否保留。源任务和旧合集不会被修改。

中断后用同一命令和同一个 `--out` 继续。已有完整响应的题目会跳过，未完成的流式请求需要重新调用，其已收取片段仍保留在 attempts 中。已保存的失败回复也不会被自动覆盖或自动重试；保留原因供进一步判断。

程序停止时可以离线重建报告：

```bash
python -B dataset/repair_final_two_actions.py report \
  --out runs/actions15-final-two-v1
```

本次没有改动既有的 Batch、分流或校验程序。离线测试不调用真实 API：

```bash
python -B -m unittest dataset.tests.test_final_two_actions
```

## 单独导出 5000 条纯 annotation

全部 5000 条 valid 后，运行下面的纯离线导出，不需要 API key 或 GPU：

```bash
python -B dataset/export_action_annotations.py \
  --source runs/actions15-final-two-v1 \
  --out artifacts/actions15-final5000/annotations.jsonl
```

输出文件是 `/data/repeat_sft/artifacts/actions15-final5000/annotations.jsonl`，每行一题，只有两个顶层字段。题号沿用原 `question_id`；`annotation` 是步骤列表，每步只含 `step_id`、`action`、`desc`：

```json
{"question_id":"原来的题号","annotation":[{"step_id":1,"action":"原来的 action","desc":"原来的描述。"}]}
```

所有步骤、描述和顺序原样复制。脚本检查源合集完整性、文件哈希、5000 个唯一题号和步骤字段；不复制题目文本、参考解答、segments 或处理历史。重复执行会复用内容相同的导出，内容不同则停止，源任务保持原样。
