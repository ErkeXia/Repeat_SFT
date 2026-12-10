# 仅禁词样本：抽 30 道测试新的描述修复 prompt

要把同一 prompt 用于全部仅禁词题目、最多两轮文件 Batch 修复并合并所有 valid/invalid，使用 [FORBIDDEN_REPAIR_ALL.md](FORBIDDEN_REPAIR_ALL.md) 中的 `dataset/repair_forbidden_all.py`。

入口：`dataset/repair_forbidden_pilot.py`。它直接读取已完成的 5000 条父任务报告，允许 `the problem` 后重新检查，导出所有**仅存在 forbidden_terms 错误**的题目，再用固定 seed 随机抽取 30 道试修复。也可以读取之前导出的 `actions15-selected5000-allow-problem-v1` 目录。

原始标注、旧修复请求、旧报告不修改，不查询旧 Batch，不重新标注 5000 道题。本次 30 道使用 streaming Chat Completions，默认并发 2；不会自动把其余候选送去修复。此入口使用新的 prompt 和 steps-only 协议，旧的 `annotate_actions.py` 文件 Batch 任务仍按其原协议运行。

## Prompt 与校验

完整新 prompt：[`prompts/actions15-delex-repair-v1/system_prompt.txt`](prompts/actions15-delex-repair-v1/system_prompt.txt)。相对提供的草稿，改动如下：

- 沿用当前规则：描述非空、最多 50 个按空白分隔的词，无 12 词下限；允许 `the problem`。
- 替换词只是依语境选择的建议，不能机械替换后改变含义，例如不能把所有 fractional 直接等同为 non-discrete。
- 明确保留条件、依赖、暂定/确定程度和检查范围，不补写推理，不重新切分或改 action。
- 原 steps 和精准报错作为数据发送；模型只返回 `{"steps": [...]}`，不要求 `status`、`segments`、`start_quote` 等字段。

输入必须只有 `forbidden_terms` 错误。混有字数、数字/公式、叙述者表达、单句、JSON、API、截断、受保护字段变更等问题的题目不进入候选池。

输出解析后，把原有顶层字段（含已有 segments）原样接回，再做完整校验。只有被列出的步骤的 desc 可改；step 数量/顺序/ID/action 及未报错 desc 的任何变化都拒绝。即使新文本没有禁词，也不能绕过这项保护。失败候选仍保留在报告。

这只是自动规范校验，**不能证明语义和逻辑框架保持正确**。动词起句、禁词表以外的领域词和语义保真仍需人工看报告。

## VM 上运行

先 `git pull`，激活之前装有 `openai` 的环境；继续使用环境变量 `QIANWEN_API_KEY`。无需 GPU、模型或新数据下载。默认仍是 `qwen3.7-plus`、原千文平台地址、temperature 0.2、top_p 0.95、thinking budget 4096、max_tokens 8192。

下面一条命令完成筛选、抽样、30 道修复和报告：

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/repair_forbidden_pilot.py run \
  --source runs/actions15-qwen37-selected5000-recheck-v1 \
  --out runs/actions15-forbidden-repair30-s42-thinking-on-v1 \
  --count 30 --seed 42 --thinking on \
  --thinking-budget 4096 --max-tokens 8192 \
  >> /data/repeat_sft/logs/actions15-forbidden-repair30-thinking-on-v1.log 2>&1 < /dev/null &
echo "修复 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-forbidden-repair30-thinking-on-v1.log
```

如果已经做过取消 `the problem` 的离线整理，可把 `--source` 换成 `artifacts/actions15-selected5000-allow-problem-v1`。相同题目池和 seed 会选中同一批题；准备好后不要在同一个输出目录切换来源路径。

只想先看候选数量、抽中了哪些题、实际 prompt：把 `run` 换成 `prepare`，其余参数相同；这一阶段完全离线。之后用 `run` 复用同一个目录即可。如果不足 30 道，程序报告实际数量并停止，可显式减小 `--count`；上限为 30。

关闭 thinking 的命令示例（使用新的输出目录）：

```bash
python -B -u dataset/repair_forbidden_pilot.py run \
  --source runs/actions15-qwen37-selected5000-recheck-v1 \
  --out runs/actions15-forbidden-repair30-s42-thinking-off-v1 \
  --count 30 --seed 42 --thinking off --max-tokens 8192
```

`--thinking off` 显式发送 `enable_thinking=false`，不发送 thinking_budget；不是仅隐藏思考内容。先用选中的第一道题尝试请求，成功接受参数后再并发其余题目。

注意：[官方错误码文档](https://www.alibabacloud.com/help/en/model-studio/error-code) 指出 `qwen3.7-plus` 可能只允许 `enable_thinking=true`。你使用的第三方兼容平台是否支持 off，需要以实际返回为准。若收到 HTTP 400/401/403/404/422，保存错误并停止，不自动改为 on 或换模型；不会把参数拒绝当成一次成功的非 thinking 实验。修正模式/配置后使用新 `--out`。

## 结果位置

默认示例根目录：

```text
/data/repeat_sft/runs/actions15-forbidden-repair30-s42-thinking-on-v1/
```

| 文件 | 内容 |
|---|---|
| `setup/eligible_pool.jsonl` | 全部仅有禁词错误的候选，含完整问题、参考解答、原 annotation、具体报错和旧来源信息 |
| `setup/samples.jsonl`、`setup/selected_ids.json` | 抽中的 30 道完整记录与题号清单 |
| `setup/system_prompt.txt`、`setup/requests.jsonl` | 本次实际使用的 system prompt，以及每题全部请求内容 |
| `setup/config.json`、`setup/manifest.json`、`setup/code/` | thinking/生成配置、输入哈希、随机种子、候选数量、规则、代码版本和快照，不保存 API key |
| **`report/report.html`** | 单文件完整报告：逐步骤前后对照、原始/剩余报错、保护检查、全文回复和模型返回的思考内容；可单独下载 |
| `report/summary.json` | 候选数、选中数、已返回、通过、仍失败、等待、错误类型涉及题数等 |
| `report/predictions.jsonl` | 全部 30 道当前状态，完整原 annotation、候选、返回正文和 reasoning_content、usage、停止原因、校验及 API 记录 |
| `report/step_changes.csv` / `.jsonl` | 每个步骤的修改前后、词数、是否允许修改、具体错误 |
| `report/repaired_annotations.jsonl` | 本次通过自动校验的完整标注，含原题和参考解答；不会覆盖或自动合并到旧可用集 |
| `report/needs_review.jsonl` | 未通过或尚未返回的选中题目 |
| `raw/` | 每题 API 返回记录，含完整 content 和 reasoning_content（如果平台返回） |
| `attempts/<id>/<attempt>/chunks.jsonl` | 原始流式返回的全部片段；出错或中断前收到的片段也保留 |

每道返回就更新报告；失败、截断和改了不该改的字段也显示完整候选。CSV/JSONL 中的 `position` 指步骤列表中的位置；准确返回字段可在 before/after 或原始回复中查看。汇总错误类型可以重叠，不应直接相加当作总失败题数。

## 中断、续跑和只重建报告

重复相同 `run` 命令即可恢复：已有最终 raw 文件的题目（包括失败结果）不重发；中断时尚未完整保存的请求会重新发出，旧流片段留在 attempts。这类被中断请求可能已在平台计费，程序不能保证服务端撤销。

本试跑每题只尝试一次，不自动循环修复、重试 API 错误或修复整个候选池。想换 prompt、thinking 或其他配置做另一次试跑，使用新的输出目录；同一来源和 seed 保持同一批题。代码和输入变动也不会混入现有试跑。

停止进程后可以纯离线重建报告，不需要 key：

```bash
python -B dataset/repair_forbidden_pilot.py report \
  --out runs/actions15-forbidden-repair30-s42-thinking-on-v1
```

本地回归测试只使用模拟 API：

```bash
python -B -m unittest dataset.tests.test_forbidden_repair_pilot \
  dataset.tests.test_action_annotation dataset.tests.test_action_annotation_repair \
  dataset.tests.test_action_annotation_revalidate dataset.tests.test_partition_action_annotations
```
