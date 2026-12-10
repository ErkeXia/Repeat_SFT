# Qwen3.7-plus：30 条试标注与 5,000 条文件 Batch 标注

入口：`dataset/annotate_actions.py`。只调用千问 API，不需要 GPU、vLLM、模型权重或重新下载数据。

**已经跑完 5000 条、希望取消 `start_quote` 校验并将 `desc` 放宽到 50 词：使用 [复用已有标注并重新校验、修复](QWEN_ACTION_REVALIDATION.md)。** 该流程单独创建 `relaxed-v3` 结果，复用旧响应，下面的 v1/v2 规则和旧任务保持可复现。

默认使用 2026-12-10 确认的新 prompt（v2），在新附件基础上仅修改两点：取消 10 步硬上限，明确保留逻辑转折优先；输出格式直接引用前面的完整示例。三个 few-shot 的动作划分沿用附件。

- `dataset/prompts/actions15-qwen37-v2/system_prompt.txt`
- 新附件修改前 SHA256：`bb6ce58052786eb9a4da73d66a9af57e8baffcfee5c8f6cbef3335b17f0ad369`
- `user_prompt.txt` 使用你指定的模板，填入完整 `question` 与 `response`。
- `dataset/configs/qwen37_actions.json`：`qwen3.7-plus`、`enable_thinking=true`、思考预算 4096、`max_tokens=8192`、temperature=0.2、top_p=0.95。这些预算是本次实现的默认选择；需要调整时先改配置，再创建新目录，两阶段使用相同配置。不会裁剪输入。
- Base URL：`https://maas.qianwenaiapi.com/compatible-mode/v1`。
- API key 不保存在配置、请求文件或运行快照中；只读取 `QIANWEN_API_KEY` 环境变量。
- 新输出要求 `segments` 与 `steps` 一一对应、ID 连续；`start_quote` 为原文中 4–8 个词的连续引用，位置严格递增。至少 3 步，无硬上限。无法支持 3 步时可返回 `unresolved` 和两个空列表。
- v1 prompt 和旧任务仍可读取，旧任务沿用原来的 schema。**新 prompt 必须创建 v2 新目录**；向旧任务执行 `batch` 或 `report` 不会替换其冻结 prompt，也不会自动为旧任务开启修复。

30 条试标注与 5,000 条标注是两个独立命令，不会在试标注结束后自动启动大任务。建议先查看试标注报告。

## 1. VM 准备

在 VM 的仓库根目录执行 `git pull` 后：

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs /data/repeat_sft/venvs
python3 -m venv /data/repeat_sft/venvs/qwen-annotation
source /data/repeat_sft/venvs/qwen-annotation/bin/activate
python -m pip install -r dataset/requirements-annotation.txt
```

可以直接使用已有环境安装这个轻量依赖；独立环境可以避免影响训练和 vLLM 的依赖。

填 key，以下交互输入不回显，也不把 key 写入 shell 命令历史：

```bash
read -rsp 'Qianwen API key: ' QIANWEN_API_KEY; echo
export QIANWEN_API_KEY
```

若希望保存在 VM 本地文件：将 `dataset/qianwen.env.example` 复制为 `dataset/.qianwen.env`，填入双引号之间的空位，再执行 `source dataset/.qianwen.env`。私有文件已加入 `.gitignore`，示例文件中的 key 保持空白。新终端需要重新设置环境变量。

先确认两份已有数据可读：

```bash
ls -lh dataset/math-cot-20k/calibration/actions15-250-v1/gold.jsonl
ls -lh /data/repeat_sft/artifacts/math-cot-pass4-selected5000-s42/samples.jsonl
```

第一份随仓库提供；第二份是此前在 VM 导出的 5,000 条**清理后的参考解答**，不要传入 `responses.jsonl`（那是 Base 生成的四次尝试）。

## 2. 固定抽取 30 条，然后试标注

准备阶段只读本地文件，不调用 API，不需要 key：

```bash
python -B dataset/annotate_actions.py prepare-pilot \
  --out runs/actions15-qwen37-pilot30-s42-v2
```

从 250 条中排除 prompt 的三道示例（row 20144、13140、13883），按 question_id 排序后用 seed=42 无放回抽 30 条。抽样及完整题目、解答、旧参考标注保存到 `setup/`，请求消息不含该题旧标注。

```bash
nohup python -B -u dataset/annotate_actions.py pilot \
  --job runs/actions15-qwen37-pilot30-s42-v2 \
  --concurrency 2 \
  >> /data/repeat_sft/logs/actions15-qwen37-pilot30-s42-v2.log 2>&1 < /dev/null &
echo "PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-qwen37-pilot30-s42-v2.log
```

这里使用实时 streaming Chat Completions；保存平台返回的 `reasoning_content`，但只从最终 `content` 提取标注 JSON。每道完成后立即保存并刷新报告。

报告：

```text
/data/repeat_sft/runs/actions15-qwen37-pilot30-s42-v2/report/report.html
/data/repeat_sft/runs/actions15-qwen37-pilot30-s42-v2/report/summary.json
```

下载整个 `report/` 目录后打开 `report.html`，逐题链接在 `report/samples/`。只下载首页会缺少逐题页面。

“命中率”的口径：

| 指标 | 含义 |
|---|---|
| `automated_valid_rate_received` | 已收到的结果中，JSON、字段、标签、步数、词数、已知禁词等自动检查通过比例；`unresolved` 可以是格式合格 |
| `resolved` | 自动检查通过且 `status=ok` 的题数；这不是人工确认正确的题数 |
| `agreement.exact_rate_received` | 动作序列完全一致题数 / 已收到结果题数；非法输出、unresolved 也在分母内 |
| `agreement.exact_rate_resolved` | 动作序列完全一致题数 / 可比较的有效标注题数 |
| `mean_normalized_edit_similarity_resolved` | 有效标注平均 `1 - Levenshtein 距离 / max(参考步数, 预测步数)` |
| `alignment_confusion.csv` | 编辑距离对齐后的动作混淆，包含缺步和多步；是诊断，不是严格逐原文步骤分类准确率 |

`pending` 不算错，也不计入已收到结果的分母；必须确认 `received=30` 再比较完整试验。旧校准集来自早先动作映射，定义和分步粒度可能与本次 prompt 不同，尚未逐条人工重审。报告衡量**与旧标注的一致性**，不能直接当成独立人工金标准准确率。`desc` 的语义、是否忠实原文、动词形式、彻底去名词化仍需阅读逐题页面；不把措辞不完全相同判错，也不调用另一个模型自动充当裁判。

## 3. 准备 5,000 条文件 Batch

确认试标注效果后执行：

```bash
python -B dataset/annotate_actions.py prepare-batch \
  --source artifacts/math-cot-pass4-selected5000-s42/samples.jsonl \
  --out runs/actions15-qwen37-selected5000-v2
```

检查恰好 5,000 条、question_id 无重复、question/response 完整。使用所有 5,000 条；若包含 few-shot 中的题目，只记录 overlap，不因测试排除规则丢掉生产数据。每题一条请求，同一个 system prompt 原文加你的 user prompt。

默认每文件至多 500 条、48,000,000 字节，按 UTF-8 实际大小分片。具体文件数和大小会打印并写入 `setup/manifest.json`。每个分片使用真正的 `/files` + `/batches` 流程；不会回退成 5,000 次实时调用。

```bash
nohup python -B -u dataset/annotate_actions.py batch \
  --job runs/actions15-qwen37-selected5000-v2 \
  --wait \
  >> /data/repeat_sft/logs/actions15-qwen37-selected5000-v2.log 2>&1 < /dev/null &
echo "PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-qwen37-selected5000-v2.log
```

每 60 秒查询一次。每个远端分片到达终态后下载结果及错误文件、更新报告。远端任务完成不等于所有模型输出格式合格；以 `resolved`、`invalid`、`unresolved`、`pending` 为准。

**这条 `batch --wait` 命令会自动衔接描述修复**：等首轮全部分片终态且结果下载完成后，收集结构合格、`status=ok`、仅描述规范不合格的题目，再通过文件 Batch API 请求修复。不会重新标注全部 5,000 条。

每条修复请求包含上一次模型输出的完整 JSON 和逐步骤的精准报错，例如 step 2 中出现 `quadratic`、`denominator`，或 step 4 实际 23 词、要求 12–22 词。只允许改报错步骤的 `desc`；程序逐字段核对 `segments`、action、步骤编号／数量／顺序、status、reason 和原本合格的 desc，任何越界修改都会被拒绝并保留证据。允许调整词数，只须仍在 12–22 词范围内。

默认 `description_repair_max_rounds=2`：一轮修复后仍有描述问题，再发一次当前 JSON 和剩余报错；结构被改坏的候选不会用于覆盖或继续修改，下一轮仍从上一个结构合格版本出发。两轮后未通过的留在待检查列表，不无限重试。这个上限在 prepare 时冻结；设为 0 可关闭。也可对当前命令加 `--no-description-repair`，先只收取首轮结果。

JSON 损坏、缺少 segments、锚点不匹配、action 非法、API 错误和截断响应不进入描述修复；原样保留供单独处理。自动规范检查覆盖已知禁词、词数、公式／数字、叙述者引用、单句标点等；描述语义是否保持、裸动词语法、未列出的专业用词仍须人工抽查。

结果目录：

```text
/data/repeat_sft/runs/actions15-qwen37-selected5000-v2/
  setup/                       配置、prompt、完整样本、JSONL 请求、代码副本及哈希
  batch_state/                 上传 file_id、batch_id、状态、下载哈希
  downloads/part-*/output.jsonl 原始成功响应（保留 content、reasoning_content、usage 等）
  downloads/part-*/error.jsonl  原始 API 错误（如果有）
  events.jsonl                 状态历史
  repairs/round-01/            第一轮描述修复的冻结输入、文件 Batch ID、原始响应与独立报告
  repairs/round-02/            第二轮（仍需修复时才准备）
  repairs/status.json         有限轮次修复完成状态；不表示剩余错误为零
  report/report.html          总报告，链接每道题
  report/summary.json         数量、合格率和返回的 token 用量
  report/predictions.jsonl     所有已返回结果、验证问题、完整题目和解答
  report/annotations.jsonl     合格且 status=ok 的标注；保留题目、解答、ID、动作与描述
  report/needs_review.jsonl    缺失、非法输出、unresolved 或需人工检查的记录
  report/description_failures_initial.jsonl 首轮描述不合格题目、原 JSON、精确报错与是否可修复
  report/description_repair_outcomes.jsonl 逐题修复结果、每轮候选、被拒绝的改动与剩余问题
  report/samples/*.html        逐题完整原文与结果
```

5,000 条没有本地人工逐步标签，因此这一步报告完成率、格式和待审查项，不虚构分类正确率。输入文件中 system prompt 每行重复，体积主要来自文本；这个流程不生成模型 checkpoint，适合现有 1 TB 数据卷。

报告首页直接显示首次未通过、其中描述规范未通过、修复成功和仍有描述错误的题数。`summary.json` 中对应 `description_repair`：

| 字段 | 统计口径 |
|---|---|
| `initial_invalid` | 首轮已返回响应中自动校验失败的题数，包括结构、API 和描述错误；未返回另列 `initial_missing` |
| `initial_description_failed` | 首轮能解析到描述且发现规范错误的题数，可能同时有结构错误 |
| `initial_description_only_failed` | 仅描述有错、可进入自动修复的题数 |
| `initial_structural_or_api_failed` | 结构或 API 有错的题数，不作为描述修复请求 |
| `attempted_questions` | 已收到至少一次修复响应的不同题数 |
| `repaired_questions` | 通过描述修复后，最终完整自动校验通过的不同题数；两次修复仍只计一题 |
| `remaining_description_failed` | 当前所选版本仍有描述规范错误的题数 |
| `remaining_description_only_failed` | 当前仅描述失败的题数；上限耗尽后留待检查 |
| `rejected_structure_changes` | 因改动受保护字段而被拒绝的修复响应次数 |

原始 `downloads/` 始终保留。`predictions.jsonl` 额外保存 `initial_annotation`、`initial_validation_errors`、`initial_raw_file`、`repair_history`；`annotations.jsonl` 使用最终合格版本。逐题 HTML 可逐项查阅首次输出、修复历史与最终选用版本。任何“修复成功”均指自动校验通过，不代表逻辑框架经过人工确认。

## 4. 中断、恢复、重判与失败重试

- **30 条实时试标注**：重新运行同一条 `pilot --job ...` 命令，跳过已保存的完整响应。未完成流式请求的 chunks 留在 `attempts/`，该题会重新调用。重复启动同一目录会被锁拦住。
- **文件 Batch**：重新运行同一条 `batch --job ... --wait`，复用已保存 file_id / batch_id，继续查状态与下载。**停止本地轮询或 VM 关闭不会取消平台上的 Batch**；如需取消远端执行，请在千问平台取消对应 batch_id。
- **描述修复中断**：重新运行同一条 `batch --job ... --wait` 会接着处理原来的修复子任务，已成功的题目不会再次送入下一轮。只继续修复可运行下面的命令；它要求首轮各分片已到终态并下载完毕。
- **只更新报告，不调用 API**：`python -B dataset/annotate_actions.py report --job runs/actions15-qwen37-pilot30-s42-v2`，大任务同理。
- **重新调用试标注中的失败项**：`pilot --job ... --retry-failed`。先归档旧响应，再重试非法输出与 unresolved。不会为了让分数好看自动反复调用。
- **更改 prompt、模型或生成参数**：使用新输出目录。已有任务只使用 `setup/` 冻结的配置；不会混用新旧设置。

```bash
nohup python -B -u dataset/annotate_actions.py repair-descriptions \
  --job runs/actions15-qwen37-selected5000-v2 --wait \
  >> /data/repeat_sft/logs/actions15-qwen37-selected5000-v2.log 2>&1 < /dev/null &
```

不要与同一目录的 `batch` 同时启动。若描述修复子任务的提交状态不明确，按下文同样的 `--adopt` 方法核对，`--job` 指向 `runs/actions15-qwen37-selected5000-v2/repairs/round-01`（或日志中的实际轮次）；绑定并收取后，再恢复上面的父任务命令。

提交发生网络中断时，服务器可能已经创建了任务。程序保存提交意图，恢复后先按 input_file_id 与任务名查询匹配；找不到明确结果时停下来，而不是重复提交。可以稍后重跑，或在平台查到 batch_id 后绑定：

```bash
python -B dataset/annotate_actions.py batch \
  --job runs/actions15-qwen37-selected5000-v2 \
  --adopt part-0001=batch_实际ID --wait
```

仅在确认平台没有创建该分片任务后，可用 `--retry-submission part-0001` 明确重提。文件上传响应丢失可能留下一个未使用的文件，但不会因此重复创建付费推理任务。

所有分片终态并下载、描述修复结束后，如仍需重新标注结构错误／缺失／unresolved 等条目，可以另建文件 Batch。此命令会读取已合并的修复结果并跳过已修复成功的题目：

```bash
python -B dataset/annotate_actions.py retry-batch \
  --job runs/actions15-qwen37-selected5000-v2 \
  --out runs/actions15-qwen37-selected5000-v2-retry1

nohup python -B -u dataset/annotate_actions.py batch \
  --job runs/actions15-qwen37-selected5000-v2-retry1 --wait \
  >> /data/repeat_sft/logs/actions15-qwen37-selected5000-v2-retry1.log 2>&1 < /dev/null &
```

重试完成后合并报告和合格标注，原始响应均保留：

```bash
python -B dataset/annotate_actions.py report \
  --job runs/actions15-qwen37-selected5000-v2 \
  --retry-job runs/actions15-qwen37-selected5000-v2-retry1
```

可重复传 `--retry-job`，按父任务到子任务的顺序排列。报告记住这些来源；同一题选用后续合格结果，所有原始版本仍在各自目录。汇总的 usage 是当前选中结果的用量，不是含失败／重试的账单总额。

## 5. 本地验证与接口依据

```bash
python -B -m unittest dataset.tests.test_action_annotation dataset.tests.test_action_annotation_repair -q
```

测试使用伪造 API，覆盖固定抽样与示例排除、原文一致性、分片大小、thinking 流式字段、恢复、乱序响应对齐、丢失提交响应后的核对、非法输出、报告、重试合并。无本地实际付费调用；VM 首次试标注会检验账号权限和服务端响应。

接口依据：[千问文件 Batch 文档](https://platform.qianwenai.com/docs/developer-guides/text-generation/batch)、[思考模式文档](https://platform.qianwenai.com/docs/developer-guides/text-generation/thinking)。Batch 的 `enable_thinking` 和 `thinking_budget` 位于每行 JSON 的 `body` 顶层；实时 SDK 调用则通过 `extra_body` 传递。
