# Math-CoT 5000 题的领域与主题标注

在 A100 所在的 VM 上运行。Qwen3.7-Plus 文件 Batch API 负责推理，VM 只读写文件、提交请求、查询进度与生成报告。可以和 GPU 推理同时跑。API 可能产生费用。脚本不会启动训练、下载模型或修改训练数据。

## 1. 检查题库与环境

将新增脚本同步到 A100 后，在 Bash 里执行。默认读取新版训练实验保留的完整 5000 题池，覆盖原始 40 个结构簇。不会只取前 32 簇、核心 60% 或四组 320 题。

```bash
cd /workspace/Repeat_SFT
export REPEAT_SFT_ROOT=/data/repeat_sft
export REPEAT_SFT_VAST=1
ROOT="$REPEAT_SFT_ROOT"
POOL="$ROOT/runs/structure-fps-endoftext-320x30-s42/bundle/pool/samples.jsonl"
wc -l "$POOL"
mkdir -p "$ROOT/logs" "$ROOT/venvs"
ENV="$ROOT/venvs/qwen-annotation"
PY="$ENV/bin/python"
if [ ! -x "$PY" ]; then python3.12 -m venv "$ENV"; fi
"$PY" -m pip install -r dataset/requirements-annotation.txt
"$PY" -c 'import openai; print(openai.__version__)'
```

如果缺少默认文件，也可以用原始筛选出的 `artifacts/math-cot-pass4-selected5000-s42/samples.jsonl`。在每次运行 `pilot` 时加上 `--source artifacts/math-cot-pass4-selected5000-s42/samples.jsonl`。相对路径以 `REPEAT_SFT_ROOT` 为起点。脚本会核验题目总数、题号、原始行号和题干哈希。两份数据的题干一致时，抽样与分类输入一致。

## 2. 先预览，再提交 200 题

下面这条命令在本机准备请求，**不会调用 API**，也不需要密钥。

```bash
"$PY" -B -u dataset/annotate_math_topics.py pilot --prepare-only
JOB="$ROOT/runs/math-topics-pilot200-s42"
cat "$JOB/setup/system_prompt.txt"
head -n 1 "$JOB/setup/samples.jsonl"
```

题库按 `question_id` 排序，从有可用题干的记录中以 seed 42 无放回抽 200 题。每题一次独立请求。用户消息只放 `question`，不会带入 `messages`、参考答案、推理、结构标注、簇号、分数或难度。Batch 的 `custom_id` 仅用于对齐乱序回包。

题干清理采用启发式规则，去除明显的 Answer、Solution、Hint 等附加段落。清理过的题会保留原始 `question` 并标记复核。图示只按题干文字处理，脚本不会下载图片。清理后没有题干的记录不发给模型，全量报告会把它们单列为 `no_question`。

确认预览后，通过环境变量提供密钥。密钥只需在当前终端设置一次，请勿写入 Git、日志或启动命令。

```bash
if [ -z "${QIANWEN_API_KEY:-}" ]; then
  read -rsp 'QIANWEN_API_KEY: ' QIANWEN_API_KEY
  echo
fi
export QIANWEN_API_KEY
LOG="$ROOT/logs/math-topics-pilot200-s42.log"
nohup "$PY" -B -u dataset/annotate_math_topics.py pilot >> "$LOG" 2>&1 < /dev/null &
echo "试标 PID=$!"
tail -n 30 -f "$LOG"
```

默认提交一个文件，使用 `qwen3.7-plus`，关闭 thinking，temperature 设为 0，max_tokens 设为 512。沿用 `dataset/configs/qwen37_actions.json` 中的平台地址和文件 Batch 连接参数。每 60 秒查询一次状态，默认等到平台任务终止并下载回包。按 Ctrl+C 退出上面的 tail 只会停止查看日志。

## 3. 逐题检查

下载 `/data/repeat_sft/runs/math-topics-pilot200-s42/report/report.html` 就可以离线查阅。点击领域或主题筛选，支持搜索原始行号、题号、题干和理由。先查需复核的题，再从各主要领域抽看普通题，尤其关注概率与计数、方程与整数方程、函数与函数方程、几何与三角函数的边界。200 题中有些小类可能不出现。

| 任务目录下的文件 | 用途 |
| --- | --- |
| `setup/plan.json` 和 `setup/config.json` | 抽样种子、题库指纹、模型配置、标签表、文件校验值 |
| `setup/samples.jsonl` 和 `setup/requests/` | 选中题目与真实提交内容 |
| `batch_state/`、`events.jsonl`、`downloads/` | 每批 ID、状态查询与平台原始回包 |
| `report/summary.json` | 已分类、待回收、失败、需复核及各领域主题数量 |
| `report/annotations.jsonl` | 已分类的题号、行号、主标签、备选标签、简短理由和复核标记 |
| `report/results.jsonl` | 全部样本的题干与逐题结果，含失败原因 |
| `report/needs_review.jsonl` | 模型不确定、存在备选、Other、输入异常或请求失败的记录 |

七个领域和 25 个主题见 `dataset/math_topics.py`。每题只计一个主主题，一级领域按编号映射。备选主题不参与计数。Other 是合法分类。请求失败、输出不合规与题干缺失单列。报告中的已分类比例反映输出可用性，分类准确率需要人工核对。

## 4. 确认试标可用后再做全量

试标不会自动触发全量。只有在认可本轮标签规则并愿意复用成功结果后，再执行以下独立命令。

```bash
LOG="$ROOT/logs/math-topics-5000-s42.log"
nohup "$PY" -B -u dataset/annotate_math_topics.py full \
  --pilot runs/math-topics-pilot200-s42 >> "$LOG" 2>&1 < /dev/null &
echo "全量 PID=$!"
tail -n 30 -f "$LOG"
```

全量目录为 `/data/repeat_sft/runs/math-topics-5000-s42/`。脚本验证题库、抽样、提示词及配置一致后，复用试标中成功返回的标签，包括标记为需复核的有效标签。若 200 题全成功且所有题都有可用题干，只需再发 4800 个请求，每文件最多 500 题。试标失败的题会随全量再提交一次。加 `--prepare-only` 可先检查复用数和新增请求数。若要改提示词，先用新的 `--out` 做新一轮试标，旧目录继续使用当时保存的请求。

## 5. 离线修复 JSON 转义错误

全量标注结束后，可以用原始 Batch 回包恢复报 `Invalid \escape` 的记录。保留原任务的 `setup/`、`batch_state/`、`downloads/` 和 `report/results.jsonl`。脚本只用 Python 标准库，不调用 API、不需要密钥或 GPU，也不改写原任务。

在 A100 上执行。下方采用这次完成日志中的实际路径。如果这台机器的任务目录位于 `/data/repeat_sft`，按第一节设置存储根目录即可。

```bash
cd /workspace/Repeat_SFT
export REPEAT_SFT_ROOT=/workspace/data/repeat_sft
python3 -B dataset/repair_math_topic_escapes.py
```

加 `--dry-run` 可只预览结果，不写文件。默认读取 `runs/math-topics-5000-s42`，输出到独立的 `runs/math-topics-5000-s42-repaired-v1`。使用 `--source`、`--out` 可以更换路径。相同输入重复执行会校验已保存的结果。

程序按每条回包的 `custom_id` 关联题目，只在 JSON 解码器指出的非法转义位置补一个反斜杠，再用原来的主题、备选标签、复核标记和理由校验规则检查。合法转义保持原样。如果修复后的理由含控制字符，会标记为需复核。原有有效标注、缺少题干的题和其他错误保持原状。不能从原回包可靠恢复的标签不会被猜测填入。

| 修复目录下的文件 | 内容 |
| --- | --- |
| `report/report.html` | 全部题目的更新报告，可筛选“已离线修复” |
| `report/summary.json` | 更新后的统计，含 `offline_repair` 修复前后对比 |
| `report/escape_repairs.jsonl` | 每条候选记录的原回复内容、修复文本、插入位置、结果和失败原因 |
| `report/remaining_unlabeled.jsonl` | 修复后仍未分类的题，包括 `no_question` |
| `report/annotations.jsonl` | 全部已分类的主标签和理由 |
| `report/results.jsonl` | 含所有题目和状态的完整结果，供矩阵脚本读取 |

用修复后的结果生成新矩阵，沿用上面的存储根目录。

```bash
python3 -B dataset/structure_domain_matrix.py \
  --results runs/math-topics-5000-s42-repaired-v1/report/results.jsonl \
  --out artifacts/structure-domain-32x6-s42-repaired-v1 \
  --print-tables
```

## 6. 直接用原始标注结果生成 32 × 6 结构簇与领域矩阵

在 A100 上执行。只需要 Python 标准库，无需 API 密钥、GPU 或虚拟环境。

```bash
cd /workspace/Repeat_SFT
REPEAT_SFT_ROOT=/data/repeat_sft REPEAT_SFT_VAST=1 \
  python3 -B dataset/structure_domain_matrix.py --print-tables
```

程序从 `runs/structure-fps-endoftext-320x30-s42/bundle/pool/samples.jsonl` 读取原结构簇，从 `runs/math-topics-5000-s42/report/results.jsonl` 读取所有标注状态。按 `question_id` 关联和核对原始行号。5000 题中如果仍有 `pending`，程序会提示剩余数量，等标注完成后再运行即可。

保留原 Ward 40 簇中按题量排名前 32 的完整簇，编号为 `t040-c001` 到 `t040-c032`。包含每簇核心 60% 以外的题目。每个有效主标签计一次，包含已分类但建议复核的题目。备选标签不计入。Other、空题干、格式错误、API 错误和缺失回包都排除在占比分母之外。

默认输出在 `/data/repeat_sft/artifacts/structure-domain-32x6-s42/`。

| 文件 | 内容 |
| --- | --- |
| `counts.csv` | 每簇各领域题数，行名后只有六列领域 |
| `row_percent.csv` | 各领域题数除以本簇六个领域的总题数，再乘 100，数值 25 表示 25% |
| `report.html` | 可单独下载的两张热力图，悬停查看题数和百分比 |
| `coverage.csv` | 原簇大小、实际分母、每种排除原因的题数 |
| `summary.json` | 输入文件、校验值、总体计数和分母为零的簇 |

当某一簇没有有效主标签，占比在 CSV 中留空，在报告中显示为 —。可用 `--pool` 指定同一题库的轻量文件 `pool/verification.jsonl`。若后续修复了标注，使用 `--results` 指定更新的完整结果和 `--out artifacts/structure-domain-32x6-s42-v2` 另存新版。

## 中断与恢复

重新连接后按第一节设置路径与 Python，重新导出密钥，再次执行同一条启动命令。沿用原有 `--out` 与参数。已有批次会接着查询或下载，已收齐的任务可离线重建报告。切换到新的输出目录会创建新任务。远端已接收的 Batch 在本地进程退出后仍可能继续运行。

如果提交时断线，脚本会先尝试找回平台任务。状态不明确时不会自动重复提交。平台已接受且已知 ID 时，可在原命令末尾加 `--adopt part-0001=BATCH_ID`。只有在平台确认该文件完全没有创建任务时，才可使用 `--retry-submission part-0001`。

若只想重新生成报告，待原进程退出后执行以下命令，不需要密钥。

```bash
"$PY" -B dataset/annotate_math_topics.py report --out runs/math-topics-pilot200-s42
```
