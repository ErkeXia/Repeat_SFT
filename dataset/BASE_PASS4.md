# 随机 10,000 道清理后的数学题：Base pass@4

旧任务遇到 `Unparseable reference answer: '丙'` 时，使用[文本答案修复与续跑入口](BASE_PASS4_REPAIR.md)。
新建任务默认采用 v2 判分并在 GPU 推理前预检查全部参考答案；已有任务继续使用各自冻结版本。
数学判分超时后退出的旧任务，使用[超时恢复入口](BASE_PASS4_TIMEOUTS.md)；新建任务默认将超时项留待单独重试，继续其他题目。

从清理成功的 Math-CoT-20k 中，按**清理后完整 response 的字符数 5,000–30,000（包含两端）**筛选，
按规范化题目 `question_id` 去重，再用 seed=42 均匀无放回抽取 10,000 道题。
字符包含空格、换行、think 标记、最终答案和 LaTeX 文本，不等于 token；本实验不使用固定字符/token 换算。
同题多条合格解答保留原行号最小的一条；同题短答案冲突则整题排除并记录。
原清理中的待检查样本不进入抽样。其他清理标记保留，不额外按难度、来源、高低似然或题型筛选。

这是对训练来源题目的 Base 解题能力探测；没有额外剔除旧训练集、holdout 或 benchmark 重合项，不能作为独立的泛化 benchmark。
未来拿结果挑训练数据时，应另外做评测去重。

## 推理配置和指标

- 模型：`Qwen/Qwen3-4B-Base`，从 `--base-run` 读取固定 revision 和原 tokenizer。**不加载任何 LoRA/checkpoint adapter**。
- 默认沿用 `configs/generation.json`：temperature=0.6、top-p=0.95、top-k=20，每次最多 8,192 个新 token。
- vLLM 0.11.0、BF16，并发 8 个请求；每题四次独立采样全部执行，不提前跳过已答对的题，不提供前次回答/判分反馈。
- 默认 100 题一批，共 100 批、40,000 条回答。分批用于判分、报告和内存控制；GPU 并发仍为 8。
- Base 引擎在整趟推理中只初始化一次，每批完成后用 CPU 子进程判分，再继续下一批。报告最多加载一批完整回答。
- 使用原题的 `messages`；参考答案和清理解答只用于判分、存档和展示，不拼入提示词。
- 每条回答保存完整文本、生成 token IDs、seed、长度、停止原因；独立的判分文件保存提取结果、正确性和对应回答哈希。
- 最终答案抽取沿用 `recipe/grading.py`；v2 对中文等文本标签做完整文本匹配，数学表达式继续使用 math-verify 0.8.0。
  未闭合的 `<think>` 不当作最终答案；截断也可能答对，截断与正确性分别统计。
  判分超时不会记作答错：保存为待判项后继续；其他判分异常保存错误记录后停止。已生成的回答无需重新生成。

**主指标 pass@4 = 四次中至少一次判对的题数 / 已完成四次判分的题数。**
报告同时记录：首次采样正确率、全部尝试的正确率、每题答对 0/1/2/3/4 次的分布，及 pass@1/2/3 的组合估计。
后者按每题 `1 - C(4-c,k)/C(4,k)` 计算后平均，其中 `c` 是四次中答对次数。
因此 pass@1 使用四次结果估计单次成功率，不等同于只看第一次回答的正确率；累计前 k 次成功率另存为 `first_k_success_rate`。
部分报告只统计四次判分齐全的题，明确展示完成数和待完成数，不能将其当成完整 10,000 题结果。

## 1. 准备抽样包（本地或 VM，纯 CPU）

仓库根目录执行：

```bash
python -B -u dataset/prepare_base_pass4.py
```

默认读取 `dataset/math-cot-20k/processed/first-correct-v1`，输出
`dataset/math-cot-20k/processed/base-pass4-10000-s42`。
只需要 Python 标准库，不读取模型或联网下载数据。包内有完整选中解答 `samples.jsonl`、题目面板 `panel.jsonl`、
选中行号 `selection.json` 和哈希/种子/来源记录 `manifest.json`。重复相同命令会核验并复用，参数不同则拒绝覆盖。

**processed 目录已被 Git 忽略，git push/pull 不会传输抽样数据。** 两种可行方式：

1. 把本地 `base-pass4-10000-s42` 整个目录用 SFTP 上传至 VM 的
   `/data/repeat_sft/artifacts/math-cot-pass4-10000-s42`；无需上传原始全集或 records.jsonl。
2. 若 VM 已有清理结果，在 VM 执行：

```bash
python -B -u dataset/prepare_base_pass4.py \
  --cleaned-dir /实际位置/first-correct-v1 \
  --out /data/repeat_sft/artifacts/math-cot-pass4-10000-s42
```

长度筛选对象是参考解答；本次让模型从题目自由生成，**不是给定参考解答前缀测拟合/似然度**。

## 2. VM 推理与判分

沿用现有独立 vLLM 环境。默认路径为 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`；
如果不同，设置 `VLLM_PYTHON_BIN`。无需 Docker。数据盘仍用原来的 `/data` 1000G volume。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_base_pass4.sh \
  --selection artifacts/math-cot-pass4-10000-s42 \
  --base-run runs/random-lora-s42 \
  --out runs/math-cot-base-pass4-10000-s42 \
  >> /data/repeat_sft/logs/math-cot-base-pass4-10000-s42.log 2>&1 < /dev/null &
echo "评测 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/math-cot-base-pass4-10000-s42.log
```

`--base-run` 只用于取得 Base 的版本和 tokenizer，并不会评测该 run 训练后的模型。
相对 `--selection`、`--base-run` 和 `--out` 路径都相对于 `/data/repeat_sft`。
`--prepare-only` 可先冻结输入/代码并检查完整性，不加载模型。准备时要求输出盘至少 20 GiB 可用；
这是预留检查，不是实际结果大小的精确预测。实际剩余磁盘空间仍以 VM 的 `df -h /data` 为准。

建议在第一次正式跑之前，用新抽样包与新输出目录做一个 8 题、32 次生成的 VM smoke：

```bash
python -B dataset/prepare_base_pass4.py --cleaned-dir /实际位置/first-correct-v1 \
  --size 8 --out /data/repeat_sft/artifacts/math-cot-pass4-smoke
bash dataset/run_base_pass4.sh --selection artifacts/math-cot-pass4-smoke \
  --base-run runs/random-lora-s42 --out runs/math-cot-base-pass4-smoke
```

## 3. 停止、恢复和中途报告

用 `kill -TERM PID` 停止最外层评测进程；不要用 `tail -f` 界面的 Ctrl+C 代替停止后台任务。
每次生成、每次判分都立即落盘，未结束请求恢复后重做。相同命令、相同输出目录会自动恢复，**不需要 `--resume`**。
不要同时启动同一任务两遍；目录锁会阻止冲突。

每完成 100 题的生成和判分，自动更新累计报告。停止后可以只对当前批次已生成的回答判分：

```bash
bash dataset/run_base_pass4.sh \
  --selection artifacts/math-cot-pass4-10000-s42 --base-run runs/random-lora-s42 \
  --out runs/math-cot-base-pass4-10000-s42 --stage grade --allow-partial
```

`--stage generate` 只生成；`--stage grade` 只判分；`--stage report` 根据已有逐批判分汇总重新生成累计报告。
`--stage retry-timeouts --grading-timeout 60` 只在 CPU 重试超时待判回答，每次操作上限 60 秒。
全部推理完成后若还有超时，正常退出并报告待判数量，只有全部评分明确后才写入 `complete.json`。
上述阶段均保留原始回答；后两种阶段不加载 GPU。所有模式仍使用冻结的配置和代码，换抽样/采样参数请新建实验目录。

## 结果

默认输出 `/data/repeat_sft/runs/math-cot-base-pass4-10000-s42/`：

```text
setup/selection/                     冻结的 10,000 题及完整参考解答
setup/plan.json                      实际模型版本、配置、种子、代码与文件哈希
setup/code/                          本次代码快照；续跑沿用
runtime/                            实际提示词 token、模型/引擎配置和运行环境
progress.json                       当前批次和阶段
report/report.html                  累计正确率，链接每批的完整回答
report/summary.json                 pass@1–4、首次正确率、输出行为、完成数
report/questions.csv                每题正确次数、首次答对尝试编号、参考长度、答案页面位置
report/questions.jsonl              逐题与逐次判分详情
batches/batch-0001/generation/responses.jsonl   原始回答、生成 token、seed、停止原因
batches/batch-0001/grades/graded.jsonl          独立判分记录
batches/batch-0001/report/report.html           100 道题的原题、短答案、参考解答和四次完整回答
```

每批至多读取 400 条回答，不把 40,000 条长回答及 token 数组一起载入内存。
网页也按批次拆分，避免生成一个无法打开的超大 HTML。
没有修改现有训练、四 benchmark 或 test@3 的行为。

离线测试：`python -B -m unittest dataset.tests.test_base_pass4 -v`。
本地测试使用合成引擎和小数据；真实 GPU 性能与 vLLM 运行在 VM smoke 中确认。

2026-12-04 已在本地准备默认抽样包：长度合格 17,408 条，去重后 17,392 题，随机选中 10,000 道不同题目。
选中参考回答长度为 5,000–29,997 字符，平均 13,891.5 字符；完整抽样包约 162.55 MiB。
已验证所有题目的四个采样种子各不相同。此次未在本地加载模型或运行真实推理。
