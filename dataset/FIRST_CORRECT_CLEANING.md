# 全集清理：在首次匹配参考答案的 boxed 后停止

入口：[clean_first_correct.py](clean_first_correct.py)。在 CPU 上读取本地 Parquet 或 JSONL，
不加载模型，不联网下载模型、tokenizer 或数据。不修改原始数据、原来的 high/low 200 条编辑版或已有实验。

## 运行

在仓库根目录，使用已安装项目依赖的 Python 环境：

```bash
python -B -u dataset/clean_first_correct.py
```

默认输入 `dataset/math-cot-20k/raw/Math-CoT-20k.parquet`，默认输出
`dataset/math-cot-20k/processed/first-correct-v1/`。输出较大，已加入 Git ignore；上传代码后在 VM 重跑即可。
也支持 `--source /实际位置/数据.parquet --out /data/repeat_sft/artifacts/first-correct-v1`。
输入 JSONL 可使用原始 Math-CoT 字段，或项目现有训练 JSONL 的字段。

只安装 CPU 清理需要的依赖也可以：

```bash
python -m pip install pyarrow 'math-verify[antlr4_13_2]==0.8.0'
```

先检查少量样本：

```bash
python -B -u dataset/clean_first_correct.py --limit 100 --out dataset/math-cot-20k/processed/first-correct-smoke
```

中断后重复原命令并加 `--resume`。每条完成后落盘；只重做最后未提交的一条。
已完成的目录也可以用 `--resume` 检查完成状态。源文件、代码、依赖或选项变化时，应换输出目录，避免混用规则。
同一输出目录有进程锁，不能同时启动两份。正常情况下不要手动编辑输出文件。

## 清理规则

1. 按原文顺序解析 `\boxed{...}` / `\fbox{...}`，支持嵌套分式、转义大括号；跳过空盒子模板。
2. 与数据集的短答案 `answer` 比较。先做排版归一化，再用与评测同版本的 `math-verify` 做数学等价判断，
   因而 `1/2` 与 `0.5`、等价代数表达式可匹配；数值比较继承该判分器的容差。不会用“字符串包含”把 `12` 当成 `2`。
3. 取首次匹配到的 boxed；保留此前文字、该答案以及它所在句子的必要尾部，如单位、`+C`、公式闭合符和标点。
   删除其后的重新思考、验证、重复解答和原来的重复 final answer。
4. 如果答案在 `<think>` 内，把包含它的结论句移到 `</think>` 后；最终维持一对 think 标签和一个 Final Answer 标题。
   **不添加停止思考的提示句**，也不另写推理。如果正确答案前有未匹配的 boxed，它们仍保留在原先的位置并标记。
5. 如果首次匹配出现在原来的 `</think>` 之后，保留此前文字，标记 `matched_box_after_think`。
   不猜测前面某个没有 boxed 的句子是不是更早的正确结论。
6. 未匹配、标签异常、结论句有多个 boxed 等情况进入 `review.jsonl`，保留原文，不擅自选一个子答案。
   每次比较的成功/失败、超时或抛出的异常均有记录；若早期比较超时或抛出异常、稍后成功匹配，会标记首次位置的不确定性。

`--matcher literal` 可以只做排版归一化、禁用符号比较，但覆盖率较低，不能与默认规则混作同一版本。
默认每次符号比较最多 3 秒，`--timeout` 可调整；工作进程隔离也支持 Windows。

这是“按参考答案截尾”的启发式处理，**不是推理正确性证明**。参考答案本身可能不完整，某个中间值也可能碰巧等于短答案。
第一次正确 boxed **之前**的重复或错误推导仍可能存在；遇到多问题目尤其需要人工复核。不同 boxed 文本也可能只是等价写法。

## 结果在哪里

| 文件 | 内容 |
| --- | --- |
| `cleaned.jsonl` | 成功改写的完整题目、提示词、短答案、新回答、来源和原样本身份；新的 sample ID |
| `records.jsonl` | **全部输入行**的原始记录、改写结果或空值、所有 boxed 位置、匹配方法、删尾位置、处理标记；也是恢复账本 |
| `review.jsonl` | 未自动改写的完整原文和原因 |
| `index.csv` | 全部行的索引、状态、来源、标记、原/新字符数、词数和可选 token 数，便于后续筛选 |
| `summary.json` | 完成数量、匹配方法、待检查原因和标记分布、长度变化、导出文件哈希 |
| `preview.html` | 前 12 条成功样本和前 12 条待检查样本的题目、答案、原文与改写对照 |
| `manifest.json`、`code/` | 源数据哈希、实际配置、依赖版本、代码哈希和副本 |

`records.jsonl` 的 `row_index` 是本次输入的零基序号；`source_row_index` 是原数据行号（输入为原始 Parquet 时两者相同）。
`audit` 中字符位置均针对**原始 response**，结束位置不包含该字符。每行有自身哈希，恢复时校验。
旧的 `response_length`、似然度或 `advantage` 留在原始记录中，不作为新回答的指标继承。

## 为后续 5,000 条长度筛选准备

当前不会擅自选 5,000 条，也没有预设“适中”的 token 区间。未指定 tokenizer 时只有字符数/词数，token 列为空。
若 VM 已有 Qwen tokenizer，可以在**新输出目录**计算真实长度，无须 GPU：

```bash
python -B -u dataset/clean_first_correct.py \
  --tokenizer-dir runs/random-lora-s42/tokenizer \
  --out /data/repeat_sft/artifacts/first-correct-tokenized-v1
```

只从本地目录加载，缺文件就报错，不自动下载。仍不加载模型权重。

- `response_tokens`：整个新 response 单独编码的长度（包括 think 标记和 Final Answer，不包括聊天结束符）。
- `reasoning_tokens`：`<think>` 与 `</think>` 之间文本单独编码的长度。
- `supervised_tokens`：按实际聊天模板编码后参与监督的 token 数，包含助手结束符。
- `total_tokens`：按实际聊天模板编码后整个样本的长度。

后续应按这些**改写后**的长度筛选、按 `question_id` 去重、排除 holdout/评测重合，再决定题型配比。
可以优先审查 `earlier_unmatched_boxes`、`matched_box_after_think`、`earlier_match_error_firstness_uncertain` 标记的样本。
原文残留公式符号不成对会标记 `unbalanced_reasoning_math_delimiters`；答案句有“也许”“但是”等限定语会标记 `qualified_answer_tail`。
本程序不会把旧 high/low 排名当成新回答的似然度，若要按新似然度选样，需要重新评分。

## 本地验证

```bash
python -B -m unittest dataset.tests.test_first_correct -v
```

测试包括嵌套 boxed、数学等价与错误匹配、保留结论整句及公式、无匹配保留原文、跨平台 LF 输出、
恢复完整前缀和损坏末行、重复记录与源文件变化拒绝等；不下载数据或模型。

2026-12-04 已在本地已有的 20,480 行原始 Parquet 上完整执行默认清理（未加载 tokenizer）：
20,134 条自动匹配并改写，346 条待检查，其中 329 条为同一句包含多个 boxed、5 条无匹配、12 条公式边界异常。
17 项测试通过；实际强制停止后从已提交的 5,489 条继续完成；20,134 条导出结果的标签结构和末尾 boxed 校验通过。
源文件哈希未变。完整输出约 1,028 MiB，保存在默认输出目录；这些生成文件不随 Git 上传。
这些数量表示自动处理状态，不表示已人工确认所有推导正确。
