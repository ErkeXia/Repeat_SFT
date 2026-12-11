# 5000 题的结构向量与情境向量

向量完成后，可继续运行[结构向量 Ward 切分扫描](STRUCTURE_WARD_SCAN.md)，比较 t=36–50 下样本数大于 100 的簇数。

入口：[embed_sample_views.py](embed_sample_views.py)，后台启动脚本：[run_sample_embeddings.sh](run_sample_embeddings.sh)。沿用先前的 **`Qwen/Qwen3-Embedding-4B`、BF16、SDPA、最后一个非 padding token pooling**；每个向量独立做 L2 归一化，保存为完整 2560 维 float32。

采用与旧动作 embedding 相同的直接文本编码方式，不额外添加检索指令或聊天模板。实现参考 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-4B#transformers-usage)。

## 两种输入

**结构文本**：一题的全部 annotation 步骤按原顺序拼成一个完整字符串，每步占一行，格式固定为：

```text
Step 1 | Action: Strategy Selection & Setup | Description: 原来的第一步描述
Step 2 | Action: Constraint Formulation & Substitution | Description: 原来的第二步描述
...
```

每题对这段完整文本编码一次，得到一个结构向量。序号、action 标签、desc 和步骤顺序均保留；不将单步向量取平均，也不把同名 action 合并。

**情境文本**：从最终完整 valid 合集中按 `question_id` 取该题的 **`question` 字段原文**，不修改其中空白和标点。只编码题干，不加入 response、参考推理、最终答案、annotation 或额外指令。题干本身已有的选项和已知条件属于原题，仍保留。

两个向量使用同一个模型实例、同一权重 commit 和同一种 pooling，分别归一化；不会把两种文本拼成一条输入。

## 数据来源与对应关系

- 精简 annotation：`artifacts/actions15-final5000/annotations.jsonl`。
- 原题来源：`runs/actions15-final-two-v1/exports/valid_annotations.jsonl`。
- 数据量默认 5000。源任务必须 complete，且 invalid/pending 均为零。
- 程序检查源文件哈希、题号唯一性、两边题号集合一致，以及每题精简 annotation 与最终 valid 步骤完全相同。
- 输出顺序以精简 annotation 文件为准，原题按题号匹配；不会假定两个文件恰好同序。

首次准备后，把实际输入文本、annotation、题号、配置和代码冻结到新任务的 `setup/`。不在新任务中复制参考解答。原数据和旧 embedding 任务都保持原样。

## 在 VM 运行

本地 push、VM pull 后，在仓库根目录执行。使用**之前跑 Qwen3-Embedding 的 GPU 环境**；启动脚本默认选仓库 `.venv/bin/python`，也兼容原来的 `ACTION_PYTHON_BIN`。不要误用只安装了 API 客户端的 annotation 环境。新程序不增加依赖，沿用原环境中的 torch、transformers、huggingface-hub 和 numpy。

如之前的 embedding 环境在其他位置，可指定：

```bash
export EMBEDDING_PYTHON_BIN=/实际GPU环境/bin/python
```

准备数据时可先加 `--stage prepare` 离线核对输入；它不加载模型，也不连接 Hugging Face。正式运行如下：

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_sample_embeddings.sh \
  --annotations artifacts/actions15-final5000/annotations.jsonl \
  --source-run runs/actions15-final-two-v1 \
  --embedding-run runs/actions-250-qwen3-4b-ward-v1 \
  --out runs/actions15-sample-embeddings-v1 \
  >> /data/repeat_sft/logs/actions15-sample-embeddings-v1.log 2>&1 < /dev/null &

echo "Embedding PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-sample-embeddings-v1.log
```

`--embedding-run` 是**之前动作向量／Ward 聚类的任务根目录**，程序读取其 `embedding/job.json` 并沿用同一个模型 commit。若旧目录使用了不同名字，请替换该参数。它复用的是权重版本，5000 题的两种文本仍会重新编码。

如果没有旧任务目录，可以改用 `--revision 原来的40位模型commit`。两者都不传时，会在 VM 将 `main` 解析为一个固定 commit，但这不保证等于旧实验当时的版本。模型缓存沿用 `/data/repeat_sft/.cache/huggingface`（已有显式 HF_HOME 时沿用它）；只有 VM 会按需读取或下载模型。

## 长度与显存

- `--batch-size 16`：每个保存批次最多 16 题，沿用旧实验的默认批量。
- `--max-batch-tokens 8192`：单次 GPU 前向的 padding 后 token 预算；遇到较长文本时，将该批次分成更小的子批次，保持原样本顺序。
- **这不是截断长度**。单条文本超过批量预算时，会单独完整编码，不拆分其步骤、不取子段均值。
- `--max-tokens 32768`：每条完整文本的默认长度上限，同时受实际模型 context 上限约束。先对全部两种输入做 token 检查，再加载模型权重；超长时写入 `embedding/length_errors.jsonl` 并停止，不截断。
- 模型只加载一次：先处理结构向量，再处理情境向量。若需要降低默认预算，可在首次启动时设置较小的 `--batch-size` / `--max-batch-tokens`。同一输出目录的参数被冻结，改变参数使用新目录。

日志中的 `TOKENIZE structure/context` 是检查长度；`EMBED structure/context` 是编码并保存向量，计数单位都是**题目**。

## 输出与恢复

默认根目录：`/data/repeat_sft/runs/actions15-sample-embeddings-v1/`。

| 文件 | 内容 |
|---|---|
| **`structure_embeddings.npy`** | `(5000, 2560)` float32；每题完整有序步骤的 L2 单位向量 |
| **`context_embeddings.npy`** | `(5000, 2560)` float32；每题原始题干的 L2 单位向量 |
| **`sample_index.jsonl`** | 每行的 `matrix_row`（从零起）、`question_id`、原数据 row_index、步骤数和两种输入 token 数 |
| `summary.json` | 模型 commit、维度、输入长度统计、向量范数范围及软件版本 |
| `complete.json` | 两份矩阵均已完成的标记、文件哈希 |
| `setup/inputs.jsonl` | 每题实际 structure_text、context_text、annotation 与题号，可回查所有输入 |
| `setup/inspection.jsonl` | 前三题的实际输入，供快速人工检查 |
| `setup/plan.json`、`setup/code/` | 输入哈希、全部设置和实际运行代码快照 |
| `embedding/job.json` | 固定模型 commit、pooling、版本和计算配置 |
| `embedding/structure_tokens.jsonl`、`context_tokens.jsonl` | 实际完整 token ID 输入 |
| `embedding/structure/chunks/`、`context/chunks/` | 分批保存的归一化向量及完整性标记，用于恢复 |

**两个矩阵的同一行对应同一道题**，通过 `sample_index.jsonl` 查询。两份最终矩阵合计约 98 MiB；批次缓存另存一份，另有文本和 token 文件。

中断后重复同一命令、使用同一个 `--out`。已经提交完成的批次会校验并跳过，只补未完成部分。若结构向量已完成而情境向量未完成，结构批次不会重算。恢复使用原输入、模型 commit 和代码快照；未完成任务的软件版本也必须保持一致。

如果 GPU 编码全部保存后在合并阶段停止，可以将原命令加上 `--stage assemble`，只从批次组装最终矩阵，不加载模型。`complete.json` 出现且校验通过，才表示两种矩阵都完成。

## 读取示例

```python
import json
import numpy as np
from pathlib import Path

root = Path('/data/repeat_sft/runs/actions15-sample-embeddings-v1')
assert (root / 'complete.json').exists(), '尚未完成'
structure = np.load(root / 'structure_embeddings.npy', mmap_mode='r')
context = np.load(root / 'context_embeddings.npy', mmap_mode='r')
with (root / 'sample_index.jsonl').open(encoding='utf-8') as f:
    index = [json.loads(line) for line in f]

i = 0
print(index[i]['question_id'], structure.shape, context.shape)
print(np.linalg.norm(structure[i]), np.linalg.norm(context[i]))
# structure[i] 和 context[i] 对应 index[i]['question_id']。
```

本地验证只使用模拟 tokenizer 和合成向量，不下载模型、不跑真实 GPU 编码：

```bash
python -B -m unittest dataset.tests.test_sample_embeddings
```
