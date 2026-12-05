# 抽象动作：Qwen3-Embedding 编码与 Ward 层次聚类

输入为抽取任务生成的 `extracted_250.jsonl`。当前本地文件有 250 题、1,573 个步骤，
动作名统一大小写和空格后有 42 种；实际运行会重新核验输入。

代码不会改写 `open_action` / `desc`，也不会重新抽取或推断是否已经去名词化。
输入先冻结在独立结果目录，评分和聚类不修改原文件。

## 1. 从本地上传

固定 VM 位置：

```text
/data/repeat_sft/artifacts/extracted_250/extracted_250.jsonl
```

等另一个任务完成文件后，在**本地 PowerShell**执行，替换 VM 地址：

```powershell
$vmTarget = "ubuntu@你的VM公网IP"
$localExtracted = "D:\data_recipe_research\dataset\math-cot-20k\processed\random-250-from-pass4-s42\extracted_250.jsonl"

ssh $vmTarget "mountpoint -q /data && mkdir -p /data/repeat_sft/artifacts/extracted_250"
if ($LASTEXITCODE -ne 0) { throw "请先确认 /data 已挂载且目录可写" }
scp $localExtracted "${vmTarget}:/data/repeat_sft/artifacts/extracted_250/extracted_250.jsonl"
if ($LASTEXITCODE -ne 0) { throw "上传失败" }
```

如果 SSH 使用密钥或特殊端口，按你平时登录方式给 ssh/scp 增加对应参数。无需上传原数学题、原推理全文或模型。

输入结构直接兼容现有文件：

```json
{"id":"原样本ID","question_id":"题目ID","row_index":26,"steps":[{"step_id":1,"open_action":"Case Decomposition","desc":"Partition admissible candidates according to the resulting alternatives."}]}
```

也支持每行一个步骤、包含 `question_id`、`step_id`、`open_action`、`desc` 的平铺 JSONL，
以及相同记录组成的 JSON 数组。文件夹参数只读取其中的 `extracted_250.jsonl`，不递归混合汇总与逐题文件，
以免重复计数。缺失/空字段、重复题目/步骤 ID、题目数不为 250 会报错。

## 2. VM 安装与启动

先把本次代码 git push，再在 **VM 仓库目录** git pull。使用原训练 `.venv`（已有 torch、Transformers 和 Hugging Face），
只需补装 SciPy；不需要 vLLM、sentence-transformers 或 FlashAttention。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
.venv/bin/python -m pip install -r dataset/requirements-actions.txt
.venv/bin/python -m pip check
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_action_clustering.sh \
  --input artifacts/extracted_250/extracted_250.jsonl \
  --out runs/actions-250-qwen3-4b-ward-v1 \
  >> /data/repeat_sft/logs/actions-250-qwen3-4b-ward-v1.log 2>&1 < /dev/null &

echo "PID=$!"
tail -n 40 -f /data/repeat_sft/logs/actions-250-qwen3-4b-ward-v1.log
```

默认模型 **`Qwen/Qwen3-Embedding-4B`**，BF16、SDPA、batch size 16、完整 2,560 维，不压缩维度。
模型首次在 VM 下载到 `/data/repeat_sft/.cache/huggingface`（已有显式 HF_HOME 设置则沿用它），本地不下载模型。
首次解析 `main` 为固定 commit，随后恢复沿用该 commit。
同一张 GPU 上的其他推理/训练任务请先结束或暂停，避免同时占用显存。

可用 `--model Qwen/Qwen3-Embedding-0.6B` 或 `--model Qwen/Qwen3-Embedding-8B` 更换型号，使用新的输出目录。
可设置 `ACTION_PYTHON_BIN` 指定 Python。`--max-tokens` 默认 512，先检查每个短语长度，超长报错，不静默截断。

## 3. 严格处理顺序

1. **逐步骤编码**：输入文本固定为 `Action: {原始 open_action}\nDescription: {原始 desc}`。
   不添加数学题、原解答或额外检索指令。使用官方 Transformers 方式，取最后一个非填充 token 的 hidden state。
2. 每个步骤向量先 **L2 归一化**。
3. 动作名分组：去除首尾空白，将所有连续空白（空格、制表符、换行）折叠成一个空格，再 `casefold()`。
   不合并同义词，不把连字符、下划线等改为空格。
4. 同名动作的**所有出现步骤**的单位向量求算术均值，再 **L2 归一化**。同一题中出现多次也各计一次；
   相同描述出现多次仍保留其频次，不先对描述去重。
5. 在每个独立动作名的均值向量上调用 `scipy.cluster.hierarchy.linkage(X, method="ward", metric="euclidean")`。
   每个动作名是一个等权叶节点；频次不再用于给 Ward 的叶节点加权。不能把余弦距离矩阵直接交给 Ward。
6. 同一棵树分别用 `cut_tree(..., n_clusters=[20,21,22,23,24,25])` 切成**恰好 20、21、22、23、24、25 簇**。
   生成六个候选方案，不自动宣称哪种是最优。
7. 每个方案的簇按**簇内步骤总频次**降序排列，簇内动作也按频次降序排列。每个动作列出 1–2 条不同的原始描述，
   选择余弦相似度最接近该动作均值向量的描述，附题号、原始行号与步骤号。同频/同相似度时使用固定顺序打破平局。

原始动作名也保留在记录中。零向量或近零均值会报错，不构造任意替代方向。

## 4. 查看结果与复用

总入口：

```text
/data/repeat_sft/runs/actions-250-qwen3-4b-ward-v1/reports/index.html
```

| 文件 | 内容 |
|---|---|
| `reports/k20/report.html` … `reports/k25/report.html` | 各方案按簇频次排序的动作、动作频次、代表描述 |
| `reports/kXX/report.md` / `actions.csv` / `clusters.json` | 同一结果的 Markdown、扁平表和完整结构化版本 |
| `setup/steps.jsonl` | 每个步骤的原始名称/描述、规范名称、准确编码文本、来源信息 |
| `step_embeddings.npy` | 每个步骤的 L2 单位向量；行对应 `step_index` |
| `actions.jsonl` | 按规范名称排序的独立动作、频次、原始名称变体、步骤索引、代表描述 |
| `action_embeddings.npy` | 每个独立动作的 L2 归一化均值；行对应 `action_index` |
| `ward_linkage.npy` / `reports/ward_tree.json` | 完整 Ward 聚类树及叶节点动作顺序 |
| `reports/summary.json` | 输入数量、模型版本、向量维度、SciPy/NumPy 版本及方法约定 |
| `setup/plan.json` / `embedding/job.json` | 输入/代码快照哈希、固定模型 commit、软件版本、参数 |
| `embedding/chunks/` | 分批原子提交的向量及校验记录，用于断点恢复 |

Ward 树中叶节点编号对应 `actions.jsonl` 的行号，合并节点编号从动作数开始递增。
树中的节点大小指独立动作名数；报告中的步骤频次是对应动作频次之和，两者不是同一统计量。

只核验、冻结数据和代码，不下载模型：在原命令中加 `--stage prepare`。
只生成步骤向量：`--stage embed`。已有全部向量后仅在 CPU 重建聚类结果：`--stage cluster`。
中断可用 `kill -TERM PID`，然后重复原命令；已提交批次跳过，未提交批次重做。
代码使用输出目录中的快照续跑。更改抽取数据、模型或参数时请换新的 `--out`，避免混合结果。

下载报告查看可在本地 PowerShell 执行：

```powershell
scp -r "${vmTarget}:/data/repeat_sft/runs/actions-250-qwen3-4b-ward-v1/reports" `
  "D:\data_recipe_research\action-clustering-reports"
```

## 验证与来源

```bash
python -B -m unittest dataset.tests.test_action_clustering -v
```

离线测试覆盖输入校验、大小写/空白归并、重复步骤频次、逐步骤归一化后再求均值、代表描述去重、
Ward 欧氏距离、距离相同时的精确切簇、频次守恒、向量保存恢复及损坏检测。真实模型只在 VM 编码。

- [Qwen3-Embedding-4B 官方模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-4B)：模型与最后 token pooling 用法。
- [SciPy linkage 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)：Ward 需要欧氏距离。
- [SciPy cut_tree 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.cut_tree.html)：按指定簇数切树。
