# 40 簇中的前 32 簇，以及各簇距离质心最近的 60% 样本

入口：[select_structure_cores.py](select_structure_cores.py)。直接读取 [Ward 扫描](STRUCTURE_WARD_SCAN.md) 保存的 `cuts/t040/`，不重建聚类树，不运行模型，不使用 GPU 或 API。

核心样本导出完成后，可以继续[按题干 FPS 构造四组 320 条数据，并各自从 Base 进行 30 轮 LoRA 训练](STRUCTURE_FPS_TRAINING.md)。

## 选样定义

1. 使用 **恰好切成 40 簇** 的结果，即扫描时 `--criterion count`。
2. 按原扫描中的**样本量降序**排名，保留 `t040-c001` 至 `t040-c032`。大小相同的簇按最早出现的原矩阵行号排序，完全沿用原编号。这一步没有额外的 `size > 100` 门槛。
3. 每簇用**全部样本**的 structural embedding 求算术平均，作为 Skeleton Centroid：`centroid = mean(structure_vectors, axis=0)`。输入向量已经 L2 归一化；均值用 float64 计算，质心不再归一化。
4. 计算每道题到该簇质心的**欧氏距离**，按距离从小到大选 `ceil(0.6 × 簇大小)` 道题。同距离时按原矩阵行号升序，保留人数固定，不因并列额外扩充。
5. 每簇分别选样。例如 100 条保留 60 条，101 条保留 61 条。选完后不重新计算质心。

每簇的完整样本与最近样本分别保存，原问题、完整参考解答和 annotation 均保持原文。这里的参考解答来自当时用于标注和 embedding 的最终 valid 数据集，其中可能已经包含之前的数据清理；不会替换为原始下载版或模型新生成的回答。

## VM 运行

在 VM 上 `git pull` 后，使用此前 Ward 扫描的 `.venv`。依赖沿用 NumPy、SciPy；不需要新增模型或模型环境。

```bash
source .venv/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }

python -B -u dataset/select_structure_cores.py \
  --scan-run runs/actions15-structure-ward-t36-50-v1 \
  --t 40 \
  --top-clusters 32 \
  --keep-fraction 0.6 \
  --out artifacts/actions15-ward40-top32-core60-v1
```

该步骤只做 CPU 向量计算与文件导出。需要后台运行时：

```bash
mkdir -p /data/repeat_sft/logs
nohup python -B -u dataset/select_structure_cores.py \
  --scan-run runs/actions15-structure-ward-t36-50-v1 \
  --t 40 --top-clusters 32 --keep-fraction 0.6 \
  --out artifacts/actions15-ward40-top32-core60-v1 \
  >> /data/repeat_sft/logs/actions15-ward40-top32-core60-v1.log 2>&1 < /dev/null &
echo "选样 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-ward40-top32-core60-v1.log
```

程序自动沿来源记录找到原 embedding 任务和最终 annotation 任务。如果它们搬过目录，可以加 `--embedding-run 新embedding目录` 或 `--source-run 新的最终valid任务目录`。移动后的文件仍需通过原输入哈希、题号、文本和 annotation 校验；不会根据行号随意拼接不同版本的数据。

只要 `t040` 已保存完成即可使用，无须等待其他 t。`--stage prepare` 可以只核对输入和保存快照。

## 保存位置与文件

默认根目录：

```text
/data/repeat_sft/artifacts/actions15-ward40-top32-core60-v1/
  all_selected/                       前 32 簇全部样本的合集
    samples.jsonl                     题号、原题、完整参考解答、annotation、结构文本、距离和排名
    annotations.jsonl                 仅 question_id 和 annotation
    structure_embeddings.npy          与本目录 samples.jsonl 同序的原 float32 结构向量
    sample_index.jsonl                本地向量行号、原行号、题号、簇编号、距离、排名和是否入选
  core_selected/                      每簇最近 60% 的合集，同样四个文件
  clusters/
    t040-c001/
      all/                            该簇全部样本，同样四个文件
      core/                           该簇最近 60%，同样四个文件
      centroid.npy                    从该簇全部原样本计算的 float64 均值质心
      summary.json                    样本数、保留数、距离范围、距离分界、质心范数
      complete.json                   该簇结果完成标记和哈希
    ...
    t040-c032/
  centroids.npy                       32 × embedding维度，按簇排名排列的质心矩阵
  centroid_index.jsonl                质心行号、簇编号和该簇统计
  cluster_summary.csv                 每簇的完整数量、保留数量、实际比例及距离统计
  summary.json                        总数、选择规则及逐簇统计
  report.html                         可直接阅读的汇总报告
  setup/                              来源、配置、代码快照、冻结向量与输入
  complete.json                       合集与全部逐簇结果均已完成
```

合集中按簇排名排列，簇内按距离升序排列。`sample_index.jsonl` 中：

- **`matrix_row`**：当前目录 `structure_embeddings.npy` 的行号，从 0 开始；也等于当前 `samples.jsonl` 的行号。
- **`source_matrix_row`**：原始 5000 条结构向量矩阵的行号。
- `question_id`、`row_index`：原题标识与 Math-CoT 数据行号。
- `cluster_id`、`cluster_rank`：原 t=40 的簇编号和大小排名。
- `distance_rank`：在原完整簇内的距离排名，从 1 开始。
- `distance_to_centroid`：到原完整簇质心的欧氏距离。
- `kept_in_core`：是否被每簇最近 60% 规则选中。

`centroids.npy` 的第 0 行对应 `t040-c001`，以此类推；这是均值质心，所以一般不具有单位范数。实际选出多少题取决于源切分的各簇大小，程序运行后记录在 `summary.json` 的 `exported_all_count` 和 `exported_core_count` 中。

## 恢复和验证

中断后重跑同一命令，已完成的簇会校验并复用。原扫描、embedding 和 annotation 任务都不会被改写。更换比例或簇数时使用新输出目录，避免混用结果。

数据导出保存完整题干、参考解答和步骤；旧 API 的原始回包仍保留在源 annotation 任务中，不重复导出到每个子集。`setup/` 固定输入与代码，之后续跑使用这些副本。

离线测试使用合成向量和少量模拟文本，包含数值排序、向上取整、并列顺序、完整与核心样本对应、中断恢复和损坏文件检测：

```bash
python -B -m unittest dataset.tests.test_structure_cores
```
