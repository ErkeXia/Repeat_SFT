# 结构向量 Ward 切分扫描：t=36–50，统计样本数大于 100 的簇

入口：[scan_structure_ward.py](scan_structure_ward.py)。读取完成的结构向量任务，用每道题的结构向量作为一个等权叶节点，构建一次自底向上的 Ward 凝聚层次树，再扫描不同切分。

选定 t=40 后，可以继续[导出最大的 32 个簇，并分别保留距离簇质心最近的 60% 样本](STRUCTURE_CORES.md)。

默认输入：`runs/actions15-sample-embeddings-v1/structure_embeddings.npy`，5000 × 2560。程序核对完成标记、文件哈希、向量范数、矩阵行号与题号索引，复制一份输入与代码到独立输出目录。

使用保存好的 L2 归一化向量，在 float64 中计算 **Ward + 欧氏距离**。保留全部维度和每道题，不对同名 action 汇总；不重新编码，也不使用情境向量。Ward 的几何定义参见 [SciPy linkage 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)。

## t 的两种含义

| 参数 | t=36 的含义 | 实现 |
|---|---|---|
| **`--criterion count`，默认** | 恰好切成 36 个簇 | `cut_tree(tree, n_clusters=...)` |
| `--criterion distance` | 按 Ward 距离／树高度阈值 36 切分，实际簇数由树决定 | `fcluster(tree, t=36, criterion='distance')` |

默认扫描整数 `36, 37, …, 50`，两端均包含。按簇数切分时，即使合并高度有并列，也验证得到恰好 t 个簇。按高度切分时，允许合并高度不大于 t；若 t 已达到整棵树的最大高度，结果会是一个簇。详见 [cut_tree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.cut_tree.html) 和 [fcluster](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.fcluster.html)。

统计条件始终是 **`cluster_size > 100`**，恰好 100 条不计入，101 条才计入。

## VM 运行

使用之前 embedding 的 `.venv` 即可。这里仅使用 CPU、NumPy 和 SciPy，无需加载模型或使用 GPU。旧动作 Ward 聚类已用过 SciPy；如果此环境缺少 SciPy，安装已有依赖文件：

```bash
source .venv/bin/activate
# 仅在缺少 SciPy 时执行：
# python -m pip install -r dataset/requirements-actions.txt
```

本地 push、VM pull 后，在仓库根目录执行默认的“目标簇数”扫描：

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/scan_structure_ward.py \
  --source runs/actions15-sample-embeddings-v1 \
  --out runs/actions15-structure-ward-t36-50-v1 \
  --criterion count \
  --t-min 36 --t-max 50 --size-threshold 100 \
  >> /data/repeat_sft/logs/actions15-structure-ward-t36-50-v1.log 2>&1 < /dev/null &

echo "Ward 扫描 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/actions15-structure-ward-t36-50-v1.log
```

如果 t 指的是**树高度**，将 `--criterion count` 换成 `--criterion distance`，并使用另一个输出目录，例如 `runs/actions15-structure-ward-height36-50-v1` 和对应的新日志名。程序不会把一种设置的结果覆盖成另一种。

其他参数：`--step 1` 为扫描步长，`--expected-questions 5000` 为预期题目数，`--stage prepare` 仅核对并冻结输入。CLI 当前按整数扫描 t。

构树只输出开始与结束信息，期间不会逐次打印合并进度；完成后保存树，各 t 的结果逐一输出：

```text
WARD building one tree on CPU: 5000 samples x 2560 dimensions
WARD saved; seconds=...; max_height=...
SCAN criterion=count t=36; clusters=36; size>100=...; covered=.../5000
```

其中 `size>100` 后面的数就是所需统计。

## 结果

默认目录：`/data/repeat_sft/runs/actions15-structure-ward-t36-50-v1/`。

| 文件 | 内容 |
|---|---|
| **`report.html`** | 每个 t 的汇总表，以及各切分中所有簇的样本量；可单独下载查看 |
| **`scan_summary.csv`** | 一行一个 t，便于排序、后续分析 |
| `scan_summary.json` | 统计、t 的定义、扫描范围、模型向量来源及软件版本 |
| `ward_linkage.npy`、`ward_tree.json` | 完整 Ward 树、耗时、最大高度及哈希 |
| `labels_by_t.npy` | 5000 × 15 整数矩阵：行对应原 embedding 行，列按 summary 中 t_values 顺序，每格为该切分中的簇大小排名 |
| `cuts/t036/cluster_sizes.csv` | t=36 的所有簇，按样本数降序排列 |
| `cuts/t036/clusters.json` | t=36 的统计、簇 ID、大小及是否超过阈值 |
| `cuts/t036/members.jsonl` | 每题的 matrix_row、question_id、原 row_index、簇 ID、簇大小和是否超过阈值 |
| `cuts/t036/labels.npy` | t=36 的逐题簇编号，与源向量行顺序一致 |
| `setup/` | 结构向量、题号索引、配置、来源完整性记录和代码快照 |
| `complete.json` | 全部切分完成及各结果文件的哈希 |

其他 t 使用各自目录 `t037` 至 `t050`。簇 ID 如 `t036-c001`，其中 c 表示**当前切分内按大小排列的名次**；不同 t 下相同的 c 编号不代表同一个簇。

CSV 的关键列：

- `t`：本次目标簇数或高度阈值。
- `actual_clusters`：实际簇数。
- **`clusters_gt_threshold`**：样本数严格大于 100 的簇数。
- `clusters_eq_threshold`：恰好 100 条的簇数。
- `samples_in_gt_threshold`、`fraction_in_gt_threshold`：大簇包含的题目总数及覆盖比例。
- `smallest_cluster`、`median_cluster`、`largest_cluster`：簇大小分布。

只看核心结果可运行：

```bash
python -B - <<'PY'
import csv
from pathlib import Path
root = Path('/data/repeat_sft/runs/actions15-structure-ward-t36-50-v1')
with (root / 'scan_summary.csv').open(encoding='utf-8', newline='') as f:
    print('t\t实际簇数\t样本数>100的簇数')
    for row in csv.DictReader(f):
        print(row['t'], row['actual_clusters'], row['clusters_gt_threshold'], sep='\t')
PY
```

## 恢复与验证

相同命令、相同输出目录可以恢复。已保存的完整树和切分都会核验并复用；切分时每完成一个 t 就刷新汇总报告。若在构树完成并保存前终止，下次需要重建这棵尚未提交的树。

输入、扫描参数和 NumPy/SciPy 版本冻结，不覆盖旧 embedding 任务。实际 5000 条聚类在 VM 执行；本地测试使用合成向量，不下载模型或数据。

```bash
python -B -m unittest dataset.tests.test_structure_ward_scan
```
