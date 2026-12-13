# 结构簇核心样本 + 题干 FPS：四组独立 LoRA SFT

入口：[train_structure_fps.py](train_structure_fps.py)。一次启动，先构造并保存全部四个训练集，再顺序完成四次训练。

| 运行目录 | 取最大的 K 个簇 | 每簇 FPS 选 M 条 | 每组题数 | epoch | 每组更新数 |
|---|---:|---:|---:|---:|---:|
| `k04-m80` | 4 | 80 | 320 | 30 | 9,600 |
| `k08-m40` | 8 | 40 | 320 | 30 | 9,600 |
| `k16-m20` | 16 | 20 | 320 | 30 | 9,600 |
| `k32-m10` | 32 | 10 | 320 | 30 | 9,600 |

四次都从同一版本的 **`Qwen/Qwen3-4B-Base` + 新初始化 LoRA** 开始，使用相同 seed。总共 38,400 次更新。训练内容是这些题目的完整参考解答；action/desc 只用于结构选样和记录。

## 数据选择

- 输入是 [t=40、最大 32 簇、每簇距离结构质心最近 60%](STRUCTURE_CORES.md) 的已完成导出。
- 按**原完整簇的样本量排名**选前 K 个簇，沿用 `t040-c001` 至 `t040-c032`。不会按过滤后的可用数量重新排名。
- 在已保存的核心样本内部，继续沿用实际聊天模板总长度 **不超过 10,240 token** 的规则，不截断参考解答；排除与原 holdout、MATH500/GPQA 参考题库及现有 BBH/LiveCodeBench 面板重合的题目。
- 用之前保存的 **原始题干 context embedding** 做 FPS，逐题核对它与结构向量的题号、原矩阵行号和原题文本。结构向量只决定此前的簇及核心范围。
- FPS 使用原 L2 归一化向量上的欧氏距离。第一条选距离该簇合格候选的 context 均值最远的样本；之后每次选“到已选样本的最近距离”最大的样本。同距离时按原矩阵行号升序，整个过程可复现。
- 同一簇只生成一次 FPS 顺序。不同组分别取该顺序的前 80、40、20、10 条。因此四组会部分重合，具体重合数量保存在 `selection.json`。
- 如果指定簇内合格核心样本不足 M 条，先保存 `preflight.json` 和 `candidate_audit.jsonl`，然后停止，**四组都不会开始训练**。缺额不会通过重复采样、使用核心范围外数据或更换簇补齐。

训练用户消息为原题加仓库现有的数学提示后缀 `Please reason step by step, and put your final answer within \boxed{}.`，使用原训练任务保存的 tokenizer/chat template。参考解答保持核心数据中的全文，不再次改写。未保存短答案的样本，其 `answer` 字段为 null；SFT 监督使用完整 `response`。

## 训练配置与检查点

从 `--base-run` 的真实 `run.json` 继承固定 Base commit、LR、seed、LoRA、attention、优化器超参数和梯度裁剪。默认参考原 `runs/random-lora-s42`，仓库对应配置是：

- BF16 Base，LoRA `rank=16`、`alpha=32`、`dropout=0`，覆盖 q/k/v/o 和 gate/up/down projection。
- 学习率 `1e-5`；每组前 100 次更新线性预热，之后恒定。
- 每次 1 条数据、梯度累积 1 次；每轮打乱并遍历本组 320 条。
- AdamW8bit；weight decay 0；梯度裁剪 1；梯度检查点；SDPA。
- 损失只覆盖 assistant 的完整参考解答和 `<|im_end|>`；用户输入和 padding 不计入损失。

如果原 run 的参数与上述示例不同，以实际继承并写入 `bundle/config.json` 的值为准。四组共享这一配置。

固定保存以下 epoch 的检查点：

```text
0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
13, 16, 19, 22, 25, 28, 30
```

这里“随后每 3 轮”从第 10 轮继续计数，即 13、16……；第 30 轮另外保存为最终结果。每个节点保留 LoRA 权重和完整恢复状态，epoch 0 对应尚未训练的模型。另每 320 步保存恢复点，滚动保留最近两个；固定节点不会被清理。

最终得到四套独立 LoRA adapter，分别与固定的同一个 Base 配合推理。

## VM 运行

本地提交代码，VM `git pull`。使用之前能运行 LoRA 训练的 `.venv`，需要其中已有 NumPy/SciPy 以读取聚类结果。数据仍在 1000G volume。

可以先单独准备四个训练集，不加载模型权重：

```bash
source .venv/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }

python -B -u dataset/train_structure_fps.py \
  --cores artifacts/actions15-ward40-top32-core60-v1 \
  --base-run runs/random-lora-s42 \
  --panel-dir artifacts/transfer-s2026 \
  --out runs/structure-fps-320x30-s42 \
  --prepare-only
```

准备完成后检查 `bundle/review.html`、`bundle/selection.json` 和各组 `inspection.jsonl`。正式运行不加 `--prepare-only`；也可以直接运行以下命令自动完成准备与训练：

```bash
source .venv/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/train_structure_fps.py \
  --cores artifacts/actions15-ward40-top32-core60-v1 \
  --base-run runs/random-lora-s42 \
  --panel-dir artifacts/transfer-s2026 \
  --out runs/structure-fps-320x30-s42 \
  >> /data/repeat_sft/logs/structure-fps-320x30-s42.log 2>&1 < /dev/null &

echo "四组训练 PID=$!"
tail -n 40 -f /data/repeat_sft/logs/structure-fps-320x30-s42.log
```

`--embedding-run` 默认沿用核心样本来源中记录的 embedding 目录；如搬过目录，可以显式指定新的双向量任务根目录。无需重新编码、重新下载完整数据或运行 API。

## 结果在哪里

默认根目录：`/data/repeat_sft/runs/structure-fps-320x30-s42/`。

```text
bundle/
  config.json                        四组实际训练配置
  selection.json                     各组名单、完整 FPS 顺序、组间重合和 token 统计
  preflight.json                     各簇原大小、可用核心数量、所需配额
  candidate_audit.jsonl              每条核心样本通过或排除的原因
  review.html                       四组构造结果概览
  core_samples.jsonl                原核心数据完整文本与 annotation 快照
  context_embeddings.npy            原 context 向量快照
  source_sample_index.jsonl          原向量行号与题号索引
  code/                             实际执行的冻结代码
  prepared/
    k04-m80/
      train.jsonl                   320 条原题、完整参考解答、消息、annotation、选样依据
      inspection.jsonl              前三条的实际输入和监督范围
      context_embeddings.npy        与本组 train.jsonl 同序的题干向量
      selection_index.jsonl         当前向量行号、原行号、簇和 FPS 排名
      annotations.jsonl             题号和 annotation
      tokenizer/                    固定 tokenizer
      holdout.jsonl                 原 holdout
      panel.jsonl                   原 MATH500/GPQA 面板
      overlap_references.jsonl      排重时用到的四个 benchmark 与 holdout 题目
      manifest.json                 数据配置、模型版本和哈希
    k08-m40/ ...
    k16-m20/ ...
    k32-m10/ ...
k04-m80/
  run.json                          该组运行配置与来源
  checkpoints/epoch-030/            该组最终 LoRA 和完整恢复状态
  checkpoints/epoch-001/ ...         其他固定节点
  recovery/                        滚动恢复点
  logs/                            每步 loss、学习率、样本身份等
  progress.json                    该组当前进度和时长统计
k08-m40/ ...
k16-m20/ ...
k32-m10/ ...
commands.jsonl                      每次启动/恢复实际使用的命令
progress.json                      当前组、已完成组及状态
complete.json                      四组所有固定检查点均已保存
```

训练完成后可单独启动[四组模型的 MATH500 Pass@4 评测](STRUCTURE_FPS_MATH500.md)，两台机器各跑两个配置。

## 暂停、恢复与验证

对启动器 PID 发送 `kill -TERM PID`，当前训练会在完成本步后保存恢复点。之后重跑同一条命令、使用同一个 `--out`：跳过已完成组，从未完成组自己的最新恢复点继续，再训练后续组。优化器、学习率、随机数与数据顺序都沿用该组保存的状态。

可用 `--stop-after 20` 在第一组做 20 次真实更新后暂停；续跑时去掉该参数。若启动时还没保存 epoch 0 就中断，程序保存未完成的初始化目录并从 Base 重启该组。

恢复使用已经冻结的四个训练集、配置和代码。更换核心数据、Base 来源或面板目录时使用新的 `--out`。

本地测试使用合成 embedding、模拟 tokenizer 与小型检查点，不下载模型或完整数据，不运行真实 GPU SFT：

```bash
python -B -m unittest dataset.tests.test_structure_fps_training
```
