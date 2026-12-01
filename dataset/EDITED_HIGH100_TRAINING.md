# 改进后的高似然 100 条：16 轮 LoRA

入口：`dataset/train_edited_high100.py`。使用已经删去重复思考尾部的 [high 100 条](math-cot-20k/edits/first-answer-100x2-v1/high/train.jsonl)，只训练这一组。这里的“高似然”沿用原回答的分组，不表示修改后已经重新计算过似然度。

| 项目 | 本次设置 |
| --- | --- |
| 初始模型 | 原实验固定版本的 `Qwen/Qwen3-4B-Base`，重新初始化 LoRA |
| 数据 | 原 high 100 道题的改进解答；题目、提示词、短答案、排列顺序保持一致 |
| 训练长度 | 与未改进的 high 实验一样：16 轮 × 100 条 = 1,600 次更新 |
| 更新频率 | batch size 1，每条数据更新一次 |
| 检查点 | epoch **0、1、2、3、4、5、6、7、8、16** |
| 配置来源 | 原 `runs/likelihood-100x16-s42/high/run.json`；只改变 checkpoint 列表 |
| 原默认训练配置 | BF16 不量化 Base + LoRA，rank 16 / alpha 32 / dropout 0；LR 1e-5，前 100 步预热后恒定；8bit AdamW，梯度检查点，weight decay 0，梯度裁剪 1 |
| 监督与长度 | 仅助手完整解答及 `<\|im_end\|>`，prompt/padding 不监督；使用原 tokenizer 重新计数，总长度不得超过 10,240 token；不截断、不换题 |

新训练不读取旧 adapter 的权重。随机种子、学习率、预热、LoRA 参数、attention 和恢复间隔均继承原实验的实际配置。原默认 seed 42；预热 100 步相当于这一组的第一轮。答案变短后，每轮处理的 token 数也会变化，比较时应同时关注更新次数和 token 数。

## 在 VM 启动

本地提交时，除新脚本和文档之外，也要提交 `dataset/stop_after_answer.py` 和整个 `dataset/math-cot-20k/edits/first-answer-100x2-v1/`：后者是已生成的小型改写数据与校验清单。**不需要提交或重新下载全量 parquet。**

VM 上 `git pull` 后，在仓库根目录执行，使用原训练环境 `.venv`：

```bash
source .venv/bin/activate
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup python -B -u dataset/train_edited_high100.py \
  --source-experiment runs/likelihood-100x16-s42 \
  --out runs/edited-high-100x16-s42 \
  >> /data/repeat_sft/logs/edited-high-100x16-s42.log 2>&1 < /dev/null &
echo "训练 PID=$!"
tail -n 30 -f /data/repeat_sft/logs/edited-high-100x16-s42.log
```

默认读取仓库中的改写数据；`runs/...` 则解析到 volume 的 `/data/repeat_sft/runs/...`。如果原 high/low 实验使用了另一个目录，请替换 `--source-experiment`。需要原实验的 `bundle/` 和 `high/` 元数据、训练文本、tokenizer；不需要加载它的模型权重。

首次运行会逐一核对 100 条与旧 high 训练名单、原解答哈希和顺序是否一致，核验改写文本，重新编码，并保存全部 100 条的监督范围检查。holdout、MATH500/GPQA 面板和原重合检查参考集沿用旧 high 实验。不会重新抽样、重新排名或自动运行评测。

如只想先检查准备结果，同一命令加 `--prepare-only`，不加载模型权重；检查后去掉该选项再启动。长度不合格或数据身份不匹配会报错，不会默默减少训练题目。

## 输出与恢复

```text
/data/repeat_sft/runs/edited-high-100x16-s42/
  bundle/
    config.json                      实际配置
    plan.json                        固定版本、来源、代码和文件校验
    selection.json                   100 条原/新身份和重新计算的 token 数
    original_high_train.jsonl        原 high 完整解答，供对照
    edit_audit.jsonl                 high 组编辑记录
    prepared/train/train.jsonl       本次 100 条完整训练文本
    prepared/train/inspection.jsonl  全部 100 条输入及监督范围
    code/                            冻结的执行代码
  train/
    run.json                         训练元数据
    logs/                            逐步 loss、学习率、每轮耗时/进度
    checkpoints/epoch-000/            Base 对应的零初始化效果 adapter
    checkpoints/epoch-001/ ... epoch-008/
    checkpoints/epoch-016/
    recovery/                        滚动完整恢复点
  progress.json
  complete.json                      全部要求的节点验证通过后生成
```

checkpoint 保存 adapter 和完整优化器、学习率、随机数、数据位置状态；推理需配合固定 Base。旧 high/low 实验和原数据不覆盖。

中断后重新执行**相同启动命令**即可，自动恢复本次实验的最新完整状态，保留已有关键节点。正常 `Ctrl+C` 或 `kill -TERM <训练启动 PID>` 会请求训练保存后退出；等待退出再重启。`tail -f` 中的 Ctrl+C 只停止看日志。

断电或 `kill -9` 只能从最近已经完整落盘的状态恢复，尚未保存的更新会重跑。原默认每 100 步保存恢复点、保留最近 2 个；1–8 和 16 轮的关键节点永久保留。任务锁防止同一输出目录重复启动。初始化阶段意外中断的目录会归档；初始化完成后续跑用本次冻结的数据与代码，不依赖再次读取原数据。任务已完成则验证后退出，不重训。

以后若想从 16 轮再训练 16 轮，使用已有续训入口，新增 24、32 轮检查点：

```bash
python -B -u dataset/continue_training.py \
  --source-run runs/edited-high-100x16-s42/train \
  --out runs/edited-high-100x32-s42/train \
  --additional-epochs 16 --checkpoint-every 8
```

继续训练会恢复优化器和学习率，不重新预热；原 16 轮实验继续保留。后续拟合/生成脚本的 `--run` 指向含有 `run.json` 的 `.../train` 目录。

本地测试使用合成 tokenizer、微型状态文件和模拟训练子进程，验证数据配对、监督范围、保存节点、恢复及续训接口；真实 tokenizer 长度和 GPU 训练在 VM 上验证。
