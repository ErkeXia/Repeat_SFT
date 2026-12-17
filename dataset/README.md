# 本地数据目录

按数据集分目录；同一数据集再区分原始文件、阅读导出和人工标注。

目前已下载的数据集：

- [Math-CoT-20k](math-cot-20k/README.md)
- [全集按首次正确 boxed 截尾：CPU 清理、原文对照、断点恢复和后续长度筛选](FIRST_CORRECT_CLEANING.md)
- [清理后随机 10,000 题：Qwen3-4B-Base、vLLM pass@4、分批报告与恢复](BASE_PASS4.md)
- [pass@4 中文等文本答案判分修复：复用旧回答、全量重判并续跑](BASE_PASS4_REPAIR.md)
- [pass@4 数学判分超时：复用 v2 评分、继续其余题目、单独重试待判项](BASE_PASS4_TIMEOUTS.md)
- [pass@4 完整题目按答对 1／2／3 次分组导出：题目、参考解答、四次回答和数量](PASS4_SUCCESS_GROUPS.md)
- [答对 1–3 次全保留，随机补入 0/4 难题至 5,000 条，同时检查 10,000 条参考解答似然度](PASS4_SELECT5000.md)
- [pass@4 所选 10,000 题的清理后参考解答：Base 条件似然度、逐 token 结果及断点恢复](PASS4_REFERENCE_LIKELIHOOD.md)
- [250 题抽象动作：Qwen3-Embedding、同名动作均值、Ward 20–25 簇候选报告](ACTION_CLUSTERING.md)
- [5000 题双向量：完整有序步骤的结构向量、原始题干的情境向量、L2 归一化与断点恢复](SAMPLE_EMBEDDINGS.md)
- [结构向量 Ward 扫描 t=36–50：统计样本数大于 100 的簇、保存题目归属](STRUCTURE_WARD_SCAN.md)
- [40 簇中的前 32 簇：分别保存完整样本与距离 Skeleton Centroid 最近的 60%](STRUCTURE_CORES.md)
- [结构核心样本内按题干 FPS 选样：四组各 320 条，从 Base 独立 LoRA 训练 30 轮](STRUCTURE_FPS_TRAINING.md)
- [结构 FPS 四组模型的 MATH500 Pass@4 评测，两台机器独立启动和合并报告](STRUCTURE_FPS_MATH500.md)
- [MATH500 全部 134 道 Level 5 的 Pass@4 评测，A100 与 5090 分工和合并](STRUCTURE_FPS_LEVEL5.md)
- [原 VM 到 A100 的迁移清单，含 5000 题、标注历史、向量、分簇、训练权重和评测文件](FPS_A100_MIGRATION.md)
- [250 条解答的 15 类动作校准集：原 trace、步骤总结、固定映射及测试输入](math-cot-20k/calibration/actions15-250-v1/README.md)
- [Qwen3.7-plus thinking 标注：新版分段 prompt、30 条试标注、5,000 条文件 Batch、描述修复与前后统计](QWEN_ACTION_ANNOTATION.md)
- [最后两条 annotation：数字与禁词专项描述修复、逐步对照及完整合集](FINAL_TWO_ACTION_REPAIR.md)
- [直接阅读：解答最长的 100 条](math-cot-20k/exports/longest-100/README.md)
- [直接阅读：原始顺序前 100 条](math-cot-20k/exports/first-100/README.md)
- [在 VM 上计算 Math-CoT-20k 全集 Base 似然并生成阅读报告](LIKELIHOOD.md)
- [高/低似然各 100 条：一次启动两组 16 轮 LoRA 训练](LIKELIHOOD_TRAINING.md)
- [实际 high/low 各 100 条的首次答案停止版：修改数据与原文对照](math-cot-20k/edits/first-answer-100x2-v1/README.md)
- [改进后的 high 100 条：16 轮 LoRA，保存前 8 轮和第 16 轮，可中断恢复](EDITED_HIGH100_TRAINING.md)
- [改进 high 100 条四任务 test@3：按任务顺序、节点升序、独立报告与续跑](EDITED_HIGH100_BENCHMARKS.md)
- [五种题型各十道：50 条混合训练 16 轮，每轮保留完整检查点](TOPIC_BALANCED_TRAINING.md)
- [五题型实验四任务评测：优先指定节点，再补齐 1–16 轮；逐节点报告与续跑](TOPIC_BENCHMARKS.md)
- [High/Low 四个 benchmark：一次启动 vLLM 评测、判分与报告](LIKELIHOOD_BENCHMARKS.md)
- [Base 独立解 random 400 / high 100 / low 100 训练题：vLLM、逐题恢复和阅读报告](../TRAINING_BASE_EVALUATION.md)
- [人工改写 10 条：Base 似然度后，从 Base 训练 128 轮 LoRA](CURATED_TRAINING.md)
- [仅原高似然组的 5 条人工回答：64 轮 LoRA、每 16 轮保存、可继续续训](CURATED_HIGH5.md)
- [High 5 条检查点：64→48→32→16 四任务评测、逐节点报告及四表总报告](CURATED_HIGH5_BENCHMARKS.md)
- [人工回答似然度对比：复用 Base，新增 epoch 64 / 128 的 vLLM 评分](CURATED_CHECKPOINT_LIKELIHOOD.md)
- [从完整检查点续训：128 → 256 轮，保留原实验并支持中断恢复](CONTINUE_TRAINING.md)
- [改写数据检查点：按 epoch 倒序做四任务评测及统一报告](CURATED_BENCHMARKS.md)

## 目录约定

标注流程的剩余错误可使用[禁词修复／数字与公式重新标注分流](ROUTE_INVALID_ACTIONS.md)：文件 Batch、独立结果目录、可恢复，并合并全量 valid/invalid 及逐题原因。

    dataset/
      math-cot-20k/
        README.md
        raw/
          Math-CoT-20k.parquet
        exports/
          longest-100/
            README.md          阅读目录
            annotations.csv    人工挑选、标签、备注
            selection.json     排序规则、原始行号、校验值
            samples/           每条完整题目和回答，一个 Markdown 文件
          first-100/           原始顺序前 100 条，包含相同的目录、逐题文件和标注表

其他数据集将来分别使用 math500、gpqa、bbh、livecodebench 等同级目录，采用相同的 raw、exports 结构；只有实际有数据时才创建目录。完整训练准备数据若下载到本地，放入对应数据集的 prepared/版本目录。

本次仅整理已经下载的本地原始数据及阅读副本。实验产生的 artifacts 和 runs 仍是实验快照与结果目录，训练、恢复和评测继续使用各自原来的路径。

raw 目录的原始文件不纳入 Git；目录说明和较小的阅读、标注文件可按需提交。
