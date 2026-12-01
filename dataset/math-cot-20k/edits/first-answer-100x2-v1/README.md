# High/Low 各 100 条：首次完整答案后停止

这两组严格使用历史 high/low 各 100 条行号，不是重新按似然排序。

- [High 100 条 JSONL](high/train.jsonl)
- [Low 100 条 JSONL](low/train.jsonl)
- [原文与修改版阅读报告](report.html)
- [逐条修改及原文字符位置](edits.jsonl)
- [例外审阅记录](review_decisions.json)
- [完整原始记录](originals.jsonl)

每条只有一个 `<think>...</think>` 和一个 `**Final Answer**`。统一在思考段末尾添加：

> Now we have the final answer, so we should stop thinking.

默认保留首次有效 boxed 所在的完整结论句（包括单位、句号和数学闭合符号），把思考中的最终结论移到 `</think>` 后，删除后续复查、格式争论和重复解答。仅在思考后才有 boxed 的 8 条，以及特殊格式/多答案样本，使用逐条审阅的边界。15 条 boxed 内容不一致的样本均有专门记录；空盒引用不算答案。

三条多分问题仍保留多个 boxed：high row 9801、12433，low row 17413。它们各只有一个 Final Answer，三个框分别回答三个问题，不是重复作答。多个解的方程组、三个连续数合为一盒；骑士题保留两个角色；积分保留 +C。

正确性检查以数据集短答案为参考，对表示方式不同的答案单独审阅，部分代数/算术例外做了精确核算。不是重新证明 200 条推导全部正确，也没有统一重写首次作答之前的探索和验算。原题的翻译残留、含糊或背景数值问题保留，并在相关审阅中注明。

JSONL 包含 question、messages、answer、修改后的 response、新 sample_id 和原 sample_id。问题/提示词/短答案保持原样；旧 response_length 和 advantage 移到 curation.original_metrics，避免当作修改后的长度或分数。修改后高/低标签只表示原历史组，不能当作新似然排名。

未加载 tokenizer、模型或运行 GPU，也未下载新数据。这里只保存修改后的文本，训练前须在 VM 用原 tokenizer 重新编码、计算长度并验证监督范围；不是可直接替换旧 run 的恢复数据。

仓库根目录校验：`python -B dataset/stop_after_answer.py --validate-only`。重新生成需使用新的 `--out`，程序拒绝覆盖已有版本。
