# pass@4：文本答案判分修复与续跑

**如果已进入 grader-v2，随后遇到 Mathematical grading operation timed out，请按
[超时恢复说明](BASE_PASS4_TIMEOUTS.md) 操作。** 最新代码支持保留已完成的 v2 评分并将超时项单独排队，
不需要再次从零重判。下面的从零重判说明针对最初不支持“丙”等文本答案的 v1 任务。

本次失败是参考答案“丙”无法被数学表达式解析器识别。旧任务按批次执行，默认第 18 批报错时，
前 1,800 题的 7,200 条回答已完成生成，并不是全部 10,000 题都已生成。

修复入口 `dataset/run_base_pass4_repair.sh` 会自动：

1. 锁住旧任务并核验代码、模型、配置、提示词和已保存回答。
2. 将输入和已生成回答复制到**新的实验目录**；保留旧任务全部内容，包括旧判分和报告。
3. 新任务采用 `boxed-final-math-text-v2` 判分，对全部 10,000 个参考答案先做 CPU 预检查。
4. **先在 CPU 重判所有已保存回答**，不继承旧判分，也不重新生成已有答案。
5. 再加载 Base，用原生成配置和种子继续缺失请求；默认本次从第 19 批开始生成。
6. 每批更新累计报告，最终输出全部 10,000 题的 pass@4 与其他指标。

不需要修改旧 `setup/code/`，也不要删除旧日志、回答或手动改哈希。复制后的新目录记录新的代码和配置哈希，
`provenance/` 与 `migration.json` 保存旧身份、新身份和逐批导入记录。原始生成核心代码直接沿用旧快照，
新旧回答的生成参数不变；新判分器及其控制逻辑有单独版本。续跑仍要求相同的 vLLM/模型运行环境。

## VM 一次启动修复、重判和续跑

先在本地 push 本次代码，然后 VM `git pull`。确认旧进程已退出；修复入口也会通过旧任务锁阻止同时导入正在运行的任务。
不需要重新上传抽样数据，也不需要重新训练、重建 Docker 镜像或安装新依赖。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_base_pass4_repair.sh \
  --source-run runs/math-cot-base-pass4-10000-s42 \
  --out runs/math-cot-base-pass4-10000-s42-grader-v2 \
  >> /data/repeat_sft/logs/math-cot-base-pass4-grader-v2.log 2>&1 < /dev/null &
echo "修复评测 PID=$!"
tail -n 40 -f /data/repeat_sft/logs/math-cot-base-pass4-grader-v2.log
```

默认仍使用 `/data/repeat_sft/venvs/vllm-0.11.0/bin/python`。出现 `IMPORT` 表示复用旧回答，
`REFERENCE PREFLIGHT` 表示检查参考答案，`GRADE` / `REPORT` 表示重判和更新报告。
只有这些步骤结束、开始补做推理时，才加载 GPU 模型。

新报告：

```text
/data/repeat_sft/runs/math-cot-base-pass4-10000-s42-grader-v2/report/report.html
```

预检查结果：`reference_preflight/summary.json`；逐题检查记录：`reference_preflight/references.jsonl`。
新报告中的 `grading_version` 为 `boxed-final-math-text-v2`。新报告重判初期的完成数从零增加，
仅统计新版本已完成四次判分的题目；旧报告继续保留在旧目录。

中断时用 `kill -TERM PID` 停止修复入口的主进程；恢复时**重复上面的同一命令**。
不要再启动旧的 `run_base_pass4.sh` 命令去恢复旧目录。已导入回答不会再次导入覆盖，新版本已完成的判分也会跳过。
若复制过程中中断，入口会完成待提交的迁移；未提交的临时复制目录不会当成有效结果。

可选模式：

- `--prepare-only`：只迁移、核验，不加载模型；之后重复命令去掉该参数即可。
- `--stage grade`：预检查后重判当前全部已保存回答并生成报告，结束后退出，不补做推理。
- `--stage report`：只重建已有新版本判分的累计报告。
- 默认 `--stage all`：预检查 → 全部已有回答重判 → 后续推理及逐批判分。

## 新判分规则

最终答案提取沿用原来的规则：闭合 think 后提取最后的 boxed / final answer；未完成的思考不冒充最终答案。

- 中文标签、中文纯文本以及 Yes/No 等明确的文本答案，用**完整文本**比较。
  仅去掉外层 `$...$`、`\text{...}`、`\mathrm{...}`、粗体和多余空白等格式。
  `丙`、`\text{丙}` 可以匹配；`乙`、`甲或丙` 不匹配；不会自行把 `C` 映射为 `丙`。
- 可解析的数学表达式继续使用 math-verify 0.8.0 的原数学等价规则，例如 `1/2` 与 `0.5`。
- 未能解析、也不能确定为纯文本的参考答案，预检查会列出并停止新增推理，不擅自删除题目或记为模型答错。
- 最新流程将数学超时保存为待判项并继续；其他判分异常仍保存错误并停止。

2026-12-04 已用本地实际抽样包预检查全部 10,000 题：**9,978 条数学答案、22 条文本答案、0 条未解决参考答案**。
这是参考答案检查结果，并非模型正确率；VM 上的模型回答尚未在本地读取或重判。

离线验证：

```bash
python -B -m unittest dataset.tests.test_pass4_repair dataset.tests.test_base_pass4 -v
```

覆盖中文标签、数学等价、未闭合思考、原任务不变、原回答字节复用、尾部未完成写入、迁移中断恢复、
新版本重判以及只生成缺失请求。真实 GPU 续跑在 VM 执行。
