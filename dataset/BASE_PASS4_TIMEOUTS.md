# pass@4 数学判分超时：保留结果、继续推理、单独重试

适用于 `math-cot-base-pass4-10000-s42-grader-v2` 在重判第 619 道题附近遇到
`TimeoutError: Mathematical grading operation timed out` 的任务。

数学与文本答案的比较规则仍为 `boxed-final-math-text-v2`，新增流程策略 `defer-timeouts-v1`：

- 正常判分每次数学操作最多等待 15 秒。超时回答保留为 `correct=null` 的待判记录，不算答错，也不停止其余题目。
- 正常续跑跳过已评分回答和已知超时回答，继续尚未评分的回答，然后补做缺失的推理。
- 单独重试时只处理待判超时回答，默认每次操作上限 60 秒；仍超时则继续保留待判状态。
- 其他异常（文件损坏、身份不符、无法处理的参考答案等）仍停止，避免静默生成错误评分。
- 模型、抽样题目、每题四次生成、并发 8、提示词、生成参数及种子均沿用原任务。

## VM 启动：从 v2 恢复

先在本地 push，再在 VM 仓库目录 `git pull`。旧进程应已退出；程序也会检查任务锁。
旧目录里的 `setup/code` 是冻结快照，`git pull` 不会升级它，因此本次仍通过新目录恢复。

```bash
mountpoint -q /data || { echo '/data 未挂载'; exit 1; }
mkdir -p /data/repeat_sft/logs

nohup bash dataset/run_base_pass4_repair.sh \
  --source-run runs/math-cot-base-pass4-10000-s42-grader-v2 \
  --out runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  >> /data/repeat_sft/logs/math-cot-base-pass4-timeouts-v1.log 2>&1 < /dev/null &

echo "PID=$!"
tail -n 40 -f /data/repeat_sft/logs/math-cot-base-pass4-timeouts-v1.log
```

脚本使用已有 vLLM 环境。会复制已生成的回答，**复用 v2 已完成的评分**，并把原来
`grades/errors.jsonl` 中的数学超时转成待判记录。旧目录所有内容保留；旧 v1 判分不会混入。
复制和恢复进度记录在 `migration.json` / `provenance/`，中断后重复同一命令即可。

根据这次日志，应复用前 1,800 题的 7,200 条回答以及已经完成的 v2 评分；实际数量由文件校验确定。
不会重跑已有推理，也不会从零重判已完成的 v2 评分。迁移后的 CPU 预检查通过后，先处理未判回答，再补做新推理。
已有超时不会在正常续跑时反复重试。

## 看结果

```text
/data/repeat_sft/runs/math-cot-base-pass4-10000-s42-timeouts-v1/report/report.html
```

报告和 `report/summary.json` 包含：

| 字段 | 含义 |
|---|---|
| `generated_questions` | 四次回答均已生成的题数 |
| `generated_attempts` | 已保存回答条数 |
| `completed_questions` | 四次评分均明确为正确或错误的题数 |
| `timeout_attempts` / `timeout_questions` | 尚未解决的超时回答条数 / 涉及题数 |
| `unprocessed_generated_attempts` | 已生成但还没判分、也没被列为超时的回答条数 |
| `pass_at_1` … `pass_at_4` | 仅以四次评分完整的题目计算，报告明确显示分母 |
| `generated_pass4_lower` / `generated_pass4_upper` | 以四次生成完整的题目为分母，未知评分取最坏/最好情况得到的 pass@4 区间 |
| `complete` | 所有题目是否均完成四次明确评分 |

上下界不是置信区间。已有一次正确的题目确定通过；已知四次均错误的题目确定不通过；
没有已知正确、但还有未知评分的题目暂不能确定。排除超时题后的点估计可能有偏差。

`report/pending_grading.jsonl` 保存待判回答的题目、题号、参考答案、提取答案、错误、尝试编号和完整回答的报告链接。
HTML 也有逐项链接。每批的 `grades/timeouts.jsonl` 是追加式超时历史；后来判定成功也不会删除历史。
`grades/graded.jsonl` 只保存明确的布尔评分，包含每次操作的时间上限和是否为超时重试。

所有生成完成而还有超时项时，进程正常退出，`progress.json` 的状态为
`generation_complete_pending_grading`。此时**不会写入代表全部评分完成的 `complete.json`**。

## 单独重试超时回答（CPU，不重新生成）

等正常流程退出后，运行下面命令。只重试当前待判的超时回答，每条在本次命令中尝试一次；
已成功评分的回答不再判分。再次执行会重试仍未解决的项。

```bash
nohup bash dataset/run_base_pass4_repair.sh \
  --source-run runs/math-cot-base-pass4-10000-s42-grader-v2 \
  --out runs/math-cot-base-pass4-10000-s42-timeouts-v1 \
  --stage retry-timeouts \
  --grading-timeout 60 \
  >> /data/repeat_sft/logs/math-cot-base-pass4-timeouts-retry.log 2>&1 < /dev/null &

echo "重试 PID=$!"
tail -n 40 -f /data/repeat_sft/logs/math-cot-base-pass4-timeouts-retry.log
```

成功的判定会追加保存，待判数量随之下降，报告同步更新。仍超时的表达式保留待判，可在报告里查看。
时间上限可用 `--grading-timeout` 调整（0–600 秒，不含 0）；该参数仅用于 `retry-timeouts`，普通判分仍为 15 秒。
停止主进程可用 `kill -TERM PID`；重启会跳过已成功的评分，仍待判的项可再次重试。

## 本地验证

无需下载模型或数据，可在安装 math-verify 0.8.0 的 Python 环境运行：

```bash
python -B -m unittest dataset.tests.test_pass4_timeouts dataset.tests.test_pass4_repair dataset.tests.test_base_pass4 -v
```

包括真实子进程超时清理、超时后继续所有批次、普通恢复跳过超时项、重试失败/成功、统计上下界、
中断恢复、v2 评分复用、旧目录字节不变，以及非超时错误仍停止。GPU 续跑需在 VM 验证。
