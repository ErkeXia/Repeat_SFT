# 250 条 reasoning trace：15 类动作校准集

共 250 题、1573 步；15 类标签。

按用户指定的映射转换既有抽取标注，原步骤顺序、数量和 desc 原样保留。相邻步骤即使映射到同一类，也不合并。没有重新调用模型、重新划分步骤或改写解答。

**标注范围：** `reasoning_trace` 是原 response 中 `<think>` 与 `</think>` 之间的原样文本；原完整 response 同时保留。Final Answer 区域不纳入步骤标注输入。

**校准限制：** 这次做了映射和数据一致性检查，没有逐步重新人工确认内容。既有步骤没有原文起止区间，所有 `steps[].span` 为 null，不支持字符／token 边界 F1。若要严格评估切分边界，需要先为参考步骤补充区间标注。

A15 本批数量见下表；零样本类别无法据此估计分类召回率。

## 重建

在仓库根目录运行（仅本地 CPU，标准库）：

```bash
python -B dataset/build_action_calibration.py
```

默认读取原 random-250-from-pass4-s42 目录与 dataset/action_taxonomy_15.json。相同输入重复执行会校验并复用；更新标注或映射后请用 --out 指定新版本目录。任何未在映射中列出的动作归 A15，并在 summary.unknown_actions 和 steps[].mapping_status 中明确列为待审查。未映射动作：无，当前原动作均已覆盖。

本目录的 .gitattributes 保留导出文件的原始字节，避免 Git 上传／拉取时转换换行导致哈希改变。

## 文件

- `gold.jsonl`：每题一行，含完整 response、reasoning_trace、15 类动作步骤与原标签。
- `inputs.jsonl`：给待测模型的题目和 trace，不含参考步骤、标签或短答案字段。
- `steps.jsonl`：逐步骤展开，便于筛选和分析。
- `taxonomy.json`：15 类及用户指定的 42 个原动作映射。
- `source_extraction.jsonl`：转换前抽取标注的原始副本。
- `model_instructions.md`：待测模型输出格式与标签清单。
- `summary.json`、`action_counts.csv`、`mapping_counts.csv`：类别／映射覆盖统计。
- `readable/`：逐题原文与映射后的步骤总结。
- `manifest.json`、`code/`：输入输出哈希与构建代码。

## 使用方式

把 `model_instructions.md` 和 `inputs.jsonl` 的单题记录交给待测模型，保存其 JSON 输出。评测时按 question_id 对齐。保留 gold，不把参考步骤作为测试时的输入。若将部分 gold 用作 few-shot 示例或调参，它们应从最终独立测试分数中排除。

分类可先在给定参考步骤的条件下检查标签；端到端划分则需先对齐预测步骤与参考步骤。建议分别记录步骤数差异、动作序列编辑距离、对齐后的分类准确率及逐类结果，并人工抽查总结是否忠于原文。自然语言 desc 不适合用字符串完全相等判定质量。不同切分粒度可能产生同样合理的总结，不应直接按 step_id 硬配对判错。

## 类别分布

| ID | 类别 | 步骤数 | 涉及题数 |
|---|---|---:|---:|
| A01 | Strategy Selection & Setup | 21 | 21 |
| A02 | Example Probing & Pattern Induction | 70 | 60 |
| A03 | Representation & Structural Reduction | 211 | 162 |
| A04 | Constraint Formulation & Substitution | 177 | 150 |
| A05 | Search Space & Feasibility Restriction | 43 | 42 |
| A06 | Bounding, Monotonicity & Invariance | 59 | 56 |
| A07 | Case Decomposition & Evaluation | 64 | 51 |
| A08 | Candidate Generation & Filtering | 105 | 82 |
| A09 | Result Derivation & Aggregation | 135 | 126 |
| A10 | Approach Rejection & Deferral | 61 | 56 |
| A11 | Error & Interpretation Revision | 87 | 74 |
| A12 | Explicit & Scope Verification | 275 | 191 |
| A13 | Derivation Review | 71 | 70 |
| A14 | Cross-Method & Approx Verification | 194 | 139 |
| A15 | Other Structural Step | 0 | 0 |

## 阅读索引

- [001 · row 26 · 6 steps](readable/001-row-00026.md)
- [002 · row 17929 · 7 steps](readable/002-row-17929.md)
- [003 · row 18761 · 7 steps](readable/003-row-18761.md)
- [004 · row 1609 · 7 steps](readable/004-row-01609.md)
- [005 · row 4359 · 5 steps](readable/005-row-04359.md)
- [006 · row 9551 · 6 steps](readable/006-row-09551.md)
- [007 · row 14424 · 7 steps](readable/007-row-14424.md)
- [008 · row 20431 · 7 steps](readable/008-row-20431.md)
- [009 · row 4302 · 7 steps](readable/009-row-04302.md)
- [010 · row 18689 · 7 steps](readable/010-row-18689.md)
- [011 · row 1028 · 6 steps](readable/011-row-01028.md)
- [012 · row 14610 · 6 steps](readable/012-row-14610.md)
- [013 · row 15003 · 7 steps](readable/013-row-15003.md)
- [014 · row 17323 · 7 steps](readable/014-row-17323.md)
- [015 · row 16732 · 7 steps](readable/015-row-16732.md)
- [016 · row 2527 · 6 steps](readable/016-row-02527.md)
- [017 · row 9722 · 6 steps](readable/017-row-09722.md)
- [018 · row 16310 · 7 steps](readable/018-row-16310.md)
- [019 · row 14798 · 7 steps](readable/019-row-14798.md)
- [020 · row 14813 · 6 steps](readable/020-row-14813.md)
- [021 · row 17912 · 7 steps](readable/021-row-17912.md)
- [022 · row 2365 · 6 steps](readable/022-row-02365.md)
- [023 · row 3019 · 6 steps](readable/023-row-03019.md)
- [024 · row 8169 · 7 steps](readable/024-row-08169.md)
- [025 · row 15707 · 7 steps](readable/025-row-15707.md)
- [026 · row 20092 · 6 steps](readable/026-row-20092.md)
- [027 · row 19861 · 6 steps](readable/027-row-19861.md)
- [028 · row 4436 · 6 steps](readable/028-row-04436.md)
- [029 · row 20325 · 6 steps](readable/029-row-20325.md)
- [030 · row 960 · 7 steps](readable/030-row-00960.md)
- [031 · row 761 · 6 steps](readable/031-row-00761.md)
- [032 · row 7262 · 7 steps](readable/032-row-07262.md)
- [033 · row 19511 · 6 steps](readable/033-row-19511.md)
- [034 · row 10790 · 7 steps](readable/034-row-10790.md)
- [035 · row 13000 · 7 steps](readable/035-row-13000.md)
- [036 · row 4617 · 7 steps](readable/036-row-04617.md)
- [037 · row 8679 · 7 steps](readable/037-row-08679.md)
- [038 · row 8848 · 6 steps](readable/038-row-08848.md)
- [039 · row 1568 · 7 steps](readable/039-row-01568.md)
- [040 · row 9337 · 7 steps](readable/040-row-09337.md)
- [041 · row 468 · 7 steps](readable/041-row-00468.md)
- [042 · row 12391 · 6 steps](readable/042-row-12391.md)
- [043 · row 3345 · 6 steps](readable/043-row-03345.md)
- [044 · row 10909 · 7 steps](readable/044-row-10909.md)
- [045 · row 5263 · 6 steps](readable/045-row-05263.md)
- [046 · row 17512 · 7 steps](readable/046-row-17512.md)
- [047 · row 9478 · 6 steps](readable/047-row-09478.md)
- [048 · row 14517 · 6 steps](readable/048-row-14517.md)
- [049 · row 1770 · 5 steps](readable/049-row-01770.md)
- [050 · row 7126 · 7 steps](readable/050-row-07126.md)
- [051 · row 15239 · 6 steps](readable/051-row-15239.md)
- [052 · row 17777 · 7 steps](readable/052-row-17777.md)
- [053 · row 14654 · 4 steps](readable/053-row-14654.md)
- [054 · row 20272 · 4 steps](readable/054-row-20272.md)
- [055 · row 11719 · 6 steps](readable/055-row-11719.md)
- [056 · row 17027 · 6 steps](readable/056-row-17027.md)
- [057 · row 13551 · 7 steps](readable/057-row-13551.md)
- [058 · row 1949 · 7 steps](readable/058-row-01949.md)
- [059 · row 11492 · 7 steps](readable/059-row-11492.md)
- [060 · row 15189 · 5 steps](readable/060-row-15189.md)
- [061 · row 2535 · 7 steps](readable/061-row-02535.md)
- [062 · row 19538 · 7 steps](readable/062-row-19538.md)
- [063 · row 9260 · 7 steps](readable/063-row-09260.md)
- [064 · row 19108 · 4 steps](readable/064-row-19108.md)
- [065 · row 3480 · 7 steps](readable/065-row-03480.md)
- [066 · row 18767 · 7 steps](readable/066-row-18767.md)
- [067 · row 5011 · 7 steps](readable/067-row-05011.md)
- [068 · row 14716 · 6 steps](readable/068-row-14716.md)
- [069 · row 13505 · 7 steps](readable/069-row-13505.md)
- [070 · row 6676 · 6 steps](readable/070-row-06676.md)
- [071 · row 16672 · 6 steps](readable/071-row-16672.md)
- [072 · row 7162 · 6 steps](readable/072-row-07162.md)
- [073 · row 3453 · 7 steps](readable/073-row-03453.md)
- [074 · row 17715 · 6 steps](readable/074-row-17715.md)
- [075 · row 2953 · 7 steps](readable/075-row-02953.md)
- [076 · row 14836 · 5 steps](readable/076-row-14836.md)
- [077 · row 19870 · 7 steps](readable/077-row-19870.md)
- [078 · row 13140 · 7 steps](readable/078-row-13140.md)
- [079 · row 19028 · 7 steps](readable/079-row-19028.md)
- [080 · row 12079 · 7 steps](readable/080-row-12079.md)
- [081 · row 5925 · 6 steps](readable/081-row-05925.md)
- [082 · row 9783 · 6 steps](readable/082-row-09783.md)
- [083 · row 14826 · 5 steps](readable/083-row-14826.md)
- [084 · row 20430 · 6 steps](readable/084-row-20430.md)
- [085 · row 12990 · 7 steps](readable/085-row-12990.md)
- [086 · row 751 · 7 steps](readable/086-row-00751.md)
- [087 · row 14399 · 6 steps](readable/087-row-14399.md)
- [088 · row 18116 · 7 steps](readable/088-row-18116.md)
- [089 · row 15225 · 6 steps](readable/089-row-15225.md)
- [090 · row 8320 · 5 steps](readable/090-row-08320.md)
- [091 · row 12515 · 7 steps](readable/091-row-12515.md)
- [092 · row 2054 · 6 steps](readable/092-row-02054.md)
- [093 · row 2018 · 6 steps](readable/093-row-02018.md)
- [094 · row 17911 · 5 steps](readable/094-row-17911.md)
- [095 · row 540 · 7 steps](readable/095-row-00540.md)
- [096 · row 2215 · 7 steps](readable/096-row-02215.md)
- [097 · row 9825 · 7 steps](readable/097-row-09825.md)
- [098 · row 8612 · 6 steps](readable/098-row-08612.md)
- [099 · row 11517 · 6 steps](readable/099-row-11517.md)
- [100 · row 11798 · 6 steps](readable/100-row-11798.md)
- [101 · row 9737 · 6 steps](readable/101-row-09737.md)
- [102 · row 20144 · 5 steps](readable/102-row-20144.md)
- [103 · row 12131 · 7 steps](readable/103-row-12131.md)
- [104 · row 5406 · 6 steps](readable/104-row-05406.md)
- [105 · row 7286 · 5 steps](readable/105-row-07286.md)
- [106 · row 15973 · 5 steps](readable/106-row-15973.md)
- [107 · row 16664 · 7 steps](readable/107-row-16664.md)
- [108 · row 16812 · 5 steps](readable/108-row-16812.md)
- [109 · row 12937 · 7 steps](readable/109-row-12937.md)
- [110 · row 3083 · 7 steps](readable/110-row-03083.md)
- [111 · row 18355 · 5 steps](readable/111-row-18355.md)
- [112 · row 14834 · 7 steps](readable/112-row-14834.md)
- [113 · row 11401 · 6 steps](readable/113-row-11401.md)
- [114 · row 12110 · 4 steps](readable/114-row-12110.md)
- [115 · row 14954 · 6 steps](readable/115-row-14954.md)
- [116 · row 5641 · 6 steps](readable/116-row-05641.md)
- [117 · row 6540 · 6 steps](readable/117-row-06540.md)
- [118 · row 17843 · 6 steps](readable/118-row-17843.md)
- [119 · row 20347 · 6 steps](readable/119-row-20347.md)
- [120 · row 406 · 7 steps](readable/120-row-00406.md)
- [121 · row 9701 · 6 steps](readable/121-row-09701.md)
- [122 · row 17149 · 5 steps](readable/122-row-17149.md)
- [123 · row 2704 · 5 steps](readable/123-row-02704.md)
- [124 · row 13923 · 7 steps](readable/124-row-13923.md)
- [125 · row 8270 · 5 steps](readable/125-row-08270.md)
- [126 · row 19525 · 5 steps](readable/126-row-19525.md)
- [127 · row 3662 · 7 steps](readable/127-row-03662.md)
- [128 · row 2095 · 5 steps](readable/128-row-02095.md)
- [129 · row 16004 · 6 steps](readable/129-row-16004.md)
- [130 · row 18611 · 6 steps](readable/130-row-18611.md)
- [131 · row 10495 · 7 steps](readable/131-row-10495.md)
- [132 · row 2994 · 5 steps](readable/132-row-02994.md)
- [133 · row 4678 · 6 steps](readable/133-row-04678.md)
- [134 · row 18025 · 7 steps](readable/134-row-18025.md)
- [135 · row 18194 · 6 steps](readable/135-row-18194.md)
- [136 · row 19677 · 7 steps](readable/136-row-19677.md)
- [137 · row 1266 · 7 steps](readable/137-row-01266.md)
- [138 · row 17471 · 6 steps](readable/138-row-17471.md)
- [139 · row 8565 · 6 steps](readable/139-row-08565.md)
- [140 · row 14630 · 7 steps](readable/140-row-14630.md)
- [141 · row 8924 · 7 steps](readable/141-row-08924.md)
- [142 · row 12315 · 5 steps](readable/142-row-12315.md)
- [143 · row 17031 · 5 steps](readable/143-row-17031.md)
- [144 · row 4232 · 5 steps](readable/144-row-04232.md)
- [145 · row 11728 · 7 steps](readable/145-row-11728.md)
- [146 · row 7350 · 6 steps](readable/146-row-07350.md)
- [147 · row 3108 · 6 steps](readable/147-row-03108.md)
- [148 · row 4825 · 6 steps](readable/148-row-04825.md)
- [149 · row 13319 · 6 steps](readable/149-row-13319.md)
- [150 · row 7046 · 5 steps](readable/150-row-07046.md)
- [151 · row 1218 · 7 steps](readable/151-row-01218.md)
- [152 · row 13876 · 7 steps](readable/152-row-13876.md)
- [153 · row 6419 · 6 steps](readable/153-row-06419.md)
- [154 · row 6582 · 6 steps](readable/154-row-06582.md)
- [155 · row 1610 · 6 steps](readable/155-row-01610.md)
- [156 · row 12864 · 7 steps](readable/156-row-12864.md)
- [157 · row 12715 · 4 steps](readable/157-row-12715.md)
- [158 · row 12191 · 6 steps](readable/158-row-12191.md)
- [159 · row 2380 · 7 steps](readable/159-row-02380.md)
- [160 · row 7765 · 7 steps](readable/160-row-07765.md)
- [161 · row 12662 · 6 steps](readable/161-row-12662.md)
- [162 · row 9496 · 4 steps](readable/162-row-09496.md)
- [163 · row 19475 · 6 steps](readable/163-row-19475.md)
- [164 · row 11905 · 7 steps](readable/164-row-11905.md)
- [165 · row 11498 · 7 steps](readable/165-row-11498.md)
- [166 · row 17527 · 7 steps](readable/166-row-17527.md)
- [167 · row 16790 · 6 steps](readable/167-row-16790.md)
- [168 · row 6207 · 7 steps](readable/168-row-06207.md)
- [169 · row 19280 · 6 steps](readable/169-row-19280.md)
- [170 · row 1584 · 7 steps](readable/170-row-01584.md)
- [171 · row 17569 · 7 steps](readable/171-row-17569.md)
- [172 · row 4809 · 7 steps](readable/172-row-04809.md)
- [173 · row 16739 · 7 steps](readable/173-row-16739.md)
- [174 · row 7876 · 7 steps](readable/174-row-07876.md)
- [175 · row 14119 · 7 steps](readable/175-row-14119.md)
- [176 · row 8352 · 5 steps](readable/176-row-08352.md)
- [177 · row 8606 · 6 steps](readable/177-row-08606.md)
- [178 · row 12363 · 6 steps](readable/178-row-12363.md)
- [179 · row 7450 · 7 steps](readable/179-row-07450.md)
- [180 · row 7260 · 7 steps](readable/180-row-07260.md)
- [181 · row 137 · 7 steps](readable/181-row-00137.md)
- [182 · row 4155 · 6 steps](readable/182-row-04155.md)
- [183 · row 14559 · 7 steps](readable/183-row-14559.md)
- [184 · row 14356 · 6 steps](readable/184-row-14356.md)
- [185 · row 18036 · 7 steps](readable/185-row-18036.md)
- [186 · row 7850 · 7 steps](readable/186-row-07850.md)
- [187 · row 13883 · 7 steps](readable/187-row-13883.md)
- [188 · row 790 · 5 steps](readable/188-row-00790.md)
- [189 · row 3967 · 7 steps](readable/189-row-03967.md)
- [190 · row 19169 · 7 steps](readable/190-row-19169.md)
- [191 · row 18157 · 6 steps](readable/191-row-18157.md)
- [192 · row 969 · 6 steps](readable/192-row-00969.md)
- [193 · row 10540 · 6 steps](readable/193-row-10540.md)
- [194 · row 1454 · 6 steps](readable/194-row-01454.md)
- [195 · row 400 · 7 steps](readable/195-row-00400.md)
- [196 · row 2665 · 7 steps](readable/196-row-02665.md)
- [197 · row 6926 · 7 steps](readable/197-row-06926.md)
- [198 · row 19866 · 6 steps](readable/198-row-19866.md)
- [199 · row 14089 · 4 steps](readable/199-row-14089.md)
- [200 · row 13500 · 6 steps](readable/200-row-13500.md)
- [201 · row 9904 · 6 steps](readable/201-row-09904.md)
- [202 · row 16517 · 7 steps](readable/202-row-16517.md)
- [203 · row 80 · 6 steps](readable/203-row-00080.md)
- [204 · row 13508 · 6 steps](readable/204-row-13508.md)
- [205 · row 1682 · 7 steps](readable/205-row-01682.md)
- [206 · row 2763 · 6 steps](readable/206-row-02763.md)
- [207 · row 1418 · 6 steps](readable/207-row-01418.md)
- [208 · row 8430 · 5 steps](readable/208-row-08430.md)
- [209 · row 15621 · 7 steps](readable/209-row-15621.md)
- [210 · row 5769 · 6 steps](readable/210-row-05769.md)
- [211 · row 3263 · 6 steps](readable/211-row-03263.md)
- [212 · row 11017 · 7 steps](readable/212-row-11017.md)
- [213 · row 19350 · 7 steps](readable/213-row-19350.md)
- [214 · row 2745 · 7 steps](readable/214-row-02745.md)
- [215 · row 19399 · 7 steps](readable/215-row-19399.md)
- [216 · row 1506 · 6 steps](readable/216-row-01506.md)
- [217 · row 9649 · 7 steps](readable/217-row-09649.md)
- [218 · row 11937 · 7 steps](readable/218-row-11937.md)
- [219 · row 13620 · 6 steps](readable/219-row-13620.md)
- [220 · row 17670 · 7 steps](readable/220-row-17670.md)
- [221 · row 7603 · 6 steps](readable/221-row-07603.md)
- [222 · row 14536 · 6 steps](readable/222-row-14536.md)
- [223 · row 13347 · 7 steps](readable/223-row-13347.md)
- [224 · row 7489 · 7 steps](readable/224-row-07489.md)
- [225 · row 7537 · 7 steps](readable/225-row-07537.md)
- [226 · row 5653 · 5 steps](readable/226-row-05653.md)
- [227 · row 19063 · 6 steps](readable/227-row-19063.md)
- [228 · row 9057 · 5 steps](readable/228-row-09057.md)
- [229 · row 4208 · 7 steps](readable/229-row-04208.md)
- [230 · row 7298 · 7 steps](readable/230-row-07298.md)
- [231 · row 18134 · 6 steps](readable/231-row-18134.md)
- [232 · row 6499 · 7 steps](readable/232-row-06499.md)
- [233 · row 1551 · 6 steps](readable/233-row-01551.md)
- [234 · row 2874 · 7 steps](readable/234-row-02874.md)
- [235 · row 10441 · 7 steps](readable/235-row-10441.md)
- [236 · row 1116 · 5 steps](readable/236-row-01116.md)
- [237 · row 16322 · 7 steps](readable/237-row-16322.md)
- [238 · row 14677 · 4 steps](readable/238-row-14677.md)
- [239 · row 632 · 6 steps](readable/239-row-00632.md)
- [240 · row 20225 · 6 steps](readable/240-row-20225.md)
- [241 · row 7122 · 7 steps](readable/241-row-07122.md)
- [242 · row 2992 · 6 steps](readable/242-row-02992.md)
- [243 · row 15147 · 7 steps](readable/243-row-15147.md)
- [244 · row 17572 · 6 steps](readable/244-row-17572.md)
- [245 · row 15254 · 6 steps](readable/245-row-15254.md)
- [246 · row 13280 · 6 steps](readable/246-row-13280.md)
- [247 · row 20308 · 7 steps](readable/247-row-20308.md)
- [248 · row 3099 · 7 steps](readable/248-row-03099.md)
- [249 · row 9679 · 6 steps](readable/249-row-09679.md)
- [250 · row 13380 · 7 steps](readable/250-row-13380.md)
