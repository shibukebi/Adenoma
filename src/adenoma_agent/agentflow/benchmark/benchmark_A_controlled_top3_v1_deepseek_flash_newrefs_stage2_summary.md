# Stage 2 DeepSeek Flash 新引用 contract 实验汇总

- 模型：`deepseek-flash`
- Thinking Mode：`enabled`
- `reasoning_effort`：`high`
- `max_new_tokens`：`12000`
- 输入样本：105 条（35 个 triplet × 3 种排列）
- 平均单条耗时：55.76s

## 结果

- `ready_for_retrieval`：**93/105（88.6%）**
- contract failed：**12/105（11.4%）**
- 新 H1/H2/H3 引用 contract 的主要引用类错误：**0 条**

## 失败原因

- **9 条**：`Model generation did not finish normally: length`
- **1 条**：`clue[4] retrieval description contains a diagnostic label`
- **1 条**：`Independent dysplasia assessment requires targets and retrieval descriptions`
- **1 条**：`clue[1] retrieval description contains a diagnostic label`
- **1 条**：`clue[5] retrieval description contains a diagnostic label`

失败样本：

| test_id | 原因 |
|---|---|
| A021 | Model generation did not finish normally: length |
| A028 | Model generation did not finish normally: length |
| A029 | Model generation did not finish normally: length |
| A031 | clue[4] retrieval description contains a diagnostic label |
| A032 | Model generation did not finish normally: length |
| A037 | Model generation did not finish normally: length |
| A050 | Independent dysplasia assessment requires targets and retrieval descriptions |
| A061 | clue[1] retrieval description contains a diagnostic label<br>clue[5] retrieval description contains a diagnostic label |
| A062 | Model generation did not finish normally: length |
| A066 | Model generation did not finish normally: length |
| A080 | Model generation did not finish normally: length |
| A096 | Model generation did not finish normally: length |

## 结论

新的临时引用设计已经消除了此前因完整疾病名称精确匹配造成的主要 contract failure。剩余失败主要是 Thinking Mode 生成长度不足（9 条）以及少数 retrieval description 直接包含诊断标签、dysplasia assessment 字段不足（3 条）。

## 输出文件

- [完整结果 CSV](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_deepseek_flash_newrefs_stage2_results.csv)
- [原始输出与校验 JSONL](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_deepseek_flash_newrefs_stage2_raw.jsonl)
- [运行 checkpoint](/data1/yuexin/Adenoma/run/stage2_benchmark_deepseek_flash_newrefs_20261109/checkpoint.json)
- [模型 artifacts](/data1/yuexin/Adenoma/run/stage2_benchmark_deepseek_flash_newrefs_20261109)