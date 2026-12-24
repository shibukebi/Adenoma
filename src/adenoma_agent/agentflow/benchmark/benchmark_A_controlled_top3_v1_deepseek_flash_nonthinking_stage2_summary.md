# Stage 2 DeepSeek Flash 非思考模式实验汇总

- 模型：`deepseek-flash`
- Thinking Mode：`disabled`
- `reasoning_effort`：`none`
- `max_new_tokens`：`12000`
- 样本数：105（35 个 triplet × 3 种排列）
- 平均单条耗时：13.22s

## 结果

- `ready_for_retrieval`：**104/105（99.0%）**
- 失败：**1/105（1.0%）
- H1/H2/H3 引用 contract 错误：**0 条**
- retrieval description 诊断标签错误：**0 条**
- dysplasia 数组格式错误：**0 条**

## 失败样本

| test_id | 原因 |
|---|---|
| A072 | Expecting ',' delimiter: line 105 column 5642 (char 12701) |

## 与 Thinking Mode 对比

| 指标 | Thinking Mode + high | 非思考模式 |
|---|---:|---:|
| 通过率 | 93/105（88.6%） | 104/105（99.0%） |
| 平均单条耗时 | 55.76s | 13.22s |
| 主要失败 | 长度截断、少量字段/文本违规 | 1 条 JSON 解析失败 |

非思考模式在本次结构化 Stage 2 benchmark 中通过率更高、速度更快；代价是关闭了模型的显式推理过程，适合当前以结构化 JSON contract 为主的批量规划任务。

## 输出文件

- [结果 CSV](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_deepseek_flash_nonthinking_stage2_results.csv)
- [原始输出 JSONL](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_deepseek_flash_nonthinking_stage2_raw.jsonl)
- [汇总报告](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_deepseek_flash_nonthinking_stage2_summary.md)
- [Checkpoint](/data1/yuexin/Adenoma/run/stage2_benchmark_deepseek_flash_nonthinking_20261109/checkpoint.json)