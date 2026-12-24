# Stage 2 benchmark A 初步测试汇总

- 输入：`benchmark_A_controlled_top3_v1.csv`
- 样本数：**105**（35 个 triplet，每个 3 种 rank 排列）
- 模型：`Qwen/Qwen3-4B-Instruct-2507`（本次通过 OpenAI-compatible 18101 服务调用）
- 平均单条耗时：**40.18s**

## 执行状态

- 结构化 JSON 可解析：**102/105**；解析失败：**3/105**。
- 严格 contract 通过：**0/105**；contract_failed：**102/105**。
- 将 `10x`/`20x` 文字倍率转换为数值后重新校验：**53/102** 个计划通过；这只是诊断格式问题后的敏感性分析，不改写原始 LLM 输出。
- 102 个可解析计划均保留了输入的 leading hypothesis（102/102），均声明 `ready_for_retrieval`，均生成 4 条 morphology clues、3 个 differential pairs 和 mandatory dysplasia assessment。

## 主要校验失败原因

- `102` 次：clue[0] has invalid recommended magnifications
- `102` 次：clue[1] has invalid recommended magnifications
- `102` 次：clue[2] has invalid recommended magnifications
- `102` 次：clue[3] has invalid recommended magnifications
- `45` 次：Both supporting and counterevidence clues for H1 are required
- `6` 次：Invalid differential pair fields
- `5` 次：clue[2] retrieval description contains a diagnostic label
- `5` 次：clue[1] retrieval description contains a diagnostic label
- `3` 次：All three unique Top-3 pairs must be covered
- `1` 次：parse_failed: Expecting ',' delimiter: line 148 column 26 (char 10026)
- `1` 次：parse_failed: Expecting ',' delimiter: line 150 column 4 (char 10890)
- `1` 次：clue[3].opposes_if_present must reference supplied hypotheses
- `1` 次：clue[3].supports_if_present must reference supplied hypotheses
- `1` 次：parse_failed: Expecting ',' delimiter: line 78 column 165 (char 5105)
- `1` 次：clue[3] retrieval description contains a diagnostic label

其中最主要的问题是模型把推荐倍率输出成字符串 `"10x"`/`"20x"`，而当前校验器要求数值 `10`/`20`；这导致每个可解析样本至少触发 4 条倍率错误。其余失败主要来自 leading hypothesis 的 counterevidence/support 覆盖不足、pair 字段不完整，以及 retrieval description 中出现诊断标签。

## Triplet 覆盖

| triplet | 结果 |
|---|---|
| TRI01 | contract_failed=3 |
| TRI02 | contract_failed=3 |
| TRI03 | contract_failed=3 |
| TRI04 | contract_failed=3 |
| TRI05 | contract_failed=3 |
| TRI06 | contract_failed=3 |
| TRI07 | contract_failed=3 |
| TRI08 | contract_failed=3 |
| TRI09 | contract_failed=3 |
| TRI10 | contract_failed=3 |
| TRI11 | contract_failed=3 |
| TRI12 | contract_failed=3 |
| TRI13 | contract_failed=3 |
| TRI14 | contract_failed=3 |
| TRI15 | contract_failed=3 |
| TRI16 | contract_failed=3 |
| TRI17 | contract_failed=3 |
| TRI18 | contract_failed=3 |
| TRI19 | contract_failed=3 |
| TRI20 | contract_failed=2, parse_failed=1 |
| TRI21 | contract_failed=3 |
| TRI22 | contract_failed=3 |
| TRI23 | contract_failed=3 |
| TRI24 | contract_failed=3 |
| TRI25 | contract_failed=3 |
| TRI26 | contract_failed=3 |
| TRI27 | contract_failed=2, parse_failed=1 |
| TRI28 | contract_failed=3 |
| TRI29 | contract_failed=3 |
| TRI30 | contract_failed=2, parse_failed=1 |
| TRI31 | contract_failed=3 |
| TRI32 | contract_failed=3 |
| TRI33 | contract_failed=3 |
| TRI34 | contract_failed=3 |
| TRI35 | contract_failed=3 |

## 输出文件

- 完整结果表：[benchmark_A_controlled_top3_v1_stage2_results.csv](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_stage2_results.csv)
- 每条原始响应和校验详情：[benchmark_A_controlled_top3_v1_stage2_raw.jsonl](/data1/yuexin/Adenoma/src/adenoma_agent/agentflow/benchmark/benchmark_A_controlled_top3_v1_stage2_raw.jsonl)