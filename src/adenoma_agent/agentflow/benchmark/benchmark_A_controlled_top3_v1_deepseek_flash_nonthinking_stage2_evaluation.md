# Benchmark A Stage 2 评分结果

输入文件：`benchmark_A_controlled_top3_v1_deepseek_flash_nonthinking_stage2_results.csv`

评分按照 `benchmark_A_stage2_scoring_rubric.md` 执行。逐条评分结果见：

`benchmark_A_controlled_top3_v1_deepseek_flash_nonthinking_stage2_scored.csv`

## 总体结果

| 指标 | 结果 |
|---|---:|
| 样本数 | 105 |
| 平均总分 | 89.23 / 100 |
| 中位数 | 87.50 / 100 |
| A（90–100） | 22 |
| B（75–89） | 82 |
| C（60–74） | 0 |
| D（<60） | 1 |
| 三个 pair 全覆盖 | 104 / 105 |

## 分维度均值

| 维度 | 平均分 |
|---|---:|
| Medical Correctness | 24.74 / 25 |
| Differential Coverage | 24.76 / 25 |
| Support Validity | 18.59 / 25 |
| Opposition Validity | 21.77 / 25 |
| H1 Counterevidence Quality | 24.52 / 25 |
| Visual Observability | 24.76 / 25 |
| Anatomical Context | 24.76 / 25 |
| Observation Scope | 24.76 / 25 |

Evidence Direction 的三个子项平均为 **21.63 / 25**。主要损失集中在 support direction，而不是形态描述或检索要求。

## 主要问题

| 标签 | 数量 | 说明 |
|---|---:|---|
| `DIRECTION_FLIP` | 82 | 至少一个 clue 的支持/反证假设与其形态学含义不一致，常见形式是 H1/H2/H3 与真实诊断对应关系错位。 |
| `INVALID_JSON` | 1 | A072 的 `planner_output` 无法解析。 |
| `PAIR_MISSING` | 1 | A072 因输出无法解析，三个 pair 均无法确认。 |
| `MEDICAL_ERROR` | 1 | A072 无法完成医学内容评分，按失败处理。 |

## 解释

这批结果在**形态 clue 的具体性、三对诊断覆盖、H&E 可观察性、解剖定位和观察范围**方面整体较强。104/105 条记录声称并列覆盖了 `H1_H2`、`H1_H3`、`H2_H3`。

主要风险是**证据方向与假设编号的绑定**。许多输出的 feature definition 本身是合理的，但 `supports_if_present` 或 `opposes_if_present` 把正确的形态特征绑定到了错误的 H 编号。例如在 `HP|SSL|TSA` 中，basal crypt dilation 应支持 H2（SSL）并削弱 H1（HP）；若写成支持 H1，就会触发 `DIRECTION_FLIP`。

因此，平均总分 89.23 不能解读为“可以直接用于证据更新”。当前结果更准确的结论是：**planner 能生成高覆盖率的候选形态学检索计划，但仍需修复 hypothesis ID 到诊断名称的映射及 evidence direction 校验。**

## 需要优先复核的记录

- **A072 / TRI24**：`planner_output` JSON 损坏，当前评分为 0 分。
- **A002、A003、A005、A006、A007、A008、A009、A011、A012、A014**：总分受方向错误上限规则影响，建议作为 evidence direction 修复样本。
- 其余带 `DIRECTION_FLIP` 的记录也应优先检查 `supports_if_present`、`opposes_if_present` 与 `hypothesis_set` 的对应关系。

## 评分实现

本次使用的可复现评分脚本：

`scripts/score_benchmark_A_stage2.py`

重新运行：

```bash
python3 scripts/score_benchmark_A_stage2.py
```

脚本会重新生成评分 CSV 和汇总 JSON。该脚本适合 benchmark 的批量预评审；触发 `DIRECTION_FLIP` 或 `MEDICAL_ERROR` 的记录仍应由病理专家进行最终 adjudication。

