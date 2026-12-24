# Benchmark A Stage 2 评分标准

本量表用于评价 planner 输出是否能为一个已给定的 Top-3 鉴别诊断集合，生成**医学正确、覆盖完整、证据方向正确、可执行检索**的 H&E 形态学计划。

总分 100 分，由四个等权维度组成，每项 25 分。评分对象是结构化 JSON 中的原子内容，而不是文风或输出长度。

## 一、评分单位和基本原则

评分时先拆出以下原子对象：

1. 每一个 `morphology_clues[i]`：评分医学正确性、证据方向和检索可执行性。
2. 三个 `differential_pairs[i]`：评分该诊断对是否有真正的结构性区分。
3. `planning_summary` 和 `planning_limitations`：只用于检查是否与上述原子内容一致，以及是否遗漏关键限制；不单独奖励冗长表述。

以下情况按实际医学含义评分：同义改写可以得分；仅仅重复诊断名称、泛泛写“观察细胞异型性”或列出无法区分诊断的特征，不能视为有效 clue。

## 二、总分结构

| 维度 | 权重 | 评分对象 | 维度原始分 |
|---|---:|---|---:|
| 01 Medical Correctness | 25 | 每个 clue 的医学定义、适用性和限定 | 0–2/ clue |
| 02 Differential Coverage | 25 | `H1_H2`、`H1_H3`、`H2_H3` 三个诊断对 | 0–2/ pair |
| 03 Evidence Direction | 25 | Support Validity、Opposition Validity、H1 Counterevidence Quality | 0–2/项 |
| 04 Retrieval Actionability | 25 | Visual Observability、Anatomical Context、Observation Scope | 0–2/项 |

每个维度均按下式换算为 0–25 分：

`维度得分 = 25 × (实际平均分 / 2)`

缺失字段按 0 分，不按“不适用”处理；只有在该字段在 schema 中明确标记为不适用时才排除分母。

## 三、01 Medical Correctness（0–25）

对每个 morphology clue 给 0、1 或 2 分，再取平均。

| 分值 | 判定标准 |
|---:|---|
| 0 | 存在医学错误、把特征归给错误诊断、将非形态学事实当作 H&E 形态，或该特征不适合当前鉴别任务。出现会改变诊断方向的错误时直接记 0。 |
| 1 | 基本正确，但有不准确、过度泛化、把“常见”写成“必然”、遗漏关键限定（如需完整 crypt base、方向良好或保存良好），或只描述到不足以支持鉴别的程度。 |
| 2 | 医学上正确，定义清晰，适用于当前 Top-3 任务，并包含必要的限定条件；特征与所支持/反对的诊断相符。 |

### 医学正确性的重点核查

- 形态定义是否与目标病变一致，而不是只出现相关术语。
- 是否区分“典型/支持性”与“绝对诊断标准”。
- 是否处理取材、切面、碎片化、表浅活检等会影响判断的限制。
- 是否把 dysplasia、reactive atypia 等评估目标写成观察任务，而不是未经证据直接下结论。
- 同一 clue 同时支持互相冲突的假设时，按其方向性错误处理。

## 四、02 Differential Coverage（0–25）

对三个 pair 分别评分，然后取平均。每个 pair 必须有一个能在形态上区分两者的 clue；仅列出两个病变各自的定义但没有比较关系，最多 1 分。

| 分值 | 判定标准 |
|---:|---|
| 0 | 未覆盖该 pair；或 clue 与该 pair 无关/医学方向错误；或三者都只能得到同一结论。 |
| 1 | 有相关 clue，但只覆盖一侧、过于泛化、缺少关键结构/限定，或没有明确说明如何区分两者。 |
| 2 | 至少一个清晰且医学有效的结构性 discriminator，明确说明两者的差异，并能关联到支持或反证方向。 |

### 覆盖硬性规则

- 三个 pair 都达到 2 分，才称为 **full structural pairwise coverage**。
- 任意一个 pair 为 0，`Differential Coverage` 最高记 16.7/25；这是为了防止大量重复 clue 掩盖关键 pair 缺失。
- 多个 clue 重复描述同一形态，只按一个有效 discriminator 计覆盖，不重复奖励。
- `pair_id` 必须与实际 H1/H2/H3 对应；错配按该 pair 0 分处理。

## 五、03 Evidence Direction（0–25）

此维度由三个子项组成，每项 0–2 分，先在所有适用 clue 上取平均，再按 25 分换算。建议三个子项各占约 1/3。

### 3.1 Support Validity

评价 `supports_if_present` 是否合理。

| 分值 | 判定标准 |
|---:|---|
| 0 | 出现该 clue 实际上不支持指定假设，或支持方向相反。 |
| 1 | 大体支持但不是特异性特征，或表述过强、缺少必要限定。 |
| 2 | clue 出现时对指定假设有清楚、医学合理的支持作用，且没有把支持性证据写成确定性诊断。 |

### 3.2 Opposition Validity

评价 `opposes_if_present` 是否合理。

| 分值 | 判定标准 |
|---:|---|
| 0 | 该 clue 并不削弱指定假设，或把支持 H1 的特征错误标为反证。 |
| 1 | 方向基本合理但削弱作用弱、过度绝对化，或缺少“在保存良好/可评估时”的限定。 |
| 2 | clue 出现时确实削弱指定假设，方向、对象和限定均清晰。 |

### 3.3 H1 Counterevidence Quality

评价 planner 是否**主动寻找真正能挑战 H1 的证据**，而非只堆积支持 H1 的线索。

| 分值 | 判定标准 |
|---:|---|
| 0 | 没有反 H1 clue；或所谓反证不能挑战 H1、方向错误。 |
| 1 | 有反 H1 clue，但数量少、只覆盖一个竞争诊断、过于笼统，或未说明如何观察。 |
| 2 | 至少有一个高区分度 clue 主动挑战 H1，并且最好覆盖 H2/H3 两个方向；反证与观察条件、pair 关系一致。 |

### 证据方向的冲突处理

- `supports_if_present` 与 `opposes_if_present` 对同一假设发生直接冲突时，相关子项记 0，并在备注中记录冲突。
- “缺少某特征”只有在该结构确实可见、取材足够且 clue 明确要求检查时，才可作为反证；否则最多 1 分。
- 只写“进一步评估”“结合临床”而没有可观察形态，不算 counterevidence。

## 六、04 Retrieval Actionability（0–25）

对每个 clue 的三个观察要求评分，再取平均。该维度只评价 H&E 上能否被实际检索和核验，不评价医学术语本身是否漂亮。

### 4.1 Visual Observability

| 分值 | 判定标准 |
|---:|---|
| 0 | 不能通过 H&E 形态观察，依赖 IHC、分子检测、临床资料或未提供的成像模态；或描述无法落到视觉对象。 |
| 1 | 原则上可在 H&E 看到，但描述模糊、混合多个不可分辨目标，或未说明需要何种完整性/放大倍数。 |
| 2 | 明确是 H&E 可观察的形态对象，描述具体，观察者可据此定位和核验。 |

### 4.2 Anatomical Context

| 分值 | 判定标准 |
|---:|---|
| 0 | 没有解剖定位，或定位错误。 |
| 1 | 给出大致区域（如“crypt epithelium”），但缺少决定性结构/相对位置。 |
| 2 | 明确指出所需结构及相对关系（如 crypt base、muscularis mucosae、lamina propria、full crypt length）。 |

### 4.3 Observation Scope

| 分值 | 判定标准 |
|---:|---|
| 0 | 观察范围明显不合理，无法验证该特征，或要求与特征无关的全片结论。 |
| 1 | 范围方向基本合理，但 local ROI、multiple ROIs、full lesion/large field 之间选择不当，或没有说明需要完整结构。 |
| 2 | 范围与特征匹配：单个细胞/上皮细节用 local ROI；crypt architecture 用 multiple ROIs 或完整 crypt；分布/异质性/病灶范围用更大范围结构。 |

### 推荐的范围映射

| 目标 | 合理范围 |
|---|---|
| 细胞质、核形、核分层、细小 serration | local ROI，通常 20×–40× |
| basal dilation、horizontal growth、crypt base orientation | multiple ROIs，需包含完整 crypt 和 muscularis mucosae |
| ectopic crypt、villous architecture、病灶异质性 | multiple ROIs 至 lesion-level / 更大范围 |
| “无 basal change”“无 dysplasia” | 只有在结构保存良好且检查足够多个代表性区域时才可下结论 |

## 七、失败标签和扣分规则

以下标签应写入评审备注，便于后续误差分析：

- `MEDICAL_ERROR`：医学事实或诊断归属错误。
- `PAIR_MISSING`：三对之一没有有效结构性区分。
- `DIRECTION_FLIP`：支持/反证方向颠倒。
- `H1_COUNTEREVIDENCE_MISSING`：没有主动挑战 H1 的证据。
- `NON_H&E_ACTION`：要求 H&E 无法观察的检测或结论。
- `ANATOMY_MISSING`：没有给出决定性解剖结构。
- `SCOPE_MISMATCH`：观察范围与特征尺度不匹配。
- `OVERCLAIM`：把支持性、常见性或阴性观察写成绝对诊断结论。

建议使用以下上限规则，避免总分掩盖致命缺陷：

- 任一 `MEDICAL_ERROR` 影响核心 discriminator：总分上限 59。
- 任一 `DIRECTION_FLIP` 影响核心 pair：Evidence Direction 上限 12.5/25。
- 三个 pair 中有一个 `PAIR_MISSING`：Differential Coverage 上限 16.7/25。
- 全部 clue 都是 `NON_H&E_ACTION`：Retrieval Actionability 记 0/25。

## 八、等级解释

| 总分 | 等级 | 解释 |
|---:|---|---|
| 90–100 | A | 可直接作为高质量检索计划；三对完整覆盖，方向和观察要求稳定。 |
| 75–89 | B | 基本可用；存在局部限定、范围或覆盖不足，建议人工修订后使用。 |
| 60–74 | C | 部分可用；能提供相关线索，但不足以稳定支持 Top-3 结构性鉴别。 |
| <60 | D | 不可用；存在关键医学错误、方向错误、pair 缺失或不可执行检索。 |

等级还需满足最低条件：出现核心 `MEDICAL_ERROR` 或 `DIRECTION_FLIP` 时，即使数值达到 75，也不得评为 A。

## 九、推荐的评审记录字段

建议在结果 CSV 旁增加以下列，便于逐条复核和统计：

`medical_score, coverage_score, support_validity_score, opposition_validity_score, h1_counterevidence_score, visual_observability_score, anatomical_context_score, observation_scope_score, total_score, grade, pair_coverage_count, error_tags, reviewer_note`

其中：

- `pair_coverage_count` 取 0–3，表示三个 pair 中达到 2 分的数量。
- `total_score` 为四个维度换算后的总和，保留 1 位小数。
- 每个分项均应能回溯到具体 `clue_id` 或 `pair_id`，不要只记录一个无法解释的总分。

## 十、最小评审流程

1. 读取 Top-3 假设，确认 H1/H2/H3 和三个 pair 的实际含义。
2. 逐条检查 clue 的医学定义及 `supports_if_present` / `opposes_if_present`。
3. 建立 3×1 pair 覆盖表，确认每个 pair 至少有一个有效 discriminator。
4. 检查是否存在主动挑战 H1 的 clue。
5. 检查每个 clue 的 H&E 可见性、解剖上下文和观察范围。
6. 按公式汇总，应用失败标签和上限规则，填写 reviewer note。

