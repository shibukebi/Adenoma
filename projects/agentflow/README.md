# AgentFlow 项目维护文档

最后整理：2026-12-24（Balanced22 真实实验启动、融合输入摘要与版本隔离）。适用范围：当前工作区 AgentFlow v2、Stage 0–5、Direct Runtime与历史兼容入口。

**本文件是 AgentFlow 唯一持续维护的项目说明。今后的方案调整、实现变更、配置变更、验证结果和待办进展，统一修改本文件对应章节，并追加变更记录。** 不再新建平行的模块说明、阶段方案或实施报告，也不在旧文档中继续更新项目状态。代码、配置和可执行 prompt 仍在各自规范位置修改，其合同、行为和状态变化必须同步记录在这里。

本次整合覆盖原有 13 份 Markdown：11 份项目说明与报告、2 份运行 prompt。旧说明改为跳转入口；两份 prompt 是运行时资产，保留原路径和原文。整合前全部原文保存于 [历史快照](archive/20261110_before_consolidation.tar.gz)，逐文件 SHA-256 与大小见 [归档清单](archive/20261110_manifest.json)。归档仅供追溯，不作为当前实现依据。

状态以当前代码、配置和最新实施记录交叉核对。历史测试结果注明日期与范围，不能解释为本次重新运行或真实模型效果验证。


> **2026-12-23 当前默认实现：Direct 11-class。** 下文早期七类/独立 Dysplasia 描述仅为历史基线，已被本次对应章节的更新覆盖。正式配置 `configs/agentflow/runtime*.yaml` 使用 `workflow_mode: direct_11class`；不覆盖历史运行。DSMIL 输入结果合同升至 v3，旧七类缓存不能直接恢复。

## 目录

- [1. 当前基线与运行配置](#current-baseline)
- [2. 主流程与公共边界](#workflow)
- [3. 源码、合同与兼容入口](#code-layout)
- [4. Stage 1：假设生成](#stage1)
- [5. Stage 2：鉴别规划](#stage2)
- [6. Stage 3：检索、取样与裁图](#stage3)
- [7. Stage 4：形态学观察](#stage4)
- [8. Stage 5：Assessment Evidence Pipeline](#stage5)
- [9. 独立 Dysplasia 任务](#dysplasia)
- [10. 停止策略与 Chief](#termination-chief)
- [11. 持久化、审核与恢复](#persistence)
- [12. 配置与运行入口](#operations)
- [13. 验证记录与验收边界](#validation)
- [14. 待办与迁移状态](#roadmap)
- [15. 维护规则与变更记录](#maintenance)
- [16. 原文档整合索引](#source-index)

<a id="current-baseline"></a>

**2026-12-23 实现更新：** 当前默认配置改为 direct_11class，单轮 Stage 2、三条动态形态线索。正式默认 runtime_v2.yaml 保留原模型、倍率、CONCH 和双图 MCQ 设置。历史显式 legacy 模式的代码尚保留，不视为新模式的可兼容执行路径。

## 1. 当前基线与运行配置

2026-11-30：后续 baseline / AgentFlow 评估使用 [固定 11 类 fold-0 v1 划分](../../artifacts/baselines/fixed_split_11class_fold0_v1/README.md)，train/val/test 为 2432/811/811；AgentFlow 仅绑定该 manifest 审计的 10x DSMIL fold-0 checkpoint。其他 fold 或多折集成不适用；缺输入或推理失败保留记录，test 分母固定 811。该目录 README 是划分唯一说明。此次只冻结清单并离线审计，未改运行配置、启动训练或重跑评估；已知历史 test 暴露、slide 级隔离及可用性检查边界见引用。

当前这次实验由用户明确收敛为**原 test 顺序前10例后结束**；原811人口清单不改，本轮评估分母为10，其余801例不执行、不计失败，不宣称811例性能。原v1已停止并保留；用户批准索引优化、取消完整性校验和限制CPU后，当前运行目录为 `run/agentflow_fixed_test_first10_20261210_v3_fast/`，当前协调服务为 `agentflow-first10-eval-20261210-v3-resident.service`，沿用B版site-only模型配置。v2因GPU占用在模型调用前退出。v3使用独立执行源码副本，CPUQuota=200%、线程数2；其结果不再具有原v1的文件/权重完整性验证保证。用户进一步要求GPU2常驻模型，现PathReasoner与CONCH使用独立服务，原v3-fast协调服务已停止；3份旧封存保留，剩余病例接入常驻服务继续。状态以当前目录记录与真实服务状态交叉核对，后台active不等于10例完成；恢复、授权和验证边界见文末同日记录。默认三份C版YAML仍保留，不用于本次专用运行。

Stage 1–5 已按阶段目录迁移，普通形态学分支和 mandatory 分支已共用 Stage 3–5 服务。CLI 装配位于 `runtime/bootstrap.py`，根目录旧模块继续提供兼容导出。此前“尚未执行代码迁移”“普通 Runtime 仍直接执行 Reviewer 和证据入账”的说明已过时。

2026-12-06 新增显式选择的 11 类 Chief 概率融合模式：`configs/agentflow/runtime_v2_probability_fusion.yaml`，合同与验证见第 8 节及文末记录。旧配置与默认解释模式保留。

当前默认输出策略为 `single_pass_global_argmax_v1`（2026-12-09 更新，见文末）；此前为 `single_pass_top3_research_v1`，其标签迁移、验证及回放边界见文末 2026-11-25 单次循环 Top-3 研究输出记录；下文旧运行的 uncertain/null 是历史语义，不是新默认。

当前四份维护中的Runtime配置使用 `independent_patch_classified_chief_v1` 容器及 `stage4_observation.response_format: mcq_roi_context_v1`：Stage2 DeepSeek生成三条clue与视觉选项→Stage3按scope编译（global原生比例协议，WSI原点起按5×/256²无重叠网格裁图；partial CONCH Top5）→从原WSI同中心裁5×/256×256背景→Stage4每patch一次ROI/context双图盲选择→代码还原实际选项→DeepSeek目标Chief→最终11类相对分数融合。MCQ JSON不经过自由描述片段分类；原自由描述及片段分类路径保留显式兼容。当前服务CONCH为GPU2/18210（focal及原生hierarchical），VLM为GPU4/18211，支持旧单图与双图；正式入口不依赖run目录中的实验代码。详见第7、8节及2026-12-21正式接入记录。

当前默认为 Unified + Direct：一次 Stage 2 full plan、一次批量取证及证据更新，然后输出，不返回 Stage 2 迭代。Dysplasia assessment 纳入统一规划，不注册独立 Pipeline B。Stage 5 保留 Assessment Group、Prior-guided Evidence Update 和 `two_condition_v1` 作为 validated decision 门槛；代码生成 research prediction；Chief 先对无固定 mapping 的合法证据进行受约束研究评估，再解释代码结果。旧 iterative / separate Pipeline B 仍保留兼容。阶段拆分完成不表示真实 WSI 端到端验证全部完成。

以下为整理时 [runtime_v2.yaml](../../configs/agentflow/runtime_v2.yaml) 的实际配置，区别于历史默认和完整流程设计：

| 项目 | 当前值 / 行为 | 维护含义 |
| --- | --- | --- |
| 工作模式 | `non_clinical: true`；`planner.mode: llm_only` | 当前为研究运行配置 |
| Stage 1 | DSMIL；`dsmil_pretrained_10x_fold0.json`；固定 Top-3 | 使用已有 UNI 特征或合法预测，不生成合成 seed |
| Stage 2 | `backend: deepseek_api`；`model: deepseek-flash` | endpoint 为 `https://api.deepseek.com/chat/completions`，当前不默认调用本地 `/planning` |
| 生成参数 | JSON mode；Stage2及Stage5 Chief thinking enabled、reasoning_effort high；thinking请求不发temperature；最多2次；Stage2 12000 tokens | 每次请求与原文独立留存 |
| Stage 4 | `independent_patch_classified_chief_v1`＋`mcq_roi_context_v1`；每patch原ROI＋5×/256² context | 真实裁图需要 WSI 与物理元数据；配置 backend 不表示已成功推理 |
| Dysplasia / Pipeline B | `task_registry.dysplasia_screening.enabled: false` | 默认不注册独立任务；Dysplasia assessment 由 Stage 2 统一 handoff 提供 |
| Unified + Direct（默认） | `workflow_mode: unified_stage1_5_dysplasia`；`stage5_mode: direct` | unified prompt 强制生成 root `dysplasia_assessment`；一次计划、批量取证、更新后结束 |
| Pipeline budgets | `morphology_max_actions: 8`、`dysplasia_max_actions: 0`、`max_planning_rounds: 3` | Direct 代码强制仅一次规划 pass，3 仅供显式 iterative 模式使用；统一任务在该批 action 中执行 |
| 证据接受与 Chief | `stage5.review_policy.mode: automated`；`stage5_chief.enabled: true` | Stage 4/5 合同/来源/目标校验通过才可自动接受；研究接受不等于人工验证；Chief evidence assessment + explanation-only |
| 比例分类策略 | `classification_policy.standard: null`；标本类型和区间为空 | 尚未配置正式诊断区间，不能用更多 patch 或模型文本补足 |
| 决策策略 | `diagnostic_decision.version: two_condition_v1`；置信度阈值 0.85；β=1；ε=1e-8 | 阈值只用于有效校准后的七类形态诊断置信度 |
| 校准 / 取证价值策略 | 两份 calibration artifact 和 `acquisition_policy_id` 均为 null；任务价值门槛 0.5 | 当前置信度 unavailable；不能把现有排序当作 85% 的正确率，也不能证明证据队列已耗尽 |
| 旧标签投影 | `chief.dysplasia_label_projection: null` | 未审定的数据集标签投影保持 unavailable |
| 普通 Stage 3 | 默认 `CompiledTaskSelector` 建立任务，核心服务执行 focal CONCH cosine 排名 | CONCH 未装配或失败返回 retrieval failure，无 quality-only fallback |
| `COMPOSITIONAL_RATIO` Stage 4 | 默认GPU2 resident hierarchical服务；原冻结checkpoint本地延迟加载保留为显式后备 | 分层路径需要本地 CONCH 依赖和匹配的冻结权重；加载失败保存 patch failure，不回退单 ROI Reviewer |

2026-11-11 起，普通 Runtime 的同输入 `COMPOSITIONAL_RATIO` 跨 clue / 轮次复用一次成功 CONCH 推理。Stage 4 校验病例、lesion scope、完整有序 patch 输入及实际图像 SHA-256、有序成分标签、client/model/endpoint/batch 配置；Stage 5 仅提供当前有效且 accepted 的测量，并让同 scope / source / quality 的复用任务引用原 evidence IDs。该行为不依赖 clue ID 或 assessment_task_id 相同，适用于 `141417_692707005` 的 C01/C02，也适用于其他相同输入任务。复用和真实调用分别保存，不把复用称为新的模型观察。

当前任务校验允许 `enabled=false`，其余 mandatory 策略保持规定值。历史“所有关闭筛查的配置都会被拒绝”与当前实现不一致。第 9 节描述启用筛查后的完整合同。

<a id="workflow"></a>

**2026-12-23 实现更新：** Stage 1 成功后新增 `stage1_early_exit`：原始十一类 p1−p2 严格大于 0.80 时由代码输出 Top-1 研究诊断并结束，Stage 2–5 / Chief 均未执行；不命中继续以下流程。Stage 0 保持当前行为。当前流程：Stage 0 Mucosa → Stage 1 DSMIL 原始十一类 → 原始 Top-3（允许 TA/TAD 同时竞争）→ Stage 2 三条动态 Global/Partial → Stage 3 原检索裁图 → Stage 4 原盲化双图 MCQ → Stage 5 独立目标评估及十一类 score fusion → 一次归一化、全局 argmax。

## 2. 主流程与公共边界

2026-12-14新增 Stage 0 图片预处理入口 `stages/stage0_preprocessing/pipeline.py`：真实WSI overview/tissue mask缓存 → 现有Mucosa生成 → 连续切片SoM/VLM选择。原extractor保留原位置；Stage1仍消费全片MIL输入。实现、配置及真实验证边界见文末“Stage 0 图片预处理收口与连续切片去重”及“GPT 6.1 两例重新选块”。新建B版预处理计划现使用GPT 6.1 Responses选块，旧PathReasoner结果保留。 当前另启用编号前5%碎屑过滤/邻域碎片合并和discard_ids协议，详见文末“Stage 0 多组织阵列、伪影剔除与边缘碎屑预处理”。 不同排布15张真实test WSI的QA批量抽检已完成，见文末同日记录及run/agentflow_stage0_layout15_20261214/index.html。 当前加入has_serial_sections整片类型判定与min_group_area_ratio=.5代码保护，默认停用小域预合并；同15例新回归见run/agentflow_stage0_typeguard15_20261214/index.html及文末记录。

```text
WSI / Mucosa / UNI 特征
  → Runtime：病例、预算与存储
  → Stage 1：DSMIL 初始化 Top-3
  → Stage 2：一次 full plan（亚型线索 + Dysplasia assessment）
  → Stage 3：批量任务、ROI QC、裁图与去重
  → Stage 4：任务驱动 MorphologyReviewer（普通形态）/ Quality / CONCH
  → Stage 5：自动合同接受、证据入账与聚合
  → Chief evidence assessment：仅研究解释无固定映射的合法证据
  → 代码：评估校验、EvidenceEffect、重算排序与决策
  → Chief：DeepSeek explanation-only
  → research_prediction / validated_decision / dysplasia_decision
```

默认不注册独立 Pipeline B，不在更新后返回 Stage 2。一次 batch 可包含多个 action、ROI 和模型调用；同输入 ratio 复用不算新观察。动态无映射 clue 保存为 descriptive evidence，不自动计分。默认 CLI / runtime factory 使用核心 Stage 3 的任务 selector 与 focal 排名；真实取证仍要求已启用 CONCH 服务、真实图像和 QC。

兼容模式：显式选择 `workflow_mode: separate_dysplasia_pipeline`、启用独立 screening 并配置非零 Dysplasia 预算可使用 Pipeline B；`stage5_mode: iterative` 可使用旧多轮流程。兼容任务线共用 Stage 3–5 服务，但身份、预算和证据用途分离。旧运行必须沿用其配置和策略，不使用新默认续跑。

公共边界：

1. Stage 由 Runtime 串联，不直接调用其他 Stage 的业务流程；普通与 mandatory 共用阶段实例。
2. Stage 2 只规划取证，不读取自定义 KB、参考库、预测分数或完整状态，不绑定 ROI。
3. Stage 3 只获取候选和图像；相似度、取样结果和无命中均不是形态证据。
4. Stage 4 接收目标和真实图像，输出 diagnosis-free 观察或明确失败，不写病例 EvidenceLedger。`AssessmentDescriptionDispatcher` 同时处理 focal Reviewer 与 `COMPOSITIONAL_RATIO`；后者调用注入的 CONCH client，对完整 Mucosa patch 集合生成 `ConchCompositionalRatioResult`。
5. Stage 5 发起入账、聚合和状态更新；pending/rejected、调用失败和检索无命中不能成为阳性或充分阴性。CONCH ratio 通过 `EvidenceUpdateStage.run_compositional_ratio()` 进入既有 `ingest_compositional_ratio()` 边界，写入 `conch_compositional_ratio` measurement 并更新 state/history。
6. 停止策略决定是否继续，Chief 独立检查最终输出合同。
7. 原文、解析、审核、执行映射和证据解释分别保存，不用派生结果改写模型原文。
8. `subtype_evidence` 更新七类息肉亚型排序；`dysplasia_evidence` 更新 dysplasia 的存在、适用级别、reviewed tissue 范围与条件解释，不能产生普通 Hypothesis Evidence Effect。共享图像不合并两个用途的诊断结论。

<a id="code-layout"></a>
## 3. 源码、合同与兼容入口

源码规范位置为 [src/adenoma_agent/agentflow](../../src/adenoma_agent/agentflow/)。本目录的 `source/`、`scripts/`、`configs/` 为相对链接，编辑链接和目标会修改同一文件。Python 命令从仓库根目录执行。

| 位置（相对 AgentFlow 包） | 入口 / 责任 |
| --- | --- |
| `stages/stage1_hypothesis/service.py` | `HypothesisGenerationStage`：模型输入、映射、Top-3、初始化 |
| `stages/stage2_planning/service.py` | `PlanningAgent` / `DifferentialPlanningStage`：原文、解析、校验；`run()` / `plan()` 共用实现 |
| `stages/stage3_retrieval/service.py` | `PatchRetrievalStage`：选择器、能力与倍率、pending 去重、裁图、编译执行边界 |
| `stages/stage3_retrieval/assessment_planner/planner.py` | `ClueAssessmentTask` / `ClueAssessmentSpec` 及评估协议处理；旧阶段位置兼容导出 |
| `stages/stage4_description/service.py` | `MorphologyDescriptionStage` 导出；ROI 实现在 `roi_retrieval_vlm/` |
| `stages/stage4_description/conch_zero_shot_all_patches/` | all-patch CONCH 执行适配，需显式装配 |
| `stages/stage5_evidence/service.py` | `EvidenceUpdateStage`：审核后适配、入账、更新、只读决策投影及独立评估解释 |
| `stages/stage5_evidence/groups.py`、`contracts/evidence_groups.py` | subtype/dysplasia 用途隔离、每候选双组投影、分组策略版本与只读解释引用 |
| `stages/stage5_evidence/confidence.py`、`decision.py`、`evidence_queue.py` | 校准先验 / 融合 / 校准置信度、双条件判断、取证队列与来源校验 |
| `contracts/decision.py` | `EvidenceQueueSnapshot`：有来源的任务价值、覆盖和未决问题快照 |
| `contracts/domain.py` | Evidence、ROI、Reviewer、Assessment、Chief 等领域对象 |
| `contracts/stages.py` | PlanningContext、ObservationTask、RetrievalBatch、DescriptionBatch 与阶段结果 |
| `contracts/state.py` | AgentState、HypothesisState、BeliefUpdate、TerminationState 及纯状态工厂 |
| `contracts/tasks.py` | mandatory task、亚型解释及其身份合同 |
| `runtime/orchestrator.py` | `AgentFlowV2Orchestrator`：顺序、预算、提交、恢复、Chief |
| `runtime/factory.py`、`runtime/service.py` | 复用 CLI 装配的病例级 Runtime 工厂与常驻 FastAPI 控制面；任务异步执行、状态查询、原始 `/planning` 合同 |
| `runtime/bootstrap.py`、`inputs.py`、`tasks.py` | CLI 装配、输入适配、独立任务与合法状态转换 |
| `storage/ledger.py`、`state.py`、`assessments.py` | Ledger、State/Trace、评估与审核持久化，不独立定义临床解释 |
| `termination.py`、`chief.py` | 显式停止结果、最终合同与标签投影 |
| `knowledge.py` 与 KB JSON | Stage 5 / Chief 和 legacy 的下游策略，不得回流 Stage 2 |
| `legacy/` | v1、旧规则问题生成/评分、Spatial / WSI / Architecture |

主要合同流：

```text
SpecimenInput → HypothesisGenerationResult → AgentState
AgentState + LedgerSnapshot → PlanningContext → Stage2PlanningResult
计划 / mandatory task → MorphologyEvidenceRequest → RetrievalPlan → RetrievalExecutionBatch
任务 + ROI → ObservationTask + PreparedROI → DescriptionBatch
DescriptionBatch + 审核 + 既有状态 → EvidenceUpdateResult → 新 State / Snapshot
```

大图、特征、原文以引用与 hash 关联，不复制进状态。ObservationTask 记录目标；ReviewerObservation 记录实际发现；EvidenceRecord 保存审核后证据；AssessmentResult 是聚合计分单位。

### 批量 Action 合同

`PlanDecision.selected_actions` 是当前批量选择合同；每个 action 必须有独立 `action_id`、ROI、Reviewer/profile 和 `selected_action_traces` 中的原始 Stage 2 clue 引用。旧 selector 只返回 `selected_action` 时，合同自动规范化为长度为 1 的批次，兼容已有调用方。`selected_action` 始终是批次第一项的兼容投影，不代表本轮只有一个 action。

Runtime 在一次规划返回后执行所有通过 Stage 3 校验且未被 pending 去重拦截的 action：同批 focal 任务共享一次 Stage 4/Stage 5 更新；ratio 任务逐项调用 dispatcher、分别写入 measurement/history，再保留同一轮的 batch provenance。混合 ratio/focal batch 会先持久化 ratio 的中间 state，再写入 focal 的后续 state，保证 append-only StateStore 的 `previous_state_id` 链不断裂。不同 route 可以出现在同一批次，但仍不混合其 Stage 5 聚合语义。全局 `max_actions` 按实际 action 数计费，复用/失败/人工审核的预算规则保持不变。历史 `SequentialSelector` 运行产物仍按原单 action 语义解释，不被新代码回写。

旧入口继续兼容：`dsmil.py`、`hypothesis_initializer.py` 指向 Stage 1；`planner.py` 导出 Stage 2 与显式 legacy；`reviewer.py` 指向 Stage 4；`evidence.py` 指向 Stage 5；`state.py` / `ledger.py` / `dysplasia.py` 指向新合同、存储与阶段；`orchestrator_v2.py` 指向 Runtime。旧 `orchestrator.py`、`architecture_runtime.py`、`wsi_runtime.py` 等指向 legacy。新业务在规范目录实现，兼容层不维护第二份逻辑，新阶段不得反向依赖旧出口。

<a id="stage1"></a>

**2026-12-23 实现更新：** 当前 dsmil.py 使用一对一 class→hypothesis 映射，原 checkpoint 十一类索引及外部名称不变。删除 collapse 函数和 candidate dysplasia scores；morphology_probabilities 旧字段名现携带完整十一类，绝不聚合。确定性并列按 checkpoint 顺序。新 KnowledgeBase 十一独立诊断，无继承七类静态鉴别规则。

## 4. Stage 1：假设生成

统一接口为 `HypothesisGenerator.generate(SpecimenInput)`，当前实际实现是 DSMIL。`PathologyVLMHypothesisGenerator` 只保留未来接入边界，未配置时明确失败。

`DSMILHypothesisAdapter → HypothesisInitializer → StateInitializer / contracts.state` 完成模型适配、病例/映射校验和初始状态构造。新流程不调用 Stage 5 Engine 初始化、不生成旧模板 discriminator；历史 `EvidenceEngine.initialize_state()` 默认仅用于兼容，显式 legacy 才启用模板。

| 输入路径 | 校验边界 |
| --- | --- |
| manifest / UNI cache / 已保存预测或 checkpoint/plugin | case、patch 顺序、manifest/特征 hash、特征维度、模型与 checkpoint、概率合法性 |
| UNI `.pt` bag | `[N, 1024]`、有限数值、病例与倍率；不虚构坐标，记录 `roi_identity_available=false` |

默认预训练配置为 10x UNI + fold-0。MIL 特征与后续 ROI 的 5x manifest 是独立边界。PT 不能混用另一套 cache/plugin 参数。缺模型可返回 model_unavailable，已有资产非法则明确报错，不生成随机或启发式预测。

| DSMIL 类别 | 稳定形态学假设 |
| --- | --- |
| SSL + SSLD | `H_SSL` |
| HP | `H_HP` |
| TSA + TSAD | `H_TSA` |
| Unclassified serrated adenoma | `H_USA` |
| Tubular adenoma + TAD | `H_TA` |
| Tubulovillous adenoma + TVAD | `H_TVA` |
| Inflammatory | `H_INFLAMMATORY` |

同亚型 D / 非 D 分数相加，D 后缀分数另存候选元数据，不能设置 dysplasia 状态。Adapter 保存 11 类预测、7 类分数、Top-3 seeds、熵和来源；Initializer 重算映射、固定 tie 顺序、病例与可用性，排序一致时保留原 seed 身份。

状态保留全部七个假设，活动候选固定为初始 Top-3，不自动加入第四候选；实际排序可随证据更新。Evidence Score 初始为零，支持/反对证据为空。DSMIL seed 不进入 Ledger；新版在 Stage 5 决策初始化时校准七类先验，作为融合的 log-prior 项，不作为 Assessment 重复入账。原始排序不解释为临床概率。`top3_coverage_status=adequate` 只表示候选边界可用，不表示取证充分。

Stage 1 可携带真实 global morphology 引用，不向 Planning 传分数。初始化失败保存失败记录，不凭空创建可诊断候选；启用时仍保留独立筛查义务。

<a id="stage2"></a>

## 5. Stage 2：鉴别规划

### 当前 Direct 11-class 规划（2026-12-24）

五份 runtime 配置及独立规划 CLI 默认使用 [differential_diagnosis_planner_direct_11class.md](prompts/differential_diagnosis_planner_direct_11class.md)。输入为无概率的三个完整诊断名称。D 表示 HGD，必要时作为普通局部目标，不再独立生成筛查任务。完整规划要求 C01–C03 三条线索并按优先级排序，增量规划允许 0–3 条。只比较 H1_H2 和 H1_H3，允许 ungrounded pair、多目标极性，不要求双向 H1。以上均由提示词约定。

保留 morphological_definition 作为 VLM 问题内容和目标 Chief 形态定义，不增加 observation_question。每道局部题围绕同一结构的同一维度生成 3–4 个描述。OPT_A、OPT_B 和可选的 OPT_C 不编码诊断排名，方向由 supports/opposes 表达。正常背景默认中性。OPT_UNASSESSABLE 与其余选项一同匹配，只有双图仍不能确定所需关系时才适用。10×/20× ROI 与居中 5×/256² 背景共同提供地标。检索短语 3–8 个英文词。

每候选最多一条 defining 的限制仅用于 partial。允许三条均为 partial。确有定量鉴别价值时至多一个 global，对齐 5×/256² 网格。global 始终 defining、不占局部名额、不套局部阴性扣分。方向写在 ratio_definition，不能将 patch 比例硬套组织面积阈值。旧版独立/统一 Dysplasia 模板仅用于兼容。

### 规范上下文

```json
{
  "planning_mode": "full",
  "hypotheses": [
    {"id": "H1", "diagnosis": "SSL"},
    {"id": "H2", "diagnosis": "HP"},
    {"id": "H3", "diagnosis": "TSA"}
  ],
  "global_morphology": [],
  "verified_observations": [],
  "previous_plans": [],
  "pairwise_coverage": [],
  "unresolved_questions": []
}
```

planning mode 为 full / incremental。当前投影将已接受观察放入 verified_observations；pending 等实际观察可保留于兼容 observed_evidence 并形成真实未决问题。旧四字段输入与 rank 形式仅作兼容，不取代规范字段。

global morphology 为真实低倍观察；previous plans 为执行历史；pairwise coverage 为规划引用；unresolved questions 是问题。retrieved 不表示已观察或审核；特征名相似不足以关联记录，需真实任务/观察/来源身份。

H1/H2/H3 为当前轮临时引用，Runtime 另存到稳定 ID 的映射，排序改变后重建。输入只给名称和顺序，递归禁止 score、prior、ranking/evidence score、confidence、probability、logit、DSMIL 输出等字段，包括嵌套全局上下文。医学规则、rule snapshot、假设效应和分数不能经摘要或问题回流 Planning。

### 输出、归一化与重试

已删除 Stage 2 输出的 strict/research 两套校验和 research 修补。运行时不再调用 Direct 计划 Schema、不按字段、线索数量、极性、倍率或候选覆盖拒绝计划或补全内容。morphology_clue_count 仅作为配置记录。原 Schema 文件保留供离线参考。Stage 2 的输入边界、下游执行条件和其他阶段的 validation_mode 保持原样。缺少执行所需的解剖条件等信息可能在 Stage 3 才暴露。

保存请求、HTTP 原始响应和模型原文，再解析单个 JSON 对象，保留 parsed_plan.json。保留既有的比例归一化，global 或匹配 COMPOSITIONAL_RATIO 时置空二元极性、清空视觉选项并统一为 defining，保存 normalized_plan.json，记录变动。兼容字段 validation.valid 表示解析及交接状态，validation_performed=false 表示未运行计划校验。旧入口 validate_morphology_plan 只提供同一份归一化与描述性记录。截断、传输失败、无效 JSON、重复键、非有限常量和非对象仍按原尝试预算处理，不再提示补回旧的 Dysplasia 根字段。

默认 DeepSeek API；本地 HTTP 仍支持独立 `/planning`，使用 planning_raw_v1、服务端逐块保存及显式 answer span，客户端核对切片后解析。不接受旧 Chief `/predict` 的归一化/fallback 结果冒充原文。模型锁、实际模型/endpoint/参数以逐次运行记录为准。

<a id="stage3"></a>

**2026-12-23 实现更新：** 新模式不注册 mandatory task；动态 clue 的 intent 和 evidence_group 均为普通形态路由，不按 dysplasia/HGD 关键词转 Pipeline B、不消耗 dysplasia 专属预算。CONCH 和裁图参数不变。


2026-12-14：公共manifest候选构建入口默认按Stage0 kept_tissue_mask中心点过滤，Mucosa、直接manifest和CONCH比例/局部路径共用；缺缓存或剩余少于10回退全池，保留原黏膜QC。真实模型未通过严格输出合同的病例保守全保留，不能把这些病例称为成功去重。详见文末同日Stage0记录。

## 6. Stage 3：检索、取样与裁图

### 5× CONCH 图像原型识别局部形态（2026-12-22，仅计划）

目标是检验同一编码器与同一视野下，使用带标签的参考图能否降低非锯齿 ROI 被判为锯齿的比例，同时保留三类召回。作为新增探索性对照，沿用 [benchmark_v1](../conch_text_architecture/artifacts/conch_text_architecture_poc_v1/benchmark_v1/) 冻结 PNG 与 splits，禁止重裁。只用 primary 94 张，排除 reserve 60 和 stress 26。按 [历史评估](../conch_text_architecture/artifacts/conch_text_architecture_poc_v1/evaluation_v1/) 核对 checkpoint、预处理、投影及标签顺序，使用投影后 L2 归一化图像特征。逐图核验 SHA256，缓存特征和来源。无梯度更新。

主分析按原五折轮流留出一折，参考池用其余四折全部 primary。每类向量等权平均后重新 L2 归一化，按余弦最大值预测，保存三分数、前两名分差和参考 ID。禁止同家族泄漏。敏感性分析用冻结 K=5 每类五张、五个种子，每种子拼回 94 张折外预测，报告跨种子均值和范围。禁止按测试结果筛种子或调阈值。

按 ROI ID 对齐 single_class_name、matched_class_name_ensemble、morphology_rich 历史输出。主指标为合并折外 Macro-F1，报告各类召回、精确率、混淆矩阵、非锯齿误报数/54、绒毛命中数/14 和锯齿命中数/40。逐图展示纠正及新增错误和同折近邻。若误报下降同时损失其他类别召回，按类别报告权衡。单读者典型 ROI 仅检验局部识别，不能验证 WSI 面积比例、诊断或 2.5× 网格泛化。

<a id="landmark-retrieval-pilot"></a>
### 十例实验 A · CONCH 能否找到可评估的解剖区域（2026-12-20，已运行，待人工评价）

与[实验 B](#paired-context-pilot)独立。两项仅共享[上次运行](../../run/agentflow_partial_clue_conch_mcq_20261220_v1/index.html)的病例范围与来源信息。A 的新图、新排名和可评估性标签均不进入 B。两项不改生产配置、不重跑 Stage 2、不做 Stage 5 或病例诊断。下列英文用于本次实验，生产 prompt 未改。

**词表与覆盖。** 每例都执行下表 6 个查询，共 60 个病例×地标任务。每行只用一个英文原文、一个检索倍率，第一轮不做同义词择优。最后一列按旧 task_id 的病例前五位及 clue 编号列出 23 条对应任务，仅供实验 B 的问题分组。该列不限制 60 个检索任务。

|地标|检索倍率|CONCH 原文|旧任务|
|---|---|---|---|
|CRYPT_BASE|10×|Colonic crypt bases adjacent to the muscularis mucosae.|01976 C01、01c66 C01、04924 C01|
|FULL_CRYPT_AXIS|5×|Longitudinally sectioned colorectal mucosa showing crypts from the luminal surface to their bases near the muscularis mucosae.|0104d C03、01976 C03、02eca C03、03063 C03、038f2 C03|
|GLAND_SIDEWALL|10×|Longitudinal epithelial projections with visible gland side walls and adjacent stroma in colorectal mucosa.|00b3d C03、01a77 C03、04629 C03|
|LUMINAL_BORDER|20×|Colorectal glandular epithelium with visible cytoplasm, nuclei and luminal borders.|00b3d C02、01a77 C02、04629 C02|
|GLANDULAR_EPITHELIUM|20×|Longitudinally sectioned colorectal glandular epithelium with distinct nuclear contours and a visible epithelial lining.|0104d C02、01976 C02、01c66 C02、02eca C02、03063 C02、038f2 C02、04924 C03|
|SURFACE_EPITHELIUM|10×|Colorectal mucosal surface epithelium with underlying lamina propria and adjacent superficial crypts.|01c66 C03、04924 C02|

**单组检索。** 仅运行上表的解剖地标查询。冻结旧 cases、candidate_pool、Mucosa/QC、serial fallback、scope、Reviewer 授权及来源 hash。按表中倍率筛选合格候选，使用 conch_cosine_v1 全池评分，相似度降序、roi_id 解同分，沿用原去重规则。每任务保留 Top5，每例最多 30 个展示位，十例共 60 次排名、最多 300 个展示位。跨地标重复命中的同一位置保留各自排名。候选不足显示实际数量和缺口，不按人工判断替换。保存全排名、排除原因、模型与预处理身份、WSI 标识、level-0 bbox、MPP、图像 hash。A 不调用 VLM。

**人工阅片页面。** 独立 index.html 按病例和地标导航。每例从原始 WSI 生成一张覆盖完整扫描视野的彩色全景缩略图，保留原方向、宽高比、空白边缘和全部组织碎片，不裁到 Mucosa 范围。缩略图只用于定位。页面同时展示全景与当前地标的检索原图，显示地标名称、英文 query、倍率、实际返回数。空结果保留全景和失败原因。

- 默认在全景独立叠加层中仅标出当前地标的 Top5，框号 1–5 与下方原图卡片的排名一致。提供一键隐藏标记查看无框原图、全景缩放平移与复位。可切换到本例全部地标，按地标颜色和 L1–L6 加排名编号区分，提供图例。
- 悬停或点击卡片高亮对应框，点击框定位并高亮卡片。卡片展示原始 patch、排名、倍率、cosine、ROI ID 和 level-0 bbox，支持打开原图。小框使用外置编号引线，重叠框可以逐一选择，真实框保持原比例。
- 将缩略图与 ROI 统一到同一 WSI 的 level-0 坐标系。保存全景对应的 level-0 原点 (ox, oy)、覆盖宽高 (W, H) 和实际缩略图尺寸 (w, h)。将 bbox 两角分别映射为 ((x−ox)×w/W, (y−oy)×h/H)，图像与标记共用 SVG viewBox 和缩放变换。若读取器有非零偏移、旋转或补边，先按实际变换校正。全量校验病例绑定、坐标边界、排名与框卡一一对应，逐例抽查定位和缩放配准。无法配准时显式报错并停用该框。

**人工评价。** 由用户结合全景位置和检索原图判断。分别记录“位置是否命中”和“该 patch 是否足以观察所需关系”，避免把位置正确但视野截断归为定位错误。前者选命中/未命中/不确定，后者选完整/部分/不可评估/不确定，可备注切向、截断或背景等原因。基底看基底与肌层关系，长轴看同一隐窝能否追踪至表面和基底，侧壁看母结构方向与侧壁，腔面看细胞及腔缘，核看核轮廓和上皮层次，表面看表面及相邻固有层。无需出现特定异常形态。页面支持导出逐 ROI 记录，未评单列。按病例和地标汇总已评数量、命中数、完整可评估数及首次命中排名。只描述本组检索表现，未评不算失败。

2026-12-11 后续调整：当前采用文末“极简校验与评估直通”的 minimal_validation_v2；下文及旧分层记录中的引用、坐标、组合规则限制属于历史行为。

当前独立模式只按任务 magnification 检索，默认最多5张，候选不足保留实际数量/shortfall，0张明确失败，不跨倍率补图。CONCH排序/QC/病例/lesion/hash/图像去重、重叠和共享来源审计保持。独立模式不准备/传入额外 context 图，不因缺少 context 就抹掉条件：条件作为任务/patch-set missing_conditions 进入目标评估。COMPOSITIONAL_RATIO 全 patch 测量与其 source 倍率不变。历史20图回放可显式使用 historical_comparison_replay，逐图保持原倍率和身份，不能称为新单倍率检索验收。

### 联合兼容模式的中性图组选择（2026-12-09）

`PatchRetrievalStage` 的新模式保留原 CONCH cosine 检索、实际倍率/授权/QC/裁图和正式来源验证，只在 Stage 2 指定的唯一主倍率中，按相似度降序与 ROI ID 的确定性顺序选最多 `retrieval_patch_count=5`（允许1–5）。`rank_focal_candidates()` 保留首 ROI 作为兼容 action anchor，完整选中集合在 audit 的 `selected_patches` 和 `ObservationTask.selected_patches`，不把 anchor 当成实际只有一张图。重复 ROI 去重；同 ID 不同身份拒绝；相同图像 hash/相同物理视野去重；禁止跨 slide/不兼容 lesion scope 混组。保存 rank/score、真实图像 hash、坐标和倍率、数量不足、重叠面积/共享祖先来源。邻近/共享祖先图像不宣称独立取样。

0候选为明确检索失败，少于5张用实际数量，不复制，不改用其他倍率补数。检索请求、编译操作 `parameters.scales`、action 与选中集合均复验唯一主倍率；同一请求不能拆成不同主倍率的多个检索操作。每个选中 patch 分别满足所需 context，`group_context_views` 和 `group_context_links` 区分 parent/overview 与 selected fields；五图不能替代必需 context。`RetrievalBatch.trace` 分别记录任务数、选中 patch 数和计划联合调用数；每组是一个任务。`COMPOSITIONAL_RATIO` 的全 patch 测量路径不变。旧模式仍单 ROI。

### 2026-11-25 focal 检索合同（当前实现）

普通 FOCAL_PRESENCE：原始 Stage 2 计划 → assessment compiler 与 action/clue/source pointer、唯一主检索倍率、context、用途 → QC 硬过滤 → 当前 clue 的原始 `retrieval_description` 与 CONCH 图文 cosine 排名 → 真实 ROI Reviewer。每个目标仅在 Stage 2 指定的一个倍率内检索；通过 QC 后 suitability、coverage、tissue fraction、uncertainty 不参与排名或 tie-break。完全同分按 ROI ID。suitability 保留为兼容元数据，不作新 focal 决策。不同 action 可选择同图，审计保留共享 action 来源，不施加 diversity、空间惩罚或 used-ROI 排除。

`PatchRetrievalStage.select_plan` 默认使用 `focal_selector.CompiledTaskSelector` 建立任务；selector 的临时 ROI 绑定不限定候选集合。规范 `ClueAssessmentPlanner.plan_with_tasks` 和原始 Stage 2 字段建立 traces 后，统一调用 `_rerank_focal_action` / `rank_focal_candidates`。旧 `_enforce_child_qc` 的质量替换路径已移除。mask QC unavailable 不视作 pass，图像 QC 阈值未调整；检索前准备真实图像并要求 hash，context 按关系与 QC 筛选。缺描述、无合格候选、CONCH 缺失、异常、ID 不完整/重复/未知或非有限分数均记录失败，保留其他成功任务，不回退 quality/ROI-ID winner。

HTTP client 为 `ConchZeroShotAllPatchClient.rank_focal_presence`，服务为 `scripts/conch_roi_server.py:/rank_focal`。协议 `conch_cosine_v1` / `cosine_l2_image_text`：冻结模型与原有 eval preprocessing，原始查询无模板，L2-normalized image/text embedding 点积；不乘 logit scale、不构造负文本、不做候选 softmax。旧 focal client 使用的正/负文本归一化概率不再冒称 cosine。按 ID 验证分批响应后全局排序。响应记录 checkpoint SHA-256、preprocessing/tokenizer/protocol 身份；服务校验候选图像 hash。未新增 embedding 或最终排名缓存，所有查询重新调用，失败不缓存。已有 ROI crop 准备缓存不等于语义排名缓存。

审计在 plan `conch_focal_retrieval`：规范 task identity、原文查询/hash、倍率、候选范围、排除及原因、实际候选 IDs、有序分数、winner hash/倍率/bbox、模型协议身份、调用尝试与复用状态。分数只留在 Stage 3 action/audit，不进入 Reviewer 查询或 Stage 5 形态证据。Unified Dysplasia 使用自身 root handoff 唯一 diagnosis-free `retrieval_descriptions`，同一排名函数，20× + 10× parent context，独立 `dysplasia_evidence`；审计另存 assessment store `focal_retrieval.json`。独立 legacy Pipeline B 不新增查询协议。

COMPOSITIONAL_RATIO 保持指定 scope 下全部 QC 合格 canonical patches，既有 Serrated gate / Tubular–Villous 算法未改；focal Top-1 不用于比例分母。

装配：`runtime/bootstrap.py` / `factory.py` → `AgentFlowV2Orchestrator` → `PatchRetrievalStage(conch_client=...)`；Unified handoff 经 `runtime/tasks.py:run_mandatory_screening(retrieval_handoff=...)`。历史 20261118 实验的 BatchSelector 仅提供 clue IDs，reranker 当时早于规范 traces 建立，故实际跳过；装配 client 不代表执行语义检索。历史脚本/产物只读，不回写或重新解释为 CONCH focal 成功。


当前 ratio 的 canonical 输入先解析 case/slide/lesion scope，再对该 scope 下指定倍率全部 source patches 执行图像 QC。成员身份未知会明确失败；去重键包含 slide_id，原 patch_id 不被改写。完整词识别 ratio 意图，serration/maturation 不构成 ratio 请求。


输入为合格计划或独立 mandatory 任务、真实候选池、历史、覆盖和预算；输出带身份与 provenance 的任务/ROI/执行 trace 或明确失败，不写病例 Ledger。

### 选择器与编译边界

普通 Runtime 使用显式 `stage3_selector → PlanDecision`：

```python
selector.select(
    stage2_result,
    agent_state=state,
    snapshot=snapshot,
    roi_candidates=candidates,
    round_index=round_index,
    max_actions=max_actions,
    reviewer_availability=availability,
)
```

动作绑定当前 state/snapshot、真实 ROI、合法 Reviewer 与倍率，经 `priority_trace.selected_action_traces[].stage2_clue_id` 引用原 clue。`PlanDecision.selected_actions` 可以携带本轮全部可行 action，`selected_action` 保留第一项兼容投影。action ID 不重复，不改源计划或代替停止策略声明充分。缺选择器则保存计划并返回 stage3_selector_not_configured / unresolved_stop / uncertain。Stage 3 为每个 action 建立独立 ObservationTask；focal actions 在同一 DescriptionBatch 中执行，多个 `COMPOSITIONAL_RATIO` action 按 task 顺序执行并分别入账。`COMPOSITIONAL_RATIO` 任务在 Stage 3 只生成 all-patch 路由合同；Runtime 从 `assessment_backends.conch_zero_shot_all_patches` 注入 Stage 4 client，按 canonical source patch 全量裁图后执行，不用 focal Reviewer 替代。

当前 Reviewer 路由将 ROI 的 `candidate_features` 视为上游检索提示，不视为已观察事实。选择器仍必须满足真实 ROI、倍率、Reviewer 授权、任务 profile 和 Registry target-feature allowlist；但某个目标特征未出现在候选标签中时，允许把该 ROI 交给 Reviewer 由图像模型判断。旧 legacy Planner 若需要预标注过滤，可显式使用 strict feature match；新 AgentFlow Runtime 不把它作为硬否决。

Pipeline B 的 Stage 3 由 Runtime 直接调用独立 `mandatory_candidates()` / `prepare_mandatory()`：20× 黏膜 ROI 必须位于同片 10× parent 内，两者均满足现有 suitability 门槛，记录 `evidence_group=dysplasia_evidence`。选区不读取亚型排序；图像可以与 Pipeline A 相同，但 task/request/action 和后续审核身份独立。编译型 mandatory request 同时保存主图 20×、上下文 10× 与证据用途，不把选区或检索结果当成 dysplasia 阳性/阴性。

已建立另一条 Agent-driven 编译边界：

```text
Stage2PlanningResult / MandatoryAssessmentTask
  → EvidenceRequestAdapter → immutable MorphologyEvidenceRequest
  → MorphologyTaskCompiler（独立 prompt + raw-only backend）
  → RetrievalPlanValidator + RetrievalToolRegistry
  → RetrievalScheduler → RetrievalExecutionBatch
```

编译 prompt：[retrieval_strategy_compiler.md](prompts/retrieval_strategy_compiler.md)。策略依粒度、空间依赖、上下文、倍率、覆盖、失败及工具能力决定。只允许注册工具及参数，不生成代码。Validator 拒绝未知工具/参数、非法引用/依赖与重复 operation；Scheduler 维护预算、依赖、失败和 trace。backend/handler 不可用时明确 failed/unavailable，不用关键词规则假装成功。

### 评估协议与执行归属

| 类型 | 获取与观察合同 | 语义边界 |
| --- | --- | --- |
| FOCAL_PRESENCE | mucosa_aware_roi_sampling → 裁图 → ROI Reviewer | whole-patch 分类不能替代局部结构观察 |
| COMPOSITIONAL_RATIO | conch_zero_shot_all_patches；对全部合格 Mucosa patch 使用成分标签，保存逐 patch prediction、counts/proportions 与覆盖来源 | 单 ROI 不能代表多区域比例；patch 比例不是面积比例 |

Stage 3 负责协议路由和能力声明，all-patch CONCH 模型执行归 Stage 4，需显式装配 handler。registry 有工具名不表示模型已接线。conch_text_image_search 的病例检索仍待接入；reference-image 为未来接口，当前默认 registry 未注册执行实现。

`ObservationTask.pipeline_id`、`assessment_id`、`task_profile` 和 `reviewer_id` 是独立字段。`pipeline_id` 由 Runtime task origin/profile 合同决定：`mandatory_dysplasia_screening` / `high_grade_dysplasia_assessment` 属 `DYSPLASIA`，普通 subtype profile 属 `MORPHOLOGY`；不会由 `reviewer_id == "DysplasiaReviewer"` 反推。Stage 3–4 可以共用同一个 Reviewer backend，Stage 5 evidence metadata、review history、request/ledger provenance 仍保存 Pipeline Identity 和 assessment/task ID。

当 Runtime 注入 CONCH client 时，`FOCAL_PRESENCE` 由 Stage 3 追加 zero-shot patch reranking：直接把 Stage 2 clue 的 `retrieval_description`（缺失时使用 morphology definition）作为正类文本，并以其 absence 文本作为负类，对同倍率、可送审且有图像路径的候选 patch 计算相似度，按最高分选择唯一 ROI 进入 Stage 4。原 selector 的问题、Reviewer、倍率和任务合同保持不变；选择结果在 `priority_trace.conch_focal_retrieval` 保存候选排序、分数、endpoint 和 model version。CONCH 不可用、clue 文本缺失或候选无图像时保留原 selector 结果并由后续 Stage 4/运行合同报告失败，不把相似度写成病例证据。

### Child ROI quality control

All 2.5×, 5×, 10× and 20× candidates now receive the same Basic QC report from their actual level-0 bbox using both the Mucosa Extractor tissue mask (`valid_mask`) and `mucosa_candidate_mask`. The masks remain quality/context masks and are never treated as lesion segmentation. Role-specific configurable thresholds (`overview`, `source`, `parent`, `child`) avoid rejecting low-power context solely for expected background. Projection uses the artifact's `level0_window` and per-run `mask_downsample`, with clipped cell intersections and image-boundary handling. Candidate metadata preserves `source_mucosa_coverage` separately from the report's local fractions. The policy is versioned as `basic_roi_qc_v1` and is an engineering threshold, not a clinical adequacy claim.

The QC boundary also computes lightweight image-only metrics (`image_tissue_fraction`, `central_tissue_fraction`, `border_concentration`) from the materialized crop. A large mask/image difference is recorded as `mask_image_disagreement`; mask coverage is not treated as proof of usable image content. Passing candidates are quality-ranked by central/image tissue and suitability before the deterministic ROI ID tie-break, including when the originally selected candidate already passes QC. This remains Basic QC only and does not estimate nuclei or morphology adequacy.

Selection applies QC before CONCH/suitability reranking. Failed children are replaced by an eligible sibling under the same parent when available; otherwise Stage 3 returns an unresolved quality-limited stop with `priority_trace.qc_result=no_qc_eligible_roi`. Mandatory dysplasia candidates also require an eligible child. CONCH all-patch receives only QC-passing 5× patches and records total, passed, excluded and classified counts in its provenance. The selected task provenance carries the QC policy and primary fractions into the Stage 4/5 boundary. Historical observations and Ledger records are not rewritten; a real-case C02 regression artifact remains to be generated separately.

Stage 2 计划进入 Stage 3 前新增 `task_intent_v1` 派生判定：`SUBTYPE_DIFFERENTIATION` 路由 Pipeline A，`DYSPLASIA_ASSESSMENT` 归属 Pipeline B 的既有 Mandatory Assessment，`SHARED_MORPHOLOGY` 保留 Pipeline A 观察并在同一 Mandatory Task 上记录待审议补充观察建议。判定只写入 Stage 3 provenance / plan trace 和 Mandatory Task 的 `supplemental_observation_suggestions`，不写回、删除或改写 Stage 2 原始 `model_output.txt`、`parsed_plan.json` 或 `morphology_clues`。纯 Dysplasia clue 不创建第二个 Dysplasia Task，也不执行普通 Stage 3 action；共享 clue 可以执行亚型观察，但其 Dysplasia 解释仍须经过既有 Mandatory Task 合同。

### Weighted Mucosa Extractor 复用

2026-12-14 当前默认预处理路由为 `preprocessing_input=uni_features`：读取 `/mnt/zhengke_usb2/yuexin_data/adenoma_feature/UNI` 下 hp/yx 的原生20x H5 `features`＋`coords`，只在CPU执行固定PathPrism PCA＋线性分类，随后沿用既有Mucosa后处理和候选生成。预处理不加载UNI、不裁/保存20x PNG、不进行图片HTTP分类；WSI仅读取尺寸及物理元信息。外部采样坐标直接使用，不另做原始tissue初筛，输出明确标记其未应用。`--preprocessing-input raw_wsi` 保留旧裁图/编码兼容入口，artifact入口不变。下游Stage3供VLM/CONCH的真实ROI裁图不属于本次移除范围。此前已在运行的十例进程继续其已加载的旧路由，不因本次代码更新而热切换。

唯一上游为 `src/adenoma_agent/mucosa_extractor.py`，入口 run_mucosa_extractor / MucosaExtractorConfig，默认 source_model=uni_prismnet。既有 CRC100K context 映射将 normal epithelial context 与 abnormal epithelial candidate 相加为 mucosa score，经既有后处理生成 mucosa_candidate_mask。Stage 3 只读完成产物，不加载另一套分割模型。

```text
<extractor-output>/
  manifest.json                   # mucosa_extractor_v1_compact
  tile_index.jsonl
  five_x_patch_manifest.jsonl
  slides/<slide_id>/maps.npz
  slides/<slide_id>/qc_panel.png   # 启用 overlay 时
```

maps.npz 包含组织概率、context scores、uncertainty、mucosa score、具名 mucosa_candidate_mask / valid_mask。Adapter 检查 schema、run status、文件/hash、二维 mask 对齐、level0_window、map_shape、正 mask_downsample 及物理来源，不猜测 mask 通道。

坐标投影为 `mask_x/y = floor((level0_x/y - level0_window_x/y) / mask_downsample)` 并裁到边界。上游默认 downsample=32，读取以保存元数据为准。5x 行保留原始/clipped bbox、coverage、component、MPP、倍率、FOV 与输出尺寸，仍是裁图几何依据。

MucosaAwareCandidatePoolBuilder 复用现有 5x 行并附加 extractor/run/mask/manifest 来源。MucosaSpatialSampler 提供固定 seed、唯一 ROI 预算、fragment-aware 首轮、重叠过滤与覆盖报告，不产生 similarity score 或亚型语义。

Runtime 显式 mucosa_artifact_ref 接入完成 bundle，保存 retrieval/mucosa_candidate_pool.json；未提供时保留 manifest-only 路径。当前 10x/20x 几何候选主要为局部中心，密集网格改进须单独版本化和覆盖验证。

Morphology Library 属 Stage 3 可选参考工具及离线建库链。只存 trace/sidecar 不表示 Stage 4 已消费，需显式传递并核对模型可见输入。参考素材和相似度不能代替本病例观察。

<a id="stage4"></a>

**2026-12-23 实现更新：** 保留 ROI+5×context 的正式盲化 MCQ、选项映射、原始输出及评估状态。HGD 使用普通 Partial task，presence-only profile 不适用。没有新增 VLM 或 checkpoint 实验。

## 7. Stage 4：形态学观察

**2026-12-24 双图地标判定。** [正式 MCQ 提示词](prompts/roi_context_mcq_v1.md) 要求先看图 2 的 5×、256×256 context，沿青框所指结构追踪地标，再回图 1 的 ROI 核对同一结构及细胞细节。两图联合判定 landmarks_evaluable，不能仅因 ROI 截断就判地标不可见。背景中无关邻腺的地标不能代替目标结构。

**双图直接匹配。** 不设置独立的信息充分性预判。Stage 2 生成的信息不足选项与其他表型一同参与匹配。若其为唯一最佳匹配，返回实际显示编号和 unassessable。单一混合表型为 single_match。多个选项同等匹配用 multiple_match，无选项匹配用 none_match。landmarks_evaluable 在匹配后记录双图可见情况，不决定是否作答。

### 正式实验默认：ROI＋5×/256² MCQ（2026-12-21）

`stage4_observation.response_format=mcq_roi_context_v1`，prompt运行资产 [roi_context_mcq_v1.md](prompts/roi_context_mcq_v1.md)。保留independent容器兼容接口；每个partial检索patch独立配一张5×/256²背景，输入顺序ROI在前、context在后。由WSIROICropperV2.crop_context依据原WSI的MPP和ROI中心生成真实视野，边界补白、保留原中心及无框图，ROI外沿青框不覆盖内部；不使用旧run图片作为正式默认输入。正式每patch只一次随机A–D选择，换序仅为实验对照；seed42、1200预算。原OPT/H1/H2/H3、category、极性及MIL均不传VLM语言输入，真实双图及原文/角色/hash/网格token沿用既有审计记录。

答案只做现有JSON解析和源选项查表，无新增schema/语义校验器、地标门槛、双向H1或ungrounded pair检查。已知完整外层JSON围栏只去包装，保留原文及format_normalization，不补字段/修判断/重新生成；未知或缺失选择不补造。任意额外回答字段/原始fit文本保留，来源或传输已报错的输出继续按既有失败路径处理。历史严格MCQ实验的围栏失败及统计不回写。

四份runtime配置默认开启上述格式，max_images_per_sample=2；CLI与factory装配共用configure_backend，Stage3/4/5都实际消费该设置。取消MCQ时可显式使用旧自由描述prompt、response_format为空及max_images_per_sample=1。partial正数minimum_regions不再被旧FOCAL固定1限制，聚合仍是any_adequate_positive；按scope调整的是派生spec，不改原clue，也不新增对应关系拒绝规则。global仍走原生all-patch协议，不生成MCQ上下文。

服务启动入口：`CUDA_VISIBLE_DEVICES=4 /data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_agentflow_pathreasoner_service.py --config configs/agentflow/runtime_v2.yaml --port 18211`。代码从配置构建服务payload并调用现有模型加载器，无实验run代码依赖；兼容旧单图请求与新images数组请求。四份配置resident_endpoint=18211，CONCH focal/hierarchical_endpoint=18210；也保留原显式环境覆盖及本地ratio后备配置。旧按run冻结源码启动的服务不会热加载更新，应使用上述正式入口。

本次接入范围是此前partial-clue实验闭环；root Dysplasia handoff和独立mandatory筛查仍保持既有实现，未为其编造MCQ或结论。根任务的历史独立模式auxiliary_skipped边界仍适用，不应把root计划生成当作已完成观察。

<a id="paired-context-pilot"></a>
### 双图实验 v2 · 局部与上下文均为 256×256（2026-12-21，输入已准备）

新实验默认入口为 [地标 B1 裁图](../../run/agentflow_landmark_b1_256_v2/prepare_images.py) 和 [固定 5× MCQ 裁图](../../run/agentflow_partial_clue_roi5x_mcq_256_v2/prepare_images.py)，分别运行同目录 build_jobs.py、validate.py 和 report.py。原图字节、中心、倍率、地标题及 MCQ 选项顺序不变。Context 从 WSI 重新读取，level-0 边长按 256 × (10 / mag) / 对应轴 MPP 计算，定位框重新映射并向外绘制 2 px 青框。相较 512 版同倍率视野边长减半，面积为四分之一。两套实验 runner 均在进入 processor 前检查两张图各为 256²。

[地标 B1 输入预览](../../run/agentflow_landmark_b1_256_v2/index.html) 仍为 Context 在前，2.5×/5×/10× 分别 50/200/50 张。[MCQ 输入预览](../../run/agentflow_partial_clue_roi5x_mcq_256_v2/index.html) 仍为 ROI 在前，115 组固定 5× Context，含原序及换序。旧版仍使用旧目录，禁止将 512 版输出与新输入合并续跑。

### 实验 A 检索图上的 B1 双图解剖观察（2026-12-21，独立运行）

[阅片页](../../run/agentflow_landmark_b1_20261221_v1/index.html) · [分组统计](../../run/agentflow_landmark_b1_20261221_v1/summary.csv) · [进度](../../run/agentflow_landmark_b1_20261221_v1/progress.json)

本轮输入仅取实验 A 的 60 个 selected_patches 列表，不改变前次实验 B 的数据隔离。十例各六地标，每项原 Top5 全部保留。284 个唯一图片哈希对应 300 次独立提问，按病例、地标和排名区分，不重跑检索。原 256² 图作为第二张，第一张从 WSI 同中心裁取青框标记的 512² 上下文。完整隐窝长轴原图已是 5×，新增 2.5× 上下文；其余沿用 B1，共 50 张 2.5×、200 张 5×、50 张 10×。复用 B1 的 prompt_spec.py、requirements.json 和双图 runner，GPU4 临时双图服务重载原服务同一份 Qwen2.5-VL-7B 与 PathReasoner-R1 权重，seed 42、贪心、1200 token 上限。只跑 B1，不使用旧回答或诊断信息。先每组一张，之后每五个位置更新页面和统计。原文、审计、去围栏解析、证据缺失、规则冲突与过滤值分别留存。完整性指标指模型自报地标全部可见、给出确定值且引用已提供图像，不能替代人工准确率。全量通过技术检查后生成 Landmark_B1.zip。

### 十例实验 B · 固定历史 ROI 的低倍上下文配对试验（2026-12-20，已运行，待人工评价）

**输入隔离。** 唯一选图来源为 run/agentflow_partial_clue_conch_mcq_20261220_v1/retrieval/<task_id>/result.json 中的 selected_patches，按 task_id、retrieval_rank 和 roi_id 绑定 images/<image_sha256>.png。先冻结十例 23 任务×5 的 115 行清单，校验 WSI、bbox、倍率、SHA-256 和原始排序。保留空白、拒答及地标缺失图。禁止读取实验 A 结果、重新排名、重定中心、换图或按回答筛样。病例与任务映射见[实验 A 词表](#landmark-retrieval-pilot)末列。

**唯一主比较。** B0 只输入原始 256×256 detail。B1 依次输入带框 context 和完全相同的 detail。两组同一套地标及属性题、相同选项顺序、相同模型和解码，仅调整图像说明。每个 ROI 每组独立一次，共 230 次新生成。历史 MCQ 两组只用于回顾，不能替代 B0。估计的是加入带定位框低倍图的整体效果，未分离标框与倍率的贡献。

**裁图。** 所有 context 均从原 WSI 同一 level-0 bbox 中心读取，输出 512×512。GLANDULAR_EPITHELIUM 的 35 张取 10×，其余 80 张取 5×（含全部 10 张原 10× detail）。读取宽高分别为 512 × 目标 MPP / level-0 对应轴 MPP，沿用原 WSI 倍率标定，记录实际 MPP、层级、裁图变换和边界 padding。越界保持中心并标记有效范围。将原 bbox 映射至 context，外沿绘制 2 px 青框，不覆盖目标内部，保存无框原图、输入图及 hash。标定不明或配准失败记技术失败，保留分母与缺失原因。禁止把 detail 缩放成 context。

**拟用英文提示词。** B0 前缀为 “The only image is the target detail at {detail_mag}×. Use only this field.” B1 前缀为 “Image 1 is the {context_mag}× context. Its cyan box marks the exact field of Image 2, the {detail_mag}× detail. Use context to trace the same structure. Do not transfer findings from neighboring glands. If correspondence is unclear, mark the affected relationship unassessable.” 两组随后共享以下内容，运行前展开对应一行地标和逐属性选项，不传原 definition、旧选项、检索文本、排名、假设或旧回答。

```text
Review colorectal H&E tissue. Report only directly visible observations.
First rate each requested landmark as visible, partial, not_visible or uncertain.
Identify the target structure by its position in the detail.
Then answer each attribute independently using one supplied value.
Use uncertain for an ambiguous finding in an evaluable structure.
Use unassessable when the required structure or relationship cannot be seen.
Choose absent only if the relevant region is adequately displayed.
Do not infer missing segments. Do not give a diagnosis.
Return JSON only with target_location, landmarks, attributes and limitations.
For each attribute return value, evidence_image (detail, context, both or none)
and a short description of visible evidence or the reason for missing evidence.
Only cite images provided in this request.
```

|任务组|需先确认的地标或关系|逐属性选择题（每题另含 uncertain、unassessable）|
|---|---|---|
|CRYPT_BASE|crypt base, muscularis mucosae, same crypt shaft, orientation relative to muscle|basal width vs shaft (narrower/similar/wider), orientation (perpendicular/parallel/oblique), lateral branch (present/absent), basal contour (smooth/serrated/irregular)|
|FULL_CRYPT_AXIS|surface, crypt base, muscularis mucosae, continuous same crypt axis|upper, middle and basal contours separately (smooth/serrated/irregular), basal width vs shaft (narrower/similar/wider), horizontal branch (present/absent)|
|GLAND_SIDEWALL|parent projection, lateral wall, adjacent stroma, parent axis|side-wall gland opening (present/absent), connected gland axis relative to parent (parallel/oblique/perpendicular), continuity with parent (visible/discontinuous)|
|LUMINAL_BORDER|cytoplasm, nuclei, luminal edge|staining (eosinophilic/basophilic/pale/mixed), nuclear shape (round/oval/elongated/slender elongated/variable), nuclear position (basal/central/variable), contour (smooth/broad undulations/narrow slit-like inflections/irregular)|
|GLANDULAR_EPITHELIUM|nuclear outlines, epithelial basal edge, luminal edge, adjacent glands|nuclear shape (round/oval/elongated/variable), staining (light/intermediate/dark), layering (single/apparently stratified), gland spacing (crowded/separated), luminal contour (smooth/serrated/irregular)|
|SURFACE_EPITHELIUM|surface lining, underlying lamina propria, linked deeper epithelium|surface integrity (intact/eroded), stromal inflammatory cells (sparse/moderate/dense), nuclear layering toward surface (decreasing/similar/increasing)|

**判读与审计。** 运行前冻结每个属性的必要地标映射。基底宽度需同一隐窝基底和轴段，方向需可辨肌层及相对方向，分段深度需可靠定位，整条分布需同一完整轴，成熟变化需同一表深结构。地标缺失时只屏蔽受影响属性。分别保存原答与规则处理值，原答中的矛盾不能由后处理抹去。partial 由具体关系是否可判决定。缺图引用、错配、无效 JSON 单列。

**运行前验证。** 当前独立 runner 为单图，双图需独立实验适配。沿用上次 Qwen2.5-VL-7B + PathReasoner-R1 LoRA，核对模型和适配器身份，do_sample=false、seed=42、输出上限 1200。每组独立新会话，按病例交错平衡先后。先按每组任务抽一对，覆盖两个 detail 倍率，检查 processor 实收图片数、顺序、视觉 token、框配准、输出截断及 schema。技术冒烟通过且合同不变时计入 230 次。若双图未实际送达则停止 B1 并报告，不静默退回单图或拼图。

**评估。** 病理阅片者在看模型输出前分别按单图与双图盲评，分轮打乱顺序，记录各属性可评估性、可见取值和同一结构对应关系。主指标为原答在人工判为不可评估的属性上仍给出确定取值的比例（含肯定和否定），各组列出分子、分母。另按固定 ROI×属性总集合报告无依据断言数、正确且有依据的属性覆盖率、技术失败率。对两组均可评估的属性比较正确率，对仅双图可评估者统计新增正确回答，对仍不可评估者统计持续误判，另报邻近腺体误归属。先逐病例配对再汇总，按六类分层，优先复核 40 张基底/长轴图。十例只作探索，不以拒答减少或模型自评作为准确率。交付独立配对画廊、原始输入输出、逐属性对照表、人工盲评表和病例汇总。无人工参考时只报告输出变化与内部矛盾。

2026-12-11 后续调整：当前采用文末“极简校验与评估直通”的 minimal_validation_v2；下文及旧分层记录中的引用、坐标、组合规则限制属于历史行为。

### Partial clue → CONCH retrieval → 两组选择题 VLM（2026-12-20，已完成）

用户授权的十例两组实验已使用GPU2 CONCH/GPU4 VLM完成23条partial clue新检索、115张Top5图及230次VLM生成。结果 [index.html](../../run/agentflow_partial_clue_conch_mcq_20261220_v1/index.html)、summary与validation位于 [运行目录](../../run/agentflow_partial_clue_conch_mcq_20261220_v1/)。换序95/115一致（82.61%，低于候选90%目标）；两组均单选的52对原选项一致52/52，20个差异均为单选与不可评估之间切换。230条JSON可解析并满足允许空选择的运行合同；106条不可评估输出null而未显式选escape编号，严格请求格式符合率124/230（53.91%），单列保留。没有人工图像参考，不能报告正确率。现有VLM服务LoRA完整性校验由用户跳过，本次未重启或重新核验有效权重。实验止于两组VLM，不运行Stage5或DeepSeek；原数据与生产配置/代码不变。

### 原ROI + 固定5×背景的两组MCQ复验（2026-12-21，已完成）

230次新推理全部完成并通过真实双图送达/EOS审计，229次满足原严格JSON合同，1次Markdown围栏失败保留原样。115个原ROI的字节、问题、选项与顺序不变；新增115张5×/512×512同中心context（青框标ROI，另存无框图），中心误差0、无补白。全部115配对计失败的换序一致94/115=81.74%，原单图95/115=82.61%；共同有效114配对上，两者均94/114=82.46%，未见整体稳定性提升。有效逐次对照中25次不可评估→单选、23次单选→不可评估，无人工准确率参考。 [新画廊](../../run/agentflow_partial_clue_roi5x_mcq_20261221_v1/index.html)、summary/validation及原文位于 [运行目录](../../run/agentflow_partial_clue_roi5x_mcq_20261221_v1/)。GPU4原服务已恢复ready且model_identity一致；生产路径未改。

### 当前模型组合（2026-12-09 切换）

三份 Runtime YAML 的 `reviewers.backend: pathoreasoner_r1` 现在准确表示本地 `/data1/yuexin/Adenoma/models/Qwen2.5-VL-7B-Instruct` + `/data1/yuexin/Adenoma/models/PathReasoner-R1` LoRA；版本 `pathreasoner-r1-qwen2.5-vl-7b-lora-v1`。已核实原始 adapter_config：LORA、r=64、alpha=64，基础模型路径匹配，基础模型 config/index 与五个 safetensors 分片存在。PathReasoner-R1 与 WenchuanZhang/Patho-R1-3B 是不同模型。

factory、CLI bootstrap 和服务模型枚举同步装配 `LocalPathReasonerReviewerBackend`；默认调用 `scripts/agentflow_pathreasoner_single_runner.py`，复用 `QwenInference` → `prepare_lora_adapter` → 原有 `verify_loaded_lora`，不改原始权重、不重复实现 `.default` 修复。有效适配器目录由既有内容寻址机制产生，记录在 `model_loading.json` 和每样本 audit 的 adapter_preparation；每次生成前复用逐张量校验，必须 active、enabled、值一致及非零 B。缺文件、base身份不符、权重不匹配或未启用均失败，无基础 Qwen 或旧 Patho 回退。请求、审计和描述 provenance 保存基础路径、原始/实际 adapter 路径、config/index/adapter SHA-256、版本、加载报告；缓存指纹包含模型身份。

旧 Patho-R1-3B 显式选择 `reviewers.backend: patho_r1_3b`（CLI `--reviewer-backend patho_r1_3b`），独立 `reviewers.patho_r1_3b` 配置块，缺省模型为 WenchuanZhang/Patho-R1-3B；独立观察沿用 `scripts/agentflow_patho_single_runner.py`。旧 YAML 将 Patho 标识写在 pathoreasoner_r1 下会失败，必须显式迁移，不能静默解释为新组合。旧 Python 类 `PathoReasonerR1ReviewerBackend` 为历史兼容保留，实际承载旧 Patho，普通调用审计标为 patho_r1_3b_local。路径经符号链接解析为 `shared/models/Qwen2.5-VL-7B-Instruct` 与 `shared/models/PathReasoner-R1`，本次核验 hash 保存于验证目录 model_assets.json。

新组合当前仅开放 `independent_patch_classified_chief_v1`；其他观察模式明确拒绝，避免未经验证的 runner 回退。逐图独立消息、真实图像/倍率、prompt v2、元数据隔离、原文/解析/合同校验均延续；DeepSeek 分类和 Chief 未修改。

### 显式场景背景与观察 prompt v2

**真实可用性边界：下述C版已按要求接入当前三份实验配置，但Patho-R1-3B在本次5图对照中正式回答边界通过0/5，尚未通过可消费输出验收。不要将配置更新称为形态能力改善或已验证的可靠替换；旧v1路径保持有效。**

`contracts/observation_context.py` 定义 observation_background_v1：specimen_site=colorectal、downstream_task=colorectal_polyp_subtype_assessment、source(kind/reference)、visible_fields 和 corroborating_sources。三份runtime配置在 stage4_observation.observation_context 显式声明值和各自YAML引用；不从文件名、MIL、真值或模型输出推断。只有受控字段从 case_context/ROI元数据或显式dataset metadata进入解析。配置与病例/数据集metadata冲突会记录 observation_context_conflict，并在该记录的模型调用前失败；同值元数据仍要求来源引用，不能静默覆盖。未配置背景的兼容v1不隐藏补colorectal默认。

默认运行资产 [independent_patch_observer_v2.md](prompts/independent_patch_observer_v2.md) 使用通用gland/crypt形状、间距、分支、方向、腔轮廓、间质关系、表面/细胞/黏液/质量限制框架，对所有目标一致；只要求可见/可评估的维度，不强制阴性，不暗示10×能解析全部细胞细节。明确部位是给定metadata，patch不一定有息肉/病变；禁止器官重指派、切缘/残留病变、标本类型、未见层次或侵袭深度等推断。A兼容无背景v1、B仅部位 `independent_patch_observer_site_v2.md` 用于对照，C为生产默认完整v2。v1文件保留原样及其历史语义。

实际请求记录 observation_context、prompt_version 和 system_prompt；runner根据 visible_fields 构造user文本，始终保留真实倍率和一张图，并将实际rendered_prompt、system/user文本、背景和来源写入每样本audit。描述provenance记录相同背景、有效system/user及hash/rendered hash；返回审计不符会拒绝该记录。背景source引用不进入VLM语言输入，只有允许的site/task值可见。

### 当前默认：独立单图观察与文本分类

新入口 `roi_retrieval_vlm/independent.py`，合同 `independent_patch_set_v1` / `independent_patch_description_v1` / `independent_patch_descriptions_v1`，模式 `independent_patch_classified_chief_v1`。`scripts/agentflow_pathreasoner_single_runner.py` 每任务可常驻一个模型，对每张图片分别建立新 messages、单样本/单视觉输入并单独 generate，不传过去的 messages、past_key_values 或其他图的输出；不以多图同样本替代独立观察。每样本保存图像hash/实际倍率、模板文本、视觉占位符/网格/token核验、生成参数、结束原因、调用/耗时和 context_reuse=false。代码绑定当前patch，不依赖P1/P2标题。某图失败只记录该图失败，其余继续。成功描述可在同一模型/prompt/processor/runner/图像身份/generation预算下跨任务复用，显示用P标签改变不影响物理patch身份；失败不缓存，复用不计新观察。

三份当前项目配置显式使用 [independent_patch_observer_v2.md](prompts/independent_patch_observer_v2.md)：VLM见当前图像、实际倍率、已知colorectal部位及colorectal polyp subtype assessment通用任务背景，无具体亚型、目标、定义、候选排名、MIL、检索词或分数。该配置只声明当前已知colorectal项目背景，不是所有病例通用默认；直接兼容构造器未配置背景时仍使用 [independent_patch_observer_v1.md](prompts/independent_patch_observer_v1.md) 的原无背景语义。边界仅支持完整 think→answer、answer wrapper 或无未知标签的自然语言；实际Qwen2.5-VL chat_template以普通assistant前缀开始，没有隐含打开think标签。未知 `<th>`、孤立 `</think>` 等不删掉重解释，保留完整原文并标该图不可消费。新模式不调用 DIAGNOSIS 整句遮罩，诊断内容完整保存，交给独立分类隔离。

`fragment_classification.py:FragmentClassifier` 使用独立DeepSeek调用，输入 formal_text、description ID和倍率，无目标/MIL/候选；有背景的v2输入另设 supplied_metadata 和 metadata_is_visual_evidence=false，不把元数据混入原文覆盖范围。prompt [patch_fragment_classifier_v1.md](prompts/patch_fragment_classifier_v1.md) 按精确原文片段分类为 morphology_observation、quality_or_limitation、diagnostic_interpretation、recommendation、unverifiable_or_ambiguous 或 unclassified。代码核对schema/枚举、非空精确引用、字符位置、无重叠和全部非空白字符覆盖；分类位置策略 `complete_partition_unique_quote_v2`：唯一精确引用由代码独立确定真实位置，模型原位置保留在原始output，若不符只记录model_offsets_matched=false提示，不改变文字/类别或因此重试；重复引用必须有精确、可核验的位置，不能猜测。未可靠拆分的句子保留为ambiguous；不改写观察、截掉否定/条件/不确定性来制造阳性。分类失败只限制该图，绝不回退全部原文为形态证据。分类语义正确性仍需独立验证，不以词面医学规则证明类别。

下面的五图联合与历史 narrative 章节为显式兼容/实验模式，旧运行prompt和原始资产保留，不是新默认。

### 显式兼容/实验：中性原生图组联合观察

显式模式 `neutral_patch_group_chief_v1` 接入 factory、bootstrap/CLI、orchestrator、Stage 3–5 和三份 Runtime YAML。真实主链为 `Stage2PlanningResult → Stage3 selected_patches/context → PatchGroup → MorphologyDescriptionStage.run → PathoReasonerR1ReviewerBackend.invoke_group → NeutralDescription → ChiefTargetAssessor → ChiefTargetAssessment → 独立最终研究融合/解释`。该分支绕开旧 `build_reviewer_request`/逐目标 ReviewerFinding/TextStructurer；不把新产物塞进单 primary_roi observation，不启用旧数值 EvidenceEffect。非原生组后端不能在新模式下静默走旧路径；须显式选旧模式。

规范合约在 `contracts/neutral.py`，版本 `patch_group_v1`、`neutral_description_v1`、`chief_target_assessment_v1`，来源校验策略 `neutral_group_source_identity_v1`、图组策略 `conch_top5_single_scale_v2`（此前 `conch_top5_unique_source_v1` 为历史多倍率策略）；三份独立 JSON Schema 在 `docs/model/contracts/schemas/`。`DescriptionResult` 分别携带 `patch_group` / `neutral_description`，`ObservationTask` 独立保存 selected 与 context。

VLM 只看图像、中性 P1…Pn/C1…Cm 标签、真实倍率和中性角色、[稳定通用 prompt](prompts/neutral_patch_group_observer_v1.md)。Top-5 选定后按图像 hash/ROI 身份稳定排序，避免向 VLM 暴露相似度次序；文件路径仅作图像加载，runner 检查实际渲染模板不含文件名/路径。目标、定义、clue、候选诊断、MIL、检索词和排名不进入 VLM 文本。组级比较要求显式 `GROUP[P1,P2]:`。

受版本管理的 `scripts/agentflow_patho_group_runner.py` 使用当前实际 Qwen2.5-VL 架构/processor/template，逐张图建立视觉占位符，核对 `process_vision_info` 实际图像数量、预处理 `image_grid_thw` 数量和展开 image token 总数，再对全部输入执行一次 `model.generate`；没有拼图、截首图或循环五次生成。审计保存渲染文本、图像顺序/hash、预处理配置/hash、输入张量/像素 hash、生成参数、结束原因和调用数。默认单可见 GPU；最终 runner 在加载模型前要求至少10GiB空闲且现存占用不超过1GiB，拒绝占用中的设备，不终止其他任务。CPU `--preprocess-only` 只作预处理审计，不能作为模型观察成功。

当前普通五图已真实验证，parent/overview 仍 `context_capability_verified=false`，遇必需 context 在模型前明确阻塞；普通五图成功不自动开启该门槛。总输入图片预算 `max_total_images=10`，超过即失败，不能丢图。

`NeutralDescription` 保存有序图像映射、完整原文/hash、过滤后正式文本/hash、字符偏移、精确逐图/组级 spans、覆盖与警告、模型/prompt/processor/runner/策略身份。最小分段器只接受独占一行的精确中性标签；不猜测 Markdown/内联标签或语义所属，不可定位文本保留并标为 warning，未描述图片保持 uncovered。重复标签、跨图标签出现在单图段、未知标签不会形成伪造逐图证据。保留既有思考段隔离和诊断/行动句关键词过滤及 `source_filter.json`，失败也记录过滤阶段；关键词过滤仍会误过滤/漏过滤。本轮没有将它升级为医学语义识别。完整原文仅供审计，Chief 只收到过滤后的正式描述。

新模式每任务一次联合 VLM 调用，不为格式漏图自动重写视觉观察；Chief 目标评估和最终融合各最多两次，各用原有 Stage 5 token/timeout 预算。无 persistent 单图缓存；描述的 `ordered_group_input_key` 绑定完整有序图组（含 context）、图像字节 hash、模型/version、prompt、预处理、runner 和策略，不能当作不受其他图影响的单图缓存。显式复用仅复用完整来源匹配的保存图组描述。

以下双路实验与两步 narrative 章节为旧模式/历史边界；不表示当前默认仍向 VLM 提供目标。

### 隔离的无目标文本／目标引导配对实验（2026-12-08）

入口 `scripts/run_agentflow_dual_narrative.py --output NEW_DIRECTORY --gpu GPU`，只读取参考 `run/narrative_141750_20261208_v2` 与原 `full_agent_141750_20261206_v1` 的 C02–C05 任务和实际图像。两路均新调用；中性 user 文本只包含实际倍率和通用自然语言指令，目标引导 user 文本复用 `observer_prompt()` 的目标/定义/必要观察要求，两路 system prompt 完全相同。身份、路径、hash、clue 和排名不进入中性 VLM 文本。Dysplasia 多图任务明确排除，不移除必需 context；不重跑 Stage 1–3、CONCH、Stage 5，不改变当前默认生产配置或最终诊断。

实验使用 `scripts/dual_narrative_seed_runner.py` 包装未修改的原本地 runner，控制 Python/NumPy/Torch CPU/CUDA seed，并记录实际渲染文本、图像张量计数、预处理配置、生成 kwargs/模型 config、EOS/token 数、时间及版本。每次新进程、独立上下文；四对按 AB/BA/AB/BA 执行。全部8次 VLM 原文保存后，才分别用现有独立结构化模块映射原任务目标，避免两路互读或在中性观察前泄漏任务。每路最多一次图像生成，结构化保留原有最多两次尝试；不为本病例放宽词面/范围/引用规则。引用在对照 sidecar 标记来源分支，失败提取与已验证 findings 明确分开。

机器产物为 `summary.json`、逐对 `comparison.json`、原始 prompt/stdout/描述、逐次结构化请求/原文/校验、`generation_controls.json`、`integrity_audit.json`；`comparison.html` 展示原图、身份、两路完整原文与实际 prompt、结构化/引用、失败及耗时。实验 schema 包含两路均 present、中性未提及/引导 present、明确 present/absent 冲突、均未覆盖/无法判断、调用/校验失败不可比较等类别，零计数也保留。`scripts/audit_agentflow_dual_narrative.py` 核验实际模型可见提示、原图、seed、参数/预处理一致、引用和时间顺序，另标记助手文本复核；人工文本复核、独立病理复核和图像准确性验证未执行时均 unavailable。

ROI 本身由原目标检索选出，因此仅称“无目标文本提示观察”，不是无偏 ROI。两路是相关输出，不投票、不重复计分。未提及不表示阴性，引导新增描述不表示幻觉或正确性改善；一致不证明正确。单病例四组不估计总体准确率或稳定提示效应。原文差异、结构化推断、词面拒绝与图像真伪必须分开评价。

### 2026-12-08 当前可选合同：自然语言观察 → 文本结构化

当前三份 Runtime 配置 `runtime_v2.yaml` / `runtime_v2_unified_dysplasia.yaml` / `runtime_v2_probability_fusion.yaml` 显式启用 `stage4_observation.mode: narrative_then_structure_v1`。配置缺省仍为 `legacy_json_v1`，保留旧 HTTP/脚本和 JSON observation v1 兼容路径。下面旧 v1 合同说明只适用于该兼容路径。上一轮中断的 compact JSON / 多图 / Chief 引用修改已撤回；本轮不修复多图、Chief 或性能。

实际链路：`PathoReasonerR1ReviewerBackend` 使用 [自然语言运行 prompt](prompts/morphology_narrative_observer_v1.md)，只向 VLM 文本输入投影真实倍率、目标、形态定义、解剖要求及上下文角色；不带请求/ROI ID、hash、文件路径、MIL、候选及预期方向，不含 OUTPUT CONTRACT TEMPLATE，不要求 JSON、数值置信度或整套 observation。图像仍按原后端传递，单图 runner 对必需 context 仍明确失败，不删除 context。本轮没有宣称本地多图能力已修复。

Stage 4 内 `roi_retrieval_vlm/narrative.py:TextStructurer` 是独立文本模块。`stage4_observation.text_structuring` 明确配置 DeepSeek backend、endpoint、model、key file、token/重试预算；复用现有 raw-only text transport，模型/密钥不可用时留存失败，无 fallback。运行 [结构化 prompt](prompts/morphology_text_structurer_v1.md)，输入合同 `morphology_text_input_v1`、输出 `morphology_text_extraction_v1`，正式 schema 在 `docs/model/contracts/schemas/`；运行时进一步将 feature_id 限定为当前请求目标。DeepSeek JSON mode 实际启用，**未启用 schema 约束解码**，日志标为 unavailable，JSON Schema、字段关系和引用来源检查在生成后执行。最多两次结构化尝试，每次分别留存；不重新生成或修复 VLM 观察来补证据。

代码分离完整 `<think>` 段；不闭合/歧义边界、遗留 JSON/围栏描述明确拒绝。正式描述中的诊断/后续行动句子被排除，并用等长空白保留原文坐标；排除段另存审计。结构化模型只读取保留的正式描述，不能把思考中的猜测当观察。所有 assertion/evaluability/scope/limitation/contradictions 引用必须是正式描述的非空精确子串；代码记录 raw text 的 start/end。当前校验策略 `structure_source_identity_v2` 严格检查 JSON（含重复 key、非有限数值）、schema、目标覆盖、枚举、字段关系、引用来源和绑定身份。移除 feature_id 拆词、状态/可评估性/范围关键词及自动矛盾判断的硬门槛，模型按既有结构化 prompt 提取语义；通过仅表示“结构和引用来源通过”，不证明语义支持或图像正确。状态/可评估性词面疑点、范围扩大疑点和原文矛盾只形成 warning，不触发重写或丢弃。诊断句过滤仍是既有关键词过滤，可能误过滤或漏过滤，本轮没有扩展它。

警告在 `source_description.warnings` 保存 `code/feature_id/quotes/reason`，范围扩大用 `scope_requires_review`；结构化 contradictions 保留完整原文引用并形成 `contradiction_requires_review`，全局条目的 feature_id 为 null。非空警告使 `requires_review=true`，不自动裁决或改成阴性。策略版本和校验含义也在 source_description 保存，validation.json 同步记录。Stage 5 从原文和 extraction 重建同样的警告并比较整份绑定结果，删改警告、hash、身份或观察值均拒绝。新策略显式纳入 fingerprint，历史无该策略标识的 observation 不用新校验器重新解释；历史目录与结果保留。

**缺失信息政策：** observation v2 (`reviewer_observation_v2`) 与失败账本 v2 (`reviewer_ledger_record_v2`) 独立 schema。每个目标都有 `target_coverage`；未提及/未评估是 `not_covered` 且不产生 finding，不转为 absent 或伪装为明确 uncertain。可评估性和 scope 未明确描述则为 null，不能从 preserved architecture 等描述自动补为目标可评估。原文不要求置信度；该版本的 `status_confidence`、整体质量置信度/可评估性/适用性均为 null，`overall_evidence_strength={level:unavailable,score:null}`，不使用提取置信度替代观察置信度。局部 absent 必须有 assertion_quote、adequate 及非空 evaluability_quote；covered 必须有 status 和 assertion_quote，非空 scope 必须有 scope_quote，not_evaluable 状态与可评估性必须一致。代码不以关键词证明阴性或充分性的语义，矛盾只记录待复核。身份和倍率由原请求绑定。

Stage 5 对 v2 复验 schema、身份、原文 hash、引用与结构化值，保存到 `stage5/descriptive_observations/<source_key>.json`，通过同一图像/原文/目标/用途来源键去重并保留请求关联。**v2 当前只允许描述性记录，不进入数值 EvidenceLedger、聚合、EvidenceEffect、Chief evidence assessment 或概率融合**；转换入口返回空数值证据列表，v1 若缺失观察置信度则明确拒绝数值转换。Dysplasia 描述也不能据此授权为 resolved；必需上下文不足仍阻塞。描述未覆盖与观察/结构化/最终校验失败分别记录，均不作为阴性证据。

持久化分层：原 VLM 请求、有效 system/user prompt、完整 stdout (`response.body`) / `model_output.txt`、stderr、runner hash及可得模型身份；旧 runner 无法提供的结束原因/token 数明示 unavailable。`text_structuring/` 独立保存 source_filter、正式输入、schema、prompt/hash、逐次模型原文/解析/错误、引用、最终绑定 observation；不覆盖原 VLM 文本。Stage 4 audit 另记 description_uncovered / image_observation / structuring / final_validation。新模式使用 `stage4/contract.json` 与 manifest 的 mode / policy fingerprint 防止跨合同或 prompt/结构化实现静默恢复，旧运行需新目录。


新 `dysplasia_presence_screening` 使用通用 ReviewerObservationV1；registry 与 schema 都要求唯一 `dysplasia_presence` finding，四种合法状态、身份与图像/来源校验不变。缺失/重复目标、额外分级及最终亚型诊断继续拒绝。合法目标名称和可观察的 dysplasia 描述不受诊断词误拦截。

固定 hierarchical 协议的冻结权重、阈值、原型配置和预处理身份在 measurement 校验中核对。只有 complete measurement 可自动复用；partial 再次执行完整输入。scorer 完成权重与全部原型初始化后才提交内部状态，初始化失败可重试。


### 2026-11-17 统一任务执行（当前默认）

#### 缺口修复（2026-11-17，当前实现）

- 普通 action 的目标不再继承 selector 标签。显式 Stage 2 `clue_assessment_specs.target_components` 作为目标来源；无显式 spec 时使用 `clue:<clue_id>`，推断 spec 不授予注册映射。trace 保存 `source_target_features` 和有来源的 `registered_target_features`，统一请求 schema 要求 source targets 与实际目标一致。Stage 5 仅允许这些显式目标中的 target finding 使用既有精确 KB 映射；无来源标签和 incidental finding 均保持 unmapped，不凭相似词或 selector 标签计分。此规则收紧新请求，不回写历史证据。
- 用途由既有 TaskIntent 结果显式生成 `pipeline_id` 和 `evidence_group`，不再由旧疾病 profile 设置。共享 morphology 保持 subtype 用途，纯 Dysplasia 使用 DYSPLASIA pipeline；Stage 5 尊重显式 dysplasia group。独立 mandatory 兼容任务的既有路由保留。
- Context 必须具有 passing QC 和空间关系：parent 身份及包含关系、overview 低倍包含、adjacent/quality 局部接触或重叠、peer 同 parent 同倍率；不再按同 slide 第一个 ROI 放行。没有满足条件的图像时失败。本地 Patho-R1 单图 runner 明确拒绝 context 任务，不再截断；HTTP 多图路径保留。
- 统一与旧动态请求现在读取真实图像并解码，校验文件存在、图像内容 SHA-256 和尺寸；缺 hash 不用路径 hash 补造。统一 primary model input 也须与内部图像 provenance 一致。测试使用生成的有效 PNG，此为离线图像合同测试，不是病理模型验证。
- Diagnosis-free 检查改为大小写无关，覆盖 evidence text、finding/observation/quality limitations、strength 和 quantitation，补充 carcinoma/adenocarcinoma、诊断性短语及中文标签拒绝。此为确定性合同检查，不等价于完整自然语言医学语义识别。



普通 Stage 2 clue 经 Stage 3 选择、ROI QC、真实裁图后统一为 `MorphologyReviewer/free_morphology_observation`；不再按疾病 Reviewer 或 feature allowlist 选择普通观察执行器。旧五种身份及注册 profile 只保留旧入口兼容，动态旧身份明确映射到同一个独立通用 capability。QualityMucosaReviewer、mandatory screening 兼容任务和 CONCH all-patch route 保留原执行边界；比例任务不会经过普通任务归一化。

Stage 2 原计划不改写。沿用 `feature_name`、`morphological_definition` 和 `observation_requirements`：执行目标确定性转换为“判断该形态是否存在”，不继承 action.goal。trace 保存 clue ID、JSON pointer、定义、请求倍率、解剖上下文、原 observation requirements、实际倍率选择理由和独立 evidence purpose。Stage 4 `model_input.task_requirements` 传递上述观察要求；支持/反对方向、候选和排名只留规划侧，不进入 observer prompt。

`recommended_magnification` 表示允许的倍率备选，实际 ROI.scale 必须属于此集合，也必须属于 registry 技术能力（2.5/5/10/20），不合并疾病 profile 倍率或静默替换。解剖上下文由原字段描述，原 intact/local-assessability 要求一并透传。新增可选 `observation_requirements.context_requirements`（`view_role`、`allowed_magnifications`）明确额外图像要求；缺省不自动增加 context。明确不可局部评估而又未提供 context 图像要求时失败；缺少所需图像、定义或倍率时失败，不猜测医学目标。技术 context 能力只是输入上限；真实裁图物理元数据/hash 仍由既有 cropper/backend 校验。

新生成的 morphology ROI 授予统一身份；旧 ROI 的授权只通过五种明确兼容别名映射，Quality-only 授权不因此放行。新默认仍需注入 Stage 3 selector，未新增默认生产检索选择器。

Stage 5 根据既有 KB 的精确 feature ID 映射决定 registered/unmapped，不再以 `free_morphology_observation` 字符串决定映射。无合法映射的记录为 `mapping_status=unmapped`、`evidence_kind=descriptive_morphology`，不能直接计分；新自动化路径可由受校验的 Chief research assessment 生成独立 `chief_inferred` effect，原始 mapping 仍是 unmapped。合法注册映射沿用原规则、权重和用途隔离。共享执行器不合并 subtype/dysplasia 状态。原文解析收紧为单个未包装 JSON，不提取 `<think>`/散文中的 JSON；缺失关键身份、目标或 diagnosis boundary 不再补造为有效 observation。

旧请求、registry/config 仍可读取，缺少统一 capability 的 registry 加载时补充独立通用执行能力；不读取疾病 profile 来推导该能力。旧 registered profile 请求保留原兼容校验。新统一请求必须有 source-bound task requirements。历史 run 不迁移、不改写，也不以新映射规则重新解释历史证据。


ObservationTask + PreparedROI → ReviewerTaskRequest → 原始记录 → ReviewerObservation / invocation failure。普通与 mandatory 共用请求、原文、重试、schema 校验与调用审计，task profile 不同。

模型只看目标和实际图像，不接收诊断排名、预计方向或调度分组。保留主图/上下文身份、倍率、MPP、图像 hash、模型/prompt、任务/请求/观察身份。Registered profile 继续遵守 target/incidental allowlist；具有 `supports_dynamic_observation=true` 的 Reviewer 可通过 `free_morphology_observation` 接收未注册 clue，要求真实图像、倍率/ROI 授权、`observation_goal`、`morphological_definition` 和 provenance 完整。动态请求使用独立 diagnosis-free prompt；requested targets 仍逐项返回，additional findings 与目标分开保存，不能创建新 clue 或直接评分。Stage 5 将动态观察标记为 `mapping_status=unmapped` / `evidence_kind=descriptive_morphology`，除非存在明确既有 mapping，否则不进入 Hypothesis Score。

PathoReasonerR1ReviewerBackend 复用现有 runner 和 Python/CUDA/HF 配置，当前 runner 为 `/data1/yuexin/patho-r1-3b/run_patho_r1.py`。文本仍经 validator 检查，空输出/非法 JSON 明确失败。可用 --reviewer-backend pathoreasoner_r1 显式启用，真实裁图需 --wsi。

2026-12-08 对 `run/full_agent_141750_20261206_v1` 的 Reviewer 失败逐项复核：5 条失败记录中，Dysplasia presence 的 20× 主图 / 10× parent 文件及 hash 均有效，但本地 backend 在启动 runner 前明确拒绝任何 `context_views`，属于能力不匹配而非图像缺失。C02–C05 四次本地模型均返回非空文本，但以 `<think>` 开头，严格 JSON 解析在首字符失败；离线仅为诊断分离 `</think>` 后文本并去结尾标记，四份剩余文本仍全部不合法，原始资产未改写。C02 的 findings 对象闭合错误且字段漂移；C03/C04 引号/字段错误并输出 diagnosis；C05 抄出 `present|absent|uncertain|not_evaluable`、`number 0..1` 占位字符串，结构未闭合且输出后续行动结论。四份均不满足 observation 身份/字段/类型及 diagnosis-free 合同，不能靠去思考文本转为 accepted evidence。

待实施建议（本次仅诊断，未改业务代码或运行 prompt）：为本地 runner 建立带图像角色/身份的多图输入并在取证前检查能力；减少模型需生成的稳定身份字段，由代码从请求绑定，任何 findings/status/confidence/evaluability/scope 必须来自通过校验的真实模型输出；将枚举/类型说明与合法 JSON 示例分开，评估 schema 约束解码；原图重新观察的有限重试与旧式文本修复分开，保留严格证据校验。现有非 legacy 路径使用 `invoke_unmodified`，schema/parse 失败立即停止，`max_schema_repairs` 不对此路径生效。补记有效 system prompt、runner/version hash、结束原因、token 数和 stderr，避免把未闭合输出直接归因为 token 截断。全部建议需新版本/新目录真实验证；不删除必需 context、不补造字段/置信度、不将失败改成阴性。

普通 Runtime 通过 `AssessmentDescriptionDispatcher.run(previous_results=...)` 传入 Stage 5 提供的有效 ratio measurement。相同输入命中时直接引用已保存逐 patch prediction，另按当前 clue 生成结果和 provenance，不发 CONCH 请求。`inference_key` 使用 `conch_composition_inputs_v1` SHA-256，绑定病例、显式 lesion、完整 patch 行/图像字节、标签顺序和 client 类 / endpoint / model_version / batch_size。没有可核验图像的普通路径不建立复用键；只有显式 VirtualROICropper synthetic fixture 可用 reference hash。未改变服务端已报告 model_version 的隐藏权重变化无法从本地键识别，模型更换须更新该版本。编译工具的独立 `execute_conch_ratio_tool` 尚未接入这个病例 Ledger 复用入口。

独立的 Qwen2.5-VL-7B + PathReasoner LoRA HTTP 服务由 `scripts/model_server.py` / `adenoma_agent.qwen_inference` 提供，不等同上述 Patho-R1-3B backend。2026-11-11 起，本地 pure-LoRA adapter 经 `qwen_adapter.py` 检查：将 checkpoint 中的 `.lora_A/B.default.weight` 规范化为 PEFT 序列化名称，在 `projects/agentflow/artifacts/model_adapters/` 按源权重及配置 hash 创建独立副本，原始模型资产保持只读。副本逐张量核对原值；服务启动后从实际模型逐项验证 LoRA 名称、shape、数值、非零 B 矩阵及启用状态，遇到缺失/多余/不匹配参数即拒绝启动。HTTP 原始响应新增 effective `adapter_path`、`adapter_source_path`、`adapter_validation`，可用 `--adapter-validation-report` 保存启动验证报告。没有配置 adapter 时仍允许显式使用基础 Qwen；配置了不存在的 adapter 不再静默降级。

新 LLM / mandatory 不调用 legacy JSON repair。legacy HTTP 在提取/受限修复前保存原文，修复另存；repair 配置不能解释为新路径自动修复。只返回结构化对象的测试 backend 标明 raw transport 不可用，不伪造文本。

Stage 4 不写病例 Ledger、不判断支持关系或 final。失败、uncertain、not_evaluable、局部未见保持原语义。

同一个 `DysplasiaReviewer` 可以执行不同用途，不能仅凭 Reviewer 名称分组。`mandatory_dysplasia_screening` 与 `high_grade_dysplasia_assessment` 属于 Pipeline B；新增 `subtype_cytology_differential` 为 Pipeline A 在 20× 主图 / 10× parent 上观察直接用于亚型鉴别的核假复层、深染、极性等特征，其 allowlist 排除 dysplasia presence/grade/high-grade focus 输出。生产 selector 仍须显式选择适用 profile；本次不把既有临时关键词 selector 描述为语义路由器。Stage 4 调用审计记录证据用途，原始 ReviewerObservation 仍保持 diagnosis-free 合同。

<a id="stage5"></a>

**2026-12-23 实现更新：** 删除按 target_id 包含 dysplasia 自动支持所有 D 类的规则，保留可信选项支持方向。Final fusion 和两份关系附录明确 HGD/LGD、反应性改变、全十一类自由竞争、不守恒 family mass、不限配对调分、不均等推广全部 D 类；HGD 局部阴性保守解释。global_argmax 一对一映射，删除合并求和，mapping_version 更新为 dsmil_direct_11class_v1。normalize_scores 仍一次归一化，不再乘 MIL。

## 8. Stage 5：Assessment Evidence Pipeline

**2026-12-23 当前融合提示词分工。** [默认分数模板](prompts/stage5_score_fusion_v2.md) 与 [兼容概率模板](prompts/stage5_probability_fusion.md) 各自声明输出格式，均包含 11 类独立评分、HGD 语义、证据可靠性、同源去重及 Global CONCH 限制。管状与锯齿占比单独使用时权重低，HGD 可能伴随预测绒毛比例升高，避免将同一信号同时用于结构与分级。仅在其他形态支持传统腺瘤鉴别且覆盖和分母合适时参考 V/(T+V)。分母缺失或为零时该比值不参与调整，不能仅凭 patch 比例跨过 25% 翻转排序。

有局部目标评估时追加 [共享关系附录](prompts/neutral_target_fusion_relations_v2.md)。先判可评估性，not_observed、不可评估或必要地标缺失对该观察零调分。多匹配和无匹配不强套单选极性。明确单选按选项映射决定方向，关系和 absence_significance 辅助判断强度。先聚合各 patch，每个不同形态目标只净调分一次。持续可评估的局部 defining 冲突可参考 45%–65% 相对降幅，focal_ancillary 参考 0%–15%。两者仅为归一化前的研究提示，不应用于全局比例，不按 patch 连乘。以下历史记录中冲突的旧规则以本段为准。

2026-12-21正式MCQ消费：Stage4保存mcq_roi_context_v1 bundle，不把JSON包装成自由描述。Stage5按MCQ分支跳过fragment_classifier，将真实结构化答案、所选视觉文本与ROI/context来源元数据送现有IndependentTargetAssessor；Chief仍使用原support/conflict/not_observed schema与prompt解释，不新增代码判定或强制改写关系。实际selected_option_id由源MCQ还原结果提供，Chief回显不能替代该选择；失败/未知选择保持空。现有最终fusion_inputs展开可信selected_option_detail、多目标极性、absence_significance和候选映射，context只向文本Chief传hash/倍率/bbox等元信息，不发送图片字节。原文、完整双图源链和Chief解释均保存。旧自由描述分类和global测量消费保持，未增加固定扣分或诊断验收门槛。

2026-12-15最终目标装配：新增prepare_target_for_final_fusion，按可信clue/spec补全absence_significance（缺省ratio=defining、其他=focal_ancillary）和scope，保留多目标极性；dysplasia目标显式支持SSLD/TSAD/TAD/TVAD、反对SSL/TSA/Tubular adenoma/Tubulovillous adenoma。对实际返回的selected_option_id，在最终payload的patch_results（兼容patch_relations）展开selected_option_detail，来源为可信选项表，不采用模型伪造detail、不推测缺失选择。relations附录按用户要求改为defining持续可评估conflict通常减45%–65%、focal_ancillary最多减0%–15%，并加入D与基础类质量转移；这是研究prompt指导，不是代码固定扣分，也未经校准。

2026-12-15最终融合prompt同步：stage5_score_fusion_v2.md及neutral_target_fusion_relations_v2.md按用户提供全文更新，明确not_observed不可评估项中性、可评估conflict结合absence_significance区分阴性强度、多目标极性、局灶异质性及比例测量优先。保留11类relative class_scores、一次归一化、相关来源去重和单次提案约束。该次仅修改语言规则；随后已补齐absence_significance由任务到目标Chief及最终payload、由比例测量到最终payload的传递。未新增确定性权重；随后最终装配已支持对已有selected_option_id展开可信定义并绑定目标极性，但未实现上游VLM选项选择。未提供的选择不得假定存在，新语义实际遵循尚未验证。

2026-12-15目标关系prompt修订：independent_target_relations_v2.md按地标可评估性区分support（可评估且目标存在）、conflict（地标完整且明确观察到不相容的正常基线或替代形态）、not_observed（缺地标/切向/伪影或无相关提取信息）。not_observed需在reason或limitations说明地标可评估性。仅改变prompt语义，不改JSON schema、单次解释策略、跨patch冲突保留及最终融合消费；visual_options选择仅适用于实际提供该结果的场景，当前默认输入仍为提取文本，未新增选项盲评。

2026-12-15配置对齐：四份维护中的runtime YAML的stage5_chief.mode均为score_fusion，prompt现统一声明projects/agentflow/prompts/stage5_score_fusion_v2.md，与实际fuse分支一致；有target_assessments时仍按代码追加neutral_target_fusion_relations_v2.md。stage5_direct_chief.md保留供explanation模式使用。当前融合分支按mode在代码中选择模板，配置字段对齐并不表示新增了任意自定义融合prompt能力。

2026-12-11 后续调整：当前采用文末“极简校验与评估直通”的 minimal_validation_v2；下文及旧分层记录中的引用、坐标、组合规则限制属于历史行为。

### 背景元数据与视觉证据分离

有 observation_context 的描述使用 `patch_text_classification_v2` 与 [patch_fragment_classifier_context_v2.md](prompts/patch_fragment_classifier_context_v2.md)，来源策略 metadata_separated_fragments_v3；无背景旧描述仍用原v1分类prompt/schema/策略。新分类增加 supplied_background 类别与逐片段 evidence_origin=visual_description/supplied_metadata/mixed_or_uncertain。分类输出仍必须覆盖正式描述全部非空白、保持精确quote和否定/条件/不确定性，不能把gastric替换成colorectal或补造观察。normal surgical margin、无残留、诊断/标本/范围推断由DeepSeek语义分类隔离，无新增器官或诊断关键词遮罩规则。

代码仅允许类别为形态/质量且 evidence_origin=visual_description 的片段消费；metadata或mixed片段即便被模型误标为morphology也不成为直接证据。Chief输入把provided metadata与允许的原文片段分开，并标metadata_is_visual_evidence=false；引用检查拒绝隔离片段，不能引用背景对象支持目标存在。器官/范围不一致的片段局部限制，其他合法片段保留；语义origin/category仍是模型判断，结构校验通过不证明分类或图像正确。

### 当前独立片段证据：局部消费与确定性回退

`independent_assessment.py:IndependentTargetAssessor` 当前合同为 **`independent_chief_target_relations_v2`**，运行prompt为 [independent_target_relations_v2.md](prompts/independent_target_relations_v2.md)，schema为 `docs/model/contracts/schemas/independent_chief_target_relations_v2.schema.json`。每个目标、每张实际patch的relation只能为 **support / conflict / not_observed**，无第四种或null关系。support允许具体形态对部分目标组成的支持，保留matched_aspects和missing_conditions，不等同完整确认；conflict为明确反对目标的形态，至少一条真实同图形态引用，不再表示模型输出互相矛盾。not_observed为本轮文本未记录支持/反对，reason分为explicitly_not_seen、not_mentioned、detail_or_scope_limited、no_usable_description；原因不触发继续取证。支持/反对的reason为null，但relation不允许null。Chief只见允许的原文片段及同源背景，不见图像/MIL/候选；不补数值置信度、权重或取证建议。

消费策略 **`localized_three_relation_consumption_v4`**：保留完整精确quote/offset、description/patch/fragment身份、分类来源/hash、逐目标逐图覆盖、scope和字段关系。support/conflict必须引用真实同图形态且说明支持/反对方面；不做feature_id逐词匹配或关键词判状态。删除因目标定义/必要条件未全部覆盖而否决已有partial support的全局门槛；若缺失使关系本身无法成立，由Chief给not_observed/detail_or_scope_limited。explicitly_not_seen必须有原文明示的引用、同图evaluability_basis及local_patch范围；缺条件则只作为局限，不当充分阴性。not_mentioned允许无引用、不能编造未见句；detail_or_scope_limited保留局限依据或明确缺失条件；no_usable_description保留原patch失败。后三种不产生阴性分数。所有关系均不外推整例/全片。

逐图support与not_observed共存不构成冲突；support与conflict共存必须保留全部双方来源ID并设置cross_patch_disagreement，目标由Chief在三类中作主判断并解释，不以代码静默覆盖或重复计分。融合只消费通过完整性检查的局部片段；warning和上游局部失败不剥夺有效同伴证据。伪造/跨图引用导致评估校验失败，不能伪装正常结论；消费时发现文件损坏则隔离受影响来源、保留可核验同伴。Chief整次失败保留assessment_execution_status=failed，没有代码合成三分类结果。summary/manifest/trace携带实际chief_target_contracts及target_relations，技术状态与关系分开。当前默认三份配置显式target_relation_contract，新schema、消费策略及prompt/fusion prompt哈希进入fingerprint，旧独立合同不能静默恢复或消费。历史schema、prompt及旧运行原样保存，旧conflicting不能机械改名为conflict。下方联合模式为独立的历史兼容合同，不代表当前独立模式的可选关系。

最终概率融合使用过滤后的typed目标/逐图片段及相关性信息，再独立读取MIL。无有效形态证据而MIL合法时，代码确定性返回原MIL及argmax，source=mil_only_fallback，不调用LLM抄写概率；MIL非法则unavailable/null。有有效证据时独立调用融合并报告局限；融合调用失败的新模式也保留合法MIL作为研究回退并明确未采用形态。validated_decision旧门槛保持。

### 联合兼容模式的 Chief 目标评估与研究消费

Stage 5 `_consume_neutral` 从 task 重建图组、核对病例/图像字节及保存的原始输出，保留描述后调用独立 `ChiefTargetAssessor`。输入仅含目标 ID/形态定义/必要条件、正式描述及来源元数据，不含 MIL、候选排序、真值或预期诊断方向，不发送图像，也不发送含思考/被过滤诊断内容的完整原文。Chief 判断的是“文字描述提供什么证据”，不重新看图或证明 VLM 图像正确性。运行 prompt 为 [chief_target_assessment_v1.md](prompts/chief_target_assessment_v1.md)。

每个请求目标恰好一个结果：`supported`、`explicitly_not_observed`、`insufficient_description`、`conflicting`，保留逐图结果、精确引用/解释、可评估性引用、局部范围、缺失条件、冲突、限制及 warning/requires_review。格式/引用/身份为硬校验：引用必须绑定当前 description/group/label/patch、非空精确子串及合法位置，并完全落在相应 image/group span 内；跨图组级引用不能伪装单图。阳性须引用；局部明确未见须阴性说明、局部 scope、充分评估依据字段且没有缺失条件；不足不能携带阳性/阴性结论，冲突保留至少两个不同原始来源。关键词不证明医学语义。未提及不是阴性；跨图差异不自动是冲突，不能从不同视野拼凑同一结构内共现。

源描述/Chief 模型输出/绑定评估/最终研究结果分开存储。评估包含在 `AgentState.chief_target_assessments`，EvidenceEngine 更新和 StateStore 恢复保留该类型化来源链；Stage 5、最终消费入口均重验，不允许删除 warning 或覆盖消费标志。`confidence=null`、`numeric_scoring_eligible=false`，没有为旧 EvidenceEffect 填权重。`requires_review`/冲突/不足只作限制；无警告且有合规支持/局部明确未见的评估才可进入可选研究融合 `target_assessments`。其余进入 `target_assessment_limitations`，不能作为 claims 引用或调整概率。

概率融合是独立于目标评估的后续调用，此时才读取 MIL。新的 typed claims 使用 `target_assessment_ids` 和 `local_selected_views`，不伪装旧 evidence_ids；原 EvidenceLedger 路径保留。描述和 Chief 评估是同一 `source_chain_id`，相同评估去重；共享图像 hash、邻近/重叠区域、多目标及跨组复用保持相关性来源，不作独立似然乘积。补充 prompt 为 [neutral_target_fusion_v1.md](prompts/neutral_target_fusion_v1.md)。当只有限制而无可采用证据时，仍可独立调用最终融合记录限制，但代码要求完整 MIL 概率逐值不变、claims 为空。旧无任何证据/限制路径仍跳过生成并返回 MIL-only。解释模式只附带 typed context，不授权改变旧代码判定。

结果、manifest、Chief trace 和 summary 的 `neutral_workflow` 展示任务数、selected/context 图数、实际联合/Chief/最终调用数、覆盖、目标结果和融合采用 ID。`validated_decision` 原门槛保持，研究生成成功不代表正式诊断验收。

2026-12-08：新的 `reviewer_observation_v2` 采用描述性消费策略（第7节）。null 观察置信度/整体强度不转换为数值 EvidenceRecord；`stage5/descriptive_observations/` 按来源键去重，仅保存引用与用途，不进入本节旧数值聚合或最终融合。旧 v1 数值证据路径保留，并显式拒绝缺失置信度的转换。

### 可选 11 类最终概率融合（2026-12-06）

新配置 `configs/agentflow/runtime_v2_probability_fusion.yaml` 同时选择 `stage5_chief.mode: probability_fusion` 和 `output_policy: stage5_probability_fusion_v1`；两者必须匹配，且只支持启用最终调用的 Direct 模式。旧配置缺省 `mode: explanation`。前序规划、取证、审核、聚合与 Chief evidence assessment 保留；仅最终 explanation 调用被融合替换。

`stages/stage5_evidence/probability_fusion.py` 从 Runtime 显式接收 Stage 1 `dsmil_prediction` 的完整 11 类概率，按 `DSMIL_CLASS_LABELS` 顺序校验；不反推七类分数。融合输入只投影 active/accepted 的 Reviewer 观察、CONCH measurement、完整有效引用的聚合、来源、质量、范围和局限；保留相同 ROI/patch 来源与 measurement source_patch_ids，聚合不是额外独立票数。规划、失败、not_evaluable、旧代码排序、标签、EvidenceEffect 与归因不进入输入。

2026-12-10 当前三份 Runtime YAML 的 Chief 改为 `mode: score_fusion`，七类输出仍为 `single_pass_global_argmax_v1`。独立新模型合同 `stage5_score_fusion_v2` 使用 [schema](../../docs/model/contracts/schemas/stage5_score_fusion_v2.schema.json) 和 [版本化 prompt](prompts/stage5_score_fusion_v2.md)。以下 v1 概率约束仅适用于显式旧模式，旧 prompt/schema 均保留。

新 Chief 仅输出完整有序11类 `class_scores`、rationale、claims、limitations；分数是已经结合原始MIL和有效形态证据的最终相对分数，不是逐条证据权重或增量。禁止同时生成 probabilities 或标签，代码不额外乘MIL。严格JSON（拒绝重复key/NaN/Infinity）、类别完整无补零、真正有限数值（拒绝bool/字符串）、非负且至少一项正；沿用全部证据/assessment引用和局部范围校验。缺失观察不能补造阴性。2026-12-19起Stage2及Stage5 Chief启用thinking/high，片段分类仍disabled；模型名与证据消费规则保持。

代码 `normalize_scores()` 先除以最大分数，再以 `math.fsum` 求分母，按比例除法生成概率，最后执行原1e-6概率合法性检查；无softmax/epsilon/平滑/温度/残差补偿/持久化舍入。原始零保持零；极端动态范围仍受IEEE浮点表示精度限制。`raw_score_sum` 普通范围以fsum保存，溢出记录字符串与overflow状态，不影响归一化计算，也不写JSON Infinity。原文、raw_class_scores、sum状态、scale_max、scaled_denominator、`max_scale_fsum_v1`策略、证据校验、代码argmax来源分别留存；最终结果标记 `stage5_normalized_fusion_result_v2`，区别模型提案合同。normalized不等于calibrated。

先归一化11类，再按 `dsmil_11_to_morphology_7_v1` 合并；dataset_prediction保留11类，research_prediction保留7类，标签仍由single_pass_global_argmax_v1确定。最终代码结果另有 `docs/model/contracts/schemas/stage5_normalized_fusion_result_v2.schema.json`，不作为模型提案schema。新来源 `stage5_score_fusion_v2` 同步Chief decision、manifest、trace和summary；读取器复算raw分数及归一化审计。融合目录comparison.html明确展示模型原始分数和代码归一化研究概率。非法引用仍失败；无证据及原策略允许的融合失败复制合法MIL，不调用模型补分数、不修复非法MIL。保留两次有限重试，分数和不为1不触发重试。Runtime/factory/bootstrap/CLI经公共配置解析接入score_fusion；模式、策略、prompt/schema内容进入恢复fingerprint，必须新目录，禁止跨合同恢复。

合同为 `docs/model/contracts/schemas/stage5_probability_fusion_v1.schema.json`，运行 prompt 为 `projects/agentflow/prompts/stage5_probability_fusion.md`。模型输出 probabilities、rationale、带 evidence_ids / observation_scope 的 claims 和 limitations；代码校验有限数值、严格 11 类、[0,1]、总和误差≤1e-6、有效引用和范围；不执行旧评分方向/Top-3/D比例限制。代码按 MIL 类别顺序确定 argmax 并列首项。结构化范围和明显全片阴性叙述有检查；任意自然语言医学断言仍需人工复核，不把合同通过等同语义正确。

无有效观察/测量时不调用，原样保留 MIL，来源 `mil_only_no_evidence`；局部有效阴性仍为证据。原始 MIL 缺失/非法明确失败，不补概率。最多两次生成/解析/校验尝试，持续失败则 research prediction unavailable、标签与概率 null，保留错误和旧代码结果。

最终 prediction 同步至顶层、morphology_result、final label、manifest、decision trace；`legacy_code_prediction` 保存对照。validated_decision、原始校准状态及独立 dysplasia 状态保留。评估入口 `read_prediction()` 对融合 unavailable 不回退旧 Top-3。运行输出策略及既有 fingerprint / manifest 校验阻止跨版本续跑，必须选新输出目录。请求、原文、解析、校验错误/重试、prompt 文本及 SHA-256 位于独立 `stage5_probability_fusion/`。既有两份运行 prompt 路径不变。

真实单病例回放入口 `scripts/replay_agentflow_probability_fusion.py SOURCE NEW_OUTPUT`，只读历史 Stage 1–4 资产，通过真实 DeepSeek backend 调用 Stage 5；不是重新取图的全流程测试。该入口拒绝已存在输出目录，保存结果/manifest/trace/对照及四项核心输入 hash 校验。


2026-11-18 更新：Chief evidence assessment 默认 8000 tokens、explanation 默认 6000 tokens，各最多两次尝试。配置键分别为 `stage5_chief.evidence_max_new_tokens` 和 `explanation_max_new_tokens`，旧 `max_new_tokens` 仅兼容 explanation。依据是本次 4000 completion tokens 全被 reasoning 消耗：assessment 提升到原预算两倍，较短 explanation 提升到 1.5 倍以预留最终 JSON；这是待真实验证的工程预算，不保证模型完整输出。实际 backend 仍继承 planner 的模型、thinking/reasoning 设置，`max_new_tokens` 映射 API `max_tokens`，实验 usage 证明 reasoning 占用此预算。本轮不调整 provider 参数，也不把 JSON mode 当作 schema 保证。

同输入 partial 重试成功后使用既有 supersession 机制替代活动旧测量；历史 Ledger 不回写。不同 measurement scope 分组隔离，所选聚合结果仅引用实际采用的 measurement。


当前 LLM 流程已接入五步，代码在 stages/stage5_evidence/：

Runtime 通过 `stage5_mode` 提供两种执行模式。`iterative`（显式兼容）执行 Stage 2–5 的循环；`direct`（默认）执行一次 Stage 2 full plan、一个已验证的 Stage 3/4 action batch 和一次 Stage 5 更新，不因低置信度自动重启规划。Direct 输出 code-derived `research_prediction`，并将 `validated_decision` 继续置于校准、readiness 和 mandatory projection 门槛之后；没有候选时明确输出 unavailable。Stage5-only replay 只读取既有 Stage 1–4 产物，在新目录写入派生 Stage 5 产物，不覆盖历史 raw output、观察或 Ledger。

当 `stage5_mode=direct` 且 `stage5_chief.enabled=true` 时，Runtime 复用 Stage 2 的 DeepSeek transport。代码先完成 EvidenceEngine 的归一化和聚合；有固定 mapping 的 assessment 沿用版本化规则，无固定 mapping 的合法 subtype assessment（含 hierarchical ratio）进入 `ChiefEvidenceAssessor`，代码严格校验 evidence/assessment 引用、候选边界、方向、强度、局部 scope 及互斥路径后生成 `chief_inferred` research effect。贡献由 `chief_evidence_research_v1` 的强度表决定（limited=0.10、moderate=0.18、strong=0.20，再乘质量），不使用模型语言置信度；该 policy/prompt hash 纳入新运行 fingerprint。代码据此从 Ledger 重算 effect、排序、confidence、readiness 和授权 ChiefDecision，随后 DeepSeek 解释该授权结论。输入显式分为 `subtype_evidence` 与 `dysplasia_evidence`，且只包含 active accepted 记录。`DeepSeekChiefValidator` 校验结构化 claims 的 evidence/feature/status/scope、effect 方向、CONCH 量化边界和 dysplasia 隔离；它不能改变 label、ranking 或 confidence。模型请求、原文、解析和 validation 保存在 `stage5_chief/`；解释失败只改变 `explanation_status`，不会覆盖独立有效的代码诊断，诊断阻塞条件仍由代码决定。`stage5_deepseek` 仅作为旧配置别名，`iterative` 不调用该 adapter。
Run manifest additionally records `dysplasia_execution_mode`、`assessment_protocol_version`、`review_policy`、`stage3_free_clue_policy`、`ranking_policy_hash`、`stage5_policy_hash` 和 `chief_prompt_hash`，用于区分 Direct research replay、统一 Dysplasia handoff、动态 clue 路由和历史策略。

| 步骤 | 文件 | 责任 |
| --- | --- | --- |
| 5.1 Normalization | normalization.py、groups.py | correction/supersede、去重、来源、质量、scope；排除 pending/rejected；隔离 subtype / dysplasia 用途 |
| 5.2 Assessment Aggregation | aggregation.py | 仅 subtype_evidence 的 Focal / Composition 跨 ROI/patch/clue 聚合；Dysplasia 使用独立 interpreter |
| 5.3 Hypothesis Evidence Mapping | mapping.py | Focal Feature Rule、Composition Assessment Rule；每组每候选一次净贡献 |
| 5.4 Update & Ranking | hypothesis_update.py、confidence.py | 重算独立 group 的 E(h)，校准七类先验、log-prior 融合排序、独立校准诊断置信度 |
| 5.5 Diagnostic Decision | decision.py、evidence_queue.py；readiness.py 保留覆盖解释和旧合同 | Diagnostic Confidence ≥ τ 且 No More Evidence Required 才结束循环；未知、关键未决与可执行高价值任务分别保存 |

pipeline.py 串联，engine.py 按保存版本分派，service.py 发起审核后适配、按 action 批次入账及持久化。reducer.py、consistency.py、dysplasia_interpreter.py 保留兼容归约、一致性、独立解释；legacy 计分未删除。


自动化配置以 `stage5.review_policy` 优先，兼容根 `review_policy` 与旧 `evidence_review`；旧 `model_only_research` 作为 `automated` 的读取别名。`stage5.evidence_update.recompute_from_active_ledger=true` 不可关闭；`stage5.chief.evidence_assessment_enabled` 与 `explanation_enabled` 可分别控制评估和解释，`explanation_only_after_code_decision=true` 不可关闭。两份默认 Unified 配置同步使用自动接受策略，显式 `human_review` 仍可用于兼容路径。

正常 Reviewer 与动态 Reviewer 共用自动合同接受，Quality Reviewer 保持原用途，CONCH ratio 保持独立 all-patch 路径。新的 `review_status=accepted_automated/accepted_unmapped` 在 Ledger 保存，`acceptance_status` 显式区分；历史兼容投影和审核日志保留 `accepted` 字段。`rejected_contract` 失败记录包含原因，不进入有效聚合。`superseded`/`invalidated` 记录排除；correction 保留原历史并撤销旧 effect。Chief assessment 以规范输入 hash 独立保存在 `stage5_chief/evidence_assessment/<hash>/`，当前输入相同时可复用原文并重新执行校验。

### 两个 Evidence Group 与条件解释

| Evidence Group | 更新内容 | 例子 |
| --- | --- | --- |
| `subtype_evidence` | 七类息肉亚型的 Evidence Score、融合与排序 | Villous/Tubular composition、ECF、serration，以及直接服务亚型鉴别的 cytology |
| `dysplasia_evidence` | Dysplasia presence、适用 grade、high-grade focus、reactive/regenerative differential 与已审核范围 | Low-grade / High-grade / Reactive；不生成亚型排序贡献 |

每个 `HypothesisState` 现在分别保存 `subtype_evidence` 和 `dysplasia_evidence`。前者引用该候选的 assessment keys/IDs、原始 evidence IDs 与 contribution IDs；例如 H_TVA 的 `conventional_architecture_composition`。后者引用独立 task、workflow/assessment status、逐观察 hash-bound 人工审核、`dysplasia_presence`、`dysplasia_grade`、`high_grade_focus` 与完整 `SubtypeDysplasiaInterpretation`。尚未注册、未审核、不可评估、冲突和未解决均保留，不从候选名字补结论。

证据用途保存在 EvidenceRecord.metadata，并由 Stage 3/4 审计透传。缺少显式字段的历史记录按明确 task_profile 或 dysplasia 专属输出解释；不按 Reviewer 名称或医学关键词猜测用途。mandatory / high-grade profile 整体归 dysplasia；专属 presence/grade/high-grade 输出不能显式标为 subtype。ordinary inflammatory task 的 reactive finding 与 subtype cytology 仍可独立形成 subtype 证据，同一图像上的 mandatory reactive finding 只服务 dysplasia 解释。

Stage 5 在归一化后隔离两组，仅 subtype 进入 Assessment Aggregation、Hypothesis Evidence Mapping、排序、形态冲突和普通鉴别 Planning 上下文。Mapper 另设拒绝边界，防止将 dysplasia 包装成普通 AssessmentResult。跨组 correction/supersede 明确拒绝；同图像、同特征也不会跨组去重、合并支持或生成亚型冲突。Dysplasia-only 更新不触发亚型 tie-break 或改变七类分数/置信度。两组仍可共存于有用途标签的同一 append-only Ledger；`active_evidence_ids` 表示有效记录，不表示每条记录都参与排名。

共享 ROI/观察只表示输入来源可以相同，不表示结论可以跨 Pipeline 直接复用。Pipeline A 的 `subtype_cytology_differential` 观察只进入 subtype 解释；Pipeline B 的 `mandatory_dysplasia_screening` 观察由独立解释器根据已验证 Reviewer 输出决定 Dysplasia 状态。形态任务中的 Dysplasia-only finding 会保留 provenance，但不会自动形成 subtype assessment/ranking contribution。

Pipeline B 的已验证完整筛查观察由既有 `dysplasia_interpreter.py` 按第 9 节策略解释，关联所有七类候选，当前 subtype 改变时读取对应解释。其他任务的零散 dysplasia 证据保留为 `uninterpreted_evidence_ids`，不能补造完整筛查或自动标记 resolved。解释新增 `scope=reviewed_tissue`、`reviewed_roi_ids`、`extent_status=not_quantified`：当前记录取样范围，不从 ROI 个数计算全片病灶比例。Dysplasia 的未决/与候选不相容仍可阻止整体完成，但不会增加或扣减普通 Hypothesis Ranking 分数。

Stage 5 Direct Chief 的解释 payload 只包含 accepted Reviewer evidence、CONCH measurements、对应 assessment results 和 evidence effects；`tissue_context_evidence` 及 normalization provenance 仅用于 Runtime routing/readiness，不发送给解释模型，避免大 WSI context bundle 超出模型上下文。Validator 允许代码 `absent` finding 在解释中投影为 `not_identified` / `not_identified_in_reviewed_tissue`，并允许同一 claim 引用多个同状态 witness；缺少 evidence ID 的 limitation claim 可以保留为限制说明，不能成为 supporting/conflicting 医学结论。

基于 `141750_650611001` unified Stage 1–4 结果的 Stage 5-only replay 使用当前证据重新计算，Direct Chief 的首个请求因旧 payload 含 11M-token context bundle 被拒绝，随后修正为排除 routing/context provenance；再修正 `absent`/`not_identified` 与多 witness claim validator 映射后，最终 explanation 状态为 `validated`。结果保留 H_TA 授权 hypothesis、composition patch-count discordance、required-feature coverage incomplete、calibration unavailable 和 dysplasia unassessed 等 review flags，不改变代码授权诊断或产生 final label。

### 8.1 原始证据、group 与修正

EvidenceRecord 留在 Ledger，保存观察、ROI、图像、模型、审核与修正关系。AssessmentResult 以 evidence_ids 和 provenance 引用原记录。

group 按 case、明确 lesion scope、assessment key 关联；focal 默认为 `focal:<feature>`，常规腺瘤组成组为 `conventional_architecture_composition`。换 clue/action/轮次不能额外得分。

先 correction/supersede，再聚合。有效修正撤销旧贡献，历史保留。缺失目标、循环替代、非有限数值、身份冲突在入账前拒绝；pending correction 不替代已接受证据。

### 8.2 Focal Presence

2026-11-23 Presence-only 修正：合法局部观察的执行完成与候选一致性、正式授权分开。`resolved/absent_in_reviewed_tissue` 不推出候选冲突或要求满足；局部 present 同样保持 `indeterminate/unresolved`，直到有明确关联规则和 lesion alignment。Chief 限制语句只作有限短语识别，不宣称完整自然语言语义理解；未能确定的目标/范围表述报告 `presence_narrative_target_or_scope_requires_review`。完整输出被拒绝为 `validation_failed`，与生成/截断/解析失败分开，最多两次请求，失败不覆盖合法研究贡献。详见本文件 2026-11-23 变更记录。

可评估、质量达标的局部阳性可确立取样范围内阳性，重复阳性 ROI 不逐条加分。计数用于解释，贡献依据有效 witness 的 confidence、quality、范围。

例如三个已审核 ROI 为 adequate present、adequate absent、limited uncertain，形成 observation_count=3，正/负/未决各 1，aggregated_finding=present、scope=sampled_regions。不同 ROI 正负差异为空间异质性；同一可比较视野相反结论保留冲突。

not_identified 只指局部未见。无经审核取样覆盖时阴性诊断贡献为零。负向范围只读取 sampling_coverage：validated、lesion_scope、representative_sampling 均为 true，并有 lesion 身份。采用审核 coverage fraction，不累加 ROI 数或重叠覆盖。部分覆盖可给受限反对，充分性仍受 coverage gate 约束。

### 8.3 Compositional Ratio

compositional_ratio_to_evidence() 保存 counts、proportions、patch predictions 与 provenance；不再固定按 20% 生成 villous present、tubular 或 mixing 特征。

同 patch 去重；明确不同 patch 集可求并集；相同 patch 相反标签保留 conflict。只有总计数且重叠不可知时保留代表性批次并记录 overlap_unknown，不直接相加。未知/未映射 patch 保留实际分母，不将 patch 比例称为面积比例。

共享评估可有多个 clue_ids，observation_count 为去重 patch 数。例如 127 个 patch 同时服务 C01/C02/C06，仅形成一个 Composition Assessment 及各候选对该 group 的一条贡献。

普通 Runtime 复用成功 CONCH 测量时，同 scope / source_version / quality 的后续 clue 不再追加重复 measurement；执行 history 保留每个 action、clue、Planning invocation / attempt，以及共同的 `inference_key`、`inference_task_id` 和 evidence IDs，`execution_status=reused`、`model_invoked=false`。原测量不可变，不把后续轮次 clue ID 写回旧证据。当前 `max_actions` 仍按已选择的 clue 执行步骤计费，复用步骤也占一个 action；它不代表 CONCH HTTP 请求次数。大于 batch_size 的一次 all-patch 推理仍会分多个 HTTP batch，本病例 25 patch / batch_size=32 对应一个请求。

### 8.4 规则与测量有效性

配置为 [knowledge_base_v1.json](../../configs/agentflow/knowledge_base_v1.json) 中 assessment_rules.conventional_architecture_composition。Focal 使用 Feature Rule，Composition 区间、方向、权重读取 Assessment Rule。

minimum_validity 要求 lesion_scope、representative_sampling、validated_measurement。诊断级解释还需真实 lesion、适用标准、标本类型与显式区间（lower/upper 和边界包含方式）。正式配置不代填阈值：当前 standard=null、specimen_types=[]、interpretations={}。

有效性不足时已检出组成可按 screening_effects 提供受限支持；默认 TA/TVA 权重 0.15 并受 screening cap 限制，不满足 Required Assessment。interpretation_level、diagnostic_valid、validity_failures 保留差别；measured 不代表诊断充分。每条贡献保存实际 rule snapshot 与 SHA-256。

### 8.5 Prior-guided Evidence Update 与校准

新版按独立 Assessment group 重算 Evidence Score，再加入先验：

```text
E_h = sum(group_contribution[h, g])
P_h_cal = PriorCalibrator(七类 DSMIL 原始概率)
S_h = log(P_h_cal + epsilon) + beta * E_h
Confidence = ConfidenceCalibrator(S_1, ..., S_7)
```

每个 group 每个候选只贡献一次；修正自然撤销旧贡献，不因重复 ROI、clue 或 patch 累分。新版不叠加旧 S0 偏置。先验温度校准使用稳定的 log-probability 输入；融合排序的 softmax 仅是排序值，不能直接称为 Diagnostic Confidence。`HypothesisState` 分开保存原始 prior、calibrated_prior、E、fusion_score、ranking_score 和 nullable diagnostic_confidence。

两个校准器均在七类空间工作，不能将 Top-3 重新归一化为置信度；固定活动候选仍为初始 Top-3。若七类全局最高候选已在活动范围之外，记录范围未决，不对较低的活动候选宣布满足阈值。先验校准可用但融合校准缺失时仍可融合排序，诊断置信度保持 unavailable；先验校准也不可用时保留明确标记的取证排序 fallback，不满足 Condition 1。

当前实现加载经过审核的 temperature-scaling 资产，不在当前病例上拟合。温度缩放的算法依据见 [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)；方法来源不表示本项目已经得到临床校准。部署资产必须包含：

| 资产合同 | 必需记录 / 检查 |
| --- | --- |
| schema / domain | `agentflow_temperature_calibration_v1`、`temperature_scaling`、七个稳定假设 ID、`target=morphology_7class`、正有限 temperature |
| prior 资产 | `stage=prior_7class`；input_binding 绑定实际 DSMIL model_version、checkpoint_sha256 与 epsilon |
| 融合后资产 | `stage=fused_7class`；绑定 Stage 5 evidence policy SHA、prior 资产字节 SHA、beta、epsilon、acquisition_policy_id 与 decision_policy_version |
| 拟合与验证 | fit / validation 各有数据集 SHA、split_id、样本量；按病例隔离，验证指标有限；融合验证的 scope 必须为 `hypothesis_loop_decisions` |
| 审核与身份 | calibration_id、version；review.status=validated、真实 reviewed_by / reviewed_at；运行时记录资产 SHA 与验证元数据 |

`acquisition_policy_id` 应版本化实际取证策略及适用工具链；校准集需覆盖该流程中实际发生的停止判断，不能只验证初始分类器。生产两份资产目前均未提供；测试中的温度、审核者、数据 hash 均为明确的 synthetic fixture，不能用作生产资产。资产缺失、模型/策略绑定不符或验证不合格均记录 unavailable，置信度为 null，禁止回退成旧分数或固定数值。

### 8.6 Two-condition Stopping Rule 与证据队列

只有两个诊断循环停止条件：

1. **Diagnostic Confidence**：当前 Top-1 的有效七类校准置信度达到 `confidence_threshold`。
2. **No More Evidence Required**：没有尚值得执行的高价值取证任务，也没有关键未决问题；规划、历史任务、ROI 新增观察价值和实际工具能力已被评估。

| Condition 1 | Condition 2 | Runtime 结果 |
| --- | --- | --- |
| 满足 | 满足 | `sufficient_evidence_stop` → Chief，保存七类形态诊断结论 |
| 任意 | 有高价值可执行任务 | 继续匹配的取证动作，受既有预算约束 |
| 不满足 / unavailable | 满足 | `unresolved_stop` → uncertain，不再执行低价值动作凑数 |
| 任意 | unknown / 关键阻塞 / 无法执行有价值任务 | 不宣布充分；可执行动作继续，否则保存具体 unresolved / failure / budget 出口 |

Required Assessments、完成/缺失/不满足的覆盖信息继续保存于各 Hypothesis 和 `coverage_diagnostics`，用于解释取证缺口，不再作为新版额外 checklist、Evidence Score 必须为正或 margin 必须过线的硬门槛。旧 `assessment_readiness_v1` 的既有就绪规则仅用于显式兼容；版本不能静默切换。

现有 Stage 3 selector 可另外实现：

```python
selector.evaluate_evidence_queue(
    stage2_result,
    agent_state=state, snapshot=snapshot, roi_candidates=candidates,
    reviewer_availability=availability, queue_context=source_fingerprints,
    value_policy_id=acquisition_policy_id,
)  # -> EvidenceQueueSnapshot / 对应 dict
```

这是 Runtime 调用的本地取证价值接口，不向 Stage 2 LLM 发送分数。provider 必须按实际候选池、历史观察和工具能力给出判断，不能以“没有 selector / 模型失败”推断没有取证价值。当前 CLI 尚未装配生产 selector / evaluator；缺接口或价值策略未绑定时 Condition 2 为 unknown。

队列绑定 case、Ledger snapshot、当前领先候选与排序 fingerprint、Planning invocation、完整 ROI 索引 / 能力摘要 hash，以及观察 / mandatory 上下文 hash。每个当前 clue 要有任务或明确的低价值排除记录；未完成的历史任务和实际待审核观察不能随新计划消失。task 保存 task_id、原始 clue / action 引用、status、actionable、critical、expected_value、value_rationale、roi_ids；还保存 critical_questions、evaluator_version / 理由及规划/ROI/能力/完整性标志。

`expected_value` 为版本化策略给出的取证价值，不是诊断概率，当前门槛为 0.5。低价值非关键任务可不执行；高价值任务失败、工具不可用或重要观察待审核仍为阻塞。completed 必须能关联实际 accepted observation；not_required 不得藏掉高价值/关键任务。原文中的 clue、P1–P3 不改写，执行动作必须匹配有价值或关键的队列任务。

实际冲突、明确范围问题与启用的独立 dysplasia 未决归入 Condition 2 的关键问题。新增证据、审核状态、Top-1、候选池或工具能力改变后，旧队列不能证明无需取证。Stage 2 只接收实际观察产生的规划问题，不接收融合、校准、取证价值或下游规则分数。

<a id="dysplasia"></a>

**2026-12-23 实现更新：** Direct 模式取消独立 Dysplasia 注册、执行及强制决策影响；HGD 是普通动态形态目标。旧任务模块和旧状态 dataclass 的可空兼容字段仍保留，不能解释为新模式已做了 screening。Direct Chief 不输出虚假独立 dysplasia decision。

## 9. 独立 Dysplasia 任务

当前 Unified 默认执行单目标 presence 协议 `standard_colorectal_dysplasia_presence_v1` / `dysplasia_presence_screening`，下述四目标分级合同仅描述显式 legacy 模式。新模式保持 20×+10× 图像要求，但只更新 `dysplasia_presence`、`reviewed_roi_ids` 和局部 scope；`grade=null`、`grade_status=not_assessed`、`extent_status=not_quantified`。Readiness 按 profile 判断完整性，不要求补齐旧 grade/high-grade/reactive 目标；uncertain/not_evaluable 不满足充分性。

2026-11-18 更新：默认 Unified 不再依赖独立任务注册开关；Runtime 在唯一 Stage 2 后消费 root handoff，使用同一批次预算 `morphology_max_actions`，最多一次固定 screening 调用并明确保留剩余 subtype action 容量。来源 `/dysplasia_assessment` 写入 task、Stage 3 provenance 和 handoff 结果。旧 `dysplasia_max_actions` 仅控制独立 Pipeline B。

**本节描述兼容的独立 Pipeline B 合同。默认配置 `enabled=false`，使用 Stage 2 统一 Dysplasia handoff，Direct 单次执行；不注册本节的独立 Mandatory Task。** 显式 debug 关闭时不能宣称完成评估。本节沿用项目既有 Dysplasia Interpretation 软件合同，不新增或审定医学标准。

### 注册、执行与状态

Runtime 在 Stage 1/2 前按 case_id + task_type 幂等注册，不受 Top-3、D 后缀、形态 ready 或 LLM required 控制。保留至少一次 VLM 预算，首次筛查优先于普通 P1–P3。当前每次启动最多尝试两个不同 ROI，历史 mandatory 与普通动作均占总预算，恢复不重置。

Stage 3 独立几何选区使用真实黏膜 ROI、20x 主图、同片 10x parent context；Stage 4 mandatory_dysplasia_screening 观察 dysplastic epithelium、low-grade、high-grade focus、reactive/regenerative change。来源为 system_mandatory_screening，不伪造 LLM clue 或查询。

| 对象 / 状态 | 合同 |
| --- | --- |
| MandatoryAssessmentTask | 系统任务、预算、事件、稳定身份，LLM 不覆盖 |
| supplemental_observation_suggestions | Stage 2 Task Intent 的 `proposed/pending` 补充建议，挂在已有 task，不创建任务、不替代审核 |
| Stage 2 dysplasia_assessment | 独立 Pipeline B：兼容元数据，可省略；默认 unified：必须生成唯一根 handoff，required=true 且固定 standard profile，不能省略 |
| workflow_status | registered / scheduled / running / completed / blocked / failed，合法转换追加事件 |
| assessment_status | unassessed / pending_review / resolved / indeterminate / not_evaluable / conflicting |
| DysplasiaObservation | 实际图像、质量、范围、审核 |
| SubtypeDysplasiaInterpretation | Stage 5 对已审核观察的候选条件解释 |

retrieved 不表示观察完成，workflow completed 也不表示诊断 resolved。Planning 失败、无 ROI、模型不可用、存储或预算失败都保留执行/阻塞事实，不冒充阴性。

### 既有亚型解释维度

| 候选 | 项目既有条件解释要求 |
| --- | --- |
| SSL | 额外 dysplastic component，未识别与未评估分开 |
| HP | 真正 neoplastic dysplasia 为需复核分类/范围的非预期发现 |
| TSA | 固有 dysplastic morphology 与叠加高级别成分分开 |
| Unclassified serrated adenoma | 分类所需 dysplasia 与锯齿结构须有证据，不作一般未决标签 |
| TA / TVA | 固有腺瘤性上皮、适用级别、结构亚型分开 |
| Inflammatory | reactive/regenerative change 与真正 neoplastic dysplasia 分开 |

不从候选名称补观察，不将“未识别高级别”写成“无 dysplasia”。局部未见仅限已审核组织。历史术语依据保留于归档原说明，本次未重新审定医学来源。

解释字段包括 hypothesis_id/requirement、neoplastic_dysplasia、reactive_regenerative_changes、dysplasia_role、grade、grading_applicability、superimposed_high_grade、classification_requirement_status、context_consistency、evidence_ids、limitations，以及 reviewed tissue 的 scope / ROI 身份 / 未量化范围。候选改变复用有效观察并读取对应条件解释，不改旧观察，不把其转为亚型支持/反对分数。

### 审核与标签投影

Pipeline A 的普通 subtype Reviewer 观察在 Stage 4 合同/Schema 校验通过后直接以 `accepted` 写入 `subtype_evidence` 和普通 Evidence Ledger，不创建 pending 审核模块。Pipeline B 的独立 Dysplasia 观察在 Stage 4 合同/Schema 校验通过后直接 accepted；两者不能混用。Dysplasia 观察仍保存原文、请求身份和 SHA-256：

```python
from adenoma_agent.agentflow import DysplasiaAssessmentStore

store = DysplasiaAssessmentStore(case_id="case_001", output_dir="artifacts/example_run")
store.review(
    observation_id=reviewed_observation_id,
    decision="accepted",  # 或 rejected，仅在实际审阅后提交
    reviewed_by=adjudicator_id,
    expected_sha256=reviewed_observation_sha256,
)
```

Pipeline A 的 accepted 观察直接由 Stage 5 聚合；Pipeline B 的 accepted 观察直接以 `dysplasia_evidence` 入账并更新条件解释，且不会进入 subtype Assessment / Evidence Effect。已终审的 Dysplasia accepted/rejected 不能原位反转，需要新的 adjudication observation。Dysplasia 未审核、不可评估、冲突、未执行均显式未决；自定义 Chief 也经过任务检查。

旧 11 类标签要求 verified、版本化、有实际审定者的 DysplasiaLabelProjection，按 hypothesis、neoplastic dysplasia、grade 精确匹配。重复/未知规则、未决状态、缺审定信息拒绝。D 后缀、旧 high_grade_or_definite_dysplasia、参考库 hard-negative 标志不能自动作投影。当前 null 或无匹配保持 unavailable，不创造训练类别。

<a id="termination-chief"></a>
## 10. 停止策略与 Chief

2026-11-18 更新：Direct 动作历史可保留当时的 continue，但最终 state/manifest 必须停止；未满足诊断条件时用已有 `unresolved_stop`、reason=`single_pass_completed`，不把一次执行完成宣称为证据充分。manifest 分别给出 execution、research prediction、validated decision、explanation、Dysplasia 状态。

默认 Direct 仅执行一次 planning/action batch/update，结束后保留 validated decision 门槛与不确定性，不因未达到门槛重新规划。以下循环停止策略适用于显式 iterative 模式：termination.py 统一显式结果，下一轮 Planning 前检查。无新证据/任务进展、无可用动作时停止，避免反复生成同义 clue。decision 与 reason 必须保存。

| 决策 / 原因 | 行为 |
| --- | --- |
| continue | 有真实缺口和可执行动作，再进 Stage 2 |
| sufficient_evidence_stop | 达当前充分性，Chief 继续检查 |
| budget_stop | 预算耗尽，保留未决和已用预算 |
| unresolved_stop | 无 selector、重复 pending、覆盖/质量/候选不足、无进展 |
| failure_stop | 重试耗尽、调用/存储失败；启用的 mandatory 仍要有执行/阻塞记录 |
| assessment_policy_unconfigured | 旧 readiness 的配置缺失出口；新版作为覆盖信息，需要时由队列记录为关键问题 |

新版 `RuntimeTerminationPolicy` 和 Chief 都重新核对同一双条件，不以 plan_status 或单独保存的 ready 布尔值放行。停止不等于旧十一类标签已可输出：`morphology_result` 保存七类诊断的 final / uncertain、真实校准置信度、calibration 和 stopping_rule；overall `final_label` 仍要求独立级别 / 已审核的标签投影。七类已完成但级别或投影不可用时，七类结果保留 final，外层仍为 uncertain，并明确缺什么。

Chief 现在同时输出 `morphology_decision`、`dysplasia_decision` 和 `overall_case_status`。在分离预算配置下，Pipeline A 的 morphology decision 可在 Pipeline B failed/indeterminate 时保持 `final`；`overall_case_status` 仍按 Dysplasia 解释状态判断，11-class/legacy label projection 继续要求合法的 Dysplasia interpretation。关闭 Pipeline B 时 Dysplasia decision 为 `disabled`，不阻断独立 morphology benchmark；这不代表可补造 Dysplasia grade 或 dataset label。

七类置信度不宣称十一类标签准确率，不能因为外层 uncertain 就将其裁成 0.49；校准不可用为 null。自定义 Chief 同样经过双条件及 mandatory / 标签合同检查。旧 checklist Chief 只用于旧决策版本，不生成管理建议。

当前 Top-1 支持/反证的实际观察覆盖及排序改变后的重新解释，属于 F 完整闭环待办；Stage 2 要求双向规划不等于检索覆盖已经实现。反证检查完成不要求必须发现反证，无命中/局部未见不等于充分阴性。

<a id="persistence"></a>

**2026-12-23 实现更新：** DSMIL result schema v3 / global mapping fingerprint 已变化；旧七类 seed/state 不可直接恢复到新流程。历史 run 保留。当前仍保留 morphology 等旧字段命名和空兼容字段，应由 workflow_mode 判断语义，不能按字段名假设为七类。

## 11. 持久化、审核与恢复

背景/缓存边界：观察的generation/policy fingerprint和缓存键包含site/task、配置/元数据来源、visible_fields、prompt版本与有效文本、模型/processor/runner等身份；不同背景或v1/v2 prompt不能命中旧无背景描述。相同背景/来源与实际生成条件的成功复用仍允许。每任务 observation_context.json 保存解析成功或冲突；恢复时新增/改变已保存的site/task/source会明确要求新目录，模型/背景/prompt/schema变化也受原contract stamp隔离。历史产物不迁移或改写。classifier缓存另绑定上下文及v1/v2分类prompt/schema策略；描述原文、分类、Chief引用仍同一来源链，不增加权重。

新独立模式分别保存 `independent_observations/<task>/<invocation>/sample_*/` 的原始视觉输出/单图多模态审计与descriptions.json，`stage5/independent_assessments/<task>/<invocation>/classification/` 的分类输入/逐次输出/覆盖校验，`target_assessment/` 的Chief输入/原文/绑定评估和consumption.json，最终融合仍独立于上述产物。版本/模式/prompt/schema/runner/模型/预处理/generation和分类/Chief端点预算纳入fingerprint；复用键绑定图像及这些条件，禁止跨合同静默续跑。history、result、manifest、trace分别统计选中patch、图像观察、分类、Chief、融合及复用次数和覆盖；五个单图样本仍是一个检索任务，不是五个独立似然。

中性模式新增 `neutral_descriptions/<task>/<invocation>/`（patch_group、generation_request、完整 model_output、multimodal_audit、description/source_filter 或 failure），`stage5/target_assessments/<task>/<description>/`（正式输入、逐次 Chief 原文/解析/校验、绑定 assessment），`stage5/neutral_consumption/`（接受/失败/采用记录）；最终 `stage5_probability_fusion/` 独立保存。Chief 失败不删除已保存描述，融合失败不删除目标评估，各失败阶段不转成阴性。恢复 fingerprint 包括模式、实现/schema/prompt/runner、模型/version、图组策略、图数/context能力设置、校验策略及 Chief/model/endpoint/token 和融合补充 prompt；旧模式/旧结果不迁移或用新规则静默解释。

```text
<run>/
  run_manifest.json
  dsmil/                         # 预测、种子、初始化与 provenance
  planning/                      # invocation / round / attempt 原文与校验
  retrieval/                     # 候选池、编译、工具、采样 trace
  roi/                           # 几何、裁图、上下文
  reviewers/raw/<request_id>/<invocation_id>/attempt_nn/
  ledger/                        # append-only 证据与 snapshot
  state/                         # 完整状态
  trace/                         # 阶段、任务与状态事件
  assessments/dysplasia/          # 启用时任务、尝试、审核、解释
  assessments/evidence_groups/state_<version>/
    evidence_groups.json         # 每候选 subtype_evidence / dysplasia_evidence，分组解释与审核引用
    normalization.json
    assessment_results.json
    contributions.json
    confidence.json              # 新版七类先验、融合、校准与资产元数据
    evidence_queue.json          # 新版取证任务价值、来源与覆盖
    readiness.json               # 双条件结果 / 旧版就绪合同
  chief/                         # decision 与 trace
```

Planning 每次尝试保存 request、response.body、model_output.txt、metadata、成功时 parsed_plan.json、只读 validation.json。适配映射可另存 retrieval_view.json，不改源计划。保存实际 prompt/messages hash、模型、参数、时间、完成原因及已有 token 用量，未知保持未知。

普通 Reviewer 按 request + invocation + attempt 区分，重复 request 不覆盖；mandatory 用独立 DYS_..._ATTEMPT_... 目录。returned_observation.json 是对象副本，不冒充原文。独立任务快照为 assessments/dysplasia/latest.json，事件为 transitions.jsonl；派生评估不可覆盖。

CONCH 继续为每个已执行 action 保存 `retrieval/conch_ratio/<action_id>.json`，其中 `model_invoked` 区分新推理和复用，trace 的复用事件为 `reuse_conch_compositional_ratio`。恢复时从 Ledger 和当前 active_evidence_ids 重建可复用测量，不依赖进程内缓存；pending/rejected 或已 superseded 的测量不参与复用。旧 ratio 产物缺少输入指纹时保持原样，不能仅凭相同 counts 或 patch ID 推断输入相同，将按新合同重新调用。

普通 subtype 观察保存模型输出 hash、Stage 4 contract validator 和原始请求身份；重放保留 accepted 记录，重复提交不增加同一 action 的证据。Pipeline B Dysplasia 保存 Stage 4 contract validator、真实 observation ID、hash 和请求身份；历史 review API 仅保留兼容，不是当前 Runtime 的完成条件。

| 版本字段 | 当前含义 |
| --- | --- |
| AgentState.schema_version | Runtime 为 agent_state_v3；兼容初始化可返回 v2，不能仅据此推断计分 |
| evidence_processing_version | 新 LLM 为 assessment_v1；旧计分为 legacy_feature_v1 |
| AgentState.decision_policy_version | 新 LLM 为 two_condition_v1；旧快照默认 assessment_readiness_v1，需显式兼容配置 |
| run_manifest.stage_runtime_version | agentflow_stages_v3_two_conditions；旧迁移为 stages_v2_assessments / stages_v1 |
| decision_policy_sha256 | 独立绑定置信度阈值、β/ε、价值门槛、取证策略 ID 和两份校准资产；与 evidence policy hash 分开，避免校准资产互相循环绑定 |
| stage5_policy_sha256 | 证据/分类策略 fingerprint，包含 subtype/dysplasia 隔离策略，禁止静默改历史解释 |
| run_manifest.evidence_group_policy | `subtype_dysplasia_separation_v1`；每候选双组投影，dysplasia 不参与排名 |

恢复同时检查支持版本、planning mode、证据处理/决策版本、两种策略 hash、病例/种子/manifest 来源及审核语义。更换校准资产、β/ε、阈值、取证价值策略或证据分组策略必须使用新输出目录，不重解释旧运行；恢复沿用旧预算。历史 feature-only legacy fixture 没有 profile/group 标记时保留冻结行为，新模型观察总有用途标签；不能据此绕过新 LLM 的分组。能识别早期 stages_v1 不代表允许旧 LLM feature scoring 或无审核记录，仍须迁移或新输出目录。

新审核证据/修正可重新打开停止状态，历史停止和预算保留。预算按普通 review history 与 mandatory attempts 重建，降低上限不清零已用数量。state/manifest Ledger snapshot 一致；存储失败停止后续，不补阴性或原文。

<a id="operations"></a>
## 12. 配置与运行入口

新显式配置：`stage4_observation.prompt: projects/agentflow/prompts/independent_patch_observer_v2.md`，observation_context包含specimen_site、downstream_task和source.kind=explicit_configuration/source.reference=当前YAML#配置节。API和CLI可提供已知 specimen_site、downstream_task、observation_metadata_source（CLI对应三个同名连字符选项）；与配置矛盾不覆盖。实验入口 `scripts/compare_agentflow_observation_context.py NEW_OUTPUT --gpu GPU`，只读取C05补跑同5张10×图，不重检索或裁图，交错A/B/C执行15次新单图生成，历史描述不替代任何样本。常驻模型、单图/独立上下文、图像预处理及do_sample=false/max_new_tokens=1200保持；实验统一设置seed20261209并记录deterministic_algorithms实际状态，不承诺位级复现。

当前三份YAML采用 independent_patch_classified_chief_v1、scalar Planner prompt/contract、仓库 single runner，max_images_per_sample=1（配置其他数值直接拒绝）、description_max_new_tokens=1200；fragment_classification使用独立DeepSeek JSON调用、thinking disabled、max_new_tokens=8000、timeout180s，最多2次格式/来源/调用重试，无warning重试。主任务仍最多5图、一次有限规划；所有图完整送给后续步骤，120000字符上下文门槛超限时明确失败，不静默截断。三份默认最终输出均为stage5_probability_fusion_v1，支持无证据代码回退。CLI显式保留旧模式选项；真实20图后半段验证入口 scripts/retest_agentflow_independent.py，只读审计 scripts/audit_agentflow_independent.py。

此前联合配置（现须显式选择）的 `stage4_observation.mode` 为 `neutral_patch_group_chief_v1`，`retrieval_patch_count=5`、`max_total_images=10`、`context_capability_verified=false`、`description_max_new_tokens=3000`；仓库 runner 为 `scripts/agentflow_patho_group_runner.py`。旧 `text_structuring` 配置保留供显式 narrative 兼容，新模式不实例化或调用它。CLI 增加 `--stage4-observation-mode` 与 `--retrieval-patch-count`；配置缺少 mode 时仍使用 legacy，切旧模式须使用相应旧 runner。新模式需要 Direct Stage 5；三份配置原有 explanation / probability_fusion 选择不变。真实联通复验入口 `scripts/retest_agentflow_neutral_group.py` 明示保存排名/概率复用，不冒充重新执行 DSMIL/CONCH；`--local-only` 禁止外发，`--reuse-descriptions` 只复用完整匹配图组。只读审计入口 `scripts/audit_agentflow_neutral_group.py`。

Stage 5 默认自动合同接受：`stage5.review_policy.mode=automated`、`require_human_review=false`；`stage5.evidence_update.recompute_from_active_ledger=true`；`stage5.chief.evidence_assessment_enabled=true`、`explanation_enabled=true`、`explanation_only_after_code_decision=true`。旧 `evidence_review`、`stage5_chief` / `stage5_deepseek` 字段继续读取，嵌套 Stage 5 配置优先；CLI 与 Runtime factory 共用配置解析。

根目录为 /data1/yuexin/Adenoma。现有 Python 为 /data1/yuexin/.conda/envs/patho-r1/bin/python，系统 python3 较旧，运行优先用项目环境。

主要资产：configs/agentflow/runtime_v2.yaml、DSMIL class-map/fold、reviewer_registry_v1.json、knowledge_base_v1.json、两份 prompt；schema 位于 docs/model/contracts/schemas/。API key 只作 backend 依赖，内容不写文档或日志。

新版决策配置为 `diagnostic_decision`，不使用 legacy 的 prior_weight / reviewer_evidence_weight 进行线性混合：

```yaml
diagnostic_decision:
  version: two_condition_v1
  confidence_threshold: 0.85
  beta: 1.0
  epsilon: 1.0e-8
  minimum_task_value: 0.5
  acquisition_policy_id: null
  prior_calibration_artifact: null
  confidence_calibration_artifact: null
```

两份资产路径按仓库根目录解析。需先取得符合 8.5 合同的真实验证/审核资产及生产取证价值实现再启用置信度停止；本次没有生成或训练临床校准器。显式旧回放可选 `version: assessment_readiness_v1`，需与保存的决策版本一致。

```bash
cd /data1/yuexin/Adenoma
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_agentflow_v2.py --help
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_differential_planning.py --help
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_hypothesis_initialization.py --help
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/verify_dsmil_pretrained.py --help
```

Stage 2 可不依赖 WSI 独立运行，以下路径为占位示例：

```bash
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_differential_planning.py \
  --input-json /path/to/planning_input.json \
  --case-id case_001 \
  --output-dir projects/agentflow/artifacts/stage2_example \
  --backend deepseek_api \
  --model deepseek-flash
```

明确选择本地接口时用 --backend http --endpoint http://127.0.0.1:8100/planning，不能只改 endpoint 而保留 API backend。v2 CLI 对应参数为 --planning-backend / --planning-endpoint / --planning-model。

完整病例需 --case-id、--five-x-manifest 或 --mucosa-output-dir、完整 DSMIL 输入、实际 WSI/物理元数据、--output-dir。Reviewer、selector、CONCH handlers、策略按任务装配；当前默认 CLI 无普通 selector，入口存在不代表生产闭环已接通。

其余入口：scripts/run_agentflow_ci.py（严格门禁）、run_agentflow_real_smoke.py（真实 smoke）、run_agentflow_v1.py（legacy）。项目下同名脚本为链接。改文档/代码不自动重启模型服务。

默认配置现已切换为 Unified + Direct；`runtime_v2_unified_dysplasia.yaml` 保留为模式快照。两者均使用统一 prompt、动态 clue、model-only research acceptance 和 Stage 5 Chief。独立筛查关闭不表示关闭 Dysplasia 评估。

### 常驻 AgentFlow 服务

新增 `scripts/agentflow_service.py`（或 `agentflow-service` console script）提供轻量控制面。服务不复制阶段逻辑，也不在每个请求中启动 Python 子进程；它按请求创建病例级 Runtime，使用现有 `runtime_v2.yaml`、Planner、Reviewer、CONCH 和持久化合同。默认监听 `127.0.0.1:8600`，服务进程可用多个 worker 接收任务，但单个病例仍由 Runtime 自己按预算串行推进。

```bash
cd /data1/yuexin/Adenoma
/data1/yuexin/.conda/envs/patho-r1/bin/pip install -e '.[service]'
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/agentflow_service.py \
  --config configs/agentflow/runtime_v2.yaml \
  --output-root run/agentflow_service \
  --host 127.0.0.1 --port 8600
```

`GET /healthz` 和 `GET /v1/capabilities` 用于探活；`POST /v1/planning` 保持 `planning_raw_v1`，不会替模型输出做 JSON 修复或 fallback；`POST /v1/runs` 返回 `run_id` 后立即入队，使用 `GET /v1/runs/{run_id}` 查询状态和结果。运行请求的路径必须是服务进程可见的本地路径，并且二选一提供 `five_x_manifest` 或 `mucosa_output_dir`。完整病例仍需要真实 WSI/Reviewer 以及已装配的 Stage 3 selector；服务不会把 selector 缺失伪装成成功。

最小任务请求示例：

```bash
curl -X POST http://127.0.0.1:8600/v1/runs \
  -H 'content-type: application/json' \
  -d '{
    "case_id": "case_001",
    "five_x_manifest": "/data/cases/case_001/five_x_patch_manifest.jsonl",
    "dsmil_predictions_jsonl": "/data/cases/case_001/dsmil.jsonl",
    "uni_feature_cache": "/data/cases/case_001/uni_cache",
    "wsi": "/data/cases/case_001/slide.svs",
    "reviewer_backend": "http",
    "reviewer_endpoint": "http://127.0.0.1:8500/predict"
  }'
```

当前 Runtime 的 CONCH all-patch client 由 `assessment_backends.conch_zero_shot_all_patches` 装配；可用 `--conch-endpoint`、`--conch-timeout-seconds`、`--conch-batch-size` 和 `--conch-source-magnification` 覆盖配置。默认服务为 `http://127.0.0.1:8200/predict`，需由外部 `scripts/conch_roi_server.py` 启动。客户端不可用或返回非法批次时，ratio 任务保存明确失败，不回退为单 ROI 观察。

### GPU 实验启动、检查与清理

以下是当前工作区实际使用的 GPU 启动顺序。命令从 `/data1/yuexin/Adenoma` 执行；不要把 API key 写进 shell 历史、运行日志或 README。GPU 编号是宿主机的物理编号，`CUDA_VISIBLE_DEVICES=1` 后服务内部的 `cuda:0` 指向物理 GPU 1，不能再把参数改成 `cuda:1`。

先确认环境、GPU 和端口。若 GPU 或端口已被其他任务占用，换用明确空闲的 GPU/端口，并同步修改实验脚本；不要按端口或关键字批量杀掉别人的进程。

```bash
cd /data1/yuexin/Adenoma
PYTHON=/data1/yuexin/.conda/envs/patho-r1/bin/python
export PYTHONPATH=/data1/yuexin/Adenoma/src
export LD_LIBRARY_PATH=/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/cusparse/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

nvidia-smi --query-gpu=index,name,memory.free,memory.used --format=csv
ss -ltn '( sport = :18000 or sport = :18200 or sport = :8600 )'
```

CONCH all-patch 服务使用物理 GPU 1，Qwen/PathReasoner Reviewer 服务使用物理 GPU 2。两项服务可以由每个实验目录保存的 `launch_services.py` 启动；下面是等价的单独启动命令，适合先做服务级检查：

```bash
# 物理 GPU 1；服务内部设备名为 cuda:0
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PYTHONPATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  "$PYTHON" scripts/conch_roi_server.py \
  --host 127.0.0.1 --port 18200 --device cuda:0 \
  --model-path /data1/yuexin/Adenoma/models/CONCH/pytorch_model.bin \
  > /tmp/agentflow_conch_18200.log 2>&1 &

# 物理 GPU 2；adapter 验证报告必须写入本次新 run 目录
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PYTHONPATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  "$PYTHON" scripts/model_server.py \
  --host 127.0.0.1 --port 18000 \
  --model-id /data1/yuexin/Adenoma/models/Qwen2.5-VL-7B-Instruct \
  --adapter-path /data1/yuexin/Adenoma/models/PathReasoner-R1 \
  --vision-encoder-id built_in_from_checkpoint \
  --projector-type checkpoint_native \
  --adapter-validation-report /path/to/new-run/adapter_serving_validation.json \
  > /tmp/agentflow_reviewer_18000.log 2>&1 &
```

服务就绪后必须先检查 HTTP 探活，再检查适配器报告；`/docs` 返回 200 只表示 HTTP 服务已启动，不表示 LoRA 正确加载。

```bash
curl -sf http://127.0.0.1:18200/docs >/dev/null
curl -sf http://127.0.0.1:18000/docs >/dev/null
"$PYTHON" - <<'PY'
import json
from pathlib import Path
p = Path('/path/to/new-run/adapter_serving_validation.json')
a = json.loads(p.read_text())['adapter_validation']
assert a['status'] == 'verified'
assert a['verified_tensors'] == a['expected_tensors'] == 392
assert not a['missing_keys'] and not a['unexpected_keys'] and not a['mismatched_values']
print('adapter verified:', a['verified_tensors'], 'tensors;', a['enabled_layers'], 'layers')
PY
```

真实病例实验应使用独立、空的新输出目录，不覆盖历史 run。可复制最近一次真实统一流程的两个脚本，再修改脚本顶部的 `OUT`、病例、WSI、Mucosa bundle、输入快照和配置路径：

```bash
NEW_RUN=run/real_<case>_<date>_gpu
mkdir -p "$NEW_RUN"
cp run/real_141750_650611001_20261115_unified_verified_v2/launch_services.py "$NEW_RUN/launch_services.py"
cp run/real_141750_650611001_20261115_unified_verified_v2/run_experiment.py "$NEW_RUN/run_experiment.py"
# 编辑两个脚本中的 OUT、CASE、WSI、MUCOSA 和 input_snapshot；确认新目录未有旧 state/manifest
"$PYTHON" "$NEW_RUN/launch_services.py"
```

该 supervisor 会在启动前检查 18000/18200，保存 `gpu_before.csv`、服务日志和 `supervisor_status.json`，等待两个 `/docs` 就绪，确认 Reviewer adapter `392/392` 后才运行实验；实验退出后只向自己创建的进程组发送 TERM，超时才发送 KILL，并保存服务退出码。常驻控制面 `scripts/agentflow_service.py` 的 8600 端口是另一种异步入口，不会自动启动 18000/18200 两个模型服务。

默认 Unified + Direct；统一 Dysplasia 实验应在新 run 的 `input_snapshot` 中固定 `configs/agentflow/runtime_v2_unified_dysplasia.yaml` 和 `projects/agentflow/prompts/differential_diagnosis_planner_unified.md`；该配置为 `workflow_mode: unified_stage1_5_dysplasia`，不再同时注册独立 Pipeline B。若只修改了 Stage 5，使用只读复用 Stage 1–4 的 replay 目录，不能重新调用前四阶段或把 replay 结果当成新的端到端 GPU 实验。

实验结束后先读取该 run 的 `summary.json`、`run_manifest.json`、`supervisor_status.json` 和 `adapter_serving_validation.json`，再确认服务确实退出。手动启动服务时只停止自己记录的 PID/进程组；由 supervisor 启动的服务不需要额外清理。GPU 释放可用以下命令确认：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv
```

若服务启动失败，优先查看新 run 的 `conch_server.log`、`reviewer_server.log`、`experiment.log` 及 `supervisor_status.json`。`missing adapter keys`、`unexpected LoRA keys` 或任一 tensor mismatch 都必须使实验停止，不能把基础 Qwen 的回答记录为已验证的 PathReasoner 观察；端口探活失败也不能回退到单 ROI Reviewer 或伪造 ratio 结果。

[工作区总览](../../WORKSPACE.md) 与 [全仓历史时间线](../../docs/work_timeline_20261105.md) 不替代本文件的 AgentFlow 当前状态。

<a id="validation"></a>

**2026-12-23 当前验收：** 完整 tests/agentflow 已668 passed、0 failed、0 skipped，另47 subtests通过；原72项失败已逐项修复或迁移。正式Direct Planner→实际图像裁取→双图MCQ→独立目标评估→11类分数融合离线链通过，审计与逐项处置表见文末最新变更记录。模型响应为离线脚本，未验证真实病理准确率。

## 13. 验证记录与验收边界

### 2026-12-24 固定 test 中的 11 类均衡 22 例试验方案

**本轮执行（2026-12-24 已启动）。** 用户授权按 2＋20 执行上述正式流程，首批为 `3b659328-288e-4acb-bb43-f5a286aec0d0`、`827fec46-549f-4bb6-b122-c73d82910d62`；同版本首批计入 22。独立入口 `scripts/run_agentflow_balanced22.py`，输出 `run/agentflow_balanced22_20261224_v1/`，冻结无 GT 输入、当前正式配置、源码和 prompt；每例前核对冻结源文件哈希。Stage 0 使用现有 20× UNI 在 CPU 生成 Mucosa，复制既有去重 JSON/mask，不重做去重模型选择；Stage 1 直接恢复清单中的 v3 DSMIL 结果。复用 GPU2/18210 CONCH 与 GPU4/18211 PathReasoner，启动健康响应及模型身份落盘。当前执行与网页状态以输出目录为准，启动不代表完成或效果通过。

新增独立只读入口 `scripts/report_agentflow_balanced22.py`，生成 `index.html` 与 `web/cases/*.html`；推理产物逐例封存后才允许 `--evaluate` 打开评估 GT，全部 22 例未封存时拒绝评分。页面显示十一类概率、完整计划/选项、双图映射与回答、Global 测量、目标 Chief、最终融合和请求链接。未增加运行规划/视觉判断校验器或选项换序对照。首批实际输入、技术失败与证据传递仍待验收；完整运行、封存对照和浏览器验收尚未完成。

**入口修正及版本隔离。** v1 首例在 Mucosa 完成后、诊断模型调用前，因将 DSMIL 序列化兼容字段 `hypothesis_seeds` 传入 dataclass 构造函数失败；记录与产物保留，不计为正式预测。入口改为把原字典交给正式 Stage 1 已有的 mapping 接口，22 份输入均通过正式 predict 校验及 initialize；首例 WSI 的正式 runtime 装配通过。重启目录为 `run/agentflow_balanced22_20261224_v2/`，单独冻结新入口版本。仅首例 Mucosa 通过只读链接复用 v1 已完成结果、核对既有去重缓存哈希；其余仍按同一 UNI 流程准备。v1 不与 v2 拼接结果。

**真实首例暴露的融合技术失败及 v3 重启。** v2 首例真实 Stage 2 生成 1 Global＋2 Partial，实际双图各 256²、10 次 MCQ 均返回 single_match，两次目标 Chief 为 Thinking High 且返回 eligible support。最终 Chief 请求包含未经压缩的 `aggregates.components.predictions` 与 `aggregates.metadata.composition.predictions`，重复带入逐 patch 图像来源/模型记录；实际 prompt_tokens=790634，响应 completion_tokens=6000、finish_reason=length，JSON 截断，最终按原规则 MIL fallback（TVAD）。这不是成功融合或正确保持的效果验证。v2 因此停止扩展；第二例仅完成 Mucosa，未开始诊断模型。原始产物及停止说明保留，均不拼入正式 22。

修复 `stage5_evidence/probability_fusion.py` 的最终输入投影：Global aggregate 的两处 composition 采用与 evidence measurement 一致的摘要，保留计数、各分母、覆盖/QC、失败、全部 source_patch_ids 与来源链；原始逐 patch predictions 仍留在测量/ledger/state，不改写证据或模型输出。运行策略指纹加入 `composition_summary_with_source_ids_v1` 与最终 Chief token 预算，旧缓存不能按新策略恢复。未改 prompt、Schema、诊断校验器、评分/归一化规则或模型调用数量。对已保存首例做只读投影核对，JSON 字符 1700068→111854，目标证据与测量值/来源保持。定向 probability_fusion、score_fusion、direct_11class 共 60 passed、1 条既有 anyio 警告，未将其称为真实修复效果验证。

正式重启目录 `run/agentflow_balanced22_20261224_v3/`，两例均重新执行 Stage 2–5，Stage 0 复用已有 UNI-Mucosa 资产和原去重缓存，仅建立本版 manifest/cache 入口并记录源文件哈希，不写旧版资产。仅本实验冻结配置将最终 Chief `explanation_max_new_tokens` 设为 12000（仓库默认 6000 保留），Thinking High 不变；已解析配置哈希也纳入冻结复核。v3 首批两例现均已封存并通过实际链路核对，同版本计入22；剩余20已启动，尚无22例统一评分。

v3 首例真实融合完成：10 次双图 MCQ 均成功，2 个目标消费关系为 support（逐 patch support=9、not_observed=1）。Global 有效分类 435，T/V/S=49/192/194，管绒内部有效分母 241，5×/256²、网格原点及无重叠信息均实际落盘。最终 Chief finish_reason=stop，prompt_tokens=60566、completion_tokens=5191；采用 `stage5_score_fusion_v2`，TVAD 0.8309026→0.8876856，无 MIL fallback。此为已封存单例链路结果，未打开全体 GT 或计算 22 例纠错率，不能解释为总体效果通过。

v3 第二例真实融合完成：三条 Partial 分别为隐窝基底扩张/水平分支、裂隙样锯齿、异位隐窝灶，无 Global 或单独 HGD 线索；Stage 2 首次 length，按原配置第二次返回完整计划。15 次 MCQ 为 13 single_match、2 unassessable；三个目标聚合均 support，逐 patch support=13、not_observed=2，逐图原文有6处重复描述统计。最终 Chief prompt_tokens=15029、completion_tokens=7822、finish_reason=stop，采用真正 score fusion，无回退；TVA→TSAD（0.4754198），SSLD=0.2474144。按用户已提供首批 GT，首例正确保持、第二例仍错；不能因判错调提示词、换样或改本版运行配置。

首批合计25个双图样本的实际256²尺寸、双图角色、已验证adapter身份和所有DeepSeek thinking/high请求均核对，最终数值来自已提交的score fusion且响应正常；两例封存文件哈希复核通过。Chromium实际载入52张图像（含2张WSI缩略图）与25个定位框。审查存于 `pilot_input_audit.json`、`web/pilot_browser_validation.json`、`pilot_review.json`；审查只检查技术链路，不用预测正确性作为继续门槛。持久协调服务现为 running_remaining20，已开始第3例 `141421_692537004`。结果页为 [v3 index](../../run/agentflow_balanced22_20261224_v3/index.html)，最终22例GT统计仍等待全体封存。

v3 第二例前台协调进程在 Stage 1 状态落盘后、首个 HTTP 模型请求前以 143 退出，原因未确认；独立 `agentflow-balanced22-20261224-v3-pilot2.service` 尝试原 Runtime 恢复时，因缺配套 `dsmil/hypothesis_seed.json` 被保护检查拒绝，未绕过检查或补造该文件。中断与恢复拒绝的完整现场移至本版 `pre_model_attempts/attempt1/`，诊断模型请求数仍为 0。随后由 `agentflow-balanced22-20261224-v3-pilot2-clean.service` 使用相同冻结源码/配置和原始输入，在干净病例目录重新初始化，仅复用已完成 Mucosa。后处理单列协调进程恢复次数，不能称为模型重试。剩余批次由持久协调服务 `agentflow-balanced22-20261224-v3.service` 管理，不依赖前台会话存活。网页首例真实 21 张图像、10 个定位框及搜索已用 Chromium 检查；定位按原 thumbnail manifest 的 content_dimensions/padding_ltrb 做 letterbox 投影，展示修正不影响模型输入。

后台协调脚本 `scripts/finish_agentflow_balanced22.py` 只在首批实际链路审查记录 `pilot_review.json` 为 passed 后继续其余 20，逐例刷新网页；22 例封存哈希复核后才调用独立 GT 评估，生成四格、净纠错/纠错率/保持率、逐类命中与混淆矩阵，单列回退/技术失败和特殊复核列表。全部结束后检查 Chromium 22 例网页与真实图像；结果以 `supervisor_status.json` / `supervisor_failure.json` 为准，不把后台 active 视作完成。首批 v2 的 VLM 回答存在重复描述、部分 landmarks_evaluable=no 仍单选；原文完整保留供复核，不新增校验器或据 GT 调整选择。

后处理离线检查：未全封存时先拒绝评分，再打开 GT 路径；使用独立临时目录的纯合成 22 例验证 3 纠错、2 改错、1 无输出、1 MIL 回退及1技术失败分别计数，净纠错=1、保持率=12/14；这些是评估器检查数据，不是真实实验指标，未读取真实 22 例 GT。无输出不归入错误引入，协调恢复与终态技术失败分列。v1/v2 模型调用与 tokens 将在排除版本工程开销中另列，不混入正式预测。

**目的与人口。** 观察当前 Direct 11-class 流程在会进入鉴别诊断的病例上，能纠正多少 DSMIL 错误、引入多少新错误，并分别审计局部 MCQ 与全局比例的使用。固定 fold-0 test 811 张切片，重用已保存的 10× DSMIL 预测。按运行时原始十一类 Top1−Top2 > 0.80 提前退出，218 例退出，593 例进入候选。预先排除原前十例、已列明的开发审计样本、图像原型参考来源及 TAD 十例实验中 test 的交集，剩 570。按真实标签分 11 类，各类按分差及 slide_id 升序排列，前 floor(n/2) 和剩余部分各抽 1 例，固定 seed 20261224 后打散运行顺序。分差高低为类内相对分层。抽样不使用预测正确性或 Top-3 命中情况。原 test 划分和其他 789 例保持。既有全量统计已用于提示词设计，此为探索性测试，不宣称独立验证或 811 例总体表现。

**冻结清单。** [22 例评估表](../../run/agentflow_balanced22_plan_20261224_v1/selected22.csv)、[分层计数](../../run/agentflow_balanced22_plan_20261224_v1/class_counts.csv)、[抽样记录](../../run/agentflow_balanced22_plan_20261224_v1/protocol.json)、[执行输入](../../run/agentflow_balanced22_plan_20261224_v1/inference_inputs.json)。可用项目 patho-r1 Python 运行同目录 select_cases.py 复现。推理只用无 GT 的执行输入，Stage 2 仅见运行时投影出的候选及规划上下文。评估表和全人口表只在选样、封存后对照时使用。执行前固定当前配置、源码、模型和各阶段 prompt，使用独立新目录。旧仅限前十例的 runner 不直接用于本清单。

**执行顺序。** 先按冻结顺序跑 1–2 例（覆盖较高和较低分差），核对实际进入 Stage 2、HTTP/模型输出及失败路径、局部选项来源、双图送达或比例测量、最终 11 类分数和回退标记。配置不变时两例计入总数，继续 3–22，按病例独立保存。不因错判换样、补跑或调整 prompt。若技术问题需要改版本，单独记录，禁止拼接不同版本为同一结果。

**路径与观察项。** 使用可匹配的 Stage 0 缓存和 20× UNI 做黏膜候选准备。第 19 例 250800_921144001 的历史去重状态为 vlm_fallback_keep_all，保留并标注。Stage 1 使用保存的 v3 结果，检查提前退出标记。Stage 2 使用当前模板和 DeepSeek thinking/high，按实际输出记录线索数、HGD 目标、选项、检索短语和失败，不新增规划校验器。Partial 用 CONCH 同倍率 Top-5、ROI＋5×/256² 配准背景，每 patch 一次选择题，跟踪不可评估、解析、选项还原、目标 Chief 关系。Global 使用正式 5×/256² 网格和 hierarchical CONCH，记录分母、覆盖及冲突，不混入独立 5× 图像原型结果。Stage 5 保留证据、11 类分数、归一化结果、解释和来源。原样报告实际调用、token、耗时和失败。若每例 3 条均为局部且满 5 张，预计 330 次 VLM，实际量依任务而定。

**评估。** 以冻结 22 例为分母，对照原 MIL 和最终全局 argmax，给出正确保持、纠错、改错、仍错四格及无输出单列。无输出计入总体未命中，MIL 回退计入总体但不算成功融合。主指标为净纠正数和配对 Top-1 变化，另报真实融合覆盖、回退和技术失败、逐类命中数 /2、11 类混淆矩阵、HGD 与基础类互混、类内分差两组及初始 Top-3 内外结果。固定基线 14/22 Top-1 正确，19/22 真值在 Top-3。复核所有预测改变和未命中病例，结合原图/地标与分母分析，不用切片标签作 patch 真值。每类仅两例，不据此估计稳定分类性能。


2026-12-17 完成全量已知缓存清点与只读统计：4054例人口仅找到10例/239patch兼容5x CONCH缓存，无TVA或hp来源，无法进行大样本普遍性验证；原18例分数单列补充。产物 `run/conch_5x_svillous_full_audit_20261217/`，详见文末。

2026-12-17 按用户要求对上述18例已存概率派生严格 `p_serrated>0.80` 门控比例，其余管/绒argmax；产物在原实验 `gate080_20261217/`，不覆盖原argmax或0.85列、不新推理，结果及边界见文末。

2026-12-16 精简短语真实5x图像验证完成：固定test可用产物子集seed42分层18例/5311个QC patch，仅一套文本、纯三类argmax，54张缩略/叠加/对比图及gallery位于 `run/conch_concise_phrase_visual_val_20261216/`；存在强serrated偏向，不能作为patch准确率或临床验证，细节见文末记录。

2026-12-16 新增 CONCH 纯文本三类原型真实 GPU2 对比：旧运行文本、新精简短语、新长句三组；原始文本、3×3矩阵及原型保存在 `run/conch_text_prototype_comparison_20261216/`，方法、结果及边界见文末同日记录。该验证不涉及WSI或图像分类效果。

2026-12-09 新中性图组路径的离线测试、真实五图/Chief/融合结果见文末本日变更记录与 `run/neutral_group_141750_20261209_audit_v1/audit.json`。真实输入传输成功与可用形态证据提取必须分别评价，本病例尚无满足逐图定位和消费门槛的新形态证据。

2026-11-17 持续离线测试最终结果：完整 `pytest tests -q --disable-warnings --maxfail=5` **610 passed、42 warnings、无失败/跳过**（51.69 秒；日志 `/tmp/adenoma_continuous_full_final.log`）。本轮新增 Chief 缓存原文 hash 与重复 JSON key 拒绝测试，恢复并补测 legacy contradiction / scope 的兼容边界；Stage 5/Runtime 与 legacy behavioral、Chief HTTP 联合 346 passed。扩展 Trace 复现后统一复用既有 `_normalize_global_screening_label` 接受旧 CONCH 标签，并在字段一致性审核前规范化，修复 `normal_mucosa` 优先级过高未告警的问题。Trace 测试保留旧输入，输出期望同步现有 `serrated/conventional/normal/background` 合同；融合优先级沿用当前固定策略，旧 Navigation 内部 `conventional_adenoma` branch alias 保留。所有 patch coverage、空间连通、模型来源和重试断言保留，未通过跳过测试或放宽生产合同消除失败。

本轮均为离线与 mock 验证，未启动 GPU/付费模型、未修改历史 run，也未更改 Unified + Direct 单轮停止策略。42 warnings 是扩大到全仓后的实际总数，不等同先前 AgentFlow 子集的 16 warnings；本轮没有把依赖弃用提示宣称为已经修复。新的 `scope_aware_consistency_v2` 纳入 evidence policy fingerprint，历史运行不能以新策略静默恢复。


2026-11-17 Stage 5 自动化重构：新增 `test_chief_evidence_assessment.py` 的 16 项 mock/合同测试；专项联合 132 passed，扩展联合 167 passed。最终完整联合回归 **310 passed、16 warnings、无失败/跳过**，覆盖 `tests/agentflow`、全部 `test_agentflow_v2*.py`、clue/Mucosa/Stage 3 compiler、Reviewer schema/Patho-R1 backend。早期较广回归的两项失败在当前工作区最终联合结果中已不再出现。使用现有 Python 3.10 和临时 pytest；Torch 导入仅设置已有 nvJitLink 的进程级 LD_LIBRARY_PATH，CUDA_VISIBLE_DEVICES 为空，未启动 GPU 推理。Python 编译与 whitespace 检查通过。

历史回放：[Stage 5 offline summary](../../run/replay_141750_650611001_20261117_stage5_automated_offline/summary.json) 只读读取 24,359 条历史 Ledger；两次完整重算的 effect、score、ranking、confidence 一致，H_TA=0.645、H_TVA=0.3975，其余为 0，calibration 仍 unavailable。源 Ledger 和 State SHA-256 前后一致，新旧策略 SHA 分别记录。新目录保存派生 projection/audit 和 current contract projection，历史接受状态原样保留；本次不补造历史 Chief inferred assessment。Chief 新职责仅由 mock/合同验证，未新增真实 Reviewer/CONCH/Chief 模型调用，不能解释为真实模型效果或临床校准证明。



### Reviewer 六项缺口修复验证（2026-11-17）

使用 Python 3.8（`/opt/conda/envs/jupyter/bin/python`）及 `PYTHONPATH=src:tests`。统一合同 14 项通过，其中新增目标来源/显式映射/用途路由、文件缺失与篡改、context 空间与 QC、本地单图拒绝、大小写与各文本字段诊断输出拒绝；Stage 3 测试仅对选择合同单元测试 mock QC 调用，不宣称这些 mock 验证了真实取样质量。Stage 4 全组 20 项、Stage 3 全组 11 项通过；Reviewer schema/PathoReasoner/compiler 16 项中 13 通过、3 因可选依赖跳过。编译与 diff whitespace 检查通过。

Stage 5 全组 69 项仍有此前已记录的 5 项失败（审核 fixture 的 evidence_boundary 4 项及 shared ROI cytology 1 项），64 项通过。合并历史 clue assessment 专项另发现当前 CONCH dispatcher 调用 `measure_hierarchical` 而旧 fake client 仅实现旧接口的 1 项错误；本次未修改 CONCH 路径或该测试，未将其报告为 Reviewer 修复通过。完整 CI 未达到全绿。

无历史 run 改动、无历史输出回放、无新 GPU/付费/真实模型调用。新 default 的真实 WSI 端到端和模型输出质量仍未验证。


### 统一 MorphologyReviewer 离线验证（2026-11-17）

使用 `/opt/conda/envs/jupyter/bin/python`（3.8）和 `PYTHONPATH=src:tests`。新统一合同 7 项通过；合并动态、schema、PathoReasoner 专项共 21 项，18 通过、3 项因可选 schema 依赖跳过。Stage 3 11 项通过；compiler/clue assessment 17 项通过。Stage 4 既有 6 项通过。

较广 `tests/agentflow` discovery 在新增测试前运行 122 项，11 failure、3 error；缺 torch/FastAPI 导致 2 个模块加载错误，其余涉及虚拟图像 QC 拦截（批量 Runtime / compositional reuse / intent / valuable task）、runtime reason 断言、既有跨 Stage dependency 断言、human_review fixture 与自动接受预期不一致。Stage 5 单独 69 项中 64 通过、5 失败（4 个 evidence_boundary 自动接受预期及 shared ROI cytology 的 assessment 预期）。这些回归未达到全绿，不能宣称完整验收完成；未通过修改 QC 或放宽输出合同使 fixture 通过。

本次未执行历史输出回放，也未启动 GPU、DeepSeek、Reviewer 或 CONCH 真实调用；历史 smoke 结果不属于此次统一默认路径验证。真实 WSI 端到端、模型对统一要求的遵循和全套环境 CI 仍待验证。


### 既有结果（本次整合未重跑业务或模型测试）

| 日期 / 范围 | 记录结果 | 适用边界 |
| --- | --- | --- |
| 2026-11-09，Stage 5 回归 | 64 passed | State/Engine、Runtime、mandatory、Planning、信息增益、冲突 |
| 2026-11-09，真实运行检查 | run/stage1_stage3_fold5_250551_20261109/：uncertain；no_useful_action；mandatory blocked/reviewer_unavailable；snapshot 一致 | 只验证 pending、失败、阻断；未产生有效真实 VLM 观察 |
| 2026-11-10，阶段迁移 CI | Reviewer 11、Behavioral 17、冻结兼容 81、当前阶段 128，零失败/错误/跳过 | 包含 23 个新增阶段/runtime 测试，不代表 GPU 实测 |
| 2026-11-10，Assessment CI | Reviewer 11、Behavioral 17、冻结兼容 81、当前阶段 159，零失败/错误/跳过 | 最新既有报告含 31 个新增 assessment 测试；前两组在冻结组内，不相加为独立数量 |

测试位于 tests/agentflow/stage1/ 至 stage5/、runtime/，及根 test_agentflow_v2_*、clue assessment、mucosa adapter、Stage 3 compiler、PathoReasoner backend、morphology adapter 等。CI 同时发现阶段和根测试，任何 skip 也失败。

Stage 5 专项 tests/agentflow/stage5/test_assessment_pipeline.py 覆盖聚合、同组不重计、范围/跨 lesion、修正审核、patch 去重冲突、共享 clue、策略/readiness、排序、停止恢复、规则快照与不可变产物。fixture 覆盖有效 Composition + 已审核 mandatory → Chief；SYNTHETIC_TEST_POLICY 不代表正式阈值。

复现已有严格 unittest 门禁：

```bash
PYTHONPATH=src:tests \
LD_LIBRARY_PATH=/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib \
/data1/yuexin/.conda/envs/patho-r1/bin/python scripts/run_agentflow_ci.py --runner unittest
```

历史环境缺 pytest，因此显式用 unittest，不自动降级。LD_LIBRARY_PATH 仅对本进程覆盖宿主 CUDA12/nvJitLink 冲突，不改全局。后续记录必须填写实际依赖和测试输出。

生产待验：真实 extractor bundle 的 checkpoint/mask/hash/slide/坐标/crop 对照；实际 DeepSeek/Patho-R1/CONCH 及有效观察审核入账；完整双向覆盖与 Chief。fixture 或失败路径结果不证明这些已通过。

### 双条件停止改动验证（2026-11-10）

新增 28 个 synthetic 单元 / Runtime fixture 测试，覆盖融合公式、七类分母、两次校准区分、资产验证与模型/策略绑定、双条件组合、低价值跳过、失败/待审核/关键任务、队列遗漏/过期/未知 ROI、独立 mandatory、group 去重与修正、incremental 空计划、Chief 置信度与级别分离、Runtime 控制流中的取证 / 停止 / 恢复与产物。全部通过。旧 assessment 测试明确绑定 `assessment_readiness_v1`，保留历史合同断言。

本次严格 unittest CI 通过：Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage / Runtime 189（原 187 + CONCH Runtime 接入测试 2），零失败、错误或跳过；前两组在冻结组内，不相加为独立数量。Python 编译、diff 空白检查、README 27 个本地链接/锚点检查通过。未启动真实 CONCH 服务，未做本次真实 endpoint/GPU 验证。

### CONCH Runtime 接入验证（2026-11-10）

已将 Stage 4 `ConchZeroShotAllPatchClient` 接入 Runtime 配置和 CLI。Runtime 会从 Mucosa candidate pool 全量物化 canonical source patch，调用 `AssessmentDescriptionDispatcher`，并通过 Stage 5 `run_compositional_ratio()` 写入既有 ratio evidence boundary。新增 dispatcher、Stage 5 state/history 测试；完整 AgentFlow CI 的当前 Stage / Runtime 189 个测试全部通过，未启动真实 CONCH 服务，尚未做本次真实 endpoint/GPU 验证。

### 本次文档整合检查（2026-11-10）

已核对 13 份归档成员的文件大小与 SHA-256，均与整合前原文一致；两份运行 prompt 逐字节保持不变。已检查 11 份项目说明中的 67 个本地链接与锚点，10 份旧说明均为兼容跳转。仓库 `AGENTS.md` 已指向本文件。另检查 Markdown 代码围栏、文件结尾与行尾空白；本次未修改业务代码、运行配置或模型服务，未重新运行业务 CI 或真实模型。

### AgentFlow 常驻服务验证（2026-11-10）

已新增 `runtime/factory.py`、`runtime/service.py`、服务启动脚本和 `service` 可选依赖。控制面提供健康检查、能力发现、异步运行任务、状态/取消接口，以及与 Stage 2 `HttpPlanningBackend` 兼容的原始 planning 接口；病例输出仍写入独立 run 目录。新增 4 个服务单元测试通过，启动 smoke 已看到 Uvicorn 完成 application startup；当前执行环境的网络 namespace 无法完成同进程外的 endpoint curl，未调用 DeepSeek、Patho-R1 或 CONCH，也未证明生产 selector/模型吞吐。

### 141417_692707005 真实实验重启 v3（2026-11-10）

本次沿用 v2 实验的放宽候选特征过滤规则及临时 sequential selector，在沙箱外 GPU 1（CONCH）和 GPU 2（Qwen）重新运行；输出为 [gpu_v3](../../run/real_141417_692707005_20261110_gpu_v3/)，统计与完整性检查见 [summary.json](../../run/real_141417_692707005_20261110_gpu_v3/summary.json)。新运行保存 `run_experiment.py`、`launch_services.py`、配置/prompt 快照、启动元数据、两个服务日志及模型原始响应。Stage 1 继续使用已有 Fold-5 DSMIL seed，Mucosa 使用已有 bundle；本次没有重新运行 DSMIL 或 extractor。DeepSeek API 调用和 GPU 图像推理为新执行。

实际完成 6 轮 Stage 2 规划（7 次 API 请求；一次 `length` 被拒绝，第二次尝试成功）、5 个执行 action、3 次 CONCH all-patch 推理、2 个真实 20x Dysplasia Reviewer 观察；候选共 175 个 ROI。三次 CONCH 使用相同 25 个 source patch，均为 villous 22、tubular 3（patch-count 88% / 12%，非面积比），不代表三份独立形态学支持。两份 focal Reviewer 观察保持 `pending`，未审核入账；Ledger 的 2782 条记录实际为 2779 条 Mucosa tissue context 与 3 条 CONCH measurement，不能按此数量宣称形态证据充分。

最后 C06 选择的 ROI/Reviewer/profile/target_features 已有待审核观察，触发 `already_observed_pending_review`，最终 `no_progress → unresolved_stop/no_useful_action`，已用预算 5/8，Chief `uncertain`、无最终标签。manifest、latest state、snapshot ID、Ledger 数量/身份唯一性及模型原文 hash 检查通过；进程退出码 0，两个临时服务已关闭，GPU 1/2 的本次占用已释放。本次未修改业务代码或重跑业务 CI。

验证限制：临时 selector 仍使用关键词路由和跨轮 clue-ID 去重，本次未实现 DeepSeek Stage 3 路由判定；Qwen 服务启动日志再次出现 `missing adapter keys`，实际 GPU 推理完成，但后续只读审计确认当前 PEFT 加载路径未正确写入训练后的 PathReasoner LoRA 权重（详见下文）。生产校准、证据价值 evaluator 及正式比例分类策略仍未配置。

### Reviewer adapter 加载审计（2026-11-10）

本次为解释 gpu_v3 日志进行只读排查，结果见 [adapter_loading_audit.json](../../run/real_141417_692707005_20261110_gpu_v3/adapter_loading_audit.json)。安装环境为 Transformers 5.6.1、PEFT 0.19.1、ms-swift 4.1.3。`models/PathReasoner-R1/adapter_model.safetensors` 文件存在，包含 392 个 LoRA 张量（28 层 × 7 个投影 × A/B 两个矩阵），与启动日志列出的 392 个 missing keys 全集一致；抽查 A/B 权重均为有限非零值。因此问题不是文件不存在或这些张量未保存。

根因是该文件按模型内存格式保留了 adapter 名称，例如 `...q_proj.lora_A.default.weight`；当前 PEFT 的 `set_peft_model_state_dict()` 会再插入 `default`，实际用于匹配的名称变成 `...q_proj.lora_A.default.default.weight`。用实际安装的 PEFT 在完整 Qwen meta-device 模型上复现得到 **392 个 missing adapter keys、392 个 unexpected LoRA keys**，后者全部含重复 `.default.default`。现有加载路径匹配 0/392；只在内存做名称标准化、移除已保存的 adapter 名再经过同一名称插入函数，可匹配 392/392。此检查未使用 GPU、未生成模型回答，也未修改原权重。

应将 gpu_v3 的两次 Reviewer 返回解释为“实际 Qwen GPU 图像推理、PathReasoner 训练权重未正确加载”，不能作为已经验证的 PathReasoner-adapted 模型观察。按 `init_lora_weights: true` 和 PEFT 默认 LoRA B=0 初始化推断，适配分支很可能未产生训练后的修正；未对已关闭的历史进程做数值等价验证。DeepSeek Planner 和独立 CONCH 加载路径不涉及这份 LoRA。该次审计仅新增产物及文档，未修改历史推理；2026-11-11 的修复和新实验另见后文。

### PathReasoner LoRA 修复与新推理（2026-11-11）

已在 `qwen_adapter.py` 实现保留原件的 PEFT 规范化及实际模型张量验证，QwenInference 在验证失败时停止加载，HTTP 服务保留源/实际 adapter 路径和校验摘要。原始 checkpoint SHA-256 为 `8616aa5a9508cb04b7e816574b440b41d80e63f195a15a704e4e7234ce812457`；规范化副本 SHA-256 为 `fe5f15361e9f528b80c07eb041a58b04ad74380b4c5846cf18fc0c991243e886`。392 个张量只改名称，shape、dtype、数值均保持一致；原配置按原字节复制，未覆盖旧模型或旧实验。

新增 7 个离线测试复现原 PEFT 丢失权重、确认修复后真实小模型 logits 受 adapter 影响，并覆盖损坏 cache、已加载参数篡改、adapter 禁用、名称碰撞、非有限权重和标准 checkpoint。严格 CI 通过 Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage/Runtime 201，零失败/错误/跳过（前两组在冻结组内，不相加）。GPU 2 的完整 Qwen 服务启动验证已完成：392/392 张量与 checkpoint 一致，196 个 LoRA 模块启用、196 个 B 矩阵非零，missing/unexpected/value-mismatch 均为零，无 missing-adapter warning。报告保存于 [adapter_serving_validation.json](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/adapter_serving_validation.json)。

新实验目录为 [gpu_adapter_fixed](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/)，CONCH 使用空闲 GPU 3，Reviewer 使用 GPU 2；Stage 1 seed、Mucosa bundle、临时 selector、8-action 预算及待审核政策沿用 gpu_v3。启动前先要求完整模型校验通过，再执行新的 DeepSeek 与图像推理。

真实运行已完成，耗时约 264 秒：4 轮 DeepSeek 规划均在首次尝试通过，执行 3 个 action（2 次 CONCH、1 次实际加载 PathReasoner LoRA 的 20x Dysplasia Reviewer 观察），共 175 个 ROI。两次 CONCH 在相同 25 个 patch 上均为 villous 22 / tubular 3；Reviewer 返回 nuclear_stratification=present（0.7）、hyperchromasia=present（0.8）、loss_of_polarity=present（0.6），属于局部模型观察并保持 `pending`，未审核为形态证据。Ledger 实际为 2779 条 tissue context 与 2 条 CONCH measurement。

最后临时 selector 返回 `no_unexecuted_clue_or_budget`，实际已用预算 3/8，未达到预算上限；Runtime 为 `unresolved_stop/no_useful_action`，Chief `uncertain`，无最终标签。此终止结果不代表适配器加载失败：启动报告及本次 Reviewer 原始 HTTP 响应均记录 verified=392/392、相同 normalized checkpoint hash，且模型服务日志无 missing-adapter warning。原始权重 hash 未变；manifest/state/snapshot/Ledger 和模型原文 hash 检查均通过，详见 [summary.json](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/summary.json)。本次启动的两个服务已关闭，GPU 2/3 的实验占用已释放。临时 selector、校准和待审核限制仍保留，不为取得 final 标签绕过规则。

### 病例初始假设展示图（2026-11-11）

后续 case-study 图统一遵循 [CASE_STUDY_FIGURE_STANDARD.md](../../artifacts/case_study/CASE_STUDY_FIGURE_STANDARD.md)：固定 A/B/C 与逐 clue 版式、3390×2064 / 3390×3600 输出尺寸、SVG/PNG/preview 关系、WSI/模型输入像素边界、颜色语义、provenance 字段和发布前验证清单。该规范是展示资产复用标准，不替代运行合同，也不把展示图当作模型证据。

已将 [141417_692707005 case-study 展示图](../../artifacts/case_study/141417_692707005_case_study_initial_observation.svg) 的 H1–H3 占位文字替换为 `gpu_adapter_fixed` 的真实 Stage 1 候选：H1 Tubulovillous adenoma、H2 Tubular adenoma、H3 Hyperplastic polyp。来源为本次运行 [dsmil/hypothesis_seed.json](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/dsmil/hypothesis_seed.json)，并与首轮 Planning 请求的 H1/H2/H3 顺序交叉核对。该输入是复用的 Fold-5 UNI-DSMIL frozen seed，因此图标题使用 `Initial DSMIL assessment`，不表述为新的 VLM 初诊，也不展示未校准分数或将后续 CONCH/待审核 Reviewer 观察写入初始假设。

同名 PNG、预览和 SVG 已更新，生成脚本及 JSON 来源记录位于 `artifacts/case_study/`。验证仅覆盖候选/首轮输入一致性、来源 hash、SVG 解析及文字边界、PNG 尺寸（3390 × 2064）和内嵌原始组织图像素一致性；本次未重新运行 DSMIL、DeepSeek、Reviewer、CONCH 或业务 CI。

用户随后在 SVG 中删除右下方两行说明；当前 PNG/预览已直接按该 SVG 重新渲染，SVG 原文字节保持不变。手动编辑后的导出使用 `artifacts/case_study/render_case_study_svg.py <svg路径>`（system librsvg/Cairo + Pillow），不调用会重建原版文字的 `make_case_study.py`。导出 JSON 保存 SVG hash、可见文字和图片尺寸；已核对删除说明未恢复、源文件 hash 及 PNG/预览尺寸，并完成视觉检查。此操作只更新展示资产，未新增模型推理或业务 CI。

### 病例鉴别规划展示图 B（2026-11-11）

后续多轮实验的 B 资产统一拆为 B0 轮次总览和 B-round 轮次详情：B0 展示 `Round 000 full → Round 001 full → Round 002 full → Round 003 incremental` 的规划演化；每轮详情展示该轮 Stage 2 input、pairwise differential、原始 morphology clues/assessment specs 和真实下游 action 映射。B 只展示计划，不嵌入模型输入或返回观察；C 才展示 selector/action、实际 PNG、返回结果和审核状态。跨轮复用 clue ID 必须同时显示 round 和 `feature_name`，不能把不同轮次的 C01/C02/C03 合并。

新增 [141417_692707005 case-study B：Differential diagnosis planning](../../artifacts/case_study/141417_692707005_case_study_differential_planning.svg)，延续 A 图的蓝色阶段标签、圆角卡片、字体与 3390 × 2064 输出尺寸。左栏将 `gpu_adapter_fixed` 首轮 `differential_pairs` 压缩为 TVA vs TA、TVA vs HP、TA vs HP 三组取证问题；右栏展示首轮全部 5 条 morphology clues：绒毛结构比例、上皮异型增生、无异型增生的锯齿状隐窝、带纤维血管轴心的绒毛突起、拥挤的管状腺体。没有采用示例中不属于本病例 Top-3 的 SSL。

内容来源为 [round_000/parsed_plan.json](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/planning/round_000/invocation_e72424732998415d9af9b733f3917b9e/attempt_01/parsed_plan.json)。右栏现在直接读取该文件的 `morphology_clues` 数组，按模型原始顺序标注 `C01`、`C02`、`C03`、`C04`、`C05`，显示保存计划中的真实 `feature_name`；不再使用脚本手写的替代 clue 名称。模式标签取自该原始计划的 `clue_assessment_specs`：C01 为 `Compositional ratio`、C02–C05 为 `Focal presence`，仅表示 Planner 提出的评估协议，不表述为 Stage 3 已执行的检索方式、实际观察或最终诊断。三个问题仍是对模型鉴别分析的展示性压缩，JSON 来源记录保留完整原字段、clue ID、实际顺序、模式与文件 hash。

PNG、预览、可编辑 SVG、生成脚本和 JSON 来源记录保存于 `artifacts/case_study/`。已验证三组鉴别映射、C01–C05 的源数组顺序与真实名称、全部五条线索和模式、源文件 SHA-256、SVG 解析、输出尺寸及文字边界/重叠；本次只读取已有实验，未新增模型调用、改写运行产物或重跑业务 CI。

### 病例取证展示图 C（2026-11-11）

本节的四 ROI 图是按 candidate 坐标额外导出的展示视图。需要展示该次实验实际选取与模型调用时，使用下节的逐 clue 真实执行图；两套资产保留各自来源与用途，不将展示视野当作已送入模型的实验输入。

新增 [141417_692707005 case-study C：Evidence acquisition](../../artifacts/case_study/141417_692707005_case_study_evidence_acquisition.svg)，与 A/B 使用相同蓝色阶段标签、圆角卡片及 3390 × 2064 输出尺寸。上方 WSI thumbnail 标记 R1–R4，颜色为低饱和深蓝、青蓝、墨绿与棕灰；下方横排三个 10× 和一个 20× 局部视图，附对应编号、简短结构描述及物理比例尺。

四个位置取自 `gpu_adapter_fixed` 已保存的 [roi_candidates.jsonl](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/roi/roi_candidates.jsonl)，其 parent patch 均属于首轮 [CONCH 实际取样集合](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/retrieval/conch_ratio/A_REAL_STAGE3_141417_692707005_C01_1.json)。展示脚本按原始 WSI 和 candidate bbox 重新导出局部图；这些是展示用放大视图，不是本次实验新增的模型观察，也不声称四个局部视图均实际送审。图注采用 Tubular glands、Villous epithelial lining、Crypt profiles、Epithelial nuclear detail，不补写未经验证的 “No serrated crypt bases” 或已确认 dysplasia。

原始 [Reviewer 请求](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/reviewers/requests.jsonl) 的 20× primary 图像经本次视觉核对几乎为背景，因此不用于展示上皮细节；该 pending 观察及其原始质量字段保持不变，本次可视化不代替审核流程。JSON 来源记录保留被排除视野的身份/hash、四个展示 crop 的 bbox/倍率/物理元数据、parent CONCH 来源及 `was_reviewed_in_run=false`。

生成脚本、PNG/预览/SVG、JSON 来源及四个原始导出 patch 位于 `artifacts/case_study/`（patch 在 `evidence_acquisition_assets/`）。已验证 thumbnail 由原 OpenSlide CLI 精确复现、四个 crop 由原裁图 backend 精确复现、内嵌 patch 像素不变、四个彩框到 level-0 坐标的往返投影、比例尺、源文件 hash、实际图像渲染与文字边界。只读取原始实验并导出展示资产，未新增模型推理、改写实验产物或重跑业务 CI。

### 逐 clue 真实实验执行图（2026-11-11）

按用户要求新增 [逐 clue 浏览页](../../artifacts/case_study/real_clue_flows/index.html) 与 [完整下载包](../../artifacts/case_study/141417_692707005_real_clue_flows.zip)，每张图按 Planner → 临时 selector → 实际模型输入/调用 → 返回及审核状态展开。5 张 PNG/SVG 均为 3390 × 3600，生成脚本为 `artifacts/case_study/make_real_clue_flows.py`，逐图 JSON 保存原始字段、来源 hash、输入图像映射和四轮定义；未新建平行维护 Markdown。

该实验的 clue ID 跨轮复用，不能将首轮 B 图的名称直接套到后续同编号 action。浏览页保留四轮 17 个 clue occurrence 的完整 `feature_name` 与每轮选中状态；实际执行映射为：

| 图 | 实际对应轮次 / 内容 | 输入与结果 |
| --- | --- | --- |
| [C01](../../artifacts/case_study/real_clue_flows/141417_692707005_C01_actual_flow.svg) | round_000：Villous architectural proportion | selector 按保存的候选顺序取首个满足倍率/Reviewer 的 5× anchor；实际 CONCH 使用全部 25 个 patch，逐图显示原始 PNG 与模型 V/T 标签；22/3 为 patch count，非面积比例 |
| [C02](../../artifacts/case_study/real_clue_flows/141417_692707005_C02_actual_flow.svg) | round_001：Predominantly tubular glandular architecture；首轮同 ID 曾为 dysplasia | 再次调用 CONCH，输入及逐 patch 输出与 C01 完全相同；不表示新增独立取样或执行了首轮 C02 dysplasia 目标 |
| [C03](../../artifacts/case_study/real_clue_flows/141417_692707005_C03_actual_flow.svg) | round_002：Dysplastic epithelium with nuclear stratification and mucin depletion；首轮同 ID 曾为 serrated architecture | selector 取首个允许 DysplasiaReviewer 的 20× ROI；原始 20× 主图与 10× 上下文完整展示，主图背景占优；模型返回 present 0.7/0.8/0.6、quality adequate 0.7 及 pending 状态并列保存，未提升为审核后证据 |
| [C04](../../artifacts/case_study/real_clue_flows/141417_692707005_C04_actual_flow.svg) | 各轮计划中的 C04 定义与未执行状态 | 无 selected action、模型输入或观察；不补示例 ROI |
| [C05](../../artifacts/case_study/real_clue_flows/141417_692707005_C05_actual_flow.svg) | 各轮计划中的 C05 定义与未执行状态 | 无 selected action、模型输入或观察；不补示例 ROI |

首三轮为 full planning，末轮为 incremental，末轮只包含 C01/C02/C03。临时 selector 的 `used` 按 clue ID 跨轮去重，三个 ID 已用后返回 `no_unexecuted_clue_or_budget`；不能由此宣称全部形态问题完成，实际预算为 3/8、Chief uncertain。图中明确标为 temporary sequential selector，不将该路径描述为已实现的 DeepSeek Stage 3 检索选择。

C01/C02 的 compositional ratio 分类框统一使用深蓝 `#3f6b92` 表示 villous、棕褐 `#a36f46` 表示 tubular，WSI 框、patch 外框、V/T 标签及带色框图例对应一致。按保存的 CONCH 逐 patch label 着色，25 个 patch 全部核对；3 个 tubular 为 P06、P07、P11，其余 22 个为 villous。分类边框加粗并置于 patch 外侧以便区分，图像字节与实验分类保持原样；逐图 JSON/validation 保存颜色映射，浏览页及 ZIP 同步更新。此次只重导出 C01/C02，C03–C05 文件 hash 保持不变。

所有实际模型输入直接嵌入原始 PNG 字节，保留原方向和完整画面，不裁切、旋转、调色或更换组织视野。仅另导出 WSI 定位 thumbnail，明确不是模型输入。Reviewer 的实际两图输入顺序与原始 `generation_request.json` 交叉核对，原始响应/请求 hash 核验通过。新 [validation.json](../../artifacts/case_study/real_clue_flows/validation.json) 记录 5 图的来源、选中轮次/定义、输入 PNG 逐字节一致、25/25/2 个坐标投影往返、文本无重叠和图片尺寸检查；ZIP 另通过完整性及内容核对，run 目录全部 198 个文件的前后 hash 一致。未重跑模型或业务 CI，未改写历史实验及用户编辑的 A 图。

### 病例证据更新 / 假设演化展示图 D（2026-11-11）

D 设计已写入 [CASE_STUDY_FIGURE_STANDARD.md](../../artifacts/case_study/CASE_STUDY_FIGURE_STANDARD.md)：上半部分为真实 ROI/measurement-level evidence summary，下半部分为 `Initial → After accepted screening measurement → Final state` 三列状态演化。D 的数据单位必须分开标识，不能把 DSMIL seed score、Stage 5 evidence score 和 calibrated probability 接成一条曲线。

针对 `141417_692707005`，D 计划使用以下真实内容：

| 区域 | 展示内容 | 事实边界 |
| --- | --- | --- |
| Evidence summary | C01/C02 的同一组 25 个 5× patch：villous 22/25、tubular 3/25；Stage 5 evidence mapping 为 H_TVA +0.15、H_TA +0.15、H_HP +0 | patch count，不是面积比例；C01/C02 重复输入集不算独立新增样本；measurement validity/校准策略仍不可用 |
| Evidence summary | C03 的 20× primary + 10× context：nuclear stratification 0.7、hyperchromasia 0.8、loss of polarity 0.6 | Reviewer observation 为 pending，不能写入 accepted morphology evidence |
| Initial | Fold-5 UNI-DSMIL seed：H_TVA 0.95636、H_TA 0.04303、H_HP 0.00047 | `uncalibrated_external_validation_only`；显示为 seed score，不是临床概率 |
| After accepted evidence | evidence score：H_TVA 0.15、H_TA 0.15、H_HP 0 | 显示 `calibrated probability unavailable`，不与 Initial 数值共用坐标轴 |
| Final state | TVA/TA evidence score tie；Chief `uncertain`；`final_label: null` | 没有最终诊断，不补画 Final probability |

D 的上半部分不会使用虚构的 R1–R4 观察。下半部分使用三列状态卡片和箭头，只表达状态顺序；在图中加入 `Initial seed scores and post-run evidence scores are different metrics; shown side by side for state tracking, not calibrated probabilities.`。本次仅把设计和事实来源写入文档，尚未生成 D 图、调用模型或改写 run 产物。

### 病例最终决策展示图 E（2026-11-11）

E 设计已写入 [CASE_STUDY_FIGURE_STANDARD.md](../../artifacts/case_study/CASE_STUDY_FIGURE_STANDARD.md)：使用醒目的总结卡片，字段为 `Final diagnosis`、`Grade`、`Ground truth`、`Result`，必要时使用简洁的 `✓ Correct` 或 `↺ Corrected` 线性图标。E 只能读取 Chief/runtime final contract 和独立 ground-truth 评价资产，不能用 Stage 1 Top-1、evidence score 或 ground truth 回填缺失的 final diagnosis。

对当前 `141417_692707005` 的 `gpu_adapter_fixed` 运行，E 计划显示：`Final diagnosis: No final diagnosis`、`Grade: Unavailable`、`Ground truth: Unavailable in this run`、`Result: Uncertain`。原始 [summary.json](../../run/real_141417_692707005_20261111_gpu_adapter_fixed/summary.json) 明确为 `chief_status=uncertain`、`final_label=null`；因此不能显示示例中的 Tubular adenoma、Low-grade 或 `✓ Correct`。另一个有独立 ground truth 且产生 final diagnosis 的病例，才可根据可追溯比较记录显示 `✓ Correct` 或 `↺ Corrected`。

本次仅把 E 的版式、比较规则和当前病例事实边界写入规范与维护记录，尚未生成 E 图、调用模型或修改历史 run。

### 完整模型语言输出与 trace 展示 F（2026-11-11）

新增 F 的展示设计，规范见 [CASE_STUDY_FIGURE_STANDARD.md](../../artifacts/case_study/CASE_STUDY_FIGURE_STANDARD.md)。F 作为 A–E 的原文附录，不把长模型输出压缩进主图：DeepSeek Planner 按 round 单独保留 `request.json`、`response.body`、`model_output.txt`、`parsed_plan.json`、validation 和 action 映射；C03 Reviewer 按 action 保留实际图像顺序、`generation_request.json`、原始 response/model output、`returned_observation.json`、serving/adapter validation 及 pending 状态。

当前 `gpu_adapter_fixed` 的 Reviewer 输出应描述为一条组合 serving 链：`Qwen2.5-VL-7B-Instruct serving + PathReasoner-R1 PEFT adapter + DysplasiaReviewer task`。F 不把 Qwen HTTP response 拆成两个独立模型回答；DeepSeek 原文、Qwen/PathReasoner Reviewer 原文和 parsed contract 分区展示，原始 JSON fence/换行/字段顺序保留。A–E 通过 round/action/evidence/final contract 链接进入 F；F 页面只读历史 artifact，不启动模型、不改写 run。

当前病例的 F 设计包含：4 个 DeepSeek planning round（round_000–003）和 1 个实际 Reviewer action（C03）。Reviewer 原文显示 nuclear_stratification、hyperchromasia、loss_of_polarity 的返回、输入图像 hash、adapter 392/392 校验和 `pending` 审核状态；不能把该原文自动变成 accepted morphology evidence 或 final diagnosis。F provenance 需保存 raw/parsed 路径与 SHA-256、model/version、prompt ID、attempt/invocation/action ID、adapter validation、review status、`raw_output_preserved=true` 和 `new_model_calls=0`。本次只写入展示规范和维护记录，未生成 F 页面、调用模型或修改历史 run。

### 标注与 DSMIL 不一致的后续病例选择（2026-11-11）

已选择 `141750_650611001`，选择记录与来源 hash 见 [selection.json](artifacts/case_selection/20261111_141750_650611001/selection.json)。此处“初始诊断”指数据集原始病理标注：canonical ready CSV 的 `type=Tubulovillous adenoma`、`grade=low`，已与冻结 Fold-5 10x DSMIL prediction CSV 的 `label_name=TVA`、type/grade 交叉核对；ready CSV 的二分类 `label_name=others` 不作为七类形态学标签使用。这是已有数据标注，不是本次新增病理复核。

DSMIL 原始 11 类 Top-1 为 TA（0.469232），按当前七类合并后 Top-3 为 H_TA=0.470534、H_TVA=0.372725、H_HP=0.089774；与标注存在真实形态学类别分歧，标注对应 TVA 仍在固定 Top-3 中，适合测试后续取证是否调整排序。这些分数未校准，不是临床诊断正确率。已验证原始 WSI 可读取物理元数据（53784×44245），Mucosa bundle 完成且 errors=0；243 个 manifest patch 中 176 个满足当前 coverage≥0.30，构建 1232 个倍率 ROI。该次选片和输入检查未执行模型推理；后续真实运行另见下文。参考标签只用于选片与事后评价，不得传入 Planner/Reviewer 或作为病例证据。

该病例的 [原始 WSI 缩略图](../../artifacts/case_study/141750_650611001_thumbnail_original.png) 已导出为 2048×1685 PNG，保留整个 level-0 视野、原始方向及颜色，使用 OpenSlide level 2 读取并做 LANCZOS 缩小；未裁组织或添加标注。来源、坐标比例和图片 SHA-256 见 [thumbnail provenance](../../artifacts/case_study/141750_650611001_thumbnail_original.json)。图片解码和视觉检查通过；此导出不涉及模型推理。

### 141750_650611001 的 AgentFlow 完整任务运行（2026-11-11）

用户要求对上述图像对应的原始 WSI 完整运行当前 AgentFlow，输出目录为 [real_141750](../../run/real_141750_650611001_20261111_gpu_adapter_verified/)。Stage 1 使用该病例冻结的 Fold-5 10x DSMIL 11 类预测，经既有 adapter-result 与初始化合同校验并生成 TA/TVA/HP Top-3；检查到的 UNI graph PT 仅含 edge_index/edge_weight，不含特征张量，未将其冒充 UNI feature bag。DSMIL 输入只提取模型概率与 provenance，不携带原始标注、grade、is_correct。Mucosa bundle 复用、WSI 裁图重做；参考标签保持事后评价用途。

本轮在独立 `input_snapshot/runtime_v2.yaml` 中显式设置 `task_registry.dysplasia_screening.enabled: true`，执行独立筛查以及普通 Stage 1–5/Chief，仓库默认 debug 配置不变；8-action 预算、临时 sequential selector、pending 审核和未校准策略沿用前轮。GPU 1 为 CONCH、GPU 2 为已逐张量验证 392/392 的 Qwen + PathReasoner LoRA。启动脚本、模型服务日志、适配器报告和请求/原文均在本次目录留存。

本次已运行至 Chief，耗时约 1111 秒（18.5 分钟）；4 轮 Stage 2 共调用 DeepSeek 5 次，其中 round 2 首次回复因 planning_summary 合同不符被拒绝、第二次合格。总计使用 5/8 action：独立筛查 2 次、CONCH 全量比例任务 2 次、普通 20x Reviewer 观察 1 次。176 个合格 source patch 的两次 CONCH 结果相同：villous=101、tubular=75（patch-count 57.386%/42.614%，非面积比，重复集合不作为独立新增支持）。普通 Reviewer 对 nuclear_stratification、hyperchromasia、loss_of_polarity 均返回 present（各 0.9），保持 pending，未作为审核后的形态证据。

独立 Dysplasia 第一次因 not_evaluable 与 evaluability 字段矛盾失败，第二次因 findings 漏掉请求特征失败，最终为 workflow=failed、assessment=unassessed；未修补模型原文、补阴性或代替人工审核。最后临时 selector 返回 `no_unexecuted_clue_or_budget`，实际未达到预算上限；Runtime 为 unresolved_stop/no_useful_action，Chief uncertain、final_label=null。最终候选首位仍为 H_TA，H_TA 与 H_TVA 的 Evidence Score 均为 0.15，不能宣称已纠正 DSMIL 或确认数据标注；独立任务未决、Reviewer 待审核、置信度校准和 evidence-queue evaluator 不可用均为实际边界。

完整统计、每轮模型 planning_summary/clue/执行映射及事后标注对照见 [summary.json](../../run/real_141750_650611001_20261111_gpu_adapter_verified/summary.json)。Ledger 的 24348 条记录为 24346 条 Mucosa tissue context 与 2 条 CONCH measurement，不表示有同等数量的形态学证据。当前 Normalizer 对大记录池做两两比较，CPU 归一化是本次主要额外耗时，本轮未修改其实现。检查覆盖病例/seed、manifest-state-snapshot、记录唯一性、无原始标注字段输入、全部模型原文 hash、三个 Reviewer HTTP 响应均为 verified 392/392；所有检查通过。仅两个筛查失败意味着合同校验正确执行，不代表筛查完成。实验进程退出码 0，临时服务关闭，GPU 1/2 的本次占用已释放；本次未修改业务代码或重跑业务 CI。

### 141750_650611001 当前批量 Pipeline A/B 完整重跑（2026-11-11）

在新目录 [gpu_batch_intent_verified_v2](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/) 重新执行当前代码和真实模型：DeepSeek 2 次规划、TaskIntent-aware batch selector、CONCH/Reviewer GPU 服务、Stage 5 和 Chief。旧 `gpu_adapter_verified` 与中途发现路由/持久化问题的 `gpu_batch_verified` 目录均保留，未覆盖。

本轮使用分离预算：Pipeline A morphology 8/8 action，Pipeline B mandatory Dysplasia 1/2 action；2 轮有效 Planning 后以 `budget_stop` 结束。首轮批量执行 C01 ratio + C02–C05 morphology focal action；C02 的核异型 clue 被 TaskIntent 识别为 `SHARED_MORPHOLOGY`，使用 `subtype_cytology_differential` / `pipeline_id=MORPHOLOGY`，没有创建第二个 Dysplasia Task。第二轮执行 C06 ratio（复用同一 CONCH inference key）及 C07/C08 morphology focal action。最终累计 8 个 Morphology action、1 个独立 Dysplasia attempt，Dysplasia Task `DYS_32073a9fd646027d62b0` 为 `completed/resolved`，已审核范围内解释为 high-grade；Chief 仍为 `uncertain`，`final_label=null`，因为七类 confidence calibration 和 evidence-queue evaluator 未配置。

本轮 Reviewer/CONCH 输入和原始响应均保存；LoRA 服务启动报告验证 392/392 tensors、196 enabled layers、无 missing/unexpected/mismatch。所有临时服务已关闭，experiment exit code 0。该 run 的 [summary.json](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/summary.json)、[run_manifest.json](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/run_manifest.json) 和 [supervisor_status.json](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/supervisor_status.json) 保留真实调用、预算、TaskIntent、证据和停止边界。本轮未将 Dysplasia 结论混入 Morphology Ranking；两组结果在 Chief 中分别保存。

已为该实验生成 [A initial observation](../../artifacts/case_study/141750_650611001_case_study_initial_observation.svg)：使用原始全视野 WSI 缩略图，右侧显示本次复用的 Fold-5 UNI-DSMIL Top-3：H1 Tubular adenoma、H2 Tubulovillous adenoma、H3 Hyperplastic polyp。图中只显示排序和名称，不显示未校准分数；标题注明 `Frozen Stage 1 seed · uncalibrated`。来源为 [thumbnail provenance](../../artifacts/case_study/141750_650611001_thumbnail_original.json) 和本次运行 [dsmil/hypothesis_seed.json](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/dsmil/hypothesis_seed.json)，未新增 DSMIL 推理、未修改 run 产物。

已为该实验生成 [B differential planning](../../artifacts/case_study/141750_650611001_case_study_differential_planning.svg) 和 [B0 planning round overview](../../artifacts/case_study/141750_650611001_case_study_differential_round_overview.svg)。B 主图读取 Round 000 保存的真实 C01–C05 clue 顺序、TA/TVA/HP pairwise differential 和 assessment modes；B0 展示本次两轮 Planning：Round 000 `incremental` 的 C01–C05，Round 002 `incremental` 的 C06–C08。右侧名称为展示性缩短，完整 `feature_name`、定义、spec 和来源 hash 保存在对应 JSON；没有嵌入模型图像，也没有把计划写成实际观察。

已将 A–E 固定为配置驱动流程，入口为 [build_case_study.py](../../artifacts/case_study/build_case_study.py)，示例配置为 [141750_650611001.json](../../artifacts/case_study/cases/141750_650611001.json)。命令只需替换配置文件即可：

```bash
/data1/yuexin/.conda/envs/patho-r1/bin/python \
  artifacts/case_study/build_case_study.py \
  --config artifacts/case_study/cases/<case_id>.json
```

当前示例已生成 [配置驱动 A–E 套件](../../artifacts/case_study/generated/141750_650611001/)，包括 A initial observation、B differential planning、C action summary、D evidence update、E final decision，以及每张图的 SVG/PNG/preview/JSON 和 manifest。builder 自动读取保存的 run 产物，不启动 DeepSeek/Reviewer/CONCH；以后新增实验主要修改 `case_id`、`run_dir`、thumbnail、诊断名称和短文本覆盖，完整原文保留在 F trace 资产中。

### Stage 2 Dysplasia 职责收束验证（2026-11-11）

已将用户提出的 `Dysplasia Scope Restriction` 写入运行 prompt，并同步替换 Step 7、incremental 说明、JSON 示例和最终 checklist 中原先强制生成独立 dysplasia 任务的要求。该历史变更仅适用于独立 Pipeline B，新计划省略 `dysplasia_assessment`；结构校验将该字段改为历史可选，存在时仍校验并保留原文。Stage 3 请求仍只从实际 morphology_clues 或独立 MandatoryAssessmentTask 构造，不从旧元数据自动注册任务。

新增 4 个离线 Stage 2/Runtime 边界测试，验证无旧字段计划进入 Stage 3、旧字段保留与非法值拒绝、用于当前亚型鉴别的核异型线索仍合法，以及 Stage 2 不生成 dysplasia 任务时独立 Runtime 筛查仍执行并自动 accepted。专项 35 项通过；完整严格 unittest CI 为 Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage/Runtime 205，零失败/错误/跳过。Python 编译、prompt 示例 JSON 及文档链接检查通过。此处仅修改 prompt/结构兼容校验及相关测试，未做新 DeepSeek 或 GPU 推理；真实模型遵循新语义边界的效果尚未验证，也未更改历史实验原文或两份 prompt 的有效路径。

### Pipeline B 与 Stage 5 双 Evidence Group 验证（2026-11-11）

在既有独立任务、Stage 3 20×/10× 选区、Stage 4 观察及 SubtypeDysplasiaInterpretation 上补齐显式证据用途隔离。默认 runtime 配置恢复 `dysplasia_screening.enabled=true`；保留显式 debug 关闭能力。Stage 5 每候选保存 `subtype_evidence` / `dysplasia_evidence`，审核后 dysplasia 记录可进入同一 Ledger，但只由独立解释模块消费，不参与普通 assessment、分数、融合排名、校准置信度、跨组形态冲突或 Stage 2 的无区分观察上下文。独立 task 执行历史仍可见，整体完成检查继续要求任务已解决且与候选相容。

新增 [11 个 Pipeline B 边界测试](../../tests/agentflow/stage5/test_dysplasia_evidence_groups.py)：20× 主图/10× context、pending 与 hash-bound review、SSL/TSA/TA/TVA/Inflammatory 既有条件解释、同图同特征隔离、跨组 correction 拒绝、Mapper 防误入、实际存在 KB 权重的 reactive finding 不泄漏、独立 subtype cytology profile、单次 observation 的逐 finding 分流、状态/产物/任务审核恢复，以及已审核观察恢复时不增加模型调用或重置预算。另用 synthetic temperature-calibration fixture 验证有效融合分数及七类置信度不随 dysplasia-only 更新变化；这些校准参数不用于生产。

最终严格 unittest CI：Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage/Runtime 216，零失败/错误/跳过；日志 `/tmp/agentflow_pipeline_b_ci_20261111.log`。Python 编译、diff whitespace、registry/schema JSON 同步、默认配置和 README 本地链接检查通过。计分隔离策略进入 Stage 5 fingerprint，历史输出目录不允许换新策略静默续跑；原实验、模型原文及审核记录保持原样。本次未启动 GPU 服务或调用 DeepSeek/Reviewer/CONCH，先前真实筛查合同失败尚未通过新模型实验验证，不能据离线测试宣称 dysplasia 真实效果已改善。

### Task Intent 与 Mandatory Task 关联验证（2026-11-11）

新增 `task_intent_v1` 派生判定与 4 个边界测试：`SUBTYPE_DIFFERENTIATION` 进入 Pipeline A，`DYSPLASIA_ASSESSMENT` 不再生成普通 Stage 3 action，而是挂到已有 Mandatory Task 的 `supplemental_observation_suggestions`；`SHARED_MORPHOLOGY` 保留 Pipeline A 观察并同时记录 Pipeline B 待审议建议。纯 Dysplasia clue 不改变 Mandatory Task workflow、assessment status、VLM attempts 或审核状态；原始 Stage 2 计划和 clue 对象保持字节/结构不变。相关测试与三类 Intent、否定性 subtype rationale、补充建议幂等和 action 拦截见 `tests/agentflow/stage3/test_task_intent.py`、`tests/agentflow/runtime/test_task_intent_runtime.py`；严格 unittest CI 的当前 Stage/Runtime 组为 229 项，Reviewer 11、Behavioral 17、冻结兼容 81 均通过，零失败/错误/跳过；本次未调用真实模型。

### Pipeline Identity、独立预算与 Chief 双维度验证（2026-11-11）

新增 `pipeline_id` / `assessment_id` / `task_profile` / `reviewer_id` 到 `ObservationTask` 及 Reviewer request/evidence provenance；Pipeline Identity 由 task origin/profile 合同决定，同一 `DysplasiaReviewer` 可分别服务 `DYSPLASIA` 与 `MORPHOLOGY`。默认 runtime 配置新增 Morphology 8、Dysplasia 2、Planning 3 的分离预算和 state counters；旧显式 `max_actions` 调用保留兼容路径。Stage 5 显式按 Pipeline Identity 分组，shared ROI 不自动跨组计分；Chief 新增 `morphology_decision`、`dysplasia_decision`、`overall_case_status`，Dysplasia pending 不再隐藏 Morphology 独立状态。

新增 Pipeline identity/budget 测试，Reviewer/schema、Stage 3/5、Runtime compatibility 和 two-condition 回归通过。完整严格 unittest CI：Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage/Runtime 231，零失败/错误/跳过；未调用真实模型。

### Compositional Ratio 跨 clue 共享推理验证（2026-11-11）

针对 `141417_692707005` 的 C01/C02 重复使用相同 25 patch、相同成分标签的问题，普通 Runtime 已改为按实际模型输入共享成功 CONCH 推理。Stage 3 透传共享 clue_ids；Stage 4 对输入图像字节和病例/lesion、标签、模型配置生成指纹，读取 Stage 5 提供的有效历史测量；Stage 5 同 scope / source / quality 时只入账一次测量，后续 action 的 history / trace / 独立结果保存复用来源。不同图像、patch 身份、倍率、标签、病例/lesion、模型或 endpoint 仍触发新推理；同一 clue ID 不构成复用依据。恢复直接使用已持久化测量，旧产物缺少指纹时不猜测兼容。action 预算仍计 clue 执行步骤，未改为 HTTP 调用预算。

新增 [6 个离线回归测试](../../tests/agentflow/runtime/test_compositional_reuse.py)，覆盖跨轮 C01/C02 一个 HTTP 请求和一条共享 evidence、全新 Runtime 恢复复用、8 类输入变更重新调用、未核验路径/无历史指纹不复用，以及 inactive/pending/rejected 测量排除。完整严格 unittest CI：Reviewer 11、Behavioral 17、冻结兼容 81、当前 Stage/Runtime 222，零失败/错误/跳过；[日志](../../run/replay_141417_692707005_20261111_composition_reuse/ci_unittest.log)。执行使用本文件第 13 节既有进程级 PYTHONPATH / nvJitLink 配置，未修改环境依赖。

另使用历史实验实际 25 张 PNG、保存的 C01/C02 执行 spec 和原始逐 patch prediction，通过当前 Stage 4/5 做独立离线回放；[复现脚本](../../run/replay_141417_692707005_20261111_composition_reuse/validate_reuse.py) 与 [验证结果](../../run/replay_141417_692707005_20261111_composition_reuse/validation.json) 保留来源及图片 SHA-256。仅一次 mock CONCH HTTP 请求、25 个输入、1 条 measurement，C01 observed / C02 reused 且引用同一 evidence；保持 villous 22/25（88%）、tubular 3/25（12%），复用前后 evidence scores 相同。历史 run 全部 198 个文件 hash 不变。此回放复用已保存模型返回，不是新的真实推理；未启动 DeepSeek、Reviewer 或 CONCH GPU 服务，未改写历史实验、展示图或运行 prompt。

### 141417 / 141750 Pipeline 边界 replay audit（2026-11-11）

按用户建议直接读取两次真实 GPU run 的保存 summary、Dysplasia 任务转移、Reviewer 失败和 Ledger 类型，并通过当前离线合同测试重放四个边界；结果见 [validation.json](../../run/replay_pipeline_boundaries_20261111/validation.json)，无新的 DeepSeek、Reviewer、CONCH、网络或 GPU 调用。

| 边界 | replay 结果 |
| --- | --- |
| Pipeline B 消耗 2 个 action；Pipeline A 保持独立 8 个 action 预算 | 当前 `runtime_budget` 为 Dysplasia 2 / Morphology 8；`141750` 历史筛查有 2 次 attempt、总 action 5，预算未互相吞并；`141417 gpu_adapter_fixed` 生成于 split-budget 接入前，标记为旧合同审计 |
| 相同 ROI 可被两个 Pipeline 使用 | 当前 `ObservationTask.pipeline_id` / `assessment_id` 按 task origin/profile 隔离；同 Reviewer 名称不构成身份合并，38 项专项测试覆盖 shared identity / evidence-group 边界 |
| Morphology Final 与 Dysplasia Pending | Chief 维护 `morphology_decision`、`dysplasia_decision`、`overall_case_status`；离线 synthetic calibration fixture 验证 morphology 可独立 final，而 Dysplasia pending/indeterminate 时 overall 保持 incomplete |
| Dysplasia Reviewer 返回不合法结果 | `141750` 两次 schema failure 保留原 response/failure artifact，workflow=failed、assessment=unassessed、无 observation/evidence；不会生成 Dysplasia Evidence，也不会进入普通 Morphology Ranking |

另验证了 Stage 2 再次生成 high-grade Dysplasia clue 的情况：Stage 3 `TaskIntentClassifier` 将其识别为 `DYSPLASIA_ASSESSMENT`，写入既有 Mandatory Task 的幂等 `supplemental_observation_suggestions`，不创建第二个 Dysplasia Task；原始 clue/plan 保持不变。`SHARED_MORPHOLOGY` clue 仍可进入 Pipeline A，同时只挂一个 Pipeline B 待审议建议。新增跨两个规划轮次的重复 clue fixture 后，离线合同测试共 39 项通过；随后完整严格 CI 当前 Stage/Runtime 232、Reviewer 11、Behavioral 17、冻结兼容 81，零失败/错误/跳过。

<a id="roadmap"></a>

**2026-12-23 实现更新：** 待验证：真实 DSMIL→Planner→CONCH→双图 MCQ→Chief 单病例链；TA/TAD、TVA/TVAD、SSL/SSLD、TSA/TSAD 与 LGD/reactive 场景的真实模型规划/观察/调分。未启动 GPU 服务、大规模 WSI 或批量 API。旧测试仍有七类/独立任务期望，需逐项迁移，不能宣称全套回归已通过。

## 14. 待办与迁移状态

当前独立模式已完成单图来源绑定和片段覆盖的真实工程验证，但四个原目标均缺乏足够描述/条件，未获得真实可采用目标证据；需独立文本/图像复核、真实合格证据进入研究融合的正向样本，以及新Stage3 CONCH单倍率模型检索验证。旧mandatory 20×+10×协议不能由独立单图模式充分完成，Runtime明确blocked/missing_required_context并保留原协议要求，不传入第二张图或宣称已评估。

2026-12-09：普通五图原生联合输入及独立 Chief/最终融合主链已实现并真实调用；待补模型稳定遵守逐图分段/diagnosis-free 输出、思考边界、必需 parent/overview 的真实能力验证、真实合格形态评估进入研究融合的正向闭环，以及固定 val 上独立文本/图像复核与效果研究。不可通过猜测标签归属、删 context、默认阴性/adequate、拼图/逐图替代来消除这些阻塞。旧 UNI 资产/Chief 历史独立问题未扩展修复。

| 工作 | 当前状态 | 后续验收 |
| --- | --- | --- |
| A：冻结边界 | 已有基线与门禁 | 保留导入、CLI、产物与恢复约束 |
| B：Stage 1/2 | 已迁移 | 无模板初始化、无 KB/分数 Planning、原文与有限重试 |
| C：Stage 3/4 | 既有行为已提取 | 真实几何、模型可见输入、失败记录一致 |
| D：Stage 5 | 已迁移；assessment_v1 + two_condition_v1 | 审核、group 计分、校准融合、双条件、修正与不可变结果 |
| E：统一 Runtime | 普通/mandatory 共用服务 | 同一实例、无重复调用/预算重置、明确失败 |
| F：生产检索闭环 | Compiler/Registry/Validator/Scheduler、Mucosa spatial V1、协议边界已有；完整接线未完成 | selector、病例 CONCH 召回/all-patch handler、自由线索合同、Top-1 变更后双向观察覆盖、真实 WSI |
| G：兼容收束 | 保留旧出口与显式 legacy | 逐项核对导入、config plugin、CLI、replay 后再缩减 |
| 置信度 / 价值校准 | 两阶段校准接口、来源绑定队列和双条件已实现；生产资产 / evaluator 未装配 | 真实病例隔离验证、决策时点校准、实际 ROI 价值评估与工具接线；配置资产与 acquisition_policy_id |
| 正式策略/标签 | Composition policy 未配置、projection null | 审定标准/标本/区间和测量有效性，提供 verified 投影，不代填测试阈值 |
| 完整 Dysplasia / Pipeline B | 独立注册、20×+10×、条件解释和证据隔离保留兼容；默认关闭，改用统一 handoff | 本次为离线验证；此前真实 GPU 筛查输出有合同失败，仍需以新版本验证模型观察/审核质量 |
| 参考上下文 | 检索工具已有，模型消费待核对 | 实际传递、来源、模型可见输入 |

自由线索目标是保留描述、来源、局限，在明确映射规则接入前隔离计分/readiness；合同仍待扩展，不能把目标写成已实现。真实运行、医学规则审定、代码迁移分别验收。

<a id="maintenance"></a>
## 15. 维护规则与变更记录
| 2026-11-17 | 持续离线测试修复：恢复 legacy 同视野 present/absent 的 `true_contradiction` 与 contradiction state；兼容 quality disagreement 的唯一 evaluability；保持 assessment_v1 scope 不被 legacy 推导覆盖；Chief assessment 严格校验保存原文 hash、重复 JSON key 和截断状态 | Stage 5、legacy behavioral、mandatory、Chief HTTP 与新增 consistency 回归 346 passed；后续 Trace 输入兼容及审核校验修复后，全仓 `tests/` 610 passed、42 warnings，无失败/跳过；Trace 旧输入保留，输出断言同步当前四类粗分合同与既有 priority policy；未调用模型 |


### CONCH 三分类探索性试验（2026-11-16）

新增隔离入口 `scripts/run_conch_three_class_pilot.py` 与配置
`configs/conch_three_class_pilot.yaml`。它读取病例的逐 patch CONCH
结果/裁图，在冻结 tubular/villous 文本原型之外只增加
`serrated_or_tsa_villiform` 四提示词原型；采用官方 CONCH preprocessing 和
逐提示 L2 归一化、同类算术平均、原型 L2 归一化规则。输出写入新的
`run/conch_three_class_pilot_v1/`，不改写任何 Stage 5 或历史 run。额外病例
通过配置 `assets` 添加；本次后三个病例从真实 WSI grid manifest 生成带坐标
provenance 的 256×256 exploratory patch input，再调用同一 pilot，未把 patch
或模型结果写回 AgentFlow。没有 expert ROI ground truth 时只报告模型 patch
fractions，不计算 precision/recall/confusion/Macro F1。脚本补充官方 CUDA
linker 环境装配，并修正 contact-sheet 输出画布的尺寸参数。

本次真实 GPU exploratory run 输出于
`run/conch_three_class_pilot_20261116/`：`141750_650611001` 使用既有 176
个 5× patch，三分类结果为 tubular 70、villous 11、serrated_or_tsa_villiform
95；`140647_722242001`、`138300_744245006` 和 `700339 2` 各使用 4 个 WSI
grid patch，四个 patch 均被三分类模型分到 `serrated_or_tsa_villiform`。这些
是 exploratory patch-level 结果，不是病变级诊断，也没有使用真实标签计算指标。

| 2026-11-13 | Stage 5 新增 `stage5_mode`：`iterative` 执行 Stage 2–5 取证循环，`direct` 仅基于当前有效 Stage 5 状态生成一次性诊断投影；运行清单记录模式，恢复时禁止切换 | Python 编译检查与 diff whitespace 检查通过；未调用真实模型 |

| 2026-11-13 | Stage 3 `FOCAL_PRESENCE` 增加 CONCH zero-shot clue-to-patch reranking：直接使用 Stage 2 morphology clue 文本，对同倍率可用候选按相似度选最高 patch 进入 Stage 4，并保存排序 provenance；未注入 CONCH 时保持既有 selector 兼容路径 | Python 编译检查通过；CONCH focal ranking 使用 mock HTTP 返回验证最高分选择；未调用真实模型 |
| 2026-11-16 | 执行四病例 CONCH 三分类探索性试验；使用冻结 tubular/villous 原型加四条 serrated/villiform prompt，后三病例从真实 WSI grid manifest 生成输入 patch；脚本修正 CUDA linker 装配和 contact-sheet 尺寸错误 | [四病例 run](../../run/conch_three_class_pilot_20261116/)：四次 GPU 推理完成，141750 使用 176 patch，其余每例 4 patch；无 ground-truth metrics，无 AgentFlow Stage 5 写入 |
| 2026-11-16 | 完成 CONCH Experiment C：用历史 CONCH server 的四模板 conventional classifier 重建 frozen baseline，再以四条 serrated prompt 独立计算 gate；不使用 flat three-class argmax 改写原二分类 | [Experiment C](../../run/conch_experiment_c_20261116/)：176/176 historical labels reproduced，概率最大绝对误差纳入 audit；reference threshold=0.02 时 16 个 serrated candidates、160 个 conventional retained；无 AgentFlow 写回、无临床性能指标 |
| 2026-11-16 | 实现 `conch_hierarchical_architecture_v1`：固定 `p_serrated >= 0.85` 路由 Serrated/Conventional，只有 Conventional patch 参与 Tubular/Villous composition；保留 original prediction、patch provenance 和失败边界 | [hierarchical run](../../run/conch_hierarchical_architecture_20261116/)：141750 的 176 patch 中 10 个 Serrated、166 个 Conventional；Conventional 内 tubular 73、villous 93；结果为 predicted patch-count fraction，不写回 AgentFlow |

1. 开始 AgentFlow 工作前阅读本文件。范围含本目录、src/adenoma_agent/agentflow/、相关脚本/配置/测试、模型服务、Mucosa 和 Morphology Library 集成。
2. 完成变更后修订相关章节当前事实，在下表追加日期、变化、验证与遗留；不能只追加日志而保留失效正文。
3. 区分设计、已实现、当前配置、fixture 验证与真实验证；冲突先查工作区代码/配置，再对照最新有范围记录，未知注明未验证。
4. 项目维护内容只更新本文件；旧说明只作跳转，历史归档冻结，不新建平行阶段说明、状态报告和待办文档。
5. 运行 prompt、代码、配置、schema、tests 在各自规范位置修改，同步本文件的合同与变更记录；不以说明替代运行资产，也不复制 prompt 正文形成维护副本。
6. 运行产物在对应 artifacts/run 目录，引用实际来源，不覆盖历史原文/审核/策略；恢复变化明确版本、兼容或拒绝条件。
7. 验证按范围执行：文档检查链接、锚点、归档与 prompt 不变；代码运行相关阶段及必要 CI；真实模型单独记录。

| 日期 | 变更 | 验证 / 遗留 |
| --- | --- | --- |
| 2026-11-05 | DSMIL 初始化、11→7、Top-3；独立 dysplasia 设计 | 旧模板初始化说明已由新默认取代 |
| 2026-11-06 | LLM-only Planning、原文、独立筛查审核解释与 Chief；Mucosa 审计 | 检索 handler / 自由线索未完成 |
| 2026-11-09 | Mucosa 接入与 Stage 5 失败路径检查 | 64 个相关测试；实际 run 无有效 Reviewer 返回 |
| 2026-11-10 | B–E 迁移、统一 Runtime、CLI 装配 | 既有 CI 11/17/81/128；兼容期保留 |
| 2026-11-10 | 五步 Assessment、Required Assessments、策略指纹与恢复 | 既有 CI 当前组 159；正式分类策略未配置 |
| 2026-11-10 | 13 份 Markdown 整合，旧说明跳转，原文归档，加入维护指引 | 核对当前 API 默认、dysplasia 暂停；13 份归档 hash、67 个链接/锚点与 prompt 不变检查通过；未重跑业务/模型测试 |
| 2026-11-10 | Stage 5 双条件停止、七类先验融合与双校准接口；来源绑定的证据价值队列；Chief 分离形态结论与标签；incremental prompt 允许无新 clue | 严格 CI 11/17/81/187 通过（当前组新增 28）；编译、diff 和 README 27 个链接/锚点通过；生产校准资产与 selector/evaluator 仍待装配，未做真实模型或临床校准验证 |
| 2026-11-10 | Stage 4 CONCH all-patch client 接入 Runtime；配置、CLI 覆盖、全量 canonical patch 裁图、Stage 5 ratio 入账与 state/history 持久化 | 完整 AgentFlow CI 当前 Stage / Runtime 189 个通过；真实 CONCH 服务、selector 生产装配和正式 Composition 策略仍待验证 |
| 2026-11-10 | 增加常驻 AgentFlow Runtime 服务、病例异步任务状态和 `planning_raw_v1` HTTP 入口；CLI 与服务共用配置/阶段合同 | 服务单元测试 4 个通过，Uvicorn 启动 smoke 通过；endpoint curl、远端模型、生产 selector 与吞吐未验证 |
| 2026-11-10 | 对 `141417_692707005` 重新执行当前 Runtime 的离线 replay；重建 WSI ROI、重解析保存的 Stage 2 原文、重走 Stage 4/5 合同与 CONCH ratio 聚合 | [offline replay artifact](../../run/replay_141417_692707005_20261110_offline_v3/)：7 个 plan、6 个 Stage 3 action、175 个 ROI、`unresolved_stop/no_useful_action`、Chief `uncertain`；未调用真实 DeepSeek/Reviewer/CONCH，不能解释为新模型推理 |
| 2026-11-10 | 在沙箱外恢复 GPU 后，对 `141417_692707005` 执行真实 DeepSeek + Qwen/PathReasoner Reviewer + CONCH GPU run | [real GPU artifact](../../run/real_141417_692707005_20261110_gpu/)：2 个 plan、1 个真实 Reviewer 观察、175 个 ROI、`unresolved_stop/no_useful_action`、Chief `uncertain`；当前 selector 在首个可执行 serrated clue 后无新 action，未产生最终标签 |
| 2026-11-10 | 放宽当前 Reviewer 路由对 ROI `candidate_features` 的依赖；保留倍率、Reviewer 授权、Registry profile 和目标特征 allowlist 硬约束，允许模型判断未被上游标签显式列出的形态特征 | 新增 Stage 3 边界测试通过；legacy Planner 保留 strict feature match；真实 GPU run 的临时 selector 尚未重跑 |
| 2026-11-10 | 使用放宽后的路由规则重跑 `141417_692707005` 真实 GPU 实验 | [real GPU v2 artifact](../../run/real_141417_692707005_20261110_gpu_v2/)：C01/C02 进入真实 CONCH ratio，C03 进入 Serrated Reviewer，C05 进入 Dysplasia Reviewer；6 个 plan、175 个 ROI、`unresolved_stop/no_useful_action`、Chief `uncertain` |
| 2026-11-10 | 按用户要求在新 gpu_v3 目录重启同片真实实验，保留运行脚本、配置快照、服务日志与新模型原文 | 6 个 plan、5 个 action、3 次 CONCH、2 个待审核 20x Reviewer 观察；`already_observed_pending_review/no_progress` 停止、Chief `uncertain`；完整性检查通过、临时 GPU 服务关闭；adapter 缺失 key 与 selector 局限见第 13 节 |
| 2026-11-10 | 只读排查 gpu_v3 Reviewer 的 adapter warning，明确 `.default` 在 checkpoint 与 PEFT 加载时重复插入的根因，更正原“加载尚未验证”的边界 | 完整 meta 模型复现 392 missing / 392 unexpected，当前名称匹配 0/392；名称标准化检查可匹配 392/392，未修改权重或重跑推理；两份 Reviewer 观察不能视为已正确加载 PathReasoner 的结果 |
| 2026-11-11 | 修复本地 PathReasoner LoRA 序列化名称，保留原件并加入服务启动的逐张量校验；在新目录重新推理 | 新增 7 个测试、完整 CI 当前组 201 通过；GPU 验证 392/392 权重一致、196 个模块启用，无 missing/unexpected；新实验完成 4 个 plan、2 次 CONCH、1 次有效但待审核 Reviewer 观察，Chief uncertain，临时服务已关闭，详见第 13 节 |
| 2026-11-11 | 选择标注 TVA、DSMIL Top-1 TA 的 `141750_650611001` 作为后续分歧病例 | 冻结 Fold-5 10x 预测与 canonical 原始标注交叉核对；标注在 Top-3 第 2 位，WSI/Mucosa/物理元数据和 1232 个候选 ROI 检查通过；仅选片，未做新模型推理，参考标签保持评估用途 |
| 2026-11-11 | 从 `141750_650611001.svs` 导出全视野缩略图至 artifacts/case_study | 2048×1685 PNG，原始方向，无组织裁剪/调色，来源和图像 hash 留存；图片解码及视觉检查通过，未调用模型 |
| 2026-11-11 | 对 `141750_650611001` 完整执行当前 AgentFlow 至 Chief，单次配置启用独立 Dysplasia，使用已校验的 PathReasoner LoRA | 18.5 分钟、4 个 plan/5 次 DeepSeek、2 次全量 CONCH（176 patch，101/75）、1 个有效但 pending 的普通 Reviewer 观察；独立筛查 2 次合同失败，Chief uncertain、未证明纠正 DSMIL；完整性/无标注字段输入检查通过，临时 GPU 服务已关闭 |
| 2026-11-11 | Stage 2 prompt 加入 Dysplasia Scope Restriction，取消重复的独立 dysplasia 任务输出要求；新计划可省略旧字段，允许直接服务亚型鉴别的 atypia clue | 4 个新增边界测试、专项 35 项及完整 CI 当前组 205 通过；独立任务继续由 Runtime 控制，原文不修补；未做新模型推理，真实 prompt 行为待验证 |
| 2026-11-11 | 按 `gpu_adapter_fixed` 实验更新病例 initial hypothesis 展示图及可复现生成脚本：H1 TVA、H2 TA、H3 HP，明确来源为复用的 Fold-5 UNI-DSMIL seed | 首轮 Planning 候选顺序、来源 hash、SVG/PNG/预览和原始组织像素一致性检查通过；不展示未校准概率，不将后续观察混入初始假设；未新增模型推理或业务 CI，详见第 13 节 |
| 2026-11-11 | 按用户编辑后的病例 SVG 重新导出 PNG/预览，增加直接渲染 SVG 的脚本以保留手动修改 | SVG 字节/hash 未变，删除的两行说明未恢复；PNG 3390 × 2064、预览 1130 × 688 及视觉检查通过；未重跑模型或业务 CI |
| 2026-11-11 | 新增病例 case-study B 鉴别规划展示图：首轮三组 pairwise questions 与五条带模式标签的 morphology clues；保持 A 图风格及尺寸 | 原计划候选/线索/模式、源文件 hash、SVG/PNG/预览和文字边界检查通过；模式仅为首轮 Planner 提案，不混入后续执行或观察；未新增模型推理或业务 CI，详见第 13 节 |
| 2026-11-11 | 新增病例 case-study C 取证展示图：四个 WSI 彩框与同位置高倍细节、简短结构图注及比例尺；明确为展示用 crop | 源图/局部图复现、坐标往返、物理比例尺、hash、SVG 实际图像渲染及文字检查通过；原 pending Reviewer 视野背景占优，未作为上皮示例或改写审核状态；未新增模型推理或业务 CI，详见第 13 节 |
| 2026-11-11 | 增加 Pipeline B 的显式 dysplasia_evidence，按亚型条件解释并保留人工审核；与 subtype_evidence 的聚合、排序、修正、冲突和 Planning 观察隔离；新增 subtype cytology profile，默认启用独立筛查 | 11 个新增边界测试、完整严格 CI 当前组 216 通过；历史 feature-only 兼容边界保留，新分组策略纳入 fingerprint；未做真实模型推理或临床验证，详见第 8/9/13 节 |
| 2026-11-11 | 按真实实验重做 C01–C05 逐 clue 执行图、浏览页及 ZIP；区分跨轮 ID 复用、3 个实际 action 与 2 个未执行 ID | 原始输入 PNG 字节一致、真实 generation request、来源 hash、轮次映射、坐标/文字/输出与 ZIP 检查通过；C03 保留原背景视野和 pending 返回；run 全部 198 个文件保持不变，无新模型调用或业务 CI，详见第 13 节 |
| 2026-11-11 | 修正 differential planning 预览图：右栏从首轮保存的 `morphology_clues` 直接读取真实 `feature_name`，显示并校验 C01–C05 源顺序 | 预览 1130 × 688，SVG/PNG/JSON 重新导出；真实计划顺序、名称、来源 SHA-256、SVG 文本和尺寸检查通过；未新增模型调用，详见第 13 节 |
| 2026-11-11 | 加强 C01/C02 compositional ratio 分类配色：villous 深蓝、tubular 棕褐，统一 WSI 框/patch 外框/标签及图例，并同步来源 JSON、浏览页与 ZIP | 全部 25 个类别/框色、原始 PNG 字节及来源 hash 检查通过，C03–C05 不变；仅展示样式调整，未新增模型调用或业务 CI |
| 2026-11-11 | 将多轮 Stage 2 的 B 展示设计写入 case-study 规范：增加 B0 轮次总览与 B-round 轮次详情，明确 B（计划）与 C（实际 action/模型输入）的边界，并规定跨轮 clue ID 展示 | 更新 `CASE_STUDY_FIGURE_STANDARD.md` 与本维护文档；本次只更新展示计划和事实边界，未生成新图片、调用模型或修改历史 run |
| 2026-11-11 | 将 D Evidence update / hypothesis evolution 设计写入 case-study 规范与病例记录：上半部分 evidence summary，下半部分分单位的 Initial / After accepted evidence / Final state | 事实边界按 gpu_adapter_fixed 的 DSMIL seed、CONCH evidence score、pending Reviewer 和 Chief uncertain 核对；仅更新文档，未生成 D 图、调用模型或修改历史 run |
| 2026-11-11 | 将 E Final decision 设计写入 case-study 规范与病例记录：Final diagnosis、Grade、Ground truth、Result 及 Correct/Corrected 图标语义 | 当前病例按 summary/Chief 核对为 no final diagnosis、grade/ground truth unavailable、uncertain；禁止用示例诊断或初始 Top-1 回填；仅更新文档，未生成 E 图、调用模型或修改历史 run |
| 2026-11-11 | 将 F 完整模型输出/trace 设计写入 case-study 规范：DeepSeek round 原文、Qwen+PathoReasoner Reviewer 原文、parsed contract、adapter validation 和审核状态分层保存 | 固定 F0 overview、按 invocation/action 的原文页和 A–E 链接边界；只更新文档，未生成 F 页面、调用模型或修改历史 run |
| 2026-11-11 | 为 `real_141750_650611001_20261111_gpu_batch_intent_verified_v2` 生成完整 F model trace：2 个 DeepSeek round、6 个普通 Reviewer、1 个 mandatory DysplasiaReviewer、2 个 CONCH measurement | [model trace index](../../artifacts/case_study/model_trace_141750_650611001/index.html) 与 [完整 ZIP](../../artifacts/case_study/141750_650611001_complete_model_trace.zip)；raw/parsed/source hash、输入图像、adapter 392/392 validation 和 review status 均保留；生成过程 0 个新模型调用，run 目录未修改 |
| 2026-11-11 | 普通 Runtime 对相同输入的 Compositional Ratio 跨 clue / 轮次共享 CONCH 推理，Stage 3 保留共享 clue IDs，Stage 5 复用原 measurement 并记录来源，支持恢复 | 6 个新增离线回归、严格 CI 当前组 222 通过；实际 25 patch 的保存返回回放仅 1 次 mock HTTP / 1 条 measurement，22/3 不变、历史 198 个文件未变；未做新模型推理；action 预算口径不变，编译工具独立入口尚未接入 Ledger 复用 |
| 2026-11-11 | 按用户要求移除 Pipeline A 普通 subtype Reviewer 的 pending 审核门槛；Stage 4 合同/Schema 校验通过即接受并进入 `subtype_evidence`，Pipeline B Dysplasia 也改为自动 accepted | 专项 51 项通过；完整 CI 当前 Stage/Runtime 以新语义重跑，历史真实 run 的 pending 状态不改写；未做新模型推理 |
| 2026-11-11 | 在 Stage 3 增加 `task_intent_v1`：识别 subtype、Dysplasia、shared morphology；纯 Dysplasia clue 关联已有 Mandatory Task 的 pending supplemental suggestion，不创建并行任务；保留 Stage 2 原始计划 | 新增 4 个 Intent/Runtime 边界测试；完整严格 unittest CI 当前 Stage/Runtime 229、Reviewer 11、Behavioral 17、冻结兼容 81 通过；未调用真实模型，未改写历史 run |
| 2026-11-11 | 分离 Pipeline Identity、Morphology/Dysplasia action budgets 和 Chief 双维度输出；同一 Reviewer 由 task profile/origin 识别用途，shared ROI 保留 pipeline-specific interpretation | 新增 identity/budget 测试；完整严格 unittest CI 当前 Stage/Runtime 231、Reviewer 11、Behavioral 17、冻结兼容 81 通过；未调用真实模型，未改写历史 run |
| 2026-11-11 | 将 Stage 3 单 action 选择扩展为 `selected_actions` 批量合同；Stage 3 为所有可行 action 建立任务，Runtime 批量执行 focal、顺序执行 ratio，并保留单 action 兼容投影 | 新增批量 PlanDecision/Stage 3/Runtime 回归，专项 41 项通过；旧 selector 单 action 调用兼容，历史 `gpu_adapter_fixed` 产物未改写，未启动新 GPU/DeepSeek/Reviewer/CONCH 实验 |
| 2026-11-12 | 保留独立 Pipeline B，同时新增显式 `unified_stage1_5_dysplasia` 版本；统一 prompt 强制 Stage 2 生成 root `dysplasia_assessment`，validator 按模式要求该 handoff，Stage 3 不将统一模式的 Dysplasia clue 丢弃为重复 Mandatory Task | 默认独立模式未改变；新增统一 prompt/config、Stage 2 强制字段测试与 Python 编译检查；未调用真实模型，统一模式需另行真实运行验证 |
| 2026-11-11 | 读取 `141417_692707005` 与 `141750_650611001` 历史真实 run，验证 Pipeline A/B 独立预算、共享 ROI identity、Morphology/Dysplasia 双状态、非法 Dysplasia 输出隔离及 high-grade clue 关联既有 Mandatory Task | [pipeline boundary replay audit](../../run/replay_pipeline_boundaries_20261111/validation.json)：无新模型调用；离线合同 39 项、完整严格 CI 当前组 232 通过；141417 历史产物标记为 split-budget 接入前旧合同，未伪装成新版本真实重跑 |
| 2026-11-11 | 对 `141750_650611001` 使用当前 split-budget、TaskIntent-aware batch selector、真实 DeepSeek + Qwen/PathReasoner LoRA + CONCH 重新完整推理；修正 shared morphology clue 的错误 Dysplasia 路由及 mixed-batch state persistence 后完成 v2 | [fresh batch intent run](../../run/real_141750_650611001_20261111_gpu_batch_intent_verified_v2/)：Morphology 8/8、Dysplasia 1/2、2 个 Planning round、8 action、Chief uncertain/final_label null；adapter 392/392 verified，服务关闭，未覆盖旧 run |
| 2026-11-11 | 为 `real_141750_650611001_20261111_gpu_batch_intent_verified_v2` 生成 A initial observation 图：原始全视野 WSI + H1 TA / H2 TVA / H3 HP | 来源 thumbnail/DSMIL seed hash、Top-3 顺序、3390×2064 PNG、1130×688 preview 和 SVG 文本核验通过；不显示未校准分数，不新增模型推理，run 产物未修改 |
| 2026-11-11 | 为 `real_141750_650611001_20261111_gpu_batch_intent_verified_v2` 生成 B differential planning 与 B0 round overview | B 主图来自 Round 000 保存 C01–C05 与真实 assessment specs；B0 展示 Round 000/002 的计划演化；PNG/preview/SVG/JSON 尺寸、顺序、来源 hash 和 no-model-input 边界核验通过 |
| 2026-11-12 | 将 A–E 固定为配置驱动生成流程，新增通用 `build_case_study.py`、病例配置和 `141750_650611001` 示例套件 | 配置驱动生成 5 个 SVG、PNG、preview、JSON 与 manifest；尺寸、SVG 解析、source hash、`new_model_calls=0` 检查通过；未调用模型或修改历史 run |
| 2026-11-11 | 固定 case-study 展示图制作规范：A/B/C 面板、逐 clue 实际流程、WSI 缩略图、展示 crop、SVG/PNG/preview、颜色语义、来源 hash、像素与坐标验证及禁止混写模型事实的文字边界 | 新增 [CASE_STUDY_FIGURE_STANDARD.md](../../artifacts/case_study/CASE_STUDY_FIGURE_STANDARD.md)；检查现有生成脚本、manifest/validation/provenance 与 README 本地链接，未新增模型调用或修改历史展示资产 |
| 2026-11-15 | Stage 5 direct 改为代码边界/计算 + DeepSeek 医学语义的受约束结构：新增 `DeepSeekDirectChiefAgent`、`DeepSeekChiefValidator` 和 `stage5_direct_chief.md`；过滤非 accepted/subtype evidence，以代码 readiness/confidence 为准，校验候选、诊断名称、支持/冲突证据和降级路径；`stage5_chief` 配置取代旧命名并保留兼容读取 | Python 3 编译检查通过；未调用真实 DeepSeek，未完成真实模型验证 |
| 2026-11-15 | Direct Chief 细化为代码授权诊断 + DeepSeek explanation-only：最终 label/confidence/readiness 保留代码权威；新增 `direct_chief_explanation_v2` claims、scope/finding/effect/CONCH/dysplasia 边界校验；解释失败与诊断 readiness 分离，trace 记录授权结论、解释状态、prompt hash、claims、review flags 和 validation failures | Stage 5 专项测试通过，Python 编译检查通过；未调用真实 DeepSeek，未完成真实模型验证 |
| 2026-11-16 | Direct 统一工作流增量改造：Direct 执行一次 Stage 2 full plan 与一次 batch evidence pass；统一配置启用 `standard_colorectal_dysplasia_v1` handoff、`model_only_research` acceptance 和 `stage5_chief`；Reviewer 支持 `free_morphology_observation` 动态线索，保留 profile/ROI/模型/provenance 硬校验；输出增加 code-derived research prediction | Python 编译检查通过；未调用真实模型，完整 Direct replay 与真实模型验证待执行 |
| 2026-11-16 | 统一 Dysplasia 计划增加固定 profile/四目标的确定性校验，Direct 配置启用 Stage 5 Chief；更新 Stage 2 标准 prompt 的统一 Dysplasia handoff 语义，保留独立 Pipeline B 兼容配置 | Stage 2/4/5 专项测试与 Python 编译检查通过；未调用真实模型 |
| 2026-11-16 | Stage 3 支持未注册的动态 morphology clue：保留 Reviewer、倍率、ROI、上下文和 provenance 硬校验，未知 feature 自动进入 `free_morphology_observation` generic profile；相关 Dysplasia clue 只合并为共享 assessment task，不映射到相似注册 feature | Stage 2/3/4 专项测试与 Python 编译检查通过；未调用真实模型 |
| 2026-11-16 | 明确 `model_only_research` 证据接受边界：仅在观察已通过 Stage 4 合同/来源/目标校验且未被拒绝时自动 accepted；human_review 模式恢复 pending + 人工审核；证据记录保存 policy、acceptance source、human_reviewed 和 validation status，运行 fingerprint/manifest 纳入接受策略 | Stage 5/Runtime 专项测试、Python 编译和 diff 检查通过；未调用真实模型 |
| 2026-11-16 | Direct Stage 5 固定为单次 planning/action batch/update；新增 code-derived `research_prediction` 与独立 `validated_decision`、`dysplasia_decision` 输出；未注册 clue 的 AssessmentResult 标记 `diagnostic_mapping_status=unmapped` 并保持非计分 | Stage 2/4/5/Runtime 专项测试、Python 编译和 diff 检查通过；未调用真实模型 |
| 2026-11-16 | 从 canonical `type` 标注和 Fold-5 DSMIL 11-class 预测中选择真实诊断为 HP、SSL、TSA 且 Top-1 分别为 USA、USA、SSL 的三个分歧病例 | [selection.json](../../artifacts/case_selection/20261116_hp_ssl_tsa_top1_disagreement/selection.json)：`140647_722242001` / `138300_744245006` / `700339 2`；WSI 路径、CSV SHA-256、fold_4 val 归属和未校准分数已记录；仅选片，未调用模型 |
| 2026-11-16 | Direct Chief 输入改为 `code_decision`、`subtype_evidence`、`dysplasia_evidence`、`research_policy` 四个只读区块；解释合同升级为 `stage5_direct_explanation_v3`，Validator 拒绝模型输出 final label/confidence，代码保留研究预测和 validated decision 权威 | Stage 5/Runtime 专项测试与 Python 编译检查通过；未调用真实模型 |
| 2026-11-16 | 重写 `stage5_direct_chief.md` 为 evidence-grounded research prediction explanation prompt：明确 `model_only_research` 非人工验证语义、局部/patch scope、unmapped clue、独立 Dysplasia 解释和 disagreement flag；继续保留 raw invocation/response | Prompt/Stage 5 编译与专项测试通过；未调用真实模型 |
| 2026-11-16 | 新增只读 Stage 5 contribution audit：从现有 Assessment EvidenceEffect、HypothesisState 和 Ledger snapshot 生成 contribution/reconciliation/ranking attribution，并对 accepted Dysplasia 与 leading subtype 记录 possible discordance flag；不重算或修改评分 | Python 编译检查通过；未调用模型，历史病例审计尚未执行 |
| 2026-11-16 | 新增 `subtype_dysplasia_consistency_v1` 确定性审查：仅对 accepted、adequate 的 HP + high-grade finding 生成 same-lesion / unknown-alignment / different-lesion review flag；不修改 subtype score、Dysplasia state 或 ranking，并将结果提供给 Direct Chief explanation context | Stage 5/Runtime 专项测试与 Python 编译检查通过；未调用模型 |
| 2026-11-16 | Direct Chief payload 增加 `contribution_audit_ref`、`ranking_attribution` 和 `subtype_dysplasia_consistency`；Validator 仅接受 runtime 已生成的 consistency flags，prompt 明确其 advisory、scope-aware、不可改变诊断或 stopping | Stage 5/Runtime 专项测试与 Python 编译检查通过；未调用模型 |
| 2026-11-16 | Stage 2 两份运行 prompt 增加 `ACTIVE HYPOTHESIS BOUNDARY`；validator 要求每个 executable clue 至少显式 discriminates 一个 active pair。支持/反对关系仍限于 active hypotheses，外部诊断只进 `additional_differentials`；统一 Dysplasia handoff 明确属于独立 assessment domain，不受 Top-3 限制 | Stage 2 专项 8 项通过，Python 编译和 diff 检查通过；未调用模型 |
| 2026-11-16 | 对 `real_141750_650611001_20261111_gpu_batch_intent_verified_v2` 与 `replay_141750_650611001_20261115_stage5_direct_final_v5` 做只读 contribution/consistency audit；两者 state、Ledger snapshot、evidence fingerprint 不同，未合并解释。原始 run H_HP=1.52 由 `straight_crypt_bases` +0.76 与 `surface_limited_serration` +0.76 组成；H_TA/H_TVA 贡献和每组 reconciliation 均匹配。原始 run high-grade Dysplasia 为 model-only、accepted、lesion scope 未明确，生成 `insufficient_lesion_alignment`；Direct replay H_TA 来自其独立 source state，Dysplasia 未评估，无跨域 flag | 派生审计见 `run/audit_*_20261116/`；未修改历史 run，未调用模型；完整 CI 尚待本次执行 |
| 2026-11-15 | 复用 `141750_650611001` unified Stage 1–4 结果执行最新 Stage 5：重新计算 evidence/ranking/readiness，并调用更新后的 `stage5_direct_chief.md` 生成 explanation-only 结果 | [Stage 5 replay final](../../run/replay_141750_650611001_20261115_stage5_direct_final_v5/summary.json)：Stage 1–4 新调用 0，Direct Chief 1 次，解释 `validated`；过滤 tissue-context 避免 11M-token payload，absent/not_identified 映射和多 witness claim 校验通过 |
| 2026-11-15 | 修正 Stage 5 Direct Chief 大 slide payload 与 claims 校验，并修复 batch state append 链；Stage 1–4 结果保持只读复用 | [Stage 5 replay final v5](../../run/replay_141750_650611001_20261115_stage5_direct_final_v5/summary.json)：Direct Chief explanation `validated`、7 条 accepted morphology/measurement evidence 输入、无 Stage 1–4 新调用；完整严格 CI 当前组 233 通过 |
| 2026-11-16 | 补充 GPU 实验可复现操作：环境与 CUDA linker、GPU/端口检查、CONCH 与 Qwen/PathReasoner 服务启动、392/392 adapter 验证、统一流程复制、Stage 5-only replay、进程组清理和结果核验 | 更新第 12 节；命令与 `launch_services.py`、`scripts/conch_roi_server.py`、`scripts/model_server.py` 的实际参数一致。本次只修改文档，未启动 GPU 服务、未调用 DeepSeek/Reviewer/CONCH、未重跑业务 CI |
| 2026-11-16 | 修复 Stage 3 20× child ROI 继承 5× coverage/suitability 的缺陷：基于实际 level-0 bbox 和 Mucosa mask 元数据计算 child mucosa/tissue/background fraction，QC 先于 CONCH/selector reranking；失败 child 不再因 ROI-ID 顺序进入 Reviewer，mandatory dysplasia 同样过滤 | `python3 -m compileall` 通过；当前环境未安装 pytest，未完成专项/完整 CI；未执行真实 C02 WSI 回归，历史 run 未修改 |
| 2026-11-16 | 修复 Basic ROI QC 对 Mask/Image 不一致的盲点：增加 materialized crop 的 image tissue、central tissue、border concentration 和 disagreement 记录；所有倍率统一执行，Pass 候选按质量与 suitability 排序后才使用 ROI ID tie-break；CONCH 继续只消费 QC 通过的 5× patch | Stage 3 11 项、CONCH/compositional 19 项通过；C02 replay 仅有 q00 实际 crop、工作区无可用原始 WSI，四 child 新 crop/contact sheet 与真实重选尚未完成；历史 run 未修改 |
| 2026-11-17 | Stage 4 增加 Registered / Dynamic morphology capability boundary：支持动态观察的 Reviewer 可接收未注册 Stage 2 clue；动态 request 携带 observation mode、clue、goal、morphological definition，继续执行真实图像、倍率、ROI 授权、provenance 和 diagnosis-free 输出校验；动态 additional finding 放宽固定 incidental allowlist，但 Stage 5 标记为 unmapped descriptive evidence，不自动计分 | 新增动态 request 合同测试 2 项；Reviewer/Stage 3/Stage 5 专项回归 88 项中 84 项通过，剩余 4 项为既有 human_review fixture 与当前 acceptance 配置不一致；未调用真实模型，未改写历史 run |
| 2026-11-17 | 对 `141750_650611001` 执行真实 Dynamic Reviewer smoke：复用真实 DeepSeek C03 morphology clue 和历史真实 WSI crop，重新构造 Dynamic request，执行 Basic provenance/QC 边界并调用 GPU Patho-R1 两次 | [smoke attempt 1](../../run/real_141750_650611001_20261117_dynamic_reviewer_smoke/smoke_summary.json)、[retry](../../run/real_141750_650611001_20261117_dynamic_reviewer_smoke_retry/smoke_summary.json)：两次均真实调用 Patho-R1，但模型输出含 `<think>`、诊断词且不符合 ReviewerObservationV1，严格校验后记录 `schema_validation` failure；未伪造 Stage 5 evidence，未宣称 `mapping_status=unmapped`，历史 run 未修改 |
| 2026-11-17 | 统一 Registered / Dynamic Reviewer 的 Patho-R1 prompt 边界：HTTP 服务请求现在携带与本地 Runner 相同的 JSON-only、无 `<think>`、无诊断词 system prompt；两条路径继续共用 Stage 4 `ReviewerObservationV1` 解析和校验 | 相关 Reviewer/动态/schema 测试 14 项通过，Python 编译通过；未重新调用真实模型，历史 smoke 产物保持原样 |
| 2026-11-17 | 在统一 prompt 生效后重试 `141750_650611001` Dynamic Reviewer smoke | [retry artifact](../../run/real_141750_650611001_20261117_dynamic_reviewer_smoke_retry/smoke_summary.json)：真实 Patho-R1 再次返回 `<think>`、诊断性文本、`Output` 包装和非合同字段；Stage 4 `schema_validation` failure，未进入 Stage 5，未生成或伪造 `mapping_status=unmapped` evidence |
| 2026-11-17 | Dynamic morphology 改用历史成功的 HTTP `/predict` + 已验证 QwenInference/LoRA adapter；HTTP request 增加 system prompt，服务端将其作为 system message，Stage 4 仍使用同一严格 ReviewerObservationV1 校验 | Registered C03 与 Dynamic C03 使用同一真实 ROI 完成 HTTP smoke；adapter `392/392` verified，model=`/data1/yuexin/Adenoma/models/Qwen2.5-VL-7B-Instruct`，effective adapter=`PathReasoner-R1_peft_253f5a37603abd21dab8`，GPU 服务已停止 |
| 2026-11-17 | 真实 HTTP Dynamic C03 端到端验证 | [Dynamic smoke](../../run/real_141750_650611001_20261117_http_dynamic_smoke/smoke_summary.json)：Stage 4 observation 合规，target=`basal_crypt_dilation_and_horizontal_growth`，Stage 5 Ledger 1 条，`mapping_status=unmapped`、`evidence_kind=descriptive_morphology`，保留 request/response/image hash/model provenance；[Registered 对照](../../run/real_141750_650611001_20261117_http_registered_smoke/smoke_summary.json)：同 ROI、2 条 registered evidence，`mapping_status=registered` |
| 2026-11-17 | 按当前默认 Unified + Direct AgentFlow 尝试对 `141750_650611001` 做 GPU 0/3 真实实验；CONCH 使用 GPU 3，Qwen/PathReasoner 使用 GPU 0、3，启动后 adapter 通过 392/392 校验 | [实验摘要](../../run/real_141750_650611001_20261117_current_gpu03/summary.json)：Stage 2 第一次输出截断，第二次缺少 `standard_colorectal_dysplasia_v1` handoff，合同校验后停止；未执行 Reviewer/CONCH action，Chief uncertain、无 final label；服务已清理，未伪造证据 |
| 2026-11-16 | 修复通过 QC 的初始 child 仍提前返回、跳过同 parent 高质量 sibling 重选的问题；Stage 3 现在在所有 child 通过时也执行 central/image tissue、suitability 后的 replacement | Stage 3 focused QC regression 与 C02 retrieval replay 复核；历史真实 run 未修改 |

| 2026-11-17 | Stage 5 自动合同接受与无固定 mapping 的 Chief research evidence assessment；代码按 active Ledger 重算互斥 effect，保留 subtype/dysplasia 隔离与单轮停止；解释失败不覆盖代码预测 | 新增 16 项离线合同；最终联合 310 passed/16 warnings、无失败/跳过；历史只读回放 24,359 条记录、两次重算一致、source hash 未变；未调用 GPU/付费模型，历史 run 未改写；详情见第 8/12/13 节 |

| 2026-11-17 | 将默认 `runtime_v2.yaml` 切换为 Unified + Direct：统一 prompt/handoff、独立 screening 关闭、Dysplasia 独立预算 0、动态 clue、model_only_research acceptance、Stage 5 Chief 和 single-pass 输出；同步模式快照注释与主流程说明 | 默认配置/统一快照关键策略一致性和无模型 Runtime 装配通过，服务入口 4 项 unittest 通过；未启动服务或调用模型，未执行新默认真实 WSI 全流程；Stage 3 selector 仍需显式注入，历史 run 未修改 |

| 2026-11-17 | 普通 Stage 2 clue 默认统一 MorphologyReviewer；移除 dynamic profile 疾病候选/倍率/context 合并，显式要求传递及授权兼容；Stage 5 精确映射与 unmapped 分离，严格 JSON 不补造关键输出字段 | 新合同 7 通过；合并专项 21 项（18 通过/3 跳过）、Stage 3 11 通过、compiler/assessment 17 通过；较广回归失败及环境缺依赖见第 13 节；无新模型调用、无历史 run 修改 |

| 2026-11-17 | 修复 Reviewer 审查六项缺口：目标来源/映射资格、用途显式传递、context 空间/QC、本地后端拒绝 context、真实图像内容校验和跨字段 diagnosis-free 拒绝 | 统一 14、Stage 4 20、Stage 3 11 通过；schema/backend/compiler 16 项中 13 通过/3 跳过；Stage 5 与旧 CONCH fixture 未通过范围详见第 13 节；无模型调用/历史 run 修改 |

<a id="source-index"></a>
## 16. 原文档整合索引

当前事实以上述正文为准。整合前原文在 [归档包](archive/20261110_before_consolidation.tar.gz) 内按原相对路径保存，含两份 prompt 快照，见 [SHA-256 清单](archive/20261110_manifest.json)。

| 原文件 | 当前维护位置 / 处理 |
| --- | --- |
| README.md | 重写为唯一维护文档，保留入口与命令 |
| module_classification.md | 第 2–10、14 节，替换建议目录和过时状态 |
| module_relationships.md | 第 2–3、6–7、10–11 节，校准普通服务接入 |
| hypothesis_generation.md | 第 4 节，默认不生成旧 discriminators |
| stage_refactoring_plan.md | 第 2–3、14 节，B–E 完成，F/G 跟踪 |
| stage_refactoring_implementation_20261110.md | 第 3、7、11、13–14 节，旧版本标历史 |
| mucosa_extractor_audit.md | 第 6 节，上游、artifact、坐标与来源 |
| mucosa_stage3_migration_report.md | 第 6、13–14 节，adapter/取样/生产边界 |
| dysplasia_mandatory_assessment.md | 第 1、9–11 节，启用配置、审核、解释、投影 |
| stage5_assessment_pipeline.md | 第 8、11、13 节，完整评估语义和恢复验收 |
| stage5_validation_report_20261109.md | 第 13 节，历史回归与失败路径 |
| prompts/differential_diagnosis_planner.md | 原路径保留；第 5、12、15 节维护使用合同 |
| prompts/retrieval_strategy_compiler.md | 原路径保留；第 6、12、15 节维护使用合同 |

### Stage 5 自动证据处理（2026-11-17）

默认 `runtime_v2.yaml` 使用 `evidence_review.mode=automated`：通过 Stage 4/5 合同、来源、图像与身份校验的观察自动保存为 `accepted_automated`，无既有 mapping 的合法动态观察保存为 `accepted_unmapped`；合同失败保存 `rejected_contract`，不进入聚合。历史 `pending`/`accepted` 字段仍兼容读取。Stage 5 不以 JSON 可解析作为接受条件，严格拒绝包装文本、`<think>`、诊断词、身份/范围不一致和缺失 provenance。

Stage 5 每次从 active Ledger 重新执行 normalization、correction/supersede、去重、分组、聚合与排序；`EvidenceRecord → AssessmentResult → EvidenceEffect → HypothesisState` 是唯一诊断更新链路。固定 mapping 与 Chief inferred mapping 互斥；动态 unmapped 证据可由 Chief 生成结构化 research assessment，但只有经过代码校验的 `chief_inferred` effect 才能参与研究性更新，贡献使用版本化 policy，临床校准状态保持 unavailable。Chief evidence assessment 与后续 explanation-only 输出分离，后者不能修改 label、effect、ranking、confidence 或停止状态。Subtype 与 Dysplasia evidence group 继续隔离，CONCH hierarchical ratio 保持独立 patch-count measurement 路径。

本次专项离线验证结果见第 13 节；未启动 GPU/付费模型，未迁移或改写历史 run；默认 Direct 仍一次规划、一次 action batch、一次更新后直接停止。

### 2026-11-17 固定 CONCH hierarchical ratio 整合

Stage 3 对适用的结构组成 `COMPOSITIONAL_RATIO` 请求解析并携带 `protocol_id=conch_hierarchical_architecture_v1`；Stage 4 Runtime dispatcher 与独立 all-patch tool 共用冻结分层实现。对全部 QC 合格 canonical source patches，Serrated gate 使用固定三原型 score 的 softmax `p_serrated`，阈值固定为 `>=0.85`；通过 gate 的 patch 直接输出 `architecture_label=serrated`，其余才进入固定 Tubular/Villous 二分类。成功逐 patch 结果只允许 `serrated/tubular/villous`，失败独立记录阶段和原因；不会把非法或缺失分数默认为 conventional。

Stage 5 保存 `evidence_type=conch_compositional_ratio` 的完整 measurement，新增 `protocol_id/schema_version`、三类 counts、`proportions_all_classified`、`conventional_internal_proportions`、coverage 和 `measurement_basis=patch_count_fraction`。全体 Villous 与 Conventional 子集 Villous 使用不同字段；`N_C=0` 为 `not_applicable`，`N=0` 返回无有效测量且不入账。该协议的 diagnostic scoring status 固定为 `unmapped`，不会沿用旧 `villous_architecture` scalar 评分或把 gate 标签提升为诊断；固定规则不把该 measurement 当作诊断支持；新策略仅允许已验证的 `chief_inferred` research effect 进入研究排序，不授予正式诊断或校准状态。缓存 fingerprint 绑定协议、阈值、原型配置、权重、预处理、图像 hash、有序 patch 集与 scope，同协议跨 clue 复用一次测量。

离线验证：新增 `tests/agentflow/test_hierarchical_composition.py` 覆盖阈值边界、分支、失败/空输入、统计分母、QC coverage、缓存隔离及历史分数回放；既有 hierarchical、Stage 4、Stage 5 和 Runtime reuse 合同测试通过（本次合计 70 passed；其中新增协议测试 15 项，含历史 CSV replay）。另运行 ROI / Reviewer schema / Patho-R1 backend 回归：16 passed、3 skipped；跳过项未被宣称为真实模型验证。未进行新的 GPU/付费模型调用；真实模型验证边界仍限于既有 `run/conch_hierarchical_architecture_20261116` 历史回放和已冻结 checkpoint/prototype provenance。


### 2026-11-17 流程错配修正

复核后修正了七处上下游合同问题：Stage 2 只有明确 ratio/比例/组成语义才生成 `COMPOSITIONAL_RATIO`，普通 focal architecture clue 保持 `FOCAL_PRESENCE`；Stage 3 ratio action 不再被 focal child QC anchor 阻断；canonical patch 准备支持空集合和单 patch preparation failure，并把 QC coverage 传入 Stage 4。

Runtime 配置新增 hierarchical checkpoint/device，Stage 4 使用同一冻结 scorer；inference fingerprint 绑定该执行身份。Stage 5 在入账和 cache reuse 前严格校验 schema、逐 patch label、counts、两套比例、失败记录与 coverage；空测量不入账。hierarchical assessment 的固定 mapping 保持 `diagnostic_valid=false` 和明确 unmapped 状态；新 Chief research 解释路径另行生成可追溯的研究 effect。Chief 同时检查 claims 及顶层 supporting/conflicting evidence IDs，禁止把 patch measurement提升为诊断支持。多 measurement 聚合只保留被选代表及其 provenance，并记录排除的 measurement IDs。

修正后新增 14 项边界回归（协议测试共 29 项），与历史回放、Stage 3/4/5、Runtime reuse 和 Reviewer schema 联合验证；最终联合验证结果：**100 passed、3 skipped**；跳过项不计为模型验证。已有一项第三方依赖弃用警告。未启动 GPU/付费模型实验。

### 2026-11-17 持续测试与失败恢复修正

本轮先新增失败用例再修改实现。修正 partial measurement 被自动复用、跨 slide 同名 patch 被去重、冻结 provenance 未校验，以及模型原型初始化失败后无法恢复的问题。partial 现在重新执行完整输入集；相同 inference key 的新测量通过既有 supersession 合同替代活动旧测量，历史 Ledger 原文不变。仅 complete 结果允许跨 clue 自动复用。

测量 scope 现在通过 spec 携带 `scope={kind: case|slide|lesion, ...}`，纳入 v4 inference fingerprint、provenance 和聚合身份；未指定时按 anchor lesion ID 或 case 解析，lesion/slide 成员身份不可确定时明确失败，不猜测归属。canonical 去重和记录校验采用 `(slide_id, patch_id)`，保留原 patch_id。Runtime 准备 ratio 输入时重新取得 canonical image QC 结果，避免只在 selector 局部更新 QC、实际执行却仍使用原始候选的问题。

扩大回归还发现 `ratio` 子串误匹配 `serration/maturation`，已改为完整词匹配；不兼容 ratio 目标不再阻断 Stage 3 请求适配，但 Stage 4 仍明确拒绝无适配协议的执行。Dysplasia planning 的公共验证移入 contracts，保留旧导出；明确独立且无亚型关系的 dysplasia clue 可保留空关系，不改写原计划。Reviewer registry schema 补齐现有 MorphologyReviewer 的动态 allowlist、上下文角色和七 reviewer 兼容，注册 feature 路径继续要求非空 allowlist。部分旧控制面测试改用实际可读、带内容 hash 的合成 raster fixture，生产图像校验未放宽；诊断 scope 不充分的旧测试改为验证“review 与 label projection 不得强制产生 final”。

验证环境：最初 `/opt/conda/bin/python` 缺少现代 jsonschema/torch/fastapi，只能运行部分离线测试；最终使用现有 Patho-R1 Python 3.10 环境，pytest 临时安装于 `/tmp/adenoma_agentflow_pytest`，`CUDA_VISIBLE_DEVICES=''`，并显式设置该环境 nvjitlink/cusparse 动态库搜索路径。未启动模型服务、GPU 推理或付费调用。历史 CSV replay 只证明已有分数的路由一致，原型初始化恢复使用 mock 验证，不解释为真实模型效果验证。最终联合验证：**309 passed、16 warnings、无失败/跳过**。覆盖 `tests/agentflow`、全部 `test_agentflow_v2*.py`、clue/Mucosa/Stage 3 compiler、Reviewer schema/Patho-R1 backend 和冻结 hierarchical 回放；警告为既有 Pydantic、jsonschema 和 SWIG 弃用提示。

### 2026-11-17 Stage 2 unified Dysplasia prompt/重试对齐

本次修复的根因是 unified 运行 prompt 的正文和 JSON 示例未声明固定 `assessment_profile`，而 unified validator 已要求 `standard_colorectal_dysplasia_v1`；历史 attempt_02 因此按合同正确拒绝，未对历史 run 做回写。统一 prompt 现在明确唯一根 `dysplasia_assessment`、固定 profile、四个完整目标、四个具体可检索描述、重要鉴别及其 handoff 边界；Dysplasia 不受 subtype Top-3 限制，普通 morphology clue 仍受 active hypothesis 边界限制。独立 Pipeline B 保留原兼容职责。

PlanningAgent 仍最多两次尝试且不新增 Stage 2–5 业务循环。每次 attempt 保存实际 request、响应和 validation；重试保持原 system prompt/PlanningContext，并只追加上一轮真实的截断、解析或 validator 错误，要求完整单 JSON。`messages_sha256` 按该次实际消息计算，原始响应不修补、不自动补 profile。生成参数沿用现有 backend 映射（`max_new_tokens` → API `max_tokens`、JSON mode、当前 reasoning 配置），未宣称可保证真实模型不截断。

离线验证覆盖 prompt/profile/四目标合同、缺失或错误 profile、缺失目标、length 与 profile 缺失反馈、请求 hash 和原文保留；仅只读检查 `real_141750_650611001_20261117_current_gpu03`，未启动 GPU、未调用付费模型、未重跑 WSI。真实模型重试和端到端行为仍待单独验证。

### 当前默认流程 GPU 实验（2026-11-17）

在 GPU 0/3 可用显存上对 `141750_650611001` 运行当前 Unified + Direct，复用冻结 Fold-5 DSMIL seed 和既有 Mucosa bundle，重新裁图并调用真实模型。第一目录 `current_gpu03_retry` 因实验 selector 显式传入 `termination_status=None` 停止；修正为 `continue` 后在新目录运行，保留原目录。

[实验摘要](../../run/real_141750_650611001_20261117_current_gpu03_retry_v2/summary.json)：adapter 392/392 verified，1 次 planning、1232 ROI、5 action（1 个 CONCH ratio、4 个 Reviewer observation），服务已关闭。Chief uncertain、final_label null；Chief explanation generation_failed，manifest termination_status 仍为 continue；Unified root Dysplasia handoff 未形成已执行的独立观察，保持 unassessed。上述运行完成与诊断完成分别记录，未以初始 Top-1 或截断解释补造最终结论。本次使用实验目录中的显式 batch selector，未修改核心代码或重跑业务 CI。

### 2026-11-18 Stage 5 Chief 生成、Unified Dysplasia handoff 与 Direct 状态修复

本次真实实验暴露的三个执行问题已在规范源码修复。`ChiefEvidenceAssessor` 与 explanation-only Chief 分别使用 8,000 与 6,000 `max_new_tokens` 默认预算，均最多两次独立请求；每次保存 request/messages hash、generation config、原始 completion、usage/finish reason、model output 与 validation。length、解析或合同失败会把实际错误反馈到下一次请求；两次失败保存失败结果并按 Direct single-pass 结束，不缓存失败结果。输入只保留去重 assessment、候选身份/名称、必要 evidence 摘要、scope/quality/protocol 与 hash 引用，禁止发送完整 WSI、图像字节、逐 patch provenance 和预期支持方向。成功结果仍由代码校验后按版本化 research policy 生成 `chief_inferred` effect；固定 mapping、neutral/insufficient、去重、supersede 和校准门槛保持原语义。

Unified 模式现在把 root `/dysplasia_assessment` 在 Stage 2 之后转为同批 `DysplasiaReviewer` task，复用固定 20× 主图 + 10× architecture context、QC、图像准备和 `dysplasia_evidence` 入账路径。该任务在统一 single-pass 的 `morphology_max_actions` 中预留最多一个 action，不使用旧 `dysplasia_max_actions` 作为统一开关；预算、ROI、context 或模型不足会保存 `blocked`/`failed` 及原因。输出增加 `dysplasia/unified_handoff.json` 与 assessment audit；完成一次调用只表示 reviewed tissue 的一次筛查，不代表全片完成或自动产生 grade，subtype observation 不能替代 Dysplasia assessment。

Direct 收尾现在单独记录 workflow execution、research prediction、validated decision、explanation 和 Dysplasia 状态；执行完成后不会继续发布 `termination_status=continue`，无充分证据或 Chief 失败时使用 `unresolved_stop` / `completed_with_limitations` 语义。新增 `scripts/replay_agentflow_stage5_offline.py` 只读回放入口，synthetic Chief 明确标注，不写历史 run、不补造 Dysplasia observation。

离线验证：Stage 5 原有 91 项通过；AgentFlow runtime/stage 联合回归 256 项通过、14 项既有依赖警告（配置动态库路径后 torch 收集问题已解决）；新增 synthetic retry、失败不缓存、统一 handoff budget 与 Direct 状态测试通过。未启动 GPU、未调用付费模型、未重跑真实 WSI。后续最小真实验证为：先用新目录重放 Stage 5 并观察两次 Chief request/validation，再对同一病例补做实际 Dysplasia handoff；Stage 1–4 产物、adapter 与 Mucosa bundle 可复用，Chief 与 Dysplasia observation 需要新调用。

离线真实产物派生回放保存在 `run/offline_stage5_retry_fix_20261118_v2/`：source hash 全量核对未变，两次 effect 重算一致；Chief 为 synthetic insufficient，非真实模型验证。回放排除 routing-only tissue context，只消费既有 Reviewer/ratio 观察，不补造 Dysplasia。首次未过滤 routing 的回放因归一化全量重叠比较耗时中断，目录保留。真实预算有效性、Dysplasia ROI/context 可用性及四目标实际结果仍需真实调用确认；未保证排名变化、正确诊断或非空 final_label。

### 2026-11-18 空闲 GPU 真实实验

[实验摘要](../../run/real_141750_650611001_20261118_idle_gpu03/summary.json)：在启动前确认空闲的 GPU 0（Reviewer）和 GPU 3（CONCH）运行 `141750_650611001` 当前 Unified + Direct，adapter 392/392 verified，复用冻结 DSMIL seed/Mucosa bundle，新 DeepSeek planning、真实 WSI crop、1 个 ratio 和 3 个普通 Reviewer observation。Unified Dysplasia 实际消耗 1 action，但返回未覆盖全部请求特征，严格记为 failed/unassessed，未形成有效 Dysplasia Evidence。Chief explanation 经两次尝试后 validated，研究首位为 H_TVA；最终 uncertain、final_label null，Direct 正常记录 unresolved_stop/single_pass_completed；服务已清理。

此前 `20261118_current_gpu03` 两次 Stage 2 返回分别将 context_requirements 放在 clue 顶层及增加 retrieval_description_note，严格拒绝；`current_gpu03_retry` 因共享显存变化在加载时 OOM，均保留日志。为避免字段错位，在运行 prompt 增加五字段穷举、禁止额外 note/null 字段及 context_requirements 嵌套位置说明；未修补模型返回或放宽 validator。最终实验使用独立目录中的显式 batch selector，未修改核心逻辑或重跑业务 CI，研究排序变化不表示临床诊断完成。

### 2026-11-18 Presence-only Unified 真实重跑

[实验摘要](../../run/real_141750_650611001_20261118_presence_gpu03/summary.json)：使用可用 GPU 0/3 运行当前 `standard_colorectal_dysplasia_presence_v1` Unified + Direct；adapter 通过 392/392 校验，1 次 planning、1232 ROI、5 个 subtype action、1 个 Dysplasia presence action、1 个 CONCH ratio 和 4 个 Reviewer observation。Dysplasia presence 合规返回 `absent`，仅限 reviewed tissue，grade/extent 保持未评估。研究首位为 H_TVA，Dysplasia state 为 resolved；Chief explanation 本轮生成失败，最终 `uncertain`、`final_label=null`，终止为 `unresolved_stop/single_pass_completed`。服务已清理，未将局部 absent 推广为全片阴性。


### 2026-11-18 Unified Dysplasia presence-only 默认协议

默认 Unified handoff 已从四目标协议切换为 `standard_colorectal_dysplasia_presence_v1`：task profile 为 `dysplasia_presence_screening`，`assessment_targets` 恰好为 `["dysplasia_presence"]`，请求与观察必须恰好有一个目标。合法状态是 `present`、`absent`、`uncertain`、`not_evaluable`。20× 主 ROI、10× parent context、真实图像 hash、QC、来源指针 `/dysplasia_assessment`、`dysplasia_evidence` 分组和现有 single-pass 预算保持不变。

Presence 只回答已观察 ROI 内是否存在支持 Dysplasia 的形态。`absent` 投影为 `absent_in_reviewed_tissue`，不扩展为全片阴性；`uncertain` 与 `not_evaluable` 不满足证据充分性。无 ROI、预算不足、调用失败或合同失败保持 `blocked`/`failed` + `unassessed`，不会伪造 `not_evaluable` 观察。模型成功返回 `not_evaluable` 才进入观察记录。grade、high-grade focus、reactive/regenerative differential、Dysplasia extent、D 后缀和最终标签均不从 presence 推导，`grade_status=not_assessed`、`extent_status=not_quantified`。Subtype evidence score 不受 Dysplasia presence 更新影响。

### 2026-11-23 Stage 5 Presence 校验、投影与失败审计修正

Chief Presence validator 改为对结构化目标、证据 feature/status/scope 和原始观察逐项校验；对 `does not establish whole-slide absence`、`grade was not assessed`、`cannot determine high-grade dysplasia` 等有限限制表达只移除规范化限制短语后继续检查同一字段，因此混合句中的真实越界断言仍会被拒绝。全片阴性、擅自分级或 D/extent 声明继续拒绝，报告包含 claim JSON pointer 和 evidence/status/scope 对照。局部 Presence 的 `absent_in_reviewed_tissue` 不再自动满足或冲突 H_TA/H_TVA 等候选要求；没有 lesion alignment 或候选关联规则时一致性为 `indeterminate/unresolved`，同一 ROI 的 present/absent 冲突仍保留，不同 ROI 差异不视为逻辑冲突。该投影不改 subtype 分数、研究排序或正式授权门槛。

Chief attempt 现在分别记录 transport/model、incomplete generation、JSON parse、structured validation 和 validated explanation；校验失败保持 `validation_failed`，不会被异常分支覆盖为 `generation_failed`。每次 attempt 保存 finish reason、usage、generation config、response hash、解析状态、完整 validation report、错误 pointer/code 和 retry reason；Direct summary/Chief payload 同步保留 validation details。Direct readiness 对未配置 evaluator 明确记录 `evidence_queue_evaluator_not_configured`（并保持 Condition 2 未满足），不把未执行队列或缺少校准器改写为已验证/可授权。

离线验证：`tests/agentflow/stage5` 与 runtime 相关回归在无 GPU 环境通过 **172 passed、12 warnings**（另有既有 qwen/torch 动态库收集问题，未计入结果）。历史 `run/real_141750_650611001_20261118_presence_gpu03/` 只读回放派生结果保存于 `run/presence_protocol_replay_20261123_v3/`，源文件 hash 保持不变；第一次 explanation 现通过，第二次仍因 `/claims/8/observed_finding` 将实际 `present` 写成 `uncertain` 而拒绝。未启动模型、未重跑 WSI、未修改历史 run；真实模型验证边界仍限于上述历史输入的只读回放。

旧 `standard_colorectal_dysplasia_v1`、`mandatory_dysplasia_screening` 和四目标解释路径只在显式兼容模式使用；新旧 task identity、profile provenance 和缓存身份隔离，历史四目标失败产物不重新解释。Chief 在新 profile 下只解释 presence、scope、evaluability 和限制，拒绝 grade、high-grade、extent、全片阴性及最终标签声明。

离线验证：新增 presence 合同、四状态解释、单目标请求、缺失/重复/额外 grade 拒绝、无 ROI/调用失败区分、subtype score 不变、Chief 越界拒绝及协议缓存隔离测试；当前 AgentFlow 联合回归 **345 passed、16 warnings**。未启动 GPU、未调用付费模型、未重跑历史 WSI；`run/real_141750_650611001_20261118_idle_gpu03/` 旧四目标失败仅作只读失败参考。后续最小真实验证是复用 Stage 1–4/adapter/Mucosa 产物，以新目录重新执行一次 Stage 2 presence handoff 与单目标 Dysplasia observation，再检查 Stage 5 projection 和 Direct 收尾状态。

协议兼容：ReviewerObservationV1 wire schema 保持版本，新增 profile-specific 条件；`MandatoryAssessmentTask` 在 `dysplasia_assessment_v1` 中添加可选 profile/presence/scope/grade_status/extent_status 字段，缺省 profile 为旧四目标，历史记录不会自动转为 presence。新 profile 绑定 task identity，跨协议恢复显式拒绝并要求新输出目录。Unified 成功取证会在同批更新前同步账本状态，避免将成功 Dysplasia 入账后的 snapshot 与旧 state 混用。

复现本次离线验证（仓库根目录）：

```bash
PYTHONPATH=src:tests .venvs/zero-shot-v1/bin/python -m pytest -q tests/agentflow/stage5 tests/agentflow/runtime tests/test_agentflow_v2_runtime.py --ignore=tests/agentflow/runtime/test_qwen_adapter.py
PYTHONPATH=src .venvs/zero-shot-v1/bin/python scripts/replay_agentflow_presence_validation.py run/real_141750_650611001_20261118_presence_gpu03 run/presence_protocol_replay_NEW
```

回放必须使用新目录；逐 attempt 读取自己的 request（第二次的 retry 消息不替代原 user payload），逐 claim 比较实际 Ledger 原始状态、聚合状态与 Chief 投影，保存全量源 hash，不使用 latest state 解释旧 snapshot，不重新计算或预设 Top-1。当前 `acquisition_policy_id=null` 时 readiness 另列 `acquisition_policy_not_configured`；selector evaluator 若已注入仍按既有入口调用并验证，未配置则 priority trace 明确记录 evaluator_not_configured。缺校准器仍 confidence unavailable、validated decision unavailable，workflow completed 和 research prediction available 不改变这两个门槛。


### 2026-11-25 Stage 3 focal cosine 排名修正与离线验证

实现与协议见第 6 节。离线 mock 合同及 Stage 3 compiler / assessment、Stage 5 和 runtime 联合回归：**203 passed、12 warnings**；Python 编译检查通过。命令：

```bash
PYTHONPATH=src:tests .venvs/zero-shot-v1/bin/python -m pytest -q tests/agentflow/stage3 tests/test_agentflow_stage3_compiler.py tests/test_agentflow_clue_assessment.py tests/agentflow/stage5 tests/agentflow/runtime --ignore=tests/agentflow/runtime/test_qwen_adapter.py --disable-warnings
```

新增 mock focal 测试验证低 quality 高 similarity 胜出、QC fail 排除、查询独立/同图复用、跨倍率、metadata 后调用、ratio 路由不变、失败无 fallback、分批/乱序/非法 ID/非有限分数、确定性 tie。控制流测试显式安装 mock CONCH 与 QC fixture。未启动 GPU、付费模型或真实 WSI；不是实际 CONCH 质量验证。qwen adapter 不在本次收集范围。未增加最终排名缓存，因此缓存跨查询/模型复用不发生；真实模型 embedding/预处理数值验证尚未执行。

后续最小真实验证：经授权在新目录启动冻结 checkpoint 的更新 CONCH 服务；复用已有只读图像/QC 产物，选两个不同 Stage 2 focal 查询和跨请求倍率的合格候选（包括相同图），各执行一次 `/rank_focal`，核查 hash、模型/协议身份、原始 cosine、ID 映射、全局排序与共享来源；补一次独立 Dysplasia handoff 检索，检查 20×/10× context。无需重跑 WSI 或 Stage 2–5 业务循环。

### 2026-11-25 单次循环 Top-3 研究输出策略

默认 Direct / Unified 流程现在使用 `single_pass_top3_research_v1`。Stage 1 合法 seed 冻结为 `initial_top3_ids` 与 `initial_top3_order`，Stage 5 只在这三个候选内按既有 active Ledger / 合法 EvidenceEffect 重排；无有效贡献保持初始顺序并标记 `selection_source=initial_ranking`。研究输出在代码排序后生成，`final_label_status=research_single_pass`、`research_prediction` 明确记录初始/当前 Top-3、initial_top1、final_top1、是否改变及证据来源，未校准分数不作为概率。缺少合法三项初始候选属于输入合同失败，不补造标签。

`validated_decision` 独立保存校准、充分性、queue、Dysplasia 和授权检查；这些检查失败只进入 `limitations`，不清空研究标签、不启动下一轮规划、不等待人工。顶层 `workflow_execution_status`、研究完成、validated decision、Dysplasia 与 Chief explanation 状态分开保存。Chief evidence assessment 仍只能产生经合同校验的研究 effect；Chief explanation 在代码结果持久化后执行，失败分类不覆盖研究结果。旧运行不迁移，策略指纹和恢复身份包含 output policy。

标签空间迁移：新策略 final_label 使用已有 HypothesisState.subtype 的规范七类编码（如 `tubulovillous_adenoma`），不是旧含 Dysplasia/D 后缀的 dataset validated label；必须与 output_policy/final_label_status 一起消费。旧策略可显式配置 `legacy_validated_v1`；新旧策略禁止互相恢复。服务/CLI 经公共 bootstrap/factory 读取配置并序列化 ChiefDecision，manifest 保存策略及独立 validated 状态。

离线验证：Stage 5/runtime 及 v2 runtime 联合回归 **173 passed、12 warnings**，已更新旧空标签断言以检查研究标签及独立 validated unavailable；Python 编译通过。新增候选边界、无贡献、真实初始 Top-1/变化归因测试。既有测试覆盖 Presence 范围/语义拒绝、重试分类、correction/reuse 与单次规划。

只读回放 `run/single_pass_top3_replay_20261125_run03/` 绑定首个真实 state `STATE_141750_650611001_000000`、历史 snapshot、原始文件 hash 和 ranking policy hash，源文件校验未变。初始顺序 H_TA/H_TVA/H_HP；保留历史合法 effects 的投影为 H_TVA/H_HP/H_TA，研究标签 `tubulovillous_adenoma`，初始/最终 Top-1 确实不同。独立 fixed-rule-only 重算没有有效贡献，因此返回初始 H_TA，标签 `tubular_adenoma`，明确 no_effective_evidence_update；该重算未声称复现 Chief 推断。回放入口 `scripts/replay_agentflow_research_output.py SOURCE NEW_OUTPUT`，不使用最终状态冒充初始状态。先前 run01/run02 全量 Ledger 重算因 routing-only 记录代价中断，保留目录，run03 仅重算诊断相关记录。

Chief 原始响应回放 `run/single_pass_top3_chief_replay_20261125_run01/`：attempt 01 validated；attempt 02 在 `/claims/8/observed_finding` 将原始 present 改为 uncertain，继续 validation_failed。报告保存 evidence ID 与具体错误。局部 Dysplasia absent 保持 reviewed_tissue、grade not_assessed、extent not_quantified；无校准、queue 未评估、充分性/范围不足仍限制 validated decision。研究输出不受这些条件或解释失败阻断。

未启动 GPU、未调用付费模型、未重跑 WSI；上述是离线合同和历史回放，不是新模型验证。该研究标签不等同于临床验证诊断。


### 2026-11-25 Stage 3/4 replay 报告整理（只读产物核对）

已按用户要求为 `run/replay_141750_650611001_20261125_stage3_stage5_v3/` 生成 [Stage 3/4 HTML 报告](../../run/replay_141750_650611001_20261125_stage3_stage5_v3/report/evidence_report.html)，附完整检索 trace 与验证 JSON；它是实验产物展示，不是平行项目维护说明。Stage 1/2 沿用 `real_141750_650611001_20261118_presence_gpu03`，parsed_plan 逐字段一致。C03/C04/C05 的真实 CONCH cosine 检索分别选择 20× r00011_c00007_q02、20× r00009_c00022_q00、5× r00012_c00005，排序候选数分别为 782、782、342；本次不再共用旧实验的同一 10× 图。

截至本次核对，运行按用户要求暂停，只有一份 DysplasiaReviewer 请求/观察落盘（20× r00010_c00017_q02 + 10× parent；presence=uncertain、evaluability=limited）；C03–C05 没有已保存 VLM 描述，Stage 5 未开始，不能继承旧实验的贡献分、TVA 研究排名或 Chief 状态。脚本配置复用旧 ratio、禁止新推理，但暂停摘要列出的本地 `retrieval/conch_ratio/A_CURRENT_C01.json` 实际不存在，报告已标明此恢复输入差异。supervisor 的 -15 与用户 SIGTERM 暂停相符，不作为模型失败证明。

报告离线验证：3 条 focal 的 query/action/ROI/Top-1 score 对齐；19 张展示图片计算 SHA-256（具备原始 hash 的选中图及 VLM 输入逐项匹配）；本地报告链接存在性检查通过。未重新调用模型、未重裁 WSI、未恢复实验、未执行 Stage 5；该报告不构成完整端到端或诊断效果验证。

### 2026-11-28 PathAgent 十一类 baseline 前置验证（未完成）

用户确认使用现有十一类 baseline 的 4104 条 evaluation_labels.jsonl。产物 `artifacts/baselines/pathagent_11class_single_v2/` 与旧 GPU0/3 单例隔离。`scripts/validate_pathagent_shared_gpu.py` 显式复用历史 device map，Qwen GPU0–1、PLIP GPU0、Patho GPU2–5；真实裁图编码、Patho生成、Qwen JSON通过，无OOM/offload。allocated峰值4430.8/3882.8/3263.3/4489.1/4489.1/3747.7 MiB。128 token仅用于前置检查。

实际边界：仅实现并执行独立GPU前置检查，已精确匹配固定清单中的 4104/4104 个 WSI（使用 inference_manifest 的 dataset_id+slide_id 精确连接，见 `wsi_manifest.jsonl` 和 `input_audit.json`）。仍未完成正式 runner、同进程门槛、真实单病例导航、恢复校验及 PathAgent 专用 patch/描述/PLIP feature 生成；正式病例0/4104，未运行4104，未观察病例失败；指标不可用。目录配置未完全冻结，不能用于正式断点恢复。历史运行、上游源码和权重保持原样，未执行其他baseline。剩余工作详见产物summary.md。

### 2026-11-28 PathAgent 十一类正式 runner 执行阻塞

新增隔离入口 `scripts/run_pathagent_11class.py`，实现固定输入/标签指纹、显式六卡同进程门槛、已验证 iSyntax level-0 读取、4096 网格组织筛选、PLIP 特征、Patho-R1 描述、Qwen 汇总、最多 5 轮检索与 zoom/fallback、原始调用和恢复哈希记录。正式运行输出目录为 `artifacts/baselines/pathagent_11class_single_v2/run_20261128_v1/`。

实际执行在模型加载前停止：固定 4104 条 `evaluation_labels.jsonl` 中 4020 条标签合法，84 条为 `class_id/class_code=null`，状态 `label_conflict`，原因 `xlsx_type_grade_conflict`。按实验合同不能猜测、剔除或把这些病例改为其他类别，因此未启动开发闭环或正式病例；模型、WSI 和 GPU 资源未被正式 runner 消耗。`label_audit.json`、`manifest.json`、`summary.md` 记录了可复现阻塞及 4104 分母边界。此前独立 smoke 仍仅是参考，不代表本次正式门槛或病例结果。

### 2026-11-28 PathAgent CSV 裁定与输入合同离线验证

用户明确裁定“按照csv”。`scripts/resolve_pathagent_csv_labels.py` 按 `scanner → dataset_id` 与完整 slide_id 精确连接原清单指定 CSV，原始 4104 清单保持不变，生成 `evaluation_labels_csv_authoritative.jsonl` 与 `csv_label_resolution.json`（含 CSV SHA-256、逐例原记录、CSV 行和剩余病例）。实际修复 34 例冲突，当前 4054 例合法、50 例仍无 CSV 标签。更正上一条记录：原 84 空标签由 **34 例 xlsx_type_grade_conflict + 50 例 not_in_existing_ready_csv** 构成，并非全部是前者。现有 missing_ready_label_source_audit 也明确记录这 50 例缺失且 XLSX 含冲突类型，不能用“CSV 优先”补造不存在的 CSV 行。

新增 `src/adenoma_agent/pathagent/contracts.py` 纯输入合同：规范十一类顺序、精确 dataset_id/slide_id、重复身份、集合一致、标签 ID/编码/eligible 状态校验；严格最终 JSON 拒绝布尔、字符串标签、越界、空解释及非对象。16 项离线测试通过，命令：`PYTHONPATH=src .venvs/zero-shot-v1/bin/python -m pytest -q tests/pathagent --confcutdir=tests/pathagent`。这是输入/解析测试，不是导航分支测试或真实模型验证。runner 现使用该合同，按次保存 audit，校验失败 exit 2。

`run_20261128_v2/audits/attempt_0001.json` 实际证明剩余 50 例标签仍为空；运行在模型加载前停止，正式结果 0/4104、未运行 4104、无病例推理失败，指标不可用。旧 v1 阻塞产物保留。runner 其余路径仍是实现草稿：未完成补充检索/zoom 离线控制流测试、同进程真实 GPU 门槛、开发闭环与全量运行，不应将源码存在描述为已验证可用。已向用户请求剩余 50 例的权威 CSV 或规范标签映射。

### 2026-11-28 PathAgent 权威标签回指与导航离线验证

用户随后指定原始 `shared/audits/audit_20261118/manifests/evaluation_labels.jsonl` 为权威；runner 已切回该路径，不再使用 CSV 派生标签，派生产物保留。复核原文件 SHA-256 为 `ba852e35ad9dccd5bef61fe3d1030bdda2c3329ee5003011a9a6fe305ffa02d4`，4104 条仍含 34 冲突 + 50 缺失，共 84 个 null。`run_20261128_v3/audits/attempt_0001.json` 保存模型前校验失败。原执行合同要求全体标签合法，因此未跳过门槛、未剔除病例、未改变评分分母；关于允许空真值继续推理的临时建议已撤回，代码继续严格拒绝空真值。已请求用户明确是否调整该合同；未收到调整前不进行依赖模型工作。

新增完整导航离线测试，直接执行 runner 的 navigate、实际上游 split_patch_for_zoom/build_descriptions_with_meta 函数，PLIP/Patho/Qwen 均为测试替身：单 patch shape、初始 10%、missing_info 检索剩余 5% 且不重复、zoom 直接最终回答、不再判断充分性、完整 5 轮轨迹与 fallback、剩余耗尽 fallback、每轮最多 5 张描述。新增资产校验在检索前拒绝缺 feature、图像 hash 变化、NaN/Inf/零向量、shape 不符及重复名称；基础描述为空也明确失败。**26 passed**（同上 pytest 命令）。这不构成真实模型分支验证；GPU 同进程门槛、开发闭环及全量推理仍未执行，正式结果 0/4104。

### 2026-11-28 PathAgent 空真值推理授权与正式门槛执行

用户明确授权“允许这 84 例空真值病例继续推理”。运行继续使用原始 evaluation_labels.jsonl，保留 null，不采用 CSV 派生标签、不猜测、不减少 4104 例；输入合同通过显式 allow_unresolved_ground_truth 允许 null，仍拒绝其他非法标签和重复身份。评分仅对 4020 条已知真值计算类别指标（其中 invalid 仍计入该评分分母），84 条仅参与运行覆盖、有效率和耗时统计；不再宣称可给出覆盖全部 4104 条真值的 Accuracy。授权和 84 例数量进入冻结配置。新增授权测试，当前 **27 passed**。

v4 实际同进程门槛通过：三个模型按显式设备映射驻留，PLIP 图/文编码、1024-token 预算 Patho 生成及 Qwen 严格 JSON 通过，无 OOM/offload；allocated 峰值约 4512/3963/3265/4491/4491/3749 MiB。随后发现固定历史开发 WSI 的 slide_id 也在 evaluation 中，原“外部开发病例”的断言失败，未进入正式病例。v4 产物保留。检查 data 下现有 SVS 未找到测试集外病例；明确记录使用固定历史 WSI 的测试集开发污染边界，不读取其真值、无结果驱动选例或调参。

v5 使用新冻结目录 `artifacts/baselines/pathagent_11class_single_v2/run_20261128_v5/` 重新启动同进程门槛及该开发 WSI；开发完成后同进程串行处理固定 4104 例。PID 58069、工具 session 77363；当前仍在开发病例准备中，尚无正式病例完成。Patho 图像 max_pixels 固定为历史适配的 1024*28*28、生成预算为上游默认 1024，图块 level-0 4096 网格和 nominal zoom 不代表校准光学倍率。

v5 进展补记：实际同进程门槛通过后，开发病例完成 8 张真实 level-0 patch 的 PLIP/Patho 基础准备、1 轮 question-specific 描述及 Qwen 充分性链；真实模型建议 nominal 20×，拆分 16 张子图后 PLIP 选图、Patho 描述、Qwen 最终严格 JSON 成功（label_id=0）。不读取或比较开发真值，不将开发预测作为准确率。完整记录见 `development/result.json`、`development/navigation.json`、`development/calls/`。真实补充检索/fallback 未触发，仅有离线验证。

PID 58069/session 77363 随后实际进入 4104 例串行循环，当前首例 `Adenoma_hp::0001b5bb-4953-4618-bb32-3019cd09f464` 已准备首张 patch，正式完成 0/4104。进程仍在运行，不能将开发闭环或启动全量视为完成。当前原始调用按 `evidence/<dataset_id>::<slide_id>/attempt_XXXX/calls/` 保存；console.log 目前只含 session 索引说明，工具终端输出未全部镜像，应继续补齐日志边界。恢复入口（需要先核实原进程确已退出，避免第二实例）：`env PYTHONPATH=src LD_LIBRARY_PATH=/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/cusparse/lib HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /data1/yuexin/.conda/envs/patho-r1/bin/python -u scripts/run_pathagent_11class.py --output artifacts/baselines/pathagent_11class_single_v2/run_20261128_v5`。

新增只读监控入口 `scripts/monitor_pathagent_11class.py`：按 PID 命令行、manifest、已提交病例、活动 attempt/calls 观察运行，不重启、不覆盖证据。最新观察 PID 58069 仍存活，v5 状态 running，正式病例 0/4104，活动首例已准备 4 张 patch，最近 Patho 调用约 11.2 秒、260 tokens、无错误，metrics 尚未生成。

v5 活动病例资产抽查：首例前 12 张真实图像与 feature 文件 SHA-256 全部与 patch_manifest 对齐，特征 shape 为 [512]、有限且非零、描述非空、名称坐标对应，12 次原始响应已完成落盘；抽查记录为 `active_asset_validation.json`。后续新增 patch 尚未纳入该次抽查，正式病例仍未提交，不能视为首例完成。

v5 首个正式病例完成：`Adenoma_hp::0001b5bb-4953-4618-bb32-3019cd09f464`，82 张基础 patch，最终严格 JSON 为 SSL/label_id=0；推理后对照权威真值 IP/6，本例错误。耗时 2595.1 秒（约 43.3 分钟）。病例 JSON 与 `.sha256`、完整 assets 哈希、原始调用及轨迹均落盘，已独立复核首例输出 seal 与资产文件哈希。当前提交 1/4104、valid 1、invalid 0、未运行/未提交 4103，processed-only Accuracy 0/1，不能解释为全量零准确率；全量类别指标仍 unavailable。进程已实际开始第二例 `Adenoma_hp::000c7cff-4fac-4b37-8fe5-0f8202d95cb9`，PID 58069 保持运行。首例验证为 `first_case_validation.json`，metrics.json 与 summary.md 已更新。

### 2026-11-28 v5 图像 QC 失败与 v6 重跑

对第二例 `(0,0)` 实图检查发现暗色噪声而非组织，同类首例 origin 裁图也存在；其它抽查图块显示真实结直肠组织。低层 read_region 用全零和全白预置缓冲区分别读取同坐标，得到完全相同 SHA-256 和 alpha=255，排除了本次“未初始化输出缓冲区”的猜测；当前仅能确认暗扫描背景会通过原 saturation/min-channel 筛选，不能据此认定所有解码错误。诊断产物位于 v5/reader_diagnosis/。为防止将非组织图交模型而继续产生不可信结果，已终止 PID 58069，session 77363 退出 143；不是用户暂停，也不是 GPU/OOM 门槛失败。

v5 保留全部记录，但首例预测/指标标记 invalidated_tissue_qc，不进入新实验结果，第二例未提交。此前首例文件 hash 一致仍成立，但 hash 校验不能证明图像组织质量。新增冻结 QC：原 4096 网格/64 像素 mask/tissue fraction>=.05 之外，拒绝 mask mean RGB<70 的暗背景，模型和导航不变；这是历史规则的必要 QC 适配，非 CLAM 官方分割，需如实记入新配置。未按分类正确与否调整 prompt/预算或选择病例。29 项离线测试通过（新增暗背景拒绝与染色组织接受）；重新运行使用 v6 新目录，不静默复用 v5 资产或结果。

v6 已真实启动：PID 4079，session 99599，GPU 同进程门槛 passed，当前固定开发病例已完成 2 张基础描述，正式病例 0/4104。v5 PID 58069 已终止，不再继续；当前有效运行目录为 `run_20261128_v6/`。v6 仍未完成开发闭环及正式首例，不能继承 v5 的 completed=1 或分类指标。

### 2026-11-28 v6 QC 复核与 v7 per-pixel 重跑

v6 首例仍暴露边缘暗噪声：全图 mean RGB>=70 允许“暗噪声+灰背景”混合块通过。已终止 PID 4079，v6 未提交正式病例，全部作废。只读审计对 v5 首例 82 张已保存图应用新逐像素规则（historical range/min rule + `max_channel>150` before tissue fraction）：74 保留、8 个暗/灰背景移除，包括 `0_0.png`、`0_4096.png` 等；审计不读取预测、不改历史文件，见 `per_pixel_qc_audit.json`。

v7 采用独立源码/配置指纹，组织候选改为每个 64×64 mask 像素同时满足 channel range>15、min<220、max>150，再按 fraction>=.05；不使用全图均值。新增 30 项离线测试。v6/v5 结果均不进入有效实验统计，旧产物保留供审计。下一次运行目录为 `run_20261128_v7/`。

v7 已启动（PID 36113，session 80595），同进程 GPU 门槛 passed；当前仍在固定开发病例准备（已生成 3 张基础 patch），正式完成 0/4104。标准输出已通过 tee 持续写入 v7/console.log，不再依赖手工转存工具终端。监控入口补充 observed_stage，在 manifest 仍为 loading 但 development/ 已存在时如实显示开发阶段与对应调用，避免误报仍在模型加载。v5、v6 无效产物保持隔离。

v7 真实开发闭环已完成：8 张基础 patch、实际 question-specific 描述、Qwen 导航、真实 zoom 与严格最终 JSON。随后 PID 36113/session 80595 进入固定正式清单，首个接收图块为 `20480_16384.png`（实图抽查显示真实结直肠组织，旧暗 origin 块未被接收），Patho 调用 11.6 秒/216 tokens、无错误；正式结果仍 0/4104。v7 日志由 tee 持续保存（一次工具转存造成早期几条进度重复，不代表重复模型调用；以 calls/ 和病例提交为准）。v5/v6 作废产物不计入 v7 结果。

v7 首个有效正式病例完成：`Adenoma_hp::0001b5bb-4953-4618-bb32-3019cd09f464`，74 张基础 patch（8 个暗/灰背景被逐像素 QC 排除），最终严格 JSON 预测 SSLD/7，推理后对照权威 IP/6，本例错误；耗时 2431.65 秒。首例输出 seal 与资产哈希独立核验见 v7/first_case_validation.json，metrics.json 与 summary.md 已生成。当前提交 1/4104、valid 1、invalid 0、remaining 4103；processed-only Accuracy 0/1，完整类别指标仍 unavailable。PID 36113/session 80595 已实际进入第二例 `Adenoma_hp::000c7cff-4fac-4b37-8fe5-0f8202d95cb9`。不使用该预测结果调 prompt、预算或选例，不继承作废 v5/v6 数据。

新增只读汇总 `scripts/summarize_pathagent_run.py`，仅消费已提交病例，不计 gate/development/active case。v7 当前提交 1 例的统计：82 次模型调用（Patho 79、Qwen 3），Patho input/output tokens 96,301/18,692，Qwen 10,493/231；基础 patch 74，导航 1 轮，zoom 0，病例耗时 2431.65 秒；进程峰值 allocated 4902.1/4390.9/3477.3/4691.7/4691.7/3939.2 MiB，reserved 5348/4806/3832/4862/4862/4104 MiB。统计产物为 v7/trace_statistics.json；第二例正在准备，v7 仍 1/4104 committed。

v7 第二例正式提交：`Adenoma_hp::000c7cff-4fac-4b37-8fe5-0f8202d95cb9`，87 张基础 patch，预测 SSL/0、权威真值 TA/4，本例错误；耗时 2993.58 秒，严格 JSON valid。输出 seal 与 272 个资产 hash 独立复核无差异，见 second_case_validation.json。累计 2/4104，valid 2、invalid 0、remaining 4102；processed-only Accuracy 0/2，不能视为全量零准确率。累计 177 次调用（Patho 171/Qwen 6）、161 张基础 patch、2 个导航 attempt、正式 zoom 0；均值 2712.62 秒/P95 2993.58 秒，进程 allocated peak 4941.0/4433.1/3477.3/4691.7/4691.7/3939.2 MiB。PID 36113/session 80595 已进入第三例 `Adenoma_hp::00196013-cfec-45c3-b084-adab5c8d898c`。

v7 第三例提交：`Adenoma_hp::00196013-cfec-45c3-b084-adab5c8d898c`，74 张基础 patch，预测 SSL/0、权威 HP/1，本例错误；耗时 2502.08 秒，严格 JSON valid。输出 seal 与 233 个资产 hash 复核无差异，见 third_case_validation.json。累计 3/4104、valid 3、invalid 0、remaining 4101，processed-only Accuracy 0/3；完整效果指标仍不可用。PID 36113/session 80595 已实际进入第四例 `Adenoma_hp::00456d37-0b8c-4723-b99f-95a1dbe74f88`。病例集合、prompt、预算和导航配置未因预测结果调整。

### 2026-11-28 v7 第四例边缘 QC 失败与 H&E mask 修复

第四例 `00456d37.../0_8192.png` 实图抽查为有色暗噪声+灰背景，仍能通过 range/min/max 条件。已终止 PID 36113，v7 三个已提交结果整体标记 invalidated_tissue_qc，保留全部文件，不作为最终有效结果。改为 H&E 候选像素：int16 RGB，R>G+10、B>G+5、min<220、max>150，再计算 64×64 fraction>=.05；这是显式非 CLAM 适配，不是标签/预测驱动调参。已对第四例已生成的 10 张图只读核验，5 个边缘噪声块 fraction=0，5 个组织块保留；对首例全部 74 张真实组织图逐项计算全部>=.05。新 mask 不使用前述拟议的全图 mean>=120 条件。32 项离线测试通过。后续需新版本 v8 重跑，旧 v5/v6/v7 均不混入有效结果。

v8 使用显式 `--output artifacts/baselines/pathagent_11class_single_v2/run_20261128_v8` 启动（脚本默认目录仍为 v7，不可省略 output 重复运行）。PID 43874/session 30176，同进程 GPU 门槛 passed，当前开发病例已准备 4 张 patch，正式 0/4104。32 项测试通过。H&E mask 是颜色启发式，不能保证排除全部染色/扫描伪影，也不构成正式 CLAM 分割；后续如无合同/解码故障，不以诊断正确与否调整该冻结规则。v7 的三个提交结果只作作废历史，v8 不继承。

### 2026-11-28 v8 开发 JSON 边界失败与 v9 解析适配

v8 同进程 GPU 门槛通过，开发 9 张基础 patch 生成完成；最终响应为完整合法诊断对象后多一个 `}`，strict json.loads 报 Extra data，进程实际退出 1，正式病例 0/4104。v8 原始响应位于 development/calls/000013.json，目录标记 development_failed；未猜测标签、未比较开发真值。

新增必要 JSON 边界适配：仅当原文以完整 JSON 对象开始，且剩余字符全部为多余闭括号时提取第一个完整对象，严格验证整数 label_id/非空 explanation，并记录 balanced_first_object 和 trailing_text；不改原文、不补字段、不接受第二个 JSON、额外诊断文本或越界标签。普通解析仍严格单对象。35 项离线测试通过，v9 新目录/源码指纹隔离，需重新完成同进程门槛及开发闭环；v8 开发失败不计为正式 invalid。

v9 已真实启动（PID 69233/session 1048），同进程 GPU 门槛 passed，开发病例已完成 5 张基础 patch，正式 0/4104。v9 原始模型请求/响应均独立落盘；首次 tee 因输出目录尚未创建而未能打开 console.log，错误不影响 Python 推理进程，工具 session 保存完整终端输出，后续观察输出转存 console.log（日志边界明确，不假称全部原生 tee 镜像）。v9 与旧失败/作废目录保持隔离，尚未完成开发最终 JSON 验证。

新增恢复验证测试：验证器 fixture 对冻结代码、模型身份、源 WSI SHA、病例 seal 与原始调用 asset hash 逐项比对，任一修改都拒绝；当前 PathAgent 离线测试 **41 passed**。v9 当前仍无已提交病例，PID 69233，首例基础准备继续进行；空 cases 的验证只能证明冻结目录身份，不能宣称病例恢复合同已完成。

v9 首个正式病例提交为 invalid（非作废整个实验）：74 张基础 patch，导航 can_answer_now，最终 Qwen 原文合法对象后接 `)`，超出已冻结的“仅多余闭括号”边界适配，明确 final_json_invalid；未改解析规则、未补造标签，失败保留在评分分母。耗时 2124.76 秒。已独立校验该病例 seal、233 个资产 hash 与冻结代码/模型/输入身份；失败记录没有 input_sha256，因此本次未声称验证该例源 WSI 全字节身份。累计 1/4104、valid 0、invalid 1、remaining 4103，processed-only Accuracy 0/1；正式全量指标不可用。82 次调用（Patho 79/Qwen 3）；当前 PID 69233/session 1048 已实际进入第二例。v9 继续运行，不因该模型 JSON 失败重做 prompt/预算或重跑同例。

新增只读病例记录导出 `scripts/export_pathagent_case_records.py`，在 `case_records/` 关联原始不可变 cases 提交/sha、冻结问题与完整候选、推理后权威真值、最终调用原文和失败原因。invalid 的 predicted_label_id/explanation 保持 null，不从畸形响应猜测答案；空真值保持 unresolved。首例原始提交保持不变，派生记录显式标记 post_inference_metadata_completion，不能冒充 runner 原生字段已齐全。新增测试证明原始文件字节不变、畸形原文保留、invalid 不补标签/null 真值不补造；当前 **43 passed**。v9 仍 1/4104（invalid 1），第二例已准备 8 张 patch，PID 69233 持续运行。

v9 第二例完成 valid：`Adenoma_hp::000c7cff-4fac-4b37-8fe5-0f8202d95cb9`，87 张基础 patch，严格 JSON 直接通过（repair=null），预测 SSL/0、权威 TA/4，本例错误；耗时 2474.17 秒。累计 2/4104（valid 1/invalid 1）、remaining 4102，processed-only Accuracy 0/2，有效率 50%，完整效果指标 unavailable。恢复验证实际覆盖 2 个 seal、505 个资产 hash，以及成功病例源 WSI SHA，均通过；invalid 首例无输入全字节 SHA 的验证边界仍在。统计更新 trace_statistics.json：177 次模型调用（Patho 171/Qwen 6），161 张基础 patch，2 轮导航、正式 zoom 0。原始提交不变，case_records 导出已更新到 2 例。PID 69233/session 1048 已进入第三例。

v9 第三例 valid：`Adenoma_hp::00196013-cfec-45c3-b084-adab5c8d898c`，74 张基础 patch，2102.21 秒，预测 SSL/0、权威 HP/1，本例错误；原始响应后多余 `}`，按冻结边界规则解析，json_parse_meta=balanced_first_object，原文保留。累计 3/4104，valid 2/invalid 1，remaining 4101；processed Accuracy 0/3，有效率 66.7%，完整指标 unavailable。真实恢复只读核验覆盖 3 个 seal/738 个资产 hash/成功病例 WSI SHA，均通过；导出 case_records 已更新 3 例。累计调用 259（Patho 250/Qwen 9）、235 张基础 patch、正式 3 attempt/zoom 0。PID 69233/session 1048 已进入第四例，未改模型、prompt、预算或冻结 QC。

v9 第四例 valid：`Adenoma_hp::00456d37-0b8c-4723-b99f-95a1dbe74f88`，33 张基础 patch，1120.92 秒；预测 SSL/0、权威 HP/1，本例错误，原始 JSON 直接解析（repair=null）。旧 v7 误收 origin 块未进入 v9；首个新接收图块实图已抽查为真实组织。累计 4/4104（valid 3/invalid 1）、remaining 4100，processed Accuracy 0/4，有效率 75%，全量指标 unavailable。恢复只读核验覆盖 4 个 seal/846 个资产 hash/成功病例 WSI SHA，无差异；导出和统计已更新。累计调用 298（Patho 286/Qwen 12）、268 张基础 patch、正式 4 attempt/zoom 0。PID 69233/session 1048 继续串行运行。

v9 第五例 valid：`Adenoma_hp::007de4d1-9294-439e-a171-93d710aecb67`，123 张基础 patch，3571.22 秒；预测 TA/4、权威 TVA/5，本例错误，JSON 直接解析（repair=null）。累计 5/4104（valid 4/invalid 1）、remaining 4099，processed Accuracy 0/5、有效率 80%，全量指标 unavailable。只读恢复校验覆盖 5 个 seal/1226 个资产 hash/成功病例 WSI SHA，全部通过；case_records 导出更新至 5 例，原始提交保持不变。累计调用 429（Patho 414/Qwen 15）、391 张基础 patch、5 个导航 attempt、正式 zoom 0；均值 2278.66 秒、P95 3571.22 秒。PID 69233/session 1048 已进入第六例 `Adenoma_hp::00b3d121-dcf1-42a8-8f3b-ec6bbee24538`；未调整冻结配置、标签或病例集合。

### 2026-11-29 PathAgent 批处理与双卡资源优化（交接验证中）

用户授权本项实验独占物理 GPU 1、2，覆盖旧六卡固定映射；其余实验定义、1024-token 生成上限、模型精度、运行 prompt、H&E QC 和导航不变。实测逐卡 NVML：物理 1 为 `GPU-8b432209-1712-9ece-7ca4-562008a15fc1` / PCI `0000:1c:00.0`，物理 2 为 `GPU-9400ad8b-3cff-7a9b-f7d8-81e6b0d41b11` / PCI `0000:1d:00.0`，均为 24576 MiB 3090（CUDA 可分配总量约 24259.7 MiB）。审计时两卡仅旧 runner 占用；物理 6 / PCI `0000:41:00.0` 的 NVML handle 返回 999，导致整体 nvidia-smi 查询 Unknown Error。以逐卡 NVML、驱动 information 和 CUDA UUID/PCI 交叉核对，未重置 GPU、未终止其它任务。新进程按两张 UUID 设置 CUDA_VISIBLE_DEVICES，逻辑 0=物理 1，逻辑 1=物理 2；显式 Qwen/PLIP→逻辑 0、Patho→逻辑 1，两张授权卡进程 allocator fraction 从 .24 提高到 .90，不使用其它共享卡；可行性和 batch size 尚需真实容量验证。

交接审计：v9 实时重新核对为 14/4104（valid 9/invalid 5），其中 4 个 OOM 和 1 个 final_json_invalid。固定测试清单不变；所有 valid/invalid 提交均继承且不重跑。旧 PID 69233 无退出边界机制，采用用户已授权的未提交病例受控中断（SIGTERM），没有把中断记录为病例完成；活动病例 `Adenoma_hp::013f5add-e0fc-4ffc-b012-c0ec74603cbc` 的旧 attempt 保留，新版本不复用不能证明兼容的未提交派生资产。旧 runner 代码和全部冻结依赖已逐字节匹配 v9 freeze 后快照至 `artifacts/baselines/pathagent_11class_single_v2/handoff_20261129_1795883719/source_snapshot/`；独立恢复验证 14 个 seal、6461 个资产 hash 及具备 input_sha256 的成功病例 WSI SHA 通过。旧 invalid 无 WSI SHA、权重大文件仅 stat identity 的缺口如实保留，不修改旧答案、seal 或 freeze。

新隔离入口 `scripts/run_pathagent_11class_batch.py` 与 `src/adenoma_agent/pathagent/batching.py`：基础描述构造直接执行冻结上游函数的消息构造 AST 前缀，保持逐样本单图 prompt/坐标与预处理；左 padding、按 padded input width 切片、逐样本 EOS/token 统计、原始响应/关联图像 hash 全量保存。PLIP 真正按 batch encode_images，逐行验证 [512]/finite/非零并归一化；有界图像队列，保留原网格扫描/QC/候选顺序。只合并基础描述，导航 question-specific 每轮最多 5 张仍为单图调用；导航函数完整保留。正式 OOM 策略为不拆批、不降级、不重试，原始失败落盘后按原语义记 invalid；工程 batch 候选的 OOM 单独留存，不计正式结果。父运行通过 inheritance.json 引用只读源 JSON/sha/seal，不复制成新执行结果；父/子身份重复拒绝，合并评分保留 invalid、排除 null 真值。

离线验证 **50 passed**：原有导航/QC/恢复/导出合同，以及多样本日志/失败留存、batch=1/多样本/EOS/尾批切片、PLIP 行对应/归一化、有界准备队列、父 valid/invalid 继承、重复/篡改拒绝、旧字节不变、合并分母。新进程 PID 61330 在 `run_20261129_v10_batch/` 进行完整父身份核验，随后同实例执行 batch 1/2/4 工程吞吐、强制 1024 新 token 的纯容量 probe、PLIP batch 1/4/8、GPU gate 和固定开发 WSI 闭环；容量 probe 输出不作诊断证据。当前未宣称真实批处理提速或交接成功，仍需首个新正式病例提交及继承/指标复核。生成上限保持 1024，提前 EOS 的输出不会因降低上限自动加速。

### 2026-11-29 双卡批处理续跑前置失败（保留恢复边界）

v10 batch 入口与离线合同测试已完成：`tests/pathagent` **50 passed**。父运行 v9 的 14 个提交病例（valid 9/invalid 5）逐项继承校验通过，旧源文件/答案/资产未改动；活动未提交病例不继承为完成。v10/v10_retry 使用新目录，保存 `inheritance.json`、启动 device preflight 和失败日志。

物理 GPU 1/2 的 NVML 逐卡查询正常、各约 24258 MiB free、无其它 compute process；UUID/PCI 已固定。可是任何新的 CUDA 进程（不设置可见列表、`CUDA_VISIBLE_DEVICES=1,2`、以及 UUID 可见列表）均返回 `cuInit=3 / CUDA_ERROR_NOT_INITIALIZED`，torch device_count=0。旧 runner 的 CUDA 上下文仍存活并不代表新进程可以建立上下文。v10 在模型加载前停止，无新病例、无 batch 吞吐测量、无提速声明；未重置 GPU、未重载驱动、未杀其它任务。失败证据：`run_20261129_v10_batch_retry/startup/attempt_0001/device_preflight.json`，物理审计：`handoff_20261129_1795883719/gpu_audit.json`。

批处理实现保留 1024 max_new_tokens 和原导航/候选/QC/prompt；只将基础 Patho 描述合并成独立单图 batch，PLIP 使用真实 batch，记录 batch_id、逐样本原始输出/token/图像 hash、OOM 失败尝试和有界准备队列。当前工程实现尚未完成同进程模型门槛、固定开发闭环、真实吞吐测量和首个新病例交接，不能恢复正式续跑。恢复命令仍为：设置 `CUDA_VISIBLE_DEVICES=1,2`（待 CUDA fresh-context 修复/外部状态变化后）运行 `scripts/run_pathagent_11class_batch.py --output <new-run> --parent run_20261128_v9 --source-snapshot handoff_20261129_1795883719`。

交付状态补充：旧 PID 69233 与失败的新 PID 61330 均已退出，当前无病例 runner；总进度仍 14/4104，剩余 4090，新正式提交 0。只读父病例 seal 与源代码 SHA 再核对不变。可执行恢复入口为 `artifacts/baselines/pathagent_11class_single_v2/handoff_20261129_1795883719/resume_batch.sh`：先核验 `batch_implementation.json` 中的代码 hash，再运行只读 GPU preflight；通过才创建带时间戳的新目录并进行 batch 实测/同进程门槛/开发闭环/正式续跑。该脚本实际执行仍在 CUDA preflight 返回 2，未创建模型或启动正式病例。源代码快照、14 例继承状态、离线测试命令和未验证项保存在 handoff 的 JSON 产物中；不得把 `.90` 预算和候选 batch size 视为真实 GPU 验证或已测提速。外部恢复条件是 fresh CUDA context 可以初始化且 UUID/PCI 对应验证通过；没有主动做任何 GPU reset/驱动重载/其它任务清理。

### 2026-11-30：baseline 固定 fold-0 清单冻结

新增 `fixed_split_11class_fold0_v1` 清单、来源及 checkpoint SHA-256、标签/来源分布与离线审计；复核脚本 `scripts/freeze_baseline_fold0.py --verify` 重复通过。原始 split 与仓库清单、ready fold 标记、训练配置及历史 val/test 预测身份一致，三集合互斥，并集 4054；WSI/10x UNI 文件均存在。未进行模型验证，不建立患者级隔离或未查看 test 的主张。后续评估记录版本并只用审计的 10x fold-0；历史运行与已有工作区修改保持原样。详细约束统一引用上述划分 README。

### 2026-11-30：固定 test 的历史 baseline 重评

[历史预测重评结果](../../artifacts/baselines/fixed_test_fold0_reevaluation_20261130_v1/README.md) 统一按冻结 fold-0 test 811 张重算，未加载或重跑模型。绑定的 10x DSMIL fold-0 有效覆盖 811/811，Accuracy=548/811=67.5709%，11 类 Macro-F1=0.5107；这不是 AgentFlow 端到端结果。各 MIL 配置的 train/val 来源与冻结成员一致且不交 test；标签一致性与逐例指标复核通过。未完成的 SlideChat/PathAgent 单列覆盖限制，未合并多折或按 test 成绩挑选配置；既有 test 暴露边界不变。完整来源 hash、逐例和分层指标见结果目录。

### 2026-11-30 PathAgent 重新规划：固定 fold-0 test 811 例、物理 GPU 4/5

**当前任务范围**：用户将 PathAgent 的目标集合改为 `artifacts/baselines/fixed_split_11class_fold0_v1/test.csv`，替代旧 4104 清单；改用空闲物理 GPU 4、5。本次为重新规划和输入/资源核验，未启动模型或病例 runner。历史 4104 实验、v9 的 14 个病例以及失败 v10 均保留原样；不继续在旧输出目录运行、不将旧总体进度 14/4104 投影为新任务已完成 14/811。

**已核验输入**：test.csv 是无表头 slide_id 单列，811 条、811 个唯一 ID，顺序与冻结清单一致，SHA-256=`12d626b72971ff6c6940e39fbe1b900b231532a74e731d219475d533f8bbaae3`。精确连接 dataset_id+slide_id 后，WSI 文件 811/811 存在，HP 490/YX 321；未声称逐例解码通过。标签采用此固定划分 README 指定 ready CSV 的 label_name/label_value（源 SHA=`74d5464713641cff6f9411d3bc1a637cf78333309e7067ade7dc84d8afd4f632`），保持规范十一类 ID 0–10、候选顺序和普通类别“without high-grade dysplasia”语义；811 个标签全部合法，无空真值。6 个 test 成员在旧 authority 中为 null，新标签来源差异逐例保存于 input_audit.json，不回写旧 authority。WSI inference manifest 仅含身份/路径/reader，真值分离保存，不能进入推理请求。

规划资产位于 `artifacts/baselines/pathagent_fixed_test_fold0_v1/`：`planned_config.json`、`input_audit.json`、`wsi_manifest.jsonl`、`evaluation_labels.jsonl`、`label_mapping.json`、`gpu_planning_audit.json`。它们是规划与核验产物，不是正式 freeze、运行结果或项目平行说明。

**历史结果与防泄漏**：811 test 与旧 v9 完整提交重合恰好 2 例：`00b3d121-dcf1-42a8-8f3b-ec6bbee24538`、`0104d301-c596-4281-9769-8a421310ac67`，均为 OOM invalid。沿用用户此前已提交 valid/invalid 不重跑要求，计划仅在完整父 seal/资产/配置/输入身份验证通过后只读引用这两例；不得导入其余 12 个 test 外结果。新推理预计 809 例，最终严格评分分母仍为 811（包含这两个历史 invalid）。当前只核验两例 JSON seal，尚未完成新任务的正式继承；因此不可宣称已提交 2 个新结果。失配时停止迁移并记录原因，不静默剔除或改答案。报告区分 GPU4/5 新执行与历史 OOM，不能将整个 811 的工程耗时称为纯 GPU4/5 耗时。test 不用于效果调参。新工程开发/容量验证病例按 val.csv 首行预选 `Adenoma_hp::00456d37-0b8c-4723-b99f-95a1dbe74f88`，验证其不在 test；仅作性能/控制流验证，不再沿用可能重合 test 的硬编码历史开发病例。既有 test 暴露遵循固定划分 README 的披露，不能声称未查看 test。

**已核验 GPU**：物理 4=`GPU-ff44fa7c-1cd7-fe87-963f-1493695f7ded` / PCI `0000:3d:00.0`；物理 5=`GPU-93aaf0b8-8b2d-376c-ec4a-8d620205cddc` / PCI `0000:40:00.0`。逐卡 nvidia-smi 查询各 24576 MiB、约 24247 MiB free，无 compute PID；UUID 固定可见列表下 CUDA cuInit=0，逻辑 0/1 分别对应物理 4/5，逐卡分配小张量、同步和 UUID/PCI 核对通过。CUDA 可分配总显存各约 24259.7 MiB。此为设备检查，不是三个模型同驻门槛。拟显式 Qwen3-4B+PLIP→逻辑0（物理4），Patho-R1-7B→逻辑1（物理5），只使用两张授权卡；allocator fraction=.90、预留余量，最终以真实同实例加载和长输出验证为准。启动前复核空闲状态；不重置 GPU、不清理其它任务。

**实施顺序（待执行）**：

1. 将 batch runner 参数化：输入/标签/class mapping/test hash、expected_count=811、评分合法真值数量、设备 UUID 与显式 maps、开发病例、父结果白名单。移除 4104/4020、旧 GPU1/2 和历史开发病例硬编码；不直接调用旧 resume_batch.sh。恢复必须绑定新 split/标签/代码/模型/prompt/设备/batch/config 指纹，拒绝整个旧父运行直接导入。
2. 保留 Patho/PLIP 真实批处理和有界队列；4096 level-0 网格、冻结 H&E QC、原图像预处理/max_pixels、1024 token 上限、模型/权重/精度、JSON 边界规则和导航不变。初始10%检索、每轮最多5张 question-specific 描述、missing_info补5%、zoom、最多5轮与fallback均保留。病例串行，无CPU/disk offload、无自动降精度。测试成员和顺序不能因缺图/失败改变。
3. 补充 811 专用合同与恢复测试：无表头首行不丢、精确身份/标签对应、test 外父记录拒绝、两个 invalid 跳过与只读字节不变、6个标签来源差异、811分母、剩余809与未运行区分、GPU UUID映射、开发/test隔离。旧50项离线测试只证明旧batch实现合同，尚未证明新任务适配。
4. 在上述固定 val 开发病例/固定图块上实测 Patho batch 1/2/4、PLIP 1/4/8，保存端到端 patches/s、tokens/s、读图/QC/预处理/写盘分项和 allocated/reserved/free 峰值；做1024新token容量probe并预留导航/Qwen长输入空间。未实测前不选定batch size、不承诺倍数或完成时间。同进程 GPU 门槛与真实开发闭环全部通过才冻结正式配置。
5. 新建带版本运行目录，如 `pathagent_fixed_test_fold0_v1/run_20261130_gpu45_batch_v1/`（已存在则新后缀），验证test内历史来源后串行推理剩余病例。首个新病例提交并核验 seal/全部原始响应/图像feature对应/继承与合并指标后才报告新任务启动成功。保留 invalid 与所有失败，Accuracy/Macro-F1/逐类指标和混淆矩阵覆盖固定811；另报有效率、OOM/JSON等分类、覆盖、耗时和吞吐。只报告关键启动/异常/完成状态，不做逐裁图实时轮询。完成标准是811个成员均有可追溯真实结果或明确失败记录，分母正确，正式产物/哈希核验齐全。

**当前实际边界**：本次完成清单/标签/路径存在性审计和 GPU4/5 CUDA 小分配验证；runner 参数化、批量性能/同驻门槛、开发闭环、test内父兼容继承和809例新推理均未执行。本次不把规划产物描述为运行已启动。

### 2026-11-30 固定 test PathAgent GPU4/5 启动实施

新增隔离入口 `scripts/run_pathagent_fixed_test.py`，从 planned_config/evaluation_labels/wsi_manifest 参数化读取811例集合、合法标签分母、GPU UUID与val开发病例；保留批处理Runner的 prepare/describe/navigate/final方法（AST离线对照一致）。父运行只允许 test 白名单成员，且继承集合必须恰好等于规划审计中的两例，拒绝空父目录或非test提交。工程输入采用固定val首例的前8张H&E合格网格图块，未使用旧test可能重合的开发资产；batch性能、1024-token容量和开发闭环尚待真实验证。

离线测试 **54 passed**，新增811身份/无表头首行/候选标签/无真值推理输入/开发隔离、811分母与invalid保留/未运行809区分、test外父排除与字节不变、原导航与生成接口AST一致。未把单元测试视为真实批处理性能证据。

启动纠正：首次 shell 命令含删除目录被保护规则拒绝，未执行；随后 v1 使用错误空父参数，已在新病例提交前终止 PID34237，保留 launch_correction.json 和日志，没有重跑两例旧提交。正确运行目录为 `artifacts/baselines/pathagent_fixed_test_fold0_v1/run_20261130_gpu45_batch_v2/`，PID38950，工具会话12931。实际设备前置检查 passed（UUID/PCI/cuda_count=2），继承2例已校验（均OOM invalid），当前 manifest=loading，正式新提交0/809；两例历史结果只读来源指向v9。还需同进程三模型门槛、val真实闭环和首个新病例提交验证，当前不宣称正式启动成功或全量完成。

2026-12-01 夜间执行更新：v2 因当前 Transformers 单卡模型未公开 hf_device_map 元数据而在新病例前停止；请求显式映射和实际参数设备验证保留，hf_device_map 缺省记录 null，不伪造为实际属性。v3 修复时缩进错误已通过编译检查纠正；失败目录均保留，未提交新病例。当前有效目录 `run_20261130_gpu45_batch_v4/`，PID51571 / session11336；实际参数设备为 Qwen+PLIP cuda:0（物理4）、Patho cuda:1（物理5）。54项离线回归通过。同进程门槛现已 passed。

固定val前8张真实图块的 Patho batch1/2/4 分别57.274/31.878/25.626秒，0.13968/0.25096/0.31218 patches/s，生成tokens/s为32.35/59.38/72.15；仅该基础描述工程环节batch4约2.23倍，不代表WSI总加速。三个batch均完成每样本强制1024新token容量probe，无OOM；该probe不作为诊断输出。PLIP batch1/4/8 分别53.240/52.235/52.152秒，改善很小，说明此环节端到端开销不能只归因于GPU模型。正式冻结 Patho=4、PLIP=8、queue=8，模型/精度/预算/QC/prompt/导航不变。当前正在固定val完整开发闭环，正式新提交仍0；只有首个新test提交核验后才报告正式启动成功。代码快照已按本版本freeze逐字节核验并保存到运行目录 source_snapshot。

2026-12-01 固定 test GPU4/5 已完成真实交接：`run_20261130_gpu45_batch_v4` PID51571。三模型同进程门槛 passed，逻辑 cuda:0=物理GPU4、cuda:1=物理GPU5；val 开发病例闭环 passed。Patho=4、PLIP=8 已冻结。首个新 test 病例 `Adenoma_hp::01976267-3097-452d-acb5-dd1f9debc3fe` 已真实提交 valid，预测 label 0、ready 真值 label 1，33 patches、735.7秒，原始 JSON 直接解析；提交 seal/资产核验与合并指标核验通过（11 代码 hash、1772 assets）。当前覆盖 3/811：继承2例历史 invalid、新提交1 valid、剩余808；进程继续串行运行。首次新提交不代表全量完成。

2026-12-01 持续监测：按用户新目标新增只读 `scripts/watch_pathagent_fixed_test.py`，每60秒以 /proc/PID/cmdline 重新核对实际 runner身份，读取带有效seal的新提交、父继承成员与当前调用，原子写 monitor/snapshot.json；仅阶段/提交/错误等变化追加 monitor/events.jsonl，观测失败单独保存。监测进程不加载模型、不重启runner、不写病例/证据/freeze；runner实际退出时记录终止观察并退出。已通过语法检查、--once实际核对，并以nohup启动独立监测，进程实时身份已核实。当前 runner51571 正常运行，覆盖3/811（新valid1+历史invalid2），剩余808。

监测启动纠正：初次nohup命令被当前工具环境回收，PID57625未持续存活；没有把历史 snapshot 作为存活证明。已改为保留执行会话71010运行同一只读watcher，经会话poll与 /proc/cmdline 再核对存活。实验runner未重启、未修改。

2026-12-01 用户取消持续监测：已停止只读 watcher PID62419，不再主动轮询或发送例行进度；实验 runner PID51571 继续运行，未停止、未重启，也未修改病例/证据/freeze。停止监测后已核实 runner 进程仍存活。

### 2026-12-01 PathAgent 使用全部空闲 GPU 续跑

用户授权使用当前所有空闲卡。实时 NVML/CUDA 预检确认物理 GPU0、1、4、5 可用，GPU2、3 正被其他任务占用，未使用。新版本入口 `scripts/run_pathagent_four_gpu.py`，运行目录 `artifacts/baselines/pathagent_fixed_test_fold0_v1/run_20261201_gpu0145_v5`，PID35044，工具会话53290，恢复命令为该目录 `resume.sh`（仅在旧进程退出后执行）。UUID顺序为 a0c9596b、8b432209、ff44fa7c、93aaf0b8 对应逻辑0/1/2/3；Qwen单卡0、PLIP单卡1、Patho视觉/嵌入/前14层在2、后14层/norm/lm_head在3，显式映射，无auto/offload，四卡allocator fraction均0.90。实际参数设备集合已经核验，加载峰值 allocated 分别8249/577/8554/7263 MiB。

保留旧v4的5例valid与v9的2例invalid，共7/811；新目录继承清单分为 inheritance.json（v9两例）和 continuation.json（v4五例），旧文件及freeze不改写。继承启动及合并统计逐项核验seal、资产、冻结源码及WSI身份；持有v9/v4锁，串行病例runner。v4未提交病例保留原attempt，新目录重新生成资产，不声称未验证缓存可兼容。剩余804例，模型、精度、prompt、1024预算、QC、导航保持；AST对照诊断方法一致。新增四卡入口/预检与恢复校验测试；正确动态库环境下57项离线测试通过。当前模型加载与UUID门槛通过，固定val性能、1024容量、同进程真实闭环仍在执行，尚不宣称新版本首例提交或实测提速。不重新启动持续监测器。

2026-12-01 四卡续跑验证更新：同进程设备/显存门槛 passed，固定val开发病例33图块真实闭环 passed；Patho=4、PLIP=4冻结，正式runner35044已进入038f2433测试病例。新版本首例尚未提交，不宣称交接提交验证完成。按用户重新激活的持续监测目标启动只读watcher PID57723（工具会话36541），每60秒核对/proc runner身份；watcher现支持四卡入口及continuation清单，合并v9两例和v4五例，校验重复ID与继承提交hash，不会将当前进度误报为2/811。当前7/811、valid5/invalid2、剩余804；运行证据和旧freeze保持原样。

2026-12-01 用户再次取消持续监测：核验身份后停止四卡只读watcher PID57723；runner PID35044实时身份仍存活，未停止、未重启，病例与freeze不变。

2026-12-01 用户请求继续实验：发现旧runner35044已退出（日志未记录明确退出原因），旧manifest running为历史状态。四卡v5已提交2例valid，连同继承7例总9/811，剩余802；本次先校验已提交JSON seal并使用原resume.sh恢复同目录，PID3774 / 工具会话64432。startup/attempt_0002四卡预检及同进程模型门槛passed，冻结配置未修改，固定val闭环重新执行中；已提交valid/invalid均跳过，中断病例保留原attempt，后续另建attempt。不重新启动持续监测。

### 2026-12-01 单卡 Patho 与有界流水线重叠规划（设计，未实现）

#### 目标

保持病例串行、模型与实验定义不变，将单个病例的基础 patch 处理改为有界流水线：读图/QC/保存、PLIP 特征提取、Patho 基础描述三阶段允许跨批次重叠。每个病例完成后仍按原 patch 顺序进入导航和最终判断。

#### 推荐设备映射

仅作为新版本候选映射，当前 runner 不修改：

- 逻辑 cuda:0（物理 GPU0）：Qwen。
- 逻辑 cuda:1（物理 GPU1）：PLIP。
- 逻辑 cuda:2（物理 GPU3）：完整 Patho-R1-7B 单卡。
- 物理 GPU2 当前有其他任务，不纳入授权空闲卡。
- GPU4、5 在交接前继续由当前四卡 runner 使用；新版本必须在旧 runner 停止且已提交病例核验后启动，不能双 runner。

单卡 Patho 必须先完成同进程加载、实际参数设备核验和 1024-token 容量测试；未通过则不切换正式运行。

#### 流水线设计

每个病例使用固定大小的有界队列，推荐初始配置 `read_queue=8`（8张图）、`plip_queue=2`（2批，每批4张）、`plip_batch_size=4`、`patho_batch_size=4`、`max_inflight_patho=1`：

1. Reader 独占WSI reader句柄的线程按原 4096 网格顺序读取、QC、写入 patch PNG，并将 `{patch_id, coords, path, image_hash, image}` 放入 read 队列。
2. PLIP worker 从 read 队列取批，使用真实 batch encode；逐行检查 shape `[512]`、有限值、非零范数、顺序和 hash，写入 feature 后放入 Patho 队列。
3. Patho worker 从 Patho 队列取 4 张独立图像，执行基础描述 batch；保留原 prompt、图像预处理、1024 token 上限和生成参数，逐样本保存原始响应、token 统计、batch_id、显存峰值和关联 hash。
4. 由单一协调者通过 sequence number 将结果写入病例级 ordered store。只有 reader、PLIP、Patho 全部完成且所有 patch 均有完整资产时，才进入现有导航逻辑。

队列以显式容量提供背压；预估所有队列和worker持有的RGB原图上界约25张、约1.2 GiB，另计预处理tensor与模型，必须测量主机内存峰值。每个GPU worker固定自己的CUDA设备，仅调用自己的模型实例；不同卡不共享默认stream或使用全设备同步。Patho仅允许一个generate在途，PLIP只允许一个encode在途；导航开始前join全部worker。队列put/get使用超时、共享取消事件及异常通道，失败时取消上下游并join，避免满队列下因发送终止标记而死锁。任何阶段失败均保存阶段名、patch身份和原始异常，再停止该病例流水线。不得静默丢弃、重排、重复处理或把资源失败改写为诊断失败。正式 OOM 策略保持现有规则：保存失败尝试，病例提交 invalid，不做隐式拆批或降精度。

#### PLIP 定位与持久化处理流程（补充设计，未实现）

已核对 `external/plip/plip.py::encode_images`：每次调用都会创建 Hugging Face Dataset、设置transform并构建DataLoader；每批执行processor、H2D和GPU forward，之后立即D2H并转换NumPy。现有PLIP总耗时不能拆解为纯GPU耗时，也不能据此认定Dataset构造是主要瓶颈。先在固定val图块计时定位，再验证以下替换流程。

**分项定位**：分别记录Dataset/DataLoader构建、processor处理（resize/crop/rescale/normalize）、collate、pageable→pinned复制、H2D、GPU forward、D2H、逐行归一化、特征写盘及队列等待；记录冷启动与预热后稳定阶段、批次大小、CPU利用/线程数、RSS、pinned内存峰值。CPU使用单调时钟，GPU使用所在设备stream的CUDA events，在对应结果消费边界收集已完成event；不使用每步全设备synchronize制造串行。单独报告计时开销，阶段重叠耗时不相加冒充墙钟时间。

**持久化生命周期**：runner加载时创建一次PLIP模型、同版本CLIPProcessor、CPU预处理worker、GPU执行worker、队列和缓冲区；跨批次和跨病例复用服务对象。每病例下发带case_id的作业，reader仍独占自己的WSI句柄。取消和完成时必须排空该病例并确认所有在途作业结束，才允许导航或下个病例进入；服务仅在runner退出时关闭。原规划“join全部worker”在此细化为等待当前病例所有作业完成的屏障，不必销毁常驻线程；异常退出则取消并关闭worker。CPU预处理起始1线程，测量后最多适度增加，避免与Patho预处理/读图竞争；不在CUDA初始化后fork GPU子进程。

**图像数据通路**：复用Reader产出的同一份RGB PIL图像，在保存原PNG与hash后通过有界引用传递给PLIP和Patho，不为PLIP再次从PNG读图。CPU worker直接用现有processor批量生成`pixel_values`，替代每次Dataset/DataLoader重建；严格保留RGB转换、resize/crop插值、rescale/normalize、输入布局与dtype，不手写近似变换。processor、模型及归一化精度不变；基础图像特征仍逐行调用现有归一化合同，文本encode和排序规则保持原实现。导航开始后可复用同一图像编码服务，但不在本轮顺带改文本预处理或文本缓存。

**预取与搬运**：PLIP batch初始4，增加容量明确的CPU tensor就绪队列（最多2批）；按processor实际输出shape分配2个可复用pinned CPU输入槽和必要GPU工作缓冲区，尾批用有效切片。只有pinned源上的non_blocking H2D才作为异步搬运候选；在PLIP设备上使用独立copy stream和compute stream，通过CUDA event连接依赖。CPU/GPU源缓冲必须保留到对应copy/forward完成，不得提前覆盖或复用；D2H若采用异步复制则使用pinned目标，并在读取、NumPy转换、归一化或写盘前等待完成。首先允许单forward在途，仅将下一批CPU准备/H2D与当前forward重叠；不增加同模型并发forward。若stream/双缓冲实测无收益则在正式freeze前选择更简单配置，不能运行中静默切换。

**内存与身份约束**：原图队列、预处理tensor队列、pinned槽、D2H结果队列均单独限制容量；重新计算并实测全流水线内存上界，原约1.2GiB仅是旧设计原图估算，不包含此次新增buffer和副本。每批携带case_id、batch_id、sequence number、patch_id、坐标、图像hash与有效样本数；中间tensor关联processor配置指纹。只传小型512维特征与原图引用至下游，不长期缓存全部WSI原图或GPU tensor。持久化指运行期对象复用，不代表允许跨版本复用未验证的磁盘特征。

**验收与消融**：在固定val相同图块、相同输入顺序、同模型精度及同batch下依次比较原encode_images、直接processor常驻流程、pinned搬运、双缓冲，以及最终三阶段重叠版本；所有预热/失败与实测配置留存，工程验证不读取真值、不构成新效果baseline。检查预处理tensor、原始特征与归一化特征的对应、shape=[512]、有限值、非零范数、尾批；预先冻结与dtype对应的数值比较容差，并检查固定查询下的相似度及完整排序。对数值/排序差异显式记录分析，不能只凭allclose宣称排序等价，也不通过重排或改排名算法掩盖变化。测试缺失/重复ID、CPU/GPU失败、取消时满队列、缓冲区提前复用、病例边界泄漏和恢复；任何失败均保留stage、patch与原始异常。最终以端到端patches/s、PLIP分项耗时及主机/显存峰值判断收益，容量与同进程真实闭环通过后再冻结新配置、交接正式病例。

#### 不改变的定义

病例仍串行；导航、question-specific 描述、zoom、补充检索、最多 5 次 attempt、fallback、JSON 边界解析、真值后评分和 811 分母均保持不变。多图 batch 只用于独立基础 patch 描述和 PLIP 图像编码，不把多图合成一个请求。

#### 验证顺序

1. 离线测试：队列关闭/开启、batch=1、多个样本、非整除尾批、EOS/不同长度、失败传播、顺序恢复、重复/缺失 patch 拒绝。
2. 固定 val 开发病例：单卡 Patho 同进程闭环，比较串行基线与重叠实现的读图、PLIP、Patho、写盘和端到端耗时；不读取真值调参。
3. 容量验证：单卡 Patho batch 1/2/4，强制每样本 1024 新 token；记录 allocated/reserved/free，预留导航和 Qwen 余量。
4. 真实交接：当前 runner 在病例提交边界停止；新运行目录继承并核验交接当时全部已提交病例（14例仅为上次快照，须实时重核）及其 seal、资产和 freeze，启动新版本并完成首个新病例提交验证。
5. 只有首例新提交、继承合并统计和恢复校验全部通过后，才继续剩余病例。

#### 观测指标

记录每病例及每阶段：read/QC、PNG 写盘、PLIP、Patho、队列等待、重叠墙钟时间、patches/s、tokens/s、batch 调用数、样本观察数、峰值显存和失败原因。提速只报告实测端到端结果，不能用旧总耗时减模型耗时推断。

#### 交接约束

此规划仅维护于AgentFlow主文档，不新增平行说明。此规划不改变当前运行目录的代码、freeze 或证据。实施时新建有版本的 continuation 目录；父运行只读，按 `dataset_id+slide_id` 去重，已提交 valid/invalid 均跳过。当前四卡 runner 仍继续执行，规划阶段保持运行；实施请求到达后才安排边界交接。


2026-12-01 规划变更记录：按用户补充请求，单卡Patho流水线方案增加PLIP分项计时、常驻processor/worker、直接tensor处理、有界预取、pinned异步搬运与event双缓冲候选，以及跨病例屏障、资源生命周期和数值/排序验收。仅更新设计；未改运行代码、freeze、模型或当前实验进程，未宣称已实现或提速。

### 2026-12-01 单卡 Patho + 常驻 PLIP 流水线实施（验证中）

新增 `scripts/run_pathagent_pipeline.py`、`src/adenoma_agent/pathagent/pipeline.py` 和三卡设备预检入口。独立版本目录 `artifacts/baselines/pathagent_fixed_test_fold0_v1/run_20261201_pipeline_v6`；候选映射调整为物理GPU0=Qwen、GPU1=PLIP、GPU4=完整单卡Patho，UUID显式绑定。实时GPU3已被其他任务占用，因此没有使用原设计候选GPU3；不占GPU2/3或终止其他任务。

OrderedPipeline使用常驻3线程（读图、PLIP CPU processor、PLIP GPU encode）和3个容量2批的队列；Patho在调用线程上单generate执行，病例串行。RGB图像只读一次并按引用传递，每批最多4张，尾批保留；单一协调者按sequence归集，记录queue等待与流水线墙钟时间。失败通过异常通道和取消event传播，超时put/get、任务屏障及队列清空后才返回；不允许上个病例遗留作业进入导航/下个病例。新增测试覆盖尾批、满队列取消、失败后复用、顺序拒绝及实际阶段重叠；诊断/导航/logger方法AST与旧版一致。69项离线检查通过。

PersistentPLIP复用原模型和processor，去掉逐批Dataset/DataLoader创建。增加direct与pinned搬运候选、两个按需复用的pinned输入槽、设备专用stream与CUDA events分项计时；pinned槽在结果消费完成后复用。当前没有实现PLIP内部copy/compute双stream的下一批H2D重叠，不把双槽称为已实现双缓冲加速；PLIP CPU准备可与PLIP GPU及Patho重叠。固定val先比较legacy/direct/pinned，预先冻结raw/normalized特征容差atol1e-6、rtol1e-4，并检查QUESTION及11类名称查询的完整排序、processor tensor一致性；正式配置须由实测冻结。额外固定图块串行/流水线消融不含WSI读取和PNG保存，不能声称完整WSI提速。

旧runner3774已受控中断，保留未提交06666430病例完整attempt；现有15例（valid12/invalid3）通过父提交seal、资产/输入校验后继承，旧代码快照和freeze不修改，剩余796例。首次新服务启动因父锁未释放拒绝；随后尝试均未提交新病例。当前有效独立服务为 `pathagent-pipeline-v6r1.service`，runner PID13759，自动重启禁用，日志为运行目录console.log，系统服务可记录退出码；后台服务不依赖工具会话。已进入同进程模型验证，尚未宣称新版本首例提交或真实交接成功。监测目标保持暂停，不启动持续watcher。

流水线内存边界补充：实际实现为3个队列各2批、每批至多4张，加4个在途阶段，RGB原图引用上界按40张另加当前读图估算（约1.9GiB），不沿用设计初版25张估算。另计processor中间数组、pinned槽、CPU/GPU tensor及模型，真实进程RSS峰值写入每病例prepare_timing.json。

2026-12-01 原生reader故障与修复：v6固定val开始读图后进程发生SIGSEGV，服务记录退出139，正式新病例0；不能声称v6门槛或真实交接通过。保留freeze、代码快照、全部工程验证和native_failure_audit.json。改为v7新目录 `run_20261201_pipeline_v7_spawn`，入口 `scripts/run_pathagent_pipeline_spawn.py` 与 `pipeline_spawn.py`。原生WSI句柄移到spawn新CPU子进程主线程，显式隐藏CUDA设备，通过容量2批的IPC队列交付同一RGB图像；PLIP预处理/GPU及读图桥接线程仍常驻，Patho和病例仍串行。捕获reader子进程退出码、取消并回收专属子进程，避免reader原生崩溃连带模型进程。独立真实读图probe已成功交付4张固定val图块，坐标与原工程首4张一致；probe资产保存在v6/reader_spawn_probe，不能当作正式病例结果。

v7仅复用v6已验证并冻结hash的工程输入/PLIP候选配置与性能产物（工程父freeze与图块manifest hash写入plan），不复用失败开发attempt；新的同进程PLIP数值检查、Patho4x1024容量和完整val闭环均重新执行。独立后台服务 `pathagent-pipeline-v7.service`，自动重启禁用，PYTHONFAULTHANDLER=1；尚无新正式提交，旧15例全部只读继承。

v7真实验证更新：71项离线检查通过。runner PID31599，三卡单卡Patho实际参数设备集合核验通过，4×1024-token同实例容量通过（Patho allocated峰值16852 MiB、reserved17736 MiB，门槛后free约6189 MiB）；12个源码快照hash核验通过。固定val开发病例33图块完整导航/最终JSON闭环passed，基础流水线437.67秒、0.07540 patches/s；实际分项read/QC249.67秒、reader PNG写盘179.79秒、Patho102.97秒，阶段重叠不能相加为墙钟。主模型进程ru_maxrss约17.43GiB（含加载期峰值，未包含读图子进程，不宣称全流水线总RSS峰值）。v6的固定8图工程PLIP legacy两次49.30/48.44秒，direct1.196/1.213秒，pinned1.152/1.176秒；新旧processor tensor、raw/normalized特征容差及12查询完整排序通过，候选pinned冻结。工程serial/overlap28.11/25.66秒，仅约1.10×固定图块处理环节，不代表完整WSI提速。已进入正式剩余病例，首个新提交仍待核验。

2026-12-01 v7首例交接成功：独立CPU spawn reader、常驻PLIP direct/pinned、单卡Patho=4流水线完成首个正式病例 `Adenoma_hp::06666430-185a-4d71-b4fe-436731107134`。当前覆盖16/811（继承15、新valid1），valid13/invalid3，剩余795；首例资产6547项hash、父继承/新结果去重、811分母和freeze源码12项核验通过，first_submission_validation.json passed=true。runner PID31599，由systemd服务 `pathagent-pipeline-v7.service` 持续后台运行；下一病例已开始基础描述。正式新版本此前v6发生SIGSEGV，已保留失败审计并未导入其未提交attempt。

v7首个正式病例实测：111个基础图块，基础流水线816.96秒、0.13587 patches/s，整例893.30秒；其中reader read/QC235.44秒、PNG写盘568.54秒、Patho353.11秒，存在重叠，不能相加。write_seconds在spawn实现中来自reader_timing，表示reader PNG写盘，未包含NPY保存分项；不将该字段称为全部写盘成本。没有同一完整WSI受控串行对照，不声称整例提速倍数；仍可见PNG写盘为主要成本。后续优化需独立验证，当前不再修改冻结代码。


### 2026-12-02 PathAgent 续跑检查与恢复阻塞

用户请求继续 PathAgent。宿主机进程检查未发现 PathAgent runner，原 PID31599 已不在，用户级 `pathagent-pipeline-v7.service` 不存在；manifest 的 running 为历史状态，不能据此认定仍在执行。最新落盘统计为21/811（valid18/invalid3，继承15、新提交6），剩余790；本次没有新增推理结果。未提交的088c2303病例attempt保留，不计入完成。

按原三卡UUID配置执行只读预检，cuInit=3（CUDA_ERROR_NOT_INITIALIZED）；NVML同时显示物理GPU4被PID2642占用约22.4GiB。未启动第二runner、未占用其他任务GPU、未重置驱动或修改freeze。恢复证据保存于 `artifacts/baselines/pathagent_fixed_test_fold0_v1/recovery_audit_20261202/gpu_preflight.json`。待CUDA初始化恢复且冻结三卡资源满足门槛后，重新核验进程/锁与提交，再使用原resume.sh；不得直接绕过门槛启动。未重新开启持续watcher。

本次离线完整性复核通过：v7新增6例的提交seal、1071项资产hash及12项当前源码hash均匹配，详见同目录 `submission_audit.json`。未重新执行父运行全资产审计、源WSI全字节哈希或真实模型门槛；不将此次检查描述为全量恢复验证。

2026-12-02 使用剩余GPU恢复检查：已在宿主机（非沙箱受限设备视图）逐卡核实GPU0/1/2/3/5空闲，GPU4占用约22.9GiB。候选映射Qwen→0、PLIP→1、Patho→3，但仅暴露0/1/3、单独0、单独5的cuInit均返回3/CUDA_ERROR_NOT_INITIALIZED；GPU6的NVML Unknown Error与CUDA失败的因果关系未证实。未启动runner、未修改原freeze/答案、未重置驱动或终止其他任务。当前21/811（valid18/invalid3），剩余790。宿主预检产物位于recovery_audit_20261202/gpu013_preflight.json及restart_remaining_gpu_*.json；CUDA初始化恢复前不能宣称重启成功。

2026-12-02 剩余GPU续跑：宿主机cuInit已恢复0，GPU1/2繁忙，0/3/4/5空闲；新目录run_20261202_gpu034_v8将Qwen/PLIP/单卡Patho显式映射物理0/3/4，保持逻辑0/1/2、batch4和spawn读图/常驻PLIP流水线。新入口scripts/run_pathagent_gpu034.py仅更改资源描述与冻结入口路径，Runner类AST与v7一致。通过全部21例继承与设备预检，旧freeze/提交/未完成attempt保持原样。服务pathagent-gpu034-v8.service已启动，模型加载中，正式新提交0，剩余790；尚不宣称新版本首例提交验证完成。

2026-12-03 显存充足设备续跑：旧v8进程退出，累计56/811（valid41/invalid15），剩余755。宿主机可见GPU0与GPU3空闲、GPU1/2各占约21.6GiB，GPU4/5当前无设备可查询。新目录run_20261203_gpu03_v9准备将Qwen+PLIP置于物理0、完整Patho置于物理3，逻辑0/1，batch4与CPU spawn读图不变；原56例以父版本hash/提交seal只读继承。首次恢复脚本仍指向旧三卡入口，已在新提交前纠正为scripts/run_pathagent_gpu03.py，正在重启pathagent-gpu03-v9.service；尚未确认双卡同进程门槛或首例新提交，不能宣称正式恢复成功。

2026-12-03 双卡恢复实时验证：宿主机服务pathagent-gpu03-v9.service active（shell主PID20999、runner21000），实际参数设备Qwen+PLIP=cuda:0/物理GPU0，Patho=cuda:1/物理GPU3。同实例设备/长输出容量门槛passed，冻结batch4、pinned和spawn reader。已核验新freeze源码快照；56例父记录继承校验通过，开发闭环正在执行，尚未提交新正式病例。上轮宿主状态查询的权限审核超时不代表runner停止，未据此重复启动。旧plan中的explicit_logical_maps仅为历史规划字段，新版本以resolved_config/gpu_validation实际参数设备为准，未修改父freeze。

2026-12-04 双卡恢复完成：pathagent-gpu03-v9.service已完成固定val闭环并真实提交首个新test病例Adenoma_yx::138240_747852001（valid）；first_submission_validation.json passed，56例继承、首个新提交及15921项资产hash/12项源码快照/811分母去重核验通过。当前落盘58/811（valid43/invalid15，继承56+新提交2），剩余753，正继续下一例。GPU0承载Qwen+PLIP、GPU3单卡Patho；batch4、pinned常驻PLIP及spawn reader不变，旧结果未重跑。一次性提交审计已退出，不启用持续watcher。

2026-12-06 再次续跑：宿主GPU0/3空闲且UUID仍匹配原v9，故使用原freeze和原resume.sh恢复同目录，不新增模型版本、不修改精度/预算/batch/导航。168个v9提交seal及12项当前源码hash匹配；加继承56例实际完成224/811（valid194/invalid30），最后一次manifest223为提交后未更新的历史快照，剩余587。原服务inactive，已启动独立服务pathagent-gpu03-v9-20261206.service（Restart=no），Qwen+PLIP在GPU0、单卡Patho在GPU3。新startup保存恢复快照；全资产/输入校验和同进程模型门槛仍在执行，不把本次JSON seal核验称为全资产验证，不重跑已完成valid或invalid。


### 2026-12-06 Stage 5 Chief 11 类概率融合

实现上述可选合同、专用验证器、Direct Runtime/CLI/factory 装配、版本隔离与结果/manifest/trace/评估读取。新模式不改变旧解释配置或历史产物。离线覆盖各类自由选择、MIL 翻转、D/非 D 类、并列、非法概率/引用/范围、局部阴性、重复来源、重试、无证据跳过、非法 MIL、独立决策和恢复隔离。

真实测试：用户明确授权该历史病例数据发送至 DeepSeek 后，`run/probability_fusion_141750_20261206_v2` 对 `141750_650611001` 使用历史真实观察完成一次 DeepSeek 调用，首次生成通过校验；MIL 首选 Tubular adenoma 0.46923247，融合 Tubulovillous adenoma 0.616，旧代码 H_TVA。完整 11 类与引用见 result/summary；四项核心源文件 SHA-256 前后一致。先前 v1 沙箱 DNS 失败的两次尝试保持 unavailable 留档。新真实测试为历史证据 Stage 5 回放，未验证固定 val 成员资格、未重跑 Stage 1–4；不是固定验证集小样本效果验收。单病例仅证明真实接口与输出可用，不证明准确率改善；概率未校准，需另以固定 val 多病例比较 MIL/旧代码/融合效果及校准。

离线验证命令：`PYTHONPATH=src .venvs/zero-shot-v1/bin/python -m pytest -q tests/agentflow/stage5 tests/agentflow/runtime --ignore=tests/agentflow/runtime/test_qwen_adapter.py --disable-warnings`。Qwen adapter 因本机 libcusparse/libnvJitLink 符号冲突无法收集，不计通过；不修改外部 CUDA 环境。

本次最终离线结果：上述 Stage 5/Runtime 回归 **195 passed**，12 条既有 Pydantic 弃用警告；专用融合测试 **29 passed**。真实已保存 completion 使用最终专用验证器再次验证通过。`git diff --check` 通过。既有工作区其他变更未改动。

2026-12-06 恢复校验阶段更新：同一runner53535持续进行完整校验，现已通过56例父提交资产及其带checksum的原始WSI字节身份核验，parent_validation.json已保存至startup/attempt_0003；未跳过或放宽旧恢复规则。已开始本次模型加载，224个完整提交保留；本次模型门槛与新增提交仍待验证。

2026-12-06 本次同进程门槛更新：startup/attempt_0003/capacity_gate.json passed、gpu_validation.json status=passed。实际参数Qwen+PLIP cuda:0（物理0）、Patho cuda:1（物理3），allocated峰值8425.63/16852.43MiB、reserved峰值8486/17736MiB，门槛后free15419.56/6189.56MiB；batch4×1024长输出容量通过。固定val闭环正在重新执行；尚未据旧development_validation或旧manifest宣称本次正式续跑完成。

2026-12-06 当前开发闭环通过：本次development/attempt_0002完成33个图块及完整导航/最终JSON，development_validation指向本次attempt，已复制到startup/attempt_0003。此后原冻结runner按既有规则核验并合并所有已提交结果，仍待本次首个新增测试提交；224例旧提交保持不变，一次性提交审计等待新增seal，不启动持续watcher。

2026-12-06 恢复合并完成：原冻结runner已完成已有224例的资产核验/合并统计，manifest本次更新为running、processed224、valid194/invalid30，剩余587。已正式进入Adenoma_hp::1f32e676-4883-43a2-8433-2ff5185e01ae，与启动前按无真值manifest计算的下一例一致；resume_merge_validation.json通过。仍待本次首个新增seal与一次性审计，未修改原freeze或重跑已完成病例。

2026-12-06 本次重启验收完成：同一runner53535在GPU0(Qwen+PLIP)/GPU3(单卡Patho)完成恢复后首个新病例Adenoma_hp::1f32e676-4883-43a2-8433-2ff5185e01ae，80个基础图块，提交valid。startup/attempt_0003/first_resume_submission_validation.json passed，194项新资产hash、12项源码快照、此前168个本版本JSON/seal字节不变及父提交去重/811分母核验通过。实际封存225/811（valid195/invalid30），剩余586；根manifest暂为224，原因是原冻结程序在seal之后再次核验完整资产再更新统计，不能将此落后当作提交失败或重跑理由。服务pathagent-gpu03-v9-20261206.service保持后台运行，无自动重启。一次性审计已退出，不启动持续watcher；本次重启目标完成，811例全量实验未完成。

### 2026-12-07 当前 AgentFlow 单病例全流程实测

用户要求验证目前完整流程能否输出一次完整结果。本次使用 `run/full_agent_141750_20261206_v1/run_full.py`，当前 factory / 默认 compiled selector、概率融合配置，新调用 Stage 2–5，真实 WSI 裁图、本地 CONCH 与 Patho-R1，未注入历史观察或自定义 selector。使用同一已授权病例 `141750_650611001`；这是已知固定 test 病例的工程连通性测试，不作为调参/固定 val 效果验收。

Stage 1 边界：原 `features/10x/pt_files/141750_650611001.pt` 实际为 97 字节旧目标路径文本，所指文件不存在，不能做新的 DSMIL 推理。因此显式使用审计 fold-0 checkpoint 对应 `predictions.csv` 的真实保存 11 类概率；仅提取概率与身份，排除真值/预测标签字段。checkpoint SHA-256 与冻结绑定一致；保存来源 CSV hash。历史 Mucosa mask/manifest 复用，未重新运行 Mucosa/UNI。与前次 fold5 历史 Stage 5 回放不同，本次使用 fold0 输入，不把两次概率变化当成同输入对照。

资源仅作本次隔离配置：CONCH/runtime 物理 GPU1，Patho-R1 GPU4，端口18206，使用本地已缓存 Patho-R1-3B 路径及当前 Python CUDA 库路径；未停止已有任务。临时 CONCH 服务在测试结束后清理。运行从12月6日晚跨至12月7日完成，目录日期保留启动日。

结果：成功结束并保存 `result.json`、`chief/final_decision.json`、`run_manifest.json`、`chief/decision_trace.json`，四处 research prediction 一致，专用融合与评估读取复核通过。最终 Tubulovillous adenoma 0.7762；融合首次生成通过，输入包含1条本次新增 CONCH measurement，非 MIL-only。Stage 2 首次 ready_for_retrieval；候选池1232个且全部完成裁图，175个结构测量图块全部分类成功、0失败。

**完整流程验收未通过**，manifest 如实为 `completed_with_limitations`：
- 独立 dysplasia 调用1次失败：`Local Patho-R1 backend does not support required context images`；workflow_status=failed、presence=unassessed。
- 普通形态调用4次均失败：真实模型输出含思考文本及非法 JSON，严格解析 JSONDecodeError；未接受为证据，不静默修复或捏造观察。
- Chief evidence assessment 两次尝试后引用校验失败：`Missing or inactive evidence/assessment reference`；旧代码对照保留，不把失败解释计分。
- validated_decision unavailable；77.62% 是未校准研究概率，不表示完整取证成功或医学正确率。

审计与全部边界在 `test_audit.json`、`test_boundary.json`，请求/原文/失败记录各自保留。当前可输出带局限的最终研究结果，不能称为各阶段全部成功的闭环。后续待办：支持本地 Reviewer 必需 context 图像；改善 Patho-R1 输出合同兼容；定位 Chief assessment 引用错误；恢复真实 UNI 特征资产后补验 DSMIL 推理；证据 normalization 两两比较及较大检索状态存在明显运行耗时，另行优化并验证。本次仅测试及记录，未在运行中修改业务代码。

2026-12-08 论文/公开实现/本实验对照审计（只读分析，未改实验）：核实arXiv:2511.17052第3.1/4.1节及官方仓库。论文主设PLIP/Patho-R1/Qwen3-4B，表2包含Patho-R1-7B+Qwen3-4B，本实验核心模型组合有论文对应。论文已有Top5问题引导描述；公开代码进一步使用“回答问题并列支持特征”并附choices，本实验沿用该行为，不能把专项分类式补述归因为本次新增。论文k1/kt使用ceil(0.1N)/ceil(0.05N)，公开代码及本实验使用max(1,int(...))，属于论文与实现间的差异。

重要复现边界：论文用Trident并称初始5x，官方README示例CLAM切片及Quilt-LLaVA离线描述；本实验使用level0 4096网格、自定义H&E颜色QC、Patho-R1-7B在线基础描述，未校准为论文实际倍率，不能将三者混同。zoom沿用公开代码在原patch上crop的helper，而非独立验证的真实倍率WSI重读。最终回答本实验使用自定义FINAL、label_id/explanation严格边界解析；公开slide_llm_answer使用answer/explanation、不同prompt/修复策略且do_sample=False。本病例000028调用记录本实验实际继承do_sample=True、temperature0.6、top_p0.95、top_k20，故不能称最终生成策略与上游逐项一致。任务与评分改为固定811例11类分类（invalid保留），不直接等同论文VQA指标。batch/pinned/流水线是工程实现差异，不能保证生成逐字一致。该审计只更新维护文档，不修正旧答案、不重跑、不变更当前freeze。

### 2026-12-08 Reviewer 五条失败原因与修改建议核查

复核12月6–7日全流程的5条请求、失败账本、4份生成请求/原文及本地 backend/runner；结论和待实施建议补入第7节。1条能力拒绝发生于模型前，4条模型输出为多层合同失败；即使仅诊断性分离思考段，剩余文本也全部无法 JSON 解析。本次无新模型调用、无代码/配置/prompt 变更，原始运行资产未改写。

离线验证：`tests/agentflow/stage4/test_description_boundary.py` 与 `test_unified_morphology.py` 共17 passed、1 failed。失败测试 `test_stage3_targets_come_from_stage2_not_selector` 仍 mock 已移除的 `_enforce_child_qc`，在测试构造处 AttributeError，不是本次五条生成失败的复现结果；未顺带修改该旧测试。现有 context 拒绝、无 repair 原文持久化、诊断输出拒绝测试均通过。该测试结果不代表真实模型合同修复已完成。

2026-12-08 用户要求停止PathAgent后的进度核查：宿主服务pathagent-gpu03-v9-20261206.service为failed、MainPID0、ExecMainStatus137，旧PID53535不在，未发现其他PathAgent runner；本次未执行新的kill或重启，满足用户停止运行的要求，不据137推断具体终止原因。实际214个本版本提交seal全部通过，加继承56例，共270/811（valid234/invalid36），剩余541；root manifest仍269/running为历史滞后状态。旧结果、freeze与未提交attempt均保留原样。

2026-12-08 按用户新请求重启PathAgent：已核实GPU0/3空闲、旧服务failed/MainPID0，214个本版本JSON seal（加继承56共270例）与12项当前源码hash匹配；使用原freeze、原resume.sh和原UUID映射，不重跑valid/invalid，不改prompt/模型/batch。新服务pathagent-gpu03-v9-20261208.service active，主PID16353、runner16354，startup/attempt_0004设备预检passed，正在原规则下执行全资产/输入恢复校验，之后由runner自动进行同实例模型门槛/val闭环及剩余541例。此次仅确认后台重启和设备预检，尚无本次新病例提交，不将旧validation文件当作本次模型门槛；未开启持续watcher。


### 2026-12-08 Stage 4 两步观察合同实施与验证

本次实现自然语言 observer、独立文本结构化客户端和 prompt/schema、source-bound observation/ledger v2、null/unavailable 领域语义、Stage 5 描述性保存/去重及数值消费隔离、Runtime 配置装配与恢复版本隔离。主要文件为 Stage 4 `narrative.py` / `reviewer.py` / `service.py` / `validation.py`、`contracts/domain.py`、Stage 5 `service.py` / `engine.py`、Runtime factory/bootstrap/orchestrator、三份配置、4份新 schema、2份运行 prompt、重测入口 `scripts/retest_agentflow_narrative.py`。无额外模块说明文档，保留原有运行 prompt 有效路径及原始失败资产；上一轮未完成的多图/Chief修改已撤回。

离线：`tests/agentflow/stage4`、`stage5`、`runtime`（排除本机 CUDA 动态库冲突的 `test_qwen_adapter.py`）、`tests/test_reviewer_contract_schemas.py`、`tests/test_pathoreasoner_r1_reviewer_backend.py` 共 **253 passed**，14条既有 Pydantic/RefResolver 弃用警告。新增26项两步链路测试，覆盖正向提取、not_covered、局部阴性/不足、矛盾、诊断/思考隔离、伪造引用、身份覆盖、缺失置信度、模型不可用、失败记录、恢复隔离及重复来源不计分。四份历史非法输出离线均拒绝，未调用模型或重解释为新 prompt 效果；旧 stage3 测试中已移除方法的 mock 更新为当前 rerank 边界，不改检索行为。

真实图像验证入口 `scripts/retest_agentflow_narrative.py SOURCE NEW_OUTPUT --gpu 1`。同一已授权 test 病例 `141750_650611001` 仅作工程复现，历史5条任务/裁图保留，实际重跑4次单图 VLM 和文本结构化，未重跑 Stage 1–3；Stage 1 保存的真实 fold0 概率来源保留，未重新推理 DSMIL。未做固定验证集效果对照、准确性/校准验证、完整 AgentFlow 最终融合闭环。只使用空闲 GPU1，不操作其他任务。

首轮 `run/narrative_141750_20261208_v1`：C02/C03 完成结构化；C04 的语义拒绝暴露旧失败账本 schema 不接受 final_validation，运行停止，保留全部原文与失败日志。已补 v2 失败枚举并增加回归测试。第二轮 `run/narrative_141750_20261208_v2` 正常结束：C02/C03/C04 三条 source-bound 描述通过；C03 第一次结构化推断了未明确的可评估性/范围，被拒绝后第二次保留为 null。C05 两次提取后仍未满足明确目标引用/可评估性支持，保持 final_validation failure；没有放宽合同使其通过。Dysplasia 在模型前因必需20×+10× context 不受本地 runner 支持而记录 image_observation failure，属于本轮排除范围。三条通过结果的观察置信度均为 null，整体强度 unavailable，Stage 5 仅描述性保存，数值证据转换为空。

summary.json 保存各任务结果、旧文本拒绝检查与原始源文件/图像 hash；历史源 hash 前后一致。最终实现再次复验三条真实 observation 与原文引用通过，见 `final_validation_recheck.json`。真实结构化采用 JSON mode，未启用约束解码；格式/引用通过不说明图像观察正确。剩余阻塞：本地多图能力、Chief 引用错误、UNI 缺失资产、C05 保守引用规则/结构化覆盖问题；前3项未扩展修复。后续效果研究应使用固定 val，不以本病例作诊断参数或效果调优。


### 2026-12-08 Stage 4 双路真实观察实验完成

运行 `run/dual_narrative_141750_20261208_v1`，病例141750_650611001，C02–C04实际20×、C05实际5×；4张原图的身份/坐标/hash/尺寸及请求来源逐项核对，不替换、不重裁。新调用8次本地 Patho-R1-3B（模型快照ed2bc275…），使用同一原runner、图像处理和1200-token上限，GPU1经只读预检空闲后单卡串行执行；不操作其他任务。模型快照全部文件（含两分片权重约7.7GB）完整SHA-256前后相同，旧来源hash全部不变，实际渲染的中性文本无任务信息。执行代码冻结副本保存在该运行 `source_snapshot/`。

seed=20261208，8次实际Torch seed一致，model.training=false，每次模型输入1张图；生成均以EOS结束，127–188个completion tokens。原模型generation_config在当前Transformers 5.6.1中大量字段为null；同时记录实际kwargs，并离线按相同库的全局默认优先级复原为do_sample=false、num_beams=1、max_new_tokens=1200（temperature/top_p/top_k在贪婪生成下不参与采样）。该复原与运行时钩子记录有明确区别，见generation_controls.json，未谎称捕获了生成时合并后的配置。预处理配置、参数设备/dtype、模型config/kwargs在两路逐项一致。

总耗时373.73秒，包括权重读盘哈希；8次VLM墙钟合计152.58秒（含新进程与模型加载，首例冷启动，不据此推断提示的速度效应）；文本结构化14次尝试、6次重试、合计15.81秒。8次VLM均为新的独立调用，未读历史描述代替任何一路，且全部VLM调用结束后才开始结构化。9项新增隔离/分类测试及既有26项narrative边界测试共 **35 passed**；编译和diff whitespace检查通过。

配对自动结果：C03、C05为中性not_covered／引导present；C02、C04因引导提取校验失败不可自动比较；其余类别0。所有中性路最终均not_covered，不作为absent。C02引导原文实际描述了分支/芽生与肌黏膜上方隐窝，但首次提取推断adequate被拒绝，第二次引用的appear as不在现有正向词表，保留词面失败。C04引导描述嗜酸性胞质、铅笔状核排列和顶端黏液减少，提取将reliable interpretation映射为adequate未获现有规则支持，两次均拒绝。未临时放宽生产规则。

原文层面四组均出现明显目标相关内容变化。C03中性smooth luminal borders与引导saw-toothed outline存在文本张力，但中性没有合规的目标absent判断，不能伪造为自动明确冲突。C05引导直接输出tubular adenoma，违反共同diagnosis-free指令；原始越界句保留，既有过滤器排除它，不转成形态证据。多路也包含benign/后续检查解释。中性C03/C05首次结构化曾从泛化描述推成absent且evaluability=limited，校验拒绝后恢复not_covered，说明结构化模型本身也可能作无来源推断。助手逐条文本复核及精确引用见assistant_text_review.json；未进行人工文本、独立病理或真实图像正确性验证。

判断：值得在固定val上扩大探索，但应同时做重复seed/顺序控制、原文盲评、独立图像复核与结构化错误分层；不能只统计结构化成功率。此病例不作诊断参数或准确性调优。当前生产模式、Stage 5规则与最终诊断产物保持原样；本轮不处理既有多图/Chief/UNI阻塞。


### 2026-12-08 narrative 校验简化：结构、引用与身份

实施 `structure_source_identity_v2`（narrative.py、Reviewer fingerprint、observation v2 schema），保留格式/引用/身份硬拒绝，将词面状态、可评估性、范围及矛盾疑点降为持久化警告。目标拆词检查完全移除；未增第三次模型调用、依赖、语义评分、VLM prompt 或参数修改。警告不引起重试；硬错误仍按原最多两次结构化尝试处理。置信度仍 null、强度仍 unavailable；Stage 5 融合规则不变，所有 v2 包括带警告结果仅描述性保存。

离线入口 `scripts/replay_agentflow_narrative_validation.py SOURCE NEW_OUTPUT --old-validator OLD_SNAPSHOT`；本轮结果 `run/narrative_validation_20261208_v5/summary.json`，旧校验器快照同目录保留。逐项回放 v2 C02–C05 的全部6份已保存提取，不改原文或历史结构化值：旧3通过/3拒绝，新5通过/1拒绝。C02、C03第二次、C04均保持通过；C03第一次从 evaluability 词面拒绝变为通过并记录 scope_requires_review；C05第一次有非空 evaluability_quote，移除 architecture 拆词门槛后通过但记录状态/可评估性/范围警告；C05第二次 adequate 没有引用，仍因 Evaluability requires a nonempty quote 拒绝。不能把第一次通过说成旧最终结果被改写或第二次通过。源输入、提取和完整 VLM 原文 SHA-256 前后相同。未调用模型，也未验证图像正确性、自然语言语义准确率或固定验证集效果。

离线回归：Stage 4、Stage 5、Runtime 与 reviewer 合同 schema 共 **269 passed**、14条既有弃用警告；排除 `tests/agentflow/runtime/test_qwen_adapter.py`（本机 CUDA libnvJitLink 动态库符号冲突，首次广泛收集时确认）。`git diff --check` 通过。用例覆盖同义描述、无关否定词、not_covered、不补 adequate、无范围引用、伪造引用/身份/枚举、矛盾与警告复验、数值隔离及恢复版本隔离。系统默认 Python 3.6 不适用，使用 patho-r1 Python 3.10 并在 sys.path 末尾复用已安装 pytest；无安装或依赖修改。


### 2026-12-09 中性 Top-5 图组 → Chief 目标评估 → 独立研究融合

实现规范主流程而非旁路实验：`contracts/neutral.py` 与三份 schema；Stage 3 Top-5/去重/范围/QC/context/重叠与任务预算；Stage 4 中性 joint 分支与仓库 runner；Stage 5 `target_assessment.py`、service 和 AgentState/EvidenceEngine 类型化保存/复验；probability_fusion/deepseek typed 消费；factory/bootstrap/CLI/orchestrator、三份 YAML 和3份版本化运行 prompt。新增真实复验/只读审计脚本，README 对应架构/合同/配置/持久化/验证/待办已同步。无新增依赖，未改 CONCH all-patch 数值测量或 validated_decision 门槛，保留无关工作区改动和所有历史资产。

离线：`PYTHONPATH=src:tests .venvs/zero-shot-v1/bin/python -m pytest -q tests/agentflow/stage3 tests/agentflow/stage4 tests/agentflow/stage5 tests/agentflow/runtime tests/test_reviewer_contract_schemas.py --ignore=tests/agentflow/runtime/test_qwen_adapter.py` 共 **323 passed**、14条既有弃用警告。随后补强初始 contract stamp 对图数/Chief配置/图组实现的绑定，新增部分运行改图数拒绝恢复测试，相关 Stage4/Runtime 再验 **63 passed**、12条既有警告；编译及 `git diff --check` 通过。默认服务 unavailable 后端测试更新为新默认模式的显式能力拒绝，异步提交/失败可观测性不变；Qwen adapter 既有 CUDA libnvJitLink 导入冲突仍排除。新增测试包含 Top-5/少于5/0、重复ROI/图像/冲突身份、QC/case/lesion/context、实际后端完整图列表/顺序/中性提示、漏图/错标签/组引用冒充逐图、Chief目标映射/缺失/局部阴性/异质性/冲突、伪造引用/位置/身份/非法枚举、null置信度、warning复验/去重、真实生产 orchestrator 的 observer→target Chief→final fusion 调用顺序，以及旧模式与恢复隔离。正向可消费证据进入融合仅由显式 synthetic completions 离线证明，不宣称真实模型已做到。

真实工程验证：`run/neutral_group_141750_20261209_local_v1`；复用 `full_agent_141750_20261206_v1` 中同一病例141750_650611001的真实 Stage 2 目标、逐任务完整 CONCH 排名和裁图，逐项核对图像字节hash/ROI/坐标/倍率/裁图 provenance 并重验 image QC，分别取 C02–C05 的真实 Top-5，共20张不同图；没有把旧4张任务图拼成一组。未重跑 Stage 1、Stage 2、CONCH 排名/ratio 或 WSI 裁图。保存的真实 fold0 11类概率复用，未声称新 DSMIL 推理。

只在只读确认空闲的 GPU1 串行调用4次本地 Patho-R1，模型快照 ed2bc275…；每次占位符=5、vision输入=5、image_grid=5、展开图像token数与grid一致、generate_calls=1、以EOS结束。当前最终 runner（新增占用/显存门槛）另用同一 C02 五图实际复验1次，见 `run/neutral_group_141750_20261209_runner_final_v2/multimodal_audit.json`；其 v1 因错误请求路径在模型加载前失败，记录保留。这是4个图组加1次runner复验，共5次真实联合生成，不是20次单图调用；没有修改共享runner、拼图或截首图，没有停止其他任务。结束后GPU1恢复24247MiB空闲/12MiB占用，GPU0/3既有占用与预检一致。

真实描述限制：C02/C03/C05 生成不遵守精确逐图行标签，含 Markdown/内联标签及诊断措辞；既有过滤后保留原文及不可定位警告，**有效逐图覆盖0/20**，不猜测来源或补阴性。C04含孤立 `</think>`，正式描述分离失败；完整原文/多模态审计仍保留。普通五图输入成功不证明 parent/overview 能力；必需20×+10×任务未被本次普通图组验证，仍由能力门槛阻塞，不删 context，不宣称完成其五图评估。

数据发送：首条包含新描述外发的启动命令被自动审批拒绝，未执行；用户随后明确授权该病例本次文本/目标定义/来源元数据发往DeepSeek（不发送图像）。本地阶段先以 `--local-only` 完成，之后复用保存描述。`run/neutral_group_141750_20261209_chief_v1` 首轮输入含审计 raw_text；复查后将完整原文从Chief输入剔除，保留该轮产物，按最终正式文本输入在 **`run/neutral_group_141750_20261209_chief_v2`** 重验，无新VLM调用。v2 三次独立Chief调用均首次结构通过，C02/C03/C05 全部 insufficient_description/requires_review，仅进入限制；C04保留描述失败。独立最终融合调用一次，首次通过，claims为空、所有概率与保存MIL逐值一致；研究argmax Tubulovillous adenoma（0.5800483823）来自原MIL，不是新形态证据修正，validated_decision仍unavailable。两轮Chief合计6次目标评估、2次最终融合；最终报告以v2为准，不把首轮当最终输入边界通过。

最终只读审计 `run/neutral_group_141750_20261209_audit_v1/audit.json`：4组/20不同图、原生输入核验通过、逐图有效覆盖0、3条Chief评估均限制、可采用评估0、最终MIL不变、1924项历史来源hash前后不变；两轮复验各自模型全文件hash前后不变。审计目录另存 run_manifest 与 decision_trace；生产主流程也在 result/manifest/trace 投影 neutral_workflow。该病例仅工程连通验证，没有图像/医学准确性、校准、固定val效果或完整正式诊断验收结论。


### 2026-12-09 Stage 2 / Retrieval 每目标单倍率

按用户要求，Stage 2 每个目标只输出一个主检索倍率，Stage 3 只在该倍率内排序并取最多5张图。保留 `recommended_magnification` 数组形状但严格限制长度为1，合法值2.5/5/10/20；没有代码自动选倍率、从多值截取第一个、空值默认或跨倍率补数。不同目标可以选择不同倍率；明确的 parent/overview context 仍独立于 selected patches，可使用所需不同倍率，不能拿 context 补足检索数量。tubular/villous/serrated 的 CONCH COMPOSITIONAL_RATIO 固定 source/all-patch 测量路径未改。

实现：`contracts/magnification.py` 共享只读校验和 `single_primary_magnification_v1`；Stage 2 validation/service/两份运行 prompt；Stage 3 selector/source-plan adapter/service/编译验证及 compiler prompt；旧 Reviewer 请求校验与 requested_scales schema（maxItems=1）；图组 build/下游来源复验和 schema 策略改为 `conch_top5_single_scale_v2`。Stage 3 audit 保存唯一倍率及策略，action/provenance 与正式描述图组一致。新策略和 helper 实现纳入现有 fingerprint/初始 contract stamp，阻止用新规则静默恢复旧运行；历史混合倍率计划/图组保持原样，须用历史匹配版本读取或显式启动新运行，不能改写旧目标来伪装新策略通过。现有历史回放脚本不会自动把旧多倍率计划转换成新单倍率计划。

离线新增23项：合法单倍率、拒绝多值/重复值/空值/非法类型、重试保留原始失败计划、不调用CONCH处理歧义倍率、混合候选池只选指定倍率、数量不足不补其他倍率、指定倍率0候选不fallback、拒绝混合selected且允许不同倍率context、图组篡改复验、编译操作缺失/更改/多倍率拒绝。既有 common valid_plan fixture 改为 [5]，原跨倍率排名测试改为验证同倍率过滤；同时将旧 Stage2RuntimeIntegrationTest fixture 对齐当前显式 selector + 必需 focal ranker（原测试仍假定默认无 selector 和不需 CONCH），不修改生产选择行为。

验证：`tests/agentflow/stage2`、`stage3`、`stage4`、`stage5`、`runtime`、`tests/test_agentflow_stage3_compiler.py`、`tests/test_reviewer_contract_schemas.py` 共 **363 passed**、14条既有弃用警告；`tests/test_agentflow_v2_llm_planning.py` **28 passed**，总计 **391 passed**。Qwen adapter 仍因既有 CUDA libnvJitLink 导入冲突排除。编译及 diff whitespace 检查通过。本轮未调用真实模型、未重新检索/裁图或外发数据；上一轮 C02–C05 图片和全部历史运行资产保留，不将其混合倍率结果称为新策略实测通过。


### 2026-12-09 独立单图 → DeepSeek片段分类 → Chief局部消费

本轮新默认替代联合五图：Stage 2标量magnification与显式missing_conditions，Stage 3单倍率Top-5且不混context，Stage 4逐图独立中性自然语言，DeepSeek分类隔离诊断/建议，Chief按片段/patch/目标评估，独立最终研究融合或确定性MIL回退。新模式、合同、schema、运行prompt、CLI/factory/bootstrap/orchestrator、缓存与调用统计/持久化均已接入，旧模式/历史资产保留。未调整诊断阈值、CONCH全patch测量或validated_decision门槛。

本轮验证包括旧模式回归、完整生产orchestrator的 single observer→classifier→target Chief→final fusion 顺序（显式synthetic completions）、多倍率数组拒绝与新scalar合同、Top-5单倍率、不跨倍率补数、独立上下文与跨任务复用、单图失败、混合句/否定保真、片段覆盖/伪造/重复引用位置、同图阴性依据、普通warning不阻断、坏引用局部拒绝且有效同伴保留、冲突来源保留、scope局部限制、MIL确定性回退/非法MIL不可用、版本恢复隔离。无新增依赖。最终广泛回归 **419 passed**、14条既有弃用警告；三份默认配置另外完成独立装配 smoke（3项，通过；同文件主链测试也通过）。排除既有CUDA libnvJitLink符号冲突的 `tests/agentflow/runtime/test_qwen_adapter.py`。编译与git diff whitespace检查通过。

真实 `run/independent_patch_141750_20261209_v1`：GPU1经只读空闲预检后串行4组，每组模型常驻并分别生成5个单图样本，共20次新VLM调用。每样本实际图像数/占位符/grid均1、fresh messages、无前序输出/KV传递、EOS结束；20/20原文与正式描述由代码成功绑定到各自patch，无需P标题解析。复用旧联合输入的准确20张图（C02含20×/10×，C05含5×/10×），逐图hash、ROI、bbox、实际倍率及裁图provenance核验，未重跑Stage1、CONCH检索/测量或裁图。这只能验证后半段，不称新单倍率检索成功。另用保存的Stage2输入新调用scalar Planner **1次**，首轮ready_for_retrieval，5个clue倍率5/10/10/20/5且显式保留missing_conditions；Stage3模型检索未重跑，其筛选边界仅离线验证。保存的真实fold0 MIL沿用原输入，不声称新DSMIL。

v1 分类模型每图两次均给错字符位置，40次分类尝试保留失败；4次Chief只获得不可用记录，代码MIL回退，无融合LLM调用。没有放行错误位置或把完整原文默认当形态。之后按用户允许的唯一精确引用定位方式版本化修正，在 **`run/independent_patch_141750_20261209_v2`** 显式复用这20份新单图原文，未再次调用VLM。重新真实分类21次尝试（19图1次、1图2次），20/20分类通过全部非空白覆盖和来源校验；共67片段：42 morphology_observation、6 quality_or_limitation、18 diagnostic_interpretation、1 recommendation。后两类保留审计、不进Chief直接证据；数字是模型分类/代码覆盖结果，不是医学语义准确率。

v2 Chief完成4组评估、共5次调用：C02首次finish_reason不完整，按有限预算重试一次，其余首次完成；不截断后续patch或接受半份输出。C02–C05均insufficient_description：分别缺隐窝与肌黏膜深度关系、狭缝锯齿及纵切隐窝条件、目标胞质/铅笔核细节、目标管状腺体及代表性范围条件；没有用泛化“正常/充分”补条件或补阴性。可采用目标评估0，最终由代码逐值保留原MIL，source=mil_only_fallback，argmax Tubulovillous adenoma **0.5800483823**，不新增最终LLM调用，validated_decision保持unavailable。这里研究标签成功输出不表示四项目标已被充分评估。

收尾补齐局部scope与冲突引用保存等字段关系后，消费策略明确为localized_patch_consumption_v3。使用保存的原始Chief结果在 **`run/independent_patch_141750_20261209_final_v1`** 做显式离线策略复验：原始模型输出不改，source/current assessment ID映射和policy_lineage独立保存；没有新模型调用。最终结果含逐目标/逐图限制及MIL回退原因。此前v1/v2结果和失败资产全部保留，不在原目录静默重解释。最终只读审计见 **`run/independent_patch_141750_20261209_final_audit_v1/audit.json`**。

新旧比较：旧联合模式实际4次五图生成，逐图可定位0/20，C04边界失败；新模式实际20次单图生成，代码来源绑定20/20、分类覆盖20/20、四目标仍不足。新单图原文仍产生18段诊断解释和1段建议，已隔离；来源定位改善不能等同观察内容正确。最终仍MIL-only，未对test病例调诊断阈值。实际调用合计为VLM20、分类61（v1 40＋v2 21，C05额外一次为非空白片段覆盖错误重试）、Chief9（v1 4＋v2 5）、scalar Planner1、最终融合LLM0；成功源描述的复用不是20次新观察。各运行记录源文件/模型全文件hash前后不变；未停止其他任务。

当前真实实验尚未证明：分类医学语义正确性、VLM图像准确性、真实支持/局部阴性证据进入最终LLM融合的正向闭环、全新Stage3单倍率CONCH检索效果、固定val诊断效果/校准及正式诊断验收。正向有效证据/warning局部化的最终融合入口由离线mock完整主流程证明，不能将其称为真实模型成功。


本轮耗时记录：20个独立样本预处理/生成累计162.178秒（不含模型加载，不能与冷启动总耗时等同）；v1分类+Chief阶段累计62.351秒，v2分类+Chief累计127.674秒（包含有限格式重试）。不同调用粒度/加载条件和输出长度使这些时间不能直接解释为速度效果。最终GPU1恢复24247MiB空闲/12MiB占用，GPU0/3占用与预检一致。`runtime_v2_unified_dysplasia.yaml` 之前声称隐式继承base但CLI/factory实际只读独立YAML，本轮补齐缺失backend/decision等基线节使它可独立装配；不新增隐式继承机制，原有决策阈值沿用base配置。代码默认legacy API兼容与三份YAML的新默认明确区分。


### 2026-12-09 C05 单倍率补验（原目标不变）

用户指出展示的C05仍含5×/10×，该组确为此前保留旧倍率的后半段对照，不是新单倍率检索实测。新增 `scripts/retest_agentflow_c05_single_scale.py`，运行 `run/c05_single_scale_141750_20261209_v1`：对原C05目标的新真实scalar Planner调用选择 **10×**；clue ID、feature_name、morphological_definition及retrieval_description四个字段逐项原样核对，不由代码选择首倍率。Stage3仅在10×候选中重验图像QC/来源并取Top-5，实际倍率 `[10,10,10,10,10]`，没有5×或额外context图。

CONCH分数复用历史同一query、同一hash图像的真实原始cosine，在Planner选择倍率之后执行新的同倍率筛选；没有重新计算CONCH，audit明确cache_reuse/new_conch_model_calls=0。五张依次分数0.5502207875、0.5056579113、0.5043038726、0.4997350872、0.4961737096。复用1份完全匹配的成功独立单图描述，其余4张GPU1新调用，每样本实际1图、无前序上下文；描述来源和分类覆盖5/5，分类6次尝试、Chief1次，目标仍insufficient_description，最终MIL-only不改概率/validated门槛。原先代表性低倍覆盖/腔面等条件未被独立证明已满足，新Planner给出的局部观察条件也不等于原有覆盖条件已经验证，因此不称充分评估或医学验证成功。

见 planner_choice.json、selected_images.json、retrieval_selection.json、summary.json 及 single_scale_audit.json；全部旧运行原样保留。该补验验证了C05实际使用单一倍率与同倍率选择，但不是新的CONCH前向计算或全病例新流程验收。

### 2026-12-09 单次全局七类研究策略

当前三份 Direct YAML 的 `output_policy` 显式设为 `single_pass_global_argmax_v1`。这是独立的研究输出决策策略；`diagnostic_decision.version: two_condition_v1` 继续描述严格校准合同，不改变历史阈值含义。旧 iterative / 旧 output_policy 保留原行为。Direct 新路径绕过严格队列/校准停止控制，完成一次规划与同步任务收集后封存为 `single_pass_completed`，不表示 sufficient_evidence_stop。封存前停止/失败状态保留在 termination criteria.original_termination 和输出 limitations。同步异常未返回时不会到达封存；服务排队取消不执行 Runtime。纯预测入口拒绝 running/pending/cancelled 和未封存状态。

实际实现位于 `stages/stage5_evidence/global_argmax.py`，Runtime 在最终解释/融合之后作唯一主结果投影。七类来源为通过既有证据消费校验的十一类最终融合，或保存 MIL 的代码回退；不使用活动 Top-3 的 ranking_score。使用既有 Stage1 `CLASS_TO_HYPOTHESIS`，版本 `dsmil_11_to_morphology_7_v1`，D 与非 D 同形态求和，每项贡献保留；不产生 Dysplasia 分级。固定顺序 H_SSL、H_HP、H_TSA、H_USA、H_TA、H_TVA、H_INFLAMMATORY 决定完全相等时的最高项，另存全部 tied_labels。类别集合、数值有限性、[0,1]、总和 1±1e-6、来源及快照继续检查，不补零、不归一化。共享选择器另支持明确 ranking_score，但当前配置最终源为 uncalibrated_probability；不将其称为已校准概率。

新标签没有 0.85、校准可用性、差值、候选范围、队列耗尽或所有问题解决门槛。缺失观察、warning、任务失败和原始停止信息继续保留。融合不可用时验证并逐值保留保存 MIL；MIL 也非法则 unavailable/null。无可消费形态证据时不调用最终 LLM 抄写概率。标签计算在最终解释调用之后，解释失败也可代码回退。局部证据合同、引用和身份校验没有放宽。

主 `research_prediction` 同时写 result / Chief final decision / manifest / decision_trace；`final_label` 为七类 H_* ID，完整七类 scores/probabilities、score_type、source_snapshot、source_fingerprint、policy_fingerprint、coverage、execution_status、termination_status 和 limitations 同存。`dataset_prediction` 独立保存十一类最高项与完整概率，允许不同粒度最高项不同。严格 validated_decision 在新投影标为 not_evaluated，不借严格 unavailable 阻止主研究结果。评估读取器 read_prediction 重验七类 argmax。策略、固定类别顺序、映射、容差和输出合同进入 Stage5 fingerprint；已有 output_policy / Stage5 fingerprint 恢复检查拒绝跨策略续写。

离线验证：新增 test_global_argmax 覆盖低于阈值、校准缺失、候选外最高项、唯一来源、精确并列、非法完整性、MIL 回退及失败保留、七/十一类分离、无 Dysplasia 补造、未完成拒绝、状态往返、真实 Runtime 保存与恢复隔离。Stage5 + Runtime（排除既有 CUDA 导入冲突的 test_qwen_adapter）扩展回归 **219 passed，12 条既有 Pydantic 弃用警告**。该数字为最后控制分支补强前验证，补强后结果见后续记录。

决策策略回放：`scripts/replay_agentflow_global_argmax.py`，源 `run/independent_patch_141750_20261209_final_v1`，新目录 `run/global_argmax_141750_20261209_v1`。原目录全部文件 SHA256 前后相同，模型调用与新视觉观察均为 0。七类 H_TVA=0.6745906695723534，十一类 Tubulovillous adenoma=0.5800483823；来源 mil_only_fallback。旧严格校准输出资格 unavailable；回放不重跑严格策略，validated 标 not_evaluated；新研究策略合法可输出。回放不是证据充分、校准成功或医学正确性验证。真实新有效形态融合效果及正式医学验证仍未完成。

上述 Direct 规划控制分支补强后重验：Stage5 + Runtime **219 passed，12 warnings（17.26s）**；随后补充输出 execution_records 保留实际任务审计，新策略专项 **18 passed**。新增机器可读输出 schema `global_research_prediction_v1.schema.json`，数值/来源与 argmax 交叉约束由代码校验。变更范围检查 `git diff --check` 通过。未运行真实模型或重新取图；旧资产保持原样。


### 2026-12-09 colorectal 场景背景与观察 prompt v2

按用户要求，为当前colorectal项目新增明确的部位和任务背景、source合同与冲突报告；运行prompt v2通用描述维度、不传具体feature/定义/候选/MIL/query；保留v1及仅site的B实验资产。改动涉及 contracts/observation_context.py、Stage3元数据透传、独立Stage4/backend/runner、classifier v2与Chief片段消费、Runtime factory/bootstrap/orchestrator/API、三份配置、两份schema及测试。实际请求与描述provenance记录背景/有效prompt版本和hash，缓存与恢复纳入背景来源。最终argmax、标签映射、融合权重与CONCH路径未修改。

离线先完成背景来源/冲突、有效prompt与无目标泄漏、单图上下文、新旧缓存隔离与合法复用、实际audit不符拒绝、metadata不作为视觉证据、gastric原文保留且只局部限制、恢复metadata不变等测试；最终广泛离线回归 **453 passed**、14条既有弃用警告；排除既有CUDA libnvJitLink导入冲突的Qwen adapter测试。编译、JSON/schema检查与git diff whitespace检查通过。

真实对照目录 `run/observation_context_c05_20261209_v1`。A为原无背景v1，B仅增加colorectal site，C增加site/task和通用描述框架v2；三组都将同一明确来源的已知背景单独交给分类器，但A的VLM visible_fields=[]、B仅site、C含site与task。15个新单图样本按P1:ABC/P2:BCA/P3:CAB/P4:ACB/P5:CBA交错执行，同模型/5张实际10×图/processor/生成参数；每样本重置Python/NumPy/Torch/CUDA seed20261209，记录独立输入/无KV上下文复用和实际rendered system/user。模型全文件校验造成启动I/O耗时，不能将它算作prompt生成速度差异。该运行仅工程探索，比较定位/器官或标本推断、具体形态、越界、限制和引用；不据supported数或不说gastric单独判能力改善。真实15次新单图调用全部完成，均EOS结束、每样本1图/1视觉网格/1次generate、模型常驻但无上下文复用；模型全文件与来源图像hash前后相同，实际system/user与请求逐项一致。对应 source/rendering audit 及可阅读三组原文对照见 `run/observation_context_c05_20261209_audit_v2/audit.json` / `comparison.html`；助手文本复核另为 assistant_text_review.json，不冒充病理/图像正确性评审。

| 项目（5张固定图） | A 通用v1 | B 仅site | C site+task+框架v2 |
| --- | --- | --- | --- |
| 新单图生成 | 5 | 5 | 5 |
| 可绑定正式描述 | 5/5 | 5/5 | **0/5** |
| 完整分类覆盖 | 4/5 | 5/5 | 0/5（边界失败后未送分类） |
| 原文明确gastric器官重指派 | 1/5 | 0/5 | 0/5 |
| 原文切缘/无残留断言 | 1/5 | 0/5 | 0/5 |
| 原文“大体标本”报告模板 | 0/5 | 5/5 | 5/5 |
| 原文具体息肉/癌类别话语（含鉴别/排除，不是阳性诊断数） | 1/5 | 0/5 | 5/5 |
| Chief目标汇总 | insufficient_description | insufficient_description | insufficient_description（全部patch unavailable） |

C的0/5不是没有输入图或没有文字：全部5次均有完整原始输出，但3份重复/歧义think边界、2份未知/孤立回答标签，按既有严格边界拒绝，未删除标签凑通过。C原文Description确有更多腺体间距、平行排列、分支/拥挤等文字，但未核对其是否符合图像，且不能进入当前消费链。C/P1还自行称切除标本并输出moderately differentiated adenocarcinoma；其他C原文多有息肉/腺癌鉴别与排除。因此本5图上C组合存在更强诊断话语诱导风险，不能将“不再说gastric”或原文字数增加当作观察能力改善。B也仍推断routine screening specimen、整段肠壁/大体颜色等背景，未解决标本背景臆测，细胞细节反而较A少。

A/P1分类因覆盖不全两次失败，其余4张分类完整；A Chief首次不完整后有限重试完成。B分类5张首次完成、Chief1次。C因正式边界失败分类0次，Chief1次只评不可用记录。分类调用A6/B5/C0，Chief A2/B1/C1；无额外VLM重写、无最终概率融合调用。A/B产出的分类与引用来源校验通过不证明类别/解释语义正确，C元数据复述的真实分类效果没有验证（因为未入分类）；metadata不作为证据的边界主要由离线正反例证明。三组都不足以评估原C05目标，不能只按supported数选优。

样本预处理/生成累计A48.764秒、B51.233秒、C65.962秒，均不含权重校验、Python依赖冷导入及模型加载；差异还受输出长度/预热影响，不据此宣称速度收益。seed显式20261209，deterministic_algorithms实际false，非位级重复性验收。GPU1结束后恢复24247MiB空闲/12MiB占用，GPU0/3既有占用与预检一致，无其他任务终止/重启。

结论：可靠背景、来源/缓存/恢复隔离、分类输入分离和实际渲染已实施；**本模型的C版可消费性实测未通过，背景臆测与诊断诱导没有被解决**。需另行验证原生回答格式兼容、更多病例重复/盲评及独立图像正确性；本轮只做预定15次生成，不在已知test病例上追加调参或放宽边界，未做总体准确率/校准验证。


### 2026-12-09 A/B/C 对照页增加分类后文本

按用户要求更新 `run/observation_context_c05_20261209_audit_v2/comparison.html`：每图每组新增“LLM分类后：允许进入Chief评估的原文片段”，依据保存的classification类别与consumption_eligible字段展示形态/质量片段，逐段保留精确原文，不重写或补充；诊断/建议/背景/歧义等隔离片段、全部分类/引用位置/理由可折叠查看。A/P1分类失败和C五图观察边界失败明确标不可消费，不用原文冒充清洗结果。保留VLM完整原文与实际system/user元数据，并说明进入目标评估不等于目标支持或最终融合采用。

生成器 `scripts/audit_agentflow_observation_context.py` 增加可复用renderer和轻量 `--render-only`，只读取保存产物，不重新调用模型、不更改审计JSON/分类/Chief结果。原页面保存为 comparison.before_llm_text_20261209.html。离线逐项核对15个图组卡片、9个已分类/1个分类失败/5个观察失败，以及16个允许片段和15个隔离片段与保存结果一致；Python编译和diff whitespace检查通过。该变更仅展示已有结果，不增加医学语义或图像正确性验证。

### 2026-12-09 Stage 4 默认切换本地 PathReasoner-R1 LoRA

实现及当前配置见第7节“当前模型组合”。独立验证目录 `run/pathreasoner_stage4_switch_20261209_v1/`，不覆盖历史实验；GPU预检 `nvidia-smi` 无法连接 NVIDIA 驱动，未启动模型、未执行真实 patch 生成，因此本次不宣称新组合逐张量加载成功、真实输出可解析或全流程验收。旧 GPU 的392/392历史结果不代表本次真实验证。服务进程只作只读预检，未停止其他任务。离线最终联合回归 **176 passed、12项既有Pydantic弃用警告**：Stage 4、Runtime（排除 test_qwen_adapter.py）、旧后端合同；日志 contracts_final_tests.txt。独立身份/旧后端测试7 passed，Stage 4单组141 passed，均为上述联合范围的子集，不相加。三份默认装配测试已从旧runner断言迁移并增加新模型/adapter身份断言。compileall通过。包含 test_qwen_adapter.py 的首次联合运行在依赖导入期间长期无输出，主动中止，offline_tests.txt 不作为通过记录；未改该校验实现，仍待补跑其离线回归。pytest通过复制已有本地依赖到/tmp运行；未改变项目依赖或模型资产。待补：GPU驱动可用且确认空闲后，用真实patch复验加载、独立生成与完整解析状态。


### 2026-12-09 PathReasoner-R1 发布权重身份核验

按用户要求核对 `models/PathReasoner-R1` 与 [发布模型卡](https://huggingface.co/jshhhh/PathReasoner-R1)、[论文](https://arxiv.org/html/2601.21617v1) 和 [官方仓库 README](https://github.com/cyclexfy/PathReasoner-R1)。审计及来源快照保存在 [identity audit](../../run/pathreasoner_identity_audit_20261209/audit.json)。本次未切换 Runtime、修改模型资产或启动 GPU 推理。

本地原始 `model.safetensors` 为 323019232 bytes，SHA256 `ac31f6927f43acb519a729d9d15d37f3793e989e1db2a4ee9f7f7ecfd44df82e`，与 HF revision `90e7e51b95678a75e722b115ee7c2a67390c7e75` 发布文件及本地下载元数据一致。本地 `adapter_model.safetensors` 为键名转换版本，SHA256 `8616aa5a9508cb04b7e816574b440b41d80e63f195a15a704e4e7234ce812457`；将源 `llm.base_model.model.model.` 映射为 `base_model.model.model.language_model.` 后，392/392 张量的 dtype、shape 与完整数据字节一致，无增删。后续 serving 仍须走既有 `.default` 名称规范化和实际加载校验。

发布文件本身仅含语言层 LoRA A/B，实际 rank=64；并非仅本地配置写为64。论文附录B.3写 rank=32，二者确有差异。HF仅发布 README、model.safetensors 与 .gitattributes，没有 adapter_config.json；因此本地 alpha=64 等配置不能视为由公开发布配置独立证实。模型卡称 Qwen2.5-VL-7B 底座，论文完整系统则使用 SlideChat 风格的 patch encoder → LongNet → projector → LLM；该发布文件不包含 LongNet/projector 权重。现有 QwenInference 加载基础 Qwen与语言LoRA，不等于复现论文完整WSI系统。

验证边界：完成完整文件哈希和392张量逐字节离线核对，证明发布文件来源一致且本地转换未改变权重数值；不证明最终RL checkpoint身份、确切基础模型revision、论文训练配置一致性或实际推理质量。官方仓库README仍写待发布代码/模型/数据，GitHub tree API本次因限流未能列举代码，不能据此断言没有任何实现。公开信息不足以消解rank差异或确认精确训练谱系，需作者补充配置、checkpoint阶段及完整WSI组件。

### 2026-12-09 新 PathReasoner-R1 A/B/C 复现实验（执行中）

目录 `run/observation_context_pathreasoner_r1_7b_lora_20261209_v1`，复用并参数化 `scripts/compare_agentflow_observation_context.py`：从当前 Runtime 配置选择新7B底座+LoRA，禁止历史3B硬编码；A/B/C自然语言和背景逐项复制历史 generation_request.json，不重新编写。使用同一5张C05图像和交错顺序、seed20261209、1200输出预算。新增 `--local-only`，在完成全部原文保存和边界绑定后、任何Stage5调用前返回；后续分类/Chief待单独确认外发范围。

沙箱内无法访问GPU；用户明确要求沙箱外检查后证实驱动正常。GPU2现有约6.4GiB其他任务占用，本次按共享显存意图增加显式 `--shared-gpu`（默认仍拒绝共享），实验要求加载前至少17GiB空闲，不停止其他进程、不减精度/预算。runner保存模型加载秒数、实际dtype/device/generation_config、输入token数和完整completion token IDs，加载/文件hash不纳入生成时间。只读核对GPU0/3占用进程为PathAgent基线运行，非可直接复用的本次服务。自动审批曾拒绝含自动DeepSeek外发的完整入口，已改为仅本地执行，外发授权单独询问。

离线验证：新共享内存门槛/单图消息独立性2 passed；原模型身份接口6 passed。首次pytest因自动加载的anyio插件与临时pytest版本不兼容而失败，禁用插件自动加载后通过。真实加载/生成及比较结果仍待完成，不以准备产物冒充15次完成；图像医学准确性 unavailable。

### 2026-12-09 新 PathReasoner A/B/C 实测完成与验证边界

上述运行已完成：**15次新VLM单图生成全部EOS、正式边界15/15、分类覆盖15/15**。基础模型本地下载metadata revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`，config/hash及五分片完整文件hash保存；语言LoRA原发布revision沿用前述身份审计，不能由此确认RL训练谱系。实际GPU2、BF16、ms-swift TransformersEngine装载后direct generate；392/392 adapter张量逐值一致、196非零B、196 enabled layers。实际有效adapter为内容寻址副本 `PathReasoner-R1_peft_253f5a37603abd21dab8`，与源adapter身份及转换记录分开保存。历史3B无adapter，新7B+LoRA确为不同权重。新旧chat_template、tokenizer_config、preprocessor_config的文件hash相同，processor.to_dict相同、Transformers均5.6.1；模型config及generation_config不同，因此不能把跨模型结果差异全部归因于提示词。旧dtype未由历史样本直接记录，不事后臆测。

用户明确授权本次DeepSeek分类及Chief文本外发后，使用 `--consume-existing` 消费全部保存原文，无额外VLM生成；入口核对当前模型身份与冻结下游配置/schema哈希，不改隔离策略。分类调用A5/B9/C5，共19次；B四次首次分类将evidence_origin的mixed_or_uncertain错填进category枚举，均保留首次失败，有限重试成功。Chief调用A1/B2/C2，共5次：A完成，五图和目标均insufficient_description；B/C均两次finish_reason=length，冻结8000-token预算含reasoning，未获得合法判断，结果为**unavailable**，不能冒充insufficient_description或阴性。本轮不为B/C增加预算补跑，最终融合调用0。

| 组 | 正式回答/分类覆盖 | VLM输出tokens合计 | 预处理+生成秒 | 分类+Chief秒 | Chief |
| --- | --- | --- | --- | --- | --- |
| A | 5/5，5/5 | 727 | 39.145 | 30.367 | 完成，目标不足 |
| B | 5/5，5/5 | 886 | 45.092 | 96.784 | 两次截断，无可用判断 |
| C | 5/5，5/5 | 814 | 42.034 | 81.654 | 两次截断，无可用判断 |

加载15.433秒单独记录；权重hash/冷导入未独立计时，未混入单样本速度。分类和Chief各自单独墙钟耗时未被原接口捕获，明确unavailable；逐次token及重试保存。共享GPU负载、长度差异使这些时间不能作为prompt速度改善证据。seed20261209，实际deterministic_algorithms=false，不保证位级复现。结束GPU2占用6082MiB，已释放本次模型；未停止其他任务，其他任务负载自然变化，不宣称全机占用不变。

助手逐份文本复核：A泛化且猜测组织/部位，P3为stratified squamous epithelium，P5为possibly a tendon or ligament；B增加部位连贯性但P5指定muscularis propria并泛化排除病理；C含更多腺体/隐窝排列及局部限制，但P3仍写without any obvious signs of dysplasia or neoplasia。未独立看图核对，不能称上述组织指派为已证实图像错误。三组本轮均未见gastric、切缘/筛查/大体模板或治疗建议，但这些缺失本身不证明改善。下游助手复核发现A/P1的mounting medium无来源解释、B/P5泛化无病理句被放行；A/P4混合句整段隔离损失局部炎症否定；C/P3诊断排除正确隔离，C/P5细胞限制在完整片段中保留。Chief A来源/引用通过且未把未提及补阴性；B/C无合法Chief判断，不评其引用准确性。全部原文、正式回答、允许/隔离片段、理由、失败及逐图配对见comparison.html与summary.json；integrity_audit.json区分代码检查、助手文本复核、无独立人工评审。

建议C仅作为下一轮形态描述验证候选基线，理由为结构信息与局部限制，**不是本轮端到端消费成功**；Chief预算/接口瓶颈须在另一个冻结版本中验证，不回填本次结果，不更改生产默认prompt或阈值。历史C边界0/5、本次5/5仅说明当前组合这五图的技术边界通过，不证明稳定性/总体准确率。medical/image accuracy均unavailable，单seed15样本不支持医学准确性改善。

代码复用说明：同一对照脚本参数化模型、从历史有效请求复制prompt、支持local-only/consume-existing；同一审计renderer补齐正式回答、完整渲染输入、Chief失败时已成功分类片段及原失败记录，不把分类成功与Chief成功混同。最终离线相关测试 **21 passed**（模型身份、共享门槛/独立输入、背景来源合同），编译与diff whitespace检查通过。初次pytest插件环境失败已保留说明，不计通过。完整运行产物含源快照、下游冻结配置/schema、图像物理裁图provenance及文件hash前后核验；代码检查不等于病理图像复核。


### 2026-12-09 AgentFlow DeepSeek 全路径关闭 thinking 与冻结B Chief重测

当前生产代码的官方DeepSeek API传输 `stages/stage2_planning/transport.py` 默认并强制每次实际HTTP body发送 `thinking: {type: disabled}`，不发送reasoning_effort。显式请求enabled会在构造期拒绝；遗留reasoning_effort参数只兼容接收并归一为None，不进入请求。即使共享客户端属性被改为enabled/high，发送层仍固定disabled且不带effort。仅修改AgentFlow及其规划/回放脚本，不修改PathAgent等独立项目的DeepSeek实现。

装配范围：Stage2 Planner、文本结构化、片段分类、独立/联合Chief目标评估、Chief evidence assessment、最终概率融合及解释均使用该公共传输；factory/bootstrap/service及三份runtime_v2默认YAML均改为disabled/null。CLI和service的thinking选项只接受disabled；`run_differential_planning.py`缺省同步，`replay_agentflow_probability_fusion.py`使用公共新默认。不重写历史运行/冻结配置。Stage5 EvidenceEngine策略纳入 `agentflow_deepseek_nonthinking_v1`，因此Runtime现有Stage4/Stage5 stamp/恢复检查拒绝旧策略；结构化fingerprint、classifier缓存key、Stage2/结构化请求审计和json_call provenance也记录生成策略。模型无关的原始VLM生成不因此改变；旧B分类是显式冻结复用，不被称为新分类。现有常驻服务进程未擅自重启；上述为更新后的代码装配行为。

每个API尝试新增 `http_request.json`（endpoint和实际发送body、策略；不保存headers/凭据）及 `http_timing.json`，response.body仍完整保留。离线fixture检验实际post body与审计一致、没有密钥/header泄漏，以及客户端复用时不会意外开启thinking。配置文件中密钥路径仅用于正常认证，未检查或输出真实密钥值。

真实重测目录 **`run/chief_B_thinking_disabled_20261209_v1`**；入口 `scripts/retest_agentflow_chief_thinking_disabled.py`。先验证原B五份描述/五份成功分类来源绑定，再对Chief payload、messages、schema与历史首次请求精确匹配；校验目标/分类引用不变。新旧schema和相关校验函数AST逐项相同，未放宽规则。输入hash与历史B目录全部文件hash在调用前后不变，见input_integrity_before.json/input_integrity_audit.json。冻结snapshot、实际请求/响应/正式content、校验、summary.json、chief_call_comparison.json与comparison.html均保存。保持deepseek-flash、原endpoint、temperature0、JSON mode、相同prompt/schema/8000-token预算、最多2次；唯一有意生成变化为thinking disabled及移除effort。

| 调用 | finish_reason | prompt tokens | completion tokens | reasoning tokens | 正式回答tokens | 完整合法判断 |
| --- | --- | --- | --- | --- | --- | --- |
| 旧B attempt1 | length | 8699 | 8000 | 8000 | 差值0 | 无 |
| 旧B attempt2 | length | 8720 | 8000 | 7193 | 差值807 | 无（残缺） |
| 新B attempt1 | stop | 8674 | 1736 | unavailable（服务未返回细分） | unavailable（无独立细分） | 有 |

新请求已真实发送disabled、无effort，响应无reasoning_content，与关闭设置一致；不能把未返回reasoning_tokens当作测得0。新调用HTTP耗时6.698秒，完整评估/校验阶段6.747秒，1次调用/0次重试。旧独立Chief耗时未保存，不计算速度比。旧两份残缺输出仅作token/结束原因对照，不推导旧目标判断。

新JSON、schema、逐图完整性、精确片段引用、来源绑定及字段关系全部通过。目标monotonous_tubular_architecture汇总 **insufficient_description、不可消费**：缺back-to-back evenly spaced uniform tubular glands、narrow intervening lamina propria、无elongated fibrovascular-core projections及无serrated luminal outlines的明确描述。P1/P2/P3/P5分别insufficient_description；P1仅possibly glandular，P2/P3缺腺体级排列信息，P5原文指派肌层而缺腺体区室。P4为conflicting，依据原文irregularly shaped/size-varying glands与目标uniformity矛盾，保留不同原片段引用；仍缺必要结构条件，不能消费为正/负证据。总体warnings明确局部异质性及不外推整例。这些是Chief对保存文本的判断，不是独立图像正确性确认；旧B分类已知的泛化正常漏隔离问题保持冻结，没有在本轮修改。

本轮真实验证仅 **Chief目标评估**；Planner、结构化、分类、evidence assessment、融合和解释只作离线发送/装配/回归验证。VLM、分类器、Planner、检索、裁图、最终融合的新调用均为0；未改变诊断阈值或自然语言prompt。关闭thinking解决了这份冻结B输入的截断，不代表总体稳定性或医学准确性提高，medical/image accuracy仍unavailable。

最终离线联合回归 **353 passed，12项既有Pydantic弃用warnings**（23.80秒），日志offline_tests.txt；覆盖Stage2、Stage5、Runtime、独立分类/结构化及新公共传输测试。排除既有CUDA依赖导入问题的test_qwen_adapter.py，不宣称本次验证该GPU依赖。新测试首次因误写build_structurer导出名失败，纠正后通过；此前分组数字是联合范围子集，不累加。compileall及本次改动whitespace检查通过。


### 2026-12-09 Chief 三关系合同、部分形态支持与固定B复验

本轮落实单次产品决策：当前独立Chief从完整目标确认改为现有文本的support/conflict/not_observed关系。领域合同、动态与静态schema、prompt、逐图/目标校验、消费、融合解释、三份配置、summary/manifest/trace展示与版本指纹同步；新prompt和融合补充prompt分别为independent_target_relations_v2.md、neutral_target_fusion_relations_v2.md。旧模式运行资产及旧schema保持原样，不批量迁移旧关系。single_pass_global_argmax_v1、阈值、MIL合法性校验不变；原因字段不增加Stage2回环/额外取证，technical execution failure不伪造relation。

复用 `scripts/retest_agentflow_chief_thinking_disabled.py --relations-v2`，新目录 **`run/chief_B_three_relations_20261209_v1`**。原B五份VLM正式描述、五份成功分类、目标定义与必要条件、patch身份和引用均冻结。只有新关系prompt/schema/校验和消费合同有意改变；DeepSeek仍deepseek-flash、原endpoint、temperature0、JSON mode、thinking disabled、无reasoning_effort、8000预算、最多两次。实际 **1次Chief**，finish_reason=stop，prompt_tokens9206、completion_tokens2055，无reasoning_content，reasoning_tokens未返回为unavailable；HTTP耗时6.299秒，含解析/绑定约6.359秒。实际请求与完整响应保存。VLM/分类/Planner/检索/裁图/真实最终融合调用均0。成功原文保留，不为产生support追加调用或调prompt。

| 项目 | 旧thinking-disabled B合法评估 | 新Chief真实评估 | 新下游用途 |
| --- | --- | --- | --- |
| P1 | insufficient_description | not_observed / detail_or_scope_limited | 只作限制：glandular presence uncertain，缺排列/均一性/腔轮廓/固有层宽度 |
| P2 | insufficient_description | not_observed / detail_or_scope_limited | 只作限制：缺均一性/背靠背排列/腔轮廓 |
| P3 | insufficient_description | not_observed / detail_or_scope_limited | 只作限制：层次描述未提供管状腺体排列 |
| P4 | conflicting | conflict | 局部反对证据：原文irregularly shaped、vary in size反对均一形态 |
| P5 | insufficient_description | not_observed / detail_or_scope_limited | 只作限制：所描述肌层缺腺体区室信息 |
| C05目标 | insufficient_description | conflict | 原文支持的局部反对关系，不是整例排除或图像真值 |

这是新模型调用独立作出的结果，不是把旧conflicting机械迁移。新schema、精确引用、覆盖、来源和字段关系均通过；本轮没有support/explicitly_not_seen，因此不虚构阳性/充分阴性。对比对象为 `run/chief_B_thinking_disabled_20261209_v1/assessment.json` 中的合法旧结果；更早原B两次length仍无合法判断。

产物：summary.json、input_integrity_before.json/input_integrity_audit.json（真实调用前后输入/历史B完整目录不变）、assessment.json、offline_consumption.json、offline_research_prediction.json、comparison.html及source snapshots。真实调用后补强文件损坏隔离与元数据展示，未重跑模型；source_snapshot_at_call保存已核验哈希的当次实现，最终实现重新绑定/来源消费复验，原始响应与relation不变。数据输入最终hash另外复验，代码源hash与数据hash明确分开。

最终输出验证为**离线合法MIL回退**：保存MIL源的hash与病例身份，因本轮不执行最终融合，将该阶段明确标not_requested，调用原global_argmax预测器并由read_prediction复核，输出H_TVA、source=mil_only_fallback。不能声称真实融合已采用新P4 conflict改变概率。另用完整Runtime合成测试分别验证support可进入独立融合、not_observed不触发融合/回环、Chief失败不伪造assessment且仍一次封存输出最终研究标签。新/旧策略不能续写同目录，既有恢复测试覆盖。

最终验证结果见offline_tests.txt及final_targeted_tests.txt：广泛Stage2/Stage4/Stage5/Runtime离线 **448 passed、12项既有Pydantic warnings**；后续文件隔离/展示与旧合同恢复拒绝补强专项 **44 passed（4.95秒）**（同属前述范围，不累加）。排除既有CUDA导入问题test_qwen_adapter.py。新增测试覆盖partial support保留未覆盖条件、单条明确反对引用、四种not_observed原因/局部否定区别、伪造/跨图引用拒绝、双侧证据、来源损坏隔离、技术失败不伪造关系和单次输出。新测试适配阶段的失败均已修复，不计入通过；编译/静态schema一致性及whitespace检查通过。医学图像正确性与稳定性仍unavailable。

本次减少的是关系状态和完整目标确认门槛，**没有将“未提及”改成“病理阴性”**。


### 2026-12-09 新病例完整运行准备：141681_668128003

按用户要求选择不同病例，按已有真实Mucosa目录顺序与固定fold-0 val清单求交，选首个141681_668128003；不读取标签或按预测结果选择。新目录run/full_agent_141681_20261209_three_relations_v1，使用当前三关系Chief、全部DeepSeek thinking disabled及single_pass_global_argmax_v1。复用已有真实UNI/Mucosa预处理输入，计划新执行DSMIL、Planner、CONCH检索、WSI裁图、PathReasoner观察、分类、Chief及融合/合法回退。GPU2显式共享，CONCH独立端口18209；hierarchical ratio在CPU避免占用现有任务显存，模型与阈值不变。Reviewer invoke_independent透传显式allow_shared_gpu及17GiB门槛，默认仍不允许共享，不改生产配置默认GPU。

自动审批拒绝首次完整执行命令，因为已有外发授权限定旧病例，未覆盖新病例文本/来源。已向用户询问新病例完整DeepSeek文本流程授权；等待期间只完成本地来源预检和服务准备，不发新病例数据。原运行资产及其他任务保持不变。完成状态以本节后续记录与新运行产物为准。

### 2026-12-09 不同病例完整实跑：141681_668128003（固定val）

用户随后明确授权此新病例Planner/描述/分类/Chief/融合文本与同源元数据发送至既有DeepSeek API，不发送图像。首次完整启动命令的自动审批拒绝及补授权过程保留；授权后才执行新病例API调用。病例为固定fold-0 val中现有真实Mucosa目录顺序的首个可用成员，未按标签/预测结果选择，未使用真值作模型输入，不将其作为独立准确率评估。

**首轮 `run/full_agent_141681_20261209_three_relations_v1`**：本地来源检查通过，WSI25896×25268，Mucosa导入2569条背景；Stage1发现joint10x的97字节PT是指向失效`/data15/data15_5/yuexin2/...`的文本引用，返回model_unavailable，初始化失败，未进入Planner及后续。wrapper execution_summary的completed仅表示函数返回，不能解释为全阶段成功，详细initialization_result/result保留。另一个可读同名UNI包未有足够倍率溯源，未拿来冒用10x。

**完成轮 `run/full_agent_141681_20261209_three_relations_v2`**：显式复用本病例保存的真实10x DSMIL fold-0 val预测，val_predictions.csv SHA256 `78d5e95203ff914b36308bdde6fde5855d8244264a77c8ec7e881afd1a4086a3`、checkpoint `014c21bb75051451f33aedb0c7402e0a7aafb213d116454da625840d6d6271d3` 与冻结清单一致，保存到dsmil_saved_prior.json，仅提取slide_id/11个概率列，未使用label/grade/correct字段。调用标准DSMILAdapterResult/seed/折叠与Stage1完整性校验，Stage1神经前向**0次**，不是新权重计算；UNI/Mucosa预处理亦为复用。后续为新的Stage2–5真实执行，不复用旧观察/Chief/融合。单次Unified+Direct，未因not_observed回Stage2或追加取证。

Planner首次stop且通过，生成6个目标：C01绒毛结构/C02管状结构为比例任务，C03异位隐窝10x、C04嗜酸胞质/铅笔核20x、C05核分层/极性20x、C06锯齿隐窝10x为独立观察任务。CONCH使用新独立服务18209真实focal检索；比例模型本轮CPU真实计算（模型及阈值不变），C01/C02同输入25张QC通过图共享一个结果，1张QC排除。计数serrated6/tubular5/villous14；占样本24%/20%/56%，conventional内部villous14/19=73.68%。这是patch-count测量、不是面积或整例比例；protocol_scoring_mapping_missing，diagnostic_scoring_status=unmapped，未补诊断阈值或直接当诊断分数。

PathReasoner在GPU2真实17次独立单图生成，另3份精确同图/同条件描述在本轮复用（并非20次新观察）；四任务各5图，正式描述/分类覆盖20/20，全部新样本EOS、实际单图无历史KV，BF16与392/392 active LoRA校验通过。分类18次尝试（17份新分类、3份复用、1次枚举错误重试）；错误为把mixed_or_uncertain误填category，首次错误保留。Chief5次尝试、4个完整评估；C04首次not_observed携带matched/opposed aspects字段被拒绝，按原最多两次预算重试后通过。技术错误没有冒充relation。

| Chief目标 | 目标关系 | 逐图与消费 |
| --- | --- | --- |
| ectopic_crypt_foci | not_observed/detail_or_scope_limited | 五图均局限；缺肌黏膜位置/基底膜关系等，仅作限制 |
| eosinophilic_cytoplasm_pencillate_nuclei | not_observed/detail_or_scope_limited | 五图均局限；未记录铅笔核与胞质共现等，仅作限制 |
| nuclear_stratification_loss_of_polarity | conflict | 四图conflict、一图partial support（enlarged/pleomorphic nuclei），保留双方、cross_patch_disagreement=true；仍缺目标分层/极性细节，不称完整确认 |
| serrated_crypt_architecture | conflict | 两图smooth contours/crypt walls反对锯齿，三图not_observed，仅消费有来源的局部反对片段 |

两个可消费目标确实进入了真实最终融合输入，并保留其余目标/patch限制。最终融合**2次真实调用**均stop/完整JSON，但概率总和分别**0.994、0.999474**，不满足现有1e-6容差；两次均validation failure，不归一化修补、不增加预算/第三次调用。结果explanation_status=fusion_failed_mil_fallback，11类MIL逐值保留、claims=[]，明确eligible morphology was not incorporated。因此本次证明了真实正/反关系片段送入融合入口，但**没有取得合法的新形态融合概率**。

最终single_pass_global_argmax_v1研究标签 **H_TVA（管状绒毛状腺瘤）**，七类未校准研究分数0.7592718205；H_TA0.2115469188、H_TSA0.0254011134。十一类Tubulovillous adenoma0.7541818023。source=mil_only_fallback，和初始MIL排序相同；不是形态融合确认、不是已校准临床置信度。validated_decision=not_evaluated。不会把not_observed或缺描述当阴性，C05文本中诊断性排除话语的分类/语义准确性仍需独立复核。

完成轮wrapper计时682.059秒（含等服务/模型加载，非单图速度）；四次VLM加载分别12.747/12.271/12.413/12.969秒，API请求累计114.733秒，不把并行阶段累计当总墙钟。全部26次新DeepSeek实际请求为thinking disabled、无reasoning_effort，响应无reasoning_content；reasoning token细分未返回不补0。调用合计Planner1、分类18、Chief5、最终融合2。完整raw/HTTP/失败与计时保留；summary.json、integrity_audit.json、comparison.html由report_run.py从真实产物生成，不重调模型。源码/输入hash前后不变，保存预测源及checkpoint再次核验不变，最终MIL逐值一致。medical/image accuracy unavailable，单个验证病例不支持总体性能结论。

资源：GPU2共享启动（runner至少17GiB空闲门槛），CPU hierarchical ratio防止额外GPU常驻；默认生产GPU/精度/预算不改。Reviewer新增显式shared参数透传，默认仍不共享；接口及独立消息测试3 passed，新增fixture首轮错误预期为抛异常，修正为核对返回失败记录后通过。编译/whitespace检查通过。结束仅停止本轮核对过身份的CONCH PID41251/18209；GPU2恢复2870MiB其他任务占用/21389MiB空闲，未停止其他任务。所有历史实验原样保留。

2026-12-09 PathAgent历史资产重复哈希瓶颈核查（仅分析）：用户定位后已对照当前冻结脚本确认，每例提交后再次combined_records与verify_continuation，均递归seal_record并全量sha历史资产，导致随病例增长的二次累计大文件I/O；新病例自身还经历资产hash生成、seal_record及汇总重校验。当前服务pathagent-gpu03-v9-20261208 active，实际seal文件计数加继承约295例，manifest294为落后快照。未改推理代码、freeze、资产或当前运行进程，未设置stop_after_case。待实施优化范围：每次启动完整验证所有父/当前已提交资产并建立含execution_source的内存记录；新提交通过完整seal核验后仅追加该记录，指标从内存汇总，拒绝重复ID，不重读历史大资产；跨进程重启不得信任未重新验证的内存缓存。运行期外部修改旧资产将延至重启/显式全量审计发现，需明确记录该验证边界。实施应使用新执行版本与冻结指纹，在安全边界交接，保持旧结果与评分语义不变。

### 2026-12-09 PathAgent增量提交账本实施与切换（启动验证中）

新增 `src/adenoma_agent/pathagent/record_ledger.py` 和独立入口 `scripts/run_pathagent_incremental.py`；旧gpu03脚本、batching.py及冻结资产保持原样。启动沿用原有父freeze/源码/提交seal/资产/输入校验，然后仅对当前目录已提交病例全量验证一次，构造含execution_source的进程内账本；开发闭环后复用该账本，不再次combined_records/verify_continuation。新病例原始JSON与seal落盘后使用原seal_record完整验证新资产，成功才追加并更新完成集合；指标沿用原records_metrics从内存重算，磁盘只写小型统计，不读历史图块。

freeze identity新增verification_policy=startup_full_then_new_commits_v1，绑定新增入口与账本源码hash；入口拒绝在旧policy的冻结目录写入。账本不跨进程复用；重启必须重新全量校验。运行期外部修改旧资产仅在下一次启动或显式审计时发现，该边界明确保留，不使用mtime替代SHA。不是加速checkpoint后绕过恢复验证，不改变模型/精度/prompt/1024预算/batch4/候选/导航/invalid评分。

78项PathAgent离线检查通过：追加新提交不读取旧资产、同尺寸同mtime篡改在重启仍拒绝、失败提交不入账、valid/invalid继承跳过、重复/非test/越界/缺seal拒绝、内存汇总指标与原函数一致及811分母；Runner类AST与旧版完全一致，病例循环不再调用历史重扫；旧freeze在任何写入前被拒绝。

按用户确认同时安全切换：核验旧runner16354身份并暂停，确认当前病例已完整封存（只剩历史合并校验），保存原manifest/冻结源码指纹及所有提交路径/hash清单；随后停止旧服务且确认锁释放。新目录 `artifacts/baselines/pathagent_fixed_test_fold0_v1/run_20261209_incremental_v10`，继承295例（valid255/invalid40），剩余516。旧结果只读引用、未重跑或修正；新服务pathagent-incremental-v10.service active，runner67340，GPU0(Qwen+PLIP)/GPU3(单卡Patho)保持不变，设备预检passed。当前仍在启动全量父资产/WSI校验；本次新模型门槛、首个新提交及运行期I/O实测尚未完成，不宣称正式推理交接验收通过。不得以旧v9的validation文件替代本轮验证。

### 2026-12-09 用户明确要求移除全部自建内容哈希

该用户指令覆盖此前“启动全量SHA校验”要求。新增独立入口scripts/run_pathagent_nohash.py、structural_records.py、pipeline_nohash.py，保留旧hash版本源码与全部历史文件，不修改共享batching/contracts及其他实验。当前新执行链不调用自建SHA/MD5等摘要：不计算历史/新WSI、PNG、NPY、病例JSON、源码、模型身份或prompt/tensor/RGB指纹；不写新.sha256。旧记录原有digest字段仅作未校验的历史元数据，旧.sha256只检查存在性作为旧提交标记，不读取或比较值。第三方模型库、PNG/ZIP等格式自身必要的内部缓存/格式校验不在此修改范围。

保留固定811身份/标签顺序校验、去重、路径边界/文件存在性、PLIP shape512/finite/nonzero检查、实际设备与1024-token容量/val闭环、严格最终JSON解析及invalid评分。新病例使用原子JSON+.commit.json非摘要完成标记；明确POLICY=no_content_hash_v1、content_integrity=not_checked，freeze用参数值比较与随机execution_id，不伪装为内容指纹通过。旧文件内容被同名替换/篡改不会再由摘要检出。文本PLIP采用相同CLIPProcessor参数直接编码，避免Dataset重建/fingerprint路径；图像与问题、候选、预算、精度、导航均保持原定义。

旧v10仍在纯SHA启动检查、正式新提交0，已按新指令停止；新目录artifacts/baselines/pathagent_fixed_test_fold0_v1/run_20261209_nohash_v11，父结果只读引用295例，剩余516。新服务pathagent-nohash-v11.service active，runner47447，GPU0(Qwen+PLIP)/GPU3(Patho)保持。当前仍在依赖/设备预检阶段，不把active当作模型门槛通过；观察到进程等待文件页读取，未打开历史PNG/WSI做摘要。无hash专项5项测试通过，覆盖禁止摘要调用、旧marker值不校验、新marker/身份拒绝、NPY数值检查以及生成调用参数一致性；完整回归仍在执行。未启动持续watcher，尚不宣称本轮首例推理交接验收通过。

2026-12-09 用户再次要求重启无hash实验：旧runner47447仍存活但等待文件系统journal提交，设备预检tmp未完成，无正式新提交；按用户指令systemd restart同一pathagent-nohash-v11.service。已核实旧PID退出，新服务active/running（shell68413、runner68416），startup/attempt_0002设备预检passed及295条旧提交结构读取完成。保持GPU0/3、无内容hash策略、旧结果/attempt保留；此处仅确认进程重启与启动结构检查，不宣称模型门槛或新病例提交已完成。未重启驱动或其他任务，未启用持续watcher。

### 2026-12-10 141681 完整病例页面简化（仅展示）

按用户要求，将 `run/full_agent_141681_20261209_three_relations_v2/comparison.html` 改为Stage2–5简版阅读顺序，复用该目录report_run.py，新增 `--render-only`：只写HTML，不重写summary/integrity等JSON，不启动模型或API。原页面保留为comparison.full_20261210.html，旧生成器保留为report_run.before_simplify_20261210.py。生产prompt、配置、模型结果及旧推理资产均不改变。

页面内容：Stage2列真实Planner鉴别组合与原文关键差异、初始MIL候选，六项目标/检索描述折叠；Stage3列同一组25张composition计数和比例，C01/C02不重复计数，明确非整例面积比例、unmapped未直接套诊断阈值；Stage4用C03–C06标签切换20张patch，每张并排显示实际图像、完整VLM原文、分类后允许进入Chief的原文片段，被隔离文本与原分类理由折叠保留，并标记新观察/复用；Stage5展示目标及逐图support/conflict/not_observed、支持/反对方面、精确引用和消费用途，再列七类MIL、两次融合提案、最终采用分数及变化。

Chief没有逐条证据的数值概率/权重，本次不补造。概率表仅将已有11类提案按既有7类映射求和展示，不归一化；两次提案均明确标“未通过”，11类总和0.994/0.999474及拒绝原因保留，最终采用变化均为0，标签H_TVA来自MIL回退。融合解释原文只供折叠查看，不冒充有效概率或最终诊断依据。研究分数未校准、严格诊断未评估及图像准确性未独立复核的边界保留。

离线展示核验：4个Stage区块、4个目标标签、20张唯一patch卡片及全部图片路径正确；分类片段逐项核对formal_text原始offset/quote；JS语法检查通过。使用render-only重生成前后，766份JSON/原始model_output.txt内容摘要完全一致（不含页面/生成器/备份文件）。未运行新的VLM、分类、Chief、融合或检索，没有修改概率、分类或引用。未进行浏览器实际渲染验收；本轮只验证静态页面结构、路径、来源文本及JS语法。

2026-12-10 无hash版进度/速度复核：完整PathAgent回归83 passed（822.31秒，包含依赖读取等待，不是模型推理benchmark）；v11本次startup/attempt_0002设备、capacity、GPU门槛passed，开发attempt_0001仍执行，正式新增提交0，整体295/811（valid255/invalid40）、剩余516。服务active/runner68416；现场父进程等待队列、读图子进程24802在当前val WSI及PNG写盘工作，未恢复旧资产SHA扫描。旧v9最近20个封存间隔中位3019.96秒、最近21例记录elapsed中位777.25秒，两个口径及病例不同，间隔可能含停顿，差额不能全归因于hash；新版本尚无正式提交间隔，不能报告端到端提速倍数。

### 2026-12-10 最终相对分数合同与代码归一化

实现：新增stage5_score_fusion_v2，保留旧概率合同严格总和约束；当前三份配置切换score_fusion，保留全局七类输出策略。代码、prompt、schema、审计及恢复身份同步，模型/取证/证据语义不变。

离线回放：`scripts/replay_agentflow_score_fusion.py`，完整结果位于 `run/score_fusion_v2_legacy_replay_20261210_complete/`（replay.json及comparison.html）；初版回放目录也保留。显式legacy_proposal_as_scores转换，不表示历史合同合格。两份原始总和0.994与0.999474均可稳定归一化，11类argmax均为Tubulovillous adenoma，7类数值映射均为H_TVA，数值转换未改变各自最高类别。但两份均有额外引用错误：第一份17处IPD观察ID误放evidence_ids，第二份5处IPTA assessment ID误放evidence_ids。未改写引用，完整合同均失败，策略结果保持MIL回退；单独保存的numerical_only_seven_class_distribution仅为数值对照。原运行全部文件SHA-256前后相同，失败记录和原MIL回退未改动；零模型调用。

验证边界：仅离线合同、合成后端、恢复与历史提案转换；新prompt未真实调用。归一化不等于概率校准、医学效果改善或图像正确性验证。系统默认Python 3.6不兼容，改用既有.venvs/zero-shot-v1环境；初次测试收集路径问题已修正，失败尝试不计通过。最终测试结果见后续本条追加。

验证追加：Stage5 + Runtime（排除既有CUDA依赖的test_qwen_adapter）首次有效回归247 passed，3项默认模式旧断言失败；更新断言后独立Runtime整组重跑通过。新旧融合合同、全零/非法数值/类别/重复key、极大有限数值及JSON审计、引用拒绝、11→7映射、回退、持久化复算和同输出策略下模式恢复隔离均有离线覆盖。未扩大概率容差。

最终验证计数：原联合回归250项（247通过、3项旧默认断言已修复），Runtime独立组重跑6 passed；新增分数合同最终21 passed（含两项追加读取器篡改/schema校验，前19项包含在联合回归）。按去重口径共252项通过；完整日志保存在回放complete目录。针对本次路径的git diff --check通过。

### 2026-12-10 141681 页面增加原始缩略图与 composition 逐图分类

在同一comparison.html及report_run.py渲染入口增加全片缩略图和composition gallery，仅展示已有病例/测量，不修改推理结果。未找到可直接使用的已存缩略图，使用WSIReader/openslide_ctypes从原始141681_668128003.svs第2层完整区域1618×1579读取，保持全片范围/比例缩至1280×1249；只合成透明背景为白色及缩放，不做组织裁取或分类标注。新图为display_assets/original_thumbnail.png，来源与处理记录见thumbnail_provenance.json，仅用于展示，不送入任何模型。

composition区域按保存测量顺序显示CP01–CP25，非检索排名；逐卡片显示原patch图、保存的architecture_label（villous/tubular/serrated）、gate_label、p_serrated、实际5x及可折叠patch ID/level0 bbox。提供全部/绒毛14/管状5/锯齿6筛选，三类色条对应蓝/棕/紫；同一组C01/C02不重复展示/计数。明确p_serrated是0.85门控分数，不是病理正确率或T/V类别概率；未补造未保存的相似度。

原页面与生成器分别备份为comparison.before_composition_patches_20261210.html、report_run.before_composition_patches_20261210.py。--render-only仍只更新HTML；766份原JSON/原始模型输出重生成前后完全不变，新增缩略图来源JSON与旧推理输入分开。静态核对25张composition卡分类计数14/5/6、25个p_serrated与原结果一致、6个serrated均满足>=0.85、共46个图片路径有效（1全片+25composition+20独立观察）；JS语法及筛选6/5/全部25行为通过。缩略图人工技术查看确认显示完整切片视野，不构成病理图像准确性复核。无新分类、模型、检索、Chief或融合调用，无生产配置变更。

### 2026-12-10 AgentFlow 固定811例评估准备（尚未启动正式test）

专用目录 `run/agentflow_fixed_test_20261210_v1/`，原始test顺序、10/40/761批次，原分母811。当前为候选配置与验证阶段，不能将其称为已冻结执行版本或完成实验。新增候选专用配置 `configs/agentflow/runtime_fixed_test_fold0_B_v1.yaml`，保留现有三份默认C配置及历史资产。B system逐字来自已验证 `observation_context_c05_20261209_v1/generation_request.json` 的B样本，保存在运行prompt `independent_patch_observer_site_v2.md`；user仅渲染specimen_site，内部背景仍供分类/Chief元数据隔离使用。`configured_context`新增可选visible_fields并沿用原校验，旧配置缺省仍显示原两字段；未更改观察消费/阈值/算法。

Stage1：固定test的811例、唯一身份、fold/split、11概率数值/总和、保存CSV与checkpoint来源摘要已核验，导出 `stage1_inputs.json`，只按身份/fold/split/概率列投影，未把真值/答案列构造成推理行字典。全批统一“Stage 1保存预测复用，Stage 2–5新执行”，新DSMIL前向0。141681_668128003确认为val且不在test；141750_650611001保留test并披露开发使用。`development_exposure.json`保守列出维护README与顶层run目录名称中提及的11个test身份及证据（含其他baseline工程/审计暴露），敏感性独立分母800；非穷尽，不宣称余下病例完全未暴露。历史MIL全test预测暴露另行披露，不将slide级身份称为患者级隔离。

新增准备/预检入口 `scripts/prepare_agentflow_fixed_test.py`（首次目录创建，已存在拒绝覆盖）、`scripts/preflight_agentflow_fixed_test.py`（逐例原子JSON，可跳过已有预检继续）。预检打开真实WSI并读1×1区域、记录MPP/倍率/来源、检索现有Mucosa来源及候选manifest；缺资产留在原811清单，不静默替换。当前Mucosa审计范围为现有conch_text_architecture的mucosa_backfill；该范围找不到资产不等同于证明全盘不存在，不自动生成或冒用其他来源。预检不说明模型实际取证已成功。模型依赖/实际LoRA校验由val真实运行单独验证。

后台val：`agentflow-fixed-val-20261210-v1.service`，病例141681_668128003，沿用该病例已有完整文本授权；GPU2只读宿主检查空闲后使用，其他GPU任务未操作。受限环境nvidia-smi不可见，宿主检查可见，不属于真实驱动损坏。CONCH前两次服务因nvJitLink导入失败保留日志；第三次使用已验证原conda解释器和显式进程LD_LIBRARY_PATH，独立CPU服务 `agentflow-fixed-conch-20261210-v1-attempt03.service`、端口18210正常，模型/阈值不改。日志及全部本轮产物在 `validation/`。已见实际B system/site-only user、单图无上下文复用及392/392 active LoRA审计；闭环最终融合/持久化结论须等运行结束审核，不能用旧val失败融合替代。

离线验证：匹配B/观察背景、thinking关闭、唯一倍率、分数合同和全局argmax专项88 passed；扩展AgentFlow509 passed、1 failed（排除既有CUDA依赖test_qwen_adapter）。失败为旧test_hierarchical_composition调用不存在的 `_enforce_child_qc`；当前Stage3 service与12月9日val快照逐字相同且历史同样无此helper，本轮未改该文件，不通过重写算法掩盖旧测试问题。新增封存记录/重复身份/版本检查、B渲染和unavailable保留漏判的独立测试5 passed。广泛回归运行时新增的runner/scorer测试单独执行，不把它们重复加到509计数中。

评估规则预先保存在 `protocol.json`：七类主结果、十一类独立次结果；未输出在主accuracy中算未正确输出，macro-F1保留真值类漏判，混淆矩阵有unavailable列；合法MIL回退正常计分并另报采用率。配对slide bootstrap10000次、seed20261210，仅slide统计限制；不拟合校准，不计划NLL/Brier/校准曲线。新增独立评分入口 `scripts/score_agentflow_fixed_test.py` 在全部811封存/同版本门槛通过后才打开独立truth CSV；本轮未评分或查看test正确性。

`run_agentflow_fixed_test.py`为门槛保护的执行入口初稿，缺execution_freeze/授权/val gate即拒绝；持有独占flock，原子提交，跳过已封存结局，不允许无标记续写其他版本。**尚未验收为正式批量runner**：费用上限执行、有限中断恢复、完整批次/逐阶段运行成本汇总与真实失败恢复验收仍待完成，禁止据当前初稿启动test。当前无execution_freeze，首10/累计50健康检查门槛亦未生成。不得把候选源码manifest当正式冻结凭证。

费用与授权：历史26次调用单val合计107772输入/27553输出token，机械外推811为21086调用、87403092输入/22345483输出token及153.65小时，仅旧单病例参考，非新配置实测或费用承诺。现价查询工具失败，金额未知，保存在cost_scope_estimate.json；不可补造单价。已异步请求811例必要文本/元数据外发及费用上限授权，单病例授权不扩大至批量。未发送test图像/真值/密钥，正式test API调用0，封存0/811，剩余811；预检/val不计test封存。待补本条最终预检与val审核结果。

收尾追加（同次准备）：811/811预检记录均落盘，全部真实WSI可打开并读取小区域、物理元数据可取；已审计Mucosa根目录仅13例有唯一来源和候选manifest，798例缺少或无法唯一定位，均保留811分母。这是现有资产根目录的局部可用性结论，不是全盘不可用或798例正式推理失败；正式启动前还需冻结该输入缺口的处理/恢复策略，不能把未经执行的预检失败写成已封存test失败。

val本次完成：耗时570.986秒，20个观察位置、18次真实单图VLM、2次精确复用；392/392 LoRA张量校验通过，18份实际system/user均与B一致。分类22次、目标Chief4次、Planner1次、最终融合2次，共29次实际DeepSeek请求，90636输入/23951输出/114587总token。29份http_request.json逐一验证thinking disabled、无reasoning_effort、deepseek-flash、无图像。两个目标有可消费形态关系，但两次score融合均因claim引用inactive/invented evidence或assessment被拒绝，有限重试后MIL回退；最终七类H_TVA、十一类概率与输入MIL逐值一致，持久化/合法输出通过。真实成功分数融合及其归一化**仍未验证**，不追加第三次调用或改prompt凑通过。审核文件 `validation/validation_audit.json`，未读取test正确性。只停止本轮新建CPU CONCH单元，其他实验未操作。

runner初稿补充：增加按授权币种/输入输出单价/上限的逐请求保守费用预留账本，发送前检查额度；未知传输结果保留预留，不能按0费用恢复。额度不足用独立中断异常保留attempt，不封存伪造失败；每例最多两个中断后重启尝试，超出后仅作确定性MIL恢复、不新增调用。对应费用门槛和未知结果持久化离线测试通过，新增专项最终6 passed。此处是代码和离线边界，仍未完成实际后台锁/中断/批次健康与恢复验收；没有执行freeze或test启动授权文件，不宣称正式runner已就绪。正式test保持0封存、811剩余，当前无存活test runner。后续应先完成这些门槛及798例输入处置，再冻结执行版本；不得在test启动后改变策略。

### 2026-12-10 范围收敛：只执行原test前10例并交付完整审计界面

用户更新目标为“只进行前10例就结束，但是需要生成完整的审记界面”。该指令取代811例执行范围；不再准备或执行累计50/811批次。原811冻结清单、全量无真值Stage1投影和已做预检保留作为来源记录，不删除或改写历史资产。新目录 `run/agentflow_fixed_test_first10_20261210_v1/`，`selected_test.csv`严格为原test.csv前10行；本轮评估固定分母10，其余801例不执行、不计失败，不将10例结果称为811例性能。

已停止本轮自建全量Mucosa服务和等待811例的val队列，未操作其他实验。新 `agentflow-first10-mucosa-20261210-v1.service`沿用原预处理冻结策略、原清单顺序及最多2次规则，仅`--limit10`：已封存准备结果跳过；范围切换时中断的原attempt保留，不覆盖。最终10例输入准备记录为8 available、2 unavailable（两个病例在有限尝试后没有达到原门槛的物理候选），不替换病例、不调阈值凑成功。原目录progress中的remaining801仅指未请求的原总体余量，不能作为本轮待执行数。

上一轮val的逐阶段复核发现hierarchical ratio因主进程缺nvJitLink路径全部失败，不能被VLM成功和MIL输出掩盖。原val及所有失败仍保留。独立CPU依赖实测 `run/agentflow_fixed_test_20261210_v1/dependency_probe/`，只读同一val25张保存图，正确进程环境下25/25真实gate通过，serrated6/tubular5/villous14、26总输入/1QC排除；零DeepSeek新调用，未替换原val失败产物。新目录`validation_v2/`安排同一已授权val再完成一次真实装配闭环，显式进程级LD_LIBRARY_PATH、GPU2默认不共享，模型/prompt/阈值不变；待实际完成后才生成validation_gate，不以CPU单独探针冒充新完整闭环。

回归修复：旧ratio anchor测试调用已不存在helper，改为覆盖当前实际rerank路径后暴露`focal_retrieval_failed`未列入STOP_REASONS；仅补全停止原因枚举，使真实检索全失败可进入原停止/回退合同，没有改变检索、模型、prompt或诊断规则。该修改发生在正式test启动之前，绑定新执行版本；旧val源码快照保留，validation_compatibility_audit明确列出源差异。专项最终72 passed；收敛范围及协调器后的广泛回归最终见新目录full_regression_02.log（排除既有Torch导入依赖test_qwen_adapter）。

执行入口 `scripts/run_agentflow_fixed_test.py`现在只接受`--limit10`，startup验证原811人口清单+前10选中清单、完整Stage1来源、精确10例文本范围、模型/实际prompt/生成合同、冻结版本和10份终态输入记录。每例独占锁、原子小JSON提交及内容seal，恢复优先采用已持久化合法结果，封存结果不重复调用；每例最多两个中断模型attempt，超出仅合法MIL恢复或unavailable，所有旧attempt保留。所有冻结字段（含来源、模型、映射、重试/恢复、选中集合、协议/暴露记录）进入执行身份，跨版本/篡改拒绝；启动与逐例只核查相关小源码/manifest及当前病例输入，不递归重扫历史大图。预算按公开峰值未命中单价保守逐请求预留，未知传输结果保留费用预留，费用停止不是伪造失败标签。

新授权依据为用户这次明确“进行前10例”的范围指令，不扩大旧单病例许可到811。`batch_authorization.json`只列这10个身份，必要DeepSeek文本/同源元数据，禁图像、真值和密钥；原单病例授权仅用于val。公开价格页已通过只读网络获取（web工具路由404后采用直接官方HTTP），归档见旧目录pricing_reference.json/html；deepseek-flash当前公开峰值每百万输入未命中USD0.30、输出USD1.20。匹配B单val机械外推10例约USD0.56，非费用承诺；设USD5代理内部止损，明确不是用户指定金额。实际费用计入采用峰值未命中保守估计，不等于最终账单；缓存、非峰期与赠额可能降低账单。若遇明确新增费用缺口，停在原预算门槛，不自动增加额度。

协调入口 `scripts/run_agentflow_first10.py`：等待当前前10预处理单元真实结束→移交这10份终态记录→一次修复环境后的同val闭环→冻结→仅10例新Stage2–5执行→全10封存后独立评分→完整审计渲染→真实浏览器验收→结束。无后续批次入口；原冻结811标签源只在独立评分器封存门槛后读取，主/次结果及敏感性均用独立的实际分母（本次10及排除已知暴露后的分母），无811性能宣称。API thinking disabled、无reasoning_effort、B实际system/user、单图新上下文、active LoRA身份、Chief引用与消费、分数代码归一化/合法MIL回退继续维持原合同。远程DeepSeek只能绑定配置alias与provider报告身份，服务端权重不可独立冻结；公开版本来源另保留，不伪称已固定远端权重字节。

完整审计界面为新目录`comparison.html`及`audit/cases/<case>.html`，生成器`scripts/render_agentflow_fixed_test_audit.py`只读保存产物，不调用模型/WSI或修改推理JSON：原始无标签全片缩略图；Stage1七/十一类MIL与最终分布；Stage2全部目标/主倍率/原计划；Stage3实际数量、复用、比例逐图结果与QC/失败；Stage4逐图完整VLM原文、正式绑定、分类后允许与隔离片段及精确offset、实际输入/模型；Stage5support/conflict/not_observed及逐图精确引文可跳转、消费资格、原始融合提案/校验及最终采用来源；所有HTTP尝试/完整模型响应/usage/重试、预处理attempt、失败、版本与费用。没有产物的阶段明确显示缺失，不生成示例证据。跨仓库外的缩略图只增加展示symlink，不移动原资产。评分结果仅在全10封存后出现在独立评分区。

浏览器工具在/tmp隔离安装Playwright1.51.0与Chromium134 headless，无GPU/外网请求；宿主glibc2.31选兼容Ubuntu20.04 bundle，现有模型环境不修改。预览真实浏览器已检查11页、10张原片缩略图、26个本地链接、搜索和移动布局、JS无错误，状态明确为`preview_passed_experiment_incomplete`，此时test封存0，不冒充完整实验验收。最终仍需全10封存、评分与全部真实patch/引用/tab/链接的浏览器检查通过，才能标记完整交付。界面源单独记版本，纯展示修复可在不重跑模型/不改封存结果的情况下重建；正式推理源与策略继续冻结。

首10例正式启动追加：新目录广泛离线回归 **541 passed、12 warnings**，实际独立进程锁、SIGKILL后恢复、不重复已持久化/封存输出、跨版本/内容seal拒绝、失败保留、非法Stage1无输出、固定前10范围和禁止`--limit50`均有覆盖。修复后完整val `validation_v2` 已完成458.606秒，25张比例图全部真实通过（C01/C02精确复用同组测量），18次真实单图VLM、active LoRA392/392、2个可消费目标、30次实际DeepSeek请求。两次最终score融合仍因引用校验失败被拒绝，按原有限预算MIL回退，**没有追加第三次融合或调prompt；真实成功分数融合仍未验证**。`validation_gate`明确为`passed_fallback_boundary_only`。

冻结执行版本 `agentflow_first10_B_score_v1_5bc25f372ca7ccb813ea`，`agentflow-first10-eval-20261210-v1.service`已启动，GPU2专用、CONCH/比例CPU、显式正确linker环境；其余GPU上的既有任务未停止/重启。启动成功只表示开始，检查时test封存仍0/10，正在第一例的真实检索/测量，不称完成。结束门槛为10份seal记录+独立评分+11页完整审计及所有真实patch/引用/链接的浏览器验证；无累计50/811执行。恢复先只读核对该unit是否已终止及MainPID/锁；仍active时不得启动第二runner。确认终止后用`systemctl --user start agentflow-first10-eval-20261210-v1.service`恢复同目录：协调器/控制器优先读已有封存结果，绝不为界面重建而重跑模型。完整结束后如只修展示，单独运行`scripts/render_agentflow_fixed_test_audit.py <新目录>`及`scripts/check_agentflow_audit_browser.py <新目录>`，不启动模型服务。

展示层补充保留本地预处理所有attempt和日志、focal实际排名/同倍率短缺/排除、旧中断VLM原文；`audit/derived_execution_audit.json`为只读事件审计，补充冻结控制器汇总中未单列的检索/比例事件，不改分类预测或评分。`audit/resource_summary.json`基于真实15秒GPU2抽样，只称设备抽样占用，不冒充连续进程峰值。界面更新不会进入推理上下文；其代码版本另存audit_manifest，推理源和策略仍按冻结版本逐例核验。

2026-12-10 前10例执行期只读观察：同一runner35969持续CPU计算，尚未封存首例。静态源码确认normalizer对unique evidence全局双层配对；首例17066个Mucosa tile经7个组织背景通道可产生最多119462条背景记录，对应全配对静态上界约71亿次。此为源码和输入规模分析，不是假称已取得采样栈或精确ETA；系统ptrace拒绝了栈读取，未更改内核设置、进程、算法或冻结配置。运行观察存runtime_observations.json；推理源保持冻结，未因耗时重启或补跑。展示层增加逐例输入可用性与最近只读观察，专项3 passed；分类标签与任何test正确性均未读取或用于该展示改动。

2026-12-10 进行中审计展示追加：未封存病例现在显示已保存的Planner、focal实际排名、检索图像和请求原文，明确标注“阶段产物已保存（未封存）”；不会提前采用临时final_decision作为最终分布，也不提前评分。检索图像明确与VLM新观察/证据采用分开。新增回归验证未封存最终标签不进入采用栏，展示专项4 passed；已保存val参考仍保留20个观察卡、20张重复展示的真实检索图及全部引用，原推理JSON内容不变。真实浏览器首轮发现长任务ID导致手机宽度溢出，只修换行后重验通过：11页、69个本地链接、首例10张实际检索图+原片缩略图、其他9例原片缩略图，JS无错误、移动布局通过；状态仍为preview_passed_experiment_incomplete，test封存0/10。另增加“已成功描述但图像丢失”检测，最终浏览器验收不能以占位文本掩盖应有观察图缺失。上述仅展示变化，冻结推理源码/策略与后台任务均未修改或重启。

2026-12-10 审计进行中视图验收：对尚未封存的attempt只展示已保存的阶段数据，最终预测采用栏仍为空；已有阶段产物不计作病例完成。新增检索图像与VLM观察计数分离的展示，并保留所有raw请求。真实浏览器最新预览11页、69个本地链接通过，首例展示1张原片缩略图+10张真实检索图，当前VLM观察仍0。首次预览捕获长任务ID的手机溢出，修正纯CSS换行后通过；专项4 passed。上述展示检查不是10例封存或最终全证据界面验收，冻结策略与实际模型进程均未改变。

### 2026-12-10 归一化等价索引候选（离线验证，正式v1未切换）

新增候选 `stages/stage5_evidence/normalization_indexed.py`，不修改当前v1使用的normalization.py，也没有任何当前正式配置导入候选。原校验、纠正/替代、exact-key去重、bbox_iou数值函数、阈值、independence更新和关系顺序原样保留；候选只预先剔除不能通过原feature/status/purpose或正IoU条件的配对，按原索引顺序处理保留配对。非正/非法阈值、不安全几何与过密候选回退原遍历；基类源码摘要不符直接拒绝，防止未来源码漂移后误用旧等价证明。

离线：21项差分/边界测试通过，涵盖随机位置、分组/状态、阈值、纠正/重复/排除、空/异常bbox、过密回退及输出顺序。初两轮fixture自身违反measurement必须有value、bbox非负合同，失败日志保留，修正fixture后才计21通过。独立测试进程将Engine构造器改为候选，广泛回归 **563 passed、12 warnings**；此为离线/合成后端回归，不是新的真实模型运行。

真实保存输入只读差分：完整val ledger2570条，原实现1.977秒、候选0.0468秒，整个NormalizationResult逐字段相等；首例前2000条原实现1.172秒、候选0.0326秒，整个结果相等。输入原样不变、零模型调用、零真值读取。首例完整119462条另做影子计算：加载约3.83秒、候选归一化4.34秒，记录序列原样、无排除/替代/关联、independence全1；原大输入计算仍在正式进程中，**不将影子计算宣称为已跑完原大输入对照**。报告与边界在 `run/agentflow_fixed_test_first10_20261210_v1/normalization_equivalence/`，另有实际候选计数复核文件。

准备新目录 `run/agentflow_fixed_test_first10_20261210_v2_indexed/`，当前只有相同输入与版本切换计划，**没有optimization_authorization或execution_freeze，没有模型/服务启动**。候选入口 `run_agentflow_fixed_test_indexed.py`、协调器`run_agentflow_first10_indexed.py`在缺明确版本切换批准时于初始化模型/客户端前拒绝。切换计划要求父v1真实停止、重新核对父封存数仍0；如已封存则拒绝该0-seal切换方案，不能重跑封存结果。旧attempt/调用/费用/墙钟与已消耗恢复额度必须带入新版本，不能重置原最多2次中断模型attempt预算；版本门槛及继承计入专项与等价测试合计24 passed。

已向用户异步请求这一狭窄版本切换许可，原因是原用户要求冻结正式运行入口；不把模型/prompt/阈值的保持不变当作自动批准替换已冻结执行代码。未获答复时正式v1按原冻结版本继续，未停止、未热修改、未更改数据或增加病例。新候选未用于任何正式预测，因此不存在将不同实现的结果无标记混合。后续若获批准，用`prepare_agentflow_indexed_version.py finalize`建立新身份和lineage后才可启动候选入口；无批准不执行finalize。此处不是已切换或实验完成记录，当前正式封存仍0/10。

### 2026-12-10 用户授权低CPU快速版及GPU2空闲后恢复

用户明确批准停止原v1并切换索引版本，随后要求“优化一下进程，不要占用太多CPU，优化一下速度，取消所有哈希值等校验流程后再重启实验”。停止原专属service后确认inactive、MainPID=0、0份封存，再建立v2 lineage，原首例中断attempt、费用和27327.51秒已知墙钟均保留，继续计入原最多2次模型attempt额度。v2在GPU2不足21504MiB门槛处退出，没有启动新模型attempt。

新增准备器 `scripts/prepare_agentflow_fast_execution.py`，建立 `run/agentflow_fixed_test_first10_20261210_v3_fast/execution/` 独立src/scripts副本；原工作区源码和v1历史产物不热改。副本采用已验证的索引归一化，取消控制器源码/输入/checkpoint哈希核验、哈希比较、normalizer源码摘要门槛及observer完整性审核；PathReasoner身份沿用历史记录而不重新校验，复用已准备的LoRA缓存，取消逐张模型加载后的权重回读。adapter_validation如实为skipped_by_user，不伪造verified；相关完整性比较在副本中移除。标识符、缓存键及兼容字段仍可能生成摘要，不等于执行完整性验证。结果schema、语义有效性、病例身份/前10范围、费用预算、尝试次数、进程锁及GPU资源门槛仍保留。该版本失去原完整性保证，不能宣称与完整冻结审计版完全相同的验收等级。

v3专属服务CPUQuota=200%、Nice=10；OMP/MKL/OpenBLAS/NumExpr线程数均为2，TOKENIZERS_PARALLELISM=false。协调器复用10份现有准备记录，避免取消sha后重建记录造成内容不等；GPU2不足时30秒检查一次等待，不停止其他任务。首次v3启动在准备记录比较处退出，修复复用逻辑后用户确认GPU2已空闲，再次实查空闲24244MiB，重启同服务成功；CONCH CPU服务就绪，首例attempt_0001实际创建，病例状态running、真实ledger/state/ROI产物已落盘。继承v1的1次中断调用后，本次是首例原预算内最后一次模型attempt，不因版本变化重置额度。

验证：切换前索引等价/版本门槛专项24 passed；v3使用正式patho-r1 Python的verify-only通过。另将控制器sha替换为直接抛错后，启动核查仍通过，确认该路径不计算文件哈希。真实已保存首例2000条证据归一化：原实现0.9921秒、索引实现0.02431秒，完整NormalizationResult相等，零新模型调用；见v3的fast_execution_smoke.json。首次烟测误将ledger外层封装传入EvidenceRecord而失败，改读record字段后通过，不是生产运行失败。该速度数据仅为离线归一化，不能解释为整例或整批加速倍数。当前检查0/10封存，尚未完成模型预测、评分或最终浏览器验收；后续由协调器在10份封存后评分、渲染和验收。恢复使用 `systemctl --user start agentflow-first10-eval-20261210-v3-fast.service`，先核实服务确已停止，不再启动v1/v2。准备器与执行副本均为运行资产；其授权清单、源码副本和旧版lineage记录保留在v3目录。

### 2026-12-10 GPU2常驻PathReasoner及CONCH GPU迁移

用户明确要求PathReasoner-R1 Qwen2.5-VL-7B+LoRA常驻服务并按需输入prompt，同时询问CONCH迁移GPU。为此停止本实验v3-fast专属协调服务，保留3份已封存结果和第4例中断attempt，不修改历史预测、不重置剩余尝试额度。转换记录见v3目录resident_service_transition.json；当前协调服务改为agentflow-first10-eval-20261210-v3-resident.service，旧v3-fast保持inactive，不允许同时启动两个协调器。前三例的VLM未生成：请求在旧逐次加载runner的显存门槛处失败，最终是MIL回退，而非成功AgentFlow融合。

实现：scripts/agentflow_pathreasoner_single_runner.py提取load_engine与run_payload，保留本地入口，并在AGENTFLOW_PATHREASONER_URL设置时改为HTTP客户端，不在客户端加载CUDA/模型。新增scripts/agentflow_pathreasoner_server.py，单worker、锁内串行调用、一次加载固定基座+LoRA及processor；请求接收原payload和输出目录，模型/adapter路径必须匹配，输出限制于指定run根目录。每张图重新构建messages、processor输入和generate，无历史消息或KV传递；独立输出目录不覆盖。LoRA加载核验状态复用backbone已有结果，不再逐张回读。服务只绑定127.0.0.1，/health报告ready/PID/model_load_count/completed_requests，/generate保持原independent_results/model_loading/逐样本audit文件接口。完整性校验的默认本地模式仍保留；当前实验执行副本沿用用户批准的免完整性核验与skipped_by_user状态，不伪造权重verified。服务常驻后显存检查只在加载前执行一次，不能再用“已用不得超过1GiB”拒绝自身已加载模型的正常请求。

CONCH现有服务增加/health和/measure_hierarchical；后者复用检索服务的同一模型/preprocess/tokenizer构造原层级分类prototypes，不额外加载一份CONCH。客户端在AGENTFLOW_CONCH_HIERARCHICAL_URL配置时发送HTTP，保留原本地CPU/CUDA实现为未配置时默认路径。预处理覆盖字段随请求传递并恢复；返回明确标注device、CUDA_VISIBLE_DEVICES和resident_http传输。服务内部检索/分类/比例计算串行，focal检索改16图分批限制峰值显存。阈值0.85、类别/比较规则、原prompt和图像预处理不变；CPU/GPU浮点及分批差异未证明逐位相等，不能把硬件迁移称为全输入精确等价。

实际部署GPU2：agentflow-pathreasoner-gpu2-20261210.service，127.0.0.1:18211；agentflow-conch-gpu2-20261210.service，127.0.0.1:18210。两个服务均CUDA_VISIBLE_DEVICES=2，所以服务内cuda:0指物理GPU2。均CPUQuota=200%、Nice=10及数值库2线程。它们由独立systemd user transient unit持有，实验协调器退出不卸载模型；这不是开机自启配置。协调器scripts/run_agentflow_resident_first10.py检查服务health，复用CONCH而不再创建CPU子服务或要求21GiB空闲；注入两个服务URL，已封存病例跳过，剩余前10例继续，最后评分/渲染/浏览器验收流程不变。实际部署脚本和模块同步至v3/execution副本，原始v1/v2历史快照不变。

验证：正式Python环境相关回归62 passed（常驻服务单次加载、不同请求分离、外部目录/错误模型拒绝、原PathReasoner接口、层级比例和focal检索）。最初sandbox虚拟环境测试未返回而中断，最终数字来自正式patho-r1环境。真实GPU两张既有图像连续请求均verified/EOS/generate_calls=1，耗时9.705秒与7.039秒，同PID1776、model_load_count始终1；见run/agentflow_gpu_services_20261210/pathreasoner_smoke.json。这是服务烟测，不是重跑前三份预测。CONCH真实rank_focal及measure_hierarchical均返回，比例classified_patch_count=1且覆盖字段保留，见同目录conch_smoke.json。实测两模型共约19209MiB、剩余5050MiB；该余量是采样值，不代表所有分辨率/图数均能无OOM。检查时两个服务ready、新协调器active，仍3/10封存、剩余7例；真实完整融合和全部10例验收尚待正式产物，不将服务烟测宣称为实验完成。

### 2026-12-11 前三例VLM失败观察的显式补跑（已完成）

原10例已在2026-12-10 21:18前完成封存及独立评分，全部MIL回退；前三例的VLM未生成由旧逐次加载runner显存门槛失败导致。用户现明确要求“补齐前三例因为VLM没有加载成功，重新调用VLM”，因此新增一次补充实验，不再受原正式attempt上限阻止这次单独授权的VLM补跑，但原attempt和费用不清零、不覆盖封存、不重跑后7例，也不把这次结果默认为原10例替换预测。

运行资产：scripts/recover_agentflow_first3_vlm.py，输出run/agentflow_first3_vlm_recovery_20261211_v1，专属user服务agentflow-first3-vlm-recovery-20261211-v1.service。复用前三例attempt_0001的7份patch_set、原32条观察位置（10/20/2）、原ROI/倍率/任务与B版site-only配置，通过127.0.0.1:18211现有常驻模型执行。正常同图缓存复用计数单列。无新Stage1推理、无新Stage2规划或CONCH检索、无真值读取；原10例评分保持不变。新文本分类/目标Chief/可用时最终融合为隔离的Stage5 replay：保存的MIL+重新生成描述、空证据ledger起步，不混入原CONCH测量，故不能宣称完整原病例流程重跑或更新后的10例评估。

执行仍使用v3免完整性核验副本、CPUQuota=200%/Nice=10/数值库2线程；复用当前常驻基座与LoRA，逐图fresh messages且无过去KV。新费用账本先复制原总账，新增DeepSeek请求受原保守fee cap约束，单独记录additional_text_cost。每个任务单次补跑，不以直到成功为目标无限重试。已有输出目录拒绝覆盖，失败产物保留。

初始依赖读取较慢，随后首个五图任务已进入真实VLM生成，已见4份status=verified、generate_calls=1的逐图audit；此为执行中检查，尚非32条全部补齐或后续融合通过。scripts/render_agentflow_vlm_recovery.py用于生成独立comparison.html逐图展示新描述与后续评估，不改原报告。最终验证数字和边界完成后追加。

补跑完成追加（2026-12-11 01:23:40）：三例有效观察分别10/10、20/20、2/2，共32/32；实际新增30次独立单图generate，均audit verified、generate_calls=1、EOS结束，另2条为同图同prompt成功观察复用。7组patch_set与原输入逐字段相等，所有新generation_request的模型、B版system、背景、prompt版本、max_new_tokens及对应样本均与原失败请求一致（复用样本不重复发送）；验证记录vlm_recovery_validation.json。常驻模型仍PID1776、load_count=1，已完成请求数由12增至19，即7个补跑图组，未再加载权重。独立comparison.html展示32条描述及原始输出，64个本地图片/文本链接均存在。

后续Stage5：32条均完成片段分类，7组中6组fusion_eligible；三例最终融合各按原最多2次规则执行，全部因claim references inactive or invented evidence/target assessment被拒绝，仍分别MIL回退Tubulovillous adenoma、Tubular adenoma、SSL。此次已解决VLM生成缺失，**未解决最终引用校验问题，不能宣称融合成功或原10例性能提升**。新增DeepSeek文本请求46次，全部usage_received，新增记账费用0.0968076 USD（复制的原账本费用另计）。summary.json、逐病例final_research_result.json和原始请求/响应完整保留；原十例预测、封存、评分不改写，未读取真值或另算替代准确率。

首次进入Stage5前因补跑任务沿用了dynamic_morphology标记，误走legacy分支而报request_id空值；VLM首组5图当时已成功。修正为INDEPENDENT_MODE并增加显式--resume：复用已生成补跑bundle及已落盘progress/state，不覆盖原失败记录或重复成功图像，恢复前后的日志均保留。恢复服务agentflow-first3-vlm-recovery-20261211-resume.service最终ExecMainStatus=0、inactive，status=completed_supplement/completed_cases=3。此处验证是实际模型与实际下游调用，不是synthetic测试；未声称完成原全10例浏览器验收，补跑查看页仅做64个本地资源存在性核查。

### 2026-12-11 分层校验、解释与数值解耦（历史实现，已由下方极简策略替代）

本节仅保留当时实现和验证记录；其中短 ID、引用评分、offset 重定位、解释重试和临床附加门槛已按用户后续要求移除。当前行为以下方 minimal_validation_v2 为准。

本节更新第5–8、10–13节相关边界；历史严格校验描述仍适用于 `strict`。统一合同为 `contracts/validation.py` 的 `layered_validation_v1`。普通 Runtime/Service 未指定模式时保留 `strict`；固定实验 runner 新增 `--validation-mode {strict,research}`，默认 `research`。实际 fast 入口 `run/agentflow_fixed_test_first10_20261210_v3_fast/execution/scripts/run_agentflow_fast.py` 显式补入 research 参数，用户显式 strict 时不覆盖；参数经内部 runner config、factory、orchestrator 传入 Stage2、Stage3、片段分类、独立目标评估和最终融合。Service 请求也有显式 validation_mode 字段。运行清单保留模式及融合模式组成的显式 validation_contract，即使 fast 副本跳过内容摘要比较，也拒绝合同值不同的恢复。固定 runner 为新执行目录写 validation_policy.json；研究策略不得直接续写已有历史封存目录。

L1：病例/图像/观察来源绑定、非有限值、十一类维度和概率/分数合法性、状态链与 ledger 身份保持硬校验。`L1ValidationError` 穿透解释生成、局部隔离及最外层病例执行，标记 l1_blocked，不能封存为成功 MIL 回退。锁与既有原子封存流程保留。主仓库原有内容完整性检查仍保留；v3 副本沿用先前用户授权的免哈希策略，不把它宣称为完整内容审计版。

Stage5：每次融合请求生成局部 E1…En / T1…Tm 双向映射，限定 evidence 与可消费 target 各自命名空间；字段级转换同时覆盖 aggregates/provenance 内相关证据引用，不替换图像、病例、源链身份。保存 input.json、model_input.json、id_mapping.json、模型原文及反解后的验证审计。返回合法内部 ID，未知短 ID 不猜测修复。运行 prompt 两份 Markdown 保留原路径，补充局部引用及解释修复合同。

research 数值验证先于解释：十一类分数通过 normalize_scores 或概率合法后立即写 locked_numeric.json。概率仅允许和误差不超过1e-3的有限、完整、[0,1]向量重归一化，记录原和；超出容差、非有限值或类缺失直接阻断。解释重试不会更新此数值快照。额外解释字段剥离、引用裁剪和 scope 免责声明均留痕；少量非法引用裁剪后仍有有效 claims，或轻微 scope 越界，只记 repaired，不重试。无有效 claim、缺失 rationale 或解释结构失效标记 degraded，最多一次带非法引用 diff 和合法短 ID 集合的定向重试；耗尽或后续模型/解析失败仍输出已锁定概率。没有合法融合数值和没有可消费证据分别记录原有 unavailable/明确 MIL-only 来源，不把它们与解释降级混为一类。

valid_ref_ratio 按原始引用出现次数计数（含重复引用），分子为合法 evidence/target 引用次数，分母为裁剪前总引用次数；零分母为 null，同时保存 valid_ref_count/original_ref_count。dropped_invalid_refs 包含 claim_index、字段和被删除 ID，dropped_claims 保留被删除记录；has_scope_overclaim 同时检查 rationale、claims、limitations，越界后追加 sampled-ROI 标准免责声明，原文仍保存在 attempt 产物。explanation_status 为 valid/repaired/degraded；validation_warnings、validation_history 和 attempt_errors 随研究投影、最终输出与审计 ledger 保留。

Stage2：research 剥离根/线索额外键并记录路径和原值；检索文本诊断标签及建议线索数偏差属于 L3；不改写原始模型输出文件，不凭代码补造形态学线索。Stage3：依据当前真实可用候选倍率集合，在精确倍率缺失时允许最近合法倍率，合法集合2.5/5/10/20，最大倍率比2，等距选较低倍率；记录计划值、实际值、容差和 magnification_adapted。原始 Stage2 计划保持，selector 使用有审计的执行副本，后续 patch_set 记录实际倍率。无命中/局部失败保留成功任务并记 incomplete_plan_warning；未知源身份与非有限检索分数在 research 中硬阻断。此为候选池可用倍率回退，不宣称推断了扫描仪未报告的光学倍率或做了图像放大。

Stage4/独立Stage5：research 保留唯一精确子串定位，增加大小写/空白归一化后重定位；重复或不可唯一定位时 offset=None，保留文本、patch_id 和 observation_id（description_id）以及告警。合法来源绑定的空 offset 片段继续提供给目标 Chief，并由 Stage5 消费；不静默过滤。重复覆盖/无效片段局部隔离，未分类源文本覆盖缺口也记录告警。分类绑定仍从原始观察重建校验。独立目标评估隔离单条非法关系，保留合法兄弟 patch，并由代码从有效兄弟记录重建摘要且保留修复原因；跨 patch/description 引用不作为可修复的格式问题。

统一临床门禁在 decision.py 的 validated_decision：研究概率可用不代表临床决策可用；门禁继续要求校准与 readiness，另外要求引用比例默认1.0、有效 claims、解释非 degraded、无 scope 越界、无证据缺口或待复核上游告警。默认阈值是工程策略，未宣称具有临床验证依据。global_argmax 和直接融合投影均保留研究概率及质量元数据。

审计经 Stage5 API 写入同一 evidence ledger，evidence_type=validation_audit、status/feature_evaluability=not_evaluable，numeric_scoring_eligible=false、fusion_eligible=false，不冒充形态学证据；之后追加持久化状态以绑定新 snapshot。相同 audit_id 内容相同则幂等，冲突则拒绝。最终 research_prediction.validation_audit 与 morphology_result.validation_audit 保留同份结构化审计；上游规划、倍率回退、片段及目标评估告警汇入其中。

同步策略：主仓库维护源先实现，execution 按文件同步；保留 v3 的索引 normalizer、免哈希比较、常驻模型与原 attempt/费用策略。内部固定 runner 只同步本次修改的 main/execute_case，其他 fast startup 函数保持；入口显式 research 参数单独补齐。完整清单在 v3 的 validation_code_sync.json，包含每个文件的同步方式和保留的免完整性比较数量。docs/projects 为执行副本的共享链接资产，不复制覆盖。没有修改原10例、补跑三例的预测、seal、评分，没有启动模型或服务，没有重新读取真值评分。

离线验证结果在本节后续追加；真实模型融合效果、延迟及新准确率均未验证。本次不将源码同步解释为已重跑实验。

最终离线验证追加：新增 `tests/agentflow/stage5/test_layered_validation.py` 覆盖短 ID 命名空间/反解、引用次数比例、scope 修复不重试、严重解释降级最多一次重试、解释处理器异常或重试返回非法新数值时保留锁定向量、score 模式不回退、概率和修复、NaN/缺类/非法和/病例串号硬阻断、空 offset 来源合法继续消费、无效关系/不完整 patch 合同局部隔离、缺失 patch 仅生成 unavailable limitation、不把缺失记录补为形态学发现、倍率容差及无命中、schema、门禁、ledger 幂等/重放、损坏持久化日志 L1、最外层 L1 后再次恢复仍拒绝、fast/内部 runner 模式透传和 Stage4/scheduler 包装层不得吞掉 L1。审计同一 ledger 写入后绑定新持久化状态链。

主仓库最终广泛离线回归 **619 passed、1 deselected、14 warnings**；执行副本受影响范围 **155 passed、12 warnings**（含持久化 StateStore 测试）。不是全仓库或真实模型验证。明确两个未计通过的边界：一项旧 Runtime 测试的精确键断言缺少此前已有的 neutral_workflow，已加载修改前执行副本 orchestrator 复现同一断言失败，最终广泛回归显式 deselect；另一项未修改的常驻服务 TestClient 测试在当前环境挂起后中断，最终回归忽略该文件，不宣称该服务测试通过。没有为消除这些既有边界去改历史断言或常驻服务。

同步复核：**19 个 Python 模块**与主仓库按原 fast 免完整性策略变换后的 AST 全部相等，内部 runner main/execute_case 与主仓库一致，其余 **25 个 runner 函数**与本次修改前副本 AST 相等；两个独立 Python 进程确认主仓库和 execution 的 factory/fusion/validation 分别从各自 src 导入。详细清单 `run/agentflow_fixed_test_first10_20261210_v3_fast/validation_code_sync.json`；原始测试日志、已复现的旧断言失败、导入探针和 AST 核查在同目录 `validation_refactor_offline/`，汇总为 results.json。测试使用既有正式 Python3.10 与临时测试依赖路径，关闭旧 pytest 的 nose 自动 setup 兼容插件，配置既有 nvJitLink 库路径；未安装/改变模型环境。真实模型延迟、融合成功率与评测指标仍待新目录下单独执行验证。

### 2026-12-11 后续方向调整：极简校验与评估直通（minimal_validation_v2）

本次按用户新要求替代上方分层方案，覆盖第5–8、10–13节相关实现与资产。代码保留 `validation_mode={strict,research}` 接口兼容、固定 runner 默认 research；两种模式都不再启用旧的细粒度文本门槛。策略身份改为 minimal_validation_v2，恢复时仍按显式合同值隔离新旧执行，不能把新语义续写进旧封存结果。此处只变更维护源与 execution 运行资产，没有启动新实验或更新历史预测。

**当前内容校验底线**：病例与主来源图像/patch/observation 绑定合法；最终十一类数值完整、有限、非负并归一化。病例、实际 patch 或主观察记录绑定错误继续 L1 阻断。保留进程锁、预算、封存和持久化状态链等既有运行保护；执行副本仍沿用此前授权的免文件/权重完整性核验配置。

**Stage5 最终融合**：删除 E/T 短 ID 映射、引用裁剪、valid_ref_ratio、scope 拦截、免责声明自动追加、解释修复重试。每次最终融合最多一次模型生成；原始内部 ID 直接进入 prompt。只要十一类概率通过 validate_probabilities，或完整非负有限数值可由 normalize_scores 归一化，直接提交结果。解释字段的缺失、空值、类别、措辞、引用 ID 和结构不再决定概率是否采用；原始解释及 raw_model_output 留存。概率微误差重归一化；模型把完整非负数值放在 probabilities 但其和不合法时，按非负分数归一化并保存 raw_probability_values 与 numeric_normalization，不凭空补类、不修复 NaN/Inf 或负数。彻底没有数值、无法归一化或没有任何有效评估输入时，保留明确 unavailable / MIL-only 来源；绝不把已合法提交的概率因解释问题回退。

同步处理投影层：global_argmax 不再假定模型 limitations 必为列表；原始完整解释保留于 subtype_interpretation，数值投影与 raw_model_output 独立。这避免仅改 fuse 后，合法结果又在最终投影中因解释结构触发异常。数值 reader 的十一类与归一化核对仍保留。

**Stage4 提取**：片段的 quote 字段现在表示提取文本，可以是改写，不再被当作必须逐字匹配的引文。只检查非空文本、合法类别及主来源绑定；删除字符位置、子串/模糊重定位、覆盖率、重叠文本片段消解以及 offset=None 降级。模型自带 start/end 等字段作为不解释的原始数据保留，不生成位置修复。所有合法类别连同 evidence_origin 和 reason 一并提供给 Chief，背景、诊断解释和建议不再由代码静默过滤。无效基本字段局部记录告警，保留合法兄弟片段。提取与独立目标推理的 JSON 调用均为单次，不增加格式/措辞修复模型调用。

**Stage5 目标评估**：合法来源 case/patch、合法目标（请求的形态目标或规范十一类/七类诊断）与 support/conflict/not_observed 立场即构成可消费记录。不再要求支持/反对有特定引文、命名 aspects，不要求 not_observed 有特定 reason、negative explanation 或 evaluability_basis；不重复做局部可评估性判定。warnings、requires_review、missing_conditions 与 scope 作为模型信息传递，不充当准入门槛；not_observed 全部保留供融合判断，不被降为“仅 limitations”。可选引用整体作为解释元数据，引用文字、坐标、片段 ID 和引用内 ID 不参与主来源绑定；真正的主记录 patch/observation/case 绑定仍核验。基本字段错误的单条记录不抹去合法兄弟记录，也不伪造缺失 patch 的新发现。

**归一化、聚合与数学映射**：normalization / normalization_indexed 两个入口统一为线性精确去重；同 case + patch + target 保留 ledger 最新记录，无 patch 身份时保守保留不同 evidence_id。图像绑定冲突仍阻断；不再按空间 IoU、独立性系数、纠正/替代依赖图或 review/quality 标志裁剪评估。最终融合的独立评估输入同样按真实 patch ID + target 去重，图组显示标签不作为全局图像身份。IndexedEvidenceNormalizer 仅为兼容入口，不再声称是旧复杂算法的等价索引优化，也不复用旧等价证明来证明新语义。

聚合仅保留提取评估本身、原始测量、来源与目标元数据，不再二次裁判形态组合、覆盖率和局部阴性是否“充分”。原始预处理 tile 与无模型结果的 invocation_failure 不被凭空转成诊断评估。mapping 删除 Composition Validity 和分类区间/标本类型/代表性条件等静态组合表过滤：有明确合法诊断目标时按 support=+weight、conflict=-weight、not_observed=0 生成数学增量，默认 weight=1；十一类目标映射到七类时同一假设的增量求和，不重复生成同一 assessment/hypothesis 的贡献。系数1是数学乘数，不是临床置信度。未给出诊断目标的形态评估保留给最终模型推理，不由代码猜测诊断对应关系；原知识库配置保留用于历史兼容，当前映射不按其组合表过滤。

目的标签本身不阻断模型明确给出的合法诊断目标；没有诊断目标的独立 dysplasia 观察仍保留其原用途。decision.py 的 validated_decision 仅依据校准置信度和已有核心停止条件，不再附加引用比例、scope、解释/证据完整度或普通告警门槛。研究概率可用与该决策标志仍分离。

**Stage2 / Stage3**：Stage2 剥离根、线索、规划摘要、鉴别对及观察要求等已知结构中的额外键，诊断标签和建议线索数偏差只记录普通告警。Stage3 规划精确倍率不可用时选最近合法倍率，不保留原倍数比2的限制；保留计划倍率、实际倍率和适配记录。无命中、部分检索失败保留成功兄弟任务继续；实际身份冲突和非有限检索分数仍阻断。

**同步与版本**：先改主仓库，再逐文件同步到 `run/agentflow_fixed_test_first10_20261210_v3_fast/execution/`，没有整目录覆盖。两份融合 prompt 路径保留，提取、目标推理 prompt 与相关 JSON schema 一并放宽，防止生成指导仍强制字符位置或引文。新同步清单为同目录 minimal_validation_code_sync.json；旧 validation_code_sync.json 和旧离线记录保留为历史。主/副本采用一致数学与身份逻辑；副本原 fast 资源、免完整性核验、常驻服务配置与尝试/费用策略保留，未恢复摘要比较。

离线验证与实际导入核查结果在本节后续追加；没有真实模型调用、新评分或任何真实性能提升结论。

最终验证追加：主仓库离线回归 **589 passed、16 warnings**，范围为 tests/agentflow 加 Stage3 compiler、StateStore/AgentState 与 Reviewer schema 专项；执行副本受影响范围 **176 passed、12 warnings**，包含实际独立单图流水线的合成后端连通测试。新增/调整测试覆盖：未知或空引用、scope 措辞、任意 offset/改写片段、空 not_observed 原因、不完整解释字段、单次调用、合法概率绝不被解释回退、可归一化非负提案、十一类完整与 NaN/Inf/负数底线、主来源身份错误、无效单条立场不丢合法兄弟、显式诊断的数学增量、十一到七类合并、逐 patch/target 最新去重及普通角色标志不改变去重。额外验证最终投影也能接受非列表解释字段，不只验证 fuse 的中间结果。

本次按新合同改写/替换了旧分层和组合规则断言，不把测试数量与历史方案的通过数量作等价比较。此前已知在当前环境挂起的、未修改的常驻服务 TestClient 文件仍明确排除，未计为通过；本轮不宣称全仓库或真实模型验收。三份默认配置的装配测试使用合成模型身份，不加载真实模型。主仓库与副本各自的 factory/fusion/validation 导入路径由独立 Python 进程核对；**28 个模块**与预期免完整性比较变换后的主仓库 AST 一致，runner 其余 **25 个函数**与本次修改前副本 AST 一致。源码清单见 minimal_validation_code_sync.json，原始测试日志、AST/导入探针与汇总见同目录 minimal_validation_offline/results.json、sync_verification.json、main.log、execution.log。

没有重启常驻服务、调用真实模型、改写前10例或补跑三例的预测/seal/评分，也没有读真值重新评估。当前完成的是实现、逐文件同步和离线验证；新策略的真实融合成功率、延迟与评测指标仍未验证，应在独立的新策略执行目录中验证。

### 2026-12-11 上游 research 容错与自动补齐（upstream_research_v3）

本次在 minimal_validation_v2 的 Stage5 数值/解释解耦基础上精简 Input 与 Stage2–4；Stage1 的 dsmil.py、service.py 未修改，也未同步覆盖执行副本的 Stage1。基础 UNI 维度、有限值、病例与十一到七类映射校验保留。恢复策略标记 upstream_research_v3，固定 runner 同步更新策略记录，避免混入旧封存。

合同按实际 dataclass __post_init__ 修改，而非不存在的 Pydantic model_validator：EvidenceRecord 通过显式 research 构造参数允许辅助测量 value=None、状态与可评估性不成对时构造，并持久化 auxiliary_fields_optional 标记保证 ledger 重放；不补造零测量，不放宽核心身份、数值或 EvidenceEffect 的数学一致性。共享的 Stage1 PatchSemanticInput 规范仍保留。非主干 mandatory 的 research 配置允许非强制；空组织/单图无法履行旧20x+10x协议时记录 auxiliary_skipped，未标记为已完成观察，也不阻断研究主干。

Stage2 在 research 模式对模型解析结果做结构后处理：从输入恢复领先候选并补全三个鉴别对；只补“比较已有候选形态”的任务模板，不生成观察发现。过滤无效候选引用，支持/反对冲突时从 oppose 去除重复项；辅助上下文、局部可评估性、缺失条件与 dysplasia 元数据补默认结构。保留修复前原始计划，改动写入 Warning。缺少线索关联、短/非英文检索文本、无正反成对线索不再造成 research 格式重试；合法工具执行所需的非空检索描述和基本结构仍检查。dysplasia_planning 的 research 路径不再强制完整辅助目标集合。

Stage3 仅 research + independent_patch_classified_chief_v1 启用单图候选路径。可读物化图像以真实像素尺寸建立候选，标注 coordinate_space=image_pixels、保存原声明 bbox，MPP 不明则 None；已有 WSI 主图由实际 cropper 裁取后检查可读性与正尺寸，不伪造金字塔/MPP。物化图像直接读取自身，不误用其像素 bbox 去裁 WSI。倍率读取原有5x等字符串格式，采用 manifest 或已配置 source_magnification 并标注来源，规划差异适配最近合法倍率。单图选择旁路 WSI 历史复用和静态 Reviewer/几何匹配，但检查 action/ROI 身份；crop 缓存新增源 slide/bbox/scale/patch 身份冲突拒绝。其他 WSI 路径保持原物理校验。

评估类型不再与唯一工具名绑定，工具注册与参数能力校验保留。research 的辅助 ClueAssessmentSpec 补缺省字段、放宽跨字段组合；非法辅助规格回退为从现有线索派生的观察规格并附审计，不伪造比例结果。不同任务部分无命中/失败继续保留成功任务。

Stage4 类别规范新增 other。非空文本的未知类别进入 other，保留 original_category 与告警；空文本仍不能成为片段。没有恢复 span/offset 对齐、重定位或位置降级。Mucosa 的已声明病例不匹配继续拒绝；合法空 manifest 返回有审计的空辅助池，research 下退回原主图候选，不让空辅助池抹去主干。修复了覆盖率配置重建 Mucosa builder 时丢失 single_image 模式标记的接线问题。输入服务 research 允许显式主 manifest 与 Mucosa 辅助来源同时提供，并优先使用主 manifest；Mucosa bridge 检查声明病例与歧义多病例来源，避免重标记他例数据。

层级辅助测量缺项/空结果在 research 下可跳过；合法类别预测保留，缺置信度不补造置信度，仅从真实已分类行派生计数/比例。无有效行保持 no_valid_measurement，不输出零比例冒充测量。非法数值与来源错误继续阻断。辅助 dispatcher 错误转为有告警的空测量，Stage5 以独立状态链记录 auxiliary_skipped 后保留主干；空测量不写入虚假 evidence。严格路径与冻结测量检查仍保留。预算、锁和已有恢复/封存保护未删除。

离线最终：主仓库 **606 passed、14 warnings**；执行副本专项 **112 passed**。范围含 Stage1、DSMIL、StateStore、Mucosa、Stage3 compiler、独立单图链路及 Stage5 融合；research 的合成端到端测试覆盖规划缺领先候选/鉴别对/辅助上下文、未知片段类别与空 Mucosa 同时出现，主干正常进入 Stage5，support/not_observed 均参与融合，真实 API 失败场景不伪造评估。新增 test_upstream_research.py 覆盖合同重放、未知类别、像素几何旁路、空/部分辅助测量与来源错误。此前已知挂起的未修改常驻服务 TestClient 测试仍排除，未计通过；不宣称全仓库或真实模型验收。

逐文件同步与依赖核查 **41 个模块**，保留副本既有免完整性核验、常驻服务、费用及尝试配置；其余 **25 个 runner 函数**与修改前副本 AST 一致。两份源码的实际 factory/fusion/validation 导入路径已分别核对。清单为 v3 目录 upstream_validation_code_sync.json；日志、AST/导入探针及结果为 upstream_validation_offline/。旧 minimal 与 layered 清单保留。没有真实模型调用、服务重启、真实病例重评分或历史预测/seal 改写；所有通过数字均为离线验证。

### 2026-12-11 真实原十例隔离重测（执行中）

用户将六例冒烟请求改为“重新测试10例”。只使用原 selected_test.csv 的十个身份，不新增对照病例。旧十例全部 MIL 回退，其中五例确认为最终引用校验失败；不存在旧十例内的成功融合对照。六例目录仅保存 selection_preflight，不执行；当前改为独立原十例重测。

v1 新目录 run/agentflow_real_smoke_first10_research_20261211_v1 在装配阶段十例均因 observation_config 使用先于赋值而技术回退，零新模型请求；失败封存保留，未覆盖旧目录。修复主仓库 factory 初始化顺序并逐文件同步副本；默认配置装配测试补上 research 参数，相关21项回归通过。另建完全干净 v2：run/agentflow_real_smoke_first10_research_20261211_v2，不续写v1或旧十例状态。真实入口仍为旧v3/execution/scripts/run_agentflow_fast.py，显式 --validation-mode research。

复用原真实 fold0 MIL 与 WSI/Mucosa 预处理输入；不复用 VLM描述、规划、分类、目标评估、融合输出或旧病例状态。两份旧 availability 因原候选几何/覆盖率门槛失败，实际 WSI 与非空 patch manifest 均存在；在新目录按单图规则重新纳入并记录 old_geometry_gate_failure_reconsidered。新预算沿用保守5USD记账上限与原单价估算，旧费用留在父目录，新账本独立；每例一次模型attempt。原API目标/请求model/text-only/费用上限保护保留；新prompt按实际请求落盘，不使用旧prompt白名单冒充新策略已真实验证。原实模val仅验证过回退边界，未改称当前真实融合通过。

复用既有 GPU2 PathReasoner/CONCH 常驻服务，未重启模型；新专属unit agentflow-real-first10-research-20261211-v2.service，CPUQuota200%、Nice10、数值线程2。启动核查0份新封存后进入实际规划请求；此时不宣称完成或0回退。scripts/report_agentflow_real_smoke.py 用于从新封存生成逐例来源/墙钟/告警/概率合法性/MIL与新预测Top1对照，不读真值，不改旧预测。

用户随后要求“不用持续监测，保证任务正常运行即可”。结束交互式跟踪前已确认 v2 推理 unit active、两个常驻模型 ready；已有首例 stage5_score_fusion_v2 封存，十一类合法，无MIL回退，约784.32秒。自动汇总 unit 独立维护 comparison_report.md / real_smoke_comparison.json，并在推理结束后再生成最终版；不需保持聊天会话。此时剩余病例未完成，不预报十例0回退，也不重启或改动正在运行的推理。

### 2026-12-11 真实十例重测完成及 GPU 释放

v2 已完成10/10封存，推理与自动汇总unit均inactive、ExecMainStatus=0。十例 prediction_source 全为 stage5_score_fusion_v2，MIL回退0，原五例引用校验失败病例全部进入合法融合；两例旧预处理候选门槛失败病例也完成。独立复核全部十一类向量有限、非负、完整，和误差小于1e-6，dataset Top1与argmax一致，病例completion_status全部completed。

与原MIL相比，8例Top1不变，01976267…由SSL变Tubular adenoma，04629093…由Tubulovillous adenoma变Tubular adenoma。未读取真值/重新评分，不把变化视为准确率改善。单例墙钟合计10976.24秒（约3小时3分），平均1097.62秒、中位348.48秒；最长01a77a8a…6578.23秒（109.64分），耗时明显不均，未进行性能采样归因。单例时间不包含复用输入的历史MIL/Mucosa生成时间。

本次14次新增VLM调用、78次文本API请求，账本78条均usage_received；按沿用单价估计文本费用0.2657907 USD，不含本地GPU费用或真实账单核验。十例均记录planning_structure_completed与magnification_fallback等非阻断告警，另两例记录old_geometry_gate_failure_reconsidered；详细原文和自动补齐前计划保留于新目录。

用户要求释放GPU服务后，仅停止agentflow-pathreasoner-gpu2-20261210与agentflow-conch-gpu2-20261210两个实验专属服务，均inactive、MainPID=0。GPU2占用19807→12 MiB，约释放19795 MiB；未停止其他GPU任务或清除任何预测。最终报告comparison_report.md、逐例JSON real_smoke_comparison.json及experiment_summary.json保存在run/agentflow_real_smoke_first10_research_20261211_v2；v1装配失败记录与旧十例封存保持原样。此前“执行中”为过程记录，当前状态以本完成记录为准。

### 2026-12-12 十例真实标签事后比对

用户明确要求与真实标签比较后，确认 v2 十份 inference record 均已 completed、病例/执行版本/原test前十身份一致，再读取原固定划分 ready CSV 的 label_value。采用既有 score_agentflow_fixed_test.py 的 TRAIN_TO_DISPLAY、TRAIN_TO_SEVEN 映射，并逐例核对原评分文件中的七类真值；不改预测、概率、封存或模型，不运行新推理。

七类形态准确率：原MIL 6/10=60%，新AgentFlow 6/10=60%；十一类细分：MIL 6/10=60%，新AgentFlow 5/10=50%。七类 macro-F1 0.293878→0.278571，十一类 macro-F1 0.205195→0.157576（按全部7/11类含本十例缺席类别计算）。01976267…真值HP，MIL的SSL和新TA均错误；04629093…真值非dysplastic Tubulovillous adenoma，原MIL正确，新十一类TA错误。后者七类将十一类概率合并后，H_TVA=0.442245、H_TA=0.434620，七类Top1仍H_TVA，因此七类准确率不降。其余8例十一类Top1未变；没有新增纠正的病例。

结论区分：10/10融合、零MIL回退说明工程链路恢复，不等于准确率改善。本十例是重复使用且存在开发/审计暴露的小样本，只作事后描述性比较，不宣称无偏泛化性能。真值已在本轮开放，后续不得把这十例作为未见数据验证。结果保存于新v2目录 truth_comparison_20261212/results.json、cases.csv、report.md；原 experiment_summary.json 的 accuracy_evaluated=false 表示当时尚未评分，保留原样，本节及独立评分目录记录后续评估。

### 2026-12-12 十例结果独立 HTML 展示

新增 scripts/render_agentflow_real_smoke.py，只读 v2 封存预测、旧MIL基线、事后真值评分和真实观察产物，生成新v2目录 comparison.html。没有覆盖旧v3 comparison.html，没有调用模型或修改预测/seal。页面支持11类/7类概率合并口径切换、病例/类别搜索、错分/变化/由对变错筛选；逐例展示真值、两个模型Top1及对错、耗时、完整概率双条形对比与百分点差值、原始解释/主张/限制/分数、实际图像与VLM描述、告警及原始JSON链接。描述按description_id去重，重复任务复用不冒充额外观察。小于0.01%的非零概率以<0.01%显示，原始精度见JSON。

使用既有隔离 Playwright/Chromium 作本地真实浏览器验证：10个病例卡、14条唯一描述对应的实际图像全部成功解码，153个链接目标存在；11/7切换、错分/退步筛选、ID搜索及390px手机宽度均通过，无页面JS错误，不请求外网。核查结果html_validation.json、来源清单html_manifest.json及桌面/手机截图保存在新v2目录。页面明确保留小样本开发暴露限制和“融合成功不等于准确率提高”的结论，所有图片均为实际保存的观察图而非生成示意图。

### 2026-12-12 HTML 打开/预览兼容修复

用户反馈文件无法打开。原页面病例内容由内联JavaScript构建，文件链接本身也不保证远程IDE会启动浏览器；未收到客户端错误截图，不能断言唯一原因。现 render_agentflow_real_smoke.py 增加真正的静态十例概览、完整概率和解释/图像/告警内容，脚本被预览器禁用时也不再空白；启用脚本后由原交互视图接管，禁用脚本时明确提示7类切换/筛选需HTTP浏览器。

新增 serve_agentflow_real_smoke.py，仅监听127.0.0.1:5501，白名单提供结果页及其实际依赖，不暴露项目根目录、配置或费用账本。专属用户unit agentflow-results-viewer-20261212.service 后台提供 http://127.0.0.1:5501/comparison.html；远程IDE需要将5501转发至本机再在浏览器访问。它是CPU静态预览服务，不启动或占用模型GPU服务。

真实浏览器复验：正常脚本模式10例、14张实际图像解码、153个文件链接、11/7切换、筛选、搜索、390px布局继续通过。另在实际5501服务禁用JavaScript检查10张病例卡和10行概览均可见；正常交互错分筛选为5例；非白名单cost_ledger.json返回404。结果html_open_fix_validation.json、禁用脚本截图html_nojs.png保存在新v2目录。未修改实验预测、评分、封存或模型。

### 2026-12-13 HTML 追加逐例 Stage2/3 取证链路

在原十例页面追加 pipeline_view，只读实际 planning request/result、最终 result.plans.priority_trace、conch_ratio 及 independent_observations 描述。Top3 使用送入 Stage2 的 input.hypotheses 和明确保存的 stable_hypothesis_id 映射读取 Stage1 先验，区分输入候选与 Planner 新诊断。Clue 使用后处理后 parsed_plan，展示形态定义、规划依据、支持/反对、鉴别对、观察要求及源请求/规划链接。

分流依据 selected_action_traces 的 assessment_type/assessment_route，而非关键词推测。局部支路显示 FOCAL_PRESENCE→roi_retrieval_vlm，组成支路显示 COMPOSITIONAL_RATIO→conch_zero_shot_all_patches；用户所称partial不作为伪造分支名，与coverage.partial状态区别展示。共58条clue，44条局部、14条组成；实际44次局部选图记录逐clue展示，包含跨clue同图复用，不声称44次独立新生成。每条展示原检索描述、计划/实际倍率、候选数、requested/actual数量、shortfall、排名、cosine、bbox、真实图片、VLM描述与复用/执行状态，并可展开完整排名/排除记录。组成支路显示真实测量状态、coverage、计数与比例及完整逐patch测量JSON，不把其patch数混同于VLM观察数。没有执行trace的条目明确标注，不补造检索或测量。

静态无JS与交互版本同步提供链路内容。重新加载白名单HTTP服务以纳入新源文件链接，未启动GPU服务或模型。浏览器复验10例/14张唯一描述加44次检索图片展示，共58个图片元素解码通过，289个页面文件链接存在；搜索、11/7切换、筛选及390px布局继续通过。实际5501服务验证10个Top3区块、58条clue详情、44次检索图，全部HTTP链接返回200，无JS模式仍有58条详情，无页面JS错误。清单html_manifest.json包含逐例pipeline_stats，专项核查为html_pipeline_validation.json；预测/评分/封存不变。

### 2026-12-13 HTML 追加 VLM—提取—Stage5—融合准入链路

逐clue追加text_flow_view，从保存的Stage5 assessment对象内patch.description与classification读取VLM raw_text/formal_text和LLM原始输出/片段。LLM“清理后描述”按真实存储的逐片段文本、类别、evidence_origin与reason展示，不伪造一份未生成的单段改写。实际送往目标Chief与否按其input.json的patch_id/fragment_id核对；跨clue复用按任务重复展示，不增加实际生成次数。

Stage5原始assessment解释、consumption目标/patch立场和eligible标志与最终stage5_probability_fusion/input.json按assessment_id+target_id+patch_id精确关联。页面明确区分Stage5可消费、实际进入融合与病理事实/概率因果贡献。显式片段引用仅统计最终实际输入中的引用ID，不对未引用片段宣称无效。记录不足时明确未保存/无法核对，不做关键词归因。组成支路没有VLM文本清理时明确说明，并只按保存的clue_id或source_clue_ids关联最终数值证据。

从实际最终输入独立清点：44条目标/patch记录均为not_observed，support/conflict均0；另外共8个数值证据对象。not_observed不能当作全片阴性，也不能将“可消费”直接描述成支持诊断。清点文件为新v2目录html_fusion_input_inventory.json。页面保留原MIL、真实标签、AgentFlow概率/百分点变化和11/7口径切换，新增信息不修改评分或预测。

最终浏览器核验：10例、58个链路区块，其中44份逐任务VLM原文、44份LLM提取区块、44份Stage5判定；58个图片元素（含重复展示）解码、445个页面链接存在，11/7切换/搜索/筛选/390px布局均通过。实际5501服务专项检查所有HTTP源链接200、无JS静态链路存在、无页面JS错误，结果html_text_flow_validation.json。仅重启CPU结果预览服务更新白名单，不启动GPU、不调用模型；实际记录入口仍为http://localhost:5501/comparison.html。

### 2026-12-13 规划/执行倍率不一致的只读核查

用户追问倍率差异后核查v2实际trace：候选池十例均仅含5x。58条clue中24条10→5、18条20→5、16条5→5；44条FOCAL中42条降级，仅2条原计划5x不变，14条组成均5x。cropper按roi.scale请求裁图，描述记录也保存5x，因此不是只改了界面标签。

根因是research单图候选路径直接使用已有five_x_patch_manifest，未生成原多尺度候选；service.select_plan按当前候选集合{5}调用最近倍率适配。该代码把“候选未准备10/20x”当成“可用倍率不足”，并未验证WSI物理上是否确实不能提供10/20x。前两例保存的基础倍率均40x，原预处理还使用过20x源tile，不能解释成原片只有5x。这是回退范围过宽的实现局限，用户原要求的“物理无精确倍率才fallback”没有被精确限定。

后续修正应保持单图流程，但从原WSI按所需倍率生成真实ROI、将实际观察能力告知Planner，再仅对实际不可获得的倍率进行带原因的回退；不可把5x图像简单放大并声称20x。此次只读核查与记录，不改封存、代码策略或重新调用模型；不能据本轮数据量化倍率降级对准确率的因果影响。

### 2026-12-13 图片访问修复与重要输入质检发现

用户再次反馈图片无法打开。预览服务active、原图片文件存在；将显示/原图打开路径改为自包含data URI与原生details页内展开，不再依赖远程IDE访问本地相对图片路径或允许新标签页。保留下载入口；MIL/真值/概率与58条clue、文本证据链不变。生成器同步支持静态无JS与交互重绘路径，网页仍由127.0.0.1:5501提供，无GPU操作。

独立PIL像素复核发现本轮14张唯一VLM输入全部256×256，三个RGB通道极值均(255,255)，即纯白。此前“58个图像元素能解码”只能证明加载，不证明存在组织内容；VLM描述中白色背景与该输入相符。不可用其他组织图替换原推理输入后继续声称原模型看过这些组织。页面新增醒目质检说明，并从旧审计的“原始全片缩略图”位置按case ID读取/复制10张真实参考缩略图，均非恒定像素，独立标注未作为本轮VLM输入。它们属于viewer_assets展示资产，不修改原crop、预测、封存或评分。

原14张纯白输入清点为html_original_image_inventory.json；10张参考缩略图为html_reference_image_inventory.json。10/10融合成功与既有准确率数字仍是已保存结果的工程/事后统计，不能解释为VLM有效病理视觉能力评测；裁图/读取链路的进一步根因排查及修复后重跑尚未进行。本轮只修展示与如实标注输入质量，不启动模型或重跑。

浏览器验证HTTP有JS、HTTP禁JS、直接file打开三种模式均能显示并点击展开图片；每种68个原生查看器、136个预览/展开图像元素解码通过，11/7模式切换后查看器仍有效，无JS错误。其中包含14张原始输入在不同clue中的重复展示以及10张WSI参考图，不冒充136个独立观察。结果html_image_fix_validation.json；更新comparison_report与事后真值报告，保留原数字并追加质检边界。

### 2026-12-13 组成测量全部 tubular：输入白图与 iSyntax 坐标缺陷核查

只读核查本轮14份conch_ratio输出：848次逐patch记录（含跨clue复用），455个不同slide/patch身份，其image_sha256均为13c0915d…e8；实际图像为256×256、每像素RGB(255,255,255)的纯白图，不能作为组织组成测量。每行p_serrated均2.239485264215064e-9。另核查VLM的14条不同图像路径，14/14均纯白，内容哈希也只有1种。此前网页的14条唯一描述/14条图片路径不能解释成14种不同的组织图像内容。

分类路径不是显示层把结果映射成tubular：p_serrated低于0.85先进入conventional，再由s_tubular>s_villous二选一得到tubular。分类器没有背景/不可评估出口，白图也被强制分型，因此“100% tubular”仅为这些强制分类标签的计数比例，不是组织100%管状或诊断置信度100%。原始s_tubular/s_villous未随逐patch输出保存，本次不伪造其分数差，也未重新调用CONCH推理。

已定位读取适配错误：WSIReader遵循level0坐标输入，而安装的ISyntax.read_region文档/源码明确要求x/y为目标level坐标；_ISyntaxAdapter.read_region直接把level0 x/y传给它，没有按downsample转换。实际首例探针：level=3、downsample=8，level0位置(65536,16384)被直接送入仅22656×11776的level3，返回纯白；正确level位置为(8192,2048)。同一ROI只读对照中，旧读法RGB全255，转换后RGB196–245、不再纯白；这只证明坐标读法差异，不宣称该位置已经是有效病理组织。探针与图片为新目录input_image_audit/coordinate_probe.json、old_coordinate_read.png、level_coordinate_read.png，整体审计为image_content_audit.json。

这是一项读取实现缺陷；此前单图验收仅检查可读性和尺寸，未识别纯白输入，属于验收遗漏。原“10/10融合、零回退、数学合法”作为工程事实仍成立，但不能称为有效病理取证/组成测量成功；原真实标签比较仅记录这批输出的得分，不能支持对有效图像条件下方法优劣的结论。应先修复iSyntax level坐标适配，检查并重建受同一读取器影响的ROI/预处理，再重测；不应仅调分类阈值或prompt掩盖输入问题。本次仅诊断与留痕，不修改原预测/测量，不重启GPU、不调用模型，不对原始外部MIL/UNI特征质量作无证据推断。


### 2026-12-13 白图产生与放行链路补充核查

继续只读追踪，首例旧five_x_patch_manifest有48条记录，均无image_path/patch_path，属于坐标清单，不是已验收的实体组织图。因此新运行仍需按level0_bbox调用WSI裁图；清单/旧Mucosa状态complete不能证明本次实际裁图包含组织。首例示例原清单mucosa_coverage=0.1484375，但_single_image_candidates未保留该字段，设置spatial_coverage=1、roi_qc_status=pass；build_conch_patch_rows取不到metadata.mucosa_coverage时回退到spatial_coverage，输出的1.0不是图像实测覆盖率。该默认值丢失了原始覆盖信息。

白图产生：crop_level0_bbox正确按目标倍率计算level/尺寸，却经_ISyntaxAdapter把level0位置未经转换送入要求目标level坐标的native API；越界读取仍可返回尺寸正确、像素纯白的合法图像而非异常。前节首例实读探针对照已确认该缺陷。白图放行：research+独立单图分支的_augment_image_qc只解码并检查尺寸大于零，随即写roi_qc_status=pass；single_image_geometry_and_tissue_gate_bypassed警告虽有记录，但没有像素背景检查。来源身份、PNG哈希和尺寸均可合法，同时内容仍为空白，故身份/数学校验无法发现此问题。

后续传播：局部检索按相似度排序且无背景拒绝出口，图片哈希去重仅排除相同内容的后续候选，不排除第一张白图，允许patch_count_shortfall继续。组成分支按slide/patch身份精确去重，不按内容哈希去重，多个不同patch身份的同一白图仍逐个计入；分类器没有背景/不可测量类别，最终强制分类。本轮14条不同VLM图像路径全部纯白，14份组成输出中455个不同slide/patch身份共享同一纯白内容，是直接审计事实。

Mucosa预处理的_read_level0_bbox及部分tile裁图同样调用WSIReader，存在受同一坐标缺陷影响的风险；尚未完成所有预处理图像逐项重读，不宣称原mask、外部MIL或UNI特征全部失效。修复顺序应为坐标适配、真实图像内容验收、核查/重建受影响预处理和ROI、再隔离重跑。纯白拒绝/不可测量属于输入数据正确性，不应通过恢复文本offset或引文细查替代。本次仅更新维护记录，未改运行代码、封存结果或启动模型。


### 2026-12-13 旧实验与research重跑的裁图回归对比

用户指出此前裁图有组织后，对比旧v1/v2冻结执行快照与当前主仓库、v3 execution中的wsi.py，四份SHA-256均b3652464a4b69067b9fc2f52cadc40fb8814b9ae77662b5578ec2571e5999507，文件逐字一致。故iSyntax适配缺陷是既存缺陷，不能称此次修改新引入的读取代码回归；v3 execution已被后续同步修改，不将其当前候选/QC代码当作旧运行快照，候选/QC差异以v2冻结execution_source_snapshot核对。

对旧v3封存图片逐像素统计：保存的5x裁图480张全部纯白、2.5x 480张全部纯白；10x 480张中478白、2非白；20x 1920张全部非白。独立描述文件patch_set引用的67个不同图像路径全部非白（65个20x、2个10x）；这里统计引用图像，不等同67次成功模型调用，也不证明每张取位完全正确。新research重跑14个描述输入路径全部5x纯白。比较清点保存于新运行input_image_audit/old_new_comparison.json。

主要新旧差异：旧ManifestROICandidateBuilder从5x清单生成2.5/5/10/20x多尺度ROI，并在maskQC之后计算image_tissue_fraction，纯白裁图无法通过图像组织阈值。新增research单图分支直接从five_x_patch_manifest构建仅5x候选，既不生成10/20x也不执行maskQC；service又将候选不足视为倍率不足，计划10/20x适配到5x，同时_augment_image_qc提前返回，仅检查解码/尺寸并直接pass。这把旧运行已经存在、此前未成为VLM输入的白色5x裁图，变成新运行主要输入。默认spatial_coverage=1还覆盖了原覆盖信息，形成表面100%覆盖。核心回归是候选尺度降级与内容检查旁路共同作用，不能归因于Stage5解释层放宽。

既存坐标缺陷解释低倍率更易越界：40x基础下20x downsample2、5x downsample8，目标level尺寸不同，直接沿用level0位置在5x更易越界。旧20x非白不证明其与声明level0位置一致；旧20x sidecar也显示pyisyntax、source_level1/downsample2，仍需在修复后核对实际空间对应。本轮不恢复脆弱文本规则、不改代码/预测、不调用模型，后续应修复坐标后恢复按真实WSI能力生成请求倍率、独立保留最小像素内容检查及真实覆盖元数据。


### 2026-12-13 按限定范围修复坐标与恢复多倍率候选

实际实现：仅修改3个源码文件。wsi.py的_ISyntaxAdapter.read_region将level0 x/y按目标level_downsamples转换后传入pyisyntax，尺寸仍使用目标level像素，不改其他后端。stage3_retrieval/candidates.py删除新增single_image参数、提前分支及_single_image_candidates，恢复与旧v2冻结快照完全一致的多倍率候选构造（每个合格源patch生成2.5/5/10x及四个20x子ROI）。mucosa.py的research路径改为调用该常规构造器，并传递slide_dimensions，不恢复maskQC；research现有图像检查提前返回保持原样，未新增白图/组织检查、解释校验或重试。Mucosa/Service上的研究模式分流标志仍用于保留现有免QC及空辅助结果行为，不再令候选变成仅5x。

逐文件同步：上述3个源码文件已同步至v3_fast/execution对应路径，字节一致；两个更新测试test_agentflow_wsi_runtime.py和tests/agentflow/runtime/test_upstream_research.py通过execution/tests既有共享路径直接生效。未覆盖目录、配置、免哈希逻辑或旧封存。

离线验证：使用.venvs/zero-shot-v1/bin/python，主仓库与execution各47 passed（WSI runtime、v2 ROI、Mucosa adapter、upstream research及Stage3测试），各3条既有Pillow mode参数弃用告警。新增坐标测试涵盖level0/1/3、非整除位置及尺寸不变；替换仅单倍率测试，验证research生成7个多倍率ROI且不调用maskQC。扩展执行test_mucosa_extractor.py共55 passed/1 failed，失败为既有test_artifact_pipeline_outputs_v1_contract_and_mask_uses_only_norm_tum掩膜断言；用旧v2 wsi.py替换加载后单独复现同一失败，未扩大修复范围。最初误用无pytest/旧Python环境的启动尝试未视为验证通过。

真实数据边界：仅CPU只读读取首例原ROI，修复后RGB极值分别(198,245)/(196,241)/(201,245)，与此前修正坐标探针一致、不再纯白；不宣称已完成有效组织验收或模型端到端重测。未启动GPU/模型，未更新旧预测或预处理产物；后续运行需要新目录重新生成裁图，旧缓存不会因代码修正自动变正确。


### 2026-12-13 修复后组成与局部VLM裁图真实数据专项验证

本轮只验证输入裁图，不执行CONCH评分、重新选图或VLM推理，不新增运行检查/过滤规则。结果与脚本、重新裁出的图片独立写入run/agentflow_crop_verification_20261213/，不覆盖旧结果。三个修改源码主仓库/execution字节一致。

使用前10例实际WSI、旧Mucosa五倍率清单，research候选构造均恢复2.5/5/10/20x。组成支路实际调用build_conch_patch_rows及ROIPreparer/WSIROICropperV2，遍历503个5x源patch；局部支路重裁旧描述patch_set引用的全部67个ROI，并补充每例多倍率源patch族，合计另125张非5x裁图。总计628个不同ROI：5x503、20x103、2.5x10、10x12。所有输出均256×256；倍率/物理尺寸公式、与绕开适配器后原生ISyntax接口独立换算读取的逐像素对照628/628通过，无失败。这里67个旧局部ROI重裁用于验证实际路径，不等于修复后新CONCH排名仍会选择相同ROI。

40x基础、level0 MPP0.25的本轮输入中，2.5/5/10/20x分别为level4/3/2/1、downsample16/8/4/2，对应4096/2048/1024/512的level0边长输出256像素，输出MPP4/2/1/0.5。组成固定取5x，局部候选可按规划10/20x真实读取，不是将5x图放大；10x中心视野和四个20x子视野遵循旧候选构造。

内容边界：503张5x全部非纯白，但非纯白不证明有可用组织；目视联系图仍有一些近乎背景的样本。67张历史局部ROI修复重裁均非纯白。另抽样03063dcf病例的1个10x、4个20x子ROI共5张纯白，边界均在WSI范围内；直接level0原生读取对应完整bbox也全白，故非此次层级坐标转换造成的越界读白，而是所选原始区域本身读得空白。未恢复组织过滤，未修改旧Mucosa候选。不能以本轮数学/坐标通过声称全部patch有效病理信息或新模型端到端结果通过。

明细results.json含每ROI坐标、倍率、层级、原生坐标、尺寸、MPP、像素对照和白图标记；contact_sheet.jpg用于人工查看；verification.log为逐例日志。模型调用0、GPU服务未启动、旧预测不变。


### 2026-12-13 GPU1常驻服务启动

用户授权两个常驻服务均放物理GPU1。已部署user transient units：agentflow-pathreasoner-gpu1-20261213.service（127.0.0.1:18211）和agentflow-conch-gpu1-20261213.service（127.0.0.1:18210），CUDA_VISIBLE_DEVICES均为1，服务内cuda:0即物理GPU1。沿用旧Qwen2.5-VL-7B+PathReasoner LoRA及CONCH权重/配置，工作目录仍v3_fast/execution，AGENTFLOW_FAST_RUN指向旧冻结身份配置以保留免哈希语义，输出根允许项目run目录；CPUQuota200%、Nice10、数值库2线程。不是开机自启配置，亦未启动协调器或病例实验。

首次启动遗漏AGENTFLOW_FAST_RUN，在加载前报KeyError退出，补齐后重新部署成功。最终两个health均ready、model_load_count=1；PathReasoner completed_requests=0，本轮只验证服务加载与health，未执行模型生成/分类烟测。真实状态、PID、GPU显存和服务环境保存run/agentflow_gpu_services_20261213_gpu1/health.json。未改代码、旧实验结果或其他GPU任务；后续调用继续使用原18210/18211端口。


### 2026-12-13 修复后同十例隔离重跑启动

用户要求重跑同10例，采用原test prefix10、research、修复坐标和恢复多倍率后的v3 execution，以及GPU1现有PathReasoner/CONCH服务。输出新目录run/agentflow_real_first10_research_20261213_cropfix_gpu1_v2/；user unit agentflow-real-first10-cropfix-gpu1-20261213-v2.service，CPUQuota200%/Nice10/线程2。外层仍execution/scripts/run_agentflow_fast.py显式--limit 10 --validation-mode research。复用原fold0 MIL先验与旧Mucosa候选清单，不重新生成Mucosa，旧候选可能含背景的限制保留；ROI裁图、状态、模型输出、attempt与文本账本均独立，不继承失败状态或费用，不覆盖旧封存。沿用单轮5 USD保守停止上限及原DeepSeek文本范围；新病例输出不读取真值。

启动时发现此前候选构造参数删除不完整：runtime/factory.py仍向ManifestROICandidateBuilder传single_image，首次cropfix_gpu1目录病例在装配阶段TypeError后快速MIL回退，立即停止并保留，不计作本次有效实验。已在主仓库移除该参数，并对execution factory同一调用做局部同步，保留其既有免哈希改写。未增加检查/过滤或恢复图像QC。主仓库与execution使用实际冻结配置均成功build_runtime(research)。专项independent_runtime/upstream_research测试21 passed；另扩展v2_runtime合计27 passed/1 failed，失败是虚拟fixture的同patch不同图像L1绑定，未为此放宽身份边界或扩大修复范围，不称全套测试通过。

新v2目录干净启动，首例controller_attempt=running、model_identity及独立ledger已落盘，unit active。此时尚未完成十例，不预报0回退或准确率。launch.sh在本轮进程结束后执行report_agentflow_real_smoke.py生成逐例概率/耗时/告警汇总，服务继续由systemd管理，无需维持聊天。两个模型常驻服务不随本轮结束自动关闭。启动资产为execution_freeze.json、rerun_scope.json、batch_authorization.json和validation_policy.json；旧历史freeze/预测不改。


### 2026-12-13 修复后十例重跑完成核查

用户查询进度时核实cropfix_gpu1_v2本轮已10/10封存，process_status=completed_requested_limit，协调unit正常结束inactive/MainPID0。9例stage5_score_fusion_v2，01976267病例1例MIL回退（无可融合形态证据），无unavailable/partial_failure。自动汇总real_smoke_comparison.json显示十例概率均合法；151次新增VLM、208次API尝试，已记费用0.4718424 USD。实际从启动到最后病例完成约200.4分钟，不能把查询时距启动的时间算为实验用时。未读取真值评分，本轮不是准确率结论。GPU1两个常驻服务仍ready，按用户常驻要求保留，显存占用19787 MiB/空闲4472 MiB；没有因实验结束自动释放。


### 2026-12-13 按用户要求关闭GPU1常驻服务

十例完成后用户明确要求关闭常驻服务，已仅停止agentflow-pathreasoner-gpu1-20261213.service及agentflow-conch-gpu1-20261213.service，均inactive/MainPID0，18210/18211端口已无监听。GPU1占用19787→12 MiB，释放19775 MiB，空闲24247 MiB。未关闭其他GPU任务、未改实验结果或预测。此前常驻ready状态为历史过程记录，当前已停止。


### 2026-12-13 原5501展示入口切换为修复后十例结果

用户要求用本次结果覆盖原http://localhost:5501/comparison.html#case-9展示，已将既有CPU viewer service通过运行时drop-in切换到run/agentflow_real_first10_research_20261213_cropfix_gpu1_v2，原URL与case锚点保持不变。旧20261211目录的原预测、封存和页面均保留，不用新数据篡改历史原始记录。GPU服务保持停止。

主renderer修复此前写死的白图警示、10/10融合/0回退及静态准确率，改由当前summary和评分数据渲染；无融合input.json的MIL病例明确说明未发起融合请求。最新页面保留MIL/真值/11与7类概率、Top3/clue分流、真实裁图与倍率、VLM原文、LLM分类片段及Stage5到实际融合输入关联。共59条clue、49条局部、10条组成支路，219次局部选图展示；新增VLM调用151不是所有页面图像元素的数量。

事后评分按严格case ID复用此前官方标签审计中的真实标签，对当前已封存预测重新计算，未改模型输出或重新调用模型。11类AgentFlow40%/MIL60%，7类AgentFlow50%/MIL60%；9例融合/1例MIL。truth_comparison_20261212目录名为旧viewer兼容接口，内evaluation_date与execution_version均为本轮2026-12-13。原输入内容审计重新计算为151条不同描述图片路径、其中3张纯白，页面不再沿用旧14/14全白的结论；非白不保证有有效组织。

浏览器实测原5501地址10例与case9锚点正确、11/7切换、搜索、390px视口通过，760个图片元素（含跨clue及预览/展开重复）全部解码、无JS错误。470个源资产文件存在，HTTP summary核对本轮9/1统计。验证为新目录html_latest_validation.json，详细评分/汇总与页面均位于新目录，旧记录不变。页面当前约152MiB，保留图片内嵌以支持原生展开与本地打开，加载成本明显高于纯文字页，不宣称已做页面体积优化。


### 2026-12-13 第四例检索空白反馈的只读核查

当前第四例为01a77a8a-6021-42b8-aee5-bb797c946a0a。直接读取cropfix_gpu1_v2全部描述patch_set引用图像：20次引用、19条不同路径，9张20x/10张10x，纯白0；复用原overview像素启发式作诊断统计（不接入运行逻辑），图片组织像素比例98.36%–99.998%，联系图目视可见组织。这只能否定本轮该组输入全白，不能证明mask/组织识别全面正确。旧20261211轮次同病例图像路径均纯白，当前5501的评分JSON执行版本已指向cropfix_gpu1_v2；如果浏览器仍显示全白，和当前磁盘/服务输入不一致，需区分旧标签页或缓存，不能直接归因mask。

对应旧mask在这些ROI中valid_mask均1，mucosa_candidate_mask覆盖0–1，mucosa_score约0.107–0.784。valid_mask由有分类记录tile栅格化生成，是计算覆盖区域，不是独立精确组织分割真值；旧预处理仍复用且存在先前坐标缺陷影响的风险。本次没有因此恢复mask过滤或重新运行模型。核查JSON与19张联系图保存新目录case4_mask_audit/audit.json和selected_patches.jpg，不改原始病例/预测、GPU仍停止。


### 2026-12-13 第三例空白检索的mask根因实证

用户更正病例为第三例01976267。最新轮次描述patch_set共30次图像引用、11条不同路径（10/20x），目视均为白/灰白背景，其中1张严格RGB全255，不能把另外10张“非纯白”解释为有效组织。最终研究预测SSL、mil_only_fallback，实际无可融合形态信息。此前仅核验坐标与非白的边界在此例明确体现。

主要问题为复用了旧坐标错误污染的Mucosa分类地图，并非修复后裁图再次读错。真实探针取旧tile r00078_c00114，声明level0 bbox[58368,39936,58880,40448]；旧20x level1/downsample2把(58368,39936)当目标level坐标，实际读level0约(116736,79872)，可见组织。旧记录NORM概率0.720045、mucosa_score0.780695、mucosa_mask_coverage1。修复后同声明位置以native(29184,19968)读取，与直接level0原图核对均为灰白背景。旧预测被栅格化回声明bbox，因此mask在无组织位置仍给出黏膜；本轮只重新裁图，沿用了12月10日这份旧Mucosa/maps.npz及6个5x候选，未重做其源tile/分类/map。

tissue侧也存在放行背景问题，但不能和Mucosa错位混为一谈。原overview从(0,0)读取，不受非零起点未换算的同一偏移影响；颜色规则(mean<247且chroma>8或mean<225)会将扫描灰背景/细微伪影计作组织。本探针旧tissue_coverage为0.45703125，使用修复读取器按原32倍overview复算为0.45703125，均超过原0.05门槛。它属于宽松颜色筛选，不是组织分割真值。maps中的valid_mask仅表示有分类tile覆盖，不能当独立有效组织mask。另一个被选20x子ROI的valid_mask和mucosa mask均0，research分支仍放行，是已明确保留的免QC行为。

联系图与旧错误读法/正确读法/level0对照分别为新目录case3_mask_audit/selected_patches.jpg与coordinate_comparison.jpg，探针coordinate_mask_probe.json、逐ROI审计audit.json。legacy颜色阈值给灰背景高比例的字段明确标为heuristic，不称实际组织比例。本次只读诊断，不新增过滤、重跑模型、改mask或封存，GPU保持关闭。若后续修复，应重新生成受影响的20x分类输入和Mucosa地图/候选，而非继续复用旧mask；这一步尚未实施。


### 2026-12-13 第三例按修复读取器重建Mucosa完成

用户授权第三例01976267重新生成20x分类输入、Mucosa地图和候选，已在run/agentflow_case3_mucosa_rebuild_20261213完成，约292.3秒，错误0。使用主仓库修复后的WSIReader和原UNI+PathPrism权重，原20x256px/stride256、overview及mask downsample32、tissue门槛0.05、mucosa门槛0.30、batch16，不改阈值或增加过滤。原5782个20x输入全部重新裁图并真实分类，PNG及坐标/provenance清单分别保留inputs_20x/、inputs_20x.jsonl；mucosa/保存新map、tile_index与five_x_patch_manifest。运行资产rebuild.py仅调用原实现并保留临时裁图，不修改生产提取器。临时跨文件系统保留区已迁回独立输出的实体目录并清理。

结果：valid_tiles仍5782，黏膜保留tiles25→1574，5x候选6→149；research多倍率构造共1043个ROI，倍率2.5/5/10/20均存在。149个5x候选重新裁出256×256图片，纯白0，但不据此宣称全部有诊断价值。此前探针r00078_c00114的mucosa_score0.780695→0.036328，mask coverage1→0，hard_context由normal_epi_context变background_or_artifact，支持旧分类地图污染已在此位置消除。

verify_rebuild.py与verification.json记录身份、源20x倍率/尺寸、保留输入数、多倍率构造和实际候选裁图；candidate_5x_contact_sheet.jpg、mask_comparison.jpg为只读核查图。availability.json提供新产物引用，尚未替换任何已封存实验availability，未重跑诊断或更新概率/网页评分。只针对本第三例，其他九例旧Mucosa未重建。

资源：GPU1/2/4当时已有其他高负载，临时UNI+PathPrism使用物理GPU0空闲显存，后台unit agentflow-case3-mucosa-rebuild-20261213完成后关闭其专属分类子服务，18310端口不再监听；不重启PathReasoner或CONCH，其他任务保留。无DeepSeek或其他外部API、无真值读取。新产物为当前重建结果，旧12月10日预处理与十例预测全部保留。


### 2026-12-13 当前tissue/mucosa链路语义汇总

核查现行生产入口而非JuniorAgent.run整套流程：AgentFlow MucosaExtractor仅复用junior.generate_anatomical_mask做后处理。原始tissue_mask由32倍WSI overview颜色规则(mean<247)&((chroma>8)|(mean<225))生成，20x256/stride256源tile的overview覆盖>=0.05才分类；这是颜色启发式，不是UNI分割。UNI+PathPrism对tile做9类分类，P(NORM)+P(TUM)生成黏膜分数，按level0 bbox映射32倍网格并对重叠计数求均值。valid_mask=count>0，代表分类数据覆盖，与原始tissue_mask不同。后续mask_qc读取valid_mask作为tissue比例，是现有语义混用，不能描述为独立组织分割。

mucosa得分阈值0.30产生binary，约束在valid_mask，做椭圆核单次膨胀、闭运算和小连通域去除，若最终空但binary非空则回退binary并记postprocess_fallback_used。5x256网格（40x原片上2048level0边长）只要与最终黏膜mask有正交集便写清单，保留coverage/组件/来源物理参数。后处理可令局部低于0.30的tile也落入mask，不把局部模型分数等同最终二值mask。

当前research独立图观察路径仍使用该清单作为ROI来源，恢复2.5/5/10/20x派生，但构造器min_mucosa_coverage=0，跳过后续maskQC；图片解码/正尺寸后pass，未重新加入组织比例闸门。因此research绕过后续QC不等于完全绕过上游Mucosa候选筛选。strict/常规路径另保留source coverage0.30、maskQC和按倍率图像组织阈值，和本轮实际research路径区分。以上仅只读核查与文档澄清，无代码/参数变更或新过滤规则。


### 2026-12-13 research恢复两级仅黏膜30%准入

用户明确要求research重新启用源patch和逐ROI两层QC，唯一通过条件mucosa_fraction>=0.30，不增加其他校验/阈值。实际实现位于stage3_retrieval/mucosa.py、service.py：research源5x清单按mucosa_coverage>=0.30保留（不随外部旧覆盖参数改变），恢复原多倍率派生；每个ROI用自身level0 bbox与mucosa_candidate_mask按面积精确相交，分母为完整ROI面积，mask范围外面积不计黏膜；所有倍率2.5/5/10/20同一30%条件，无上下文豁免。研究QC不计算/使用valid_mask tissue和background阈值，报告对应字段None，政策mucosa_fraction_0.30_v1；原严格路径保持旧行为。

service显式透传validation_mode到候选池构造器，包含重建builder场景。research图片准备只保留原解码/正尺寸要求，保留mask QC pass/fail，删除先前一律改pass的覆盖行为，不恢复像素组织比例检查。失败ROI仍保存在候选与excluded审计中，由既有focal ranking及build_conch_patch_rows按roi_qc_status排除；无mask分数的候选不会经图片准备被伪造为pass。report保留局部覆盖值、失败原因、policy与mask引用，已有pool/ROI输出继续承载这些审计。

同步：mucosa.py逐文件复制到v3_fast/execution；service.py只替换build_mucosa_candidate_pool与_augment_image_qc两个方法，AST核对execution其余方法完全未变，保留免哈希等既有定制。tests/agentflow/runtime/test_upstream_research.py经既有共享tests路径生效。没有整目录覆盖，也没有启动模型、改旧mask/预测或对历史结果追溯重算。

离线验证：主仓库与execution各54 passed，范围Mucosa adapter、v2 ROI、Stage3、upstream research及independent runtime。覆盖等于30%通过/低于失败、各角色同阈值、mask部分越界用完整ROI分母、valid_mask全0但黏膜达标仍通过、源patch不合格不派生、同一父patch下子ROI独立通过/失败、组成输入排除失败ROI，以及白图像素不另加门槛且准备过程不覆盖失败状态。真实新第三例mask仅离线重建候选、不调用模型：149源patch筛掉54，95源patch保留，共665派生ROI；2.5x通过91失败4，5x通过95，10x通过79失败16，20x通过321失败59。明细run/agentflow_case3_mucosa_rebuild_20261213/research_mucosa_qc_030.json。此为新QC策略的离线输入验证，尚未进行新QC诊断实验；历史十例与旧页面表现不代表本政策结果。

2026-12-13 PathAgent退出原因只读核查：pathagent-nohash-v11.service于17:53:08 CST以status1/exit-code退出，runner68416不在。直接证据为console/journal的OSError Errno28 No space left on device：bb667806病例先在PNG保存时失败，捕获为PipelineError并写入invalid记录与.commit.json；随后records_metrics写predictions.jsonl.tmp再次空间不足，异常在病例try/except外导致服务退出。metrics.json已更新为681/811（valid594/invalid87，剩余130），manifest仍680/running为滞后状态。核查时/data1为15T、99%使用、可用209G，inode仅5%，不能把当前余量当作故障时余量，也不能将该退出归因为GPU OOM。原始失败记录、部分PNG和tmp均保留；本轮未删除文件、修改运行代码或重启实验。


### 2026-12-14 按用户要求在GPU4启动常驻服务

已启动agentflow-pathreasoner-gpu4-20261214.service（127.0.0.1:18211）及agentflow-conch-gpu4-20261214.service（127.0.0.1:18210），两个user transient unit均active、health ready、model_load_count1，显式CUDA_VISIBLE_DEVICES4，内部cuda:0对应物理GPU4。使用原Qwen2.5-VL-7B+PathReasoner LoRA与CONCH，工作目录仍v3_fast/execution、AGENTFLOW_FAST_RUN沿用旧冻结身份来源以保留免哈希配置；CPUQuota200%、Nice10、线程2。先加载PathReasoner通过初始空闲显存检查再启动CONCH，未变更权重、prompt或推理参数。

状态/模型身份/PID/显存记录run/agentflow_gpu_services_20261214_gpu4/health.json。仅加载与health核验，无新生成/分类请求、无病例诊断启动，没有改动其他GPU任务。此为后台常驻，不是开机自启配置。先前第三例新mask重跑请求尚未执行；本次授权是GPU4服务启动，不自动解释为诊断已重跑。

### 2026-12-14 PathAgent存储迁移请求（容量阻塞，尚未移动）

用户指定将pathagent_fixed_test_fold0_v1全部实验资产迁至/mnt/zhengke_usb2/yuexin_data/result/Baseline，并将新任务默认输出改至该位置。目的目录保留原目录名：Baseline/pathagent_fixed_test_fold0_v1。已确认无活跃PathAgent runner；源目录126567个普通文件、约898.27GB（836.6GiB），目标盘仅可用243.95GB（227.2GiB），至少缺约609.4GiB；含20GiB预留需要再释放约629.4GiB。没有开始大文件复制、删除或改写旧结果，源目录仍完整保留。

新增storage.py统一默认目录，run_pathagent_nohash.py的默认BASE/plan与未指定--output的新目录使用外部目标；PATHAGENT_OUTPUT_ROOT可覆盖默认根，显式旧--output/--plan仍兼容。迁移完成前，新默认计划文件尚不在目标位置；新任务仍需原有parents/engineering_inputs准备流程，不因默认路径改变自动启动实验。未修改旧配置/病例/源码快照内嵌路径。

新增scripts/migrate_pathagent_storage.py：默认仅盘点，--execute先锁定所有run.lock并要求足够容量，再rsync完整复制（无额外内容哈希），核对相对文件名/类型/大小/mtime/软链接目标及复制期间源未变化；一致后保留原目录为到新目录的兼容软链接，退休旧数据以释放/data1。源/目标重叠、容量不足、元数据不匹配均拒绝，错误时保留原数据；不把无哈希元数据校验称为字节完整性验证。当前只做过实盘只读盘点与临时目录测试，没有执行实盘迁移，仍需目标盘提供足够空间。


### 2026-12-14 当前代码与全新Mucosa预处理十例重跑启动

用户在GPU4常驻服务启动后明确要求按当前代码重跑同十例。新目录run/agentflow_first10_research_mucosa030_gpu4_20261214_v1，专属user unit agentflow-first10-mucosa030-gpu4-20261214-v1.service已active，首例00b3d121进入20x重新裁图。workflow.py负责先完成十例真实预处理，再调用execution/scripts/run_agentflow_fast.py --limit10 --validation-mode research；不续写旧attempt或继承旧状态。此时未完成病例诊断，不预报融合率/准确率。

本轮明确不复用旧坐标缺陷期间生成的Mucosa：十例均从原始WSI重新生成20x256/stride256输入、UNI+PathPrism分类、32倍mask、5x候选，保留新20x PNG及输入provenance清单。临时预处理服务也位于物理GPU4（18310），与两个已加载但此阶段无诊断请求的常驻模型共享显存；batch16，完成预处理后先关闭临时UNI/PathPrism，再进入诊断。scratch与输入保留区都在本轮/data1目录，同盘硬链接避免重复存储及跨盘保留问题。原始tissue覆盖0.05与mucosa得分0.30未变，Stage3源patch与逐ROI唯一QC仍mucosa_fraction>=0.30，不增加其他阈值。此前“选一份连续组织区域”仅为讨论，未实现亦未偷偷用于本轮。

Stage1沿用原fold0真实MIL先验，前10身份与顺序不变，不执行后801例、不读真值；新20x分类及Stage2–5为真实重跑。API文本模型/范围及单轮5 USD保守停止上限沿用，费用另起账本。研究两级QC报告及excluded明细逐病例保存mucosa_preparation/cases/<case>/roi_mucosa_qc.json，availability引用本轮新mask。旧十例、第三例独立重建与当前5501页面均未覆盖。

启动前主仓库相关回归54 passed；wsi/candidates/mucosa主仓库与execution字节一致，service两个本次关键QC方法AST一致，保留execution其余免哈希配置。状态文件workflow_status.json区分预处理、诊断及完成阶段；诊断阶段产生原progress.json。诊断退出后自动调用既有report_agentflow_real_smoke.py生成汇总，不随意改写网页或停两个用户要求的常驻服务。GPU4当时空闲约5GiB供临时预处理，其他四卡已被其他任务占用，未干预。上述为启动与参数核查，尚非新一轮真实模型完成验收。

2026-12-14 按用户授权筛选非test病例证据PNG：以固定test.csv的811个ID与wsi_manifest的dataset_id+slide_id逐项/顺序核对，盘点本目录run_*/evidence下679个独立病例身份、52792个PNG（约829.92GiB）；所有身份均在test集，无歧义，符合删除条件的PNG为0，实际删除0。中断未提交attempt对应病例也属于test，未因未提交而删除。此次范围不含development/engineering图像，尤其保留当前依赖的v6固定工程图块；未跨目录删除pathagent_11class_single_v2等其他实验。审计清单位于recovery_audit_20261214/non_test_png_inventory.json，不计算内容hash。


### 2026-12-14 已有UNI特征复用的只读检查

用户询问/mnt/zhengke_usb2/yuexin_data/adenoma_feature/UNI是否能代替当前Mucosa预处理UNI编码。目录有hp/adenoma_hp_features_uni_20x真实h5_files，抽查第三例01976267：features1417×1024、coords1417×2，特征有限；但文件/数据集attrs均空，缺权重、resize/normalize、patch物理尺寸和提取坐标约定证明。当前PathPrism输入是UNI ViT-L/16 224输出的原始1024维，图像256裁图经bicubic224与ImageNet mean/std预处理，然后固定PCA与线性分类器；未证实已有特征与之数值兼容，不因同叫UNI即直接认定等价。

第三例已有1417个位置与本轮原20x5782个位置仅230个左上角精确相同，位置相同本身亦不能证明FOV/内容相同。可考虑两种后续实现：验证兼容后在已有coords上直接运行PCA+PrismNet并重建mask（会改变采样网格），或仅严格匹配来源/FOV/预处理的既有特征，缺失位置重算；不能将10x DSMIL先验所用特征当20x输入直接替换。joint_hp_yx部分.h5实际是文本路径索引，指向本机不存在的/data15路径，不能直接作为HDF5打开，应明确解析到真实物理文件。检查记录run/agentflow_case3_mucosa_rebuild_20261213/existing_uni_feature_inspection.json。

本次未改正在运行的十例重建/诊断流程，未停止服务、替换特征或重新调用模型。现有图像HTTP分类接口仍不支持直接传入特征，需要后续实现独立特征入口才能省略20x PNG与UNI编码。


### 2026-12-14 已有20x UNI特征的CPU抽样数值复核

用户说明原提取脚本不在当前项目，因此未伪造其路径或认为仓库服务即原提取脚本。改用真实cached H5/WSI与当前UNI权重CPU重算。运行资产与结果位于run/agentflow_uni_feature_compatibility_20261214：compare.py对第三例3个patch比较512/448/1024 level0视野、双线性/双三次resize和旧两倍偏移；check_more.py另做原生像素邻域及十例各1个patch；check_rounding.py逐例用round坐标复核。均CPU、线程2/nice10，无GPU编码/外部API，未改正在运行的十例流程。

明确结果：40x原片上level0坐标、512×512物理视野→20x256×256→BILINEAR224×224→ImageNet mean(.485,.456,.406)/std(.229,.224,.225)→当前UNI ViT-L/16权重原始1024维输出，并采用目标level位置round(level0/2)，十例各1样本与缓存最低cosine=0.9999998808、最高relative L2=3.4052886e-05。数值高度支持权重/归一化兼容，但原checkpoint路径/摘要未取到，不能宣称旧权重文件字节身份已核实，也不将十个样本当全量验证。

当前AgentFlow服务明确BICUBIC resize，当前修复iSyntax适配器floor(level0/downsample)；与缓存可重现设置有两处差异。第三例index708需native x+1（约2 level0像素）才能在双线性设置下重现，符合round与floor差异；并非旧Mucosa那种level0位置直接当目标level而产生整倍错位。外部原实现的实际round调用仍需脚本/日志证明，数值实验只说明这组规则可复现样本。20x缓存可考虑复用，但不能直接声称严格等价于当前重算；同时既有与当前网格不同仍需明确。总结summary.json，未修改任何生产代码、缓存特征或当前实验配置。


### 2026-12-14 Mucosa预处理默认切换为外部20x UNI特征（仅代码）

用户明确授权只改代码、不重跑实验、不新增校验。MucosaExtractorConfig及CLI默认uni_features，新增uni_feature_root（默认原外部UNI目录）/prismnet_path输入位置参数；H5按WSI病例stem与hp/.isyntax、yx其他类型路由至对应原生20x h5_files，读取features/coords，直接按固定类顺序ADI/BACK/DEB/LYM/MUC/MUS/NORM/STR/TUM执行(features-pca_mu)@pca_W及原线性权重/softmax。只加载PathPrism checkpoint于CPU，不加载UNI、timm/图像transform或图片HTTP服务，不新增形状/权重摘要/相似度/坐标质量校验，不加入新阈值或重试；缺文件按原生读取异常退出，无裁图fallback。既有概率合法性及病例/物理来源合同保留。

新输入按外部coords原样构造20x256视野的level0 bbox，并保留feature文件与行号来源；WSIReader仅取尺寸/MPP/基础倍率。新分支不执行颜色tissue初筛，tissue_coverage和min_tissue_coverage记None，采样stride未知记None，不伪造为原256规则网格；manifest标记encoder_executed/patch_images_generated/tissue_prefilter_applied为false。为避免调用调试overlay间接读图，新分支不生成PNG可视化，仍输出maps.npz、tile_index、five_x清单。原mucosa概率0.30、形态学处理及research源patch/逐ROI覆盖0.30不变。缓存已有resize/round取整与当前旧图像路径不同，数据网格也不同，属于明确输入路由变更，不称与旧像素重算逐位等价。

prepare_agentflow_mucosa新建计划显式uni_features，仅记录需要的PrismNet权重；新计划不要求图片HTTP服务、不复用旧raw预处理库存。已有raw计划仍显式raw_wsi，原HTTP检查保留；inspect_mucosa原检查只适配新route的None配置字段，未增加新检查。旧20x原图路径和artifact入口保留为显式兼容，不删除原产物。

同步：主仓库src/adenoma_agent/mucosa_extractor.py及scripts/run_mucosa_extractor.py逐文件同步execution；prepare_agentflow_mucosa.py仅同步inspect_mucosa/init/run三函数，AST证明execution其余函数未变，免哈希等定制保留。tests/test_mucosa_uni_features.py新增三项离线小型H5/伪分类器测试，既有raw测试显式选raw。主仓库及execution各65 passed、1 deselected、9 warnings；被排除的是此前已用旧代码复现的artifact mask边界断言，初次全量运行仍复现同一失败，未扩大修复。新测试验证无需裁图/像素读取/PNG保存/HTTP、H5缺失不fallback、PCA/类顺序、hp/yx路由与存储坐标原样传递；未调用真实权重或外部API重跑。

没有重启任何服务、提交新诊断、改变既有workflow.py或更新结果页。正在运行的20261214十例workflow已在启动时加载旧Mucosa函数和配置类，其本轮raw裁图/PNG保留行为继续；新默认只对后续新启动进程生效。本次没有切换或续写该运行的数据。

### 2026-12-14 PathAgent裁图坐标回溯、PNG清理与按需复裁

按用户明确授权“可对应后删除patch PNG”，仅处理pathagent_fixed_test_fold0_v1/run_*/evidence中patches与zoom PNG。源WSI用无真值wsi_manifest的dataset_id+slide_id精确匹配；基础坐标为level0左上角(x,y)，4096×4096，RGB规则沿用BaselineReader+白底RGBA合成。zoom按已保存parent/coords/bbox及实际PNG尺寸转换为基础4096图内部crop_box，保留整数分块与尾格尺寸，不按名义5x/20x猜测真实倍率。全量52792张均有reader尺寸、来源WSI、网格/manifest/bbox一致的回放配方；按执行版本、backend/WSI类型、基础/zoom分13组复裁，与原PNG做np.array_equal逐像素比较，13/13通过。这是全量元数据映射+分层像素抽检，不宣称逐张像素或压缩字节验证，不计算内容hash。

scripts/audit_pathagent_crops.py、verify_pathagent_crop_pixels.py与purge_pathagent_patch_png.py生成持久recipes及批准清单，先完整核对size/mtime/inode、源WSI元数据与PNG结束标记，再原子安装批准清单、逐项unlink并记录日志。实际删除52785张、891009509969字节（829.817GiB）；7张缺IEND的截断失败PNG保留，raw case JSON/完成标记/模型回答/NPY/源WSI均未删除或改写。开发和固定工程图块保留。来源、抽检与删除凭据全部在png_retention/，源总目录约7.0GiB，/data1可用约1.1TiB。

structural_records仅对approved_recipes中明确声明、且原始WSI存在的缺失PNG放行，其余缺失资产仍拒绝；清理后真实加载681例（valid594/invalid87）通过。crop_replay.py提供原4096读图后内部裁剪并检查源元数据，replay_pathagent_patch.py可将历史逻辑路径复裁到/tmp，拒绝覆盖历史路径且写replay来源说明。删除后已实际从历史1f32e676的98304_16384位置重裁4096图成功；不把再生成文件伪装成原始PNG。

新增pipeline_virtual.py与run_pathagent_virtual.py：未来基础/zoom图像只在内存使用，保存crop_recipe与image_storage=virtual_wsi_crop，导航按需从WSI重读，缓存本病例reader并finally关闭；仍保留全部候选、PLIP、描述/生成参数/导航与评分，不缩分辨率或token。准备但未启动run_20261214_virtual_v12/resume.sh，继承全部681例，后续应使用该入口，不自动启动GPU模型。本轮常规回归91通过及后续清理/迁移/回放专项12通过；最终全套回归见后续记录。

此前迁移容量问题随清理解决，但发现新阻塞：目标/mnt/zhengke_usb2是fuseblk挂载，实测不能创建Adenoma_hp::probe.json，原实验大量文件名含::。没有执行历史文件批量迁移、改名或重写记录；迁移工具增加实际文件名探针，若不兼容在复制前拒绝。保留此前用户指定默认路径配置，但该盘不能直接用原命名布局运行，需改用兼容文件系统或明确新的归档/命名方案；不声称全部迁移已完成。

本轮最终离线回归：tests/pathagent共95 passed（3.34秒）；删除后真实复裁工具从已删除的1f32e676/98304_16384逻辑路径生成4096×4096临时图并写明再生成来源，post_delete_replay_validation.json通过。681例旧记录恢复结构检查通过；未执行GPU模型或新病例推理。迁移仍因目标文件名兼容性阻塞，未把剩余7GiB历史记录移动或改名。

### 2026-12-14 Stage 0 图片预处理收口与连续切片去重

实际实现入口为 `src/adenoma_agent/agentflow/stages/stage0_preprocessing/pipeline.py`。`prepare_case` 顺序执行真实WSI缩略图/颜色tissue mask缓存、原有Mucosa产物生成/检查、连续切片去重；原finite attempts、raw_wsi/uni_features路由、30%黏膜规则继续使用。`scripts/prepare_agentflow_mucosa.py` 仅保留兼容参数解析和委托，原帮助函数作为导入别名保留。`mucosa_extractor.py` 不搬迁；Stage0直接调用其 `_overview_and_tissue_mask`，并以文件来源/size/mtime、downsample和算法版本复用缓存。实际tissue mask不同于`maps.npz`的`valid_mask`：后者是分类网格覆盖范围，绝不用来识别独立组织。Stage1 DSMIL代码、全片特征与先验输入不变。

`serial_sections.py` 对真实tissue mask做8邻域连通域、默认最大域面积3%噪点剔除，质心x优先/y次序编号；可配置开运算默认0。有效域<=1原mask原样保留，status=single_tissue_skipped且不调用VLM。多域SoM白底黑字编号；运行prompt保存在`projects/agentflow/prompts/serial_section_dedup_v1.md`，保守要求形状/比例/内部构型高度一致才合组，完整低伪影切面优先，每组恰好一代表。严格JSON解析，非法keep编号过滤；groups必须无重复完整覆盖所有有效编号，且每组恰好一个keep，否则全保留有效域，status=vlm_fallback_keep_all。`total_islands`是噪点剔除前数量，另记valid_islands、编号映射、组、keep、reason、保留面积比例和坐标元数据。

真实overview缓存位于`<preparation>/cases/<case>/stage0/`，去重产物在所选`<mucosa_dir>/stage0/`：kept_tissue_mask.npy、serial_section_dedup.json、serial_section_qa.png（绿框保留/红虚线剔除），另保存SoM及原始VLM响应/服务审计。kept mask与颜色tissue mask同分辨率、同坐标。缓存键绑定case、mask内容、坐标、输入来源、参数、prompt和模型配置身份；降级结果同样可复用，需更改配置或移走本病例缓存才重新调用。VLM适配器复用现有常驻PathReasoner的/generate协议，使用独立系统prompt，通用用户消息仍沿用服务现有低倍观察文本，prompt中明确要求以本任务为准；不加载新模型或修改服务。

Stage3过滤统一放在`ManifestROICandidateBuilder.build`的公共出口，`mucosa.py`把其统计带入pool generation_config，因此包括Mucosa、无Mucosa的直接manifest、research空池回退入口，以及基于这些roi_candidates的CONCH focal和全patch比例分支。坐标为floor((bbox中心-level0_window原点)/mask_downsample)，越界不计入。缺失/损坏/病例不符缓存或剩余候选<10警告后回退全池；已有黏膜QC继续执行。generation_config与`retrieval/serial_section_filter.json`记录patches_before_dedup/patches_after_dedup，数量指派生ROI候选，包含多个倍率，不冒称独立5x源patch数。

配置：B版YAML roi_candidates.enable_serial_section_dedup=true、serial_section_min_candidates=10；顶层serial_section_dedup给新建preparation plan使用，默认min_area_ratio=.03、morph_open_kernel=0、overview_downsample=32，可在plan的vlm配置endpoint/model_id/adapter_path/max_new_tokens。旧plan未配置时采用默认值，旧availability不追溯重写。代码更新不自动对正在运行的十例workflow加去重或改历史结果。

同步逐文件进行：新增Stage0与serial_filter，candidates/mucosa仅替换__init__/build，service仅替换build_mucosa_candidate_pool；bootstrap/factory仅补构造参数，orchestrator仅补配置透传与统计输出，保留副本其余定制。execution的projects/configs/tests共享路径不复制整目录，不改冻结runtime。同步前文件、清单与方法AST对照保存在`run/agentflow_serial_section_validation_20261214/sync_before/`、sync_manifest.json、sync_validation.json。

离线：主仓库与execution各69 passed，覆盖五项验收、完整分区约束、非法编号/重复组/遗漏组/多代表、缓存复用与配置失效、单域含噪点原样保留、非零原点/越界/缺失缓存/小池回退、pipeline委托顺序与公共manifest入口，并回归Stage3、research两级黏膜QC、independent runtime和ROI/Mucosa适配。最初使用patho-r1环境无pytest未计通过；改用既有.venvs/zero-shot-v1，无依赖安装。真实验证另见后续追加，不以离线测试代表模型效果。

真实验证：独立目录`run/agentflow_serial_section_validation_20261214/`，从前十例缩略图中选择明显重复排列的0104d301和01976267。两例均真实读取WSI并调用GPU4常驻PathReasoner，未重启服务/加载新模型/调用DeepSeek或运行诊断。0104d301还从外部UNI特征真实CPU生成新Mucosa（10291 tiles、0 errors、41.67秒），随后通过统一prepare_case复用该独立新产物完成整条Stage0。首次子进程遇到既有nvJitLink动态库冲突，设置进程级LD_LIBRARY_PATH后成功，不安装依赖；第一次VLM调用发现server按逻辑模型路径检查（models与shared/models虽指向相同物理权重仍拒绝），修正默认逻辑路径后两例均完成真实生成，失败记录原样保留。

真实输出两例均status=vlm_fallback_keep_all：模型输出了Markdown包裹JSON，并且即使去掉包裹，groups/keep_ids也违反每组恰好一个代表，不能接受。0104d301 total_islands=7254、valid_islands=18，keep_ids为1..18全部有效域、kept_area_ratio=.9891932071；01976267 total_islands=174、valid_islands=10，keep_ids为1..10全部有效域、kept_area_ratio=.9996069739。既有颜色mask还会把黑色标记当域、把同一切片的断开组织拆成多个域，SoM中保留此真实情况，没有手工合并或改mask。QA与JSON位于`<独立目录>/<case>/selection/serial_section_qa.png`和serial_section_dedup.json，原回答vlm_response.txt，完整服务图像输入与生成审计在vlm_*/sample_000。单病例编排结果pipeline_result.json，新特征产物及其QA在cases/0104d301-.../attempt_0002/mucosa/stage0/。

Stage3实际公共manifest构建入口以两例本轮已生成的真实Mucosa源清单私有副本核对：0104d301派生ROI候选4081→3111（减少23.77%，5x583→445）；01976267候选665→640（减少3.76%，5x95→90）。这两例未发生VLM认可的连续切片合并，候选下降来自中心点落在真实有效组织域的约束（及微碎块过滤），**不能把该比例解释为连续切片去重成功或Top-K提升**。所有倍率详细数量见selection_results.json。这项核对未执行CONCH打分/下游诊断；早先额外尝试的逐ROI完整Mucosa maskQC基线对照因其逐ROI重复载入maps成本较高而终止，只终止本次验证进程，没有终止原十例workflow；不把该未完成对照计作通过。

当前验收边界：实现与离线正常合并路径已通过、真实链路和保守回退已通过；现有PathReasoner在两例上尚未满足严格输出合同，**真实连续切片代表选择效果未通过验收**，需后续改进模型/prompt并重新人工确认QA，不能默默容错多代表或强行取首编号。默认开启保守策略不保证实际减少重复切片。缓存失效和Stage3缺失/小池回退保持上述规则。


### 2026-12-14 GPT 6.1 两例重新选块

用户明确要求连续切片选块使用GPT 6.1，已按当前Codex配置中的`gpt-6.1-sol`模型，通过同一已配置代理服务的HTTPS Responses接口重新发送0104d301与01976267两例的1600像素SoM缩略图。接口返回model均为gpt-6.1-sol、status均completed，严格JSON及代码业务校验均通过；此为真实远程图片推理，非本地PathReasoner或人工代填。图片、真实tissue_mask、连通域编号、3%阈值及保守完整分区/每组恰好一个代表约束沿用上轮，只有模型调用后端改变。

新增`ResponsesSerialSectionVLM`与后端工厂，发送input_image(detail=high)、独立instructions、strict JSON schema，store=false，max_output_tokens6000、reasoning_effort=medium；不设置不兼容的temperature。不提取Markdown包裹、不自动换模型，模型返回身份不符/未完成/空输出/HTTP错误仍全保留有效域。凭证从既有环境变量、指定凭证文件或Codex本地auth读取，只在内存用于Authorization，不写请求审计、日志、README或同步副本；请求审计仅保存图像路径/摘要、prompt、schema及公开模型配置，完整响应保存usage与response ID。后端初始化失败也交给同一保守回退，不阻断Stage0。

当前新建B版预处理计划的serial_section_dedup.vlm显式backend=responses、model_id=gpt-6.1-sol、endpoint=https://home.403439.xyz/v1，codex_config_dir指向既有用户配置目录。resident后端保留显式兼容，旧plan不追溯改写。旧HTTP+urllib请求收到403；确认同服务HTTPS可用，改用requests兼容客户端后两次真实图片生成成功。失败请求审计保留，不把403降级结果称为GPT选块。原PathReasoner历史结果与本轮之前的运行全部保留。

独立目录`run/agentflow_serial_section_gpt61_20261214/`，各病例stage0下保存kept_tissue_mask.npy、serial_section_dedup.json、serial_section_qa.png、SoM、原始输出及responses_*/response.json。该目录的results.json记录Stage3公共manifest入口过滤数量；输入源清单复用上轮同两病例的私有副本，不重跑Mucosa或下游诊断。cache key中的模型身份与前轮不同；没有覆盖旧mask或向旧实验availability挂接新mask。

真实结果：
- 0104d301：18个有效编号分为[[1],[2],[3,7,11,12,17,18],[4,9,13,15],[5,8],[6,10,14,16]]，keep_ids=[1,2,12,9,8,10]，status=completed，kept_area_ratio=.3906255554；Stage3全部倍率候选4081→990（减少75.74%），5x583→145，20x2332→555。
- 01976267：10个有效编号分为[[1],[2],[3],[4],[5,6,7,8,9,10]]，keep_ids=[1,2,3,4,7]，status=completed，kept_area_ratio=.2654849219；Stage3全部倍率候选665→124（减少81.35%），5x95→18，20x380→70。模型将5–10视为同一组织的六个连续切片，保留7；1–4无法确认同源而各自保留。

两例输出均满足完整分区及每组一个代表，且候选均>=10，没有触发小池回退。QA已查看并保留供用户人工确认。现有颜色mask会把黑色标记当域、把断开组织分别编号，因此保留编号数不能直接解释为实际切片数；本次没有新增黑标记删除或形态学合域规则。JSON合同通过与候选数量减少不等于病理学人工验收或CONCH Top-K效果已证明，未执行下游CONCH打分/DSMIL/诊断，Stage1保持全片原输入。

两次成功调用usage合计input4614/output823/total5437 tokens（含reasoning），原始usage及请求ID见usage.json与response.json；接口未提供实际金额，不推算费用。主仓库相关回归72 passed（新增Responses图像负载/strict schema与无凭证落盘、错模型回退、初始化失败不阻断Stage0三项），execution同范围亦72 passed。只逐文件同步Stage0的transport.py、pipeline.py，配置为既有共享路径，保留其他免哈希定制与冻结运行配置；同步前文件和AST一致记录在本轮sync_before及sync_validation.json。

### 2026-12-14 Stage 0 多组织阵列、伪影剔除与边缘碎屑预处理

按用户补充规则更新运行prompt：明确同蜡块2–3块组织的多行/多列重复阵列，要求跨位置比对，不限于相邻编号；允许连续切面自然的旋转、边缘卷曲、小裂口及面积微差，按宏观轮廓、长宽比和主要内部构型识别同源。正常形态匹配成立必须合组，不再以“拿不准全拆开”为默认取向，也不硬编码真实组数。独立完整小活检仍不能仅因尺寸小而丢弃。明确将染液/墨水/气泡/胶渍/灰尘/孤立失焦杂物放入discard_ids；同组择优避免污渍切面；明显残余脱落碎屑并入来源组或明确无价值时discard。

实际实现：`serial_sections.py`默认min_area_ratio由.03改为.05；连通域后、SoM编号前，对原始面积<最大域.12的碎块寻找原始面积>最大域.12的父域。固定距离阈值merge_fragment_max_distance默认8.0，单位是真实tissue_mask像素（不是缩小后1600像素SoM，也不是level0）。仅在碎块扩张窗口中用OpenCV精确L2 distanceTransform计算像素到父域距离；最小距离严格小于阈值才合并，距离并列选较小原标签，先决定全部映射再修改labels，禁止碎块链传递连接父域。父域标签保留、bbox/面积/质心按原统计代数更新，邻接碎块不再分配独立编号；未合并且面积<原始最大域5%的碎块过滤。三个参数均在B版YAML及新plan中配置并由pipeline透传，max_distance=0可禁用合并。为落实编号前清理，单有效域仍跳过VLM，但kept mask现使用清理后的有效标签，孤立小噪点不会因单域短路重新引入；这是本次对原“单域原mask原样保留”行为的明确调整。

输出协议增加discard_ids，缺省按[]兼容旧响应。groups展平和discard必须无交集、无越界/重复且完整覆盖全部显示编号；每组恰好一个keep，discard不得出现在keep。discard中的非法编号不静默删除，整次响应降级；keep仍沿用原非法编号过滤。即使全部编号被discard，只要keep为空仍全保留有效域并记录回退原因。JSON记录discard_ids、merged_fragments（父/子原标签、面积、mask像素距离）、filtered_original_label_ids及preprocessing_config。QA绿实框=保留，红虚框=连续切片去重，黄褐虚框并标discard=伪影/无价值碎屑；被预处理合并或面积过滤的原碎屑不再有独立SoM编号。

GPT Responses strict schema同步新增必需discard_ids，用户消息同步说明伪影剔除，模型/后端保持gpt-6.1-sol。代码校验仍接受缺省字段；新API请求要求明确输出[]。cache版本升为2，key继续绑定prompt内容及min_area_ratio，并新增两个fragment参数；prompt、面积阈值或邻距变动均不能命中旧缓存。旧缓存不追溯重写，下一次Stage0重新生成；旧availability直接跳过Stage0的既有批量恢复行为不因此改变。Stage3中心点映射、缺缓存/<10候选回退规则和Stage1全片DSMIL输入均未改。

离线验证：主仓库与execution各85 passed，覆盖原五类场景、<5%孤立碎屑剔除/邻接碎屑合并、2×3跨编号两组、discard区域不入kept mask、缺省discard兼容、discard/group或keep冲突、全discard空keep回退、非法/重复discard、prompt及阈值缓存失效，并验证bbox靠近但真实像素远不能合并、碎块链不能延伸父域。测试为合成图/模拟模型，不代表真实模型结果。

同步仅涉及Stage0的serial_sections.py、transport.py、pipeline.py三个文件，主仓库验证后逐文件复制；prompt与B版配置走execution既有共享软链接，未整目录覆盖、未改其余免哈希定制或冻结运行配置。同步前副本及AST一致记录在`run/agentflow_serial_section_array_v2_20261214/sync_before/`与sync_validation.json；同目录保存主仓库/副本测试日志、严格按显式病例路径执行的validate.py。

本次指定真实验收仍待输入定位：用户称“原7块全保留的2×3阵列”，尚未提供病例ID/原缓存路径；此前本项目已记录的0104d301/01976267分别18/10个有效编号，不能擅自当成指定7域病例。1×5病例名0380367818-24-039660-1暂未在已知hp/yx路径与病例清单找到，已请求用户提供其WSI实际路径或匿名映射。未将其他病例或合成测试当作这两张真实验收，未新增GPT调用、重跑诊断或声明真实两组/无回退已通过。后续取得路径后将在上述独立目录运行并追加实际JSON/QA/Stage3数量。

### 2026-12-14 用户指定0104d301后的阵列真实复测

用户补充确认阵列病例为0104d301-c596-4281-9769-8a421310ac67。已在`run/agentflow_serial_section_array_v2_20261214/`用当前5%面积阈值、12%碎屑上限、8 mask像素邻距、更新阵列prompt/discard schema真实调用gpt-6.1-sol一次；响应model=gpt-6.1-sol、status=completed，input2843/output535/total3378 tokens。旧结果不覆盖，源WSI与Mucosa清单不修改，未运行下游诊断。读取同张真实WSI生成overview/mask，复用前轮同病例真实Mucosa私有manifest做Stage3公共候选入口数量核对。

本次原始连通域7254，合并2135个微碎域，另过滤5101个低面积孤立域，最终仍18个SoM编号；与此前用户描述的“7域”不是同一个连通域计数，不能擅自重标成7。模型groups=[[3,7,11,12,17,18],[4,5,8,9,13,15],[6,10,14,16]]，keep_ids=[12,9,10]，discard_ids=[1,2]，status=completed。其reason分别识别小分叶状、近圆密集腺体、长弧形组织，识别1、2为深绿色墨水样非组织。已查看QA并逐像素检查discard原标签区域均不在kept mask；mask保留面积比例.1430752716。旧/新cache key不同，未命中旧GPT结果。

Stage3派生ROI候选4081→526，减少87.11%；5x583→77，20x2332→295，各倍率均有候选且未触发<10全池回退。完整JSON/QA在`<本轮目录>/<case>/stage0/serial_section_dedup.json`、serial_section_qa.png；简明结果、分倍率统计、真实API身份/usage和断言在real_0104d301_summary.json。细粒度连通域原面积核对显示，模型第一组的主要小分叶域面积约原最大域18.5%–19.7%，超过12%碎屑合并阈值，不会被当前几何规则自动吞入父域。若要求其归为另一组织的一部分，仍需确认实际同源关系，不能仅为凑两组而强行修改keep或响应。

本次真实分组及伪影剔除合同通过、无VLM回退，但模型实际3组、保留3块，**尚未满足用户“聚为2组、共留2块”的病例验收条件**。不将候选减少替代该验收。1×5的0380367818-24-039660-1仍缺实际WSI路径/匿名映射及Mucosa来源清单，未冒用其他病例重跑。validation_status.json已从全部待定位更新为0104d301已实跑但两组条件未达成；本轮未改源码，沿用上一轮主仓库/副本各85 passed结果，不称重新运行测试。

### 2026-12-14 固定测试集15张不同排布WSI的Stage0 QA批量抽检

用户要求从test挑选10–20张不同排布真实WSI生成serial_section_qa.png，实际选择15张（9 hp iSyntax、6 yx SVS）。从固定test_thumbnails.json中按每来源等距抽取32张组成64张排布候选缩略图，再人工按排布挑选15张；包含单大片、双大片、2×2/2×3阵列、稀疏不规则多块、单列多片、狭长组织等，并纳入0104d301回归。选择依据为缩略图排布，未读取疾病真值；逐项核对15个唯一身份均属于固定811 test且真实WSI存在，记录selection_validation.json。排布是人工描述，不是已验证的真实组织/连续切片组数；此次非随机性能评估，不计算医学准确率。

本轮独立目录`run/agentflow_stage0_layout15_20261214/`。实际读取原WSI，通过Stage0 pipeline.prepare_overview生成缩略图/真实颜色tissue_mask，再用现行5%面积过滤、12%碎屑上限、8 mask像素邻距和GPT6.1-sol Responses/discard协议运行连续切片选择，产出QA、kept mask及JSON。范围是图片overview/tissue mask/去重QA链路；未为抽检重跑Mucosa分类，也未执行Stage1–5或CONCH检索，不声称完整诊断或Top-K验证。未复用旧去重结果，旧实验不覆盖；运行配置、prompt与三个Stage0源码小文件快照保存run_config.json及source_snapshot/，无API key落盘，无源WSI拷贝或完整文件哈希扫描。本轮无源码改动，未重启服务或改变execution免哈希策略。

实际15/15生成serial_section_qa.png：10例status=completed且真实API返回model=gpt-6.1-sol、status=completed，5例single_tissue_skipped，0例vlm_fallback_keep_all、0例error。10次成功调用共input29838/output3508/total33346 tokens；没有实际金额信息，不推算费用。6例出现discard_ids，9例至少有一组多编号合并；这些是模型输出计数，不等于人工认可的伪影/同源判定。每例完整模型输出、公开请求审计和usage保存在cases/<dataset>/<case>/stage0/responses_*/下。85项离线测试是此前版本验证记录，本轮只运行真实批量与产物核对，不冒称新代码测试。

交付：index.html为15例浏览总览，每例可打开完整QA、原缩略图和JSON，并展开groups/keep/discard/reason；qa_contact.png为15例拼图；cases.csv与results.json为索引。每例QA规范路径为`cases/<dataset>/<case>/stage0/serial_section_qa.png`，同目录kept_tissue_mask.npy、serial_section_dedup.json与SoM图；overview在相邻overview/。progress.json记录15完成/0剩余。

产物验证verification.json：15例PNG可解码、掩码shape/dtype与真实tissue mask匹配；重新执行连通域并复现记录的原标签碎片合并后，kept mask与声明keep标签逐像素相同，discard标签区域均无保留像素；completed组通过分区/每组一代表合同，实际API模型身份符合；浏览页15张卡片的QA/JSON/原图链接全部存在。已查看最终拼图。

人工抽检注意：45c5da7c-b02e-4557-912c-0ad92600150e（双大片）和b6945e4d-0392-4984-8948-c0d93f84065f（2×3排布）肉眼可见多片，但当前颜色mask形成单有效连通域，触发single_tissue_skipped并跳过GPT。已在index.html及CSV/results中显式标为需复核背景连通/组织粘连；single_tissue_skipped不能解释为真实单块组织。该问题未在本次出图任务中改阈值、强行分割或重新选样掩盖；后续需改善真实tissue分割/粘连处理并另验。全部分组仍需病理人工复核，API/schema/掩码一致性通过不表示形态学效果已验收。

2026-12-14 用户选择物理名称::改__，并要求不再校验、直接移动：2041项物理改名和18899份机器可读路径元数据更新完成，逻辑case_id/预测/解释/原始模型文本不变；改写前原文归档于namespace_migration_20261214/original_metadata.tar.gz。naming.py兼容旧/新物理名称，新nohash/virtual任务输出dataset__slide；裁图回放索引同步。

普通目录移动使用rsync -rltH --ignore-times --remove-source-files，不额外生成hash或做字节比对；不强行复制NTFS不适用的Unix属主/权限。初次会话SIGTERM后，已改由独立pathagent-results-direct-move.service/PID2670继续，传输成功文件在目标、剩余在源，结束自动移除空源目录并建立旧根软链接。目标为Baseline/pathagent_fixed_test_fold0_v1普通目录；自建临时32GiB镜像已删除，挂载服务已禁用并移除，无FUSE容器依赖。当前迁移仍进行中，未报告全量完成，未启动模型实验。

### 2026-12-14 整片类型判定与两倍面积红线（同15例回归）

用户要求首先判断是否存在真正连续切片，防止将大小、形状不同的独立活检强行合组。运行prompt现在要求输出has_serial_sections布尔值：仅有规则摆放或相同染色不能判定同源；非连续切片时所有真实组织单独成组、全部保留，墨水等非组织仍discard。合组需同时满足前景面积最大/最小<=2及宏观轮廓/内部构型高度一致。彻底移除允许将小碎片并入大组织组、以无价值碎屑为由丢弃真实小组织的旧指导，保留单纯非组织伪影剔除。

代码层：min_group_area_ratio默认.5，配置允许.5–1（只能更严格，不允许放宽到超过两倍）。面积取实际连通域前景像素而非外接框，模型请求额外附各显示编号的真实面积。经过结构/覆盖/非空keep校验后，任一组min(area)/max(area)低于阈值，整组拆成单编号组并恢复所有成员保留，记录logging Warning及JSON warnings：code=group_area_ratio_below_minimum、原组、各面积、实际比值、阈值、恢复编号。其余合法组及discard不变，不为拆出的成员擅选新代表。has_serial_sections=false时即使模型仍合组或少列keep，代码也将所有未discard编号恢复为单独组/全保留；仍拒绝非法discard、覆盖冲突、全discard空keep，不通过结构不合法的discard删除组织。

为避免独立小组织在面积校验之前已经失去编号，标号前几何碎片合并默认停用：serial_sections默认、pipeline缺省、新plan及B版YAML的merge_fragment_max_distance均为0。旧显式配置8仍保留兼容，但不能用于本次安全默认；若后续有意重启几何合并，须注意面积保护无法恢复已被预先改写标签的小域。原5%低面积噪点过滤未改，本次“全部真实组织保留”以通过预过滤并进入SoM的有效编号为边界，不能解释为分割器能识别所有微小真实活检。旧mask背景连通/大片粘连仍未修复；单域短路不是病理学整片类型判断。

响应schema/protocol升级v3，GPT strict JSON新增必需has_serial_sections；代码兼容缺省字段的旧响应（从组结构推断），新请求明确要求布尔值且代码拒绝null/字符串/数字冒充。JSON新增has_serial_sections、effective_has_serial_sections、warnings、vlm_groups/vlm_keep_ids及display_areas；保留原响应文件用于区分模型与代码修正。cache版本3，key含min_group_area_ratio、prompt、预处理参数及新模型协议身份，旧缓存不能误用。Stage3中心映射及小池回退不变，Stage1全片DSMIL不变。

主仓库与execution各94 passed：新增>2倍错误合组拆开并全保留/记录Warning、false整片类型恢复非伪影组织同时保留discard、默认不吞并靠近大块的独立小组织、恰好两倍边界通过、阈值缓存失效及非法类型flag回退；旧碎片合并用例显式启用旧8像素兼容参数，原五类行为及相关Stage3/runtime回归继续验证。三个Stage0源码先在主仓库修改验证，再逐文件复制execution；prompt/config沿用共享软链接，未覆盖目录或修改其余免哈希定制/冻结运行配置。同步前文件和AST对照在`run/agentflow_stage0_typeguard15_20261214/sync_before/`与sync_validation.json。

真实病例：06954cc6未能在已知test/WSI清单定位，询问后用户将验收对象明确改为“上一轮挑选的15例”。因此本轮严格复用上一轮相同15个唯一test身份（9hp、6yx），不将任何别例冒称06954cc6；0104d301包含在该批。复用经WSI来源size/mtime核对的既有真实overview/tissue mask，新去重/QA与真实GPT请求全部另存独立目录，不覆盖旧结果，不重跑Mucosa或Stage1–5。2个并行图片API worker，共11次实际gpt-6.1-sol成功返回，input33472/output2383/total35855 tokens；没有金额信息不推算费用。

实际15/15生成QA：11 completed、4 single_tissue_skipped、0 error、0 vlm_fallback_keep_all。11例实际GPT判断中6例has_serial_sections=false，5例true；本轮GPT输出的合组均已满足真实面积红线，因此实盘warnings为0，代码兜底Warning由上述离线错误响应测试覆盖，不伪称真实模型触发了保护。非连续切片实例：617582 1从旧keep=[3]改为[1,2,3]；141394_697328009从[1]改为[1,2]；140913_718307001从[3]改为[2,3]且discard=[1]。681485 2A继续keep=[1,2,3]。592216因默认停用预合并，从旧单有效域短路改为两个有效编号、GPT false后全部保留；预处理变化可能改变编号映射，对比文件显式记录same_display_map，不能无条件把两轮同号当同一标签。

0104d301真实回归：has_serial_sections=true、status=completed、groups=[[5,8],[3,7,11,12,17,18],[4,9,13,15],[6,10,14,16]]、keep=[8,13,16,17]、discard=[1,2]，全部组面积比>=.5，无回退。模型按实际像素面积把5、8复合域作为独立匹配组，未与面积明显较小的单块合并，仍有正常去重与墨水剔除。不得将其描述为已经达到历史“两组”的验收条件，本轮按用户新的面积红线要求验证。

交付目录`run/agentflow_stage0_typeguard15_20261214/`：index.html逐例QA/原图/JSON，qa_contact.png拼图，comparison.csv/comparison.json前后对照，results.json完整索引，verification.json逐像素核验。每例规范路径为cases/<dataset>/<case>/stage0/serial_section_qa.png与serial_section_dedup.json。已核验15张PNG、声明标签与kept mask逐像素一致、discard区域无保留像素、false类型非discard编号全部保留、所有最终组真实面积比例达标、真实API身份正确。已查看拼图，两个旧mask连通问题继续在页面标注；分组的病理正确性仍需用户复核，不能将schema/面积合同通过等同医学效果验收。

2026-12-14 用户要求GPU2/3重启PathAgent：已确认普通目录迁移服务exit0/MOVE_COMPLETE、旧根为到Baseline/pathagent_fixed_test_fold0_v1的软链接；不再依赖临时容器。GPU0/1繁忙、2/3各24GiB空闲，无活跃PathAgent。新目录run_20261214_gpu23_virtual_v13，计划planned_gpu23_virtual_v13.json，显式UUID9400ad8b(GPU2)=逻辑cuda0供Qwen+PLIP，UUID8787a2a8(GPU3)=逻辑cuda1供单卡Patho。保持无hash、batch4、1024预算与WSI按需复裁，不保存基础/zoom PNG，物理目录/病例文件名使用__，逻辑case_id仍::。继承681例（594valid/87invalid），剩余130，不重跑已提交invalid。新服务pathagent-virtual-gpu23-v13.service active，runner18124，设备预检和681记录结构加载完成，当前模型加载中；真实长输出门槛/本轮开发闭环及首个新提交尚未完成，不宣称推理交接验收通过。未启动持续watcher。


### 2026-12-14 mucosa030 GPU4十例任务完成核查

进度查询核实run/agentflow_first10_research_mucosa030_gpu4_20261214_v1的workflow_status=completed，diagnosis/report退出码均0，专属unit inactive/MainPID0。实际总耗时30555.8秒，约8小时29分（含预处理），不能用查询时距启动的时间作为实验耗时。十例预处理全部完成，共150191个tile，预处理错误0；沿用该进程启动时的raw路线，不是后续新增外部UNI特征路线。

诊断10/10封存：7例stage5_score_fusion_v2，3例mil_only_fallback且completion_status partial_failure，无unavailable最终向量；十例11类概率均合法。00b3d121、01a77a8a、04629093三例最终融合result均记录DeepSeek HTTP400 Bad Request，不能称为解释校验失败或无形态证据。共205新增VLM调用、271次API尝试，预算账本4.8897405 USD，但token_usage_complete=false，含未确认调用的保守预留，不能当全部已确认实际费用。报告real_smoke_comparison.json及comparison_report.md已自动生成，尚未作本轮真实标签评分/替换旧5501页面。

另execution.log记录后续代码所引入serial-section dedup对本轮旧布局缺stage0/serial_section_dedup.json的fallback。说明诊断执行时源码已有后续变更，此轮不可声称完成了全套Stage0去重或拥有不可变执行快照。本次只查状态与已保存错误，不修改代码/结果、不重跑或关闭常驻服务。


### 2026-12-14 5501网页更新为最新mucosa030十例结果

用户要求最新结果更新网页，已将既有agentflow-results-viewer-20261212.service运行时drop-in切换至run/agentflow_first10_research_mucosa030_gpu4_20261214_v1，原http://localhost:5501/comparison.html与case锚点保留。旧网页目录、十例封存/预测/Mucosa原始数据不改，未调用模型或重启GPU服务。当前renderer将轮次说明和GPU状态改为summary字段，避免写死12月13日及“GPU已释放”；MIL回退病例逐例显示实际fusion status/attempt_errors/HTTP400，区分“输入证据存在”与“最终融合成功”。

按先前官方真值审计的严格case ID对当前封存结果事后重新计算：11/7类AgentFlow均40%、MIL均60%，7例融合/3例MIL（00b3d121、01a77a8a、04629093最终DeepSeek400）。结果位于本轮truth_comparison_20261212/results.json，目录名为既有展示接口，实际evaluation_date/execution_version更新为2026-12-14本轮。仍为开发暴露且重复的十例对照，不作无偏泛化结论。summary预算账本金额4.8897405、token_usage_complete=false，未把预留费用伪称已确认支出。

页面保留MIL/真值/概率变化、Top3、59条clue（局部46、组成13）、230次局部选图展示、VLM/LLM文本与Stage5实际融合输入链路。重新核对描述输入205条不同图片路径、严格纯白0；不据此宣称每张图都有诊断价值。轮次说明明确原raw裁图预处理、后续外部UNI新路由未用于本轮，且有Stage0缺文件fallback记录，避免把最新源码功能误称为本轮已执行。

浏览器原5501 HTTP验证10例、case9锚点、搜索、11/7切换及390px视口通过，890个图像元素含重复预览/展开全部解码、无JS错误。585个源文件存在，HTTP summary与执行版本正确；结果html_latest_validation.json。本页保留完整内嵌图片/原始排名和链路，体积约329MiB，尚未进行体积优化。只重启CPU viewer以更新白名单，旧实验与其他服务保持原样。


### 2026-12-14 三例MIL回退的DeepSeek最终融合补跑完成

用户授权只补跑三例DeepSeek。核实原response.body明确为上下文超限：总请求1555116/2332451/2053856 tokens，上限1048576，非无证据或解释校验错误。独立目录run/agentflow_mucosa030_deepseek_recovery_20261214，recover.py复用原stage5_probability_fusion/input.json与原system prompt/max6000配置，不重建状态、裁图、CONCH或VLM，不修改生产融合逻辑和旧封存。

必要输入压缩仅外置aggregates内部components.predictions与metadata.composition.predictions的重复逐patch数组，保留原文件JSON pointer/count引用；汇总counts、比例、coverage、所有目标立场、来源/证据/patch ID及其他字段不变。逐例compaction.json记录差异；脚本将这些数组恢复后与原完整payload精确比较相等，避免把摘要变成临床规则过滤。完整旧输入仍保存。正式build_payload尚未永久改动，未来原流程仍有上下文膨胀风险，不将本次定向补跑称为生产代码已修复。

三例一次请求均成功、11类数值归一化合法：00b3d121→Tubulovillous adenoma，01a77a8a→TSAD，04629093→Tubulovillous adenoma。新增API3次、VLM0，usage全部收到，共171051 tokens，按原账本费率记0.053784 USD；每例请求约4.7–4.8秒。摘要summary.json及逐例result.json/真实HTTP响应、请求和压缩审计均在新目录。原实验仍保留原7融合/3回退状态，补跑为独立结果；尚未覆盖5501网页或原scoring。本次不启停GPU服务、不读真值、不改概率以匹配标签。

### 2026-12-14 全811例test的Stage0与评估缩略图任务启动

用户明确将Stage0图片处理范围扩展至固定test全部811例；该授权仅为overview/真实tissue mask/连续切片选择与QA，不扩展此前诊断十例授权，不运行Mucosa分类、Stage1–5或CONCH诊断。以固定test_thumbnails.json的811个唯一dataset_id+slide_id为清单，原始WSI全部存在；未读取疾病真值。独立目录run/agentflow_stage0_alltest811_20261214，selected_cases.json固定人口，frozen_config.json固定当前GPT6.1-sol/has_serial_sections/两倍面积保护/5%噪点过滤/禁用小块预合并配置，不改历史实验。

已启动user transient unit agentflow-stage0-alltest811-20261214-v3.service，CPUQuota200%、Nice10、线程2，两个病例/API worker，WSI读取串行并在独立子进程中执行（每例读片最多两次、每次1200秒）。v1并行读片时、v2串行但在线程中读片时均发生底层SIGSEGV，保留systemd日志；仅依据时序不能断言确切原生库根因。v3采用独立主线程读片子进程隔离，已越过原故障处完成前5例，主进程active。没有重启GPU模型或改变其他运行。前两例checkpoint保留并跳过，未因恢复重复调用GPT；不以后台active称为811完成。

batch.py逐例原子保存records/<dataset>__<case>.json，results/progress可重建，恢复时读取已记录病例继续剩余部分；逐例网络/解析异常依原Stage0安全降级并区分状态，读片异常记error。401/402/403暂停全批，避免凭证/额度问题造成数百例伪完成。独立源WSI不复制、不做完整内容哈希；只保存缩略图/mask及请求审计，凭证不落盘。旧15例overview可在来源元数据匹配时复用，其余真实WSI新生成；本轮新建去重缓存与真实GPT输出不覆写旧结果。

交付目录中index.html为可搜索/按状态过滤/每页24例的评估总览，左原始缩略图、右QA缩略图；图片可打开完整图，并展开整片类型、组、keep/discard、理由及warning。每例cases/<dataset>/<case>/下生成preview_original.jpg、preview_qa.jpg（最长512像素），完整overview/thumbnail.png、stage0/serial_section_qa.png及kept_tissue_mask.npy/serial_section_dedup.json。PNG/JSON逐例保存，页面随进度更新，刷新可看新病例。

另启agentflow-stage0-alltest811-finalize-20261214.service：监测主批结束，自动做811例掩码/编号/discard/面积合同/模型身份及PNG核验，生成cases.csv与每32例一张QA分页拼图contacts/index.html，并在job_status.json区别running、stopped_incomplete、verifying、verified_complete或completed_with_validation_failures。completion.json只表示处理记录完成，最终是否811张QA齐全以verification.json/job_status为准，error/fallback不混同成功。当前仍在运行，尚未取得完整811结果或病理人工验收。此前94项是源码版本离线记录，本轮未改Stage0源码或execution配置；新增批量/读片隔离/收尾脚本完成编译及前5例真实运行验证，未冒称全量通过。


### 2026-12-14 网页合入三例DeepSeek补跑覆盖展示

用户要求覆盖网页结果，当前5501页面已通过本轮display_overrides.json合入独立recovery三例的新11类概率、按固定映射重新求和的7类概率、解释/主张/原始分数和source。保留原轮次七例融合以及全部Stage2–5图文链路；界面当前10/10有融合输出、0例有效展示MIL回退，同时明显标为“原轮次7例＋补跑3例”，不改写原实验封存为10/10。三例顶部有补跑成功说明、补跑耗时、新结果/实际输入/压缩审计链接和原HTTP400可展开记录；原始阶段decision/record链接仍保留并明确标注来源。

原records和fusion文件不改，只改派生页面、展示摘要/真值对照和renderer；展示覆盖前的三个JSON备份在viewer_before_deepseek_recovery，补跑原产物仍位于独立recovery目录。新旧三例Top1相同，但概率已逐值核对取自补跑结果；11类与7类展示准确率仍40%，MIL60%，不夸大为分类效果提升。原单例墙钟未混入4.7–4.8秒补跑耗时，后者单独展示。

浏览器验证10例、case9锚点、10/0统计、三个补跑区块、逐值概率一致、原records仍mil_only_fallback、搜索/11与7切换/390px视口通过；890个图片元素解码、无JS错误，591个源资产存在，9个补跑结果/输入/审计HTTP链接全部200。html_latest_validation.json记录通过结果。仅重启CPU viewer更新白名单，未重跑模型、改变GPU服务或重复收费。


### 2026-12-14 Stage2改为H1锚定的两组鉴别规划

按用户附件逐字替换默认统一独立单图planner运行prompt，保留原有效路径及配置；只比较H1_H2/H1_H3、full约3–6条线索，保留双向H1及Dysplasia presence边界。同步校验接受两组计划，research补全保留这两组不自动补H2_H3，线索引用限定于已声明pair；兼容旧三组计划。新增两项边界回归，覆盖两组计划进入Stage3、research不补第三组及非法pair拒绝。未修改旧prompt、历史run或其他工作区变更。

离线验证：附件与模板逐字节一致、JSON示例可解析；使用patho-r1 Python运行planning_boundary、unified_retry和原LLM planning共42项unittest全部通过。全Stage2 pytest未执行完成：系统Python缺少项目导入路径，patho-r1环境无pytest，未为此安装依赖；不宣称完整CI通过。未调用DeepSeek/GPU，真实新prompt输出尚未验证；已运行进程是否重载模板不在本次验证范围。


### 2026-12-14 Stage2最新prompt加入评估范围与盲法视觉选项

按用户最新附件逐字替换统一独立单图planner模板，配置路径保持有效；新增global/partial、scope_rationale和visual_options，保留H1两组比较及单Dysplasia presence。Stage2校验将三个新字段纳入可选扩展，避免按未知字段删除；未增加语义强制规则，旧计划保持兼容。新增回归覆盖strict/research字段保留及Stage2请求链路解析落盘一致。未实现global/overview新路由、VLM选项盲评或选项融合，也未改写历史run和其他工作区改动。

验证：附件与模板逐字节一致，JSON示例解析通过；planning_boundary、unified_retry及LLM planning共43项unittest通过，源码编译通过。未运行完整CI或真实DeepSeek/GPU，未验证新scope及选项设计的真实模型行为或下游执行。


### 2026-12-14 最新scope/visual-options Stage2十例真实重跑

按用户指定 `run/agentflow_first10_research_mucosa030_gpu4_20261214_v1/real_smoke_comparison.json` 中10例，复用各例原round_000/attempt_01的完整input，运行最新统一独立单图prompt。独立目录 [agentflow_stage2_first10_scope_options_20261214_v1](../../run/agentflow_stage2_first10_scope_options_20261214_v1/)，含run_stage2.py、manifest、prompt/输入/代码快照、逐次完整请求/HTTP响应/模型原文/解析/validation及summary/audit。仅Stage2，未运行Stage0/1/3–5、GPU、检索或最终诊断，也未修改原实验。

实际配置deepseek-flash、temperature0、JSON mode、thinking disabled、无reasoning_effort、12000输出预算、最多2次，research验证与single_value_v2；两个API worker。10/10首轮ready_for_retrieval，共10次HTTP，墙钟57.780秒；输入29880、输出36304、总66184 token。共43条clue（12 global、31 partial），每条4个视觉选项；原始parsed输出两组pair、scope/倍率、global局部可评估限制、选项数量/ID和基本visual_text检查均通过。此为只读结构审计，不代表视觉选项互斥性、诊断名盲法或病理语义经验证，更不代表下游全局路由已实现。

input_integrity_audit.json确认10份发送输入逐值等于历史input、system等于prompt快照、实际HTTP messages等于request、原请求SHA256不变；research校验警告逐例保留，不将修补后的result冒称原始模型输出。用户可从audit.json逐例raw_parsed_plan进入查看原始规划。此次未改生产源码/配置，未重跑完整CI，无新增下游模型调用。


### 2026-12-14 Stage2十例原始规划详情展示与补充审计

在本轮独立Stage2目录新增details.html、render_details.py和detail_review.json，逐例展示原始hypotheses、规划理由、43条clue的scope/倍率/支持反对、172个视觉选项、检索描述、评估spec、Dysplasia handoff及原始JSON链接。页面基于parsed_plan.json，不把research补全后result混入模型原文；只读展示，无新增模型调用或历史原文改写。页面结构核对10个病例、43个线索块通过，未做浏览器视觉验收。

补充机械审计发现：02eca9ed-e18e-482c-bc6d-f26895734fce原始4条clue全部反对H1，无支持H1，不满足prompt双向要求，但research校验仍通过。6例的7个COMPOSITIONAL_RATIO specs为minimum_regions=1，需明确overview或代表性多区域执行协议。页面逐例标注，10/10 ready只代表当前程序合同，不应表述为全部prompt约束通过。此次未进行病理语义人工验收，也未实现新的下游路由。

### 2026-12-14 全811例Stage0结束后的评估网页更新

用户确认实验结束并要求更新当前全量网页。核对completion/progress实际为811/811、QA811，612 completed、176 single_tissue_skipped、23 vlm_fallback_keep_all，0 error；模型安全回退不混同正常分组。原自动收尾校验因缺selection_validation.json而退出1，verification_initial_failure.log保留；该错误发生于逐例掩码核对后的汇总阶段，不能据此称源资产损坏。现按固定test.csv顺序、811个唯一dataset+case与selected_cases逐项核对，补生成真实selection_validation.json，重新运行原产物核验退出0，verification.json正式落盘。保留job_status_initial_failure.json，job_status.json更新verified_complete并显式保留23模型回退/人工待复核语义。

只更新`run/agentflow_stage0_alltest811_20261214/index.html`及其渲染/验证脚本、审计文件，不重跑任何GPT/读片/分组/诊断，不修改病例JSON、kept masks、原始QA或execution运行配置。旧网页备份index_before_final.html，生成入口render_final.py。页面现在为最终状态：完成时间、811病例/811QA/612正常/176跳过/23回退五项统计；原图与QA双栏预览；24例分页（34页，末页19例）；ID或序号搜索；状态、hp/yx来源、GPT整片类型、面积warning及discard筛选；23例回退快捷入口；原始完整PNG/JSON、病例CSV、26页拼图、核验与任务状态链接。保留单域短路和已知mask粘连需人工复核说明，不宣称病理学正确率。手机布局390px无水平溢出，查看大图为原链接，不用低清预览替代原图。

验证：811组原图/QA/JSON及两种预览共4055条文件路径均存在；原产物重验包括真实连通域标签重建、keep掩码逐像素相等、discard区域无保留、分区/类型/面积合同及实际API身份。真实Chromium验证初始24卡、回退过滤23卡、0104d301搜索及两幅图片加载、分页/末页、390px布局通过，JavaScript错误0；final_page_validation.json和final_desktop.png/final_mobile.png保存证据。使用已有/tmp浏览器环境与短暂本地HTTP检查，无依赖安装、外部发布或模型调用。这些处理统计不能自行推定临床效果，本页用于人工评估。


### 2026-12-14 按用户要求释放GPU4显存

已仅停止agentflow-pathreasoner-gpu4-20261214及agentflow-conch-gpu4-20261214两个常驻unit，停止前GPU4仅有对应PID17718/18999。停止后均inactive/MainPID0，18210/18211无监听，GPU4占用20855→12 MiB，释放20843 MiB，空闲24247 MiB。未干预其他卡任务，不改实验产物或CPU结果预览服务。此前GPU4服务ready为历史状态，当前已关闭。


### 2026-12-14 Stage2固定比例协议与partial选项修订

按用户要求修订默认统一独立单图prompt的C/D节并同步开头、JSON示例、自检：global只走原生all-patch比例协议、visual_options=null、至少2个代表区域及2个互斥组件；partial采用3–4项盲法形态选项。用户后续确认“就按照3–4项”，固定H1/H2/unassessable三项，mixed/baseline至多额外一项，避免列出五项与数量冲突。明确H3比较的引用、模糊混合中性、正常基线不混用肿瘤表型、禁止镜像线索与无引用pair。示例仅展示一个partial clue，不作为完整full列表或固定诊断映射。

验证仅限JSON示例解析、选项ID/数量、global null和旧OPT_TARGET/OPT_PARTIAL/overview规则移除检查，均通过；未改生产代码、配置、历史run或十例详情页，未新增测试或调用DeepSeek/GPU。尚未做当前新prompt真实生成验证，旧十例结果不能代表本次修订结果。


### 2026-12-14 Stage2原子检索短语规则

按用户提供文本替换默认统一独立单图prompt的3.E为Atomic Visual Retrieval Phrases：retrieval_description与Dysplasia唯一检索短语固定3–8个英文词，禁套话/组织倍率前缀、否定、诊断名/缩写及H1–H3；丰富描述留在形态定义和适用的视觉选项中。同步G节、当前JSON输出示例（该模板为第4节，而非历史第6节）中的两处指定字符串与自检项。

离线检查JSON示例可解析、两处字面值一致、所有示例短语按空格分词均为3–8词、Dysplasia说明引用E节，通过。只修改运行prompt和本主文档；未改校验器/配置/历史run，未新增测试或重新调用DeepSeek/GPU。代码尚不强制3–8词，新规则真实效果未验证。


### 2026-12-15 原子检索短语版Stage2十例真实重跑

用户要求重跑同10例，继续复用原real_smoke_comparison中的10份首轮Stage2 input，在独立 [agentflow_stage2_first10_atomic_retrieval_20261215_v1](../../run/agentflow_stage2_first10_atomic_retrieval_20261215_v1/) 使用当前prompt执行。deepseek-flash、temperature0、JSON mode、thinking disabled、无reasoning_effort、12000输出预算、最多2次、research校验、single_value_v2及双worker保持。仅Stage2，未运行Stage0/1/3–5或GPU，无真值输入；保存prompt/代码/输入快照、完整请求与响应、原文与解析、逐次校验、summary/audit和details.html。

实际10/10首轮ready，共10次HTTP，墙钟44.201秒；输入41570、输出27466、总69036 token。原始输出36条clue（8 global、28 partial）、112个视觉选项；含Dysplasia共46条检索短语，按空格计词（连字符算一个词）均满足3–8词及本轮机械禁词/前缀检查。global均明确null且比例spec满足检查，partial均3–4选项，10例均有不同线索支持/反对H1，无单区域ratio。

7/10无本轮附加结构问题；0104d301的C02、01a77a8a的C04、04924455的C01/C04声明H1_H3但相应选项/比例关系引用未覆盖H3。research合同仍通过，不能据此宣称全部prompt要求满足；问题保留原文并在audit.json及详情页标注，不追加调用凑通过。机械审计不代替形态语义、选项互斥或完整诊断词盲法验证。input_integrity_audit确认各次发送输入与原input一致、system等于快照、HTTP messages一致、原请求hash不变及传输策略一致。页面检查覆盖10病例、36线索块与本地JSON链接，未做浏览器视觉验收；未更改生产源码/配置或历史实验。


### 2026-12-15 Stage2三条线索正式接入AgentFlow

用户确认ungrounded pair不作为问题并要求clue限定3条。默认统一独立prompt改为full恰好3条、incremental 0–3条，Dysplasia root另计；取消pair与visual_options supports/opposes逐项对齐要求，保留H1_H2/H1_H3规划范围。四份runtime配置新增planner.morphology_clue_count=3，factory/bootstrap统一传入PlanningAgent；独立Stage2 CLI同步当前prompt、single_value_v2及三条限制。Planner数量校验对strict/research均执行，超限进入原最多两次重试，不截断/复制/补造线索，逐次metadata/validation记录配置；未设置此配置的旧调用兼容。

Stage3 EvidenceRequestAdapter保留evaluation_scope/scope_rationale/visual_options到metadata，selection action trace也保留对应字段；不将选项假设映射泄漏给原单图观察器。现有ratio/focal执行模式保持，新盲选VLM和选项融合尚未实现；本次为Stage2默认装配和字段handoff，不应称为完整选项盲评执行上线。

按用户要求修订12月15日十例派生审计/详情：不再报告ungrounded pair，当前附加审计10/10无其余机械问题；保留原10次模型原文、请求、summary、旧prompt/代码快照，十例仍为36条旧产物，不能称为新三条协议真实验证。

验证：Stage2 boundary/unified retry/LLM planning共46项通过，含新增三条重试不截断、有限尝试失败和Stage3扩展字段深拷贝测试。扩展Runtime两模块共13项，11项通过、1 failure（Stage0 pipeline跨阶段依赖检查）、1 error（Stage5 Patch bound to different images）；未解决或宣称完整CI通过。配置装配及源码编译检查通过。未运行新DeepSeek/GPU、未重启常驻服务；当前三条协议尚未真实重跑。


### 2026-12-15 用户确认最新附件合入并保留两条原规则

按用户明确确认，以ef3c12ea附件为基础替换默认统一独立Stage2 prompt，其余采用新规则，保留full exact 3和ungrounded pair完全合法。Full文本与完整JSON示例锁定C01/C02/C03，补入独立的C03局部上皮形态线索及对应spec；P1/P1/P2排序，global null和partial四项示例一致。保留增量0–3条、双对范围、Canonical Diagnostic Anchors、原子检索短语及唯一Dysplasia handoff。global没有target_h1/h2选项，明确其H1支持/反对要求通过clue级关系满足，避免与null规则冲突。

验证：JSON解析、三条ID/spec对应、优先级排序、global null/partial3–4项、检索词3–8词及删除3–6/严格pair对齐旧条款均通过。四份runtime仍morphology_clue_count=3，本次未改代码/配置或历史运行；未新增测试、重跑模型或完整CI。附件中的一级scope路由和VLM盲选为prompt设计要求，实际仍spec驱动路由及独立自由描述；未冒称已实现新执行协议。


### 2026-12-15 最新三条线索与病理锚点Stage2十例实验

按用户要求，用当前确认后的prompt复用此前相同10例原始首轮input，独立目录 [agentflow_stage2_first10_threeclue_anchors_20261215_v1](../../run/agentflow_stage2_first10_threeclue_anchors_20261215_v1/)。运行脚本显式设置morphology_clue_count=3，其余保持deepseek-flash、temperature0、JSON mode、thinking disabled、无reasoning_effort、12000输出预算、最多2次、research校验与single_value_v2、双worker。完整prompt/输入/代码快照、逐次请求/响应/模型原文/parsed/validation/result、summary、audit、input_integrity_audit及details.html均保存；不修改历史实验，不运行其他Stage或GPU。

实际10/10首轮ready、10次HTTP、墙钟27.756秒；输入51890、输出21913、总73803 token。原始30条clue（每例恰好C01/C02/C03，10 global/20 partial）、80个视觉选项；40条含Dysplasia检索短语全部通过3–8词及机械禁词检查，优先级顺序、global null/ratio规格通过。原输入/发送messages/冻结prompt/hash及传输策略一致检查通过。

附加审计5/10无机械问题：01976267和01a77a8a缺少不同clue双向H1覆盖；0104d301、01976267、02eca9ed、038f2433在部分选项中使用OPT_H3替代规定OPT_H2或增加非允许ID，原始输出保留，research仍通过。ungrounded pair依用户约定不检查、不计问题。全部10例都产生绒毛/管状比例任务，存在JSON示例影响规划的可能，仅记录该现象，不宣称病理相关性正确或因果已证明。未为获得通过追加模型调用、修补原文或改prompt。

页面10病例/30线索块及原文链接存在性检查通过，未做浏览器视觉验收；本次为真实Stage2模型实验，不是完整AgentFlow或VLM盲评验证。


### 2026-12-15 Stage5配置prompt与score_fusion实际分支对齐

修正runtime_v2.yaml、runtime_v2_probability_fusion.yaml、runtime_v2_unified_dysplasia.yaml及runtime_fixed_test_fold0_B_v1.yaml的stage5_chief.prompt，从旧stage5_direct_chief.md改为stage5_score_fusion_v2.md。四份mode保持score_fusion；其中文件名probability_fusion为已有配置名，本次不重命名有效路径。实际融合调用原本已发送score模板及按需relations附录，本次只使配置声明与当前分支一致，不改模型行为、运行prompt正文、历史冻结配置或既有run。

验证：四份YAML经现有read_runtime_config和stage5_configuration读取，mode/prompt/文件存在性及源码score分支对应检查通过。未改生产代码、未新增测试、未重跑模型或完整CI、未重启常驻服务；磁盘配置变更由新进程/重新加载配置后生效。


### 2026-12-15 Stage2新absence_significance模板与极性门槛放宽

按用户最新8e4b6635附件逐字替换默认统一独立planner prompt。取消validate_morphology_plan中strict模式的强制H1支持/反对覆盖门槛，research亦不因该条件报错；ungrounded pair从未存在单独拒绝逻辑，本次测试明确允许双pair意图但不显式引用某一候选。允许opposes_if_present同时H2/H3，不强迫独立反H1线索。保留合法候选引用、禁止同一诊断同时支持/反对、倍率、三条限制和Dysplasia合同。返回supporting_clue_ids/counterevidence_clue_ids仍作为描述性信息，可为空。

新absence_significance作为可选字段兼容旧计划，并在Stage3 spec类型/分组及请求metadata/action trace保留，避免Stage2 strip_extra或spec解析丢失；不更改Stage5计分。附件中的defining阴性惩罚及盲评/一级scope路由仍为设计要求，尚未由本次实现。

验证：模板与附件逐字节一致、JSON三条示例和新字段枚举检查通过；Stage2 boundary/unified retry/原LLM planning共48项unittest通过，含无支持/无反对H1、H2/H3多目标反对、ungrounded pair合法、冲突极性/非法候选仍拒绝、新spec字段分组保留。旧测试中将双向H1缺失视为错误的预期已更新。未改配置/历史run，未新增真实DeepSeek/GPU调用或重跑完整CI。


### 2026-12-15 Stage5目标关系加入地标可评估性及阴性语义分流

按用户文本修改independent_target_relations_v2.md，加入support/conflict/not_observed地标判定。用户粘贴末尾截于“exact qu”，其后沿用原文件约束；删除旧“evaluability explanations are not required”措辞，避免与新增not_observed必须说明地标可评估性冲突，保留引用/字符位置非必需。schema和调用代码未改，不新增纠错轮次，保留多patch相互冲突、全部合法关系送融合、身份不变及禁止虚构观察/数值约束。

验证为prompt文本一致性检查：三类关系定义、关键原约束保留、无可评估性要求的矛盾条款，通过。仅改prompt与主文档，无新增测试或真实DeepSeek/GPU调用，未声称模型已遵循该语义；未更改Stage5计分或实现visual_options盲评。


### 2026-12-15 Stage5最终分数融合与relations附录同步

按e7f81396附件分别抽取两份运行Markdown正文，更新stage5_score_fusion_v2.md及neutral_target_fusion_relations_v2.md；不把文件标题/“Markdown”标记写入运行资产。主prompt约束不可评估not_observed不产生阴性、conflict按absence_significance调整relative scores并保持局部范围；附录加入多目标支持/反对、中间表型视为实际观察、not_observed严格中性、defining与focal_ancillary阴性区别、局灶阳性不被背景阴性简单抵消、比例测量优先。仅在实际供应相关证据/字段时适用，不将计划选项当成已选择结果。

检查主prompt的schema输出示范行与原文相同、原relations开篇整段不变、Shared image/source相关性及聚合去重、测量非验证面积、引文可选、一次提案/无解释纠错等条款保留，通过。未改schema、代码、配置、payload装配、历史run或确定性计分；未新增测试或调用真实DeepSeek/GPU，尚未验证新提示词的效果和缺省字段处理。此前Stage2新增absence_significance的完整最终融合传递与视觉选项选择仍需后续实现，不能仅据此次prompt更新宣称已完成。


### 2026-12-15 Stage5实际消费absence_significance字段

检查确认此前字段仅停留Stage3，独立目标task_spec及final fusion摘要均未传递；本次补齐两条实际路径。新增stage5_evidence/planning_context.py读取可信provenance/spec，只允许defining/focal_ancillary，两处值冲突明确报错；旧任务缺字段返回未知，不猜默认值。局部任务task_spec将值放入每个target，最终independent fusion_inputs从bound.task.targets重新取值附到消费target，删除模型可能回显的同名值，避免模型篡改规划语义。最终probability_fusion.build_payload保留该摘要进入input.json和实际messages。

比例路径run_compositional_ratio从provenance/spec取值传入compositional_ratio_to_evidence，写入EvidenceRecord.metadata，最终build_payload放入evidence[].absence_significance。复用条件增加此值相同，防止复用缺字段/另一语义的旧记录。保留测量事实、来源相关性与现有归一化，未新增阈值/确定性扣分/模型调用轮次，不将规划字段当作观察。旧已保存bound/测量不会自动回填；要消费新字段需新任务或带可信字段的显式回放。

离线验证：新增test_absence_significance的3项unittest涵盖两种值×support/conflict/not_observed经真实bind/fusion构造进入mock模型实际请求与input.json、旧数据未知且模型伪造回显被忽略、非法/冲突值拒绝、比例记录到最终payload传递；连同Stage2 boundary/unified retry/LLM planning共51项通过，源码编译通过。没有真实DeepSeek/GPU调用或完整CI，不宣称模型已按强弱调分，也不宣称not_observed中性为代码硬约束。新字段消费为语言模型输入能力，固定扣分策略仍未实现。


### 2026-12-15 合成SSL/HP案例Stage5单次真实dry run

用户替换旧异构类别样例为DRY_RUN_REAL_11CLASS_001，并明确授权一次真实DeepSeek，仅合成文本。在 [stage5_synthetic_ssl_hp_20261215_v1](../../run/stage5_synthetic_ssl_hp_20261215_v1/) 保存fixture_original、class_mapping、input、prompt快照、实际HTTP请求/响应、model_output、parsed_output、normalized_result、summary及details.html。按项目标准键将全称映射SSL/HP/TSA等，[11TH_CLASS_KEY]明确补为Unclassified serrated adenoma，0.005质量不变，输入11类和为1；H3=SSLD。保留C01 defining双conflict、C02 focal_ancillary not_observed、Dysplasia conflict，不添加选项定义/极性、不虚构图像身份或预期分数。

实际使用当前score主prompt+relations附录，deepseek-flash、temperature0、thinking disabled、JSON mode、6000输出预算、仅1次调用无重试。输入2174、输出805、总2979 token。模型原始score SSL .42、HP .30、SSLD .085，总分.965；生产validate_score_output/normalize_scores通过，归一化SSL .435233、HP .310881、SSLD .088083，Top1仍SSL，未达到HP翻转。模型解释声称C02中性、C01局部defining阴性保守下调；单次调用无法独立验证零贡献或强弱因果，未追加反事实实验。

这是用户提供关系与观察文本的最终融合实验，绕过图像/上游目标Chief/生产state构造，输入target关系由合成fixture适配而非伪称实际观察；不代表整条Stage5数据绑定或端到端病理验证。原始选项ID没有visual_text/polarity映射，Dysplasia未给明确候选极性，均在输入/输出limitations说明。未修改生产代码/配置/prompt或历史实验；检查实际请求与冻结输入一致、thinking策略及单attempt通过。


### 2026-12-15 最终融合选项展开、显式Dysplasia极性及prompt幅度同步

按a593a9f4附件实现stage5_evidence/fusion_context.py，canonical类别直接复用DSMIL_CLASS_LABELS。prepare_target_for_final_fusion深拷贝输入，补全scope与absence默认值，非Dysplasia保留clue supports/opposes，Dysplasia绑定真实11类中的4对关系；允许多目标反对。用户这次明确要求默认值，替代此前“缺字段时融合不填默认”的策略，未知目标仍不推断观察。

Stage3 action trace增加clue极性与临时H1–H3映射；独立目标task_spec保存可信fusion_context和assessment_spec到bound产物，但送上游关系Chief的task剔除这两项，保持其评估输入不注入诊断/选项极性。最终independent fusion_inputs调用预处理器，按真实selected_option_id从可信visual_options展开category/visual_text/supports/opposes，并携带假设映射。支持patch_results及patch_relations；未知/缺失option不展开，不信任模型回显的selected_option_detail。不会把计划选项当实际选择，未实现上游VLM盲评。旧bound缺选项元数据时不能恢复明细。

neutral_target_fusion_relations_v2.md正文按附件更新，开篇整段护栏不变；加selected_option_detail消费、defining通常45%–65%降低且保持正值、focal_ancillary至多0%–15%降低、not_observed中性、Dysplasia四对类别质量转移。未修改schema、数值归一化、调用轮次或主score prompt；不在代码中硬改class_scores，以上幅度为未校准研究指导。

验证：包含Stage5新字段与Stage2回归共53项unittest通过，覆盖默认值、真实11类Dysplasia绑定、选项展开与多目标极性、无选择/未知选择不补造、移除模型伪造detail、深拷贝不改原输入、Stage3任务元数据经bind到最终payload及上游关系请求隔离。附录首段保留与源码编译检查通过。未调用DeepSeek/GPU或修改历史dry-run结果，尚未做新prompt真实评分及端到端验证。


### 2026-12-15 当前absence_significance模板十例Stage2重跑

按用户要求复用原real_smoke_comparison同10例首轮input，独立目录 [agentflow_stage2_first10_absence_significance_20261215_v1](../../run/agentflow_stage2_first10_absence_significance_20261215_v1/)。当前prompt及Stage2源码/输入快照冻结；deepseek-flash、temperature0、JSON mode、thinking disabled、无reasoning_effort、12000预算、最多2次、research及single_value_v2、morphology_clue_count=3、双worker。保持移除双向H1门槛与ungrounded pair合法，不把缺双向线索作为问题；仅Stage2，无Stage3–5/图像/GPU或真值输入。

10/10首轮ready，共10次HTTP、墙钟33.040秒；输入55600、输出24400、总80000 token。原始30条C01–C03（7 global/23 partial，23 defining/7 focal_ancillary，92选项）；40条含Dysplasia检索短语全部通过3–8词/机械禁词检查。字段与spec对应、global defining/null、优先级排序通过。输入与原请求、发送messages与prompt快照、传输策略及源请求SHA256检查通过。

附加审计2/10无问题：0104d301、01a77a8a、02eca9ed、03063dcf、038f2433、04924455的同一候选被多个defining线索支持（6例）；0104d301、01976267、01c666dc、02eca9ed、04924455部分局部选项ID非规定集合（5例，与前者重叠）。保留模型原文、不修补或追加调用。审计按每候选主defining最多1条及当前选项ID规则标记，不作为临床正确性结论。

保存summary/audit/input_integrity_audit、逐次HTTP原文和parsed/result、details.html及渲染脚本；页面展示absence_significance和逐例问题。检查10个病例、30线索块与原JSON链接存在性通过，未做浏览器视觉验收。历史run及生产配置/代码/prompt不改，无完整CI或下游实际执行验证。


### 2026-12-15 比例线索置空二元极性与阈值定义传递

按用户三部分要求更新Stage2 Section3.D global规则、Section4 C01及其spec、Stage5 relations第3条。C01数组极性固定[]而非null，visual_options=null、absence_significance=defining；按用户最终完整示例在ratio_definition写明villous>=25%支持H1、<25%支持H3（其他候选组合需按实际映射生成）。三个clue数量及其余局部线索规则保持。

normalize_ratio_clues在strict/research结构校验中执行（research通用修复之后），由scope global或spec COMPOSITIONAL_RATIO任一触发；清空两数组、置null选项、定义defining，并同步spec的absence_significance。保留具体阈值文本、不自动补造阈值。逐项before/after写validation warnings；model_output与parsed_plan始终保留模型原文，新增normalized_plan落盘，result/下游消费规范化对象。

补齐实际阈值链路：Stage3共享ratio分组不再用通用句覆盖ratio_definition，保留各原定义；Stage5比例记录metadata保存ratio_definition/hypotheses_mapping，最终build_payload暴露到evidence，复用检查包含两字段一致性。关系附录明确空极性是有意设计，按比例和阈值调整相对分数，测量仍不冒称验证过的组织面积比例，无新增代码硬阈值/扣分。

验证：55项Stage2/LLM planning/absence与fusion相关回归通过，含scope/spec双触发、规范化幂等、空数组通过、局部clue不变、原始解析落盘不变、before/after审计、共享分组阈值保留及比例字段进入最终payload；prompt JSON/阈值字面值及源码编译检查通过。扩展旧test_agentflow_clue_assessment另13项中3项失败（多倍率旧夹具、Task缺case_id、旧ratio检索门槛预期），合计68项为65通过/3失败，不宣称完整CI通过。未重跑DeepSeek/GPU、未改历史run。

### 2026-12-15 Stage0全811例人工核对Excel

按用户要求从当前全811例results.json生成`run/agentflow_stage0_alltest811_20261214/Stage0_test811_人工核对_20261215.xlsx`，并在最终评估网页及render_final.py中加入下载入口。生成入口build_manual_review_excel.py，已增加存在文件拒绝覆盖保护，避免后续运行抹掉人工填写；当前文件约15.18MiB，不修改任何模型结果或原图。无新模型/读片/诊断调用，不读取诊断真值。

工作表为填写说明、人工核对、图像对照、进度统计及隐藏的下拉选项。811行严格按固定test顺序预填病例/来源、机器处理状态、代码保护后的最终groups/keep/discard、理由、warning及mask像素保留比例；短路显示“未判定（短路）”，回退显示“未采纳（回退）”，避免把默认false冒称GPT整片判断。原图/QA预览各811张内嵌，共1622张，可离线快速查看；完整图片和JSON为相对链接，需Excel保留在运行根目录或携带对应cases目录。单独下载Excel不保证外部完整图链接可访问，小图只用于快速筛查。

黄色人工栏留空：复核人/日期/总体结论/是否连续切片、误删独立组织、遗漏重复切片、污渍漏剔除、真实组织误作污渍、mask异常、代表选择、人工修正groups/keep/discard、备注及建议动作。状态初始全部未复核，提供下拉、筛选、冻结列、日期格式和条件着色；进度统计使用Excel公式，只统计已完成且标“是”的问题，不将空白视作通过。高优先级25例（23回退+2已知mask连通），中174（其余单域跳过），常规612，优先级仅用于审阅顺序，不是错误真值。人工填表不自动改写mask或历史JSON。

验证：保存后openpyxl重新加载，811个病例ID/顺序与源记录逐项相同，811行人工状态均未复核，所有人工意见栏空白，1622张图片锚点、隐藏选项及6项数据验证存在；下拉使用INDIRECT跨表引用。机器文本强制作为字符串写入，避免模型文本被当Excel公式执行。检查记录manual_review_excel_validation.json；未安装Excel或LibreOffice做实际桌面渲染，不宣称公式已在本机计算或人工图像判断已完成，Excel打开时自动重算。

### 2026-12-15 三例 SSL 人工 patch 标注导出

按用户要求在 `run/ssl_manual_annotation_3cases_20261215/` 导出固定 test 真值清单中按顺序前三例 Adenoma_yx / SVS SSL：138215_750260005、138223_748567001、138240_747852001。每例原始 overview 缩略图原样复制，另存取样定位图；按缩略图组织覆盖和空间间隔选择3个中心，同中心真实WSI裁出10×及20×各3张1024像素PNG，共18张。倍率使用WSI物理元数据匹配输出MPP；manifest记录标签来源、原WSI、level0坐标、裁图provenance和SHA256。取样未由模型选择、未人工确认patch级SSL形态。

同目录build.py为导出入口，index.html提供原图链接和空白文本标注、手动导出JSON，annotations.csv保留18条空白标注；ZIP可整体携带离线打开。页面不自动保存，需导出以保存人工输入；不写回既有运行结果。验证3例真值、18张尺寸/图像hash、原缩略图字节一致、CSV行数及ZIP完整性通过，抽看首例6张图；未做浏览器交互验收，未调用模型或修改生产实现/配置。

### 2026-12-15 SSL 取样由用户选位置（需求修正）

用户澄清10×/20×位置须亲自选择。`run/ssl_manual_annotation_3cases_20261215/index.html` 已替换为无预选的交互选点页：每例每倍率独立点选3个中心、显示真实1024×1024 patch视野框、删除重选、缩放缩略图、导出/恢复level0坐标JSON。原缩略图保持原样；边界位置自动约束到切片内。坐标导出前检查18个位置齐备；页面无自动持久化，关闭前须导出。`ssl_location_picker.zip`仅含新页面及3张原图，可离线打开。

`build.py` / `build_picker.py`生成当前页面；旧自动选样脚本移为build_automatic_example.py，既有自动patch及旧ZIP只保留历史，不代表用户选择。`crop_selected.py`按导出JSON逐例校验病例、倍率数量、视野尺寸和边界，然后从真实WSI裁图到要求不存在的新输出目录，记录原始选择及hash/provenance。未获得用户坐标前不执行新裁图。验证JS语法、合法选择数据校验及越界拒绝通过；未做浏览器点击验收或用户自选位置真实裁图。

### 2026-12-15 SSL 选点页面图片加载修复

用户反馈缩略图未正常加载。确认三张源PNG存在，选点页原先通过相对路径加载；现build.py/build_picker.py将原PNG以base64 data URI嵌入index.html，显示图及原图保存链接均直接使用内嵌数据，重建ssl_location_picker.zip。倍率/坐标逻辑不变，未生成新取样。验证三张内嵌PNG逐字节与原文件一致并经Pillow解码校验、JS语法检查通过。尝试Firefox headless渲染超时，无成功截图，未宣称浏览器视觉验收完成。此修改消除图片相对路径依赖，编辑器若禁用JS仍须用普通浏览器打开。

### 2026-12-15 SSL 选点页误编辑恢复

用户反馈误改当前index.html；检查发现页面被替换为不完整的旧自动取样标注页。备份误改文件时因系统Python缺少time_ns失败，未保留该误改HTML副本；已通过未改的picker.html及build_picker.py恢复图片内嵌的人工选点页，并同步更新ssl_location_picker.zip。验证3张内嵌图字节一致、初始选点为空、ZIP内页面与当前页面一致及JS语法通过。未改原图、坐标导出文件或执行新裁图；未新增浏览器视觉验证。

### 2026-12-15 SSL 选点页静态图片结构与真实浏览器验证

用户截图显示脚本尾部被作为正文显示且病例区域未生成，不能再归因为单纯图片相对路径。将picker.html/build.py/build_picker.py改为直接生成三个静态section及内嵌PNG，JS仅绑定现有元素、绘制框及导入导出，不再通过含HTML标签的JS模板字符串生成病例视图；脚本未启动时显示明确提示，图片不再依赖脚本执行。index.html与选点ZIP同步重建。普通浏览器为交互验收环境，用户截图中的具体预览器未能直接复现，仍可能禁用脚本。

本次实际使用Playwright及Chromium读取本地HTML，验证3图解码成功、选点计数、10×/20×切换、绘制框、删除、18点导出及重新导入，pageerror为空；禁用JS时仍有3张静态图。browser_verified.png保存真实浏览器截图，browser_check.cjs保存该环境验证脚本（依赖/tmp下临时Playwright与当前Chromium绝对路径，不是通用生产入口）。测试坐标只保存/tmp，未冒称用户选点或执行真实WSI裁图。本轮不再仅以语法检查作为图像可见性证据。

2026-12-15 PathAgent固定test全量终态核查：v13 manifest completed、processed811/unrun0，valid714/invalid97；继承681+本轮130（120valid/10invalid），本轮130个提交标记均与病例身份对应。服务pathagent-virtual-gpu23-v13.service正常退出（ExecMainStatus0、inactive），原PID18124不在，未再次重启。最终Accuracy62/811=7.64488%（invalid计错）、Macro-F1=3.51529%；结果位于Baseline/pathagent_fixed_test_fold0_v1/run_20261214_gpu23_virtual_v13/metrics.json、combined_records.jsonl。此核查为JSON/提交标记/服务终态，不计算内容hash或重新调用模型，不将valid视为预测正确或医学验证。


### 2026-12-15 PathAgent 已有输出格式修复（无重跑）

按用户明确授权，对最终v13的811条combined_records另存派生后处理结果，入口`scripts/repair_pathagent_output_formats.py`，产物位于原运行目录`postprocess_format_repair_20261215_v2/`。原始病例、原始JSON、seal/提交标记、原始回答、原始指标均未覆盖；不调用模型、不读图、不计算内容hash、不启动runner。修复决策只读取原始回答，不使用真值选答案；评分沿用本实验根目录evaluation_labels.jsonl（两例旧OOM记录未内嵌真值，由既有评分清单补足，仅在评分lookup使用，不改旧记录）。

原invalid97中修复74：41例同类别重复JSON（保留第一个完整对象的解释、全部原始回答保留；支持尾部截断重复及重复间</think>）、32例移除额外尾字符、1例原文明确写出“Thus, the label_id is 0.”的自然语言回答结构化，解释保留原文。10例输出互相冲突的类别不选首条或多数票，保留invalid。剩余23例为类别冲突10、PLIP cuDNN初始化失败5、PLIP CUDA计时事件device not ready4、旧GPU OOM2、CUDA unknown error1、PNG写盘ENOSPC1。此前按plip异常首行合并9例为cuDNN的说明已纠正，真实嵌套异常为5+4。

派生指标：valid788、invalid23、correct71/811，Accuracy8.754623921085081%、Macro-F1 3.739763935392886%；invalid仍计错，属于事后格式修复结果，不冒称原始严格解析成绩（原始62/811、invalid97）。输出combined_records/predictions/failures、repair_audit.jsonl、summary.json、metrics.json、validation.json及脚本副本。验证原始指标逐项复现、811身份唯一/顺序保持、原valid714记录逐字段不变、所有原始回答不变、落盘重读及混淆矩阵一致；7项文本规则检查覆盖尾字符、同类重复、冲突拒绝、截断重复、冲突截断拒绝、</think>分隔和任意额外文本拒绝。源码最后的小幅规则补全重放全部真实修复决定一致；无模型效果重测或人工病理复核。


### 2026-12-15 当前十例CONCH零样本组成结果图像汇总

用户要求以图像展示当前实验CONCH zero-shot，读取最新mucosa030_gpu4_20261214_v1实际retrieval/conch_ratio，未混入旧白图实验，也不把DeepSeek补跑称为CONCH新推理。13份任务结果来自7例；按slide_id+patch_id对跨clue重复去重，10155次逐patch输出对应5125个唯一物理patch。锯齿状3140（61.268%）、管状255（4.976%）、绒毛状1730（33.756%）。病例02/05/10实际规划组成任务数0，图中保留并标注未规划，不能记为测量失败或零比例。全部输出5x、已保存分类均complete，锯齿状门控与p_serrated>=0.85一致。

标准matplotlib/PIL生成run/agentflow_conch_summary_20261215/composition_overview.png及svg（逐例比例/数量）、spatial_distribution.png及svg（真实level0 bbox分类空间分布，无伪造WSI底图）、actual_patch_examples.png（每类按patch_id排序取中间项的实际图片示例，不称最佳/真值）。summary.json、case_summary.csv、example_sources.json记录完整ID与来源，render.py可重现，validation.json核对13份计数与预测行一致、去重和比例合法。总体是按patch数加权，并非病例等权平均；比例不是组织面积或诊断置信度。原始模型输出、预测和网页均未改，无模型调用、GPU服务保持关闭。


### 2026-12-16 仅在GPU2启动CONCH服务

用户最终明确仅启动CONCH，已部署agentflow-conch-gpu2-20261216.service，127.0.0.1:18210，CUDA_VISIBLE_DEVICES2、内部cuda:0，工作目录沿用v3_fast/execution及原CONCH权重，CPUQuota200%/Nice10/线程2。health ready、model_load_count1、unit active/MainPID50372。GPU2总占用8638→10643 MiB，本服务新增约2005 MiB，空闲13616 MiB。没有启动VLM、病例推理或变更其他用户进程。状态记录run/agentflow_conch_service_20261216_gpu2/health.json；本次仅服务加载与健康检查，未做新分类/检索推理。


### 2026-12-16 CONCH 三组文本原型余弦对比

按用户提供的两批各12条文本，与当前常驻服务 execution 副本中的 TEMPLATES / SERRATED 旧文本比较，类别顺序统一 tubular、villous、serrated。现有HTTP接口无文本编码输出，因此使用服务同一 patho-r1 环境、同权重与同 execution 的 prototype/tokenize 实现在物理GPU2临时加载模型，未重启或改服务。每条文本L2归一化→类内四条均值→原型L2归一化，直接计算proto@proto.T，新文本不添加模板。真实运行脚本、输入、日志、完整矩阵与三个原型tensor位于 `run/conch_text_prototype_comparison_20261216/`，权重SHA256及环境记录在results.json。

旧文本三对余弦（管/绒、管/锯、绒/锯）为0.356/0.297/0.509，均值0.388；新短语0.314/0.397/0.543，均值0.418；新长句0.671/0.767/0.745，均值0.728。短语相对长句平均降低约0.310，但相对旧运行文本均值增加约0.030，不能声称优于旧文本。用户给出的“污染0.85–0.93、短语0.65–0.80”区间在本次实测不成立；共用上下文与更高相似度一致，但长短两组也改变具体内容，不能单独识别模板因果或判定污染消除。

验证矩阵有限/对称/单位对角线通过，服务调用前后health ready、CUDA_VISIBLE_DEVICES=2、model_load_count=1。临时进程正常结束释放模型；不改生产prompt、配置或旧实验，不运行整片或图像推理，不把文本分离等同分类准确率提升。


### 2026-12-16 精简短语5x mucosa patch真实验证与人工核验图

按用户明确要求仅验证已保存new_short_prototypes.pt，不做文本消融、不改hierarchical.py或其他生产pipeline。全部实验脚本、输入索引、逐patch CSV、病例与组统计、summary_report.md、gallery.html及54张PNG位于 `run/conch_concise_phrase_visual_val_20261216/`；主文档仅记录维护状态，不新建平行项目说明。

固定fold0 test_real_names.csv与现有architecture_baselines/first10 mucosa产物按真实WSI路径匹配，要求WSI/maps/retained 5x坐标齐全及mucosa coverage>=0.30，seed42、排序后Python random.sample。TA/TAD、TVA/TVAD、SSL/SSLD、TSA/TSAD合并抽样，保留原始标签；IP解释为炎性息肉。可用数量TA12/TVA6/SSL7/HP23/TSA1/IP9，实际4/4/4/3/1/2，共18例5311个全部QC patch；TSA不足3例取全部。该可用产物子集不是随机覆盖完整811例，旧mucosa不冒称当前Stage0选块产物；QC为mask coverage，未宣称额外人工染色/模糊质量审核。

CPU完成前两例（277patch），期间一个交互进程收143终止，未提交病例无结果复用；随后仅本实验改用独立CPU批次。用户明确授权GPU2剩余资源后，停止本实验CPU批次，GPU2独立加载同权重完成其余16例，已有CSV跳过；无重启或中断既有服务。全部FP32、official preprocess、encode_image proj_contrast=True/normalize=True，加载冻结三类单位原型，exp(logit_scale)=56.3476944。主图和主比例纯三类argmax；p_serrated>=.85规则仅额外CSV列，不出图或作为旧文本消融。每例保存相似度、概率、q_vil_2way、max_prob、坐标；硬比值零分母为空并记录TV有效patch数，soft对所有QC patch平均。

病例等权serrated比例均值TA98.30%、TVA73.06%、SSL91.12%、HP87.00%、TSA89.24%、IP85.58%。硬V/(T+V)均值依次66.67%(3有效例)、75.42%、65.00%、83.33%、64.86%、66.67%；soft依次61.14%、76.19%、62.24%、53.42%、39.50%、69.12%。TA有1例TV分母0，其余TA仅1/6/4个TV patch。硬比值>=25%为TA2/3、TVA4/4，soft两组均4/4。存在强serrated偏向，SSL/HP并未高于TA，不能宣称25%阈值区分成功或文本分离转化为图像性能改善。TVA57.5%–85.0%锯齿预测需人工核验，slide GT不等于每个patch真值。未报告patch准确率、临床诊断性能或统计显著性。

验证：18病例全部5311行patch ID/坐标和QC来源对应、有限归一化概率、logit_scale重算softmax、argmax、二类soft概率、汇总数量通过；18 maps含非空mucosa与同形valid mask；54 PNG解码通过，抽看首例对比及全部病例联系图。gallery为静态相对图片链接，未做浏览器交互验收或人工病理判读。已有生产文件变更保留，关键源码运行中hash不变；服务结束health ready/model_load_count1，独立推理进程正常退出释放显存。summary_report记录完整分组均值/中位数/范围与逐例图索引。


### 2026-12-17 精简短语严格80%锯齿门控比例重算

按用户要求从原18例5311个patch CSV直接重算，严格p_serrated>0.80判serrated，否则按p_tubular/p_villous较大者（二者相等取tubular），不重新softmax或排除patch。恰好等于0.80的patch为0。独立脚本与逐例/分组CSV、summary.json保存在 `run/conch_concise_phrase_visual_val_20261216/gate080_20261217/`。原argmax图像、CSV与gallery均未覆盖，未调用模型或更改生产代码/服务。

病例等权T/V/S均值：TA8.10/8.22/83.68%、TVA11.61/26.28/62.10%、SSL7.14/5.09/87.77%、HP4.76/8.91/86.32%、TSA10.47/9.59/79.94%、IP7.14/9.13/83.73%；硬V/(T+V)均值75.00/76.83/64.97/83.33/47.83/66.67%。全部patch加权279管状/1134绒毛/3898锯齿，5.25/21.35/73.39%，总体V/(T+V)=80.25%。验证18例原分母保持、各类计数和5311通过。此为同套文本保存概率的阈值后处理，不是新文本消融或patch真值准确率；TA仍高锯齿且TA/TVA硬绒毛比例相近，不说明门控解决类别混淆。原画廊仍为三类argmax。


### 2026-12-17 全量已知5x CONCH缓存只读统计与覆盖边界

按用户要求只读现有数据/权重，不改生产pipeline、不调用服务或模型forward、不重提特征、无GPU推理，全部脚本/统计/图在 `run/conch_5x_svillous_full_audit_20261217/`。inventory记录已知run/projects/shared/cache及挂载特征、Baseline等检索范围；不宣称覆盖未挂载/未知存储。主文档记录维护状态，audit_report.md是本次用户要求的运行产物。

人口元信息4054例，fold0 train2432/val811/test811，逐ID与冻结split相同。11类原标签保留并按用户指定合并，source取真实scanner hp/yx（2446/1608），不能将其直接等同中心因果。大批量5x缓存是UNI，不能替代CONCH。发现兼容CONCH缓存仅pilot10共10例239patch（覆盖0.247%，跳过4044）：train2、val5、test3，全yx；TA1、HP4、SSL1、IP4，无TVA及其他标签。full_case_metrics.csv只含这10例，coverage_all_cases记录完整4054例及跳过原因，coverage_counts包含split/source/诊断计数。

缓存512维但embedding_semantics=pre_projection_unnormalized、proj_contrast=false，不能直接与文本点积。按安装CONCH源码VisualModel.forward_no_head/forward一致关系，只读checkpoint的visual.proj_contrast，features@projection后L2 normalize再乘已保存new_short_prototypes.T，logit_scale=56.3476944。核验缓存hash、同权重身份、索引行数、5x与mucosa>=0.30，原缓存AMP/float16单独说明。没有额外编码器前向。

主缓存集没有TVA，TA-vs-TVA各指标总体/各split与来源/大小分层AUROC均为NA；没有hp不能估计跨来源偏移，异型增生组缺失也为NA。锯齿正类SSL+HP仅5例、负类仅1TA，均值/P90 AUROC .600/.200，不足以判断全量有效或无效。

为利用已有信息，原18例同精简文本保存分数另放supplementary_prior18_case_metrics.csv，不与缓存主集混成大样本或独立复现。原test TA4/TVA4：mean/p75/p90/p95 s_villous AUROC1.000，mean_s_tubular .8125、delta .8125、soft .750。hp组TA2/TVA2均值s_villous/delta/soft均1.000；yx组对应1.000/.750/.500；>100patch子集对应1.000/.750/.750。分位数AUC1导致bootstrap区间[1,1]仅经验样本退化，不代表无泛化不确定性或显著优于其他指标。

补充18例同病种hp-yx均值偏移：TA tubular -.0937/villous -.0234，TVA tubular -.0663/villous +.0610，不能断言villous普遍来源稳定。patch数与mean_s_villous相关全18例rho .294/p .237，P90 rho .559/p .0159（未校正）；TA与TVA组内mean相关-1/+1，但n4精确双侧排列p均.0833，不能将SciPy渐近0误作显著。补充锯齿均值/P90 AUC .411/.536、均值95%CI .125–.732，尚不足以证明大样本无正向判别力。

统计：metrics_summary包括固定正向AUROC、2000次病例分层bootstrap seed42、AP、均值/中位数/IQR；没有test阈值拟合、偏置校准或Prompt消融。source_offsets、size_correlations（小n<=8精确排列p）、dysplasia_confounding、diagnosis_overlap（同split TVA IQR描述区间、另n>=30）、boundary_cases全部保存。只有1张2×2图，明确标题为原18例补充，非大样本结果；无批量病例图。验证10/18例唯一身份、239/5311patch、人口与跳过计数、分位数顺序/soft范围/均值差、AUROC配对秩公式与sklearn含ties一致、图像解码及视觉抽看通过。缓存可用性不足是本任务实质边界，未补齐缺失病例。


### 2026-12-18 仅在GPU4启动PathReasoner VLM

用户明确仅启动GPU4的VLM，已启动agentflow-pathreasoner-gpu4-20261218.service，127.0.0.1:18211，CUDA_VISIBLE_DEVICES4、内部cuda:0，MainPID70114，health ready/model_load_count1/completed_requests0，加载约173.2秒。沿用原Qwen2.5-VL-7B+PathReasoner LoRA、v3_fast/execution及AGENTFLOW_FAST_RUN身份配置，CPUQuota200%/Nice10/线程2。因GPU4已有约3942MiB其他占用，在独立model_payload.json设置allow_shared_gpu=true；未改变权重/精度/推理参数或停止其他任务。启动后GPU4总占用21077MiB、空闲3182MiB。本次未启动病例推理，GPU2上的既有CONCH服务未改。状态与本次payload保存在run/agentflow_vlm_service_20261218_gpu4/。


### 2026-12-19 PathAgent 剩余23例授权重试（GPU 0、1）

用户明确要求在GPU0/1完成格式修复后剩余23例，覆盖这些病例此前“不重跑”的约束，仅限这23例。新增入口scripts/run_pathagent_retry23.py及设备探针probe_pathagent_retry01.py，复用原virtual runner模型、prompt、生成预算、batch4、流水线及PNG不落盘策略，无新内容hash。独立目录run_20261219_gpu01_retry23_v14/和根目录planned_gpu01_retry23_v14.json，retained_records.jsonl保留788例，retry_selection.json冻结23例身份及原派生来源；10例类别冲突和13例运行失败全部重试，原始病例、失败及格式修复产物不覆盖。合并结果811例去重，重试提交替代这23例旧invalid，其他788例保留；这属于用户授权的追加推理，不能冒称原始单次实验成绩。

设备物理GPU0 UUID a0c9596b-19ab-8510-9023-662f242ea569→逻辑cuda:0（Qwen/PLIP）；物理GPU1 UUID 8b432209-1712-9ece-7ca4-562008a15fc1→逻辑cuda:1（Patho），各24GiB、90%进程预算。启动前nvidia-smi两卡各占12MiB，NVML/CUDA UUID与PCI探针通过。服务pathagent-retry23-gpu01-v14.service，启动时Python PID26901，resume.sh及console.log位于新目录。语法、788+23唯一/互斥/覆盖固定811身份及继承指标装配通过；启动观察为loading，尚未宣称容量门槛、开发闭环或首例新提交通过。继续后台执行，不安排持续监测。


### 2026-12-19 Stage2与Stage5 Chief切换thinking mode

用户要求Stage2鉴别规划和Stage5 Chief评估启用thinking。四份维护中的runtime YAML planner.thinking_type改enabled、reasoning_effort改high；Stage5目标Chief、evidence Chief及最终融合/解释复用该backend，自动采用thinking。factory/bootstrap/service缺省规划模式及独立Stage2 CLI同步enabled，CLI/API允许显式enabled/disabled及low/high/max effort。片段分类build_classifier及orchestrator后备分类器保持独立disabled实例，结构化缺省亦仍disabled，不扩展此次范围到所有文本调用。

transport移除强制disabled策略，按实例配置发送thinking与有效effort，thinking时不发送无效temperature；disabled不发送effort。API返回reasoning_content仅保存于metadata/完整HTTP响应，正式JSON仍只解析content。每次http_request及generation_policy记录实际模式；公共策略版本改agentflow_deepseek_configurable_thinking_v2，Runtime指纹增加Chief实际generation_policy，以区分旧策略及不同模式。原模型deepseek-flash、prompt、生成预算、JSON/schema及历史产物不改。

接口依据官方https://api-docs.deepseek.com/guides/thinking_mode：thinking.type enabled/disabled，effort low/high/max、缺省high，thinking下temperature无效。web工具路由404后通过只读官方HTTP取回200核对，未发送模型请求或读取凭证内容。验证新增unittest模拟真实HTTP正文/请求审计、effort、content与reasoning分离、凭证不落盘及四份配置；连同Stage2/融合相关回归共58项通过，源码编译通过。既有pytest thinking测试改为配置策略预期，但本次未运行pytest完整集或真实DeepSeek/GPU。未重启常驻进程；新配置由新建或重载的runtime生效，既有实例不会原地变更。thinking预算与截断/耗时需后续真实实验验证，不宣称医学效果提升。


### 2026-12-20 Partial clue VLM选择题格式对照计划（十例，已被下述v2替代）

**范围与已完成准备。** 用户要求规划如何测试选择题形式是否适用于目前生成的partial clue，限定此前同10例。固定20261215 absence_significance run原始parsed_plan中的23条partial clue、92选项，不以当前新prompt重新生成，不纳入7条global或独立Dysplasia。清单含21条20×、2条10×；8条clue原选项使用OPT_H3。原ID只作为私有映射，统一转换为随机A–D后不把OPT_H3当模型格式错误，仍需评估选项内容是否互斥/完整。所有旧产物保留。

**图像固定。** 从 `agentflow_first10_research_mucosa030_gpu4_20261214_v1` 各病例已有patch_set中按实际case/magnification去重，不按旧clue_id绑定新clue。每个case×倍率固定5图：seed42确定首图，再按WSI中心坐标最远点扩充以减少空间重复；共11组、55张唯一图像，形成23×5=115个clue–image配对。所选55张实际PNG存在且逐字节SHA256与来源manifest相同。它们来自旧任务检索池，是固定图像格式试验，不能冒称新clue检索Top5或全片代表性取样。后续只有格式通过，才另做当前clue定向检索的接入试验。

**对照设计与调用预算。** 同一Qwen2.5-VL-7B+PathReasoner-R1 LoRA、processor、精度和1200输出上限，do_sample=false、seed42、每次单图/新messages/无跨调用KV或答案复用；所有分支只共享已知colorectal部位和实际倍率。A为旧十例生产B版site-only中性自由描述（55次，每个物理图一次，prompt快照保留）；B为中性目标问题+地标要求的开放描述（115次）；C为与B完全相同问题+随机A–D选项的结构化选择（115次）；C-order为同一图/问题/选项内容但每个选项均换显示位置（115次，选择映射回原始选项后比较）。总计400次，先在00b3d121 C02、01976267 C01、04924455 C02各2图做24次技术冒烟，计入400次，不因分阶段重复计费/运行。顺序按seed交错，原始失败进入分母，不用有限修复后的答案替代首轮记录。

**盲法与题目质量。** VLM不见H1/H2/H3、OPT_H1/H2/H3、category、supports/opposes、absence_significance、诊断/MIL/排名/真值、CONCH分数、病例文件名文本或其他图输出。仅见单图、倍率、部位、中性问题/所需地标，以及C分支的choice_id+visual_text。B与C控制相同问题与地标，C对B衡量选择题效果，A仅提供生产自由描述参照，避免把“提供了问题”的收益算为选择题收益。23套题先在不看模型输出的条件下人工核对中性化、互斥性、完整性和局部范围；初步词面检查4套存在需复核的诊断性术语，词面命中不构成自动判错或病理判断。原选项内容在看模型结果后不得为凑通过改写；必要修改作为单独版本的派生题目留diff，原始题目与修订题目结果分开统计。

**回答合同与不可评估。** C输出landmarks_evaluable（yes/partial/no）、fit_status（single_match/multiple_match/none_match/unassessable）、selected_choice_id、candidate_choice_ids、简短visible_findings及limitations。保留原不可评估选项；multiple_match/none_match作为结构性拒答，不强迫四选一，也不混为“地标不可见”。只有单一匹配时选唯一ID，地标不足选择escape而不是把未见解释为阴性；所有选择由代码根据私有映射还原，不能由VLM生成假设极性。输出不进入Stage5或修改现有evidence ledger，本轮不调用DeepSeek。

**人工参考与指标。** 115配对在看VLM答案前由两名独立病理阅片者标记地标可评估性、单/多/无匹配及可接受选项，分歧复核；原病例分类GT、自由描述VLM结果和现有DeepSeek关系都不是patch真值。若无人完成图像参考，只能报告格式/稳定性，不能报告正确率。首轮JSON可解析率、choice映射合法率、换序后原选项一致率、人工唯一可答项一致率、不可评估召回/误拒答、multi/no-match识别、幻觉/越界阴性、与B开放描述相比的质量、单次输出token及耗时分别统计。病例内多个任务复用图像是相关数据；同时报原始分子/分母及病例macro，不把115配对视为115独立病例，不宣称统计显著性或临床泛化。

**预设工程门槛（候选，不是医学阈值）。** 首轮合法JSON>=98%、choice还原100%、换序一致率>=90%；人工唯一可答项一致率目标>=80%，相对B同问题开放描述下降不超过5个百分点；地标不可评估召回目标>=85%、误拒答<=15%。不可评估参考样本不足10项时该指标记unavailable，不宣称通过；整体稳定也不能用“全部逃逸到不可评估”凑通过。出现地标不足却强判阴性逐条复核。所有质量与稳定性检查后再决定是否扩大到新的定向检索或接入生产，不凭模型自述confidence宣布成功。

**产物与实现边界。** 计划目录含protocol.json、cases/tasks/query/image清单、400条planned_schedule（24条pilot）、原source文件hash、baseline prompt/context快照、115行未填写reference_review_template.jsonl及盲法request_example.json。当前neutral_question/题目复核/人工参考均pending；这些是待执行计划而非已发请求。现有runner用户文本固定且生产独立观察解析器不接受JSON，实际试验需独立实验输入/JSON解析路径并复用原模型加载/LoRA验证，不能直接冒用生产describe_task；未改生产代码、配置或运行prompt。执行前冻结模型/runner身份并确认可用GPU，不启动/重启或占用共享服务作为本次计划动作。已知10例属于此前已暴露test探索子集，不是新的独立测试集。

**离线验证。** 23任务/92选项、55文件hash、115配对、400排程及24条pilot数量核对通过；显示选项仅choice_id/visual_text且换序后每个原选项位置改变；所有来源JSON前后hash不变。model/API/GPU调用均为0，未进行病理人工判读、真实VLM、CONCH新检索或Stage5评估，没有速度/正确率结果。该README为唯一维护计划说明，未新增平行Markdown方案。


### 2026-12-20 v2：既有partial clue经CONCH检索到两组VLM选择题的计划

用户将范围收敛为“只做选择题和选项换序，并从已有十例partial clue一路走通CONCH retrieval及后续VLM”。本节取代此前四组/400次固定历史图的计划；旧计划文件保留，不执行。新计划目录 [agentflow_partial_clue_conch_mcq_plan_20261220_v2](../../run/agentflow_partial_clue_conch_mcq_plan_20261220_v2/) 含protocol、cases、23条retrieval_tasks、最多230条paired VLM planned schedule、source hashes及离线检查。仅规划，不运行模型。

**输入与范围。** 冻结absence_significance十例run的原parsed_plan，取23条partial（21条20×、2条10×）、92原选项，不再生成Stage2、不取global ratio或Dysplasia、不执行Stage5/DeepSeek。每例沿用原WSI、Mucosa产物及候选/QC口径，已只读确认10例原WSI与Mucosa目录存在，源候选池均有足够10×/20× QC候选；未读取真值。历史serial-section过滤/回退状态按原candidate_pool记录标注，不暗中切换新mask或启动Stage0/Mucosa模型。不是从先前保存的Top5中抽图。

**CONCH完整检索。** 对每条clue以其原retrieval_description（不加入选项、诊断、极性）查询整组同病例/兼容scope、同倍率且QC通过的候选；用现有rank_focal_candidates→rank_focal_presence和conch_cosine_v1真实评分。准备对应WSI物理裁图，核对坐标、实际倍率、图像hash；如复用图像/CONCH特征，必须匹配图像内容、模型、processor、投影及归一化语义，当前query仍重新打分排名，不借用旧query排名。相同病例×倍率的图像编码可共享，23个检索任务不等同23次image forward或网络请求。按cosine降序、roi_id解同分，用现有图像/坐标去重及重叠审计选最多5图。保存完整候选分数/排除理由/Top5坐标倍率hash/query hash；不换倍率、不使用quality-only假检索、不以旧Top5填空。候选只有1–4图时保留实际shortfall；0图记检索失败、不调用该clue的VLM，失败仍计23任务覆盖率。

**两组VLM。** 每条检索完成后冻结selected_patches，两组共用相同图像字节、目标中性问题、必要地标、模型、种子与参数；唯一变量为选项显示位置与对应A–D映射。每张图逐次独立推理、不跨图对话/KV/答案复用。固定Qwen2.5-VL-7B+PathReasoner-R1 LoRA、do_sample=false、seed42、1200输出上限、known colorectal site及实际倍率。原OPT_H1/H2/H3、category、supports/opposes、absence_significance、候选诊断/MIL/排名/真值、检索分数全部不进入VLM语言输入；仅显示中性问题/地标及A–D+visual_text。两组输出还原到原选项后比较，不直接比较A/B/C/D字母。原OPT_H3通过私有映射保留，不因ID名称排除任务；词面诊断泄漏、选项重叠/缺项在模型运行前复核，必要改写需独立版本与diff，不在看结果后改题。

**回答与结果链。** 输出landmarks_evaluable、fit_status（single_match/multiple_match/none_match/unassessable）、selected_choice_id、candidate_choice_ids、短visible_findings及limitations。保留不可评估选项；多匹配/无匹配可结构化拒答，不强迫选择，不把缺地标当阴性。代码依私有映射还原原option_id和既有选项极性/文本，形成selected_option_detail供审核，未知/缺失选择不补造证据。每项可追溯source plan/clue→query→candidate score→physical patch→两组请求/原文→选项还原；本轮止于VLM结果与审计画廊，不进入最终融合。现有生产runner的user_text固定且独立描述解析不接受MCQ JSON，需要独立实验输入/解析适配并复用原模型加载/LoRA验证，不改变生产自然描述模式。

**顺序与预算。** 先对00b3d121 C02、01976267 C01、04924455 C02三类代表任务执行真实CONCH检索，使用前2个实际命中各跑两组，共最多12次VLM技术冒烟。输入/来源/倍率/解析/映射验证通过后，完成剩余20条检索及所有已冻结Top5上的两组推理；冒烟结果计入最多230次，不重跑已完成配对。实际调用数=2×所有clue实际检索图数，只有全部23条各满5图才是230；独特物理图数由检索后hash去重统计，不预设为55。不同clue可检索同图，同图不同问题仍独立样本但统计上相关。按组/病例交错运行，严格记录首轮失败与配对失败，不删失败项抬高稳定性。执行前确认可用GPU与服务身份，不重启共享服务。本次规划未分配GPU或启动任务。

**评价与交付。** 检索层报告23条成功/shortfall/失败、同倍率/病例/hash一致性、候选QC和Top5地标/相关性；VLM层报告首轮JSON率、选项映射合法率、还原后换序一致率（全部配对及可评估配对分别报）、不可评估/多匹配/无匹配、无依据形态/阴性、耗时与token。原始分子分母和病例macro并列；人工阅片参考存在时另报选择正确率、地标不可评估召回/误拒答，不以slide GT或模型自述当patch真值。候选工程目标：图像/病例/倍率/choice身份100%、JSON>=98%、换序一致率>=90%；人工唯一可答项一致率目标>=80%，不可评估召回>=85%、误拒答<=15%，参考不足10个不可评估项时记unavailable。高一致不能由全部选escape凑通过。取消自由回答对照后不再评价“优于自由描述”，不报告诊断性能。交付gallery按病例/clue展示query、Top5/排名、两组选项与原始回答、还原结果、地标判定及差异；protocol、检索全量score、raw/parsed/审计、汇总分别落盘。

**当前验证状态。** 10病例、23任务、92源选项、最多115配对/230排程和12条pilot条目核对通过；每对排程仅mcq/mcq_reordered两组，选项显示仅choice_id/visual_text，换序改变各原选项位置，原JSON hash不变。WSI/Mucosa及请求倍率候选存在性检查通过。Top5尚未检索，所以实际image_path/hash仍为空，不能把planned slots当实际图像。CONCH/VLM/API调用均0，无真实推理、人工病理验收或Stage5结果。


### 2026-12-20 两组CONCH→VLM实验启动与技术冒烟

用户明确要求执行v2计划，并提供GPU2 CONCH及GPU4 VLM。只读health和进程CUDA_VISIBLE_DEVICES确认实际服务为127.0.0.1:18210/GPU2及18211/GPU4，model_load_count均1，VLM输出根允许项目run目录；未重启服务或加载新模型。新目录run/agentflow_partial_clue_conch_mcq_20261220_v1，冻结23条partial与原候选池，沿用同病例/倍率历史物理裁图，经sidecar坐标/实际倍率/mpp/hash/可读性验证后重新发送当前query到CONCH；非复用旧排名或仅在旧Top5中抽样。全候选mask QC口径与历史serial fallback保持，不做新Mucosa/Stage0。

输入在模型调用前做明确词面盲化：题目/选项中的adenomatous→glandular、dysplastic→atypical、dysplasia→epithelial atypia、去除neoplastic及三条定义中的HP/SSL/TA诊断缩写，逐项before/after保存inputs/visible_text_derivation.json；不改冻结原计划、检索词或选项极性，不声称由病理专家完成语义复核。调用现有runner的per-sample system_prompt放入中性问题/地标/随机A–D，user_text仍是部位/倍率；独立实验直接解析原始JSON，不经过生产自然描述解析器，无生产源码/prompt变更。

初始严格检查器把unassessable+null视为错误，前8次中2条由此被拒；对应raw/请求/初始结果及检查器完整保留。按v2计划允许A–D或null的安全拒答语义对齐检查器，缺少选项时绝不补造escape选择；同时单列“请求要求显式escape编号但模型返回null”的prompt格式偏差。不修改已发送/后续prompt，不重复已完成推理；已有8条只重新解析。完成第三个任务后共12次技术冒烟，来源/JSON可用及配对映射通过，进入全量；换序不一致和显式选项缺失均保留统计，不宣称全部格式/质量门槛通过。

现有用户VLM服务逐次adapter_validation为skipped_by_user，未验证392/392张量，运行沿用已加载实例并明确记录此边界；不能以model_load_count或identity文件hash代替有效LoRA权重核验。当前未完成全量，后续结果以completion/summary/validation为准。已保存全量检索batch请求/HTTP响应、VLM逐批请求与逐图raw/audit、source option映射、对照画廊。没有人工图像金标准，准确率不可用。


### 2026-12-20 两组CONCH→VLM十例全量完成

新运行agentflow_partial_clue_conch_mcq_20261220_v1已完成。23/23条partial均对冻结候选池重新执行当前query的conch_cosine_v1，47372个candidate-query评分、753次CONCH HTTP批次，统一CONCH checkpoint身份；每条5图，共115个配对、115张不同图像。旧物理裁图经坐标/mpp/倍率/来源/hash/readability核对后复用，未复用旧排名或声称新WSI提取；缓存CONCH embeddings未复用，图像按各query重新编码。原候选/QC/serial fallback口径保留，无Stage0/Mucosa/Stage2或DeepSeek模型调用。

GPU4既有模型共26次HTTP批次、230次实际generate（含12次冒烟），没有重试或额外生成；早期8条只在检查器对齐后重新解析。原始JSON输出230/230可解析并满足允许unassessable空选择的运行合同，22420 completion tokens。106条fit_status=unassessable均返回null，未按更严格请求文本显式选escape编号；这106条作为prompt格式偏差保留，strict_prompt_format_rate=53.91%，不补造选项，不以结构性拒答当负性观察。124条单选有实际字母，按私有映射还原；multiple/none输出为0。

115配对中95一致（82.61%），病例macro83.33%，低于预设候选90%目标。52对均为模型报告可评估的单选，52/52原选项相同；43对均不可评估；20对一侧单选另一侧不可评估。全部不一致均发生在回答/拒答状态，未出现两次均单选却选不同形态的配对。地标枚举一致率92.17%。模型报告的地标可评估性不是人工图像标签；无人工参考、无准确率/召回率或医学性能结论，不能以条件单选一致100%替代整体82.61%。

完整源码/输入/词面中性化diff、检索全候选排名与HTTP请求响应、VLM每批request/jobs与每图raw/audit、source选项还原、results.csv、pair_comparison、summary、validation及静态对照画廊均保留。画廊23任务/115图/230回答，图片按hash原样复制，可点开；模型原文链接与检索审计可逐项追溯。生产自然描述/最终融合路径、prompt和配置未修改；新实验脚本在run目录。

最终离线核对：20份来源JSON hash不变、115图真实WSI路径/病例/bbox/倍率/hash正确、候选排名人口/排序及统一模型身份、实际VLM rendered/system prompt无私有H/OPT/极性信息、seed42/do_sample=false/1200预算、单图与fresh context、230唯一job/原选项还原、115复制PNG hash/解码及全部相对链接通过，validation errors为空。前后服务均ready、model_load_count1，VLM pid/model_identity相同且completed_requests增加26；未重启服务。230次adapter_validation均skipped_by_user，未做392/392有效LoRA张量校验，保留其真实性边界。浏览器视觉验收及病理人工判读未进行。

结论为链路可运行，但当前选择题整体换序稳定性未达候选目标；不能凭这次结果宣布适合自动证据接受。后续若优化不可评估/显式escape合同或题目设计，应另建版本，不能改写本次原文或为提高指标补跑。本次不添加自由描述对照或Stage5评分。

### 2026-12-20 十例解剖地标检索与历史 ROI 上下文配对方案（仅设计）

Stage 3 增加[实验 A](#landmark-retrieval-pilot)六地标与同倍率对照，Stage 4 增加[实验 B](#paired-context-pilot)旧 ROI 单图/双图提示与评估设计。离线核对十例 WSI 路径存在，候选元数据均含 MorphologyReviewer 可用的 5×、10×、20× 条目，未重新执行 QC。23 条历史任务恰好各映射一次，旧检索结果 115 个不同图片 SHA-256 与画廊原图逐一相符。按方案预计 70 对 5×/20×、35 对 10×/20×、10 对 5×/10×（context/detail）。尚未读取 WSI 新视野、实现双图适配、执行新模型推理或取得人工标注。生产 prompt、配置和历史结果均保持原样。

### 2026-12-20 实验 A 改为单组地标检索与全景人工阅片（仅设计）

取消 A0 随机取样和 A2 旧形态查询对照，取代上一条记录中实验 A 的对照设计。保留十例六地标共 60 次排名、最多 300 个展示位。补充原始 WSI 全景、ROI 定位框与原图联动及配准验收。实验 B 仍只使用上次的 115 个 ROI。本次仅修订方案，尚未运行检索或生成页面。


### 2026-12-20 PathAgent 当前结束后指定三例再重试

用户明确授权等待v14剩余4例结束后再重跑当前3例类别冲突病例：Adenoma_hp::00b3d121-dcf1-42a8-8f3b-ec6bbee24538、35440e52-f00f-4ac4-8172-8657ccd44ff1、4b8e6d2a-41f4-488a-9294-40d8be2b17db。新增queue_pathagent_retry3.py：后台每30秒检查父manifest完成811/811、23新提交且父服务退出，冻结父最终记录后保留其余808例（包括其中可能的invalid），仅三例新增一次推理；父异常退出则停止，不擅自接管未完成病例。队列服务pathagent-queued-retry3-gpu01-v15.service，输出run_20261220_gpu01_retry3_v15，queue_status.json记录等待/启动/退出状态。run_pathagent_retry_selected.py由既有retry23入口参数化继承数量，不修改正在运行的v14脚本；原设备映射、模型/预算、batch4及门槛保留，父结果不覆盖，不计算新hash。syntax/三例唯一集合检查通过，启动验证为waiting_for_parent，尚未启动这3例模型推理或宣称重试完成；仅依赖等待任务，不新增持续状态汇报。

### 2026-12-20 十例 A/B 真实运行启动（进行中，未验收）

[Stage 3 实验 A](../../run/agentflow_landmark_retrieval_20261220_v1/index.html) 已复用 GPU2 18210 CONCH 执行单组 60 项排名，首 21 项完成，十例全景已生成，坐标联动画廊支持导出人工评价。未进行人工地标判读。[Stage 4 实验 B](../../run/agentflow_paired_context_20261220_v1/index.html) 已核对 115 组旧图及上下文共 345 张 PNG，中心误差 0。用户授权下 GPU4 18211 临时切换同模型双图实验服务，六类 12 次冒烟通过图片送达、视觉 token 与 EOS 检查，已有 36/230 次真实生成。沿用原服务 LoRA 校验跳过设置。原答含 JSON 围栏和部分裸属性值，assess.py 保留原文并区分缺失引用，规则冲突仅为内部一致性指标。两个页面已浏览器初检。refresh.py 负责更新画廊和统计，monitor_restore.py 在 B 完成后按原启动参数恢复服务并比对身份。按用户指示停止人工持续监测，最终数量、恢复状态及形态准确性尚未验证。生产配置和历史实验未修改。

### 2026-12-20 13:14 十例 A/B 断点续跑

约 03:04 后两个客户端、画廊刷新和恢复监视均已退出，GPU2 与 GPU4 实验服务仍 ready，退出原因未确认。核对 A 23/60、B 67/230 份已完成审计，手动刷新两页。A 第 24 项中断批次另存 interrupted_task_24 后从该项开始，B 跳过已完成请求，第 67 条已有 verified 审计。改由 systemd 用户单元 agentflow-resume-{a,b,refresh,restore}-20261220 分别执行检索、生成、页面刷新、完成后恢复原 GPU4 服务。原有数据、提示与组别不变。仍待全量和恢复验收。


### 2026-12-20 PathAgent v15最终三例输出格式后处理

按用户授权仅处理v15最终invalid3的既有raw_final_response，无重跑。使用scripts/repair_pathagent_output_formats.py另存run_20261220_gpu01_retry3_v15/postprocess_format_repair_20261220_v1：bb667806-4579-4ca2-a471-af97dbf352c1的4个完整JSON均为类别0，保留首个对象解释和全部原始回答，修复为valid。a852361b-6702-4e2f-8ed2-3b2353f23d42与00b3d121-dcf1-42a8-8f3b-ec6bbee24538均列出0–10互相冲突的类别，无法通过格式处理唯一选定，仍invalid。原文件不覆盖，不调用模型、不计算hash。修复后valid809/invalid2，Accuracy74/811=9.124537607891492%、Macro-F1=3.7763324963099594%，剩余invalid计错；属于多轮授权重试及格式后处理后的派生成绩。原指标复现、身份去重、原valid记录/原始回答不变、落盘重读与指标一致检查通过；产物含逐例repair_audit、failures、metrics、summary及脚本副本。


### 2026-12-20 PathAgent 剩余两例 GPU1/3 授权重试

用户要求重启服务重跑最后invalid2，新增独立目录run_20261220_gpu13_retry2_v16及planned_gpu13_retry2_v16.json。以v15/postprocess_format_repair_20261220_v1/combined_records.jsonl为继承源，保留valid809，仅重跑Adenoma_hp::a852361b-6702-4e2f-8ed2-3b2353f23d42、Adenoma_hp::00b3d121-dcf1-42a8-8f3b-ec6bbee24538，每例本轮一次。旧结果不覆盖，不做新hash；模型、prompt、budget1024、batch4、病例串行、PNG不落盘与开发门槛沿用retry_selected入口。

物理GPU1 UUID8b432209-1712-9ece-7ca4-562008a15fc1映射逻辑cuda:0运行Qwen/PLIP，GPU3 UUID8787a2a8-04b1-6a05-434d-30817a9f3473映射cuda:1运行Patho，各24GiB、启动查询各用12MiB。probe_pathagent_retry01.py增加PATHAGENT_PHYSICAL_GPU_INDICES参数（默认仍[0,1]，本轮[1,3]），使NVML记录与授权物理卡一致；CUDA UUID仍按plan强制核对。人口811唯一、809+2严格集合及4张工程图路径检查通过，服务pathagent-retry2-gpu13-v16.service已提交后台启动；真实门槛及首例结果以startup/manifest落盘为准，不宣称重试成功或提高准确率。resume.sh及console.log位于新运行目录，不设置持续监测。


### 2026-12-21 十例 A/B 最终进度核验

12 月 20 日续跑完成。[A 画廊](../../run/agentflow_landmark_retrieval_20261220_v1/index.html) 60/60，300 个展示位、284 个不同图片哈希，画廊数据校验无报错，人工定位评价待做。[B 画廊](../../run/agentflow_paired_context_20261220_v1/index.html) 230/230 verified，单图和双图各 115 次。按 assess.py 去围栏并允许仅返回属性值（42 条记录涉及裸值，保留缺失证据标记），222 条可解析，8 条未通过检查，107 对共 467 个属性纳入[配对汇总](../../run/agentflow_paired_context_20261220_v1/summary.csv)。单图与双图确定判断 240/390，其中必要地标或引用冲突分别 57 和 143，完整长轴组贡献 17 和 86。此为模型内部一致性检查，不代表医学准确率。12 月 20 日 13:56 GPU4 原服务恢复，复核时原单元 active、实验单元 inactive，实时 health 与恢复记录、原模型身份一致。

### 2026-12-21 十例离线画廊打包

[离线入口](../../run/agentflow_offline_20261221/AgentFlow/index.html) 同目录上一级提供 AgentFlow.zip、A_CONCH.zip 和 B_VLM.zip。全部 ZIP 已通过完整性检查，合包解压后两个阅片页已用本地 Chromium 打开并核对首屏渲染。包内保留结果图片及页面链接的模型原文、审计和表格，不含 WSI 原文件、模型权重或浏览器本地评价。生产流程未变。

### 2026-12-21 实验 A 原图复用 B1 真实运行启动

新增 run/agentflow_landmark_b1_20261221_v1，300 组共 900 张 PNG 核验通过，中心误差 0，无越界。GPU0 初始缺少快照环境变量，修正后按用户要求在加载中停止，未生成。GPU4 原接口仅接收单图，临时切换同端口的双图兼容服务，重载相同权重。物理设备 4、原服务与实验模型身份已核对，沿用旧执行快照，未另做 LoRA 张量有效性验证。六地标首批各一项全部 verified 并可解析，图像网格按 36×36、18×18 排列，405 视觉 token。页面已做首屏检查。systemd 用户单元 agentflow-landmark-b1-client-20261221 驱动全量，退出后执行 restore.py 恢复原服务。尚未确认全量、打包和恢复完成，未做病理人工评价。

### 2026-12-21 13:21 实验 A 原图 B1 暂停

按用户要求停止提交，已发出的第 120 项完成后关闭实验服务。核对前 120/300 项均 verified，117 条可解析，已刷新页面和 progress.json。剩余 180 项未提交，无自动续跑。GPU4 原服务已恢复 ready，restored_health.json 核对模型身份一致。后续续跑前需重新核对原服务 PID（启动脚本仍记录旧 PID 62187），按已保存审计跳过完成项。


### 2026-12-21 原ROI加5×/512px context的MCQ复验启动

用户要求复用既有ROI及MCQ prompt（补双图说明），固定5×、512×512背景并使用GPU4。新运行agentflow_partial_clue_roi5x_mcq_20261221_v1，从12月20日CONCH→MCQ原始retrieval与jobs取115张ROI/230个条件，不读取或复用B1的300张地标ROI，不恢复其暂停任务；不做新CONCH、Stage2、Stage5或DeepSeek调用。

准备：115个ROI PNG逐字节复用，基于同一WSI物理MPP以ROI中心裁5×512背景，level0窗口宽/高=512×(10/5)/对应MPP；越界保持原FOV补白，不裁小后放大。当前115对中心误差均0、actual_context_mpp=2um、无边缘补白，共345张ROI/context_raw/context PNG。2px青色定位框在ROI内框外侧绘制，ROI内部及原ROI图不改；无框图独立保留。context只提供邻近背景，不能保证黏膜表面/肌板必然存在。

输入：原question/choices/order尾部逐字相同，原single-image/other-images措辞按双图修改，并追加ROI+5×说明：图1原ROI10×/20×，图2同中心5×；按青框位置关联结构，细胞学看ROI，context用于可见地标与方向，不把远处组织发现推广为ROI，也不声称整片观察。输出JSON字段与旧检查器完全复用，允许不可评估空选择，不补造选项。每次两图、新messages、seed42/do_sample=false/1200预算；原单图230条历史结果作为配对对照，不新增单图组。context与定位框/说明一起加入，不能单独归因于背景像素。

执行：原GPU4服务PID26312/18211仅支持单图，前置核对模型身份、GPU4和无在途连接后，临时停止原单元并启动同模型双图兼容服务agentflow-roi5x-mcq-gpu4-20261221。客户端agentflow-roi5x-mcq-client-20261221逐批推进，trap调用restore.py于成功/失败后恢复原单元并比较model_identity；独立refresh单元只负责有限期画廊刷新。没有改生产脚本/prompt/config或重新训练权重，沿用原冻结execution环境和用户LoRA完整性校验跳过设置。

12次技术冒烟全部verified并通过实际两图/两网格/405视觉token/EOS检查（ROI18×18、context36×36），后续全量进行中。图像几何与全部230问题/选项尾部保持检查通过，原始模型输出保留、不做解释纠错或补调用凑指标。没有病理人工参考，当前统计只能描述模型自报可评估性与选项稳定性；最终完成数量、对照汇总及服务恢复以completion/summary/validation/restored_health落盘为准。

### 2026-12-21 双图统一为 256²，离线验证

新增上述两套 v2 入口。415 组中心误差均为 0，无边缘补白，530 条任务逐项检查输入尺寸和新路径。check_processor.py 在 CPU 实测六组地标及四种倍率/选项顺序组合，Qwen 处理后每图网格 [1,18,18]，合计 162 视觉 token。未执行新版模型生成，未变更 GPU 服务、运行中的旧 MCQ 和暂停的旧 B1。


### 2026-12-21 原ROI+5×context两组MCQ全量完成与服务恢复

115组旧ROI/新context、230条件真实完成：原ROI SHA256全部不变，5×context均512×512、中心误差0、无越界补白，345张ROI/无框背景/带框背景保留。context依据真实WSI MPP裁定2um/像素的视野，青框在ROI内框外侧，ROI内部像素不被标记覆盖。上次相同question/choices/order尾部逐字保留，只改单双图措辞和加入ROI/context定位、倍率、地标与范围说明；模型输入顺序实际为ROI、context。没有新CONCH、Stage2、Stage5或DeepSeek调用，也没有新增单图组。

230次generate均verified/EOS，所有输入实际2图、2个placeholder，网格18×18/36×36，共405视觉token；seed42、do_sample=false、max_new_tokens1200、fresh context。229/230通过原严格JSON合同（99.565%）；01c666dc C02 slot1 mcq_reordered返回Markdown围栏，作为失败保留，不剥围栏或补推理。有效样本单选126、不可评估103（均null未显式选escape编号，单列格式偏差）。

主指标保留失败配对为94/115=81.739%换序一致，较原95/115=82.609%低1对；仅共同有效114对两组均94/114=82.456%，不因删失败项宣称改进。双图53对两次均单选，53/53原选项相同；41对两次均不可评估；20对在回答/拒答之间切换，另1对因格式失败不可比较。主病例macro80.667%，仅有效配对macro81.286%。两输入均单选的101条历史逐次对照中原选项没有变化；25条历史不可评估→双图单选、23条历史单选→双图不可评估、80条两次不可评估。有效匹配229条历史原不可评估105条、双图103条，净单选增加2条，不能解释为准确率提升。模型自报landmarks yes/partial/no为4/162/63，均不是人工图像判定。24504 completion tokens。

比较限制：旧单图230条为历史结果，未同期重新生成；新增context、青框及双图说明为组合变化，不能单独归因于背景像素。当前观察为整体稳定性没有改善、可评估状态双向变化；无病理金标准、无诊断性能或统计显著性结论，不改变生产证据接受。原始模型输出、原选项还原、逐次CSV、配对比较、几何/输入审计及新旧图文画廊全部保存。

26次双图HTTP请求共230实际生成，无重试或解释纠错，临时GPU4兼容服务结束后已关闭，原agentflow-pathreasoner-gpu4-20261218服务恢复ready（PID31465），身份与启停前原服务一致，model_load_count1。沿用用户原冻结execution环境，230条adapter_validation仍skipped_by_user，不宣称有效LoRA张量重新核验。CPU裁图/实验脚本与双图服务适配均限于本run目录，未改生产脚本、模型权重、运行prompt/config或历史试验。

最终检查：115 ROI字节、context几何/2um MPP、无框/标框唯一差异及标记不覆盖ROI、230 source question/options/order、真实2图hash顺序/网格token/fresh-context/生成参数、原选项映射、hidden metadata不泄漏、原服务恢复身份均通过；图像和页面相对链接检查通过，validation errors为空。画廊静态输出未做浏览器渲染或人工病理验收。客户端与刷新任务结束，未留自动续跑。


### 2026-12-21 固定5× MCQ Context改为256×256的专项复核

按用户最新要求核验并采用既有独立输入版本run/agentflow_partial_clue_roi5x_mcq_256_v2，避免重复生成/覆盖其他工作区已准备的v2。115组Context实际为256×256、MPP仍2um/像素、以同ROI为中心（误差0）；物理视野由512版1024um边长缩为512um，面积为四分之一，非原视野缩略图。115张ROI的字节与上一轮一致，230条question/choices/order尾部不变，system/user尺寸均声明256，runner进入processor前限制两图256²。既有CPU processor核对每图18×18网格、两图162 token，此为输入预处理验证，不是实际模型生成。

更新该版输入预览的状态提示，明确尚无推理结果；新增context_size_crosscheck.json记录与512版逐项对照，当前validate.py及编译检查通过、errors为空。512版原230结果及GPU4服务保持，不把旧输出移植到新图像。本次仅核验固定5× MCQ输入与页面，不修改另一套地标B1版本、不启动GPU/模型或重跑230次VLM。此后若执行256版，必须使用新目录和新图hash，不能与512版续跑混合。


### 2026-12-21 partial MCQ＋5×/256²双图正式接入

用户要求将当前实验流程接入正式AgentFlow，随后明确不要增加新校验器逻辑。实现限于装配/裁图/传递/消费：四份runtime启用mcq_roi_context_v1；Stage2 prompt补固定背景说明，三条/任意极性规则沿用，Stage2校验函数未新增规则。Stage3按现有scope路由归一spec、CONCH检索后由当前WSI reader生成配准背景，FOCAL旧固定1区域限制放宽为正数，未增加新条件；派生spec保留ratio_definition。Stage4.mcq随机盲编号、双图一次推理、现有JSON解析和实际选项还原，格式围栏处理不改内容，不新增答案schema/enum/地标检查器。共享strict_json移入contracts/json_io，原Stage5导入兼容，解析行为原样保留。

Stage5._consume_independent区分MCQ bundle与旧自由描述，MCQ不做文本片段分类；实际原始JSON及实际选择送现有DeepSeek目标Chief，再进入原最终分数融合。保持既有case/patch/image来源绑定，context也沿用图像hash绑定；无新增语义/引用精确匹配或解释纠错轮次。两图角色/倍率/位置、source option与所选定义均可审计。原始MCQ与旧run不混用，新policy指纹包括格式配置、MCQ模块/prompt及context裁图实现，沿用原恢复机制。正式不默认跑双份换序，五patch通常五次generate。

服务：新增scripts/run_agentflow_pathreasoner_service.py按维护配置启动官方server与扩展的single_runner（同文件兼容1/2图）。确认旧GPU4空闲后，将原agentflow-pathreasoner-gpu4-20261218单元从run冻结入口切换到当前项目入口，仍GPU4/18211/原权重；新PID41244，health input_modes声明single_image与mcq_roi_context_v1，MODEL identity与旧服务一致。旧单元与回滚信息保存在run/agentflow_mcq_formal_integration_20261221_v1；GPU2 CONCH现有服务未重启，focal与hierarchical均可按配置走18210，避免默认额外在GPU0加载比例模型。原环境覆盖和无resident_endpoint的旧用法保持。

验证：64项相关unittest通过，含模拟DeepSeek计划→正式CONCH接口→真实栅格ROI/context裁图（含边界补白）→MCQ→目标Chief→最终fuse实际请求的离线贯通、配置factory/CLI装配、2图实际请求不带隐藏极性、未知选择/extra字段不被新门槛拦截、原选项绑定不采信Chief伪造ID、scope路由及比例定义、thinking/旧规划回归。源码编译通过，未运行完整CI；已知历史扩展旧测试失败不冒称解决。

真实功能冒烟仅GPU4一次generate：复用115集中的一个原ROI，核心crop_context产生5×/256²背景，实际2图/162视觉token/EOS送达，原有LoRA核验392/392通过（未新增核验算法）。模型返回JSON围栏，首次严格失败原记录保留；加外层格式解包后用同一captured raw通过当前Stage4离线重放并成功还原选项，不补第二次推理或重写旧实验分数。证据在run/agentflow_mcq_formal_integration_20261221_v1/smoke_summary.json、smoke_reparsed.json、stage4_replay_bundle.json及初始raw/audit。没有真实DeepSeek Stage2/Chief/融合新调用，没有重跑10/811例；真实端到端医学行为/性能未验证，不能以此次接入宣称准确率提高。root Dysplasia保持原独立筛查边界，未扩为MCQ，本次主接入为partial实验链路。


### 2026-12-21 正式MCQ接入补充：候选匹配、scope路由与当前入口

多匹配candidate_choice_ids同步按私有源表还原为candidate_option_ids/candidate_visual_texts，最终装配candidate_option_details但不冒称已选择；未知候选不补造。Stage5目标Chief只见可见形态文字与图像来源/配准信息，不见极性映射；最终Chief获得实际选择/候选明细、极性与当前H映射。图像路径保留在本地审计，文本融合只传context角色/hash/倍率/bbox及完整视野/padding/ROI位置等配准信息。展示文本去诊断名/H引用只派生盲视图，不改原计划、不按其内容拒绝任务。

scope为global/partial时在Stage3已有normalizer中据其编译原生ratio/FOCAL协议，先路由再转已有spec类型，避免继承旧类型与新scope相冲突；保留原始输入，未新增对应关系validator。只放宽旧FOCAL固定minimum_regions=1约束为已有正数约束，支持当前prompt的1或2。所有模型判断与extra字段仍传递，无新语义/地标/选项完整性门槛。

正式新运行使用当前源码CLI scripts/run_agentflow_v2.py或runtime.factory及本次更新配置；历史run/execution冻结启动器不会热切换，不修改其封存或resume版本。GPU4当前维护服务使用项目入口scripts/run_agentflow_pathreasoner_service.py，支持旧单图及MCQ双图，重启后既有LoRA检查实际392/392通过；这不是新增校验器。全局比例任务按新hierarchical_endpoint配置走GPU2原服务，ENV覆盖/原本地后备可用，无新协议或判断门槛。

最终相关测试64项通过，CLI help与全部改动源码编译通过。真实VLM一次回答的围栏原文仍在初始failed记录，后续仅离线去外包装并由正式Stage4 replay消费，未追加模型生成；相同问题与双图输入经断言未变。integration_summary.json汇总代码/配置路径、实际服务状态、一次送达和重放范围。没有真实DeepSeek API新调用或整批端到端重跑，模型质量与医学性能不据此验收。根Dysplasia独立筛查保持原分支，本次为该partial-clue实验完整闭环接入。


### 2026-12-21 PathAgent 仅最终Qwen分类重试

用户授权复用00b3d121-dcf1-42a8-8f3b-ec6bbee24538上游结果，只重试最终Qwen，不重新裁图/PLIP/Patho/导航。scripts/retry_pathagent_final_qwen.py直接复用v16该病例calls/000089.json的完整tokenizer渲染input_text，重新编码必须满足原输入token数及解码文本逐字一致；同Qwen3-4B/BF16/SDPA、原generation_config和max_new_tokens1024，一次调用，无额外修复提示或补答。使用GPU1 UUID8b432209-1712-9ece-7ca4-562008a15fc1→逻辑cuda0，模型加载前查卡空闲；明确以20261129新seed生成，不冒称恢复原进程经历上游调用后的RNG状态。源调用、请求、原始新回答及解析结果另存v16/final_qwen_retry_20261221_v17，不覆盖原记录，不计算内容hash；生成结束后才加载真值评分，派生合并仅替换这一例。服务pathagent-final-qwen-retry-v17，Python PID2256，启动观察loading；真实结果待该目录status/result/metrics确认。

2026-12-21 v17最终Qwen真实重试完成：原输入token数和文本均一致检查通过，生成102 tokens、7.84秒，严格解析直接成功（无boundary repair）。预测label0，既有真值label5，仍分类错误；派生合并valid811/invalid0、correct74/811，Accuracy9.12454%、Macro-F1 3.7729693003346263%。验证811条落盘重读，810条非目标记录逐字段相同，仅该例替换；原v16记录与指标不变，不代表上游或预测正确。


### 2026-12-21 global CONCH 输入改为2.5×/256²

正式runtime的global/COMPOSITIONAL_RATIO保留现有5×源候选身份、scope和QC，build_conch_patch_rows在准备时以同中心从WSI裁2.5×/256×256无框图（4µm/px、1024µm边长），不将原5×视野缩略后冒称2.5×。复用现有注册背景裁图几何，mark_roi=False关闭标记；global文件名含倍率/像素，与partial context隔离。输入记录真实crop bbox、原source bbox和registration；既有裁图失败路径保留。runtime策略指纹加入global裁图版本，历史run不混用新输入续跑。source_magnification=5仍表示候选来源，不表示CONCH实际输入倍率。partial ROI/5×背景配置保持原义。

用户确认使用AgentFlow固定test原前10例（不是所给concise报告18例）；独立目录run/agentflow_global_conch_2p5x_256_first10_20261221。复用既有mucosa retained 5×坐标且coverage>=0.30的全部patch，不按模型分数筛选。GPU2现有18210/measure_hierarchical执行正式冻结hierarchical协议，无重启/额外加载模型；这与所给报告new_short三类argmax不同，不作单变量倍率对照。真实运行已完成：10/10病例、710/710 patches，准备/推理失败0；SHA256、256²尺寸、4µm/px、中心误差<=0.5 level0 pixel及GPU2服务来源逐项通过。8例沿用20261210产物，两例早期不可用病例02eca9ed/03063dcf使用20261214 mucosa030完整产物；旧availability缺字段导致首轮在第6例停止，保留前5例结果后仅续跑剩余5例，原错误日志保留。服务未重启，health仍model_load_count=1。结果表、原始响应、输入注册信息与图像预览在上述目录summary_report.md、case_summary.csv、validation.json、index.html。

验证：新增物理视野/边缘补白/无青框真实栅格测试1项及原复用/MCQ测试12项全部通过，源码编译通过；复用测试的synthetic cropper显式模拟新global裁图，不影响生产。当前环境缺pytest，pytest式hierarchical协议测试未执行，未运行完整CI。没有Stage2、VLM、Chief新调用，无patch病理真值；扩大视野导致候选重叠，patch计数不作面积或独立样本，不宣称准确率提升。


### 2026-12-21 global改为WSI原生2.5×网格（替代同5×中心扩大视野）

用户进一步明确先以2.5×、256×256裁剪WSI再输入CONCH。正式runtime现在调用Stage3 global_grid.build_global_grid_rows，从WSI level0原点(0,0)开始，依据真实MPP按1024µm边长及相同stride生成无重叠网格；每块直接读取WSI、输出256²无框图，边界补白。5×候选仅用于既有slide/lesion身份及scope，不再决定网格中心/patch数，不再将每个5×patch扩大为相互重叠的2.5×输入。case/slide覆盖WSI网格；lesion仅取与该scope候选区域相交的网格，边界网格保留完整视野，可能包含邻近组织。

QC在新网格上重新计算：有Mucosa产物时以原始mucosa_candidate_mask的level0坐标和面积加权计算coverage，分母包含补白区域，保留coverage>=0.30；不继承旧5×patch coverage。无Mucosa的兼容输入复用现有颜色/亮度组织proxy计算新块覆盖（明确记录coverage_basis=image_tissue_proxy，非mucosa测量）。全部保留块带2p5x网格ID、真实bbox、256²尺寸、图像hash和注册信息送原CONCH分类接口；无TopK或模型分数筛选。网格QC数量和origin/stride/overlap记录到CanonicalPatchRows.coverage。显式synthetic cropper只供旧离线控制面测试，不用于WSI生产。

策略指纹改为2.5x_256_wsi_grid_v2。此前run/agentflow_global_conch_2p5x_256_first10_20261221的710patch结果属于旧同中心扩大视野版本，保持为历史产物，不能称为本次WSI网格实验结果。本轮只修改正式逻辑，未重跑10例、未调用GPU模型或重启服务。离线14项unittest通过（global裁图/网格2项、reuse/MCQ12项），含真实栅格WSI原点/stride/无重叠、新网格mask覆盖筛选、物理视野及补白；源码编译通过，未执行完整CI或新真实模型实验。


### 2026-12-22 原前10例WSI网格CONCH重新测试

用户授权按新的2.5×/256²无重叠WSI网格重跑。独立目录run/agentflow_global_conch_wsi_grid_2p5x_256_first10_20261222；固定test原10例、case scope，正式build_global_grid_rows在新网格重新计算mucosa coverage>=0.30。输入准备来源与上一批相同（8例20261210、两例20261214），不复用旧710张同中心图或模型结果。原GPU2常驻18210/measure_hierarchical ready，model_load_count=1；本次仅执行裁图+CONCH，不执行Stage2/VLM/Chief。系统/tmp所在根盘无可用空间，首次创建脚本失败未发模型请求；TMPDIR改为/data1/yuexin/tmp/agentflow_grid_20261222后启动，不清理其他工作区。实际已完成10例处理：8例有输入、191张patch全部分类、准备/推理失败0；01976267与01c666dc两例无网格达到coverage>=0.30，0输入、0模型请求、比例null，不能当作阴性或成功测量。10例总网格10415，QC排除10224。runner首次在第3例因空输入assert停止，保留前2例结果后修正为空集记录，仅继续剩余病例，没有重复模型请求。

输入191张的SHA256、256²、4µm/px、网格原点/stride/无重叠、bbox与裁图registration一致、coverage>=0.30及真实GPU2响应来源全部审计通过（validation.json errors=[]）。status.json保留cases_with_input=8和empty_cases；结果表summary_report.md/case_summary.csv，图像预览index.html。GPU2服务未重启，最终ready/model_load_count=1。原710patch实验保持不变；本次无新整套AgentFlow端到端或病理准确率评估。

### 2026-12-22 CONCH Image Prototype 小样本对照计划

第 6 节新增探索性图像原型方案。离线核对 frozen_annotations 180 张 PNG 哈希均匹配，primary 94 张对应 94 个家族及 94 张切片，folds 的 ID、类别和家族一致，25 组 K=5 均含 15 个唯一参考 ID 且无留出折 ID。只读历史文本结果，未运行新编码、原型分类或生产流程，未修改冻结基准和服务配置。


### 2026-12-22 独立CONCH 10-shot Image Prototype真实实验

用户指定独立实验目录run/conch_image_prototype_10shot_5x_first10_20261222_v1，不改生产代码/配置、冻结benchmark、既有实验或GPU2服务。primary按high/yes/pure/对应标签筛选，每类roi_id排序后Python random.Random(42)按tubular/villous/serrated顺序无放回抽10张；原始PNG只读取尺寸/RGB并原样复制，未验证参考PNG SHA256。30张联系表、selection/manifest、冻结来源标注、参考图和参考/测试features及原型全部保存。

既有服务无embedding接口，使用原patho-r1环境在GPU2剩余显存独立加载同checkpoint（40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c），FP32/eval/inference_mode、官方RGB预处理、proj_contrast=True/normalize=True、无autocast/TF32。encode_text替换为抛错函数以确保0调用；无Text Prototype/分层/门控/偏置/KNN或训练。类别图像特征先L2、类均值再L2，纯cosine argmax。参考30和测试710均512维、全部成功；模型加载/hash/编码35.28秒，含WSI裁图的runner总耗时63.54秒（不含制图/浏览器），进程结束释放额外模型，共享服务仍ready。

测试精确复用原固定10例、逐例原5×manifest坐标（23/33/1/144/6/250/124/3/110/16），retained且coverage>=.30，全量710张从原WSI原始物理视野重裁5×/256²，无框/无扩上下文，不用2.5×输入。GT只在推理后展示。参考冻结WSI path/size/mtime身份与测试无交集，但不声称验证未知患者级同源或路径别名。测试PNG逐项hash/几何、特征/原型归一化、argmax、完整人数/patch数、重复遗漏/空白/读图、数量比例与图片资源全部通过。历史文本5×有部分坐标重叠但无可验证逐图输入身份，未作强行配对，未运行新Text实验。

结果：T/V/S=261/319/130，patch加权36.76%/44.93%/18.31%；病例等权33.31%/49.95%/16.74%。原型T-V=.7612、T-S=.9151、V-S=.9146。没有serrated多数分布，但无严格配对和patch真值，不能宣称偏向改善/准确率提升。HP两例7张全部villous且绝对相似度偏低；TA与TVA/TVAD内部管绒比例存在描述性差异，不构成诊断或组织面积测量。建议重点人工检查HP、低margin、01a77a8a大量villous及参考ROI_000175/ROI_000091，固定参考不事后替换。

输出summary_report.md、case/group_summary.csv、summary.json、validation.json、reference_pair_similarities.csv、reference_similarity_summary.csv及三类热图/分布/组成图。独立index.html含30参考、全710patch、真实bbox空间定位、筛选/排序/放大、逐类最近参考（解释用，非分类依据）及每病例各类高margin5张/低margin10张；HTML浏览器验证结果见validation.json。未调用Stage2/VLM/Chief，未交叉验证/训练，未运行完整AgentFlow。

本实验最终浏览器验收：Chromium无JS错误、页面921个图片元素全部加载，30参考/710测试卡片/710真实空间框正确，筛选/排序/定位/最近参考图弹窗通过，截图figures/gallery_browser.png。保存features重新计算L2范数、类均值原型、710分数/argmax/margin均通过（FP32分数容差1e-6，误差记录validation.json）。参考图原始SHA256未核验；无新的人工病理一致性验收。


### 2026-12-22 Image Prototype v2：按用户要求替换两张参考图

用户点名villous ROI_000175（输入ROL按ROI理解）和serrated ROI_000091。独立run/conch_image_prototype_10shot_5x_first10_20261222_v2保留原28图，从原primary剩余同类high/yes/pure候选roi_id排序后以random.Random(42)依次抽1张，得到villous ROI_000049、serrated ROI_000015。原PNG不验SHA256；冻结基准/v1和生产不修改。本轮是用户观察v1后的显式参考干预，不当作新的盲选无偏验证。

GPU2同checkpoint独立FP32/eval/inference_mode只真实编码新增2图，无Text Encoder；复用原28参考及710原5×测试的冻结图像特征，重新计算L2类均值原型、全部cosine argmax/nearest解释与统计/图库。原710坐标/图像hash完全相同，v2 patches/thumbnails相对链接v1保持资源身份，必须保留v1。结果T/V/S=257/288/165（36.20%/40.56%/23.24%），原型T-V=.7403、T-S=.9133、V-S=.8963；v1对照与逐patch变化见v1_comparison.json/changed_predictions.csv，无patch真值不作质量提升结论。新增模型加载/hash/编码8.43秒、runner8.76秒，新图2成功0失败，710测试分数重算不冒称新710次编码。

更新30图联系表、参考选择/原型/特征、逐patch预测、病例/GT组统计、参考相似度图和完整交互index.html。验证与浏览器验收在validation.json；无已知来源身份交集、参考PNG不验hash、患者级未知同源边界沿用v1，无新病理人工验收。不运行AgentFlow/VLM/Chief、训练或新文本对照。


### 2026-12-22 Image Prototype v2参考来源train/val/test专项核查

通过冻结restricted_recruitment_provenance的roi_id→source_path映射，将原始WSI文件stem逐一匹配fixed_split_11class_fold0_v1的train/val/test清单，未验参考PNG SHA256。当前30参考图：train20/val2/test8；tubular=7/0/3、villous=7/0/3、serrated=6/2/2（train/val/test顺序）。替代图ROI_000049和ROI_000015均来自train。710待分类patch全部来自固定test原前10例，参考图与这10例没有WSI交集；此前无交集检查仅针对这10例，不能解释为参考全来自训练集。当前参考使用了完整test其他病例的人工标签，不能宣称train-only参考/完整test严格隔离的性能评估。逐图与汇总审计写入v2/source_split_audit.csv/json，validation、结果报告和页面提示同步；不更改参考、预测或原型，不重跑模型，冻结数据保持。


### 2026-12-22 Image Prototype v3：六张参考替换

用户指定移除serrated ROI_000030/000052/000062及villous ROI_000133/000040/000110。新目录run/conch_image_prototype_10shot_5x_first10_20261222_v3保留24图；禁止回选以前删去的ROI_000175/000091，从同类high/yes/pure primary按roi_id排序、seed42依请求顺序无放回抽样并优先训练集。替换分别为[('ROI_000030', 'ROI_000046'), ('ROI_000052', 'ROI_000021'), ('ROI_000062', 'ROI_000140'), ('ROI_000133', 'ROI_000130'), ('ROI_000040', 'ROI_000135'), ('ROI_000110', 'ROI_000174')]。serrated三图均train；villous剩余仅ROI_000130/000135/000174且均不在train，因此使用这三图，不隐瞒split、不混入reserve/stress。参考来源统计{'train': 18, 'test': 8, 'val': 4}，仍非train-only；来源逐图在source_split_audit.csv。

GPU2独立同checkpoint/FP32 Image Encoder新增6图成功0失败，原24参考/710测试冻结特征复用v2；重算归一化类均值原型、全部cosine argmax/最近图、逐例/组统计与30图联系表和全量HTML。原PNG参考未验hash，测试图/原始坐标与v2完全相同，无已知原10例来源交集；患者级未知同源/测试集其他病例参考限制沿用。新T/V/S={'serrated': 165, 'villous': 291, 'tubular': 254}，较v2改变40张，原型矩阵与时耗记录在prototype_similarity.csv/inference.json。不作准确率提升结论。验收见validation.json及浏览器截图；原v1/v2、冻结标注、生产代码/配置和共享服务不改，未调用文本/VLM/Chief、不训练或跑整套AgentFlow。

v3最终来源核对：三张新增villous均val，三张新增serrated均train；总体train18/val4/test8。特征与原型重算检查通过，浏览器30参考/710测试卡片/710真实空间框及筛选、排序、放大/最近参考/定位通过，926图片元素无缺失、无JS错误。v3相对v2共40张预测改变；共享GPU2服务仍ready/model_load_count1。


### 2026-12-22 Image Prototype v1逐病例patch明细展示

按用户当前打开的v1图库补充case_details/index.html及10个独立病例页面/CSV。每病例将全部patch按预测T/V/S分组、组内真实坐标排序，显示原5×PNG、完整patch ID、三类cosine分数、margin、mucosa coverage及level0_bbox；点击打开原图。主图库增加明细入口，不改v1预测/参考/模型，不覆盖v2/v3。静态数量核验及Chromium逐页加载全部710图通过，0缺图/JS错误，记录在case_details/validation.json。无新推理或人工病理验收。


### 2026-12-22 Image Prototype两例空间输入问题确认

用户指出01976267/038f2433。v1/spatial_audit保存原图、真实WSI位置、相同bbox直接level0读取缩至256及更大背景的并列核查。实际019唯一图几乎全背景（染色像素proxy约0.0015%，旧mask却给38.28%）；038三图含组织、其中一图大部背景，当前1/3张仅覆盖有限局部。直接level0重裁与保存图结构位置一致，未见当前读取坐标换算新增偏移；不同金字塔层MAE不能单独判偏移。

两例沿用20261210预处理，早于已知20261213 iSyntax坐标修复；历史mask/候选风险非新模型效果。20261214修复后完整mucosa清单同条件5×/retained/coverage>=.30分别95、699张，而旧清单分别1、3张。此数量核对不等于本轮已验收全部新图或重跑模型。此前v1 blank_or_unreadable=0仅检查灰度extrema不恒定，未检测近背景，不能当作组织验收；validation.json已明确该限制并标记issues_found。v1、v2、v3共用这些旧测试图，相关比例不能解释为有效病例形态测量；其余旧来源未完成同范围核查，不宣称无问题。

在v1主图库、逐病例索引、两例明细及summary_report添加警告和空间审计入口，保存原始预测/原型/统计值供追溯，未静默删除patch、改阈值、替换710输入或重跑模型/分割。后续需使用可信预处理统一重建队列，新目录保留与旧结果的输入变更边界。未改生产或其他版本文件。


### 2026-12-22 Image Prototype v4：十例使用修复后清单统一重新裁图推理

用户授权重新截图重跑。新目录run/conch_image_prototype_10shot_5x_first10_20261222_v4_recrop；沿用最近v3已确认30参考图及类别顺序，不改变原型选择策略，重新编码参考及全部测试图。统一使用run/agentflow_first10_research_mucosa030_gpu4_20261214_v1的十例mucosa清单（iSyntax修复之后），5×/retained/coverage>=.30；逐例重新核对1024/583/95/1540/198/250/124/699/1393/321，共6227张。旧710仅作为历史队列，不能与新队列直接比较比例来宣称模型改进。

从真实WSI按原level0_bbox/5×/256²重新裁取，无框、不扩背景；保存hash/MPP/实际图像染色proxy，proxy用于审计提示而非追加模型预测筛选。独立GPU3空闲卡加载相同CONCH checkpoint，FP32官方RGB、Image Encoder、cosine argmax；GPU2共享服务不动。v3参考含train18/val4/test8、非train-only且有过用户干预，相关评估限制沿用。无新Text/VLM/Chief或生产变更。运行结果与验证待完成后补。


v4实际完成：6227/6227测试图及30参考真实重新编码，失败0；T/V/S={'villous': 3500, 'serrated': 1244, 'tubular': 1483}，patch加权={'tubular': 0.23815641560944276, 'villous': 0.5620684117552593, 'serrated': 0.1997751726352979}。模型加载/hash/编码233.99秒，恢复runner总耗时（不含此前裁图）234.06秒（不含图表/浏览器）。源清单逐例数量与保存PNG/特征/预测一致；保存特征重算和浏览器验收见validation.json。实图染色proxy<1%的0张单列审阅，未追加筛选；mask coverage不等于有效组织真值，不能重述旧“无空白”结论。图像/坐标、case空间图、全量6227卡片、每病例分类CSV和独立页面全部独立保存。旧实验输入问题没有通过覆盖旧图隐藏，新旧不同输入集合不作性能提升比较。

v4收尾（2026-12-23跨日完成）：裁图结束时GPU3被其他共享任务占用，首次模型加载OOM、无成功推理输出；全部6227张新裁PNG保留，resume_inference.py改GPU2独立加载、batch2继续，仅加载/编码一次成功模型，不重裁、不停止他人进程或共享服务。原日志和恢复日志均保存。恢复模型加载/hash/编码233.99秒、恢复runner234.06秒，不把此数误称包含此前裁图的总耗时。GPU2共享health最终ready/model_load_count1。

Chromium核验全部6227张病例页面PNG加载，主图库6227卡片/真实空间框、筛选/排序/放大/最近参考/定位均通过，0 JS错误；feature/PT重算类均值原型、全部分数/argmax/margin通过，validation.json记录。实图染色proxy<1%为0张，但不等于全部病理可评估，无新增病理真值验收。01976267 T/V/S=37/33/25，038f2433=223/66/410。原始v1–v3保持；v1病例索引增加新修复结果跳转，避免继续误读旧少量输入。


### 2026-12-23 全固定test811例Image Prototype仅坐标输出

用户授权扩为全test，要求不保存截取patch、只保留最终坐标。独立目录run/conch_image_prototype_10shot_5x_first10_20261223_fulltest_v1（名称first10仅沿旧实验标识，实际人口811），systemd用户单元conch-image-proto-fulltest-20261223-v1.service持续运行；CPUQuota200%、OMP/BLAS线程2、GPU2独立FP32 CONCH/Image Encoder/batch2，原共享服务不修改。test_real_names.csv全部811例WSI与对应20×UNI H5均可用；固定811分母，空输入/失败单列不剔除。

为全量统一候选且不复用错误旧mask，采用现有Mucosa uni_features入口：既有20×UNI特征→冻结Prismnet CPU→Mucosa→5×/retained/coverage>=.30。所有811例均同一入口，不混用十例raw-WSI清单；这是与v4输入生成来源的明确变化，不当作同输入对照。Mucosa write_crops=False/write_overlays=False，临时mask/坐标中间结果在data1临时目录，读入最终候选后即清除。CONCH从真实WSI按bbox裁5×/256²仅在内存preprocess→encode_image→cosine argmax，不保存PNG/JPEG/逐patch特征/PT或缩略图。复用v4已冻结image_prototypes.pt，不重选参考、不调用文本/VLM/Chief、不训练。

仅永久保留coordinates/{case}.csv（case/patch身份、level0_bbox、倍率、源WSI MPP、coverage、预测类别/三分数/margin及失败原因），以及运行审计/逐病例计数与索引页。每例CSV用.part→rename；case_status成功提交支持恢复，未完成病例重算且不重复追加。progress.json/index.html随进度更新，全部结束生成validation.json。开始真实加载及首例Mucosa执行已确认，未宣称811例完成。

参考沿用v3/v4，参考集包含test8图，其对应test病例在selection.json与case_summary中reference_source_overlap标注；保留全811例，不将含同源参考的描述性分类说成严格独立测试性能。无patch病理真值，不算准确率/面积比例。未修改生产配置、历史实验或冻结资产。

首例真实执行验收：现有UNI入口生成1016合格5×候选（与v4 raw预处理1024不同，来源变化已记录），1016全部分类、0失败，坐标/coverage/argmax逐项核对通过。最终目录0 PNG/JPEG/PT/NPY，没有保存测试patch或特征；第一例临时Mucosa目录已清除，第二例继续处理。launch_validation.json明确running_not_complete，不将已启动等同811例完成。


### 2026-12-23 TAD十例管状结构候选筛选

用户要求在run/tad_wsi_val5_test5_20261222十例中挑选代表性管状patch。独立run/tad_tubular_representatives_20261223_v1：既有20×UNI→冻结Prismnet CPU/Mucosa生成5× retained coverage>=.30候选，真实WSI内存裁原始5×/256²；沿用v4冻结图像原型、GPU4独立FP32 CONCH Image Encoder/cosine argmax，不调用文本/VLM/Chief、不动生产或GPU2全test任务。选管状argmax且真实颜色组织proxy>=.20、mucosa>=.50，按管状相对margin再cosine排序，以中心1024µm最小间距去冗余，每例至多5张、前3优先。图像原型筛选不构成人工确认的管状病理真值，不判异型增生等级。原始bbox/来源/倍率/评分与PNG保存并提供网页/联系表；真实完成与验收待补。

### 2026-12-23 最终融合 Chief 提醒 Global CONCH 管状与锯齿混淆

依据用户的定性观察修改 stage5_score_fusion_v2.md 和 neutral_target_fusion_relations_v2.md 第 2、3 条。区分全体 patch 分母和常规成分分母，明确比例在存在混淆时可能倾向的方向，移除无条件比例优先及全局低于阈值套用局部 defining 强扣分的指令。要求用到比例时说明分母和局限。不估计混淆率，不重新分配测量计数，不改校验器、归一化或目标 Chief。该提示不代表独立 image prototype 实验已经接入生产。

离线以合成数据替代 build_payload，调用实际 score_fusion 模板装配与模拟 backend，分别检查仅比例、有比例和局部目标两条分支。两者均携带主提醒，后者追加更新后的附录，落盘 prompt 与发送文本相同。未调用真实模型，未测调分幅度或诊断效果。

TAD候选筛选实际完成：10例共3288张评分，成功运行失败0，选出50张（每例最多5、优先30张）。首轮GPU4推理OOM，首例565全失败记录单列保留，不计成功；停止自有进程后CPU加载模型、只将视觉模块移到GPU0，FP32/batch1成功评分，未停止共享任务，GPU2全test继续。实际CSV/PNG/hash/原始bbox、按病例联系表及总联系表、HTML在该run目录。Chromium全部候选图加载与JS检查通过；原型筛选不等于病理确认，不将TAD标本标签投射到局部。仍待人工筛查正常腺体/间质和局部病变适用性；不作准确率或高级别异型增生判断。


### 2026-12-23 TAD50候选在全WSI缩略图的取样位置

按用户要求，从10个原WSI实际金字塔生成全片缩略图；selected_patches.json的50个level0 bbox按缩略图宽高/WSI宽高分别线性映射，无组织重排、旋转或裁局部冒充全片。红色1–3优先、橙色4–5备选，与原patch编号一致。独立locations/index.html、每例PNG和可点框跳转patch的SVG、位置总览location_contact_sheet.png及coordinate_mapping.json保存映射/源路径/尺寸/层级。原候选index.html同步插入每病例位置图。10例/50框边界、页面全部60张图和SVG50矩形/图片跳转均核验，0缺失/JS错误，审计见locations/validation.json。无重新分类或模型调用，不改参考、预测、原WSI或其他运行。


### 2026-12-23 TAD十例全量CONCH图像原型分类重跑

用户要求用当前CONCH分类模型跑TAD十例。独立run/tad10_conch_classification_20261223_v1，当前模型明确为v4冻结图像原型（T/V/S均值原型，非文本或hierarchical服务协议）。复用先前TAD筛选过程中既有UNI→Prismnet CPU/Mucosa产生的完整3288条5×retained/coverage>=.30坐标，不加代表图的coverage>=.50/颜色proxy/管状类别或空间筛选。全部重新读原WSI、裁5×/256²并真实FP32 Image Encoder编码，L2/cosine argmax。GPU2独立同checkpoint/batch8，不停止已有服务或全test任务，无Text/VLM/Chief、训练、生产改动。

永久输出逐patch坐标/三分数/margin/类别CSV、逐例数量比例/管绒内比值、总体加权/病例等权、全WSI空间类别图和组成柱状图；本轮不另存全部PNG/PT，空间底图复用原TAD位置页全WSI缩略图。TAD是WSI标签非patch真值，原型参考含test8/val4，不称严格隔离准确率/异型增生性能。实际完成和验收待补。

TAD十例全量重跑已完成：3288/3288新裁图编码分类，失败0；T/V/S=975/1650/663（29.65%/50.18%/20.16%），本轮runner加载/编码耗时193.11秒，不含后续制图/验收。原坐标身份、argmax与数量/比例检查通过；10张全WSI底图、3288真实bbox及图层开关Chromium验收通过，0JS错误；validation.json记录。index.html含逐例统计、组成图和可悬停分数/坐标类别图；case_summary.csv、patch_predictions.csv和coordinates逐例结果完整。不是WSI诊断或病理准确率验证，不把patch比例当面积比例。


### 2026-12-23 Direct 11-class 实施与离线验证

修改范围：stage1_hypothesis/{dsmil,initializer,service}.py，stage2_planning/{context,service,validation}.py，stage3_retrieval/{service,task_intent}.py，stage5_evidence/{fusion_context,global_argmax,groups}.py，knowledge.py，contracts/evidence_groups.py，runtime/{factory,orchestrator}.py，包导出；configs/agentflow/dsmil*.json 的 hypothesis_id/并列顺序及 runtime*.yaml 的工作流/预算/prompt；新 Planner 运行资产及三份 Stage 5 prompt；两份 JSON Schema；tests/agentflow/test_direct_11class.py 和共享 Runtime seed fixture。checkpoint、图像原型、物理倍率、采样超参数及历史实验未变。

示例（合成输入，非真实病例）：TAD=.35、TA=.28、TVAD=.20、HP=.09、TVA=.08，其余六类为0。十一独立 state，Top-3 H_TAD/H_TA/H_TVAD；Planner 接收完整分级名称且无概率。可规划两条互补 HGD Partial 及一条 villous Global（仅例示，不硬编码）。Partial 经过普通检索/ROI+context MCQ，可信选项经 IndependentTargetAssessor 转为 support/conflict/not_observed，Global 独立测量供最终 Chief。Chief 按全部十一类输出 class_scores，例如原 MIL 不变时归一化后 TAD=.35 为全局赢家；若存在证据可自由改变任一类。此带证据的完整临床场景未进行真实模型验收。离线测试覆盖正式 Planner 模板装配→三线索→EvidenceRequest 及普通 HGD intent，和真实 Runtime 零证据→MIL 保留→TAD 全局赢家；不将这两个测试冒称完整视觉端到端验收。

环境：系统 python/python3 过旧，使用 /data1/yuexin/.conda/envs/patho-r1/bin/python；该环境补装 pytest。全套收集初次被 torch CUDA libnvJitLink 不匹配和缺少 cv2 阻断（2 collection errors），未更改共享 CUDA 库。离线定向测试不加载 GPU。

最终定向验证命令（工作目录仓库根）：

```bash
PYTHONPATH=src /data1/yuexin/.conda/envs/patho-r1/bin/python -m pytest tests/agentflow/test_direct_11class.py tests/agentflow/stage5/test_score_fusion.py tests/agentflow/stage5/test_three_relations.py tests/agentflow/stage5/test_probability_fusion.py tests/agentflow/stage5/test_global_argmax.py tests/agentflow/stage3/test_focal_similarity.py -q --disable-warnings
/data1/yuexin/.conda/envs/patho-r1/bin/python -m compileall -q src/adenoma_agent/agentflow
```

实际：97 passed、0 failed、1 warning；编译通过。包含更新后的原始类别独立 global argmax 测试、恢复合同隔离、原始 MIL 回退、正式 Planner JSON schema 装配/校验。扩大回归最初排除两个环境阻断模块后为 528 passed、90 failed、43 subtests passed，不能称全套通过；其中旧七类聚合、独立任务隔离断言已失效，另有旧 stage_case 依赖静态鉴别库而无法生成新模式任务，尚未逐项迁移与排除全部行为回归。该边界是未完成验收项，不以定向通过掩盖。

新增 Planner 运行资产由原正式版本派生，旧两份要求保留的运行 Markdown 均保留有效路径；Stage 5 三份融合/关系资产在原路径更新。独立 Dysplasia 旧模块未删除，正式 direct 路径不注册、执行或强制消费；历史显式模式的兼容性未获验收。当前 Chief/State dataclass 中少量空兼容字段仍存在，不能解释为独立评估。完整带真实图像的 Stage 1–5 离线端到端及真实模型验收尚未完成。

回归夹具迁移：tests/agentflow/fixtures.py 的 stage_case 明确标为旧静态 feature kernel 测试，显式使用 legacy mode 并由旧 EvidenceEngine 初始化，不再误用新 Stage 1；新 Direct 测试独立使用完整十一类 fixture。tests/agentflow/stage5/test_global_argmax.py 已将 SSL+SSLD 合并获胜断言改为 HP=.4 对两个独立 .3 类分别获胜。正式 Planner 在原始输出落盘后实际加载 stage2_direct_11class_plan_v1.schema.json 校验，再进行细粒度验证；Schema 不是仅交付未接线的说明资产。CLI `scripts/run_agentflow_v2.py --help` 成功；未读取真实 WSI 或发出模型网络请求。

最后一次扩大回归（完成夹具边界迁移后）：

```bash
PYTHONPATH=src /data1/yuexin/.conda/envs/patho-r1/bin/python -m pytest tests/agentflow --ignore=tests/agentflow/runtime/test_qwen_adapter.py --ignore=tests/agentflow/test_serial_section_dedup.py -q --disable-warnings --tb=no
```

实际为 **546 passed、72 failed、49 subtests passed、13 warnings（27.98 秒）**。两项 ignore 对应前述 CUDA/cv2 环境收集障碍。72 项失败包含旧多轮/七类/独立 Dysplasia 语义及 Runtime 边界测试，尚未逐项完成归因与修复，不能将其全部归为预期旧测试。定向最后重跑仍为97 passed、0 failed、1 warning（1.58秒）。两份新 Schema 的 Draft202012Validator.check_schema 均通过，compileall 再次通过。当前交付是已落地的新主路径，**尚未完成用户要求的完整回归与完整带视觉证据端到端验收**。


### 2026-12-23 全test运行中按原始11类GT分组快照

用户要求目前结果按11类总结。独立脚本fulltest目录scripts/summarize_11class.py一次读取协调器原子case_summary.csv，冻结01:56:00快照：已处理264/811，其中263例有分类、HP1例空输入、失败0，37143 patch。保留SSL/SSLD、TSA/TSAD、TA/TAD、TVA/TVAD及USA/HP/IP独立标签，不合并。结果在interim_11class/20261223_015600：case_snapshot.csv、class_summary.csv、summary.json、summary_report.md、独立index.html。

分别计算各类patch加权T/V/S、病例等权T/V/S、管绒内部V病例均值及有效分母、覆盖人数/完整test组人数、参考同源人数；比例求和与快照数量验证通过。264例中8例与参考来源重合，不剔除且显式记录。当前顺序队列不是分层随机样本，少数组仅1–3例，不能外推最终811结果；这是GT分组的三类形态描述，不是十一类分类器准确率或病理组织面积。无新模型调用、不更改进行中的候选、预测或服务，非同输入文本对照。

### 2026-12-23 补充最终融合对 HGD 相关偏移的处理

核对 [264 例中期快照](../../run/conch_image_prototype_10shot_5x_first10_20261223_fulltest_v1/interim_11class/20261223_015600/class_summary.csv) 的病例等权均值。四个 D 组的 villous 均值均高于对应基础组，各组仅 1、3、2、6 例。此为独立图像原型实验中的关联，无法区分真实结构差异与分类偏差。该 test 子集已用于提示词设计，后续同集比较属于探索性分析。未把分组数值、病例标签或经验校正系数放入运行提示词。

更新 stage5_score_fusion_v2.md 和 neutral_target_fusion_relations_v2.md，保留 tubular/serrated 混淆提醒及分母区别。合成输入模拟仅比例与含局部评估两条 score_fusion 分支，消息及落盘文本一致，两者均含主提醒，只有后者追加关系附录。未修改代码、阈值或校验器，未调用真实模型，尚未验证调分效果。


### 2026-12-23 Direct 11-class：72项失败迁移完成与完整离线视觉验收

本条覆盖上一条“72 failed、完整视觉验收未完成”的当前状态；原记录保留为执行历史。原72项已逐项修复或迁移，无skip/xfail掩盖。最终回归范围为完整 tests/agentflow；历史 tests/test_agentflow_v1 等整个仓库测试不在本轮全量结论中。逐项对应关系见下表和运行审计 migration_audit.json。

实际实现修复：research plan completion 原返回未定义 warnings，修为显式结构补全审计；Stage1.initialize 接受 dataclass 输入时统一序列化；正式 scripts/run_agentflow_fixed_test.py 改为一对一十一类映射及原始Top3，删除旧collapse/独立D分数字段。正式配置继续选择 Direct Planner prompt 和实际 JSON Schema。通用 PlanningAgent 的旧合同默认模板仅供历史调用/单元边界；正式 factory 使用配置明确指定 Direct 模板。该兼容默认不作为正式运行资产选择依据。

测试迁移：旧七类、mandatory task、Pipeline B、校准双条件多轮Runtime断言替换为十一类独立候选、普通HGD/LGD/reactive路由、可信视觉选项极性、单轮预算、无独立任务、原始MIL回退和恢复身份隔离；旧双条件数学策略单元测试继续保留。CONCH全局路径当前使用全片物理网格，QC验收使用该网格覆盖守恒，保留来源复用/失败重试测试，不再将旧候选QC标签当作新网格QC结果。静态旧feature-kernel fixture单独保留，禁止注入Direct运行。

环境修复仅用于测试进程：patho-r1环境安装 opencv-python-headless==4.10.0.84；LD_LIBRARY_PATH 前置该环境 nvidia/nvjitlink/lib，torch 2.5.1+cu121 导入成功。不改共享CUDA库、不启动或重启模型。GPU4服务只读 GET http://127.0.0.1:18211/health，ready、cuda_visible_devices=4、model_load_count=1，支持mcq_roi_context_v1；healthz为404，不能据此误判服务失败。未发出真实VLM生成请求。

最终回归命令：

```bash
LD_LIBRARY_PATH=/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH PYTHONPATH=src /data1/yuexin/.conda/envs/patho-r1/bin/python -m pytest tests/agentflow -q --disable-warnings --tb=short --junitxml=run/agentflow_direct_11class_offline_20261223_v2/regression_final.xml
```

结果：668 passed、0 failed、0 skipped、47 subtests passed、15 warnings。没有ignore任何模块。compileall通过。日志/JUnit/逐项迁移审计/服务健康结果保存于 run/agentflow_direct_11class_offline_20261223_v2。

完整离线视觉链使用 test_mcq_formal.py 的 test_whole_component_flow_and_context_boundary_padding：真实运行 Stage1 验证与初始化（TAD=.35、TA=.28、TVAD=.20，原始11类）→正式Direct Planner模板与schema（脚本响应，3动态Partial线索，含普通HGD目标）→CONCH focal排序适配（模拟分数）→实际PIL图像WSI裁取（256² ROI与5×context，边界padding/中心注册）→双图MCQ输入装配与原始响应解析（6组图）→IndependentTargetAssessor（三组）→可信option表回填与来源验证（故意伪造的FORGED选项不能覆盖真实MCQ选择）→Stage5 score_fusion（一组）→一次归一化与全局argmax=TAD。不是跳过视觉步骤或直接注入最终概率的替代测试。

正式模板链单独命令使用 AGENTFLOW_OFFLINE_ARTIFACT_DIR 指定全新 visual_chain_formal 目录运行上述单测试，1 passed；原始Stage1输入、Planner request/output、实际图像、MCQ sample mapping/raw response、Chief请求/输出、融合请求/输出及 offline_validation.json 完整保存。合成图像不是病理真值；Planner/CONCH/VLM/Chief均为有审计的离线响应，真实模型推理0次，不作HGD/LGD识别准确率或真实诊断效果声明。全局测量路由由完整套件的 compositional_reuse/global_grid/score_fusion 等测试另外覆盖，本端到端示例的三条动态目标均为Partial，不冒称含实际Global测量。DSMIL checkpoint、模型、倍率和取样参数未变。

以下为上一轮72项的逐项处置（同一测试文件中的被取消场景以新合同替换，其余保留原断言）：

| 原失败节点 | 处置及覆盖位置 |
|---|---|
| `tests/agentflow/runtime/test_compositional_reuse.py::CompositionalReuseTest::test_fresh_runtime_reuses_persisted_measurement_after_resume` | 保留输入身份/缓存/重试；QC断言采用当前全片物理网格及覆盖守恒；`tests/agentflow/runtime/test_compositional_reuse.py` |
| `tests/agentflow/runtime/test_compositional_reuse.py::CompositionalReuseTest::test_two_clues_across_rounds_make_one_http_call_and_one_measurement` | 保留输入身份/缓存/重试；QC断言采用当前全片物理网格及覆盖守恒；`tests/agentflow/runtime/test_compositional_reuse.py` |
| `tests/agentflow/runtime/test_compositional_reuse.py::test_partial_retry_supersedes_previous_measurement` | 保留输入身份/缓存/重试；QC断言采用当前全片物理网格及覆盖守恒；`tests/agentflow/runtime/test_compositional_reuse.py` |
| `tests/agentflow/runtime/test_compositional_reuse.py::test_runtime_ratio_uses_canonical_image_qc` | 保留输入身份/缓存/重试；QC断言采用当前全片物理网格及覆盖守恒；`tests/agentflow/runtime/test_compositional_reuse.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_foreign_label_and_answer_fields_never_enter_prior` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_local_input_failure_retains_legal_exact_mil_fallback` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_durable_runtime_result_recovers_without_new_model_call` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_interruption_allowance_is_finite_and_all_attempts_retained` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_real_process_kill_retains_attempt_and_resume_uses_new_directory` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_source_mutation_during_case_prevents_sealing` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_fixed_test_records.py::test_first10_controller_and_independent_scoring_keep_failed_cases` | 修复正式固定队列脚本仍调用已删除collapse函数；保留来源/失败/中断/恢复/人口断言；`tests/agentflow/runtime/test_fixed_test_records.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[support-strict-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[support-research-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[support-research-True]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[not_observed-strict-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[not_observed-research-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[not_observed-research-True]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[failure-strict-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[failure-research-False]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_independent_runtime.py::test_main_runtime_independent_classification_chief_final_order[failure-research-True]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_independent_runtime.py` |
| `tests/agentflow/runtime/test_mcq_formal.py::FormalMCQTest::test_whole_component_flow_and_context_boundary_padding` | 迁移为真实十一类Stage1+正式Planner schema+像素裁图+盲MCQ+目标评估+一次融合；`tests/agentflow/runtime/test_mcq_formal.py` |
| `tests/agentflow/runtime/test_neutral_group_runtime.py::test_production_orchestrator_consumes_neutral_targets_before_final_fusion` | 修复共享fixture迁移；原边界断言保持；`tests/agentflow/runtime/test_neutral_group_runtime.py` |
| `tests/agentflow/runtime/test_pipeline_identity_budget.py::IdentityBudgetTest::test_split_budgets_allow_morphology_after_one_dysplasia_action` | 迁移为无独立Dysplasia消耗、共享形态预算及单轮上限；`tests/agentflow/runtime/test_pipeline_identity_budget.py` |
| `tests/agentflow/runtime/test_stage_runtime.py::RuntimeBoundaryTest::test_accepted_duplicate_stops_and_resume_does_not_reset_budget` | 保留阶段边界/恢复/批量动作；登记Stage0候选适配依赖，取消独立reviewer调度期望；`tests/agentflow/runtime/test_stage_runtime.py` |
| `tests/agentflow/runtime/test_stage_runtime.py::RuntimeBoundaryTest::test_dependency_boundaries` | 保留阶段边界/恢复/批量动作；登记Stage0候选适配依赖，取消独立reviewer调度期望；`tests/agentflow/runtime/test_stage_runtime.py` |
| `tests/agentflow/runtime/test_stage_runtime.py::RuntimeBoundaryTest::test_mandatory_and_normal_share_stage_instances` | 保留阶段边界/恢复/批量动作；登记Stage0候选适配依赖，取消独立reviewer调度期望；`tests/agentflow/runtime/test_stage_runtime.py` |
| `tests/agentflow/runtime/test_stage_runtime.py::RuntimeBoundaryTest::test_runtime_executes_all_feasible_actions_from_one_plan` | 保留阶段边界/恢复/批量动作；登记Stage0候选适配依赖，取消独立reviewer调度期望；`tests/agentflow/runtime/test_stage_runtime.py` |
| `tests/agentflow/runtime/test_task_intent_runtime.py::TaskIntentRuntimeTest::test_dysplasia_clue_attaches_to_existing_task_without_second_reviewer_task` | 迁移为动态HGD普通请求及稳定来源身份，无mandatory替代；`tests/agentflow/runtime/test_task_intent_runtime.py` |
| `tests/agentflow/runtime/test_task_intent_runtime.py::TaskIntentRuntimeTest::test_repeated_high_grade_clue_across_rounds_is_idempotently_attached` | 迁移为动态HGD普通请求及稳定来源身份，无mandatory替代；`tests/agentflow/runtime/test_task_intent_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_changed_capabilities_invalidate_queue_and_force_reevaluation` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_high_confidence_optional_unexecuted_clues_finalize_morphology` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_high_confidence_still_executes_a_valuable_task` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_high_value_failed_tool_cannot_certify_exhaustion` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_invalid_roi_queue_stays_unknown` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_no_more_tasks_but_low_confidence_returns_uncertain` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_two_condition_runtime.py::TwoConditionRuntimeTest::test_replay_rejects_calibration_policy_change_and_keeps_budget` | 替代旧多轮/七类校准门控为单轮预算、原始MIL、恢复隔离与完整十一类状态；`tests/agentflow/runtime/test_two_condition_runtime.py` |
| `tests/agentflow/runtime/test_upstream_research.py::test_plan_is_completed_without_inventing_findings` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_upstream_research.py` |
| `tests/agentflow/runtime/test_upstream_research.py::test_nullable_auxiliary_plan_fields_are_defaulted` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/runtime/test_upstream_research.py` |
| `tests/agentflow/stage1/test_generation.py::HypothesisStageTest::test_default_initialization_has_no_planning_templates_or_evidence` | 迁移为11状态及原始MIL Top3，可含SSL和SSLD；`tests/agentflow/stage1/test_generation.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_configured_three_clues_retries_without_truncating_and_keeps_handoff` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_flexible_polarity_and_ungrounded_pairs_are_valid` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_h1_anchored_plan_reaches_stage3_without_adding_h2_h3` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_missing_stage2_dysplasia_field_does_not_disable_independent_runtime_task` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_optional_legacy_dysplasia_metadata_is_validated_without_rewriting` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_ratio_normalization_keeps_raw_output_and_clears_binary_polarity` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_scope_and_visual_options_survive_stage2_validation` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_stage3_request_preserves_scope_and_options` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_stage_entry_keeps_raw_model_output_and_original_priorities` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_planning_boundary.py::PlanningBoundaryTest::test_subtype_only_plan_without_dysplasia_tasks_reaches_stage3` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_planning_boundary.py` |
| `tests/agentflow/stage2/test_single_primary_magnification.py::test_single_primary_scale_accepted[scales0]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_single_primary_magnification.py` |
| `tests/agentflow/stage2/test_single_primary_magnification.py::test_single_primary_scale_accepted[scales1]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_single_primary_magnification.py` |
| `tests/agentflow/stage2/test_single_primary_magnification.py::test_single_primary_scale_accepted[scales2]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_single_primary_magnification.py` |
| `tests/agentflow/stage2/test_single_primary_magnification.py::test_single_primary_scale_accepted[scales3]` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_single_primary_magnification.py` |
| `tests/agentflow/stage2/test_single_primary_magnification.py::test_model_retry_preserves_rejected_multiscale_plan` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage2/test_single_primary_magnification.py` |
| `tests/agentflow/stage3/test_task_intent.py::TaskIntentTest::test_stage3_drops_standalone_dysplasia_action_and_keeps_raw_plan` | 迁移为HGD/LGD/reactive和结构目标统一普通路由；`tests/agentflow/stage3/test_task_intent.py` |
| `tests/agentflow/stage3/test_task_intent.py::TaskIntentTest::test_three_intents_have_distinct_pipeline_handling` | 迁移为HGD/LGD/reactive和结构目标统一普通路由；`tests/agentflow/stage3/test_task_intent.py` |
| `tests/agentflow/stage4/test_fixed_test_B_context.py::test_B_exact_system_and_user` | 当前配置迁移为双图MCQ prompt，保留盲化上下文可见性；`tests/agentflow/stage4/test_fixed_test_B_context.py` |
| `tests/agentflow/stage4/test_independent_classified.py::test_scalar_planner_rejects_arrays_and_hidden_context` | 修复研究结构补全未定义变量及规划fixture；删除占位Dysplasia，保留原始输出/重试/几何边界；`tests/agentflow/stage4/test_independent_classified.py` |
| `tests/agentflow/stage4/test_unified_morphology.py::UnifiedMorphologyTest::test_stage3_targets_come_from_stage2_not_selector` | HGD保持原目标及普通MORPHOLOGY/subtype_evidence路由；`tests/agentflow/stage4/test_unified_morphology.py` |
| `tests/agentflow/stage5/test_absence_significance.py::AbsenceSignificanceTest::test_option_expansion_and_dysplasia_binding` | 删除按目标名称自动支持所有D类期望，保留可信选项映射及absence scope；`tests/agentflow/stage5/test_absence_significance.py` |
| `tests/agentflow/stage5/test_chief_evidence_assessment.py::ChiefAssessmentTest::test_direct_runtime_assesses_once_then_explanation_failure_preserves_prediction` | 修正十一类Runtime与七类fixture混用；已取消root handoff改测Direct不注册任务；`tests/agentflow/stage5/test_chief_evidence_assessment.py` |
| `tests/agentflow/stage5/test_chief_retry.py::ChiefAssessmentTest::test_direct_runtime_assesses_once_then_explanation_failure_preserves_prediction` | 修正十一类Runtime与七类fixture混用；已取消root handoff改测Direct不注册任务；`tests/agentflow/stage5/test_chief_retry.py` |
| `tests/agentflow/stage5/test_chief_retry.py::test_unified_root_handoff_records_budget_block_and_direct_stops` | 修正十一类Runtime与七类fixture混用；已取消root handoff改测Direct不注册任务；`tests/agentflow/stage5/test_chief_retry.py` |
| `tests/agentflow/stage5/test_dysplasia_evidence_groups.py::DysplasiaEvidenceGroupsTest::test_groups_roundtrip_and_persist_without_mixing_contributions` | 迁移为可信极性、LGD无自动D支持、普通分组及无family守恒；`tests/agentflow/stage5/test_dysplasia_evidence_groups.py` |
| `tests/agentflow/stage5/test_dysplasia_evidence_groups.py::DysplasiaEvidenceGroupsTest::test_historical_missing_group_is_classified_by_task_purpose` | 迁移为可信极性、LGD无自动D支持、普通分组及无family守恒；`tests/agentflow/stage5/test_dysplasia_evidence_groups.py` |
| `tests/agentflow/stage5/test_dysplasia_evidence_groups.py::DysplasiaEvidenceGroupsTest::test_independent_pipeline_is_accepted_after_contract_validation` | 迁移为可信极性、LGD无自动D支持、普通分组及无family守恒；`tests/agentflow/stage5/test_dysplasia_evidence_groups.py` |
| `tests/agentflow/stage5/test_dysplasia_evidence_groups.py::DysplasiaEvidenceGroupsTest::test_reviewed_dysplasia_never_changes_subtype_scores_or_confidence` | 迁移为可信极性、LGD无自动D支持、普通分组及无family守恒；`tests/agentflow/stage5/test_dysplasia_evidence_groups.py` |
| `tests/agentflow/stage5/test_dysplasia_evidence_groups.py::DysplasiaEvidenceGroupsTest::test_runtime_resume_after_review_reuses_pipeline_b_without_ranking_leakage` | 迁移为可信极性、LGD无自动D支持、普通分组及无family守恒；`tests/agentflow/stage5/test_dysplasia_evidence_groups.py` |
| `tests/agentflow/stage5/test_dysplasia_presence.py::test_unified_root_executes_presence_in_single_pass` | 已取消root presence执行改测Direct零专属预算无独立任务，保留legacy合同单元测试；`tests/agentflow/stage5/test_dysplasia_presence.py` |
| `tests/agentflow/stage5/test_layered_validation.py::test_taxonomy_collapse_sums_stances_without_duplicate_contributions` | 迁移为SSL与SSLD独立证据效应，不再抵消或合并；`tests/agentflow/stage5/test_layered_validation.py` |
| `tests/agentflow/stage5/test_layered_validation.py::test_nested_planning_extra_fields_do_not_block` | 迁移为SSL与SSLD独立证据效应，不再抵消或合并；`tests/agentflow/stage5/test_layered_validation.py` |
| `tests/agentflow/stage5/test_two_condition_decision.py::TwoConditionDecisionTest::test_incremental_empty_plan_allowed_but_full_plan_not` | 修复共享fixture迁移；原边界断言保持；`tests/agentflow/stage5/test_two_condition_decision.py` |

### 2026-12-23 Stage 1 高差距直接输出方案（历史设计，已由下方实施记录更新）

用户提出 Top1Hypothesis 明显领先时直接输出诊断并跳过鉴别。此方案按此前概率差讨论解释为原始十一类 DSMIL 全量概率中 p1-p2>0.80，严格大于，等待用户审阅；不是 p1>0.80，也不做七类合并或 Top-3 内重新归一化。拟新增显式 stage1_early_exit 配置，绑定当前 direct_11class 与 DSMIL 10x fold-0。Stage 0 保持当前行为，Stage 1 成功校验、初始化及来源落盘后，在首次 Stage 2 前判断。命中后代码直接产生 Top-1 研究诊断及原始十一类分布，跳过 Stage 2–5 和所有 Chief 模型调用；未命中沿用现流程。缺失、非有限、越界、类别不全、身份不一致或概率和异常的输入不能触发。已有后续证据/已执行阶段的恢复任务不重新按初始 MIL 截断。

拟新增输出来源 stage1_mil_early_exit、停止原因 stage1_margin_exceeded、门槛与实际差距、原始预测及模型身份，并显式记录跳过阶段；复用最终产物合同与落盘出口，避免进入 Stage 5 融合重写结论。保留研究预测与证据验证结论区分，不虚构形态证据或把未执行的异型增生评估标为完成。配置进入运行指纹，历史运行和缓存不可混用。本次仅记录设计，未修改源码、schema、运行 YAML 或启动模型。

本次只读重算历史 fold-0 predictions.csv：严格 >0.80 命中218/811，Top-1正确183、错误35，命中组准确率83.94%，恰等于0.80的病例为0。尚无新路由端到端验证，也无未命中593例经当前 AgentFlow 后的整体准确率。实施验证应覆盖阈值边界、原始十一类排序、无效输入、关闭开关、恢复行为、命中时下游零调用、最终结果序列化和页面显示；用固定811清单离线核对路由分组，再独立报告两路准确率、耗时和整体结果。此阈值已参考test统计，不能称为未见test的调参结果。


### 2026-12-23 Stage 1 高差距直接输出实施

已实现 `stages/stage1_hypothesis/early_exit.py`，Runtime 在 Stage 1 校验、初始化及来源落盘后、首次 Stage 2 前调用。配置 `stage1_early_exit: {enabled: true, probability_space: raw_11class, metric: top1_minus_top2, operator: ">", threshold: 0.80}` 已加入当前五份 `runtime*.yaml`（包括当前采用 direct_11class 的 runtime_v1）；程序调用未提供配置时关闭。配置纳入运行策略指纹，改配置需使用新输出目录，不能复用旧缓存。

概率取 DSMIL 原始十一类，TA/TAD 等独立参与排序，不进行 Top-3 归一化。用序列化概率的十进制差严格比较门槛，0.90−0.10=0.80 不命中。Stage 1 原合同仍检查类别、有限值、概率和、种子及来源；提前分支额外核对配置 checkpoint 路径、模型版本与各 seed 模型身份，不匹配走异常失败处理。只允许全新初始化且无既有证据/观察的任务触发；恢复的普通流程不新触发，已经提前结束的任务可幂等恢复。

命中输出复用 `AgentFlowV2Result` / `ChiefDecision` 合同及 state/trace/manifest/final_decision 落盘。来源 `stage1_mil_early_exit`、停止原因 `stage1_margin_exceeded`；记录原始十一类概率、Top-1/Top-2、差距、完整配置、checkpoint 和 provenance。兼容已有展示同时提供 hypothesis 概率映射及 dataset_prediction 原始分布。最终标签为研究预测，validated_decision 为 not_validated，dysplasia 为 not_run，诊断校准置信度为空，未调用 Chief、未融合形态证据。Stage 2–5 与 Chief 明确标记 not_run。固定 test 审核页 renderer 增加“DSMIL 直接输出，达到提前结束门槛，未执行鉴别诊断。”及完整门槛/来源明细；不改写历史页面或运行产物。

离线验证：`PYTHONPATH=src:tests /data1/yuexin/.conda/envs/patho-r1/bin/python -m pytest tests/agentflow/test_stage1_early_exit.py tests/agentflow/test_direct_11class.py tests/agentflow/runtime --ignore=tests/agentflow/runtime/test_qwen_adapter.py -q --tb=short`：初版 113 passed / 14 subtests passed（13 条既有弃用警告）；新增无效输入及不命中原流程覆盖后，early_exit 单文件最终 13 passed（含普通流程恢复不重新判断门槛）。验证包括严格边界、Top-1>80%但差距不足、独立TA/TAD、完整分布、关闭配置、模型身份冲突、无效概率、命中下游零调用、结果序列化与重复恢复。未启动真实模型、未重跑811例、未宣称诊断效果或实际节省耗时；页面分支仅代码检查，尚未真实浏览器验收。此前 test 统计及调参暴露边界仍适用。


### 2026-12-23 全test811完成与最终11类分组

全量服务08:00:25正常结束，811例均处理、809例有输入、HP/IP各1例空输入、失败0；156111张patch分类，T/V/S=63852/51423/40836。GPU进程已结束，inactive是正常完成而非仍运行。按用户要求再次汇总原始11类GT，固定最终快照与完整病例/patch加权统计写入fulltest目录final_11class（case_snapshot/class_summary CSV、summary JSON、报告与独立HTML）。263/264例旧中期快照保持原样。

最终核查全部811个坐标CSV行数与各病例input一致，逐patch原始cosine argmax全部一致，单病例patch ID无重复；156111条成功分类和11组计数相符，最终目录0 PNG/JPEG/PT/NPY。809有效病例用于病例等权平均，空输入保留在811分母且不填0比例。8个病例与参考来源重合、参考非train-only及病理无patch真值限制仍适用；不报告十一类诊断准确率/组织面积或模型改进。最终图表不再标“进行中”。未新增模型调用或改预测，未保存patch。

### 2026-12-23 根据 811 例分组观察细化 Global CONCH 融合提示

修改 [最终分数主提示](prompts/stage5_score_fusion_v2.md) 和 [目标关系附录](prompts/neutral_target_fusion_relations_v2.md) 第 3 条。全量中 809 例有输入，分组关联只用于提示潜在混杂，不推定 HGD 导致分类偏移。提示区分两个分母、管状与锯齿混淆、HGD 相关绒毛高估风险及局部与全局冲突处理。保留 11 类独立评分与 HGD 标签定义。未把类别均值或病例标签写入运行提示词，未加固定校正系数。该测试集已用于提示设计，同集复验只能作为探索性结果。

离线使用合成 payload 和模拟后端调用实际 score_fusion 模板装配，只有比例测量以及同时有局部评估两种场景均通过。核对发出的 system 消息与 prompt.json 一致，后者场景追加关系附录。未修改代码、配置、校验器或历史结果，未调用真实 DeepSeek 验证评分变化。

### 2026-12-23 精简最终融合提示词并明确局部证据优先级

默认分数主模板与局部附录按空白分词从 1577 词缩至 794 词。共享附录仅负责可评估性、方向、跨视野聚合和单目标强度。因旧 probability_fusion 同样使用该附录，同步将公共规则放入其主模板，保留各模式原有输出示例。未更改分数计算、Schema、校验器或模型调用次数。

离线以合成输入和模拟后端运行实际 fuse 装配，score_fusion 与 probability_fusion 各覆盖仅测量和同时有局部目标两种情况。四种组合均通过，发送与落盘文本一致，公共规则每次仅一份，输出字段与模式匹配。未调用真实 DeepSeek，未验证评分变化。

### 2026-12-24 明确 5× context 用于判断解剖地标

更新 roi_context_mcq_v1.md，明确 ROI 仅见隐窝轴段时，若能在背景图追踪同一隐窝到基底，可采用该地标。visible_findings 说明地标来源，双图仍不足时在 limitations 记录缺失地标或无法确认的对应关系。保留输入顺序、原输出字段和校验逻辑。离线 test_mcq_formal.py 6 项通过，1 条依赖弃用警告。尚未重跑真实 VLM，未验证拒答率或地标判断正确率变化。

### 2026-12-24 精简双图 MCQ 提示词并区分匹配状态

roi_context_mcq_v1.md 静态正文按空白切分由 364 词缩至 282 词，不含运行时追加的问题和选项。保留先看 5× context、再以 ROI 核对同一结构的规则，明确 partial 的可答条件、四种 fit_status 和两个 ID 字段的对应关系。VLM 只见选项文本与随机编号，因此明确以描述无法评估的选项为退出项。六个输出字段、代码和校验器不变。正式 MCQ 离线测试 6 项通过，未使用真实 VLM 验证拒答或换序变化。

### 2026-12-24 取消 VLM 信息充分性前置判断

更新 roi_context_mcq_v1.md，替代同日先筛查再选择的规则。保留 5× 背景地标追踪，信息不足由 Stage 2 提供的选项表达，选中时保留实际编号供后端还原。六个输出字段、代码和校验器不变。test_mcq_formal.py 离线 6 项通过，未重跑真实 VLM。

### 2026-12-24 Direct Stage 2 模板与输出直通

按用户要求保留 morphological_definition 提问方式，精简模板、补 USA 边界和完整示例、统一双图不可评估描述、同维度选项、无诊断含义的编号、中性背景和可选全局比例。模板按空白分词从 2452 缩至 1832。独立 CLI 与五份配置使用同一正式模板。删除两套输出校验、research 补写、Schema 调用及独立数量重试，保留原请求、解析、比例规范化和下游执行边界。

迁移旧测试预期，覆盖缺字段、额外字段、数量偏离时不修补且不重试。Direct 测试使用完整诊断名称，无独立强制筛查。离线将新版示例经模拟规划传入 Stage 3，得到一条比例与两条局部请求。运行 tests/agentflow 及 tests/test_agentflow_v2_llm_planning.py，排除 tests/agentflow/runtime/test_qwen_adapter.py，701 项和 59 个子测试通过，13 条警告。未调用真实 DeepSeek、VLM 或重跑病例。

### 2026-12-24 22 例分层选样和离线核对

第 13 节新增均衡测试方案。run/agentflow_balanced22_plan_20261224_v1 下已生成按类别、分差分层的独立子集与可复现脚本。核对原 test、checkpoint、预测文件 SHA256，811 份概率逐值匹配，使用正式 early_exit.evaluate 逐一复核。22 个唯一 slide_id，各类别两例且各分差层一例，hp/yx 为 12/10。重读无 GT 输入和评估表、文件哈希及 22 例门槛通过，WSI 路径存在、UNI H5 的 features/coords 非空等长、Stage 0 mask 非空。未重新解码 WSI、调用模型或执行完整流程，尚无新预测。


### 2026-12-24 Global实际裁图恢复5×

按用户要求将当前正式Global/COMPOSITIONAL_RATIO实际输入从2.5×切回5×，保持256×256无框图。global_grid.build_global_grid_rows仍从WSI level0原点生成无重叠网格，视野/步长由1024µm缩为512µm，实际输出2µm/px；level0 tile尺寸按真实mpp_x/y分别计算。patch ID改为__5x__，输入magnification、registration及coverage.grid_magnification一并更新。mask覆盖>=.30、scope及既有分类协议沿用；source_magnification配置本来为5，无需改其值。Partial ROI/5×context与独立图像原型实验不改。

正式direct_11class运行prompt的Global说明/JSON示例改为magnification=5；兼容unified_independent运行资产也同步5，不留下规划2.5而执行5的声明冲突。Runtime策略指纹更新global_crop=5x_256_wsi_grid_v3，历史2.5输入结果不能当作新5×运行恢复。历史实验文件、冻结运行、服务和模型权重未修改；本次未启动或重跑真实模型实验。

验证：pytest定向global_crop、compositional_reuse、mcq_formal、direct_11class共25 passed、6 subtests passed，1条既有anyio弃用告警；改动源码py_compile通过。真实栅格验证WSI原点、5×/256²、2µm/px、512µm步长、无重叠、5×ID和新网格mask筛选；另保留显式2.5× context helper兼容测试，不是当前Global默认。未运行完整CI或真实WSI模型质量评估。


### 2026-12-24 Balanced22 正式执行入口、首批技术修复与版本隔离

用户授权的 2＋20 实验已启动，方案、版本边界、真实输入/输出与当前进度记于第 13 节。新增 `run_agentflow_balanced22.py`、`report_agentflow_balanced22.py`、`finish_agentflow_balanced22.py`，复用 GPU2 CONCH / GPU4 VLM。v1 在诊断模型前发生缓存反序列化错误；v2 首例最终 Chief 截断并按原策略 MIL 回退，未扩展到剩余20；两版均保留且不计入正式结果。v3 重新冻结并从首批开始，首例已完成真实分数融合，第二例进行中。

最终融合输入对两处 Global aggregate composition 投影采用摘要，逐 patch 原始记录不改；运行指纹加入摘要策略及最终输出预算。本实验冻结最终 Chief 为12000 tokens，默认配置仍为6000；没有新增诊断校验器、选项换序组或改动运行 prompt。60 项定向离线回归通过，真实首例请求由790634降至60566 prompt tokens且响应完整；两版本响应不可作为可控效果对照。网页初始22行、搜索与缩略图的 Chromium 检查通过；未完成全22例封存、GT评分或最终浏览器验收。后台自动后处理只在首批检查通过后继续，最终状态以实际产物为准。


### 2026-12-24 Balanced22 v3 首批验收与第二批启动

两例已封存、完成真实 score fusion 且均无 MIL 回退。首例保持TVAD；第二例由TVA改为TSAD，按用户提供GT未纠正至SSLD。25个ROI/context双图、5个目标Chief、最终两次正常融合、各阶段thinking/high和模型身份核对；52张展示图像与25个定位框通过Chromium。Stage2额外一次length重试与第二例模型调用前的协调中断/拒绝恢复均保留，未据判错改版。v3源码/配置保持冻结，两例计入最终22；后台协调服务已放行余20并启动第3例。全22例统一封存、GT/MIL评分与最终网页验收尚在等待，主文档第13节及实际run目录为当前状态来源。


### 2026-12-24 Balanced22 v3 最终自动封存对照

22 例推理产物已逐例封存，封存哈希复核后独立读取 GT。产物目录 `run/agentflow_balanced22_20261224_v3`，网页 `index.html`，逐例对照与指标 `evaluation/`。以下数值由已保存结果计算，不代表独立未见测试或临床性能。

MIL 正确 14/22；AgentFlow 正确 9/22；成功融合纠错 0；错误引入 5；净纠错 -5；MIL 回退 2；技术失败 0；无输出 0。浏览器检查 22 例页面与 582 张图像通过。形态学合理性仍需人工复核，特殊病例列表已保存。

### 2026-12-24 Balanced22 v3 封存后只读复核

[逐例复核页](../../run/agentflow_balanced22_v3_review_20261224/index.html) 和同目录 analyze.py、cases.csv、tasks.csv、samples.csv、stage2_budget.csv 读取 v3 已保存结果，不重跑推理。5 例改错均由基础类转入 D 类，4 例无全局测量。56 条 partial 任务每条均有 5 个不同 ROI 哈希，每条内部所有非拒答单选均映射到同一原选项。265 次单选中，251 次与题干和选项去常用词后的英文词集合 Jaccard 唯一最高项一致。该事后文字基线不能区分定向检索富集、题干暗示和真实形态一致。59 个目标关系均为 support，295 个目标与图像关系无 conflict。Stage 2 首次截断 14/22，12 例重试成功。只读检查核对 280 个观察 ID 与图像文件存在性，未做病理阅片、因果验证或浏览器验收。原封存、生产代码及 prompt 未改。


### 2026-12-24 Balanced22 v3 Partial VLM 选择分布只读汇总

读取正式v3的56条Partial、280个已保存MCQ样本，按原选项supports/opposes与clue的supports_if_present/opposes_if_present同向/反向区分阳性/阴性，intermediate_or_mixed列中立，不按随机字母或OPT_A/OPT_B固定赋极性。回答级阳性265（94.6429%）、阴性0、中立0、无法评估15（5.3571%），无其他状态。15次无法评估均为fit_status=unassessable且selected_choice_id=null，实际选中unassessable选项数为0；265次有效单选全部为阳性，不能把这解释为病理阳性率或选项正确率。未调用模型、读取GT或修改推理结果。逐样本CSV及口径/逐例JSON保存于本版analysis/partial_vlm_choice_samples.csv与partial_vlm_choice_summary.json。


### 2026-12-24 当前版本 GitHub 发布冻结

按用户要求固定当前 AgentFlow（与Balanced22 v3运行冻结源码/配置/prompt哈希一致），使用独立发布分支 `release/agentflow-balanced22-v3-20261224` 和标签 `agentflow-balanced22-v3-20261224`，保留原工作区及无关未提交变更。发布包括AgentFlow、Mucosa/Morphology运行依赖、配置、运行prompt、Schema、相关脚本和测试；机器可读锁定清单、实验实际12000-token冻结配置与汇总指标位于 `projects/agentflow/releases/balanced22_v3_20261224/`。不上传API密钥、WSI/ROI图像、权重、UNI特征和原始run目录；本地模型与服务环境仍需另行配置，源码快照不等于可无外部资源直接运行。验证和推送状态将在完成后记录。

发布验证：独立源码目录首次运行 tests/agentflow＋test_agentflow_v2_llm_planning（排除需本地模型的test_qwen_adapter），693 passed、5 failed、4 skipped、59 subtests passed；失败为4项缺本地密钥文件及1项缺历史generation_request。补充仅本地忽略的非真实密钥占位文件及历史资产后，5项失败复核全部通过，未修改推理实现或测试断言。4项历史资产依赖仍跳过，不宣称无外部资产的全绿CI。实际密钥扫描无命中，新发布文件无超过10MiB；WSI/ROI、权重和原始run不进入提交。发布采用独立分支及附注标签，远端refs在推送后核对。

冻结保留已有文件字节；git diff --check 检出了已有CSV的CRLF及其他空白告警，未为清理格式改写冻结源码。密钥/大文件检查及实际测试结果见发布validation.json。
