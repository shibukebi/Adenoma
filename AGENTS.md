# 仓库维护指引

## AgentFlow

- AgentFlow 的唯一项目维护文档为 `projects/agentflow/README.md`，开始相关工作前先阅读。
- 本约定覆盖 `projects/agentflow/`、`src/adenoma_agent/agentflow/`、AgentFlow 相关脚本、配置、测试，以及相连的模型服务、Mucosa / Morphology Library 集成变更。
- 方案、接口、实现、配置、验证或待办变化时，更新该 README 对应章节并追加变更记录。区分设计、实际实现、当前配置、离线验证与真实模型验证。
- 不再新建平行的 AgentFlow 模块说明、阶段方案或实施报告。旧说明只作跳转，`projects/agentflow/archive/` 为冻结历史，不继续编辑。
- 代码、配置、schema、测试、运行 prompt 在各自规范位置修改，同时在主文档记录变化。`projects/agentflow/prompts/` 两份 Markdown 是运行资产，必须保留有效路径，不以项目说明替代。
- 无关的已有工作区变更保留原样；按实际改动范围验证，在主文档如实记录验证边界。
