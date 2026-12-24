# 工作区目录

2026-11-05 按工作线整理。实验产物和独立工具已搬入对应目录，旧地址保留相对符号链接。

| 目录 | 内容 |
| --- | --- |
| [projects/agentflow](projects/agentflow/) | 当前 AgentFlow v2、DSMIL 初始化、证据闭环、运行与 CI 入口、架构图。 |
| [projects/morphology_library](projects/morphology_library/) | 形态学知识库、书源抽取、检索、图注审核和 clean 索引。 |
| [projects/annotation-system](projects/annotation-system/) | 独立 React/Vite 专家标注及形态库审核工具，含原有本地依赖和静态资源。 |
| [projects/architecture_baselines](projects/architecture_baselines/) | Frozen CONCH / MIL 基线、历史 Architecture 实验。 |
| [projects/conch_text_architecture](projects/conch_text_architecture/) | CONCH 文本提示词评测、专家 benchmark 和评测打包。 |
| [projects/wsi_screening](projects/wsi_screening/) | WSI 全片铺砖、多模型组织筛查和模型服务入口。 |
| [projects/mucosa_extractor](projects/mucosa_extractor/) | Mucosa 提取及 5x manifest。 |
| [projects/slide_memory](projects/slide_memory/) | 区域记忆和导航覆盖实验。 |
| [projects/trace_supervision](projects/trace_supervision/) | 教师轨迹、监督数据、自动复核和轨迹可视化。 |
| [projects/legacy_agent](projects/legacy_agent/) | 早期 Agent、十例/百例 harness、dashboard 和历史运行。 |
| [external/PathFound](external/PathFound/) | 保留自身 `.git` 的独立外部项目。 |
| [shared/models](shared/models/) | 共用模型、权重和模型代码。 |
| [shared/cache](shared/cache/) | 共用缓存。 |
| [shared/service_logs](shared/service_logs/) | Qwen / Chief 等服务日志。 |
| [references/article](references/article/) | 论文和参考笔记。 |
| [archives/experiments](archives/experiments/) | 已冻结或被替代的历史实验与 provenance。 |

## 源码与运行

`src/adenoma_agent/` 仍是唯一 Python 包源码位置，`scripts/`、`configs/`、`tests/` 保持规范入口。各项目中的 `source/`、`scripts/`、`configs/` 链接到这些位置，编辑任何一端都是编辑同一文件。这些工作线复用同一个 Python 包与合同，不是十个互相独立的安装包。

Python 命令从仓库根目录执行，沿用已有环境。例如：

```bash
cd /data1/yuexin/Adenoma
/data1/yuexin/.conda/envs/patho-r1/bin/python projects/agentflow/scripts/run_agentflow_v2.py --help
PYTHONPATH=src /data1/yuexin/.conda/envs/patho-r1/bin/python projects/morphology_library/scripts/build_morphology_library.py --help
```

标注工具在自己的目录运行：

```bash
cd /data1/yuexin/Adenoma/projects/annotation-system
npm run dev
```

`data/` 继续作为共用输入数据，原始数据未搬迁。`docs/` 继续保存规范、合同和研究报告；[实验时间线](docs/work_timeline_20261105.md) 汇总各阶段工作。

## 兼容路径与搬迁清单

- 原 `artifacts/<运行名>` 指向 `projects/<工作线>/artifacts/<运行名>`；原缓存、服务日志和归档分别指向共用目录。
- 原 `annotation-system/`、`PathFound/`、`models/`、`article/` 和根目录架构图保留兼容链接。
- 历史 manifest 中已记录的绝对地址和旧命令可继续使用。新实验优先输出到对应项目的 `artifacts/`；沿用旧输出路径也会写入同一位置。
- 搬迁采用同文件系统重命名，没有复制大模型、删除实验、清理用户修改或改写 Git 历史。
- [完整搬迁和导航链接清单](docs/workspace_layout.json) 记录所有 old/new 地址。需要恢复时，按清单逆序检查旧地址确为对应链接，再移除该链接并将新地址移回；不要直接批量删除目录。

每个项目的 `artifacts/`、共享模型、外部仓库和本地生成的静态审核资源由 `.gitignore` 排除；代码、入口链接和整理文档可正常版本管理。历史归档中的 `README.md`、`provenance.json` 仍可提交。

当前系统 `python3` 版本过旧，AgentFlow 使用现有 `/data1/yuexin/.conda/envs/patho-r1/bin/python` 环境运行。
