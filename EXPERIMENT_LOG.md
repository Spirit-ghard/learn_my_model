# 实验里程碑与磁盘清理台账（`EXPERIMENT_LOG.md`）

> **完整科研思路、复现教程与 40 任务逐项成绩表请查阅 [`docs/`](docs/) 目录：**
> - 科研思路与模型拆解：[`docs/01_RESEARCH_STORY_AND_ARCHITECTURE.md`](docs/01_RESEARCH_STORY_AND_ARCHITECTURE.md)
> - 跨机器从零复现教程：[`docs/02_REPRODUCTION_GUIDE.md`](docs/02_REPRODUCTION_GUIDE.md)
> - 2,300 局超级评测完整数据：[`docs/03_COMPLETE_BENCHMARK_TABLES.md`](docs/03_COMPLETE_BENCHMARK_TABLES.md)

---

## 一、全链路科研里程碑（2026-12-25 — 2026-12-27）

| 阶段 | 任务 / 基准 | 模型与参数量 | 核心实测结果 |
| :--- | :--- | :--- | :--- |
| **Phase 0** | 官方单蓝块抓取入盒 | `mini_my_model` (`5.05M`) | 50 局闭环 **`84.0% (42/50)`** |
| **Phase 1** | 自建 `SO101-SpellLZY` 初版 `v0` | `mini_my_model` (`5.05M`) | **`10.0%`**（定位遮挡、双峰 IK、16× 分辨率过粗） |
| **Phase 2A** | `SO101-SpellLZY` `v2` + DAgger | `LZYPolicyV2` (`14.16M`) | `46.7%` → **`63.3%`**（触达 L1 多模态平均天花板） |
| **Phase 2B** | `SO101-SpellLZY` `v3` Flow Matching | `RollFlowPolicy` (`38.77M`) | 随机 **`90.0% (27/30)`**，扰动 **`90.0% (18/20)`**（追回 `100%`） |
| **Phase 3** | `SO101-SpellLZY` `v4` 四积木极简瘦身 | **`LegoFlowPolicy` (`12.17M`)** | 标准集 **随机 `100% (30/30)` + 追踪 `100% (20/20)`**；300 局压测 **`86.33%`**（唤醒恢复 **`97.62%`**） |
| **Phase 4** | 官方全量 40 任务 `LIBERO`（2,000 局） | **`LegoFlowPolicy` (`12.16M`)** | **总计 `96.00% (1,920/2,000)`**：Spatial `98.2%` · Object `99.6%` · Goal `95.6%` · Long `90.6%`（`18/40` 任务满分 `50/50`） |

---

## 二、磁盘清理与仓库整洁记录

已全部清理可重建的超大临时数据与重复中间产物，仅保留精简代码、全部 9 个里程碑 `.pt` 权重、超级评测 JSON、核心 GIF 与 4 张 2880×1620 科研展示图：
- 已清理 `data/so101_blue_cube_200ep_144x192.npz` (`4.8 GB`)
- 已清理 `data/lzy_v2_400ep_144x192` (`13 GB`)、`data/lzy_v2_dagger_clean` (`3.4 GB`)、`data/lzy_v4_dagger_onpolicy` (`2.3 GB`)
- 已清理 `data/libero_{spatial,object,goal,10}_128x128`（共 `~12 GB`）及 `~/.cache/huggingface/hub/datasets--lerobot--libero`
- 历史消融代码归档至 `archive_ablations/`，可视化脚本归档至 `viz/`，所有文本日志归档至 `outputs/logs/`，全部脚本已消除本机硬编码路径，支持一键跨机器迁移复现。
