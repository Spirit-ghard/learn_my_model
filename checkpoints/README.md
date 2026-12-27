# `checkpoints/` — 已训练完成的里程碑权重清单

本目录直接随代码仓库附带全部 **5 个旗舰 `12.2M` `LegoFlow` 权重**（每个 `47 MB`）以及 `v0 / v2` 历史消融权重，`git clone` 后即可免训练直接运行闭环评测：

| 权重文件 | 大小 | 参数量 | 对应任务与实测成绩 |
| :--- | :---: | :---: | :--- |
| `lzy_v4_lego_12m_best.pt` | 47 MB | `12.17M` | ★ **SO101-SpellLZY**（随机 30/30 `100%` · 追踪 20/20 `100%` · 300 局压测 `86.33%`） |
| `libero_spatial_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **LIBERO-Spatial**（官方 500 局 `98.20%`, 491/500） |
| `libero_object_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **LIBERO-Object**（官方 500 局 `99.60%`, 498/500，内置 `pca_pack`） |
| `libero_goal_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **LIBERO-Goal**（官方 500 局 `95.60%`, 478/500，内置 `pca_pack`） |
| `libero_10_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **LIBERO-Long (10)**（官方 500 局 `90.60%`, 453/500，内置 `pca_pack`） |
| `mini_my_model.pt` | 20 MB | `5.05M` | Phase 0 官方单蓝块基线（50 局 `84.0%`） |
| `mini_my_model_lzy.pt` | 20 MB | `5.05M` | Phase 1 `SO101-SpellLZY` v0 基线（`10.0%`） |
| `lzy_v2_dagger_best.pt` | 55 MB | `14.16M` | Phase 2A `SO101-SpellLZY` v2 L1+DAgger 天花板（`63.3%`） |

> **注（历史过渡模型 `v3`）**：`lzy_v3_rollflow_best.pt`（`38.77M`，`151 MB`）因超过 GitHub 单文件 `100 MB` 硬限制，已自动上传至本仓库的 **GitHub Releases (`v1.0.0`)**，如需复现 `v3` 消融可直接从 Releases 下载放回本目录即可：
> ```bash
> gh release download v1.0.0 -p lzy_v3_rollflow_best.pt -D ./checkpoints/
> ```
