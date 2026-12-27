# `archive_ablations/` — 历史消融演进代码归档（Phase 0 → Phase 2）

本目录保留了从 **Phase 0（单蓝块基线）** 到 **Phase 2（`SO101-SpellLZY` `v0 → v2 → v3` 涨点演进）** 的完整历史消融代码，用于对照学习“为什么每一块积木都不可或缺”，以及复现历史对照实验。

> **如何运行本目录中的任意脚本**：请在仓库根目录加上 `PYTHONPATH=.` 运行（使其可以导入根目录的 `lzy_env.py` / `lzy_expert.py`）：
> ```bash
> cd so101_research_lab
> PYTHONPATH=.:archive_ablations python archive_ablations/eval_lzy_v3_rollflow.py --ckpt ./checkpoints/lzy_v3_rollflow_best.pt
> ```

| 演进阶段 | 包含脚本 | 对应权重 (`checkpoints/`) | 关键发现 |
| :--- | :--- | :--- | :--- |
| **Phase 0（单蓝块基线）** | `dataset.py`, `model.py`, `train.py`, `eval_sim.py` | `mini_my_model.pt` (`5.05M`) | ResNet-18 截断到 `layer3` (16×) + 冻结 BN + EMA 同步 `buffers()` → **84.0% (42/50)** |
| **Phase 1（LZY 初版 `v0`）** | `preview_lzy.py`, `train_lzy.py`, `eval_lzy.py` | `mini_my_model_lzy.pt` (`5.05M`) | 暴露 3 大根因：相机遮挡 + 双峰手腕翻转 IK + 16× 分辨率过粗 → 仅 **10.0%** |
| **Phase 2A（`v2` FPN + L1）** | `model_v2.py`, `train_lzy_v2.py`, `eval_lzy_v2.py`, `finetune_dagger_lzy.py`, `collect_dagger_r2_clean.py` | `lzy_v2_dagger_best.pt` (`14.16M`) | 无遮挡顶斜相机 + 单模态 IK + SpatialSoftmax + DAgger → 触达 L1 确定性策略天花板 **63.3%** |
| **Phase 2B（`v3` Flow Matching）** | `model_v3_rollflow.py`, `train_lzy_v3_rollflow.py`, `eval_lzy_v3_rollflow.py` | `lzy_v3_rollflow_best.pt` (`38.77M`) | 引入 Flow Matching 彻底击穿多模态平均天花板 → **90.0% (27/30)**，扰动追回 **100%** |
| **旧版单套件准备脚本** | `prepare_libero_spatial.py` | — | 已被通用的根目录 `prepare_libero_suite.py`（支持全部 4 套件）取代 |
