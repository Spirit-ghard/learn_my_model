# LegoFlow (`so101_research_lab`)

**仅用 196 行 PyTorch 拼接 4 个标准开源积木，以 `12.2M` 参数在单张 6 GB 笔记本显卡上跑通 `SO101-SpellLZY` 实时抗扰拼字母与官方全量 40 任务 `LIBERO`（2,000 局 `96.0%`）。**

<p align="center">
  <img src="outputs/vla_slides/LegoFlow_01_Cover.png" width="49%" alt="Overview"/>
  <img src="outputs/vla_slides/LegoFlow_02_Architecture.png" width="49%" alt="Architecture"/>
</p>
<p align="center">
  <img src="outputs/vla_slides/LegoFlow_03_LIBERO_Results.png" width="49%" alt="LIBERO Results"/>
  <img src="outputs/vla_slides/LegoFlow_04_Ablation_and_LZY.png" width="49%" alt="Ablation & LZY"/>
</p>

---

## 一、核心亮点（为什么值得看这个仓库？）

本项目是一份从零开始的**具身操作科研教学与复现工程**：不手搓复杂底层数学层，而是像“搭乐高积木”一样组合 4 个工业界成熟开源模块（`timm` + `SpatialSoftmax2d` + `diffusers` `AdaLayerNormContinuous` + `FlowMatchEulerDiscreteScheduler`），完整走完 **“复现基线 → 自建高颜值 3D 物理任务 → 5 轮可控消融（10% → 100%）→ 参数极致压缩到 12.2M → 国际权威 LIBERO 40 任务 2,000 局正式打榜”** 全流程。

| 核心维度 | 实测结果（全部闭环 MuJoCo 验证，单卡 RTX 3060 Laptop 6 GB） |
| :--- | :--- |
| **核心模型代码** | [`model_v4_lego.py`](model_v4_lego.py) — **仅 `196` 行**，零手写位置编码/扩散公式 |
| **模型参数量** | **`12.16M`**（LIBERO 10 任务） / **`12.17M`**（SO101-SpellLZY），比 $\pi_0$ 小 `270×`、比 OpenVLA 小 `575×` |
| **官方 `LIBERO-40` 总成绩** | **`96.00%` (`1,920 / 2,000`)** — Spatial `98.2%` · Object `99.6%` · Goal `95.6%` · Long `90.6%` |
| **自建 `SO101-SpellLZY`** | 标准未见集：**30 局随机 `100.0% (30/30)`** + **20 局中途移走追踪 `100.0% (20/20)`**；300 局极限压测 **`86.33%` (`259/300`)**，完工打乱唤醒恢复 **`97.62%` (`82/84`)** |
| **单卡显存与推理帧率** | 训练峰值显存 **`1.57 GB`**（`bf16`, `bs=64`）；推理峰值 **`125 MB`**，单块 **`27.5–28.1 ms`**（`exec=4` 等效 **`144 Hz`**） |

---

## 二、深度文档导航（知无不言，去任何电脑都能看懂+复现）

如果你隔了一段时间回来，或者把本仓库搬到另一台新电脑上，请直接按顺序阅读 `docs/` 下的 3 篇完整手册：

1. 📖 **[`docs/01_RESEARCH_STORY_AND_ARCHITECTURE.md`](docs/01_RESEARCH_STORY_AND_ARCHITECTURE.md)** — **两天科研全记录 & 架构拆解**
   - 完整复盘两天来从 Phase 0 到 Phase 4 干了什么、踩过哪些坑、为什么每步消融能涨点（`10% → 46.7% → 63.3% → 90.0% → 100%`）。
   - 逐行拆解 `model_v4_lego.py` 4 块积木的张量形状、参数分布、为什么 7B 原版 OpenVLA 只有 `76.5%` 而 `12.2M` LegoFlow 能跑 `96.0%`，以及动手换积木做新实验的指南。
2. 🛠️ **[`docs/02_REPRODUCTION_GUIDE.md`](docs/02_REPRODUCTION_GUIDE.md)** — **跨机器从零复现保姆级教程**
   - 精确环境配置（Python/CUDA/PyTorch/`requirements.txt`/`hf-libero`/国内镜像/无头渲染 `MUJOCO_GL=egl`）。
   - 三条完整路线：**路径 A（用现成权重 5 分钟复验）**、**路径 B（从零重建 `SO101-SpellLZY` 资产→采数据→两阶段训练→DAgger 到 100%）**、**路径 C（从零复现 LIBERO 40 任务 2,000 局超级评测）**，以及 8 条致命避坑清单。
3. 📊 **[`docs/03_COMPLETE_BENCHMARK_TABLES.md`](docs/03_COMPLETE_BENCHMARK_TABLES.md)** — **2,300 局超级评测完整数据手册**
   - 全部 40 个 LIBERO 子任务的逐任务成绩表（`wins/50` 与平均完成步数）、`SO101-SpellLZY` 300 局三模式压测详情、表征有效秩（Effective Rank）分析与所有已保存权重清单。

---

## 三、仓库目录地图

```text
so101_research_lab/
├── README.md                          # 本项目总览（你正在看）
├── requirements.txt                   # 精确 Python 依赖清单（已验证版本）
├── EXPERIMENT_LOG.md                  # 精简版里程碑与磁盘清理台账
├── run_super_eval_pipeline.sh         # 一键全量超级评测脚本（跨机器便携版）
│
├── model_v4_lego.py                   # ★ 核心模型：196 行 12.2M 四积木 Flow Matching 策略
│
├── download_assets.py                 # 在线拉取官方 SO-101 MuJoCo 环境与蓝块数据集
├── build_lzy_studio.py                # 生成 7.5mm 倒角 3D 字母 L/Z/Y 网格与工业工作室 XML
├── lzy_env.py                         # SO101-SpellLZY 物理环境（支持随机摆放 + 实时扰动）
├── lzy_expert.py                      # 单模态垂直抓放 IK 专家（用于采集基础与 DAgger 数据）
├── collect_lzy_demos.py               # 采集 400 条基础 LZY 演示轨迹（mmap 零内存爆炸）
├── collect_dagger_v4_lego.py          # 采集 110 条 v4 策略专属纯垂直脱困 On-Policy DAgger 数据
├── train_lzy_v4_lego.py               # 训练 / 微调 SO101-SpellLZY LegoFlow 策略
├── eval_lzy_v4_lego.py                # 单模式闭环评测 + 导出双视角高清 GIF
├── eval_lzy_super.py                  # 300 局三模式（随机/中途扰动/完工唤醒）并行压力测试
│
├── prepare_libero_suite.py            # 在线拉取并预处理任意 LIBERO 套件（自动做 4 大对齐）
├── train_libero_lego.py               # LIBERO 共享数据加载/增强/评测辅助函数与 Spatial 训练脚本
├── train_libero_suite.py              # 通用 LIBERO 4 套件训练脚本（自动提取并存储表征 PCA）
├── eval_libero_lego.py                # 单进程 LIBERO 评测 + 导出高清 GIF
├── eval_libero_parallel.py            # 4 进程并行 500 局官方初始状态（0..49）正式打榜脚本
├── eval_pca_diagnostic.py             # （可选 Stage 6）40 任务 32-PC 截断与通道消融闭环诊断
│
├── docs/                              # ★ 3 篇深度科研/复现/数据手册
│   ├── 01_RESEARCH_STORY_AND_ARCHITECTURE.md
│   ├── 02_REPRODUCTION_GUIDE.md
│   └── 03_COMPLETE_BENCHMARK_TABLES.md
├── viz/                               # 科研展示图 / 4 页高清幻灯片渲染脚本（无硬编码路径）
│   ├── render_vla_slides.py           # ★ 渲染 4 张 16:9 Retina VLA 风格科研展示图
│   ├── render_vla_style_poster.py     # 单张综合科研海报渲染器
│   ├── render_rolljepa_posters.py     # Roll-JEPA 风格横幅与长海报渲染器
│   └── render_academic_poster.py      # Matplotlib 学术会议海报渲染器
├── archive_ablations/                 # 历史消融演进代码归档（Phase 0 蓝块 + LZY v0/v2/v3）
│   └── README.md
├── so101_env/                         # SO-101 机械臂 XML + 自建 L/Z/Y 3D 字母模型与贴图
├── checkpoints/                       # 全部 9 个里程碑权重（5 个旗舰 12.2M 权重各仅 47 MB）
└── outputs/                           # 超级评测 JSON、高清演示 GIF、4 张展示图及日志
    ├── vla_slides/                    # 4 张 2880×1620 科研展示图 (HTML + PNG)
    ├── thumbs/                        # LIBERO 4 套件缩略图
    ├── logs/                          # 全部历史训练与评测文本日志
    └── super_eval_*.json              # 5 份 2,300 局正式评测原始 JSON
```

---

## 四、5 分钟极速验证（已有权重直接开跑）

如果你将本仓库（连同 `checkpoints/` 与 `so101_env/`）拷贝到了新机器，安装好环境（见 [`docs/02_REPRODUCTION_GUIDE.md`](docs/02_REPRODUCTION_GUIDE.md)）后即可直接验证：

```bash
# Linux 无头服务器需开启 EGL 渲染（Windows / macOS 可跳过这两行）
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

# 1. 验证 SO101-SpellLZY 实时移走字母追踪（20 局未见种子，100.0% 追回并导出双视角 GIF）
python -u eval_lzy_v4_lego.py \
  --ckpt ./checkpoints/lzy_v4_lego_12m_best.pt \
  --episodes 20 --perturb-at 2 --seed-start 500 \
  --gif-path ./outputs/verify_lzy_tracking20.gif

# 2. 验证任意 LIBERO 套件（可选 libero_spatial / libero_object / libero_goal / libero_10）
#    设为 --eps-per-task 5 可 1 分钟快速抽检 50 局；设为 50 复现完整 500 局官方成绩
python -u eval_libero_parallel.py \
  --suite libero_object \
  --ckpt ./checkpoints/libero_object_lego_12m_best.pt \
  --eps-per-task 5 --workers 4 \
  --out-json ./outputs/verify_libero_object_50ep.json

# 3. 重新渲染 4 张 2880×1620 高清科研展示图（需本机安装 google-chrome 或 chromium）
python viz/render_vla_slides.py
```

---

## 五、开源技术栈与致谢

- **视觉骨干**：[`timm`](https://github.com/huggingface/pytorch-image-models) (`convnext_pico.d1_in1k`)
- **生成式流匹配**：[`diffusers`](https://github.com/huggingface/diffusers) (`Timesteps`, `TimestepEmbedding`, `AdaLayerNormContinuous`, `FlowMatchEulerDiscreteScheduler`)
- **仿真与基准**：[MuJoCo 3.3.7](https://mujoco.org/) · [LeRobot SO-101 Tabletop](https://huggingface.co/lerobot/so101-tabletop-mujoco) · [LIBERO (`hf-libero`)](https://libero-project.github.io/) · [LeRobot LIBERO Dataset](https://huggingface.co/datasets/lerobot/libero)
- **风格与科研灵感**：Physical Intelligence $\pi_0$ · Hugging Face SmolVLA · Stanford OpenVLA / OpenVLA-OFT · Roll-JEPA
