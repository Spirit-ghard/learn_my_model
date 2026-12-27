# 02 · 跨机器从零复现保姆级教程（去任何电脑都能 100% 跑通）

本教程零本地硬编码依赖：无论你把仓库拷贝到新的 Linux 服务器、笔记本，还是 Windows / macOS 电脑，只要按本文步骤操作，都可以从零复现出全部成果（包括 `SO101-SpellLZY` 100% 追踪与 `LIBERO-40` 2,000 局 `96.0%`）。

---

## Step 0：硬件需求与环境搭建

### 0.1 硬件建议
- **GPU**：任意 **6 GB+ 显存的 NVIDIA CUDA 显卡**（本项目全程在单张 6 GB RTX 3060 Laptop 上完成！训练峰值显存仅 `1.37–1.57 GB`，推理仅 `125 MB`）。支持 `bf16` 的显卡（RTX 30/40/50 系）会自动开启 `bfloat16`，旧卡自动回退 `fp32`。
- **磁盘空间**：
  - 仅跑现成权重验证：约 **`1.5 GB`**；
  - 从零训练 `SO101-SpellLZY`：训练期间临时数据占 ~`16 GB`，训完可删；
  - 从零训练 `LIBERO` 4 套件：每个套件串行“准备 → 训练 → 立刻删缓存”，峰值仅需 **`15 GB`** 空闲磁盘。

### 0.2 创建 Conda 环境并安装依赖

```bash
# 1. 创建独立 Python 3.12 环境（如果已有兼容环境如 lerobot05 可直接复用）
conda create -n legoflow python=3.12 -y
conda activate legoflow

# 2. 按新机器 CUDA 版本安装 PyTorch & TorchVision（参考 https://pytorch.org/get-started/locally/）
#    本项目已验证基线：torch==2.10.0+cu128, torchvision==0.25.0
pip install torch torchvision

# 3. 进入仓库目录，一键安装全部核心依赖与 LIBERO 仿真环境
cd so101_research_lab
pip install -r requirements.txt
```

### 0.3 跨平台网络与无头渲染配置（重要！）

```bash
# 【国内网络加速】拉取 HuggingFace 数据集、SO-101 场景和 timm 预训练权重前务必设置：
export HF_ENDPOINT=https://hf-mirror.com
# Windows PowerShell 写法：
# $env:HF_ENDPOINT="https://hf-mirror.com"

# 【Linux 无头 GPU 渲染】跑 MuJoCo / LIBERO 仿真前务必设置（有显卡用 egl，无显卡用 osmesa）：
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# 注意：Windows / macOS 直接运行即可，不需要设置 MUJOCO_GL！

# 【多进程并行评测防 CPU 争抢】
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

## 路径 A：用已保存权重 5 分钟极速复验（推荐先跑！）

如果新机器上已同步了 `checkpoints/`（9 个里程碑权重，总计 `478 MB`）和 `so101_env/`（`19 MB`），无需重新训练，直接跑闭环评测：

### A.1 验证 `SO101-SpellLZY`（12.17M 权重）

```bash
# 1) 30 局任意随机摆放 (seed=500..529，预期 100.0% 30/30) + 导出双视角高清 GIF
python -u eval_lzy_v4_lego.py \
  --ckpt ./checkpoints/lzy_v4_lego_12m_best.pt \
  --episodes 30 --perturb-at 0 --seed-start 500 \
  --gif-path ./outputs/lzy_v4_lego_random30.gif

# 2) 20 局中途移走字母实时追踪 (seed=500..519，预期 100.0% 20/20) + 导出追踪 GIF
python -u eval_lzy_v4_lego.py \
  --ckpt ./checkpoints/lzy_v4_lego_12m_best.pt \
  --episodes 20 --perturb-at 2 --seed-start 500 \
  --gif-path ./outputs/lzy_v4_lego_tracking20.gif

# 3) 300 局三模式并行超级压力测试（随机100 + 中途扰动100 + 完工打乱唤醒100，预期 86.33%）
python -u eval_lzy_super.py \
  --ckpt ./checkpoints/lzy_v4_lego_12m_best.pt \
  --episodes 100 --workers 4 \
  --out-json ./outputs/super_eval_so101_lzy_300ep.json
```

### A.2 验证官方全量 40 任务 `LIBERO`（12.16M 权重，2,000 局官方初始状态）

```bash
# 逐套件运行官方 500 局测试（每任务 50 个官方固定 init_states 0..49，4 进程并行约 11–23 分钟/套件）
# 想快速抽检 50 局，把 --eps-per-task 50 改为 5 即可（仅需 ~1 分钟）
for SUITE in libero_spatial libero_object libero_goal libero_10; do
  python -u eval_libero_parallel.py \
    --suite $SUITE \
    --ckpt ./checkpoints/${SUITE}_lego_12m_best.pt \
    --eps-per-task 50 --workers 4 \
    --out-json ./outputs/super_eval_${SUITE}_500ep.json
done
```

### A.3 重新渲染 4 张科研展示图（VLA 风格 2880×1620 Retina PNG）

```bash
# 需要本机 PATH 中存在 google-chrome 或 chromium
python viz/render_vla_slides.py
# 输出至 outputs/vla_slides/LegoFlow_01_Cover.png .. LegoFlow_04_Ablation_and_LZY.png
```

---

## 路径 B：从零复现 `SO101-SpellLZY` 全流程（零本地数据依赖，最终 `100% / 100%`）

如果你想在新电脑上**连权重和数据都不要**，从空白代码完整重新走一遍生成场景 → 采集数据 → 训练 → DAgger 微调：

### Step B1：拉取官方 SO-101 机械臂模型 + 生成工作室 3D 字母场景
```bash
# 1. 从 HuggingFace 在线拉取锁定 commit 的官方 SO-101 MuJoCo 模型（约 19 MB）
#    (注：如果你不需要跑 Phase 0 单蓝块基线，也可只下载 so101-tabletop-mujoco)
python download_assets.py

# 2. 程序化生成 7.5mm 超薄倒角 3D 字母 L/Z/Y (.obj)、桌面贴图与 so101_lzy.xml，并渲染预览图
python build_lzy_studio.py
# 检查 outputs/lzy_studio_preview.png 确认场景渲染正常
```

### Step B2：用单模态 IK 专家自动采集 400 条基础演示数据
```bash
# 耗时约 15–20 分钟，占用磁盘 ~13 GB（mmap 分块存储，极低内存占用）
python -u collect_lzy_demos.py \
  --num-episodes 400 \
  --seed-start 2000 \
  --obs-h 144 --obs-w 192 \
  --out-dir ./data/lzy_v2_400ep_144x192
```

### Step B3：第一阶段训练 `12.17M LegoFlowPolicy`（32 Epochs）
```bash
# 训练峰值显存仅 ~1.4 GB；每 4 轮自动闭环验证 10 局并保存最优权重
# 耗时约 40–50 分钟（RTX 3060）；第一阶段结束后预期达 ~80–90%
python -u train_lzy_v4_lego.py \
  --backbone convnext_pico.d1_in1k \
  --d-model 192 --nhead 6 --num-layers 4 \
  --base-dir ./data/lzy_v2_400ep_144x192 \
  --dagger-dir "" \
  --epochs 32 --batch-size 64 --lr 4e-4 --eval-every 4 \
  --save-path ./checkpoints/lzy_v4_lego_r1_best.pt
```

### Step B4：采集 110 条策略专属纯垂直脱困 On-Policy DAgger 数据
```bash
# 让第一阶段策略自己在随机/扰动环境里跑，一旦偏位或卡顿由专家垂直拔高接管纠偏
# 占用磁盘 ~2.3 GB，耗时约 10 分钟
python -u collect_dagger_v4_lego.py \
  --ckpt ./checkpoints/lzy_v4_lego_r1_best.pt \
  --target-recoveries 110 \
  --seed-start 6000 \
  --out-dir ./data/lzy_v4_dagger_onpolicy
```

### Step B5：第二阶段 On-Policy DAgger 微调（16 Epochs → `100% / 100%`）
```bash
python -u train_lzy_v4_lego.py \
  --resume ./checkpoints/lzy_v4_lego_r1_best.pt \
  --base-dir ./data/lzy_v2_400ep_144x192 \
  --dagger-dir "" \
  --extra-dagger-dir ./data/lzy_v4_dagger_onpolicy \
  --extra-repeat 4 \
  --epochs 16 --batch-size 64 --lr 2e-4 --eval-every 4 \
  --save-path ./checkpoints/lzy_v4_lego_12m_best.pt

# 训完立即清理 ~15 GB 临时数据盘，保持目录轻量化！
rm -rf ./data/lzy_v2_400ep_144x192 ./data/lzy_v4_dagger_onpolicy
```

> **实测提示**：完成 Step B5 后，运行路径 A.1 的评测指令即可验证未见随机 30 局与中途扰动 20 局成绩。

---

## 路径 C：从零复现官方全量 40 任务 `LIBERO`（2,000 局 `96.0%`）

每个 LIBERO 套件（10 任务）完整走 **准备数据 → 训练 → 立刻删缓存 → 500 局并行评测** 四步，单套件在 RTX 3060 上约需 **40–65 分钟**：

```bash
# 方式 1：逐套件手动运行（推荐边跑边看日志与显存）
# 可选 SUITE: libero_spatial (20 ep) | libero_object (20 ep) | libero_goal (20 ep) | libero_10 (24 ep)
SUITE=libero_object
EPOCHS=20

# 1. 从 HuggingFace (lerobot/libero) 拉取对应套件并做 4 大对齐预处理（占 ~3 GB 临时空间）
python -u prepare_libero_suite.py --suite $SUITE

# 2. 训练 12.16M LegoFlowPolicy（峰值显存 1.57 GB；训练末自动把表征 PCA 存进权重）
python -u train_libero_suite.py \
  --suite $SUITE --epochs $EPOCHS --eval-every 10 \
  --save-path ./checkpoints/${SUITE}_lego_12m_best.pt

# 3. 立即清理 3 GB 临时 .npy 缓存
rm -rf ./data/${SUITE}_128x128

# 4. 500 局官方初始状态（10 任务 × init_states 0..49）4 进程并行打榜
python -u eval_libero_parallel.py \
  --suite $SUITE \
  --ckpt ./checkpoints/${SUITE}_lego_12m_best.pt \
  --eps-per-task 50 --workers 4 \
  --out-json ./outputs/super_eval_${SUITE}_500ep.json

# 全部 4 套件跑完后清理 HuggingFace 数据集下载缓存
rm -rf ~/.cache/huggingface/hub/datasets--lerobot--libero
```

```bash
# 方式 2：直接一键无人值守跑完全部 6 阶段超级流水线（耗时约 4.5 小时）
bash run_super_eval_pipeline.sh 2>&1 | tee ./outputs/logs/super_eval_rerun.log
```

### （可选扩展）运行第 6 阶段：40 任务 32-PC 零重训表征截断诊断
```bash
# 耗时约 6 分钟（40 任务 × 3 局 = 120 闭环局），测试把 192 维特征硬压到 32 维后的闭环保真度
python -u eval_pca_diagnostic.py --trials-per-task 3 --workers 4 --force \
  --out-json ./outputs/super_eval_pca_120trials.json
```

---

## 8 条跨机器致命避坑清单（排雷必读）

1. **LIBERO 相机必须 `180°` 翻转**：`lerobot/libero` 训练图像与 `LiberoEnv` 实时渲染上下左右全反，必须用 `[::-1, ::-1]` 对齐（已内置在 `train_libero_lego.py` 与 `eval_libero_parallel.py`；若漏翻，像素 L1 误差高达 `69.2`，评测直接 0%）。
2. **LIBERO `task_index` 不能按顺序硬编**：`lerobot/libero` 数据集里的 `task_index`（0..39）在每个套件内是乱序的！必须按官方 `suite.get_task(tid).language` 字符串精确匹配（`prepare_libero_suite.py` 已自动完成并把映射表存入 `meta.json`）。
3. **LIBERO 测试集防泄漏**：训练期在线验证必须设 `init_states=False` 随机初始化；正式评测必须显式设 `env.init_state_id = ep`（`0..49`）对齐官方 50 组测试初始状态。
4. **LIBERO 轴角速度差分必须裁剪**：`quat2axisangle` 在 `±π` 处存在跳变，计算 1 步速度差分时必须 `np.clip(s_t - s_{t-1}, -0.5, 0.5) * 3.0`，否则会炸出极大尖峰噪声。
5. **固定 `mujoco==3.3.7`**：不同 MuJoCo 小版本的接触碰撞刚度略有差异，强烈建议固定 `mujoco==3.3.7`。
6. **Linux 无头渲染报 `GLFW / OpenGL` 错误**：忘记设置 `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`；若机器无 GPU 驱动 EGL，可改用 `MUJOCO_GL=osmesa`。
7. **拉取 HuggingFace / timm 报超时或 SSL 证书错**：设置 `export HF_ENDPOINT=https://hf-mirror.com`；若 Conda 报 `CERTIFICATE_VERIFY_FAILED`，执行 `pip install -U certifi` 并 `export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")`。
8. **历史归档脚本运行方式**：想复现 `archive_ablations/` 中的 Phase 0 蓝块或 LZY `v0/v2/v3` 消融实验时，请在根目录加上 `PYTHONPATH=.:archive_ablations` 运行（详见 `archive_ablations/README.md`）。
