# 03 · 2,300 局超级评测完整数据手册

本文汇总所有经过实机闭环验证的原始实验数据（全部提取自 `outputs/super_eval_*.json` 与各阶段评测日志），方便写报告、做 PPT 或与后续新实验做严格对照。

---

## 一、官方全量 40 任务 `LIBERO` 成绩（2,000 局官方初始状态）

- **测试模型**：`LegoFlowPolicy`（`model_v4_lego.py`，`12.161M` 参数，`convnext_pico.d1_in1k` × 2 + `SpatialSoftmax2d` + 4 层 `diffusers` Flow Action Expert）
- **评测协议**：每套件 10 任务 × 50 组官方固定 `init_states (0..49)` = 500 局/套件，4 套件合计 **2,000 局**；`exec_steps=5`，`flow_steps=10`，`noise_scale=0.25`
- **总成绩**：**`1,920 / 2,000 = 96.00%`**（`18/40` 个任务达 `100.0% 50/50`，`35/40` 个任务 `≥ 90.0%`）

### 1.1 四大套件汇总与 RTX 3060 实测效率

| 套件 | 权重路径 (`checkpoints/`) | 最优 Epoch | 闭环成功率 | 通过局数 | 满分任务数 | 训练峰值显存 | 推理显存 | 16 步块延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LIBERO-Spatial`** | `libero_spatial_lego_12m_best.pt` | `8` | **`98.20%`** | `491 / 500` | `7 / 10` | `1,562.2 MB` | `125.1 MB` | `28.14 ms` |
| **`LIBERO-Object`** | `libero_object_lego_12m_best.pt` | `20` | **`99.60%`** | `498 / 500` | `8 / 10` | `1,607.8 MB` | `125.1 MB` | `27.47 ms` |
| **`LIBERO-Goal`** | `libero_goal_lego_12m_best.pt` | `20` | **`95.60%`** | `478 / 500` | `2 / 10` | `1,609.5 MB` | `125.1 MB` | `27.69 ms` |
| **`LIBERO-Long (10)`** | `libero_10_lego_12m_best.pt` | `24` | **`90.60%`** | `453 / 500` | `1 / 10` | `1,609.5 MB` | `125.1 MB` | `27.50 ms` |
| **40 任务总计** | 4 × 47 MB 套件权重 | — | **`96.00%`** | **`1,920 / 2,000`** | **`18 / 40`** | **`≤ 1.57 GB`** | **`125.1 MB`** | **`~27.7 ms`** |

---

### 1.2 与主流国际代表模型横向对比（LIBERO 40 任务）

| 模型方法 | 参数量 | 视觉与条件输入 | Spatial | Object | Goal | Long (10) | **4 套件均值** | 协议说明 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Diffusion Policy (CNN) | ~30M | 1 相机 + 语言 | 78.3 | 92.5 | 68.3 | 50.5 | 72.4% | Per-suite 独立训练 |
| Octo (Base) | 93M | 2 相机 + 状态 + 语言 | 78.9 | 85.7 | 84.6 | 51.1 | 75.1% | 预训练 + Per-suite 微调 |
| OpenVLA (原版离散 1 步) | 7,000M | 1 相机 + 语言 | 84.7 | 88.4 | 79.2 | 53.7 | 76.5% | 256-bin 离散动作，无手腕/块 |
| SmolVLA (LeRobot) | 450M | 2 相机 + 状态 + 语言 | 90.0 | 96.0 | 92.0 | 71.0 | 87.3% | Flow Matching 动作专家 |
| $\pi_0$ (Physical Intelligence) | 3,300M | 2 相机 + 状态 + 语言 | 96.8 | 98.8 | 95.8 | 85.2 | 94.2% | VLM + Flow Matching |
| Roll-JEPA (联合 40 任务) | 23.2M | 1 相机 + 状态 + Task ID | 98.6 | 98.6 | 97.6 | 92.0 | 96.7% | 单权重联合 40 任务 |
| OpenVLA-OFT (连续 L1 块) | 7,000M | 2 相机 + 状态 + 语言 | 97.6 | 98.4 | 97.9 | 94.5 | 97.1% | 补齐双相机+状态+连续动作块 |
| **LegoFlow (Ours · 4 积木)** | **`12.2M`** | **2 相机 + 状态 + Task ID** | **`98.2`** | **`99.6`** | **`95.6`** | **`90.6`** | **`96.0%`** | Per-suite 4 权重，196 行代码 |

---

### 1.3 全部 40 个子任务逐项明细表

#### A. `LIBERO-Spatial`（`491 / 500 = 98.20%`）
| ID | 成功局数 | 成功率 | 平均成功步数 | 官方任务描述 |
| :---: | :---: | :---: | :---: | :--- |
| T00 | 50 / 50 | **100.0%** | 76.7 | pick up the black bowl between the plate and the ramekin and place it on the plate |
| T01 | 48 / 50 | 96.0% | 101.9 | pick up the black bowl next to the ramekin and place it on the plate |
| T02 | 50 / 50 | **100.0%** | 93.3 | pick up the black bowl from table center and place it on the plate |
| T03 | 50 / 50 | **100.0%** | 81.0 | pick up the black bowl on the cookie box and place it on the plate |
| T04 | 49 / 50 | 98.0% | 129.1 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| T05 | 50 / 50 | **100.0%** | 87.4 | pick up the black bowl on the ramekin and place it on the plate |
| T06 | 50 / 50 | **100.0%** | 102.8 | pick up the black bowl next to the cookie box and place it on the plate |
| T07 | 44 / 50 | 88.0% | 113.4 | pick up the black bowl on the stove and place it on the plate |
| T08 | 50 / 50 | **100.0%** | 93.2 | pick up the black bowl next to the plate and place it on the plate |
| T09 | 50 / 50 | **100.0%** | 115.7 | pick up the black bowl on the wooden cabinet and place it on the plate |

#### B. `LIBERO-Object`（`498 / 500 = 99.60%`）
| ID | 成功局数 | 成功率 | 平均成功步数 | 官方任务描述 |
| :---: | :---: | :---: | :---: | :--- |
| T00 | 50 / 50 | **100.0%** | 133.9 | pick up the alphabet soup and place it in the basket |
| T01 | 50 / 50 | **100.0%** | 128.1 | pick up the cream cheese and place it in the basket |
| T02 | 50 / 50 | **100.0%** | 113.4 | pick up the salad dressing and place it in the basket |
| T03 | 50 / 50 | **100.0%** | 127.6 | pick up the bbq sauce and place it in the basket |
| T04 | 50 / 50 | **100.0%** | 135.7 | pick up the ketchup and place it in the basket |
| T05 | 49 / 50 | 98.0% | 121.0 | pick up the tomato sauce and place it in the basket |
| T06 | 50 / 50 | **100.0%** | 145.5 | pick up the butter and place it in the basket |
| T07 | 49 / 50 | 98.0% | 143.7 | pick up the milk and place it in the basket |
| T08 | 50 / 50 | **100.0%** | 145.9 | pick up the chocolate pudding and place it in the basket |
| T09 | 50 / 50 | **100.0%** | 123.4 | pick up the orange juice and place it in the basket |

#### C. `LIBERO-Goal`（`478 / 500 = 95.60%`）
| ID | 成功局数 | 成功率 | 平均成功步数 | 官方任务描述 |
| :---: | :---: | :---: | :---: | :--- |
| T00 | 47 / 50 | 94.0% | 126.7 | open the middle drawer of the cabinet |
| T01 | 50 / 50 | **100.0%** | 87.1 | put the bowl on the stove |
| T02 | 48 / 50 | 96.0% | 92.1 | put the wine bottle on top of the cabinet |
| T03 | 43 / 50 | 86.0% | 183.5 | open the top drawer and put the bowl inside |
| T04 | 49 / 50 | 98.0% | 86.1 | put the bowl on top of the cabinet |
| T05 | 47 / 50 | 94.0% | 134.3 | push the plate to the front of the stove |
| T06 | 48 / 50 | 96.0% | 95.4 | put the cream cheese in the bowl |
| T07 | 50 / 50 | **100.0%** | 74.7 | turn on the stove |
| T08 | 49 / 50 | 98.0% | 74.7 | put the bowl on the plate |
| T09 | 47 / 50 | 94.0% | 141.7 | put the wine bottle on the rack |

#### D. `LIBERO-Long / libero_10`（`453 / 500 = 90.60%`）
| ID | 成功局数 | 成功率 | 平均成功步数 | 官方任务描述 |
| :---: | :---: | :---: | :---: | :--- |
| T00 | 46 / 50 | 92.0% | 271.9 | put both the alphabet soup and the tomato sauce in the basket |
| T01 | 50 / 50 | **100.0%** | 247.8 | put both the cream cheese box and the butter in the basket |
| T02 | 44 / 50 | 88.0% | 251.8 | turn on the stove and put the moka pot on it |
| T03 | 45 / 50 | 90.0% | 236.7 | put the black bowl in the bottom drawer of the cabinet and close it |
| T04 | 45 / 50 | 90.0% | 227.2 | put the white mug on the left plate and put the yellow and white mug on the right plate |
| T05 | 49 / 50 | 98.0% | 193.6 | pick up the book and place it in the back compartment of the caddy |
| T06 | 41 / 50 | 82.0% | 232.2 | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| T07 | 48 / 50 | 96.0% | 251.8 | put both the alphabet soup and the cream cheese box in the basket |
| T08 | 39 / 50 | 78.0% | 390.3 | put both moka pots on the stove |
| T09 | 46 / 50 | 92.0% | 260.0 | put the yellow and white mug in the microwave and close it |

---

## 二、自建 `SO101-SpellLZY` 评测数据（含 5 阶段消融与 300 局压测）

### 2.1 5 阶段可控消融演进（未见测试集）

| 版本 | 架构与核心改动 | 参数量 | 30 局随机摆放 | 20 局中途移走追踪 | 权重文件 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v0** | ResNet-18 (16×) + Transformer + L1（后置遮挡视角 + 双峰 IK） | `5.05M` | `10.0%` | — | `mini_my_model_lzy.pt` |
| **v2** | 对向无遮挡相机 + 单模态 IK + ResNet34-FPN + SpatialSoftmax + L1 | `14.16M` | `46.7%` | 追回 `85.7%` | — |
| **v2+DAgger** | v2 + 闭环 DAgger 纠偏（暴露 L1 确定性策略多模态平均天花板） | `14.16M` | `63.3%` | `60.0%` | `lzy_v2_dagger_best.pt` |
| **v3** | `RollFlowPolicy`（双 ConvNeXt-Tiny + Flow Matching + 纯垂直 DAgger） | `38.77M` | `90.0% (27/30)` | `90.0% (18/20)` | `lzy_v3_rollflow_best.pt` |
| **v4 (Ours)** | **`LegoFlowPolicy`（4 块开源积木极简瘦身 + 专属 On-Policy DAgger）** | **`12.17M`** | **`100.0% (30/30)`** | **`100.0% (20/20)`** | `lzy_v4_lego_12m_best.pt` |

### 2.2 `SO101-SpellLZY` 300 局三模式极限压力测试（`seed=500..599`）

| 压测模式 | 评测局数 | 总成功率 | 触发扰动局数 | 扰动后成功追回 | 条件恢复率 | 平均成功步数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **模式 1：任意 3D 随机摆放** | 100 | **87.00%** (`87/100`) | — | — | — | `164.5` |
| **模式 2：中途移走字母（`at=2`）** | 100 | **90.00%** (`90/100`) | `97` | `90` | **92.78%** | `217.4` |
| **模式 3：完工后打乱唤醒（`at=3`）** | 100 | **82.00%** (`82/100`) | `84` | `82` | **97.62%** | `215.4` |
| **300 局综合** | **300** | **`86.33%` (`259/300`)** | `181` | `172` | **`95.03%`** | — |

---

## 三、已保存里程碑权重清单（`checkpoints/`，总计 `478 MB`）

| 权重文件 | 大小 | 参数量 | 对应架构与用途 |
| :--- | :---: | :---: | :--- |
| `lzy_v4_lego_12m_best.pt` | 47 MB | `12.17M` | ★ **旗舰**：`SO101-SpellLZY` 3D 拼字母 + 实时追踪 (`100% / 100%`) |
| `libero_spatial_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **旗舰**：`LIBERO-Spatial` 10 任务 (`98.2%`, 491/500) |
| `libero_object_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **旗舰**：`LIBERO-Object` 10 任务 (`99.6%`, 498/500，含 `pca_pack`) |
| `libero_goal_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **旗舰**：`LIBERO-Goal` 10 任务 (`95.6%`, 478/500，含 `pca_pack`) |
| `libero_10_lego_12m_best.pt` | 47 MB | `12.16M` | ★ **旗舰**：`LIBERO-Long` 10 任务 (`90.6%`, 453/500，含 `pca_pack`) |
| `mini_my_model.pt` | 20 MB | `5.05M` | Phase 0 官方单蓝块基线 (`84.0%`, 42/50) |
| `mini_my_model_lzy.pt` | 20 MB | `5.05M` | Phase 1 `SO101-SpellLZY` v0 基线 (`10.0%`) |
| `lzy_v2_dagger_best.pt` | 55 MB | `14.16M` | Phase 2A `SO101-SpellLZY` v2 L1+DAgger 天花板 (`63.3%`) |
| `lzy_v3_rollflow_best.pt` | 151 MB | `38.77M` | Phase 2B `SO101-SpellLZY` v3 Flow Matching 突破版 (`90.0%`) |
