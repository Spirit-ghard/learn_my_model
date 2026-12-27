import math
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = Path(HERE) / "so101_env"
sys.path.insert(0, str(ENV_DIR))
from env import build_model, JOINTS

# 约定：top/overview 视角中，+X 为字母上方，-Y 为字母右方（+Y 为左方）
# 字母外框：高 H=0.056m, 宽 W=0.042m, 笔画宽 T=0.010m, 立体厚度 Z_THICK=0.014m
H, W, T, Z_THICK = 0.056, 0.042, 0.010, 0.014
ht, hz = T / 2.0, Z_THICK / 2.0
eps = 0.00015  # 0.15mm 厚度微差，彻底消除共面 Z-fighting

# L：竖杠全高，底横杠从竖杠内侧向右延伸，零重叠！
l_bar_w = W - T  # 0.032
l_bar_cy = -(T / 2.0)  # 中心右移 T/2，左端紧贴竖杠右壁 (y = W/2 - T)

# Z：顶横杠 + 底横杠 + 精确收尾斜杠（两端缩进横杠内不冒尖）
vx_z, vy_z = (H - T), -(W - T)  # (+0.046, -0.032)
len_z = math.hypot(vx_z, vy_z) - 0.004  # 收短 4mm 完美隐入上下横杠
ang_z = math.degrees(math.atan2(vy_z, vx_z))

# Y：下竖干 + 左右上臂（交点略微重叠但高度差 eps 消除 Z-fighting）
vx_yl, vy_yl = 0.025 - (-0.001), 0.016 - 0.0
len_y_arm = math.hypot(vx_yl, vy_yl)
ang_yl = math.degrees(math.atan2(vy_yl, vx_yl))
ang_yr = -ang_yl
cx_y_arm = (-0.001 + 0.025) / 2.0
cy_yl = 0.016 / 2.0
cy_yr = -0.016 / 2.0

xml_content = f"""<mujoco model="so101_lzy">
  <statistic center="0.22 0 0.08" extent="0.55"/>

  <visual>
    <headlight diffuse="0.32 0.32 0.32" ambient="0.24 0.24 0.24" specular="0.05 0.05 0.05"/>
    <global azimuth="160" elevation="-20"/>
    <quality shadowsize="4096"/>
  </visual>

  <custom>
    <text name="instruction" data="Arrange the letter blocks to spell L Z Y."/>
  </custom>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.84 0.87" rgb2="0.65 0.68 0.72" width="512" height="3072"/>
    <material name="white_table" rgba="0.88 0.88 0.86 1" specular="0.06" shininess="0.12"/>
    <material name="table_leg" rgba="0.25 0.25 0.27 1"/>
    <material name="floor" rgba="0.45 0.45 0.47 1"/>
    <material name="wall" rgba="0.82 0.83 0.85 1" emission="0.25"/>
    <material name="slot_mark" rgba="0.72 0.75 0.80 0.8"/>

    <!-- 孙同学同款高饱和 3D 打印哑光立体字母材质 -->
    <material name="mat_L" rgba="0.10 0.42 0.88 1" specular="0.28" shininess="0.35"/>
    <material name="mat_Z" rgba="0.14 0.66 0.30 1" specular="0.28" shininess="0.35"/>
    <material name="mat_Y" rgba="0.88 0.17 0.17 1" specular="0.28" shininess="0.35"/>
  </asset>

  <default>
    <default class="letter_geom">
      <geom type="box" condim="4" friction="1.1 0.03 0.003" solref="0.008 1" density="600"/>
    </default>
    <default class="decor">
      <geom type="box" contype="0" conaffinity="0"/>
    </default>
  </default>

  <worldbody>
    <light pos="0.25 0.05 1.8" dir="-0.05 -0.02 -1" directional="true" diffuse="0.50 0.50 0.50" castshadow="true"/>
    <light pos="0.45 -0.35 0.75" dir="-0.35 0.45 -1" diffuse="0.22 0.22 0.22" castshadow="true"/>

    <!-- 清爽实验室纯白桌面 (surface at z=0) -->
    <geom name="table" type="box" size="0.45 0.48 0.015" pos="0.24 0 -0.015" material="white_table"/>
    <geom class="decor" size="0.02 0.02 0.36" pos="0.64 0.42 -0.39" material="table_leg"/>
    <geom class="decor" size="0.02 0.02 0.36" pos="0.64 -0.42 -0.39" material="table_leg"/>
    <geom class="decor" size="0.02 0.02 0.36" pos="-0.16 0.42 -0.39" material="table_leg"/>
    <geom class="decor" size="0.02 0.02 0.36" pos="-0.16 -0.42 -0.39" material="table_leg"/>

    <geom name="floor" type="plane" size="1.0 1.5 0.05" pos="0 0 -0.75" material="floor"/>
    <geom class="decor" size="0.02 1.5 1.0" pos="-1.0 0 0.25" material="wall"/>
    <geom class="decor" size="1.0 0.02 1.0" pos="0 1.5 0.25" material="wall"/>
    <geom class="decor" size="1.0 0.02 1.0" pos="0 -1.5 0.25" material="wall"/>

    <!-- 淡灰基准对齐线（纯视觉，无碰撞） -->
    <geom class="decor" size="0.0015 0.115 0.0004" pos="0.225 0 0.0004" material="slot_mark"/>

    <site name="so101_mount" pos="0 0 0"/>

    <!-- 立体字母 L（宝石蓝）：竖杠 + 底横杠（无重叠零闪烁） -->
    <body name="letter_L" pos="0.265 0.072 {hz:.4f}">
      <freejoint/>
      <geom class="letter_geom" material="mat_L" pos="0.000 {W/2 - ht:.4f} 0" size="{H/2:.4f} {ht:.4f} {hz:.4f}"/>
      <geom class="letter_geom" material="mat_L" pos="{-(H/2 - ht):.4f} {l_bar_cy:.4f} 0" size="{ht:.4f} {l_bar_w/2:.4f} {hz:.4f}"/>
    </body>

    <!-- 立体字母 Z（翠绿）：顶横杠 + 底横杠 + 精确收尾斜杠 -->
    <body name="letter_Z" pos="0.265 0.000 {hz:.4f}">
      <freejoint/>
      <geom class="letter_geom" material="mat_Z" pos="{H/2 - ht:.4f} 0.000 0" size="{ht:.4f} {W/2:.4f} {hz:.4f}"/>
      <geom class="letter_geom" material="mat_Z" pos="{-(H/2 - ht):.4f} 0.000 0" size="{ht:.4f} {W/2:.4f} {hz:.4f}"/>
      <geom class="letter_geom" material="mat_Z" pos="0.000 0.000 0" euler="0 0 {ang_z:.2f}" size="{len_z/2:.4f} {ht:.4f} {hz - eps:.5f}"/>
    </body>

    <!-- 立体字母 Y（活力红）：下竖干 + 左右上斜臂 -->
    <body name="letter_Y" pos="0.265 -0.072 {hz:.4f}">
      <freejoint/>
      <geom class="letter_geom" material="mat_Y" pos="-0.0145 0.000 0" size="0.0135 {ht:.4f} {hz:.4f}"/>
      <geom class="letter_geom" material="mat_Y" pos="{cx_y_arm:.4f} {cy_yl:.4f} 0" euler="0 0 {ang_yl:.2f}" size="{len_y_arm/2:.4f} {ht:.4f} {hz - eps:.5f}"/>
      <geom class="letter_geom" material="mat_Y" pos="{cx_y_arm:.4f} {cy_yr:.4f} 0" euler="0 0 {ang_yr:.2f}" size="{len_y_arm/2:.4f} {ht:.4f} {hz - 2*eps:.5f}"/>
    </body>

    <!-- 视角 1：像 INTACT-Zero 那样从机械臂后上方高俯视纯白桌面，正读 L Z Y -->
    <camera name="overview" pos="0.11 0.0 0.40" xyaxes="0 -1 0 0.90 0 0.44" fovy="56"/>
    <!-- 视角 2：近景 3D 立体质感特写 -->
    <camera name="closeup" pos="0.13 -0.13 0.12" xyaxes="0.6936 -0.7203 0.0000 0.3695 0.3558 0.8584" fovy="44"/>
    <!-- 视角 3：正俯视视角 -->
    <camera name="top" pos="0.24 0.0 0.36" xyaxes="0 -1 0 1 0 0" fovy="54"/>
  </worldbody>
</mujoco>
"""

xml_path = ENV_DIR / "so101_lzy.xml"
xml_path.write_text(xml_content)

model = build_model(xml_path, ENV_DIR)
data = mujoco.MjData(model)

qadr = np.array([model.joint(name).qposadr[0] for name in JOINTS])
actuators = np.array([model.actuator(name).id for name in JOINTS])
lo, hi = model.actuator_ctrlrange[actuators].T.copy()
# 收起待命姿态（像训练 reset 初始位姿），不遮挡桌面字母
init_deg = np.array([0.0, -98.0, 95.0, 72.0, 0.0, 30.0])
ctrl = np.deg2rad(init_deg)
ctrl[5] = lo[5] + init_deg[5] / 100.0 * (hi[5] - lo[5])
data.qpos[qadr] = ctrl
data.ctrl[actuators] = ctrl
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=420, width=560)
def render_cam(cam):
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()

img_over_done = render_cam("overview")
img_close_done = render_cam("closeup")

def set_body(name, pos, yaw_deg):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    qa = int(model.jnt_qposadr[model.body_jntadr[bid]])
    data.qpos[qa:qa+3] = pos
    rad = math.radians(yaw_deg)
    data.qpos[qa+3:qa+7] = [math.cos(rad/2), 0.0, 0.0, math.sin(rad/2)]

set_body("letter_L", [0.18, 0.10, hz], 32)
set_body("letter_Z", [0.27, -0.09, hz], -25)
set_body("letter_Y", [0.22, -0.02, hz], 48)
mujoco.mj_forward(model, data)

img_over_init = render_cam("overview")
img_top_init = render_cam("top")

canvas = Image.new("RGB", (560 * 2 + 24, 420 * 2 + 72), (24, 26, 30))
draw = ImageDraw.Draw(canvas)
tiles = [
    (img_over_init, 8, 32, "1. Scattered Start (Overview)"),
    (img_over_done, 560 + 16, 32, "2. Goal: Spelled 'L Z Y' (Overview)"),
    (img_top_init, 8, 420 + 64, "3. Scattered Start (Top View)"),
    (img_close_done, 560 + 16, 420 + 64, "4. 3D Letter Blocks Close-up ('L Z Y')"),
]
for arr, x, y, title in tiles:
    canvas.paste(Image.fromarray(arr), (x, y))
    draw.text((x + 6, y - 22), title, fill=(240, 244, 250))

out_path = Path(HERE) / "outputs" / "lzy_blocks_preview.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
canvas.save(out_path)
print("Saved preview to:", out_path)
