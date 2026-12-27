import math
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE / "so101_env"
ASSET_DIR = ENV_DIR / "assets_lzy"
ASSET_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ENV_DIR))


def polygon_signed_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def inset_polygon(pts, dist):
    """沿每条边向内平移 dist 并求交点，生成精准倒角内缩轮廓（假设 pts 为 CCW）"""
    n = len(pts)
    out = np.zeros_like(pts)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        e1 = p_curr - p_prev
        e2 = p_next - p_curr
        e1 = e1 / (np.linalg.norm(e1) + 1e-12)
        e2 = e2 / (np.linalg.norm(e2) + 1e-12)
        # CCW 内法线 = (-ey, ex)
        n1 = np.array([-e1[1], e1[0]])
        n2 = np.array([-e2[1], e2[0]])
        # 求直线 (p_curr + dist*n1) + t*e1 与 (p_curr + dist*n2) + s*e2 的交点
        # 简化解：offset = dist * (n1 + n2) / (1 + dot(n1, n2))
        denom = 1.0 + np.dot(n1, n2)
        if abs(denom) < 1e-4:
            offset = dist * n1
        else:
            offset = dist * (n1 + n2) / denom
        # 限制尖角过长
        max_len = dist * 2.4
        norm = np.linalg.norm(offset)
        if norm > max_len:
            offset = offset * (max_len / norm)
        out[i] = p_curr + offset
    return out


def point_in_tri(p, a, b, c):
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    c1 = cross(a, b, p)
    c2 = cross(b, c, p)
    c3 = cross(c, a, p)
    return (c1 >= -1e-10) and (c2 >= -1e-10) and (c3 >= -1e-10)


def ear_clip_triangulate(pts):
    """对任意简单 2D 凹多边形 (CCW) 做耳切三角化，返回三角形顶点索引列表"""
    idx = list(range(len(pts)))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 1000:
        guard += 1
        found = False
        m = len(idx)
        for i in range(m):
            ia, ib, ic = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            # 必须是凸顶点（CCW 下 cross > 0）
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            # 检查其余顶点是否在三角形内
            any_inside = False
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                if point_in_tri(pts[j], a, b, c):
                    any_inside = True
                    break
            if not any_inside:
                tris.append((ia, ib, ic))
                idx.pop(i)
                found = True
                break
        if not found:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def export_beveled_obj(poly_xy, thickness, bevel, out_path):
    """将 2D 轮廓 (x, y) 挤出为带上下 45° 倒角高光棱边的精雕 3D OBJ"""
    pts = np.asarray(poly_xy, dtype=np.float64)
    if polygon_signed_area(pts) < 0:
        pts = pts[::-1].copy()

    inner = inset_polygon(pts, bevel)
    n = len(pts)
    hz = thickness / 2.0

    # 4 层环：0=底内缩, 1=底外缘, 2=顶外缘, 3=顶内缩
    z_levels = [-hz, -hz + bevel, hz - bevel, hz]
    rings = [inner, pts, pts, inner]

    verts = []
    for ring, z in zip(rings, z_levels):
        for p in ring:
            verts.append((p[0], p[1], z))

    faces = []
    # 侧面 3 圈（底倒角、直立侧壁、顶倒角）
    for r in range(3):
        base0 = r * n
        base1 = (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            v00 = base0 + i
            v01 = base0 + j
            v10 = base1 + i
            v11 = base1 + j
            faces.append((v00, v01, v11))
            faces.append((v00, v11, v10))

    # 顶面和底面（用 inner 轮廓耳切，绝对干净）
    tris = ear_clip_triangulate(inner)
    top_base = 3 * n
    for a, b, c in tris:
        faces.append((top_base + a, top_base + b, top_base + c))
        faces.append((c, b, a))  # 底面反向朝 -Z

    with open(out_path, "w") as f:
        f.write(f"# Studio beveled 3D letter mesh ({len(verts)} verts, {len(faces)} faces)\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a+1} {b+1} {c+1}\n")


# ---------------------------------------------------------
# 1. 设计纤薄优雅的无衬线 L, Z, Y 2D 精确轮廓
# 坐标系约定：+X = 字母上方, -Y = 字母右方 (+Y = 字母左方)
# 尺寸：高 H=6.2cm, 宽 W=4.2cm, 笔画宽 T=0.76cm, 厚度=0.62cm (6.2mm!), 倒角=1.1mm
# ---------------------------------------------------------
H, W, T = 0.062, 0.042, 0.0076
THICK = 0.0075
BEVEL = 0.0011
hh, hw = H / 2.0, W / 2.0

# 字母 L（6 顶点精准轮廓）
poly_L = [
    ( hh,  hw),          # 左上外
    (-hh,  hw),          # 左下外
    (-hh, -hw),          # 右下外
    (-hh + T, -hw),      # 右下内
    (-hh + T,  hw - T),  # 内拐角
    ( hh,  hw - T),      # 左上内
]

# 字母 Z（10 顶点精准无衬线几何轮廓）
# 斜杠中心线从右上 (hh - T/2, -hw + T/2) 到左下 (-hh + T/2, hw - T/2)
# 精确计算斜杠左右边界与上下横杠内边 (x = ±(hh - T)) 的交点
x_in = hh - T
# 斜率 dy/dx：从左下 (-hh, +hw) 外角到右上 (+hh, -hw) 外角，使外角完全对齐！
# 设斜杠中心过原点，方向向量 d = (H - T, -(W - T))，半宽在 y 方向投影为 t_y
dx_s, dy_s = (H - T), -(W - T)
L_s = math.hypot(dx_s, dy_s)
t_y = T * L_s / abs(dx_s) * 0.52  # 斜杠在水平截面上的半宽度
# 中心线 y(x) = (dy_s / dx_s) * x
slope = dy_s / dx_s
y_top_c = slope * x_in      # 负值（偏右）
y_bot_c = slope * (-x_in)   # 正值（偏左）

poly_Z = [
    ( hh,  hw),                       # 左上外
    ( x_in,  hw),                     # 顶杠左内
    ( x_in,  y_top_c + t_y),          # 顶杠内侧-斜杠左缘交点
    (-x_in,  y_bot_c + t_y),          # 底杠内侧-斜杠左缘交点 (不对，斜杠左缘应连到底杠左上外)
]
# 用清晰对称的印刷体 Z：外轮廓右上角 (hh, -hw) 与左下角 (-hh, +hw)
# 顶杠底边 y 交点 & 底杠顶边 y 交点：
# 斜杠左边界经过 (-hh, hw) 和 (x_in, -hw + t_y*2)
# 更优雅：直接用精确线宽偏移直线求交！
def line_y_at_x(p1, p2, x):
    return p1[1] + (p2[1] - p1[1]) * (x - p1[0]) / (p2[0] - p1[0])

# 斜杠上边缘（靠右上）过 (hh, -hw) 与 (-hh + T, hw - 2*t_y_eff)
# 直接定义斜杠中心从 (hh - T*0.5, -hw + T*0.65) 到 (-hh + T*0.5, hw - T*0.65)
p_tr = np.array([ hh - T * 0.45, -hw + T * 0.65])
p_bl = np.array([-hh + T * 0.45,  hw - T * 0.65])
d_z = p_tr - p_bl
d_z /= np.linalg.norm(d_z)
n_z = np.array([-d_z[1], d_z[0]])  # 指向左上 (+X, +Y)
# 左上边界线与右下边界线
p_lu1, p_lu2 = p_bl + n_z * (T * 0.5), p_tr + n_z * (T * 0.5)
p_rd1, p_rd2 = p_bl - n_z * (T * 0.5), p_tr - n_z * (T * 0.5)

y_top_left_join  = line_y_at_x(p_lu1, p_lu2,  x_in)
y_bot_left_outer = min(hw, line_y_at_x(p_lu1, p_lu2, -x_in))
y_top_right_outer = max(-hw, line_y_at_x(p_rd1, p_rd2, x_in))
y_bot_right_join = line_y_at_x(p_rd1, p_rd2, -x_in)

poly_Z = [
    ( hh,  hw),
    ( x_in,  hw),
    ( x_in,  y_top_left_join),
    (-x_in,  hw),
    (-hh,  hw),
    (-hh, -hw),
    (-x_in, -hw),
    (-x_in,  y_bot_right_join),
    ( x_in, -hw),
    ( hh, -hw),
]

# 字母 Y（9 顶点精准对称无衬线轮廓）
# 下竖干宽 T (y in [-T/2, +T/2]), 从 x=-hh 到分叉点 x_j = -0.002
# 上两臂从 (x_j, 0) 向 (+hh, ±hw) 展开
x_j_out = -0.004  # 外侧拐点高度
# 臂方向：外边缘从 (x_j_out, T/2) 到 (hh, hw)
# 保持臂垂直宽度约为 T
arm_dx = hh - x_j_out
arm_dy = hw - T / 2.0
arm_len = math.hypot(arm_dx, arm_dy)
# 水平截面宽（在 x=hh 处）
top_arm_y_in = hw - T * arm_len / arm_dx
# 内 V 谷点：两条内边缘在 y=0 处相交
# 左内边缘与外边缘平行，经过 (hh, top_arm_y_in)，斜率 dy/dx = arm_dy / arm_dx
x_v_valley = hh - top_arm_y_in * (arm_dx / arm_dy)

poly_Y = [
    ( hh,  hw),
    ( x_j_out,  T / 2.0),
    (-hh,  T / 2.0),
    (-hh, -T / 2.0),
    ( x_j_out, -T / 2.0),
    ( hh, -hw),
    ( hh, -top_arm_y_in),
    ( x_v_valley,  0.0),
    ( hh,  top_arm_y_in),
]

export_beveled_obj(poly_L, THICK, BEVEL, ASSET_DIR / "letter_L.obj")
export_beveled_obj(poly_Z, THICK, BEVEL, ASSET_DIR / "letter_Z.obj")
export_beveled_obj(poly_Y, THICK, BEVEL, ASSET_DIR / "letter_Y.obj")

# ---------------------------------------------------------
# 2. 生成高级工作室哑光微颗粒桌垫纹理 (1024x1024 PNG)
# 柔和浅暖灰白底 + 极细腻哑光磨砂颗粒 + 轻微柔和暗角，拒绝过曝死白！
# ---------------------------------------------------------
rng = np.random.default_rng(42)
tex_size = 1024
yy, xx = np.mgrid[0:tex_size, 0:tex_size]
nx = (xx / (tex_size - 1) - 0.5) * 2.0
ny = (yy / (tex_size - 1) - 0.5) * 2.0
radial = np.sqrt(nx * nx + ny * ny)
# 柔和中心亮、边缘微暗的工作室布光质感
base = 212.0 - 22.0 * np.clip(radial ** 1.5, 0, 1.4)
# 极细腻微颗粒磨砂感
grain = rng.normal(0.0, 2.2, (tex_size, tex_size))
img_r = np.clip(base + grain, 185, 240).astype(np.uint8)
img_g = np.clip(base - 1.0 + grain, 184, 239).astype(np.uint8)
img_b = np.clip(base - 3.5 + grain, 181, 236).astype(np.uint8)
table_tex = np.stack([img_r, img_g, img_b], axis=-1)
# 画一个极克制、极精致的实验室操作区细边框（浅灰细线，不抢戏但有高级实验室感）
pil_tex = Image.fromarray(table_tex)
draw_t = ImageDraw.Draw(pil_tex)
pad = 42
draw_t.rectangle([pad, pad, tex_size - pad, tex_size - pad], outline=(196, 198, 202), width=2)
pil_tex.save(ASSET_DIR / "studio_table.png")

# ---------------------------------------------------------
# 3. 编写工作室级 MuJoCo XML (视觉网格与精确凹形碰撞体分离!)
# ---------------------------------------------------------
hz = THICK / 2.0
ht = T / 2.0
l_bar_w = W - T
l_bar_cy = -(T / 2.0)

vx_z, vy_z = (H - T), -(W - T)
len_z = math.hypot(vx_z, vy_z) - 0.004
ang_z = math.degrees(math.atan2(vy_z, vx_z))

vx_yl, vy_yl = (hh - x_j_out), (hw - ht)
len_y_arm = math.hypot(vx_yl, vy_yl)
ang_yl = math.degrees(math.atan2(vy_yl, vx_yl))
cx_y_arm = (x_j_out + hh) / 2.0
cy_yl = (ht + hw) / 2.0

xml_content = f"""<mujoco model="so101_lzy_studio">
  <statistic center="0.24 0 0.06" extent="0.55"/>

  <visual>
    <headlight diffuse="0.22 0.22 0.24" ambient="0.18 0.19 0.20" specular="0.06 0.06 0.07"/>
    <rgba haze="0.16 0.18 0.21 1"/>
    <global azimuth="150" elevation="-25" offwidth="1280" offheight="960"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map force="0.1" zfar="30" shadowclip="1.2"/>
  </visual>

  <custom>
    <text name="instruction" data="Arrange the letter blocks to spell L Z Y."/>
  </custom>

  <asset>
    <!-- 高级深炭灰摄影棚渐变背景 -->
    <texture type="skybox" builtin="gradient" rgb1="0.22 0.24 0.28" rgb2="0.10 0.11 0.13" width="512" height="2048"/>

    <!-- 柔和磨砂实验室白桌纹理 -->
    <texture name="tex_table" type="2d" file="assets_lzy/studio_table.png"/>
    <material name="mat_table" texture="tex_table" texrepeat="1 1" specular="0.12" shininess="0.25" reflectance="0.035"/>
    <material name="mat_table_edge" rgba="0.16 0.17 0.19 1" specular="0.25" shininess="0.4"/>
    <material name="mat_rail" rgba="0.11 0.12 0.14 1" specular="0.45" shininess="0.65" reflectance="0.08"/>
    <material name="mat_metal_trim" rgba="0.55 0.57 0.60 1" specular="0.7" shininess="0.8"/>
    <material name="mat_floor" rgba="0.12 0.13 0.15 1"/>

    <!-- 精雕倒角 3D 字母网格 -->
    <mesh name="mesh_L" file="assets_lzy/letter_L.obj"/>
    <mesh name="mesh_Z" file="assets_lzy/letter_Z.obj"/>
    <mesh name="mesh_Y" file="assets_lzy/letter_Y.obj"/>

    <!-- 孙同学同款高级哑光 3D 打印彩色材质（微高光凸显 45° 倒角棱线） -->
    <material name="mat_L" rgba="0.11 0.43 0.85 1" specular="0.45" shininess="0.55" reflectance="0.04"/>
    <material name="mat_Z" rgba="0.13 0.63 0.34 1" specular="0.45" shininess="0.55" reflectance="0.04"/>
    <material name="mat_Y" rgba="0.84 0.19 0.21 1" specular="0.45" shininess="0.55" reflectance="0.04"/>
  </asset>

  <default>
    <!-- 视觉精致倒角网格：不参与物理碰撞 -->
    <default class="letter_vis">
      <geom type="mesh" contype="0" conaffinity="0" group="0"/>
    </default>
    <!-- 精确凹形物理碰撞体：完全隐身(alpha=0)，保证夹爪可深入字母空隙 -->
    <default class="letter_col">
      <geom type="box" rgba="0 0 0 0" condim="4" friction="1.8 0.05 0.005" solref="0.006 1" density="450" group="3"/>
    </default>
    <default class="decor">
      <geom type="box" contype="0" conaffinity="0"/>
    </default>
  </default>

  <worldbody>
    <!-- 摄影棚三点布光：主光(左前上方柔影) + 补光(右侧冷光) + 轮廓背光(勾勒倒角高光) -->
    <light name="key_light" pos="0.32 0.35 1.15" dir="-0.10 -0.25 -1" directional="false" cutoff="55" exponent="6" diffuse="0.58 0.58 0.57" specular="0.38 0.38 0.38" castshadow="true"/>
    <light name="fill_light" pos="0.15 -0.55 0.85" dir="0.05 0.45 -1" directional="false" cutoff="65" exponent="4" diffuse="0.32 0.34 0.38" specular="0.18 0.18 0.20" castshadow="false"/>
    <light name="rim_light" pos="0.65 0.0 0.55" dir="-0.75 0.0 -0.65" directional="false" cutoff="50" exponent="5" diffuse="0.26 0.27 0.28" specular="0.40 0.40 0.42" castshadow="false"/>

    <!-- 实验室主工作台：磨砂白桌面 + 深炭黑铝合金包边 -->
    <geom name="table" type="box" size="0.34 0.40 0.015" pos="0.22 0 -0.015" material="mat_table"/>
    <geom class="decor" size="0.348 0.408 0.0145" pos="0.22 0 -0.016" material="mat_table_edge"/>

    <!-- 类似 INTACT-Zero 底部的工业黑阳极氧化铝型材机械臂安装导轨 -->
    <geom name="mount_rail" type="box" size="0.055 0.34 0.006" pos="0.0 0 0.006" material="mat_rail"/>
    <geom class="decor" size="0.003 0.335 0.0062" pos="0.048 0 0.006" material="mat_metal_trim"/>
    <geom class="decor" size="0.003 0.335 0.0062" pos="-0.048 0 0.006" material="mat_metal_trim"/>

    <geom name="floor" type="plane" size="2.0 2.0 0.05" pos="0 0 -0.75" material="mat_floor"/>

    <!-- 机械臂安装在黑色铝型材导轨表面 -->
    <site name="so101_mount" pos="0 0 0.012"/>

    <!-- 纤薄 3D 倒角字母 L (6.2mm 厚，视觉网格 + 精确凹形碰撞体) -->
    <body name="letter_L" pos="0.265 0.072 {hz:.5f}">
      <freejoint/>
      <geom class="letter_vis" mesh="mesh_L" material="mat_L"/>
      <geom class="letter_col" pos="0.000 {hw - ht:.5f} 0" size="{hh:.5f} {ht:.5f} {hz:.5f}"/>
      <geom class="letter_col" pos="{-(hh - ht):.5f} {l_bar_cy:.5f} 0" size="{ht:.5f} {l_bar_w/2:.5f} {hz:.5f}"/>
    </body>

    <!-- 纤薄 3D 倒角字母 Z (6.2mm 厚) -->
    <body name="letter_Z" pos="0.265 0.000 {hz:.5f}">
      <freejoint/>
      <geom class="letter_vis" mesh="mesh_Z" material="mat_Z"/>
      <geom class="letter_col" pos="{hh - ht:.5f} 0.000 0" size="{ht:.5f} {hw:.5f} {hz:.5f}"/>
      <geom class="letter_col" pos="{-(hh - ht):.5f} 0.000 0" size="{ht:.5f} {hw:.5f} {hz:.5f}"/>
      <geom class="letter_col" pos="0.000 0.000 0" euler="0 0 {ang_z:.2f}" size="{len_z/2:.5f} {ht:.5f} {hz:.5f}"/>
    </body>

    <!-- 纤薄 3D 倒角字母 Y (6.2mm 厚) -->
    <body name="letter_Y" pos="0.265 -0.072 {hz:.5f}">
      <freejoint/>
      <geom class="letter_vis" mesh="mesh_Y" material="mat_Y"/>
      <geom class="letter_col" pos="{(-hh + x_j_out)/2:.5f} 0.000 0" size="{(x_j_out - (-hh))/2:.5f} {ht:.5f} {hz:.5f}"/>
      <geom class="letter_col" pos="{cx_y_arm:.5f} {cy_yl:.5f} 0" euler="0 0 {ang_yl:.2f}" size="{len_y_arm/2:.5f} {ht:.5f} {hz:.5f}"/>
      <geom class="letter_col" pos="{cx_y_arm:.5f} {-cy_yl:.5f} 0" euler="0 0 {-ang_yl:.2f}" size="{len_y_arm/2:.5f} {ht:.5f} {hz:.5f}"/>
    </body>

    <!-- 相机机位 -->
    <!-- 1. INTACT-Zero 同款工作室后上方斜俯视主视角（带完整黑色导轨+白桌+LZY） -->
    <camera name="overview" pos="-0.06 0.0 0.42" xyaxes="0 -1 0 0.78 0 0.625" fovy="52"/>
    <!-- 2. 电影级低角度近景特写（凸显 6.2mm 纤薄厚度与 45° 倒角高光） -->
    <camera name="closeup" pos="0.14 -0.145 0.095" xyaxes="0.72 -0.69 0 0.30 0.31 0.90" fovy="40"/>
    <!-- 3. 侧上方三视角（像 INTACT-Zero 人手干扰镜头那样的斜45°构图） -->
    <camera name="side_studio" pos="0.14 -0.34 0.25" xyaxes="0.93 0.37 0 -0.22 0.56 0.80" fovy="46"/>
  </worldbody>
</mujoco>
"""

xml_path = ENV_DIR / "so101_lzy.xml"
xml_path.write_text(xml_content)


def build_studio_model(scene_path: Path, root: Path) -> mujoco.MjModel:
    """编译场景并将 SO-101 机械臂涂装升级为高级工业风（哑光钛白壳体 + 炭黑精密舵机）"""
    spec = mujoco.MjSpec.from_file(str(scene_path))
    arm = mujoco.MjSpec.from_file(str(root / "robotstudio_so101" / "so101.xml"))
    for mat in arm.materials:
        if mat.name.startswith("sts3215"):
            mat.rgba = [0.13, 0.14, 0.16, 1.0]
            mat.specular = 0.5
            mat.shininess = 0.6
        else:
            # 高级哑光冷银白工业涂装（类似 Franka / Apple 风格）
            mat.rgba = [0.86, 0.88, 0.90, 1.0]
            mat.specular = 0.42
            mat.shininess = 0.55
            mat.reflectance = 0.04
    for name in dir(arm.option):
        if not name.startswith("_"):
            try:
                setattr(spec.option, name, getattr(arm.option, name))
            except Exception:
                pass
    spec.attach(arm, site="so101_mount", prefix="")
    return spec.compile()


def aim_camera(model, cam_name, pos, target):
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    # MuJoCo camera quat: columns are [right, up, -fwd]
    R = np.column_stack([right, up, -fwd])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    model.cam_pos[cid] = p
    model.cam_quat[cid] = quat


model = build_studio_model(xml_path, ENV_DIR)
# 精确瞄准三个机位
aim_camera(model, "overview",    [ 0.10,  0.00, 0.46], [0.24,  0.00, 0.005])
aim_camera(model, "closeup",     [ 0.14, -0.14, 0.085], [0.265, 0.00, 0.003])
aim_camera(model, "side_studio", [ 0.08, -0.34, 0.24], [0.23,  0.02, 0.02])

data = mujoco.MjData(model)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
qadr = np.array([model.joint(n).qposadr[0] for n in JOINTS])
actuators = np.array([model.actuator(n).id for n in JOINTS])
lo, hi = model.actuator_ctrlrange[actuators].T.copy()

# 机械臂摆一个自然舒展的工业待命姿态
init_deg = np.array([-12.0, -92.0, 88.0, 62.0, 0.0, 38.0])
ctrl = np.deg2rad(init_deg)
ctrl[5] = lo[5] + init_deg[5] / 100.0 * (hi[5] - lo[5])
data.qpos[qadr] = ctrl
data.ctrl[actuators] = ctrl
mujoco.mj_forward(model, data)

# 只渲染 group 0/1/2，确保隐身碰撞体 group 3 彻底不可见
scene_opt = mujoco.MjvOption()
scene_opt.geomgroup[3] = 0

renderer = mujoco.Renderer(model, height=480, width=640)
def render_cam(cam):
    renderer.update_scene(data, camera=cam, scene_option=scene_opt)
    return renderer.render().copy()

img_over_done = render_cam("overview")
img_side_done = render_cam("side_studio")
img_close_done = render_cam("closeup")

def set_body(name, pos, yaw_deg):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    qa = int(model.jnt_qposadr[model.body_jntadr[bid]])
    data.qpos[qa:qa+3] = pos
    rad = math.radians(yaw_deg)
    data.qpos[qa+3:qa+7] = [math.cos(rad/2), 0.0, 0.0, math.sin(rad/2)]

# 打散初始状态
set_body("letter_L", [0.18,  0.11, hz],  28)
set_body("letter_Z", [0.27, -0.10, hz], -32)
set_body("letter_Y", [0.23,  0.01, hz],  42)
mujoco.mj_forward(model, data)
img_over_init = render_cam("overview")

# 拼成 2x2 高清工作室预览图 (1304 x 1032)
canvas = Image.new("RGB", (640 * 2 + 24, 480 * 2 + 72), (18, 20, 24))
draw = ImageDraw.Draw(canvas)
tiles = [
    (img_over_init,  8,       32,       "1. Scattered Start (Studio Overview)"),
    (img_over_done,  640+16,  32,       "2. Goal: Spelled 'L Z Y' (Studio Overview)"),
    (img_side_done,  8,       480+64,   "3. Studio Side Angle (Industrial Setup)"),
    (img_close_done, 640+16,  480+64,   "4. Close-up: 7.5mm Slim Beveled 'L Z Y'"),
]
for arr, x, y, title in tiles:
    canvas.paste(Image.fromarray(arr), (x, y))
    draw.text((x + 8, y - 22), title, fill=(230, 235, 242))

out_path = HERE / "outputs" / "lzy_studio_preview.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
canvas.save(out_path)
print("Studio preview saved to:", out_path)
