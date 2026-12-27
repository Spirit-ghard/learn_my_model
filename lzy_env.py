import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE / "so101_env"
SCENE_XML = ENV_DIR / "so101_lzy.xml"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LETTERS = ("letter_L", "letter_Z", "letter_Y")

# 目标拼写位（在 overview/top 视角中，从左到右正读 L Z Y，yaw=0°）
GOAL_POSES: Dict[str, Tuple[float, float, float]] = {
    "letter_L": (0.262,  0.072, 0.0),
    "letter_Z": (0.262,  0.000, 0.0),
    "letter_Y": (0.262, -0.072, 0.0),
}

# 每个字母在自身局部坐标系下的最优抓取点 (local_x, local_y, grasp_stroke_yaw_rad)
# grasp_stroke_yaw_rad 是笔画方向在字母局部 XY 平面内的角度（夹爪开合轴垂直于该笔画）
# 尺寸回顾: H=0.062, W=0.042, T=0.0076, THICK=0.0062
GRASP_LOCAL: Dict[str, Tuple[float, float, float]] = {
    "letter_L": ( 0.012,  0.0172, 0.0),                    # 抓 L 的竖杠中段（沿局部 X 轴）
    "letter_Z": ( 0.000,  0.0000, math.radians(-32.2)),    # 抓 Z 的斜杠正中心（重心平衡！）
    "letter_Y": (-0.016,  0.0000, 0.0),                    # 抓 Y 的下竖干中段（沿局部 X 轴对称）
}

# 机械臂安全待命姿态（角度制 + 夹爪 0~100；wrist_roll 设在规范单峰中心 +90° 防止翻转！）
INIT_JOINTS_DEG = np.array([0.0, -90.0, 86.0, 62.0, 90.0, 35.0], dtype=np.float32)

# 随机摆放区域（宽敞的桌面工作区，确保 SO-101 全区物理可达，三个字母可任意互换顺序与角度）
SPAWN_X_RANGE = (0.175, 0.272)
SPAWN_Y_RANGE = (-0.105, 0.105)
MAX_REACH_R = 0.282
SPAWN_YAW_DEG = 45.0
MIN_LETTER_DIST = 0.068  # 字母中心最小间距，防初始重叠

LETTER_HZ = 0.00375  # 7.5mm 厚的一半


def wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def quat_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def aim_camera(model: mujoco.MjModel, cam_name: str, pos, target) -> None:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        return
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.column_stack([right, up, -fwd])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    model.cam_pos[cid] = p
    model.cam_quat[cid] = quat


def build_studio_lzy_model(scene_path: Path = SCENE_XML, root: Path = ENV_DIR) -> mujoco.MjModel:
    """编译工作室级 L-Z-Y 场景并挂载高级工业涂装 SO-101 机械臂 + 精准夹持点 site"""
    spec = mujoco.MjSpec.from_file(str(scene_path))
    arm = mujoco.MjSpec.from_file(str(root / "robotstudio_so101" / "so101.xml"))
    for mat in arm.materials:
        if mat.name.startswith("sts3215"):
            mat.rgba = [0.13, 0.14, 0.16, 1.0]
            mat.specular = 0.5
            mat.shininess = 0.6
        else:
            mat.rgba = [0.86, 0.88, 0.90, 1.0]
            mat.specular = 0.42
            mat.shininess = 0.55
            mat.reflectance = 0.04

    # 给 SO-101 塑料尖爪加装真机同款对称平齐炭黑硅胶防滑指垫（抓 7.5mm 纤薄字母稳且美观）
    pad_mat = arm.add_material()
    pad_mat.name = "silicone_pad_mat"
    pad_mat.rgba = [0.10, 0.11, 0.13, 1.0]
    pad_mat.specular = 0.25
    pad_mat.shininess = 0.30

    b_fix = arm.body("gripper")
    g_fix = b_fix.add_geom()
    g_fix.name = "pad_fixed"
    g_fix.type = mujoco.mjtGeom.mjGEOM_BOX
    g_fix.pos = [-0.0085, -0.00022, -0.10613]
    g_fix.quat = [0.70711, 0.0, 0.70711, 0.0]
    g_fix.size = [0.0070, 0.0045, 0.0012]
    g_fix.material = "silicone_pad_mat"
    g_fix.condim = 4
    g_fix.friction = [2.2, 0.08, 0.01]
    g_fix.solref = [0.005, 1.0]

    b_mov = arm.body("moving_jaw_so101_v1")
    g_mov = b_mov.add_geom()
    g_mov.name = "pad_moving"
    g_mov.type = mujoco.mjtGeom.mjGEOM_BOX
    g_mov.pos = [-0.01176, -0.08357, 0.01902]
    g_mov.quat = [0.51461, -0.51461, 0.48495, -0.48495]
    g_mov.size = [0.0070, 0.0045, 0.0012]
    g_mov.material = "silicone_pad_mat"
    g_mov.condim = 4
    g_mov.friction = [2.2, 0.08, 0.01]
    g_mov.solref = [0.005, 1.0]

    for name in dir(arm.option):
        if not name.startswith("_"):
            try:
                setattr(spec.option, name, getattr(arm.option, name))
            except Exception:
                pass
    spec.attach(arm, site="so101_mount", prefix="")
    model = spec.compile()
    # 提高接触约束抗穿透比例与防滑迭代，保证纤薄轻质 3D 字母被夹爪稳定抓取不穿透不打滑
    model.opt.impratio = 10.0
    model.opt.noslip_iterations = 3

    # 校准工作室级相机机位
    aim_camera(model, "overview",     [0.10,  0.00, 0.46], [0.24,  0.00, 0.005])
    aim_camera(model, "front_policy", [0.49,  0.00, 0.32], [0.225, 0.00, 0.005])
    aim_camera(model, "closeup",      [0.14, -0.14, 0.085], [0.262, 0.00, 0.003])
    aim_camera(model, "side_studio",  [0.08, -0.34, 0.24], [0.23,  0.02, 0.02])
    return model


class SO101LZYEnv:
    """
    SO-101 拼字母 L-Z-Y 仿真环境（工作室级渲染 + 精确凹形物理碰撞 + 实时扰动接口）
    观测：overview (俯视全景) + wrist_cam (腕部特写) + 6 轴关节角（度制 + 夹爪 0~100）
    """
    def __init__(
        self,
        fps: int = 15,
        obs_h: int = 144,
        obs_w: int = 192,
        render_h: int = 360,
        render_w: int = 480,
        max_steps: int = 450,
    ):
        self.fps = fps
        self.obs_h = obs_h
        self.obs_w = obs_w
        self.max_steps = max_steps

        self.model = build_studio_lzy_model()
        self.substeps = max(1, round(1.0 / (fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1.0 / (fps * self.substeps)
        self.data = mujoco.MjData(self.model)

        self.obs_renderer = mujoco.Renderer(self.model, height=obs_h, width=obs_w)
        self.hq_renderer = mujoco.Renderer(self.model, height=render_h, width=render_w)

        self.scene_opt = mujoco.MjvOption()
        self.scene_opt.geomgroup[3] = 0  # 隐藏精确凹形物理碰撞盒，仅显示精致倒角视觉网格

        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINTS])
        self.dofadr = np.array([self.model.joint(n).dofadr[0] for n in JOINTS])
        self.actuators = np.array([self.model.actuator(n).id for n in JOINTS])
        self.lo, self.hi = self.model.actuator_ctrlrange[self.actuators].T.copy()

        self.letter_bids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in LETTERS
        }
        self.letter_qadrs = {
            name: int(self.model.jnt_qposadr[self.model.body_jntadr[bid]])
            for name, bid in self.letter_bids.items()
        }
        self.gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.fixed_tip_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1")
        self.moving_tip_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip1")

        self.step_count = 0
        self.rng = np.random.default_rng(0)

    def to_ctrl(self, values_deg: np.ndarray) -> np.ndarray:
        ctrl = np.deg2rad(np.asarray(values_deg, dtype=np.float64))
        ctrl[5] = self.lo[5] + float(values_deg[5]) / 100.0 * (self.hi[5] - self.lo[5])
        return np.clip(ctrl, self.lo, self.hi)

    def joint_state_deg(self) -> np.ndarray:
        q = self.data.qpos[self.qadr]
        s = np.rad2deg(q)
        s[5] = (q[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100.0
        return s.astype(np.float32)

    def set_letter_pose(self, name: str, x: float, y: float, yaw_rad: float, z: float = LETTER_HZ) -> None:
        qa = self.letter_qadrs[name]
        self.data.qpos[qa : qa + 3] = [x, y, z]
        self.data.qpos[qa + 3 : qa + 7] = [math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)]
        # 清零速度防止弹飞
        va = int(self.model.jnt_dofadr[self.model.body_jntadr[self.letter_bids[name]]])
        self.data.qvel[va : va + 6] = 0.0

    def get_letter_pose(self, name: str) -> Tuple[np.ndarray, float]:
        bid = self.letter_bids[name]
        pos = self.data.xpos[bid].copy()
        yaw = quat_to_yaw(self.data.xquat[bid])
        return pos, yaw

    def get_letter_grasp_world(self, name: str) -> Tuple[np.ndarray, float]:
        """返回字母最优抓取点在世界坐标系下的 (xyz, stroke_yaw_world)"""
        pos, yaw = self.get_letter_pose(name)
        lx, ly, l_stroke_yaw = GRASP_LOCAL[name]
        c, s = math.cos(yaw), math.sin(yaw)
        wx = pos[0] + c * lx - s * ly
        wy = pos[1] + s * lx + c * ly
        return np.array([wx, wy, pos[2]], dtype=np.float64), wrap_angle(yaw + l_stroke_yaw)

    def is_letter_placed(self, name: str, pos_tol: float = 0.020, yaw_tol_deg: float = 20.0) -> bool:
        pos, yaw = self.get_letter_pose(name)
        gx, gy, gyaw = GOAL_POSES[name]
        xy_err = math.hypot(pos[0] - gx, pos[1] - gy)
        yaw_err = abs(math.degrees(wrap_angle(yaw - gyaw)))
        return (xy_err < pos_tol) and (yaw_err < yaw_tol_deg) and (pos[2] < 0.016)

    def placed_status(self) -> Dict[str, bool]:
        return {name: self.is_letter_placed(name) for name in LETTERS}

    def num_placed(self) -> int:
        return sum(self.placed_status().values())

    def is_success(self) -> bool:
        return self.num_placed() == len(LETTERS)

    def perturb_letter(
        self,
        name: str,
        dx: Optional[float] = None,
        dy: Optional[float] = None,
        dyaw_deg: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[float, float, float]:
        """模拟部署时人手把某个字母移走/推歪（自动避开其他字母），用于实时追踪测试！"""
        r = rng if rng is not None else self.rng
        others = [self.get_letter_pose(n)[0][:2] for n in LETTERS if n != name]
        cur_pos, cur_yaw = self.get_letter_pose(name)

        for _ in range(100):
            if dx is not None and dy is not None:
                nx = float(np.clip(cur_pos[0] + dx, SPAWN_X_RANGE[0], SPAWN_X_RANGE[1]))
                ny = float(np.clip(cur_pos[1] + dy, SPAWN_Y_RANGE[0], SPAWN_Y_RANGE[1]))
                nyaw = wrap_angle(cur_yaw + math.radians(dyaw_deg or 0.0))
                dx = dy = None  # 若冲突则下轮随机采样
            else:
                # 至少移开 4.5cm，确保明显偏离原目标位
                nx = float(r.uniform(SPAWN_X_RANGE[0], SPAWN_X_RANGE[1] - 0.015))
                ny = float(r.uniform(SPAWN_Y_RANGE[0], SPAWN_Y_RANGE[1]))
                if math.hypot(nx, ny) > MAX_REACH_R:
                    continue
                nyaw = math.radians(float(r.uniform(-SPAWN_YAW_DEG, SPAWN_YAW_DEG)))
                gx, gy, _ = GOAL_POSES[name]
                if math.hypot(nx - gx, ny - gy) < 0.055:
                    continue
            if all(math.hypot(nx - ox, ny - oy) > MIN_LETTER_DIST for ox, oy in others):
                self.set_letter_pose(name, nx, ny, nyaw)
                mujoco.mj_forward(self.model, self.data)
                return nx, ny, math.degrees(nyaw)
        return float(cur_pos[0]), float(cur_pos[1]), math.degrees(cur_yaw)

    def reset(
        self,
        seed: Optional[int] = None,
        joint_noise_deg: float = 1.5,
        custom_poses: Optional[Dict[str, Tuple[float, float, float]]] = None,
    ) -> Dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        joints = INIT_JOINTS_DEG.copy()
        if joint_noise_deg > 0:
            joints[:5] += self.rng.uniform(-joint_noise_deg, joint_noise_deg, 5).astype(np.float32)
        ctrl = self.to_ctrl(joints)
        self.data.qpos[self.qadr] = ctrl
        self.data.ctrl[self.actuators] = ctrl

        if custom_poses is not None:
            for name, (x, y, yaw_deg) in custom_poses.items():
                self.set_letter_pose(name, x, y, math.radians(yaw_deg))
        else:
            for _outer in range(50):
                placed_xy: List[Tuple[float, float]] = []
                sampled = {}
                ok_all = True
                for name in LETTERS:
                    found = False
                    for _ in range(200):
                        x = float(self.rng.uniform(*SPAWN_X_RANGE))
                        y = float(self.rng.uniform(*SPAWN_Y_RANGE))
                        if math.hypot(x, y) > MAX_REACH_R:
                            continue
                        yaw = math.radians(float(self.rng.uniform(-SPAWN_YAW_DEG, SPAWN_YAW_DEG)))
                        if all(math.hypot(x - px, y - py) > MIN_LETTER_DIST for px, py in placed_xy):
                            gx, gy, _ = GOAL_POSES[name]
                            if math.hypot(x - gx, y - gy) > 0.032 or abs(math.degrees(yaw)) > 22.0:
                                sampled[name] = (x, y, yaw)
                                placed_xy.append((x, y))
                                found = True
                                break
                    if not found:
                        ok_all = False
                        break
                if ok_all:
                    for name, (x, y, yaw) in sampled.items():
                        self.set_letter_pose(name, x, y, yaw)
                    break
            else:
                raise RuntimeError("Failed to sample non-overlapping initial LZY poses")

        mujoco.mj_forward(self.model, self.data)
        # 物理稳定几步，让字母平稳落在桌面上
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
        self.step_count = 0
        return self.get_obs()

    def render_obs_cam(self, cam_name: str) -> np.ndarray:
        self.obs_renderer.update_scene(self.data, camera=cam_name, scene_option=self.scene_opt)
        return self.obs_renderer.render().copy()

    def render_hq_cam(self, cam_name: str) -> np.ndarray:
        self.hq_renderer.update_scene(self.data, camera=cam_name, scene_option=self.scene_opt)
        return self.hq_renderer.render().copy()

    def get_obs(self) -> Dict:
        return {
            "front": self.render_obs_cam("front_policy"),
            "wrist": self.render_obs_cam("wrist_cam"),
            "state": self.joint_state_deg(),
        }

    def step(self, action_deg: np.ndarray, render_obs: bool = True):
        self.data.ctrl[self.actuators] = self.to_ctrl(action_deg)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        obs = self.get_obs() if render_obs else None
        done = self.is_success()
        truncated = self.step_count >= self.max_steps
        return obs, done, truncated

    def close(self) -> None:
        self.obs_renderer.close()
        self.hq_renderer.close()
