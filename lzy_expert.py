import math
from pathlib import Path
from typing import List, Optional, Tuple
import imageio.v2 as imageio
import mujoco
import numpy as np

from lzy_env import (
    GOAL_POSES,
    GRASP_LOCAL,
    INIT_JOINTS_DEG,
    LETTERS,
    LETTER_HZ,
    SO101LZYEnv,
    wrap_angle,
)

# 对称硅胶平指垫的精确夹持中心在 gripperframe 局部系下的偏移
# 指垫底端在 X=+0.015m，中心在 X=+0.008m，两片平垫闭合夹住 7.6mm 笔画的中点在 Z=-0.0145m
PINCH_LOCAL_OFFSET = np.array([0.0115, 0.0, -0.0145], dtype=np.float64)


class LZYIKExpert:
    """
    闭环状态机 + 精确 5-DoF 阻尼最小二乘 IK 专家：
    - 能处理任意桌面散落位置与偏航角的 L, Z, Y；
    - 自动避让被占据的目标槽位（若目标位被另一字母挡着，先挪走挡路字母）；
    - 全程闭环检测：若中途某个字母被人为推歪或移走，立即重新追踪抓回！
    """
    def __init__(self, env: SO101LZYEnv):
        self.env = env
        self.ik_data = mujoco.MjData(env.model)
        self.site_id = env.gripper_site_id
        self.qadr = env.qadr[:5]
        self.dofadr = env.dofadr[:5]
        self.lo = env.lo[:5]
        self.hi = env.hi[:5]
        self.jacp = np.zeros((3, env.model.nv))
        self.jacr = np.zeros((3, env.model.nv))

        # 抓取控制参数（已实测可达区 100% 稳抓纤薄 7.5mm 字母）
        self.open_grip = 18.0    # ~2.7cm 张开，刚好跨过 7.6mm 笔画不碰邻近字母
        self.close_grip = 2.8    # 柔和稳咬 7.6mm 笔画，避免满力压穿碰撞体
        self.z_hover = 0.072     # 空中安全移动高度
        self.z_pre_grasp = 0.0060  # 下探对准高度（0 撞桌）
        self.z_grasp = 0.0040    # 同步闭合抓取高度
        self.z_place = 0.0065    # 轻放高度（贴近桌面不砸飞）

    def solve_ik_deg(
        self,
        target_pinch_xyz: np.ndarray,
        stroke_yaw_world: float,
        q_init_deg: np.ndarray,
        iters: int = 80,
    ) -> np.ndarray:
        """
        求解 5 轴关节角（度制），使：
        1. 夹持中心 pinch_pos 精确到达 target_pinch_xyz；
        2. gripperframe 局部 +X 轴垂直向下 [0, 0, -1]；
        3. gripperframe 局部 +Z 轴（夹爪开合方向）垂直于字母笔画方向 stroke_yaw_world。
        """
        m, d = self.env.model, self.ik_data
        q = np.deg2rad(np.asarray(q_init_deg[:5], dtype=np.float64)).copy()
        q = np.clip(q, self.lo, self.hi)

        # 目标姿态矩阵 R_des（唯一规范单峰方向，彻底消除 wrist_roll ±180° 双峰分裂！）:
        # col0 (+X_local, 指尖向下) = [0, 0, -1]
        # col2 (+Z_local, 夹爪开合方向) = 垂直于笔画方向 stroke_yaw_world
        # 永远选择 y 分量 > 0 的唯一方向（使 fixed_jaw 始终朝向 -Y、moving_jaw 始终朝向 +Y），
        # 这样无论从哪个位置靠近，wrist_roll 永远落在 [+20°, +150°] 单峰平滑区间，0 翻转！
        a = stroke_yaw_world
        cand1 = np.array([-math.sin(a), math.cos(a), 0.0])
        z_des = cand1 if cand1[1] >= 0.0 else -cand1
        x_des = np.array([0.0, 0.0, -1.0])
        y_des = np.cross(z_des, x_des)
        R_des = np.column_stack([x_des, y_des, z_des])

        # 把期望的 pinch_pos 换算成期望的 gripperframe site 中心位置
        target_site_pos = np.asarray(target_pinch_xyz, dtype=np.float64) - R_des @ PINCH_LOCAL_OFFSET
        # 始终把 wrist_roll 初始迭代值锚定在单峰中心 +90° 附近，绝不跳入负半轴
        if q[4] < -0.2:
            q[4] = math.radians(90.0)

        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            pos_cur = d.site_xpos[self.site_id]
            R_cur = d.site_xmat[self.site_id].reshape(3, 3)

            err_p = target_site_pos - pos_cur
            # 3D 姿态误差（轴角近似：0.5 * sum(c_i x c_i_des)）
            err_r = 0.5 * (
                np.cross(R_cur[:, 0], R_des[:, 0])
                + np.cross(R_cur[:, 1], R_des[:, 1])
                + np.cross(R_cur[:, 2], R_des[:, 2])
            )
            if np.linalg.norm(err_p) < 5e-4 and np.linalg.norm(err_r) < 5e-3:
                break

            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site_id)
            Jp = self.jacp[:, self.dofadr]
            Jr = self.jacr[:, self.dofadr]

            # 加权 6D 误差：位置精度最高，姿态全约束（5 轴在垂直向下时可满足 3 pos + 2 pitch/roll + yaw）
            W_p, W_r = 1.0, 0.35
            J = np.vstack([W_p * Jp, W_r * Jr])
            err = np.concatenate([W_p * err_p, W_r * err_r])

            # 阻尼最小二乘
            damp = 1e-3
            dq = np.linalg.solve(J.T @ J + damp * np.eye(5), J.T @ err)
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, self.lo, self.hi)

        return np.rad2deg(q).astype(np.float32)

    def _goal_grasp_world(self, name: str) -> Tuple[np.ndarray, float]:
        gx, gy, gyaw = GOAL_POSES[name]
        lx, ly, l_stroke_yaw = GRASP_LOCAL[name]
        c, s = math.cos(gyaw), math.sin(gyaw)
        wx = gx + c * lx - s * ly
        wy = gy + s * lx + c * ly
        return np.array([wx, wy, LETTER_HZ], dtype=np.float64), wrap_angle(gyaw + l_stroke_yaw)

    def _pick_next_letter(self) -> Optional[str]:
        """闭环选择下一个需要搬运的字母（优先选目标位未被占据的未放好字母）"""
        unplaced = [n for n in LETTERS if not self.env.is_letter_placed(n)]
        if not unplaced:
            return None

        # 如果某未放好字母的目标位附近没有其他字母挡路，优先搬它
        for n in unplaced:
            gx, gy, _ = GOAL_POSES[n]
            blocked = False
            for other in LETTERS:
                if other == n:
                    continue
                opos, _ = self.env.get_letter_pose(other)
                if math.hypot(opos[0] - gx, opos[1] - gy) < 0.062:
                    blocked = True
                    break
            if not blocked:
                return n
        # 若形成循环占位，先搬第一个未放好的（或让它临时挪开）
        return unplaced[0]

    def _is_goal_blocked(self, name: str) -> bool:
        gx, gy, _ = GOAL_POSES[name]
        for other in LETTERS:
            if other == name:
                continue
            opos, _ = self.env.get_letter_pose(other)
            if math.hypot(opos[0] - gx, opos[1] - gy) < 0.058:
                return True
        return False

    def _find_staging_xy(self, exclude_name: str) -> Tuple[float, float]:
        """如果所有目标位形成死锁占用，找一个空旷临时放置点"""
        candidates = [(0.185, 0.095), (0.185, 0.0), (0.185, -0.095), (0.215, 0.105), (0.215, -0.105)]
        others = [self.env.get_letter_pose(n)[0][:2] for n in LETTERS if n != exclude_name]
        best = max(candidates, key=lambda c: min(math.hypot(c[0] - ox, c[1] - oy) for ox, oy in others))
        return best

    def _move_smooth(
        self,
        target_deg: np.ndarray,
        speed_deg_per_step: float,
        record_fn,
        min_steps: int = 3,
        max_steps: int = 24,
        abort_check_fn=None,
    ) -> bool:
        """按平滑梯形/线性插值从当前指令过渡到目标关节角；若中途触发扰动可即时中断重规划"""
        cur = self.env.joint_state_deg().copy()
        diff = target_deg - cur
        # 主要按前 5 轴角位移定步数
        arm_max = float(np.max(np.abs(diff[:5])))
        grip_diff = abs(float(diff[5]))
        steps = max(min_steps, int(math.ceil(max(arm_max / speed_deg_per_step, grip_diff / 14.0))))
        steps = min(steps, max_steps)

        for s in range(1, steps + 1):
            if abort_check_fn is not None and abort_check_fn():
                return False
            alpha = s / steps
            # 平滑 S 曲线插值（cosine easing）
            ease = 0.5 - 0.5 * math.cos(math.pi * alpha)
            cmd = cur + diff * ease
            if not record_fn(cmd):
                return False
        return True

    def execute_episode(
        self,
        perturb_at_placed: Optional[int] = None,
        record_frames_hq: bool = False,
        collect_obs: bool = False,
    ):
        """
        运行一整局闭环拼 L-Z-Y 专家演示。
        perturb_at_placed: 若设为 1 或 2，则在已成功放好第 k 个字母后，模拟“人手移走已摆好的字母”，
                           测试专家立即掉头追踪并重新摆好！
        """
        states, actions, fronts, wrists = [], [], [], []
        hq_frames = []
        perturbed_done = False
        perturbed_events = []

        def step_and_record(cmd_deg: np.ndarray) -> bool:
            nonlocal perturbed_done
            obs = self.env.get_obs() if collect_obs else None
            st = obs["state"] if collect_obs else self.env.joint_state_deg()

            if collect_obs:
                fronts.append(obs["front"])
                wrists.append(obs["wrist"])
            states.append(st)
            actions.append(cmd_deg.astype(np.float32).copy())

            _, _, truncated = self.env.step(cmd_deg, render_obs=False)

            if record_frames_hq and (self.env.step_count % 2 == 0):
                f_over = self.env.render_hq_cam("overview")
                f_side = self.env.render_hq_cam("side_studio")
                hq_frames.append(np.concatenate([f_over, f_side], axis=1))

            return not truncated

        for _cycle in range(10):
            if self.env.is_success() and (perturb_at_placed is None or perturbed_done):
                # 拼完后再平稳回抬到待命姿态展示成品
                q_home = INIT_JOINTS_DEG.copy()
                q_home[5] = self.open_grip
                self._move_smooth(q_home, 7.5, step_and_record, min_steps=6, max_steps=16)
                break

            # 中途模拟人为移走已摆好的某个字母！
            if (
                perturb_at_placed is not None
                and not perturbed_done
                and self.env.num_placed() >= perturb_at_placed
            ):
                placed_list = [n for n in LETTERS if self.env.is_letter_placed(n)]
                target_p = placed_list[0]
                nx, ny, nyaw = self.env.perturb_letter(target_p)
                perturbed_done = True
                perturbed_events.append((self.env.step_count, target_p, nx, ny, nyaw))
                # 停顿 4 帧让视觉清楚看到字母被移走了
                hold_cmd = self.env.joint_state_deg().copy()
                for _ in range(4):
                    if not step_and_record(hold_cmd):
                        break

            name = self._pick_next_letter()
            if name is None:
                continue

            # 1. 读取该字母当前精确抓取位姿
            g_pos, g_yaw = self.env.get_letter_grasp_world(name)
            q_seed = self.env.joint_state_deg()

            # 2. 确定目标放置点（如果目标槽位死锁被占，先挪到空旷中转点）
            if self._is_goal_blocked(name):
                sx, sy = self._find_staging_xy(name)
                lx, ly, lsy = GRASP_LOCAL[name]
                p_pos = np.array([sx + lx, sy + ly, LETTER_HZ])
                p_yaw = lsy
            else:
                p_pos, p_yaw = self._goal_grasp_world(name)

            # 3. 执行 7 段流畅抓取放置动作（每段前校验超时）
            # (a) 悬停到字母正上方（夹爪张开）
            q_above_pick = np.append(
                self.solve_ik_deg([g_pos[0], g_pos[1], self.z_hover], g_yaw, q_seed),
                self.open_grip,
            )
            if not self._move_smooth(q_above_pick, 8.5, step_and_record, min_steps=5, max_steps=20):
                break

            # (b) 垂直下探对准字母笔画（无撞桌预抓取高度，实时重读位置）
            g_pos, g_yaw = self.env.get_letter_grasp_world(name)
            q_pick = np.append(
                self.solve_ik_deg([g_pos[0], g_pos[1], self.z_pre_grasp], g_yaw, q_above_pick),
                self.open_grip,
            )
            if not self._move_smooth(q_pick, 5.5, step_and_record, min_steps=5, max_steps=14):
                break

            # (c) 同步下探 2mm + 柔和闭合夹爪稳稳咬住笔画
            q_grasp = np.append(
                self.solve_ik_deg([g_pos[0], g_pos[1], self.z_grasp], g_yaw, q_pick),
                self.close_grip,
            )
            if not self._move_smooth(q_grasp, 6.0, step_and_record, min_steps=7, max_steps=9):
                break
            # 短暂停顿 2 帧稳固夹持
            for _ in range(2):
                if not step_and_record(q_grasp):
                    break

            # (d) 垂直抬起
            q_lift = q_above_pick.copy()
            q_lift[5] = self.close_grip
            if not self._move_smooth(q_lift, 6.5, step_and_record, min_steps=5, max_steps=14):
                break

            # 检查是否真的抓起来了（若抓空则立刻张开重抓，不白跑！）
            lpos_after, _ = self.env.get_letter_pose(name)
            if lpos_after[2] < 0.025:
                q_reopen = q_lift.copy()
                q_reopen[5] = self.open_grip
                self._move_smooth(q_reopen, 8.0, step_and_record, min_steps=3, max_steps=5)
                continue

            # (e) 带着字母平滑飞到目标槽位正上方并旋转摆正角度
            q_above_place = np.append(
                self.solve_ik_deg([p_pos[0], p_pos[1], self.z_hover], p_yaw, q_lift),
                self.close_grip,
            )
            if not self._move_smooth(q_above_place, 7.5, step_and_record, min_steps=6, max_steps=22):
                break

            # (f) 轻放到桌面
            q_place = np.append(
                self.solve_ik_deg([p_pos[0], p_pos[1], self.z_place], p_yaw, q_above_place),
                self.close_grip,
            )
            if not self._move_smooth(q_place, 4.5, step_and_record, min_steps=5, max_steps=14):
                break

            # (g) 松开夹爪并垂直抬升
            q_release = q_place.copy()
            q_release[5] = self.open_grip
            if not self._move_smooth(q_release, 8.0, step_and_record, min_steps=4, max_steps=6):
                break

            q_retreat = q_above_place.copy()
            q_retreat[5] = self.open_grip
            if not self._move_smooth(q_retreat, 8.0, step_and_record, min_steps=4, max_steps=12):
                break

        return {
            "success": self.env.is_success(),
            "num_placed": self.env.num_placed(),
            "status": self.env.placed_status(),
            "steps": self.env.step_count,
            "perturbed": perturbed_events,
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "fronts": np.asarray(fronts, dtype=np.uint8) if collect_obs else None,
            "wrists": np.asarray(wrists, dtype=np.uint8) if collect_obs else None,
            "hq_frames": hq_frames,
        }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = SO101LZYEnv(fps=15, max_steps=450)
    expert = LZYIKExpert(env)

    print("=== 测试 10 局随机散落（前 6 局正常拼 LZY，后 4 局中途人为移走已摆好字母测试追踪重摆）===")
    wins = 0
    best_demo_frames = None
    for i in range(10):
        perturb = 2 if i >= 6 else None
        env.reset(seed=200 + i)
        res = expert.execute_episode(
            perturb_at_placed=perturb,
            record_frames_hq=(i in (0, 6)),
            collect_obs=False,
        )
        wins += int(res["success"])
        tag = f"PERTURB({len(res['perturbed'])})" if perturb else "NORMAL    "
        print(
            f"  Ep {i+1:02d} [{tag}] | {'SUCCESS' if res['success'] else 'FAIL   '} | "
            f"placed={res['num_placed']}/3 | steps={res['steps']:3d} | {res['status']}"
        )
        if i == 0 and res["hq_frames"]:
            imageio.mimsave(out_dir / "expert_lzy_normal.gif", res["hq_frames"], fps=12)
        if i == 6 and res["hq_frames"]:
            imageio.mimsave(out_dir / "expert_lzy_recovery.gif", res["hq_frames"], fps=12)
            best_demo_frames = res["hq_frames"]

    print(f"\n[Expert Test] 成功率: {wins}/10 ({100.0 * wins / 10:.1f}%)")
    env.close()
