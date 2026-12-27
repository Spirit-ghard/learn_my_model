import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch

from lzy_env import INIT_JOINTS_DEG, LETTERS, SO101LZYEnv, quat_to_yaw
from lzy_expert import LZYIKExpert, PINCH_LOCAL_OFFSET
from model_v2 import LZYPolicyV2


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="采集零侧踢、纯垂直抬升的干净 DAgger 自救轨迹 (seed>=3500)")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/lzy_v2_dagger_best.pt")
    parser.add_argument("--target-recoveries", type=int, default=140)
    parser.add_argument("--seed-start", type=int, default=3500)
    parser.add_argument("--out-dir", type=str, default="./data/lzy_v2_dagger_clean")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    st_mean, st_std = stats["state_mean"], stats["state_std"]
    act_mean, act_std = stats["action_mean"], stats["action_std"]

    policy = LZYPolicyV2(
        d_model=256, nhead=8, num_encoder_layers=3, num_decoder_layers=4,
        dim_feedforward=768, state_dim=12, chunk_size=ckpt["chunk_size"], pretrained=False,
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], max_steps=480)
    expert = LZYIKExpert(env)

    max_frames = args.target_recoveries * 260
    front_mm = np.lib.format.open_memmap(
        out_dir / "front.npy", mode="w+", dtype=np.uint8, shape=(max_frames, stats["img_h"], stats["img_w"], 3)
    )
    wrist_mm = np.lib.format.open_memmap(
        out_dir / "wrist.npy", mode="w+", dtype=np.uint8, shape=(max_frames, stats["img_h"], stats["img_w"], 3)
    )
    states_list, actions_list, ep_ids_list = [], [], []

    collected = 0
    attempts = 0
    policy_wins = 0
    cursor = 0
    t0 = time.time()

    print(f"[Clean-DAgger] 目标采集 {args.target_recoveries} 条原地张爪+垂直抬升自救轨迹 (seed>={args.seed_start})...", flush=True)

    while collected < args.target_recoveries:
        seed = args.seed_start + attempts
        attempts += 1
        obs = env.reset(seed=seed, joint_noise_deg=1.5)
        prev_st = (obs["state"] - st_mean) / st_std

        recent_states = []
        last_placed = env.num_placed()
        steps_since_progress = 0
        need_rescue = False
        perturb_done = False
        want_perturb = (attempts % 3 == 0)

        while env.step_count < 240:
            if want_perturb and (not perturb_done) and env.num_placed() >= 2 and env.step_count > 30:
                placed_list = [n for n in LETTERS if env.is_letter_placed(n)]
                env.perturb_letter(placed_list[0])
                obs = env.get_obs()
                perturb_done = True
                steps_since_progress = 0
                recent_states.clear()

            ft = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            wt = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            cur_st = (obs["state"] - st_mean) / st_std
            st = torch.from_numpy(np.concatenate([cur_st, (cur_st - prev_st) * 5.0])).float().unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = policy(ft, wt, st)[0].float().cpu().numpy() * act_std + act_mean

            for k in range(4):
                prev_st = (obs["state"] - st_mean) / st_std
                obs, done, trunc = env.step(pred[k], render_obs=True)
                recent_states.append(obs["state"].copy())
                if len(recent_states) > 20:
                    recent_states.pop(0)

                cur_p = env.num_placed()
                if cur_p > last_placed:
                    last_placed = cur_p
                    steps_since_progress = 0
                else:
                    steps_since_progress += 1

                if done and ((not want_perturb) or perturb_done):
                    break

                if len(recent_states) == 20:
                    span = float(np.max(np.ptp(np.stack(recent_states, axis=0)[:, :5], axis=0)))
                    if span < 2.2:
                        need_rescue = True
                        break
                if steps_since_progress >= 72 or trunc:
                    need_rescue = True
                    break

            if need_rescue or (env.is_success() and ((not want_perturb) or perturb_done)):
                break

        if not need_rescue and env.is_success():
            policy_wins += 1
            continue

        # === 零侧踢纯净自救：(1) 原地张开夹爪 -> (2) 笛卡尔空间纯垂直上升到 z=7.2cm -> (3) 闭环精确拼完 ===
        env.step_count = 0
        cur_q = env.joint_state_deg().copy()
        res_f, res_w, res_s, res_a = [], [], [], []

        def rec_step(cmd_deg: np.ndarray) -> bool:
            o = env.get_obs()
            res_f.append(o["front"])
            res_w.append(o["wrist"])
            res_s.append(o["state"])
            res_a.append(cmd_deg.astype(np.float32).copy())
            _, _, tr = env.step(cmd_deg, render_obs=False)
            return not tr

        # Step A: 5 轴纹丝不动，仅原地张开夹爪，绝不侧向踢飞旁边的字母！
        q_open_inplace = cur_q.copy()
        q_open_inplace[5] = expert.open_grip
        expert._move_smooth(q_open_inplace, 8.0, rec_step, min_steps=4, max_steps=5)

        # Step B: 读取当前夹持点 XY 坐标，通过 IK 纯垂直抬升到安全悬停高度 z_hover=7.2cm
        s_pos = env.data.site_xpos[env.gripper_site_id].copy()
        s_mat = env.data.site_xmat[env.gripper_site_id].reshape(3, 3).copy()
        pinch_now = s_pos + s_mat @ PINCH_LOCAL_OFFSET
        z_axis = s_mat[:, 2]
        cur_stroke_yaw = math.atan2(-z_axis[0], z_axis[1])
        q_vert_up = np.append(
            expert.solve_ik_deg([pinch_now[0], pinch_now[1], expert.z_hover], cur_stroke_yaw, q_open_inplace),
            expert.open_grip,
        )
        expert._move_smooth(q_vert_up, 6.5, rec_step, min_steps=6, max_steps=12)

        # Step C: 闭环状态机完成全部 L Z Y 拼写
        res = expert.execute_episode(perturb_at_placed=None, record_frames_hq=False, collect_obs=True)
        if not res["success"]:
            continue

        ep_f = np.concatenate([np.asarray(res_f, dtype=np.uint8), res["fronts"]], axis=0)
        ep_w = np.concatenate([np.asarray(res_w, dtype=np.uint8), res["wrists"]], axis=0)
        ep_s = np.concatenate([np.asarray(res_s, dtype=np.float32), res["states"]], axis=0)
        ep_a = np.concatenate([np.asarray(res_a, dtype=np.float32), res["actions"]], axis=0)
        n_f = len(ep_s)

        if cursor + n_f > max_frames:
            break

        front_mm[cursor : cursor + n_f] = ep_f
        wrist_mm[cursor : cursor + n_f] = ep_w
        states_list.append(ep_s)
        actions_list.append(ep_a)
        ep_ids_list.append(np.full(n_f, collected, dtype=np.int32))
        cursor += n_f
        collected += 1

        if collected % 25 == 0 or collected == args.target_recoveries:
            front_mm.flush()
            wrist_mm.flush()
            print(
                f"  [Clean-DAgger {collected:3d}/{args.target_recoveries}] attempts={attempts} "
                f"(policy_wins={policy_wins}) | frames={cursor} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    env.close()
    front_mm.flush()
    wrist_mm.flush()
    del front_mm, wrist_mm

    states = np.concatenate(states_list, axis=0).astype(np.float32)
    actions = np.concatenate(actions_list, axis=0).astype(np.float32)
    ep_ids = np.concatenate(ep_ids_list, axis=0).astype(np.int32)
    np.save(out_dir / "states.npy", states)
    np.save(out_dir / "actions.npy", actions)
    np.save(out_dir / "ep_ids.npy", ep_ids)
    np.save(out_dir / "init_pose_mean.npy", INIT_JOINTS_DEG.astype(np.float32))
    meta = {
        "num_episodes": collected,
        "num_frames": cursor,
        "img_h": stats["img_h"],
        "img_w": stats["img_w"],
        "attempts": attempts,
        "policy_self_wins": policy_wins,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Clean-DAgger Done] 采集 {collected} 条纯净垂直自救轨迹 ({cursor} 帧) 保存至 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
