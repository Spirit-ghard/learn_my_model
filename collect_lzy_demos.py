import argparse
import json
import time
from pathlib import Path
import numpy as np

from lzy_env import INIT_JOINTS_DEG, SO101LZYEnv
from lzy_expert import LZYIKExpert


def main():
    parser = argparse.ArgumentParser(description="全自动采集 SO101-SpellLZY v2 零遮挡单峰专家数据集 (mmap .npy 格式)")
    parser.add_argument("--num-episodes", type=int, default=400)
    parser.add_argument("--seed-start", type=int, default=2000)
    parser.add_argument("--obs-h", type=int, default=144)
    parser.add_argument("--obs-w", type=int, default=192)
    parser.add_argument("--out-dir", type=str, default="./data/lzy_v2_400ep_144x192")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    env = SO101LZYEnv(fps=15, obs_h=args.obs_h, obs_w=args.obs_w, max_steps=420)
    expert = LZYIKExpert(env)

    # 先预估最大帧数并直接写入磁盘 mmap 数组，训练与采集均几乎不占 RAM！
    max_total_frames = args.num_episodes * 280
    front_mm = np.lib.format.open_memmap(
        out_dir / "front.npy", mode="w+", dtype=np.uint8, shape=(max_total_frames, args.obs_h, args.obs_w, 3)
    )
    wrist_mm = np.lib.format.open_memmap(
        out_dir / "wrist.npy", mode="w+", dtype=np.uint8, shape=(max_total_frames, args.obs_h, args.obs_w, 3)
    )
    states_list, actions_list, ep_ids_list = [], [], []

    collected = 0
    attempts = 0
    normal_cnt = 0
    recovery_cnt = 0
    cursor = 0

    print(
        f"[Collect-v2] 目标采集 {args.num_episodes} 条 100% 成功单峰无遮挡轨迹 "
        f"(60% 随机散落 + 40% 中途移走自恢复, {args.obs_h}x{args.obs_w})...",
        flush=True,
    )

    while collected < args.num_episodes:
        seed = args.seed_start + attempts
        attempts += 1

        mod = collected % 5
        if mod in (0, 1, 2):
            perturb = None
        elif mod == 3:
            perturb = 1 if (collected % 10 == 3) else 2
        else:
            perturb = 3

        env.reset(seed=seed, joint_noise_deg=1.5)
        res = expert.execute_episode(
            perturb_at_placed=perturb,
            record_frames_hq=False,
            collect_obs=True,
        )
        if not res["success"]:
            continue

        n_frames = len(res["states"])
        if cursor + n_frames > max_total_frames:
            raise RuntimeError("Exceeded preallocated max_total_frames")

        front_mm[cursor : cursor + n_frames] = res["fronts"]
        wrist_mm[cursor : cursor + n_frames] = res["wrists"]
        states_list.append(res["states"])
        actions_list.append(res["actions"])
        ep_ids_list.append(np.full(n_frames, collected, dtype=np.int32))
        cursor += n_frames

        if perturb is None:
            normal_cnt += 1
        else:
            recovery_cnt += 1
        collected += 1

        if collected % 40 == 0 or collected == args.num_episodes:
            front_mm.flush()
            wrist_mm.flush()
            print(
                f"  [{collected:3d}/{args.num_episodes}] attempts={attempts} | "
                f"normal={normal_cnt} recovery={recovery_cnt} | total_frames={cursor} | "
                f"elapsed={time.time() - t0:.1f}s",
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
        "max_allocated": max_total_frames,
        "img_h": args.obs_h,
        "img_w": args.obs_w,
        "normal_cnt": normal_cnt,
        "recovery_cnt": recovery_cnt,
        "w_roll_min": float(actions[:, 4].min()),
        "w_roll_max": float(actions[:, 4].max()),
        "w_roll_neg_pct": float((actions[:, 4] < 0).mean() * 100.0),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[Done] 采集完成！共 {collected} 条 ({attempts} 次尝试, 成功率 {100.0*collected/attempts:.1f}%), "
        f"总帧数 {cursor}, w_roll=[{meta['w_roll_min']:.1f}°, {meta['w_roll_max']:.1f}°] "
        f"(负值 {meta['w_roll_neg_pct']:.1f}%), 已保存至 {out_dir}"
    )


if __name__ == "__main__":
    main()
