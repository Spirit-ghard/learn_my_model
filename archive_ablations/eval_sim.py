import argparse
import os
import sys
import mujoco
import numpy as np
import torch
import imageio.v2 as imageio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "so101_env"))
from env import SO101Env, DEFAULTS, BOX_INNER_HALF, IN_BOX_MAX_HEIGHT  # noqa: E402
from model import MiniMyModelPolicy  # noqa: E402


def hide_other_cubes(env: SO101Env):
    """移走红/绿/黄三个多余方块，使场景与 lerobot/so101_sim_blue_cube 单蓝块训练集完全对齐"""
    w = env._world
    for idx, pos in [(0, [5.0, 0.0, 0.02]), (1, [5.0, 0.2, 0.02]), (3, [5.0, 0.4, 0.02])]:
        qadr = w._free_qadr(w.cube_bodies[idx])
        w.data.qpos[qadr : qadr + 3] = pos
    mujoco.mj_forward(w.model, w.data)


def is_blue_cube_in_box(env: SO101Env) -> bool:
    world = env._world
    blue_id = world.cube_bodies[2]
    center = world.data.xpos[world.box_body]
    rot = world.data.xmat[world.box_body].reshape(3, 3)
    local = (world.data.xpos[blue_id] - center) @ rot
    return bool(np.all(np.abs(local[:2]) < BOX_INNER_HALF) and (local[2] < IN_BOX_MAX_HEIGHT))


def blue_cube_height(env: SO101Env) -> float:
    return float(env._world.data.xpos[env._world.cube_bodies[2]][2])


@torch.no_grad()
def run_episode(policy, env, stats, device, blue_only=True, exec_steps=8, max_steps=240, seed=0):
    obs, _ = env.reset(seed=seed)
    if blue_only:
        hide_other_cubes(env)
        obs = env._obs(env._world)

    st_mean, st_std = stats["state_mean"], stats["state_std"]
    act_mean, act_std = stats["action_mean"], stats["action_std"]
    prev_st_norm = (obs["agent_pos"] - st_mean) / st_std

    frames = []
    max_z = blue_cube_height(env)
    step_count = 0

    while step_count < max_steps:
        front_np = obs["pixels"]["front"]
        wrist_np = obs["pixels"]["wrist"]
        frames.append(np.concatenate([front_np, wrist_np], axis=1))

        front_t = torch.from_numpy(front_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        wrist_t = torch.from_numpy(wrist_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        cur_st_norm = (obs["agent_pos"] - st_mean) / st_std
        vel = (cur_st_norm - prev_st_norm) * 5.0
        st_vec = np.concatenate([cur_st_norm, vel], axis=0)
        st_t = torch.from_numpy(st_vec).float().unsqueeze(0).to(device)

        pred = policy(front_t, wrist_t, st_t)[0].cpu().numpy() * act_std + act_mean

        for k in range(min(exec_steps, len(pred))):
            prev_st_norm = (obs["agent_pos"] - st_mean) / st_std
            obs, _, _, truncated, _ = env.step(pred[k])
            step_count += 1
            max_z = max(max_z, blue_cube_height(env))
            if step_count % 2 == 0:
                frames.append(np.concatenate([obs["pixels"]["front"], obs["pixels"]["wrist"]], axis=1))
            if is_blue_cube_in_box(env):
                frames.append(np.concatenate([obs["pixels"]["front"], obs["pixels"]["wrist"]], axis=1))
                return True, max_z, step_count, frames
            if truncated or step_count >= max_steps:
                return False, max_z, step_count, frames
    return False, max_z, step_count, frames


def main():
    parser = argparse.ArgumentParser(description="SO-101 MuJoCo 闭环评测")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/mini_my_model.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--exec-steps", type=int, default=8)
    parser.add_argument("--four-cubes", action="store_true")
    parser.add_argument("--gif-path", type=str, default="./outputs/mini_my_model_rollout.gif")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]

    policy = MiniMyModelPolicy(
        d_model=192,
        state_dim=ckpt.get("state_dim", 12),
        chunk_size=ckpt["chunk_size"],
        pretrained=False,
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    blue_only = not args.four_cubes
    randomize = (
        {
            "joints": 1.5,
            "bodies": {
                "box": {"pos": [0.02, 0.01, 0.0]},
                "blue_cube": {"pos": [0.05, 0.10, 0.0], "yaw": 3.1416},
            },
            "cameras": {"front": {"pos": [0.005, 0.005, 0.005]}},
        }
        if blue_only
        else DEFAULTS["randomize"]
    )

    env = SO101Env(
        fps=15,
        episode_length=240,
        observation_height=stats["img_h"],
        observation_width=stats["img_w"],
        initial_joints=stats["init_pose_mean"],
        randomize=randomize,
    )

    wins = 0
    best_frames, best_is_win, best_z = None, False, -1.0
    print(f"[Eval] mini_my_model ({policy.num_params_m():.2f}M) | exec_steps={args.exec_steps} | 测试 {args.episodes} 局")
    for i in range(args.episodes):
        ok, max_z, steps, frames = run_episode(
            policy, env, stats, device,
            blue_only=blue_only, exec_steps=args.exec_steps, seed=100 + i,
        )
        wins += int(ok)
        if ok and not best_is_win:
            best_frames, best_is_win = frames, True
        elif not best_is_win and (best_frames is None or max_z > best_z):
            best_z, best_frames = max_z, frames
        print(f"  Episode {i+1:02d} | {'SUCCESS (入盒!)' if ok else 'incomplete     '} | 蓝块最高Z={max_z:.3f}m | steps={steps}")

    env.close()
    print("\n" + "=" * 64)
    print(f"模型配置     : mini_my_model ({policy.num_params_m():.2f}M)")
    print(f"抓蓝块入盒率 : {100.0 * wins / args.episodes:.1f}% ({wins}/{args.episodes})")
    print("=" * 64)

    os.makedirs(os.path.dirname(args.gif_path) or ".", exist_ok=True)
    big_frames = [np.repeat(np.repeat(f, 2, axis=0), 2, axis=1) for f in best_frames]
    imageio.mimsave(args.gif_path, big_frames, fps=12)
    print(f"[双视角 GIF 已保存] {args.gif_path} (共 {len(big_frames)} 帧)")


if __name__ == "__main__":
    main()
