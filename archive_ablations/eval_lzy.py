import argparse
import os
from pathlib import Path
from typing import Optional
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from lzy_env import LETTERS, SO101LZYEnv
from model import MiniMyModelPolicy


def add_banner(frame: np.ndarray, text: str, color=(240, 244, 250), bg=(18, 22, 28)) -> np.ndarray:
    im = Image.fromarray(frame)
    w, h = im.size
    out = Image.new("RGB", (w, h + 28), bg)
    out.paste(im, (0, 28))
    draw = ImageDraw.Draw(out)
    draw.text((10, 7), text, fill=color)
    return np.asarray(out)


@torch.no_grad()
def run_policy_episode(
    policy: MiniMyModelPolicy,
    env: SO101LZYEnv,
    stats: dict,
    device: torch.device,
    seed: int,
    exec_steps: int = 8,
    max_steps: int = 380,
    perturb_at_placed: Optional[int] = None,
    record_hq: bool = False,
):
    obs = env.reset(seed=seed, joint_noise_deg=1.5)
    st_mean, st_std = stats["state_mean"], stats["state_std"]
    act_mean, act_std = stats["action_mean"], stats["action_std"]
    prev_st_norm = (obs["state"] - st_mean) / st_std

    frames = []
    step_count = 0
    perturbed_done = False
    perturbed_info = ""
    banner_timer = 0
    max_placed = env.num_placed()
    recovered_after_perturb = False

    def snap():
        if not record_hq:
            return
        f1 = env.render_hq_cam("overview")
        f2 = env.render_hq_cam("side_studio")
        combo = np.concatenate([f1, f2], axis=1)
        placed_n = env.num_placed()
        if banner_timer > 0:
            lbl = f"Step {step_count:3d} | [PERTURBATION!] {perturbed_info} -> Tracking & Recovering..."
            col = (255, 195, 70)
        elif env.is_success() and (perturb_at_placed is None or perturbed_done):
            lbl = f"Step {step_count:3d} | SUCCESS! Spelled 'L Z Y' ({placed_n}/3)"
            col = (95, 235, 130)
        else:
            mode = "Live Perturbation Tracking" if perturb_at_placed else "Random Placement -> Spell 'L Z Y'"
            lbl = f"Step {step_count:3d} | {mode} | Placed: {placed_n}/3"
            col = (232, 238, 246)
        frames.append(add_banner(combo, lbl, color=col))

    snap()

    while step_count < max_steps:
        # 触发中途“人为移走字母”扰动测试！
        if (
            perturb_at_placed is not None
            and not perturbed_done
            and env.num_placed() >= perturb_at_placed
            and step_count > 30
        ):
            placed_list = [n for n in LETTERS if env.is_letter_placed(n)]
            target_p = placed_list[0]
            nx, ny, nyaw = env.perturb_letter(target_p)
            obs = env.get_obs()
            perturbed_done = True
            perturbed_info = f"Moved {target_p[-1]} to ({nx*100:.1f}cm, {ny*100:.1f}cm, {nyaw:+.0f} deg)"
            banner_timer = 24
            snap()

        front_t = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        wrist_t = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        cur_st_norm = (obs["state"] - st_mean) / st_std
        vel = (cur_st_norm - prev_st_norm) * 5.0
        st_t = torch.from_numpy(np.concatenate([cur_st_norm, vel], axis=0)).float().unsqueeze(0).to(device)

        pred = policy(front_t, wrist_t, st_t)[0].cpu().numpy() * act_std + act_mean

        for k in range(min(exec_steps, len(pred))):
            prev_st_norm = (obs["state"] - st_mean) / st_std
            obs, _, truncated = env.step(pred[k], render_obs=True)
            step_count += 1
            if banner_timer > 0:
                banner_timer -= 1
            cur_placed = env.num_placed()
            max_placed = max(max_placed, cur_placed)

            if step_count % 2 == 0:
                snap()

            if env.is_success():
                if perturb_at_placed is None:
                    snap()
                    return True, cur_placed, step_count, perturbed_done, False, frames
                elif perturbed_done:
                    recovered_after_perturb = True
                    snap()
                    return True, cur_placed, step_count, perturbed_done, True, frames
                else:
                    # 还没触发扰动（比如 perturb_at_placed=3），跳出 chunk 立即触发扰动！
                    break

            if truncated or step_count >= max_steps:
                snap()
                return False, cur_placed, step_count, perturbed_done, recovered_after_perturb, frames

    return False, env.num_placed(), step_count, perturbed_done, recovered_after_perturb, frames


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY 闭环评测（随机摆放 + 中途移走实时追踪）")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/mini_my_model_lzy.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--exec-steps", type=int, default=8)
    parser.add_argument("--perturb-at", type=int, default=0, help="0=正常随机摆放评测; 2或3=放好k个字母后人为移走测试追踪重摆")
    parser.add_argument("--gif-path", type=str, default="./outputs/policy_lzy_rollout.gif")
    args = parser.parse_args()

    # 开启确定性推理，消除物理接触边缘随机抖动
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

    perturb = args.perturb_at if args.perturb_at > 0 else None
    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], render_h=360, render_w=480, max_steps=420)

    wins = 0
    placed_hist = {0: 0, 1: 0, 2: 0, 3: 0}
    triggered_cnt = 0
    recovered_cnt = 0
    best_frames = None
    best_score = -1

    mode_name = f"PERTURB_RECOVERY(at={perturb})" if perturb else "RANDOM_PLACEMENT"
    print(f"[Eval-LZY] {mode_name} | exec_steps={args.exec_steps} | 测试 {args.episodes} 局 (seed=500..{500+args.episodes-1})")

    for i in range(args.episodes):
        # 前 3 局以及一旦找到完整成功局就保留高清录像
        rec = (i < 6) or (best_score < 10)
        ok, n_placed, steps, trig, recov, frames = run_policy_episode(
            policy, env, stats, device,
            seed=500 + i,
            exec_steps=args.exec_steps,
            max_steps=420,
            perturb_at_placed=perturb,
            record_hq=rec,
        )
        wins += int(ok)
        placed_hist[n_placed] = placed_hist.get(n_placed, 0) + 1
        triggered_cnt += int(trig)
        recovered_cnt += int(recov)

        score = (10 if ok else 0) + n_placed
        if frames and score > best_score:
            best_score = score
            best_frames = frames

        extra = f" | trig={trig} recov={recov}" if perturb else ""
        print(
            f"  Ep {i+1:02d} (seed={500+i}) | {'SUCCESS (L Z Y!)' if ok else 'incomplete      '} | "
            f"placed={n_placed}/3 | steps={steps:3d}{extra}",
            flush=True,
        )

    env.close()
    print("\n" + "=" * 68)
    print(f"评测模式     : {mode_name}")
    print(f"完整拼成率   : {100.0 * wins / args.episodes:.1f}% ({wins}/{args.episodes})")
    print(f"字母完成分布 : 3/3={placed_hist[3]}, 2/3={placed_hist[2]}, 1/3={placed_hist[1]}, 0/3={placed_hist[0]}")
    if perturb:
        rate = (100.0 * recovered_cnt / triggered_cnt) if triggered_cnt > 0 else 0.0
        print(f"扰动恢复率   : {rate:.1f}% ({recovered_cnt}/{triggered_cnt} 触发局成功追回重拼)")
    print("=" * 68)

    if best_frames:
        out = Path(args.gif_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, best_frames, fps=12)
        print(f"[双视角高清 Demo GIF 已保存] {out} (共 {len(best_frames)} 帧)")


if __name__ == "__main__":
    main()
