import argparse
from pathlib import Path
from typing import Optional
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from lzy_env import LETTERS, SO101LZYEnv
from model_v2 import LZYPolicyV2


def add_banner(frame: np.ndarray, text: str, color=(240, 244, 250), bg=(18, 22, 28)) -> np.ndarray:
    im = Image.fromarray(frame)
    w, h = im.size
    out = Image.new("RGB", (w, h + 28), bg)
    out.paste(im, (0, 28))
    draw = ImageDraw.Draw(out)
    draw.text((10, 7), text, fill=color)
    return np.asarray(out)


@torch.no_grad()
def run_episode_v2(
    policy: LZYPolicyV2,
    env: SO101LZYEnv,
    stats: dict,
    device: torch.device,
    seed: int,
    exec_steps: int = 4,
    temporal_agg: bool = False,
    agg_k: float = 0.08,
    max_steps: int = 420,
    perturb_at_placed: Optional[int] = None,
    record_hq: bool = False,
):
    obs = env.reset(seed=seed, joint_noise_deg=1.5)
    st_mean, st_std = stats["state_mean"], stats["state_std"]
    act_mean, act_std = stats["action_mean"], stats["action_std"]
    prev_st_norm = (obs["state"] - st_mean) / st_std

    chunk_size = policy.chunk_size
    all_time_actions = np.zeros((max_steps, max_steps + chunk_size, 6), dtype=np.float32)

    frames = []
    step_count = 0
    perturbed_done = False
    perturbed_info = ""
    banner_timer = 0
    recovered_after_perturb = False

    def snap():
        if not record_hq:
            return
        f1 = env.render_hq_cam("overview")
        f2 = env.render_hq_cam("side_studio")
        combo = np.concatenate([f1, f2], axis=1)
        placed_n = env.num_placed()
        if banner_timer > 0:
            lbl = f"Step {step_count:3d} | [PERTURBED!] {perturbed_info} -> Live Tracking..."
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
            # 扰动瞬间清空历史时间集成缓存，让策略立即响应新位置而不受旧轨迹拖尾影响！
            all_time_actions[:] = 0.0
            perturbed_info = f"Moved {target_p[-1]} to ({nx*100:.1f}cm, {ny*100:.1f}cm, {nyaw:+.0f} deg)"
            banner_timer = 24
            snap()

        front_t = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        wrist_t = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        cur_st_norm = (obs["state"] - st_mean) / st_std
        vel = (cur_st_norm - prev_st_norm) * 5.0
        st_t = torch.from_numpy(np.concatenate([cur_st_norm, vel], axis=0)).float().unsqueeze(0).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred = policy(front_t, wrist_t, st_t)[0].float().cpu().numpy() * act_std + act_mean

        if temporal_agg:
            all_time_actions[step_count, step_count : step_count + chunk_size] = pred
            actions_for_curr = all_time_actions[: step_count + 1, step_count]
            populated = np.any(actions_for_curr != 0, axis=1)
            valid = actions_for_curr[populated]
            weights = np.exp(-agg_k * np.arange(len(valid))[::-1])
            weights /= weights.sum()
            cmd = (valid * weights[:, None]).sum(axis=0)
            steps_to_run = [cmd]
        else:
            steps_to_run = [pred[k] for k in range(min(exec_steps, len(pred)))]

        for cmd in steps_to_run:
            prev_st_norm = (obs["state"] - st_mean) / st_std
            obs, _, truncated = env.step(cmd, render_obs=True)
            step_count += 1
            if banner_timer > 0:
                banner_timer -= 1
            if step_count % 2 == 0:
                snap()

            if env.is_success():
                if perturb_at_placed is None:
                    snap()
                    return True, env.num_placed(), step_count, perturbed_done, False, frames
                elif perturbed_done:
                    recovered_after_perturb = True
                    snap()
                    return True, env.num_placed(), step_count, perturbed_done, True, frames
                else:
                    break

            if truncated or step_count >= max_steps:
                snap()
                return False, env.num_placed(), step_count, perturbed_done, recovered_after_perturb, frames

    return False, env.num_placed(), step_count, perturbed_done, recovered_after_perturb, frames


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY v2 闭环评测（支持 Temporal Ensembling）")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/lzy_v2_best.pt")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--temporal-agg", action="store_true")
    parser.add_argument("--perturb-at", type=int, default=0)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--gif-path", type=str, default="./outputs/lzy_v2_rollout.gif")
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]

    policy = LZYPolicyV2(
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=4,
        dim_feedforward=768,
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
    infer_tag = "TemporalAgg" if args.temporal_agg else f"exec_steps={args.exec_steps}"
    print(f"[Eval-LZY-v2] {mode_name} | {infer_tag} | {policy.num_params_m():.2f}M | {args.episodes} 局 (seed={args.seed_start}..)")

    for i in range(args.episodes):
        rec = (i < 5) or (best_score < 10)
        ok, n_placed, steps, trig, recov, frames = run_episode_v2(
            policy, env, stats, device,
            seed=args.seed_start + i,
            exec_steps=args.exec_steps,
            temporal_agg=args.temporal_agg,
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
            f"  Ep {i+1:02d} (seed={args.seed_start+i}) | {'SUCCESS (L Z Y!)' if ok else 'incomplete      '} | "
            f"placed={n_placed}/3 | steps={steps:3d}{extra}",
            flush=True,
        )

    env.close()
    print("\n" + "=" * 72)
    print(f"评测模式     : {mode_name} ({infer_tag})")
    print(f"完整拼成率   : {100.0 * wins / args.episodes:.1f}% ({wins}/{args.episodes})")
    print(f"字母完成分布 : 3/3={placed_hist[3]}, 2/3={placed_hist[2]}, 1/3={placed_hist[1]}, 0/3={placed_hist[0]}")
    if perturb:
        rate = (100.0 * recovered_cnt / triggered_cnt) if triggered_cnt > 0 else 0.0
        print(f"扰动恢复率   : {rate:.1f}% ({recovered_cnt}/{triggered_cnt} 触发局成功追回重拼)")
    print("=" * 72)

    if best_frames:
        out = Path(args.gif_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, best_frames, fps=12)
        print(f"[双视角高清 Demo GIF 已保存] {out} (共 {len(best_frames)} 帧)")


if __name__ == "__main__":
    main()
