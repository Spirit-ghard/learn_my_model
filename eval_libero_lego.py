import argparse
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from libero.libero import benchmark
from PIL import Image, ImageDraw

from lerobot.envs.libero import LiberoEnv
from lerobot.processor.env_processor import LiberoProcessorStep
from model_v4_lego import LegoFlowPolicy
from train_libero_lego import extract_libero_state_hist, format_live_libero_obs


def add_banner(frame: np.ndarray, text: str, color=(240, 244, 250), bg=(18, 22, 28)) -> np.ndarray:
    im = Image.fromarray(frame)
    w, h = im.size
    out = Image.new("RGB", (w, h + 28), bg)
    out.paste(im, (0, 28))
    ImageDraw.Draw(out).text((8, 7), text[:88], fill=color)
    return np.asarray(out)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="官方 LIBERO-Spatial (10 任务 x N 局) 闭环打榜评测")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/libero_spatial_lego_12m_best.pt")
    parser.add_argument("--eps-per-task", type=int, default=10)
    parser.add_argument("--exec-steps", type=int, default=5)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--noise-scale", type=float, default=0.25)
    parser.add_argument("--gif-path", type=str, default="./outputs/libero_spatial_lego_12m.gif")
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    st_m, st_s = stats["state_mean"], stats["state_std"]
    ac_m, ac_s = stats["action_mean"], stats["action_std"]
    img_h, img_w = stats["img_h"], stats["img_w"]

    policy = LegoFlowPolicy(
        backbone_name=ckpt["backbone_name"],
        d_model=ckpt["d_model"],
        nhead=ckpt["nhead"],
        num_layers=ckpt["num_layers"],
        history_steps=ckpt.get("history_steps", 4),
        state_step_dim=ckpt.get("state_step_dim", 16),
        action_dim=ckpt.get("action_dim", 7),
        chunk_size=ckpt.get("chunk_size", 16),
        num_tasks=ckpt.get("num_tasks", 10),
        pretrained=False,
    ).to(device).eval()
    policy.load_state_dict(ckpt["state_dict"])

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    proc = LiberoProcessorStep()
    max_steps = 280

    print(
        f"[Eval-LIBERO-Spatial] LegoFlowPolicy ({policy.num_params_m():.2f}M) | "
        f"10 Tasks x {args.eps_per_task} Official InitStates = {10 * args.eps_per_task} Episodes",
        flush=True,
    )

    total_wins, total_eps = 0, 0
    task_results = []
    demo_frames = []

    for tid in range(suite.n_tasks):
        task_lang = suite.get_task(tid).language
        env = LiberoEnv(
            task_suite=suite,
            task_id=tid,
            task_suite_name="libero_spatial",
            obs_type="pixels_agent_pos",
            observation_width=256,
            observation_height=256,
        )
        tid_t = torch.tensor([tid], dtype=torch.long, device=device)
        t_wins = 0
        captured_task_clip = False

        for ep in range(args.eps_per_task):
            env.init_state_id = ep  # 官方测试集 init_state 0..9
            raw_obs, _ = env.reset(seed=100 + ep)
            f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
            norm_hist = [(s8 - st_m) / st_s]

            ep_clip = []
            rec = (not captured_task_clip) and (tid in (0, 3, 4, 7))
            step, ok = 0, False

            while step < max_steps:
                if rec and (step % 3 == 0):
                    combo = np.concatenate(
                        [raw_obs["pixels"]["image"][::-1, ::-1], raw_obs["pixels"]["image2"][::-1, ::-1]], axis=1
                    )
                    ep_clip.append(add_banner(combo, f"[Task {tid}] {task_lang}"))

                ft = torch.from_numpy(f_u8).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                wt = torch.from_numpy(w_u8).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                sh = torch.from_numpy(extract_libero_state_hist(norm_hist)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = (
                        policy.sample_actions(ft, wt, sh, num_steps=args.flow_steps, noise_scale=args.noise_scale, task_ids=tid_t)[0]
                        .float()
                        .cpu()
                        .numpy()
                        * ac_s
                        + ac_m
                    )
                pred = np.clip(pred, -1.0, 1.0)
                for k in range(args.exec_steps):
                    raw_obs, _, terminated, _, info = env.step(pred[k])
                    step += 1
                    if rec and (step % 3 == 0):
                        combo = np.concatenate(
                            [raw_obs["pixels"]["image"][::-1, ::-1], raw_obs["pixels"]["image2"][::-1, ::-1]], axis=1
                        )
                        col = (95, 235, 130) if info.get("is_success", False) else (235, 240, 248)
                        lbl = f"[Task {tid} SUCCESS!] {task_lang}" if info.get("is_success", False) else f"[Task {tid}] {task_lang}"
                        ep_clip.append(add_banner(combo, lbl, color=col))
                    if info.get("is_success", False):
                        ok = True
                        break
                    if terminated or step >= max_steps:
                        break
                    f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
                    norm_hist.append((s8 - st_m) / st_s)
                if ok or terminated:
                    break

            t_wins += int(ok)
            total_wins += int(ok)
            total_eps += 1
            if ok and rec and not captured_task_clip:
                demo_frames.extend(ep_clip)
                captured_task_clip = True

        env.close()
        t_sr = 100.0 * t_wins / args.eps_per_task
        task_results.append((tid, task_lang, t_sr, t_wins))
        print(f"  Task {tid:02d} | SR = {t_sr:5.1f}% ({t_wins:2d}/{args.eps_per_task}) | {task_lang}", flush=True)

    overall_sr = 100.0 * total_wins / max(total_eps, 1)
    print("\n" + "=" * 84)
    print(f"Benchmark 套件 : LIBERO-Spatial (10 Multi-Task Suite)")
    print(f"评测模型       : LegoFlowPolicy ({policy.num_params_m():.2f}M 参数, 单一多任务权重)")
    print(f"平均总成功率   : {overall_sr:.1f}% ({total_wins}/{total_eps})")
    print("=" * 84)

    if demo_frames:
        out = Path(args.gif_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, demo_frames, fps=15)
        print(f"[LIBERO-Spatial 多任务双视角 GIF 已保存] {out} (共 {len(demo_frames)} 帧)", flush=True)


if __name__ == "__main__":
    main()
