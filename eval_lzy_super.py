import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional
import multiprocessing as mp
import numpy as np
import torch


def _worker_lzy(
    worker_id: int,
    ckpt_path: str,
    seeds: List[int],
    perturb_at: Optional[int],
    exec_steps: int,
    flow_steps: int,
    noise_scale: float,
    q: mp.Queue,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)

    from eval_lzy_v4_lego import run_lego_episode
    from lzy_env import SO101LZYEnv
    from model_v4_lego import LegoFlowPolicy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    stats = ckpt["stats"]

    policy = LegoFlowPolicy(
        backbone_name=ckpt["backbone_name"],
        d_model=ckpt["d_model"],
        nhead=ckpt["nhead"],
        num_layers=ckpt["num_layers"],
        history_steps=ckpt.get("history_steps", 4),
        state_step_dim=ckpt.get("state_step_dim", 12),
        action_dim=ckpt.get("action_dim", 6),
        chunk_size=ckpt.get("chunk_size", 16),
        pretrained=False,
    ).to(device).eval()
    policy.load_state_dict(ckpt["state_dict"])

    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], render_h=360, render_w=480, max_steps=420)
    out = []
    for sd in seeds:
        torch.manual_seed(sd)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(sd)
        ok, n_placed, steps, trig, recov, _ = run_lego_episode(
            policy,
            env,
            stats,
            device,
            seed=sd,
            exec_steps=exec_steps,
            flow_steps=flow_steps,
            noise_scale=noise_scale,
            max_steps=420,
            perturb_at_placed=perturb_at,
            record_hq=False,
        )
        out.append({"seed": sd, "ok": bool(ok), "placed": int(n_placed), "steps": int(steps), "trig": bool(trig), "recov": bool(recov)})
    env.close()
    q.put(out)


def run_regime(ckpt_path: str, mode_name: str, perturb_at: Optional[int], episodes: int, seed_start: int, workers: int):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    all_seeds = [seed_start + i for i in range(episodes)]
    buckets = [all_seeds[i::workers] for i in range(workers)]
    t0 = time.time()
    procs = []
    for wid, s_list in enumerate(buckets):
        if not s_list:
            continue
        p = ctx.Process(target=_worker_lzy, args=(wid, ckpt_path, s_list, perturb_at, 4, 10, 0.25, q))
        p.start()
        procs.append(p)
    rows = []
    for _ in procs:
        rows.extend(q.get())
    for p in procs:
        p.join()
    rows.sort(key=lambda r: r["seed"])
    wins = sum(int(r["ok"]) for r in rows)
    trig = sum(int(r["trig"]) for r in rows)
    recov = sum(int(r["recov"]) for r in rows)
    sr = 100.0 * wins / len(rows)
    rec_sr = (100.0 * recov / trig) if trig > 0 else sr
    avg_steps = float(np.mean([r["steps"] for r in rows if r["ok"]])) if wins > 0 else 420.0
    print(
        f"  [SO101-SpellLZY | {mode_name:24s}] SR = {sr:6.2f}% ({wins:3d}/{len(rows)}) | "
        f"Recovery = {rec_sr:6.2f}% ({recov}/{trig if trig else len(rows)}) | avg_steps={avg_steps:.1f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "mode": mode_name,
        "perturb_at": perturb_at,
        "wins": wins,
        "trials": len(rows),
        "success_rate": round(sr, 2),
        "triggered": trig,
        "recovered": recov,
        "recovery_rate": round(rec_sr, 2),
        "avg_win_steps": round(avg_steps, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY 300 局 (100 Random + 100 Mid-Perturb + 100 Post-Perturb) 超级评测")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/lzy_v4_lego_12m_best.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="./outputs/super_eval_so101_lzy_300ep.json")
    args = parser.parse_args()

    print(f"[SuperEval-SO101-SpellLZY] LegoFlowPolicy (12.17M) | 3 Regimes x {args.episodes} Trials = {3 * args.episodes} Trials", flush=True)
    r_rand = run_regime(args.ckpt, "Random Placement", None, args.episodes, args.seed_start, args.workers)
    r_mid = run_regime(args.ckpt, "Mid-Task Perturb (at=2)", 2, args.episodes, args.seed_start, args.workers)
    r_post = run_regime(args.ckpt, "Post-Done Perturb (at=3)", 3, args.episodes, args.seed_start, args.workers)

    tot_w = r_rand["wins"] + r_mid["wins"] + r_post["wins"]
    tot_n = r_rand["trials"] + r_mid["trials"] + r_post["trials"]
    summary = {
        "benchmark": "SO101-SpellLZY",
        "checkpoint": args.ckpt,
        "params_m": 12.17,
        "total_wins": tot_w,
        "total_trials": tot_n,
        "overall_sr": round(100.0 * tot_w / tot_n, 2),
        "regimes": {
            "random": r_rand,
            "mid_perturb": r_mid,
            "post_perturb": r_post,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {args.out_json} | Overall 300-Trial Success = {summary['overall_sr']:.2f}% ({tot_w}/{tot_n})", flush=True)


if __name__ == "__main__":
    main()
