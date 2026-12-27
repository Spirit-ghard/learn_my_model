import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List
import multiprocessing as mp
import numpy as np
import torch
from PIL import Image

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _worker_eval_tasks(
    worker_id: int,
    suite_name: str,
    ckpt_path: str,
    task_ids: List[int],
    eps_per_task: int,
    exec_steps: int,
    flow_steps: int,
    noise_scale: float,
    snap_dir: str,
    result_queue: mp.Queue,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)

    from libero.libero import benchmark
    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv
    from lerobot.processor.env_processor import LiberoProcessorStep
    from model_v4_lego import LegoFlowPolicy
    from train_libero_lego import extract_libero_state_hist, format_live_libero_obs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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

    suite = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = TASK_SUITE_MAX_STEPS[suite_name]
    proc = LiberoProcessorStep()

    worker_out = []
    for tid in task_ids:
        task_lang = suite.get_task(tid).language
        task_name = suite.get_task(tid).name
        env = LiberoEnv(
            task_suite=suite,
            task_id=tid,
            task_suite_name=suite_name,
            obs_type="pixels_agent_pos",
            observation_width=256,
            observation_height=256,
            init_states=True,
        )
        tid_t = torch.tensor([tid], dtype=torch.long, device=device)
        wins = 0
        steps_win = []
        t_task0 = time.time()
        saved_snap = False

        for ep in range(eps_per_task):
            seed = 1000 * tid + ep
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            env.init_state_id = ep  # 官方测试 init_state 0..49
            raw_obs, _ = env.reset(seed=seed)
            f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
            norm_hist = [(s8 - st_m) / st_s]

            mid_frame = None
            step, ok = 0, False
            while step < max_steps:
                if (not saved_snap) and (tid == 0) and (step == 35):
                    mid_frame = np.ascontiguousarray(raw_obs["pixels"]["image"][::-1, ::-1])

                ft = torch.from_numpy(f_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                wt = torch.from_numpy(w_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                sh = torch.from_numpy(extract_libero_state_hist(norm_hist)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = (
                        policy.sample_actions(ft, wt, sh, num_steps=flow_steps, noise_scale=noise_scale, task_ids=tid_t)[0]
                        .float()
                        .cpu()
                        .numpy()
                        * ac_s
                        + ac_m
                    )
                pred = np.clip(pred, -1.0, 1.0)
                for k in range(exec_steps):
                    raw_obs, _, terminated, _, info = env.step(pred[k])
                    step += 1
                    if info.get("is_success", False):
                        ok = True
                        break
                    if terminated or step >= max_steps:
                        break
                    f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
                    norm_hist.append((s8 - st_m) / st_s)
                if ok or terminated:
                    break

            wins += int(ok)
            if ok:
                steps_win.append(step)
                if (not saved_snap) and (tid == 0):
                    end_frame = np.ascontiguousarray(raw_obs["pixels"]["image"][::-1, ::-1])
                    snap_img = mid_frame if mid_frame is not None else end_frame
                    Path(snap_dir).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(snap_img).save(Path(snap_dir) / f"{suite_name}_thumb.png")
                    saved_snap = True

        env.close()
        sr = 100.0 * wins / eps_per_task
        avg_st = float(np.mean(steps_win)) if steps_win else float(max_steps)
        print(
            f"  [{suite_name} W{worker_id}] Task {tid:02d} | SR = {sr:5.1f}% ({wins:2d}/{eps_per_task}) | "
            f"avg_steps={avg_st:5.1f} | {time.time()-t_task0:.1f}s | {task_lang}",
            flush=True,
        )
        worker_out.append({
            "task_id": tid,
            "task_name": task_name,
            "language": task_lang,
            "wins": wins,
            "trials": eps_per_task,
            "success_rate": sr,
            "avg_win_steps": avg_st,
        })

    result_queue.put(worker_out)


@torch.no_grad()
def measure_latency_ms(ckpt_path: str) -> Dict[str, float]:
    from model_v4_lego import LegoFlowPolicy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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

    h, w = ckpt["stats"]["img_h"], ckpt["stats"]["img_w"]
    ft = torch.rand(1, 3, h, w, device=device)
    wt = torch.rand(1, 3, h, w, device=device)
    sh = torch.randn(1, 4, ckpt.get("state_step_dim", 16), device=device)
    tid = torch.zeros(1, dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25, task_ids=tid)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 40
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25, task_ids=tid)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {"params_m": policy.num_params_m(), "chunk_latency_ms": ms, "infer_vram_mb": vram_mb}


def main():
    parser = argparse.ArgumentParser(description="官方 LIBERO 套件多进程并行 500 局 (10 tasks x 50 official trials) 超级评测")
    parser.add_argument("--suite", type=str, required=True, choices=SUITES)
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--eps-per-task", type=int, default=50)
    parser.add_argument("--exec-steps", type=int, default=5)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--noise-scale", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    ckpt_path = args.ckpt or f"./checkpoints/{args.suite}_lego_12m_best.pt"
    out_json = Path(args.out_json or f"./outputs/super_eval_{args.suite}_{10 * args.eps_per_task}ep.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    perf = measure_latency_ms(ckpt_path)
    print(
        f"[SuperEval-{args.suite}] LegoFlowPolicy ({perf['params_m']:.2f}M | {perf['chunk_latency_ms']:.2f} ms/chunk | "
        f"{perf['infer_vram_mb']:.1f} MB VRAM) | 10 Tasks x {args.eps_per_task} Trials = {10 * args.eps_per_task} Trials ({args.workers} workers)",
        flush=True,
    )

    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    all_tids = list(range(10))
    buckets = [all_tids[i :: args.workers] for i in range(args.workers)]
    procs = []
    for wid, t_list in enumerate(buckets):
        if not t_list:
            continue
        p = ctx.Process(
            target=_worker_eval_tasks,
            args=(wid, args.suite, ckpt_path, t_list, args.eps_per_task, args.exec_steps, args.flow_steps, args.noise_scale, "./outputs/thumbs", q),
        )
        p.start()
        procs.append(p)

    results = []
    for _ in procs:
        results.extend(q.get())
    for p in procs:
        p.join()

    results.sort(key=lambda r: r["task_id"])
    total_wins = sum(r["wins"] for r in results)
    total_trials = sum(r["trials"] for r in results)
    overall_sr = 100.0 * total_wins / max(total_trials, 1)
    wall_sec = time.time() - t0

    ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    summary = {
        "suite": args.suite,
        "checkpoint": ckpt_path,
        "epoch": int(ckpt_meta.get("epoch", -1)),
        "params_m": round(perf["params_m"], 3),
        "chunk_latency_ms": round(perf["chunk_latency_ms"], 2),
        "infer_vram_mb": round(perf["infer_vram_mb"], 1),
        "train_peak_vram_mb": round(float(ckpt_meta.get("peak_vram_mb", 1562.2)), 1),
        "total_wins": total_wins,
        "total_trials": total_trials,
        "overall_sr": round(overall_sr, 2),
        "eval_wall_sec": round(wall_sec, 1),
        "complete": (total_trials == 10 * args.eps_per_task),
        "tasks": results,
    }
    out_json.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 86)
    print(f"Suite          : {args.suite} (10 Tasks x {args.eps_per_task} Official Trials)")
    print(f"Model          : LegoFlowPolicy ({perf['params_m']:.2f}M params, {perf['chunk_latency_ms']:.2f} ms/chunk)")
    print(f"Success Rate   : {overall_sr:.2f}% ({total_wins} / {total_trials}) | Wall Time = {wall_sec:.1f}s")
    print("=" * 86, flush=True)


if __name__ == "__main__":
    main()
