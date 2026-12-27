import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List
import multiprocessing as mp
import numpy as np
import torch

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def calibrate_suite_tokens(suite_name: str, ckpt_path: str, device: torch.device) -> Dict:
    """采集或复用该套件 192-D 视觉 Token 的 PCA 主成分基底、有效秩以及 192 通道动作梯度敏感度排序"""
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    from lerobot.processor.env_processor import LiberoProcessorStep
    from model_v4_lego import LegoFlowPolicy
    from train_libero_lego import extract_libero_state_hist, format_live_libero_obs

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
    proc = LiberoProcessorStep()

    f_toks, w_toks = [], []
    f_sens = torch.zeros(policy.d_model, device=device)
    w_sens = torch.zeros(policy.d_model, device=device)
    n_samples = 0

    for tid in range(suite.n_tasks):
        env = LiberoEnv(
            task_suite=suite,
            task_id=tid,
            task_suite_name=suite_name,
            obs_type="pixels_agent_pos",
            observation_width=256,
            observation_height=256,
            init_states=False,
        )
        tid_t = torch.tensor([tid], dtype=torch.long, device=device)
        raw_obs, _ = env.reset(seed=7700 + tid)
        f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
        norm_hist = [(s8 - st_m) / st_s]

        for step_idx in range(10):
            ft = torch.from_numpy(f_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            wt = torch.from_numpy(w_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            sh = torch.from_numpy(extract_libero_state_hist(norm_hist)).unsqueeze(0).to(device)

            with torch.no_grad():
                tf0 = policy.front_encoder((ft - policy.im_mean) / policy.im_std).float()
                tw0 = policy.wrist_encoder((wt - policy.im_mean) / policy.im_std).float()
                f_toks.append(tf0.reshape(-1, tf0.shape[-1]).cpu())
                w_toks.append(tw0.reshape(-1, tw0.shape[-1]).cpu())

            # 计算动作速度场对 192 个视觉通道的一阶雅可比影响力
            tf = tf0.detach().clone().requires_grad_(True)
            tw = tw0.detach().clone().requires_grad_(True)
            tok_s = policy.state_proj(sh) + policy.state_pos
            tok_t = policy.task_emb(tid_t).unsqueeze(1)
            mem = policy.mem_norm(torch.cat([tok_t, tok_s, tf, tw], dim=1))
            x_probe = torch.zeros(1, policy.chunk_size, policy.action_dim, device=device)
            t_probe = torch.tensor([500.0], device=device)
            vel_out = policy.predict_velocity(x_probe, t_probe, mem)
            policy.zero_grad(set_to_none=True)
            vel_out.abs().mean().backward()
            f_sens += tf.grad.detach().abs().mean(dim=(0, 1))
            w_sens += tw.grad.detach().abs().mean(dim=(0, 1))
            n_samples += 1

            with torch.no_grad():
                pred = (
                    policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25, task_ids=tid_t)[0]
                    .float()
                    .cpu()
                    .numpy()
                    * ac_s
                    + ac_m
                )
            for k in range(4):
                raw_obs, _, terminated, _, _ = env.step(np.clip(pred[k], -1.0, 1.0))
                if terminated:
                    break
                f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
                norm_hist.append((s8 - st_m) / st_s)
            if terminated:
                break
        env.close()

    def build_pca(mat: torch.Tensor) -> Dict:
        mu = mat.mean(dim=0)
        xc = mat - mu
        cov = (xc.T @ xc) / max(xc.shape[0] - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp(min=1e-12)
        eigvecs = eigvecs[:, order]
        p = eigvals / eigvals.sum()
        eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())
        var32 = float((eigvals[:32].sum() / eigvals.sum()).item())
        return {
            "mean": mu.numpy().astype(np.float32),
            "basis": eigvecs.numpy().astype(np.float32),
            "effective_rank": eff_rank,
            "explained_var_32": var32,
        }

    pca_pack = ckpt.get("pca_pack")
    live_f = build_pca(torch.cat(f_toks, dim=0))
    live_w = build_pca(torch.cat(w_toks, dim=0))
    if pca_pack is None:
        pca_pack = {"front": live_f, "wrist": live_w}

    f_rank = torch.argsort(f_sens / max(n_samples, 1), descending=True).cpu().numpy().tolist()
    w_rank = torch.argsort(w_sens / max(n_samples, 1), descending=True).cpu().numpy().tolist()
    return {
        "pca_pack": pca_pack,
        "f_mean": live_f["mean"],
        "w_mean": live_w["mean"],
        "f_channel_rank": f_rank,
        "w_channel_rank": w_rank,
    }


def _worker_pca_eval(
    worker_id: int,
    suite_name: str,
    ckpt_path: str,
    calib: Dict,
    mode: str,
    task_ids: List[int],
    trials_per_task: int,
    q: mp.Queue,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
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

    # 注册零重训闭环特征干预 Hook (对标 Roll-JEPA 32 PCs & Top/Bottom 10% Channel Ablation)
    if mode == "pca32":
        f_mu = torch.from_numpy(calib["pca_pack"]["front"]["mean"]).to(device)
        f_u32 = torch.from_numpy(calib["pca_pack"]["front"]["basis"][:, :32]).to(device)
        w_mu = torch.from_numpy(calib["pca_pack"]["wrist"]["mean"]).to(device)
        w_u32 = torch.from_numpy(calib["pca_pack"]["wrist"]["basis"][:, :32]).to(device)

        def hook_f(_m, _inp, out):
            dt = out.dtype
            z = out.float() - f_mu
            return ((z @ f_u32) @ f_u32.T + f_mu).to(dt)

        def hook_w(_m, _inp, out):
            dt = out.dtype
            z = out.float() - w_mu
            return ((z @ w_u32) @ w_u32.T + w_mu).to(dt)

        policy.front_encoder.register_forward_hook(hook_f)
        policy.wrist_encoder.register_forward_hook(hook_w)

    elif mode in ("mask_top19", "mask_bot19"):
        k = 19  # 19 / 192 = 9.9% (~10% channels, 精确对标 Roll-JEPA 38 / 384 = 9.9%)
        f_idx = calib["f_channel_rank"][:k] if mode == "mask_top19" else calib["f_channel_rank"][-k:]
        w_idx = calib["w_channel_rank"][:k] if mode == "mask_top19" else calib["w_channel_rank"][-k:]
        f_mu = torch.from_numpy(calib["f_mean"]).to(device)
        w_mu = torch.from_numpy(calib["w_mean"]).to(device)

        def hook_f_ch(_m, _inp, out):
            out = out.clone()
            out[:, :, f_idx] = f_mu[f_idx].to(out.dtype)
            return out

        def hook_w_ch(_m, _inp, out):
            out = out.clone()
            out[:, :, w_idx] = w_mu[w_idx].to(out.dtype)
            return out

        policy.front_encoder.register_forward_hook(hook_f_ch)
        policy.wrist_encoder.register_forward_hook(hook_w_ch)

    suite = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = TASK_SUITE_MAX_STEPS[suite_name]
    proc = LiberoProcessorStep()

    wins, total = 0, 0
    for tid in task_ids:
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
        for ep in range(trials_per_task):
            seed = 5000 + tid * 31 + ep
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            env.init_state_id = ep
            raw_obs, _ = env.reset(seed=seed)
            f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
            norm_hist = [(s8 - st_m) / st_s]

            step, ok = 0, False
            while step < max_steps:
                ft = torch.from_numpy(f_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                wt = torch.from_numpy(w_u8.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                sh = torch.from_numpy(extract_libero_state_hist(norm_hist)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = (
                        policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25, task_ids=tid_t)[0]
                        .float()
                        .cpu()
                        .numpy()
                        * ac_s
                        + ac_m
                    )
                pred = np.clip(pred, -1.0, 1.0)
                for k_step in range(5):
                    raw_obs, _, terminated, _, info = env.step(pred[k_step])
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
            total += 1
        env.close()
    q.put((wins, total))


def main():
    parser = argparse.ArgumentParser(description="Roll-JEPA 同款闭环表征压缩实验: 40 Tasks x 3 Trials = 120 Trials (Full vs 32 PCs vs Top/Bottom 19 Channels)")
    parser.add_argument("--trials-per-task", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="./outputs/super_eval_pca_120trials.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if Path("./outputs/.stop_after_stage5").exists() and not args.force:
        print("[Stage 6 Skipped] 已按用户指令在完成第 5 阶段 (LIBERO-Long 500 局评测) 后自动停机，跳过 Stage 6。", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibs = {}
    eff_ranks_f, eff_ranks_w, var32_list = [], [], []

    print("[PCA-Diagnostic] 正在标定 4 大 LIBERO 套件 (40 任务) 的 192-D 视觉主成分与通道动作雅可比影响力...", flush=True)
    for sname in SUITES:
        ckpt_p = f"./checkpoints/{sname}_lego_12m_best.pt"
        cal = calibrate_suite_tokens(sname, ckpt_p, device)
        calibs[sname] = cal
        erf = cal["pca_pack"]["front"]["effective_rank"]
        erw = cal["pca_pack"]["wrist"]["effective_rank"]
        v32 = 0.5 * (cal["pca_pack"]["front"]["explained_var_32"] + cal["pca_pack"]["wrist"]["explained_var_32"])
        eff_ranks_f.append(erf)
        eff_ranks_w.append(erw)
        var32_list.append(v32)
        print(f"  [{sname}] Effective Rank: Front={erf:.2f}, Wrist={erw:.2f} | Top-32/192 Explained Var={v32*100:.1f}%", flush=True)

    modes = ["full", "pca32", "mask_top19", "mask_bot19"]
    mode_totals = {m: {"wins": 0, "trials": 0, "by_suite": {}} for m in modes}

    ctx = mp.get_context("spawn")
    all_tids = list(range(10))
    buckets = [all_tids[i :: args.workers] for i in range(args.workers)]

    for m in modes:
        t_m0 = time.time()
        for sname in SUITES:
            ckpt_p = f"./checkpoints/{sname}_lego_12m_best.pt"
            q = ctx.Queue()
            procs = []
            for wid, t_list in enumerate(buckets):
                if not t_list:
                    continue
                p = ctx.Process(
                    target=_worker_pca_eval,
                    args=(wid, sname, ckpt_p, calibs[sname], m, t_list, args.trials_per_task, q),
                )
                p.start()
                procs.append(p)
            sw, st = 0, 0
            for _ in procs:
                w_i, t_i = q.get()
                sw += w_i
                st += t_i
            for p in procs:
                p.join()
            mode_totals[m]["wins"] += sw
            mode_totals[m]["trials"] += st
            mode_totals[m]["by_suite"][sname] = {"wins": sw, "trials": st, "sr": round(100.0 * sw / max(st, 1), 2)}
        mw = mode_totals[m]["wins"]
        mt = mode_totals[m]["trials"]
        mode_totals[m]["sr"] = round(100.0 * mw / max(mt, 1), 2)
        print(f"[PCA-Diagnostic | {m:10s}] {mw:3d} / {mt} ({mode_totals[m]['sr']:.2f}%) | {time.time()-t_m0:.1f}s", flush=True)

    out = {
        "token_dim": 192,
        "kept_pcs": 32,
        "kept_pc_ratio_pct": round(32 * 100.0 / 192, 2),
        "masked_channels": 19,
        "mean_effective_rank_front": round(float(np.mean(eff_ranks_f)), 2),
        "mean_effective_rank_wrist": round(float(np.mean(eff_ranks_w)), 2),
        "mean_explained_var_32_pct": round(float(np.mean(var32_list) * 100.0), 2),
        "results": mode_totals,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[Saved PCA Diagnostic] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
