import argparse
import copy
import os
import time
from typing import Dict
import numpy as np
import torch
from libero.libero import benchmark
from torch.utils.data import DataLoader

from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv
from lerobot.processor.env_processor import LiberoProcessorStep
from model_v4_lego import LegoFlowPolicy
from train_libero_lego import (
    LiberoMmapDataset,
    aug_image,
    extract_libero_state_hist,
    format_live_libero_obs,
    update_ema,
)

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@torch.no_grad()
def compute_visual_pca_pack(policy: LegoFlowPolicy, dataset: LiberoMmapDataset, device: torch.device, sample_n: int = 1536) -> Dict:
    """在删除临时训练缓存前，抽取 1536 帧计算 192-D 视觉 Token 的 PCA 主成分基底与有效秩 (仅 ~300KB)"""
    policy.eval()
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(dataset), size=min(sample_n, len(dataset)), replace=False)
    f_feats, w_feats = [], []
    bs = 64
    for start in range(0, len(idxs), bs):
        batch_idx = idxs[start : start + bs]
        f_list, w_list = [], []
        for i in batch_idx:
            ft, wt, _, _, _ = dataset[int(i)]
            f_list.append(ft)
            w_list.append(wt)
        f_b = torch.stack(f_list, dim=0).to(device).permute(0, 3, 1, 2).float() / 255.0
        w_b = torch.stack(w_list, dim=0).to(device).permute(0, 3, 1, 2).float() / 255.0
        tf = policy.front_encoder((f_b - policy.im_mean) / policy.im_std).float()  # (B, 68, 192)
        tw = policy.wrist_encoder((w_b - policy.im_mean) / policy.im_std).float()
        f_feats.append(tf.reshape(-1, tf.shape[-1]).cpu())
        w_feats.append(tw.reshape(-1, tw.shape[-1]).cpu())

    def fit_pca(mat: torch.Tensor) -> Dict:
        # 抽样最多 24,000 个 token 计算精确协方差奇异值分解
        if mat.shape[0] > 24000:
            mat = mat[torch.randperm(mat.shape[0])[:24000]]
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
            "basis": eigvecs.numpy().astype(np.float32),  # (192, 192), 列向量为主成分
            "eigvals": eigvals.numpy().astype(np.float32),
            "effective_rank": eff_rank,
            "explained_var_32": var32,
        }

    f_pack = fit_pca(torch.cat(f_feats, dim=0))
    w_pack = fit_pca(torch.cat(w_feats, dim=0))
    print(
        f"  [PCA-Pack] Front EffRank={f_pack['effective_rank']:.2f} (Top32 Var={f_pack['explained_var_32']*100:.1f}%) | "
        f"Wrist EffRank={w_pack['effective_rank']:.2f} (Top32 Var={w_pack['explained_var_32']*100:.1f}%)",
        flush=True,
    )
    return {"front": f_pack, "wrist": w_pack}


@torch.no_grad()
def online_eval_suite(
    policy: LegoFlowPolicy,
    suite_name: str,
    stats: Dict,
    device: torch.device,
    eps_per_task: int = 2,
    exec_steps: int = 5,
) -> float:
    """使用程序化随机种子 (init_states=False) 做在线闭环验证，与官方 50 个测试 init_states (0..49) 严格物理隔离！"""
    policy.eval()
    suite = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = TASK_SUITE_MAX_STEPS[suite_name]
    proc = LiberoProcessorStep()
    st_m, st_s = stats["state_mean"], stats["state_std"]
    ac_m, ac_s = stats["action_mean"], stats["action_std"]
    img_h, img_w = stats["img_h"], stats["img_w"]

    wins, total = 0, 0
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
        for ep in range(eps_per_task):
            raw_obs, _ = env.reset(seed=900 + tid * 17 + ep)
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
            total += 1
        env.close()
    return 100.0 * wins / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="通用 LIBERO 10 任务套件 LegoFlowPolicy (12.16M) 训练器")
    parser.add_argument("--suite", type=str, required=True, choices=SUITES)
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--backbone", type=str, default="convnext_pico.d1_in1k")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()

    data_dir = args.data_dir or f"./data/{args.suite}_128x128"
    save_path = args.save_path or f"./checkpoints/{args.suite}_lego_12m_best.pt"

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    dataset = LiberoMmapDataset(data_dir, chunk_size=16)
    stats = dataset.stats()
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    policy = LegoFlowPolicy(
        backbone_name=args.backbone,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        history_steps=4,
        state_step_dim=16,
        action_dim=7,
        chunk_size=16,
        num_tasks=10,
        pretrained=True,
    ).to(device)
    ema_policy = copy.deepcopy(policy).eval()

    print(
        f"[{args.suite}] 设备={device}(bf16={use_bf16}) | 参数量={policy.num_params_m():.2f}M (<15M!) | "
        f"frames={len(dataset)} (128x128, {len(loader)} steps/ep, epochs={args.epochs})",
        flush=True,
    )

    bb_params = [p for n, p in policy.named_parameters() if ".backbone." in n]
    other_params = [p for n, p in policy.named_parameters() if ".backbone." not in n]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.2},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    action_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3], device=device).view(1, 1, 7)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_sr = -1.0
    best_state_dict = None
    best_epoch = 0
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        policy.train()
        sum_loss = 0.0
        for front_u8, wrist_u8, sh, ac, tid in loader:
            ft = aug_image(front_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=4)
            wt = aug_image(wrist_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=4)
            sh = sh.to(device, non_blocking=True)
            sh = sh + torch.randn_like(sh) * 0.015
            ac = ac.to(device, non_blocking=True)
            tid = tid.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = policy.compute_loss(ft, wt, sh, ac, action_weights=action_weights, task_ids=tid)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.996)
            sum_loss += float(loss.detach())

        scheduler.step()
        avg_loss = sum_loss / len(loader)
        print(
            f"[{args.suite}] Epoch {epoch:02d}/{args.epochs} | FlowMSE={avg_loss:.4f} | lr={scheduler.get_last_lr()[1]:.6f} | elapsed={time.time()-t0:.0f}s",
            flush=True,
        )

        if (epoch % args.eval_every == 0) or (epoch == args.epochs):
            sr = online_eval_suite(ema_policy, args.suite, stats, device, eps_per_task=2, exec_steps=5)
            print(f"  >>> [{args.suite} Online Val Ep {epoch:02d}] 10-Task (20-ep) Success = {sr:.1f}%", flush=True)
            if sr >= best_sr - 5.0:
                # 若与历史最高分差距 <=5% (20 局中仅差 1 局波动)，优先保留收敛更充分的后期 EMA 权重
                if sr >= best_sr:
                    best_sr = sr
                best_epoch = epoch
                best_state_dict = copy.deepcopy(ema_policy.state_dict())
                torch.save({
                    "arch": "legoflow_v4_libero",
                    "suite": args.suite,
                    "backbone_name": args.backbone,
                    "d_model": args.d_model,
                    "nhead": args.nhead,
                    "num_layers": args.num_layers,
                    "history_steps": 4,
                    "state_step_dim": 16,
                    "action_dim": 7,
                    "chunk_size": 16,
                    "num_tasks": 10,
                    "epoch": best_epoch,
                    "val_sr": sr,
                    "stats": stats,
                    "state_dict": best_state_dict,
                }, save_path)
                print(f"  >>> [Saved CKPT] {save_path} (Ep={best_epoch}, SR={sr:.1f}%)", flush=True)

    # 训练收尾：对最佳权重计算 192-D 视觉 Token PCA 基底并写回 checkpoint，以便随后安全清理训练缓存
    if best_state_dict is not None:
        ema_policy.load_state_dict(best_state_dict)
    pca_pack = compute_visual_pca_pack(ema_policy, dataset, device, sample_n=1536)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    train_sec = time.time() - t0

    torch.save({
        "arch": "legoflow_v4_libero",
        "suite": args.suite,
        "backbone_name": args.backbone,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "history_steps": 4,
        "state_step_dim": 16,
        "action_dim": 7,
        "chunk_size": 16,
        "num_tasks": 10,
        "epoch": best_epoch,
        "val_sr": best_sr,
        "peak_vram_mb": peak_mb,
        "train_time_sec": train_sec,
        "stats": stats,
        "pca_pack": pca_pack,
        "state_dict": ema_policy.state_dict(),
    }, save_path)
    print(
        f"[{args.suite} Done] 耗时 {train_sec:.1f}s | 峰值显存 {peak_mb:.1f} MB | Best Val SR = {best_sr:.1f}% (Ep {best_epoch}) -> {save_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
