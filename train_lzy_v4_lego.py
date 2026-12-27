import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler

from lzy_env import SO101LZYEnv
from model_v4_lego import LegoFlowPolicy

HISTORY_OFFSETS = (-9, -6, -3, 0)


class LegoMmapDataset(Dataset):
    """纯监督流匹配零拷贝 mmap 数据集（无需读取未来图像帧，I/O 速度提升一倍！）"""
    def __init__(self, data_dir: str, stats: Dict, chunk_size: int = 16):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        meta = json.loads((self.data_dir / "meta.json").read_text())
        self.n = int(meta["num_frames"])
        self.front_path = str(self.data_dir / "front.npy")
        self.wrist_path = str(self.data_dir / "wrist.npy")
        self._front = None
        self._wrist = None

        raw_states = np.load(self.data_dir / "states.npy").astype(np.float32)
        raw_actions = np.load(self.data_dir / "actions.npy").astype(np.float32)
        ep_ids = np.load(self.data_dir / "ep_ids.npy").astype(np.int32)

        states_norm = (raw_states - stats["state_mean"]) / stats["state_std"]
        self.actions = (raw_actions - stats["action_mean"]) / stats["action_std"]

        self.ep_start = np.zeros(self.n, dtype=np.int32)
        self.ep_end = np.zeros(self.n, dtype=np.int32)
        ep_starts, ep_ends = {}, {}
        for i, e in enumerate(ep_ids):
            ei = int(e)
            if ei not in ep_starts:
                ep_starts[ei] = i
            ep_ends[ei] = i
        for i, e in enumerate(ep_ids):
            ei = int(e)
            self.ep_start[i] = ep_starts[ei]
            self.ep_end[i] = ep_ends[ei]

        prev_1 = np.maximum(np.arange(self.n, dtype=np.int32) - 1, self.ep_start)
        vel = (states_norm - states_norm[prev_1]) * 5.0
        self.step_feat_12d = np.concatenate([states_norm, vel], axis=1).astype(np.float32)

    def _ensure_open(self):
        if self._front is None:
            self._front = np.load(self.front_path, mmap_mode="r")
            self._wrist = np.load(self.wrist_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        self._ensure_open()
        st_idx = int(self.ep_start[idx])
        end_idx = int(self.ep_end[idx])
        front_t = torch.from_numpy(np.array(self._front[idx], copy=True))
        wrist_t = torch.from_numpy(np.array(self._wrist[idx], copy=True))
        hist_indices = [max(idx + off, st_idx) for off in HISTORY_OFFSETS]
        state_hist = torch.from_numpy(self.step_feat_12d[hist_indices])
        act_indices = [min(idx + k, end_idx) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])
        return front_t, wrist_t, state_hist, action_chunk


def compute_combined_stats(dirs: List[str]) -> Dict:
    raw_s = np.concatenate([np.load(Path(d) / "states.npy").astype(np.float32) for d in dirs], axis=0)
    raw_a = np.concatenate([np.load(Path(d) / "actions.npy").astype(np.float32) for d in dirs], axis=0)
    meta0 = json.loads((Path(dirs[0]) / "meta.json").read_text())
    init_pose = np.load(Path(dirs[0]) / "init_pose_mean.npy").astype(np.float32)
    return {
        "state_mean": raw_s.mean(axis=0).astype(np.float32),
        "state_std": np.maximum(raw_s.std(axis=0), 1e-3).astype(np.float32),
        "action_mean": raw_a.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(raw_a.std(axis=0), 1e-3).astype(np.float32),
        "init_pose_mean": init_pose,
        "img_h": int(meta0["img_h"]),
        "img_w": int(meta0["img_w"]),
    }


def aug_image(img: torch.Tensor, pad: int = 3) -> torch.Tensor:
    B, C, H, W = img.shape
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    ys = torch.linspace(-1.0, 1.0, H, device=img.device)
    xs = torch.linspace(-1.0, 1.0, W, device=img.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([
        gx.unsqueeze(0) * (W / (W + 2 * pad)) + ((dx.float() - pad) * 2.0 / (W + 2 * pad)).view(B, 1, 1),
        gy.unsqueeze(0) * (H / (H + 2 * pad)) + ((dy.float() - pad) * 2.0 / (H + 2 * pad)).view(B, 1, 1),
    ], dim=-1)
    out = F.grid_sample(padded, grid, mode="bilinear", padding_mode="border", align_corners=False)
    bright = torch.empty(B, 1, 1, 1, device=img.device).uniform_(0.88, 1.12)
    tint = torch.empty(B, 3, 1, 1, device=img.device).uniform_(0.96, 1.04)
    return torch.clamp(out * bright * tint, 0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def extract_state_hist(norm_hist_list: List[np.ndarray]) -> np.ndarray:
    cur_t = len(norm_hist_list) - 1
    feats = []
    for off in HISTORY_OFFSETS:
        tk = max(cur_t + off, 0)
        tk_prev = max(tk - 1, 0)
        feats.append(np.concatenate([norm_hist_list[tk], (norm_hist_list[tk] - norm_hist_list[tk_prev]) * 5.0], axis=0))
    return np.stack(feats, axis=0).astype(np.float32)


@torch.no_grad()
def online_eval_lego(policy: LegoFlowPolicy, stats: Dict, device: torch.device, episodes: int = 16, seed_start: int = 900) -> Tuple[float, float]:
    policy.eval()
    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], max_steps=380)
    st_m, st_s = stats["state_mean"], stats["state_std"]
    ac_m, ac_s = stats["action_mean"], stats["action_std"]
    wins, total_placed = 0, 0

    for i in range(episodes):
        obs = env.reset(seed=seed_start + i, joint_noise_deg=1.5)
        norm_hist = [(obs["state"] - st_m) / st_s]
        step, ok = 0, False
        while step < 380:
            ft = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            wt = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            sh = torch.from_numpy(extract_state_hist(norm_hist)).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25)[0].float().cpu().numpy() * ac_s + ac_m
            for k in range(4):
                obs, done, trunc = env.step(pred[k], render_obs=True)
                norm_hist.append((obs["state"] - st_m) / st_s)
                step += 1
                if done:
                    ok = True
                    break
                if trunc or step >= 380:
                    break
            if ok:
                break
        wins += int(ok)
        total_placed += env.num_placed()
    env.close()
    return 100.0 * wins / episodes, total_placed / episodes


def main():
    parser = argparse.ArgumentParser(description="训练 <12M 纯积木策略 LegoFlowPolicy")
    parser.add_argument("--backbone", type=str, default="convnext_pico.d1_in1k")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--base-dir", type=str, default="./data/lzy_v2_400ep_144x192")
    parser.add_argument("--dagger-dir", type=str, default="./data/lzy_v2_dagger_clean")
    parser.add_argument("--dagger-repeat", type=int, default=2)
    parser.add_argument("--extra-dagger-dir", type=str, default="")
    parser.add_argument("--extra-repeat", type=int, default=3)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--samples-per-epoch", type=int, default=48000)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--save-path", type=str, default="./checkpoints/lzy_v4_lego_best.pt")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    resume_ckpt = None
    if args.resume and os.path.exists(args.resume):
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        stats = resume_ckpt["stats"]
    else:
        data_dirs = [args.base_dir]
        if os.path.exists(os.path.join(args.dagger_dir, "meta.json")):
            data_dirs.append(args.dagger_dir)
        if args.extra_dagger_dir and os.path.exists(os.path.join(args.extra_dagger_dir, "meta.json")):
            data_dirs.append(args.extra_dagger_dir)
        stats = compute_combined_stats(data_dirs)

    ds_base = LegoMmapDataset(args.base_dir, stats, chunk_size=16)
    ds_list: List[Dataset] = [ds_base]
    dag_len = 0
    if os.path.exists(os.path.join(args.dagger_dir, "meta.json")):
        ds_dag = LegoMmapDataset(args.dagger_dir, stats, chunk_size=16)
        dag_len = len(ds_dag)
        ds_list.extend([ds_dag] * args.dagger_repeat)
    extra_len = 0
    if args.extra_dagger_dir and os.path.exists(os.path.join(args.extra_dagger_dir, "meta.json")):
        ds_ext = LegoMmapDataset(args.extra_dagger_dir, stats, chunk_size=16)
        extra_len = len(ds_ext)
        ds_list.extend([ds_ext] * args.extra_repeat)
    mixed_ds = ConcatDataset(ds_list)

    n_per_ep = min(args.samples_per_epoch, len(mixed_ds))
    loader = DataLoader(
        mixed_ds,
        batch_size=args.batch_size,
        sampler=RandomSampler(mixed_ds, replacement=False, num_samples=n_per_ep),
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
        state_step_dim=12,
        action_dim=6,
        chunk_size=16,
        pretrained=(resume_ckpt is None),
    ).to(device)
    if resume_ckpt is not None:
        policy.load_state_dict(resume_ckpt["state_dict"])
        print(f"[Resume] 已加载 {args.resume} (历史最优 Val SR={resume_ckpt.get('val_sr', 0):.1f}%)", flush=True)
    ema_policy = copy.deepcopy(policy).eval()

    print(
        f"[LegoFlow-Train] 设备={device}(bf16={use_bf16}) | backbone={args.backbone} | 总参数={policy.num_params_m():.2f}M (<15M!) | "
        f"base={len(ds_base)} + clean_dag={dag_len}x{args.dagger_repeat} + onpolicy_dag={extra_len}x{args.extra_repeat} "
        f"-> samples/ep={n_per_ep} ({len(loader)} steps/ep)",
        flush=True,
    )

    bb_params = [p for n, p in policy.named_parameters() if ".backbone." in n]
    other_params = [p for n, p in policy.named_parameters() if ".backbone." not in n]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.2},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    action_weights = torch.tensor([1.0, 1.0, 1.0, 1.15, 1.25, 1.6], device=device).view(1, 1, 6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_sr, best_placed = -1.0, -1.0
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        policy.train()
        sum_loss = 0.0
        for front_u8, wrist_u8, sh, ac in loader:
            ft = aug_image(front_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=3)
            wt = aug_image(wrist_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=3)
            sh = sh.to(device, non_blocking=True)
            sh = sh + torch.randn_like(sh) * 0.015
            ac = ac.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = policy.compute_loss(ft, wt, sh, ac, action_weights=action_weights)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.995)
            sum_loss += float(loss.detach())

        scheduler.step()
        avg_loss = sum_loss / len(loader)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | FlowMSE={avg_loss:.4f} | lr={scheduler.get_last_lr()[1]:.6f} | elapsed={time.time()-t0:.0f}s",
            flush=True,
        )

        if (epoch % args.eval_every == 0) or (epoch == args.epochs):
            sr, avg_p = online_eval_lego(ema_policy, stats, device, episodes=16, seed_start=900)
            print(f"  >>> [Online Val Ep {epoch:02d}] 16-ep LZY Success = {sr:.1f}% | avg_placed = {avg_p:.2f}/3", flush=True)
            if (sr > best_sr) or (sr == best_sr and avg_p >= best_placed):
                best_sr, best_placed = sr, avg_p
                torch.save({
                    "arch": "legoflow_v4",
                    "backbone_name": args.backbone,
                    "d_model": args.d_model,
                    "nhead": args.nhead,
                    "num_layers": args.num_layers,
                    "history_steps": 4,
                    "state_step_dim": 12,
                    "action_dim": 6,
                    "chunk_size": 16,
                    "epoch": epoch,
                    "val_sr": sr,
                    "stats": stats,
                    "state_dict": ema_policy.state_dict(),
                }, args.save_path)
                print(f"  >>> [Saved BEST] {args.save_path} (SR={sr:.1f}%, avg_placed={avg_p:.2f}/3)", flush=True)

            min_stop_ep = 4 if resume_ckpt is not None else 16
            if sr >= 87.5 and epoch >= min_stop_ep:
                print("  >>> [Early Stop] <12.2M LegoFlowPolicy 在线 16 局成功率已达 >= 87.5%，提前完成训练！", flush=True)
                break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[LegoFlow Done] 耗时 {time.time()-t0:.1f}s | 峰值显存 {peak_mb:.1f} MB | Best Val SR = {best_sr:.1f}%", flush=True)


if __name__ == "__main__":
    main()
