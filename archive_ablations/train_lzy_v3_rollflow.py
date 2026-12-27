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
from model_v3_rollflow import RollFlowPolicy

HISTORY_OFFSETS = (-9, -6, -3, 0)


class RollFlowMmapDataset(Dataset):
    """
    面向 RollFlowPolicy 的零内存拷贝 mmap 数据集：
    返回 (front_t, wrist_t, state_hist_4x12, action_chunk_16x6, front_{t+16}, wrist_{t+16})
    """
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
        fut_idx = min(idx + self.chunk_size, end_idx)

        front_t = torch.from_numpy(np.array(self._front[idx], copy=True))
        wrist_t = torch.from_numpy(np.array(self._wrist[idx], copy=True))
        front_fut = torch.from_numpy(np.array(self._front[fut_idx], copy=True))
        wrist_fut = torch.from_numpy(np.array(self._wrist[fut_idx], copy=True))

        hist_indices = [max(idx + off, st_idx) for off in HISTORY_OFFSETS]
        state_hist = torch.from_numpy(self.step_feat_12d[hist_indices])  # (4, 12)

        act_indices = [min(idx + k, end_idx) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])      # (16, 6)
        return front_t, wrist_t, state_hist, action_chunk, front_fut, wrist_fut


def compute_combined_stats(dirs: List[str]) -> Dict:
    st_all = [np.load(Path(d) / "states.npy").astype(np.float32) for d in dirs]
    ac_all = [np.load(Path(d) / "actions.npy").astype(np.float32) for d in dirs]
    raw_s = np.concatenate(st_all, axis=0)
    raw_a = np.concatenate(ac_all, axis=0)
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
    if pad > 0:
        padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
        dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
        dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
        ys = torch.linspace(-1.0, 1.0, H, device=img.device)
        xs = torch.linspace(-1.0, 1.0, W, device=img.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        scale_h = H / (H + 2 * pad)
        scale_w = W / (W + 2 * pad)
        shift_y = ((dy.float() - pad) * 2.0 / (H + 2 * pad)).view(B, 1, 1)
        shift_x = ((dx.float() - pad) * 2.0 / (W + 2 * pad)).view(B, 1, 1)
        grid = torch.stack([gx.unsqueeze(0) * scale_w + shift_x, gy.unsqueeze(0) * scale_h + shift_y], dim=-1)
        out = F.grid_sample(padded, grid, mode="bilinear", padding_mode="border", align_corners=False)
    else:
        out = img
    bright = torch.empty(B, 1, 1, 1, device=img.device).uniform_(0.88, 1.12)
    tint = torch.empty(B, 3, 1, 1, device=img.device).uniform_(0.96, 1.04)
    return torch.clamp(out * bright * tint, 0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def extract_state_hist(norm_hist_list: List[np.ndarray]) -> np.ndarray:
    """与训练 Dataset 100% 对齐构造 (4, 12) 历史本体状态"""
    cur_t = len(norm_hist_list) - 1
    feats = []
    for off in HISTORY_OFFSETS:
        tk = max(cur_t + off, 0)
        tk_prev = max(tk - 1, 0)
        pos = norm_hist_list[tk]
        vel = (norm_hist_list[tk] - norm_hist_list[tk_prev]) * 5.0
        feats.append(np.concatenate([pos, vel], axis=0))
    return np.stack(feats, axis=0).astype(np.float32)


@torch.no_grad()
def online_eval_rollflow(
    policy: RollFlowPolicy,
    stats: Dict,
    device: torch.device,
    episodes: int = 16,
    seed_start: int = 900,
    exec_steps: int = 4,
) -> Tuple[float, float]:
    policy.eval()
    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], max_steps=380)
    st_m, st_s = stats["state_mean"], stats["state_std"]
    ac_m, ac_s = stats["action_mean"], stats["action_std"]
    wins = 0
    total_placed = 0

    for i in range(episodes):
        obs = env.reset(seed=seed_start + i, joint_noise_deg=1.5)
        norm_hist = [(obs["state"] - st_m) / st_s]
        step = 0
        ok = False
        while step < 380:
            ft = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            wt = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            sh = torch.from_numpy(extract_state_hist(norm_hist)).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = (
                    policy.sample_actions(ft, wt, sh, num_steps=10, noise_scale=0.25)[0]
                    .float()
                    .cpu()
                    .numpy()
                    * ac_s
                    + ac_m
                )
            for k in range(exec_steps):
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
    parser = argparse.ArgumentParser(description="训练 LIBERO-Ready RollFlowPolicy (Dual ConvNeXt + SpatialSoftmax + Flow DiT + Roll-JEPA)")
    parser.add_argument("--base-dir", type=str, default="./data/lzy_v2_400ep_144x192")
    parser.add_argument("--dagger-dir", type=str, default="./data/lzy_v2_dagger_clean")
    parser.add_argument("--dagger-repeat", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=48000)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--jepa-weight", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--save-path", type=str, default="./checkpoints/lzy_v3_rollflow_best.pt")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    data_dirs = [args.base_dir]
    if os.path.exists(os.path.join(args.dagger_dir, "meta.json")):
        data_dirs.append(args.dagger_dir)
    stats = compute_combined_stats(data_dirs)

    ds_base = RollFlowMmapDataset(args.base_dir, stats, chunk_size=16)
    ds_list: List[Dataset] = [ds_base]
    dag_len = 0
    if len(data_dirs) > 1:
        ds_dag = RollFlowMmapDataset(args.dagger_dir, stats, chunk_size=16)
        dag_len = len(ds_dag)
        ds_list.extend([ds_dag] * args.dagger_repeat)
    mixed_ds = ConcatDataset(ds_list)

    n_per_ep = min(args.samples_per_epoch, len(mixed_ds))
    sampler = RandomSampler(mixed_ds, replacement=False, num_samples=n_per_ep)
    loader = DataLoader(
        mixed_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    policy = RollFlowPolicy(
        backbone_name="convnext_tiny.fb_in22k",
        d_model=256,
        nhead=8,
        num_dit_layers=6,
        history_steps=4,
        chunk_size=16,
        pretrained=True,
    ).to(device)
    ema_policy = copy.deepcopy(policy).eval()

    print(
        f"[RollFlow-Train] 设备={device}(bf16={use_bf16}) | 推理参数={policy.num_params_m(True):.2f}M "
        f"(总参数={policy.num_params_m(False):.2f}M) | base={len(ds_base)} + clean_dagger={dag_len}x{args.dagger_repeat} "
        f"-> samples/ep={n_per_ep} ({len(loader)} steps/ep)",
        flush=True,
    )

    bb_params, other_params = [], []
    for n, p in policy.named_parameters():
        if ".backbone." in n:
            bb_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.25},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1.5e-5)
    joint_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.3, 1.8], device=device).view(1, 1, 6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_sr = -1.0
    best_placed = -1.0
    t0 = time.time()
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    last_path = args.save_path.replace("_best.pt", "_last.pt")

    def save_ckpt(path: str, ep: int, sr: float):
        torch.save({
            "arch": policy.arch,
            "backbone_name": policy.backbone_name,
            "d_model": policy.d_model,
            "history_steps": policy.history_steps,
            "chunk_size": policy.chunk_size,
            "epoch": ep,
            "val_sr": sr,
            "stats": stats,
            "state_dict": ema_policy.state_dict(),
        }, path)

    for epoch in range(1, args.epochs + 1):
        policy.train()
        sum_flow, sum_jepa, jepa_cnt = 0.0, 0.0, 0
        for step_idx, (f_u8, w_u8, s_hist, a_chunk, ff_u8, wf_u8) in enumerate(loader):
            front = f_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            wrist = w_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            s_hist = s_hist.to(device, non_blocking=True)
            a_chunk = a_chunk.to(device, non_blocking=True)

            front = aug_image(front, pad=3)
            wrist = aug_image(wrist, pad=2)
            s_hist = s_hist + torch.randn_like(s_hist) * 0.015

            use_jepa = (args.jepa_weight > 0) and (step_idx % 2 == 0)
            if use_jepa:
                ff = aug_image(ff_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=3)
                wf = aug_image(wf_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, pad=2)
            else:
                ff, wf = None, None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = policy.compute_loss(
                    front, wrist, s_hist, a_chunk, joint_weights,
                    future_front=ff, future_wrist=wf,
                    ema_target_model=ema_policy if use_jepa else None,
                    jepa_weight=args.jepa_weight if use_jepa else 0.0,
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.996)

            sum_flow += info["flow"]
            if use_jepa:
                sum_jepa += info["jepa"]
                jepa_cnt += 1

        scheduler.step()
        avg_flow = sum_flow / len(loader)
        avg_jepa = sum_jepa / max(jepa_cnt, 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | FlowMSE={avg_flow:.4f} | RollJEPA={avg_jepa:.4f} | "
            f"lr={scheduler.get_last_lr()[1]:.6f} | elapsed={time.time()-t0:.0f}s",
            flush=True,
        )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            sr, avg_p = online_eval_rollflow(ema_policy, stats, device, episodes=16, seed_start=900, exec_steps=4)
            print(f"  >>> [Online Val Ep {epoch:02d}] 16-ep LZY Success = {sr:.1f}% | avg_placed = {avg_p:.2f}/3", flush=True)
            save_ckpt(last_path, epoch, sr)
            if (sr > best_sr) or (sr == best_sr and avg_p >= best_placed):
                best_sr = sr
                best_placed = avg_p
                save_ckpt(args.save_path, epoch, sr)
                print(f"  >>> [Saved BEST] {args.save_path} (SR={best_sr:.1f}%, avg_placed={best_placed:.2f}/3)", flush=True)
            if sr >= 87.5 and epoch >= 16:
                print("  >>> [Early Stop] 在线 16 局闭环成功率已达 >= 87.5%，提前完成训练！", flush=True)
                break

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[RollFlow Done] 耗时 {time.time()-t0:.1f}s | 峰值显存 {peak_vram:.1f} MB | Best Val SR = {best_sr:.1f}%", flush=True)


if __name__ == "__main__":
    main()
