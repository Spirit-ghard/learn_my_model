import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lzy_env import SO101LZYEnv
from model_v2 import LZYPolicyV2


class MmapLZYDataset(Dataset):
    """零 RAM 爆内存风险的 mmap 数据集，支持 400~1000 条轨迹高速随机读取"""
    def __init__(self, data_dir: str, chunk_size: int = 16):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        meta = json.loads((self.data_dir / "meta.json").read_text())
        self.n = int(meta["num_frames"])
        self.img_h = int(meta["img_h"])
        self.img_w = int(meta["img_w"])

        self.front_path = str(self.data_dir / "front.npy")
        self.wrist_path = str(self.data_dir / "wrist.npy")
        self._front = None
        self._wrist = None

        raw_states = np.load(self.data_dir / "states.npy").astype(np.float32)
        raw_actions = np.load(self.data_dir / "actions.npy").astype(np.float32)
        self.ep_ids = np.load(self.data_dir / "ep_ids.npy").astype(np.int32)
        self.init_pose_mean = np.load(self.data_dir / "init_pose_mean.npy").astype(np.float32)

        self.state_mean = raw_states.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(raw_states.std(axis=0), 1e-3).astype(np.float32)
        self.action_mean = raw_actions.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(raw_actions.std(axis=0), 1e-3).astype(np.float32)

        states_norm = (raw_states - self.state_mean) / self.state_std
        self.actions = (raw_actions - self.action_mean) / self.action_std

        self.prev_idx = np.arange(self.n, dtype=np.int32)
        self.ep_end = np.arange(self.n, dtype=np.int32)
        ep_starts: Dict[int, int] = {}
        ep_ends: Dict[int, int] = {}
        for i, e in enumerate(self.ep_ids):
            ei = int(e)
            if ei not in ep_starts:
                ep_starts[ei] = i
            ep_ends[ei] = i
        for i, e in enumerate(self.ep_ids):
            ei = int(e)
            self.prev_idx[i] = max(i - 1, ep_starts[ei])
            self.ep_end[i] = ep_ends[ei]

        vel = (states_norm - states_norm[self.prev_idx]) * 5.0
        self.states_12d = np.concatenate([states_norm, vel], axis=1).astype(np.float32)

        print(
            f"[MmapDataset] 就绪！轨迹数={len(ep_ends)}, 帧数={self.n}, "
            f"图像={self.img_h}x{self.img_w}, chunk_size={chunk_size}",
            flush=True,
        )

    def _ensure_open(self):
        if self._front is None:
            self._front = np.load(self.front_path, mmap_mode="r")
            self._wrist = np.load(self.wrist_path, mmap_mode="r")

    def stats(self) -> Dict:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
            "init_pose_mean": self.init_pose_mean,
            "img_h": self.img_h,
            "img_w": self.img_w,
        }

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_open()
        front = torch.from_numpy(np.array(self._front[idx], copy=True))
        wrist = torch.from_numpy(np.array(self._wrist[idx], copy=True))
        state = torch.from_numpy(self.states_12d[idx])
        end = int(self.ep_end[idx])
        act_indices = [min(idx + k, end) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])
        return front, wrist, state, action_chunk


def random_shift_and_jitter(img: torch.Tensor, pad: int = 3) -> torch.Tensor:
    B, C, H, W = img.shape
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
    grid = torch.stack([
        gx.unsqueeze(0) * scale_w + shift_x,
        gy.unsqueeze(0) * scale_h + shift_y,
    ], dim=-1)
    out = F.grid_sample(padded, grid, mode="bilinear", padding_mode="border", align_corners=False)
    bright = torch.empty(B, 1, 1, 1, device=img.device).uniform_(0.86, 1.14)
    tint = torch.empty(B, 3, 1, 1, device=img.device).uniform_(0.96, 1.04)
    return torch.clamp(out * bright * tint, 0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.996):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def quick_closed_loop_eval(policy: LZYPolicyV2, stats: dict, device: torch.device, episodes: int = 12) -> Tuple[float, float]:
    """训练期间在线快测（12 局未见验证种子 900..911），返回 (全拼成率%, 平均完成字母数)"""
    policy.eval()
    env = SO101LZYEnv(fps=15, obs_h=stats["img_h"], obs_w=stats["img_w"], max_steps=340)
    st_mean, st_std = stats["state_mean"], stats["state_std"]
    act_mean, act_std = stats["action_mean"], stats["action_std"]
    wins = 0
    total_placed = 0

    for i in range(episodes):
        obs = env.reset(seed=900 + i, joint_noise_deg=1.5)
        prev_st = (obs["state"] - st_mean) / st_std
        step = 0
        ok = False
        while step < 340:
            ft = torch.from_numpy(obs["front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            wt = torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            cur_st = (obs["state"] - st_mean) / st_std
            st = torch.from_numpy(np.concatenate([cur_st, (cur_st - prev_st) * 5.0])).float().unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = policy(ft, wt, st)[0].float().cpu().numpy() * act_std + act_mean
            for k in range(4):
                prev_st = (obs["state"] - st_mean) / st_std
                obs, done, trunc = env.step(pred[k], render_obs=True)
                step += 1
                if done:
                    ok = True
                    break
                if trunc or step >= 340:
                    break
            if ok:
                break
        wins += int(ok)
        total_placed += env.num_placed()
    env.close()
    return 100.0 * wins / episodes, total_placed / episodes


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY v2 高精度开源积木策略训练（含在线闭环验证）")
    parser.add_argument("--data-dir", type=str, default="./data/lzy_v2_400ep_144x192")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--eval-every", type=int, default=7)
    parser.add_argument("--save-path", type=str, default="./checkpoints/lzy_v2_best.pt")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train-LZY-v2] 设备: {device} (bf16={use_bf16})", flush=True)

    dataset = MmapLZYDataset(args.data_dir, chunk_size=args.chunk_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    policy = LZYPolicyV2(
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=4,
        dim_feedforward=768,
        state_dim=12,
        chunk_size=args.chunk_size,
        pretrained=True,
    ).to(device)

    bb_params = [p for n, p in policy.named_parameters() if n.startswith("stem_l2.") or n.startswith("layer3.")]
    other_params = [p for n, p in policy.named_parameters() if not (n.startswith("stem_l2.") or n.startswith("layer3."))]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.15},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)

    ema_policy = copy.deepcopy(policy).eval()
    print(f"[Model] {policy.arch} | 参数量={policy.num_params_m():.2f}M | batches/ep={len(loader)}", flush=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    # 加强 wrist_roll (1.2x) 与 gripper (1.8x) 精度权重
    joint_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.2, 1.8], device=device).view(1, 1, 6)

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
            "task": "so101_spell_lzy_v2",
            "epoch": ep,
            "val_sr": sr,
            "state_dim": 12,
            "chunk_size": args.chunk_size,
            "stats": dataset.stats(),
            "state_dict": ema_policy.state_dict(),
        }, path)

    for epoch in range(1, args.epochs + 1):
        policy.train()
        total_loss = 0.0
        for front_u8, wrist_u8, state, action_chunk in loader:
            front = front_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            wrist = wrist_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            state = state.to(device, non_blocking=True)
            action_chunk = action_chunk.to(device, non_blocking=True)

            front = random_shift_and_jitter(front, pad=3)
            wrist = random_shift_and_jitter(wrist, pad=3)
            state = state + torch.randn_like(state) * 0.015

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = policy.compute_loss(front, wrist, state, action_chunk, joint_weights)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.996)
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | Loss = {avg_loss:.4f} | "
            f"lr = {scheduler.get_last_lr()[1]:.6f} | elapsed = {time.time()-t0:.0f}s",
            flush=True,
        )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            sr, avg_p = quick_closed_loop_eval(ema_policy, dataset.stats(), device, episodes=12)
            print(f"  >>> [Online Val Ep {epoch:02d}] 12-ep LZY Success = {sr:.1f}% | avg_placed = {avg_p:.2f}/3", flush=True)
            save_ckpt(last_path, epoch, sr)
            if (sr > best_sr) or (sr == best_sr and avg_p >= best_placed):
                best_sr = sr
                best_placed = avg_p
                save_ckpt(args.save_path, epoch, sr)
                print(f"  >>> [Saved BEST] {args.save_path} (SR={best_sr:.1f}%, avg_placed={best_placed:.2f}/3)", flush=True)
            if best_sr >= 95.0 and epoch >= 21:
                print("  >>> [Early Stop] 在线验证已达 >=95%，提前结束训练！", flush=True)
                break

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[Done] 训练结束！总耗时 {time.time()-t0:.1f}s | 峰值显存 {peak_vram:.1f} MB | Best Val SR = {best_sr:.1f}%", flush=True)


if __name__ == "__main__":
    main()
