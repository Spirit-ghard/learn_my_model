import argparse
import copy
import os
import time
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import MiniMyModelPolicy


class FastLZYDataset(Dataset):
    """
    高速内存直读 Dataset：
    保留 uint8 图像在内存中（避免 worker 重复转换与巨大 float32 拷贝开销），
    把归一化 /255.0 放到 GPU batch 上向量化执行，训练提速 3~4 倍！
    """
    def __init__(self, cache_path: str, chunk_size: int = 16):
        self.chunk_size = chunk_size
        pack = dict(np.load(cache_path))
        self.front = pack["front"]          # (N, H, W, 3) uint8
        self.wrist = pack["wrist"]          # (N, H, W, 3) uint8
        self.ep_ids = pack["ep_ids"]
        self.init_pose_mean = pack["init_pose_mean"].astype(np.float32)

        raw_states = pack["states"].astype(np.float32)
        raw_actions = pack["actions"].astype(np.float32)
        self.state_mean = raw_states.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(raw_states.std(axis=0), 1e-3).astype(np.float32)
        self.action_mean = raw_actions.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(raw_actions.std(axis=0), 1e-3).astype(np.float32)

        self.states = (raw_states - self.state_mean) / self.state_std
        self.actions = (raw_actions - self.action_mean) / self.action_std

        # 预计算每帧对应的 prev_idx 与 ep_end，__getitem__ 零字典查找
        n = len(self.front)
        self.prev_idx = np.arange(n, dtype=np.int32)
        self.ep_end = np.arange(n, dtype=np.int32)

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

        # 预计算 12 维本体状态 (6 pos + 6 vel*5)
        vel = (self.states - self.states[self.prev_idx]) * 5.0
        self.states_12d = np.concatenate([self.states, vel], axis=1).astype(np.float32)

        print(
            f"[Dataset] 就绪！轨迹数={len(ep_ends)}, 帧数={n}, "
            f"图像={self.front.shape[1]}x{self.front.shape[2]}, chunk_size={chunk_size}"
        )

    def stats(self) -> Dict[str, np.ndarray]:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
            "init_pose_mean": self.init_pose_mean,
            "img_h": int(self.front.shape[1]),
            "img_w": int(self.front.shape[2]),
        }

    def __len__(self) -> int:
        return len(self.front)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 直接返回 uint8 (H, W, 3)，由 GPU batch 一次性 permute + /255.0
        front = torch.from_numpy(self.front[idx])
        wrist = torch.from_numpy(self.wrist[idx])
        state = torch.from_numpy(self.states_12d[idx])
        end = int(self.ep_end[idx])
        act_indices = [min(idx + k, end) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])
        return front, wrist, state, action_chunk


def random_shift_and_jitter(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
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
    bright = torch.empty(B, 1, 1, 1, device=img.device).uniform_(0.84, 1.16)
    tint = torch.empty(B, 3, 1, 1, device=img.device).uniform_(0.95, 1.05)
    return torch.clamp(out * bright * tint, 0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY 策略训练脚本（GPU 高速管线）")
    parser.add_argument("--cache-path", type=str, default="./data/so101_lzy_250ep_144x192.npz")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-path", type=str, default="./checkpoints/mini_my_model_lzy.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train-LZY] 设备: {device} (bf16={use_bf16})", flush=True)

    dataset = FastLZYDataset(args.cache_path, chunk_size=args.chunk_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    policy = MiniMyModelPolicy(
        d_model=192,
        state_dim=12,
        chunk_size=args.chunk_size,
        pretrained=True,
    ).to(device)

    bb_params = [p for n, p in policy.named_parameters() if n.startswith("backbone.")]
    other_params = [p for n, p in policy.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.1},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)

    ema_policy = copy.deepcopy(policy).eval()
    print(f"[Model] mini_my_model | chunk_size={args.chunk_size} | 参数量={policy.num_params_m():.2f}M", flush=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    joint_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.5], device=device).view(1, 1, 6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        policy.train()
        total_loss = 0.0
        for front_u8, wrist_u8, state, action_chunk in loader:
            front = front_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            wrist = wrist_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            state = state.to(device, non_blocking=True)
            action_chunk = action_chunk.to(device, non_blocking=True)

            front = random_shift_and_jitter(front, pad=4)
            wrist = random_shift_and_jitter(wrist, pad=4)
            state = state + torch.randn_like(state) * 0.02

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = policy.compute_loss(front, wrist, state, action_chunk, joint_weights)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.995)
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | Loss = {avg_loss:.4f} | "
                f"lr = {scheduler.get_last_lr()[0]:.6f} | elapsed = {time.time()-t0:.0f}s",
                flush=True,
            )

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[Done] 训练完成！耗时 {time.time() - t0:.1f}s | 峰值显存 {peak_vram:.1f} MB", flush=True)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save({
        "encoder_type": "mini_my_model",
        "head_type": "transformer",
        "task": "so101_spell_lzy",
        "state_dim": 12,
        "chunk_size": args.chunk_size,
        "stats": dataset.stats(),
        "state_dict": ema_policy.state_dict(),
    }, args.save_path)
    print(f"[Saved] EMA 权重已保存至: {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
