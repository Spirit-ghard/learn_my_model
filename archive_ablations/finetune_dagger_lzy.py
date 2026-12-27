import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from model_v2 import LZYPolicyV2
from train_lzy_v2 import quick_closed_loop_eval, random_shift_and_jitter, update_ema


class SharedStatsMmapDataset(Dataset):
    """使用统一统计量 (mean/std) 读取任意 mmap 数据目录，支持基础集 + DAgger 纠偏集无缝混合训练"""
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

        prev_idx = np.arange(self.n, dtype=np.int32)
        self.ep_end = np.arange(self.n, dtype=np.int32)
        ep_starts, ep_ends = {}, {}
        for i, e in enumerate(ep_ids):
            ei = int(e)
            if ei not in ep_starts:
                ep_starts[ei] = i
            ep_ends[ei] = i
        for i, e in enumerate(ep_ids):
            ei = int(e)
            prev_idx[i] = max(i - 1, ep_starts[ei])
            self.ep_end[i] = ep_ends[ei]

        vel = (states_norm - states_norm[prev_idx]) * 5.0
        self.states_12d = np.concatenate([states_norm, vel], axis=1).astype(np.float32)

    def _ensure_open(self):
        if self._front is None:
            self._front = np.load(self.front_path, mmap_mode="r")
            self._wrist = np.load(self.wrist_path, mmap_mode="r")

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


def main():
    parser = argparse.ArgumentParser(description="SO101-SpellLZY 在线 DAgger 热启动微调（14.16M / 6.28ms 零增重）")
    parser.add_argument("--init-ckpt", type=str, default="./checkpoints/lzy_v2_last.pt")
    parser.add_argument("--base-dir", type=str, default="./data/lzy_v2_400ep_144x192")
    parser.add_argument("--dagger-dir", type=str, default="./data/lzy_v2_dagger_r1")
    parser.add_argument("--dagger-repeat", type=int, default=3, help="对 DAgger 自救样本过采样倍数，加快学会抓空自救")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--save-path", type=str, default="./checkpoints/lzy_v2_dagger_best.pt")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    chunk_size = ckpt["chunk_size"]

    ds_base = SharedStatsMmapDataset(args.base_dir, stats, chunk_size=chunk_size)
    ds_dag = SharedStatsMmapDataset(args.dagger_dir, stats, chunk_size=chunk_size)
    ds_list: List[Dataset] = [ds_base] + [ds_dag] * args.dagger_repeat
    mixed_ds = ConcatDataset(ds_list)
    print(
        f"[DAgger-FT] 基础帧={len(ds_base)}, DAgger自救帧={len(ds_dag)} x{args.dagger_repeat} "
        f"-> 总计 {len(mixed_ds)} 帧/epoch",
        flush=True,
    )

    loader = DataLoader(
        mixed_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    policy = LZYPolicyV2(
        d_model=256, nhead=8, num_encoder_layers=3, num_decoder_layers=4,
        dim_feedforward=768, state_dim=12, chunk_size=chunk_size, pretrained=False,
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    ema_policy = copy.deepcopy(policy).eval()

    bb_params = [p for n, p in policy.named_parameters() if n.startswith("stem_l2.") or n.startswith("layer3.")]
    other_params = [p for n, p in policy.named_parameters() if not (n.startswith("stem_l2.") or n.startswith("layer3."))]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.15},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    joint_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.2, 1.8], device=device).view(1, 1, 6)

    best_sr = -1.0
    best_placed = -1.0
    t0 = time.time()
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    last_path = args.save_path.replace("_best.pt", "_last.pt")

    def save_ckpt(path: str, ep: int, sr: float):
        torch.save({
            "arch": policy.arch,
            "task": "so101_spell_lzy_v2_dagger",
            "epoch": ep,
            "val_sr": sr,
            "state_dim": 12,
            "chunk_size": chunk_size,
            "stats": stats,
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
            f"[DAgger-FT] Epoch {epoch:02d}/{args.epochs} | Loss = {avg_loss:.4f} | "
            f"lr = {scheduler.get_last_lr()[1]:.6f} | elapsed = {time.time()-t0:.0f}s",
            flush=True,
        )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            sr, avg_p = quick_closed_loop_eval(ema_policy, stats, device, episodes=16)
            print(f"  >>> [Online Val Ep {epoch:02d}] 16-ep LZY Success = {sr:.1f}% | avg_placed = {avg_p:.2f}/3", flush=True)
            save_ckpt(last_path, epoch, sr)
            if (sr > best_sr) or (sr == best_sr and avg_p >= best_placed):
                best_sr = sr
                best_placed = avg_p
                save_ckpt(args.save_path, epoch, sr)
                print(f"  >>> [Saved BEST] {args.save_path} (SR={best_sr:.1f}%, avg_placed={best_placed:.2f}/3)", flush=True)

    print(f"[DAgger-FT Done] 总耗时 {time.time()-t0:.1f}s | Best Val SR = {best_sr:.1f}%", flush=True)


if __name__ == "__main__":
    main()
