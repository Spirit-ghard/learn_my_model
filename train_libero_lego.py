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
from libero.libero import benchmark
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from lerobot.envs.libero import LiberoEnv
from lerobot.processor.env_processor import LiberoProcessorStep
from model_v4_lego import LegoFlowPolicy

HISTORY_OFFSETS = (-9, -6, -3, 0)


def extract_libero_state_hist(norm_hist_list: List[np.ndarray]) -> np.ndarray:
    """构造 (4, 16) LIBERO 历史本体状态 (8 维位姿 + 8 维防跳变钳位速度)"""
    cur_t = len(norm_hist_list) - 1
    feats = []
    for off in HISTORY_OFFSETS:
        tk = max(cur_t + off, 0)
        tk_prev = max(tk - 1, 0)
        pos = norm_hist_list[tk]
        vel = np.clip(norm_hist_list[tk] - norm_hist_list[tk_prev], -0.5, 0.5) * 3.0
        feats.append(np.concatenate([pos, vel], axis=0))
    return np.stack(feats, axis=0).astype(np.float32)


def format_live_libero_obs(raw_obs: dict, proc: LiberoProcessorStep, img_h: int, img_w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """与 lerobot/libero 100% 对齐：相机翻转 180° [::-1, ::-1] + 缩放 128x128 + 8D EEF/AxisAngle/Gripper 状态"""
    front_256 = np.ascontiguousarray(raw_obs["pixels"]["image"][::-1, ::-1])
    wrist_256 = np.ascontiguousarray(raw_obs["pixels"]["image2"][::-1, ::-1])
    front_u8 = np.asarray(Image.fromarray(front_256).resize((img_w, img_h), Image.BILINEAR), dtype=np.uint8)
    wrist_u8 = np.asarray(Image.fromarray(wrist_256).resize((img_w, img_h), Image.BILINEAR), dtype=np.uint8)

    eef_pos = torch.from_numpy(raw_obs["robot_state"]["eef"]["pos"]).unsqueeze(0).float()
    eef_quat = torch.from_numpy(raw_obs["robot_state"]["eef"]["quat"]).unsqueeze(0).float()
    grip = torch.from_numpy(raw_obs["robot_state"]["gripper"]["qpos"]).unsqueeze(0).float()
    aa = proc._quat2axisangle(eef_quat)
    state_8d = torch.cat([eef_pos, aa, grip], dim=-1)[0].numpy().astype(np.float32)
    return front_u8, wrist_u8, state_8d


class LiberoMmapDataset(Dataset):
    """面向 10 任务 LIBERO-Spatial 的零拷贝多任务数据集"""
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
        ep_ids = np.load(self.data_dir / "ep_ids.npy").astype(np.int32)
        self.task_ids = np.load(self.data_dir / "task_ids.npy").astype(np.int64)

        self.state_mean = raw_states.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(raw_states.std(axis=0), 1e-3).astype(np.float32)
        self.action_mean = raw_actions.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(raw_actions.std(axis=0), 1e-3).astype(np.float32)

        states_norm = (raw_states - self.state_mean) / self.state_std
        self.actions = (raw_actions - self.action_mean) / self.action_std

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
        vel = np.clip(states_norm - states_norm[prev_1], -0.5, 0.5) * 3.0
        self.step_feat_16d = np.concatenate([states_norm, vel], axis=1).astype(np.float32)

    def stats(self) -> Dict:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
            "img_h": self.img_h,
            "img_w": self.img_w,
        }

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
        state_hist = torch.from_numpy(self.step_feat_16d[hist_indices])
        act_indices = [min(idx + k, end_idx) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])
        tid = torch.tensor(self.task_ids[idx], dtype=torch.long)
        return front_t, wrist_t, state_hist, action_chunk, tid


def aug_image(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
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
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def online_eval_libero(
    policy: LegoFlowPolicy,
    stats: Dict,
    device: torch.device,
    eps_per_task: int = 2,
    exec_steps: int = 5,
    max_steps: int = 280,
) -> float:
    """在全部 10 个 LIBERO-Spatial 任务上跑在线多任务闭环验证 (共 10 * eps_per_task 局)"""
    policy.eval()
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    proc = LiberoProcessorStep()
    st_m, st_s = stats["state_mean"], stats["state_std"]
    ac_m, ac_s = stats["action_mean"], stats["action_std"]
    img_h, img_w = stats["img_h"], stats["img_w"]

    wins, total = 0, 0
    for tid in range(suite.n_tasks):
        env = LiberoEnv(
            task_suite=suite,
            task_id=tid,
            task_suite_name="libero_spatial",
            obs_type="pixels_agent_pos",
            observation_width=256,
            observation_height=256,
        )
        tid_t = torch.tensor([tid], dtype=torch.long, device=device)
        for ep in range(eps_per_task):
            # 使用验证专用 init_state 偏移 (40 + ep)，与最终正式评测集 (0..9) 隔离！
            env.init_state_id = 40 + ep
            raw_obs, _ = env.reset(seed=900 + ep)
            f_u8, w_u8, s8 = format_live_libero_obs(raw_obs, proc, img_h, img_w)
            norm_hist = [(s8 - st_m) / st_s]

            step, ok = 0, False
            while step < max_steps:
                ft = torch.from_numpy(f_u8).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                wt = torch.from_numpy(w_u8).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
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
    parser = argparse.ArgumentParser(description="在官方 LIBERO-Spatial (10 任务) 上训练同一颗 12.17M LegoFlowPolicy")
    parser.add_argument("--data-dir", type=str, default="./data/libero_spatial_128x128")
    parser.add_argument("--backbone", type=str, default="convnext_pico.d1_in1k")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--save-path", type=str, default="./checkpoints/libero_spatial_lego_12m_best.pt")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    dataset = LiberoMmapDataset(args.data_dir, chunk_size=16)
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
        f"[LIBERO-LegoFlow] 设备={device}(bf16={use_bf16}) | 10-Task Multi-Task 总参数={policy.num_params_m():.2f}M (<15M!) | "
        f"frames={len(dataset)} (128x128, {len(loader)} steps/ep)",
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
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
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
            f"Epoch {epoch:02d}/{args.epochs} | FlowMSE={avg_loss:.4f} | lr={scheduler.get_last_lr()[1]:.6f} | elapsed={time.time()-t0:.0f}s",
            flush=True,
        )

        if (epoch % args.eval_every == 0) or (epoch == args.epochs):
            sr = online_eval_libero(ema_policy, stats, device, eps_per_task=2, exec_steps=5)
            print(f"  >>> [Online Val Ep {epoch:02d}] LIBERO-Spatial 10-Task (20-ep) Success = {sr:.1f}%", flush=True)
            if sr >= best_sr:
                best_sr = sr
                torch.save({
                    "arch": "legoflow_v4_libero",
                    "suite": "libero_spatial",
                    "backbone_name": args.backbone,
                    "d_model": args.d_model,
                    "nhead": args.nhead,
                    "num_layers": args.num_layers,
                    "history_steps": 4,
                    "state_step_dim": 16,
                    "action_dim": 7,
                    "chunk_size": 16,
                    "num_tasks": 10,
                    "epoch": epoch,
                    "val_sr": sr,
                    "stats": stats,
                    "state_dict": ema_policy.state_dict(),
                }, args.save_path)
                print(f"  >>> [Saved BEST] {args.save_path} (SR={sr:.1f}%)", flush=True)

            if sr >= 90.0 and epoch >= 24:
                print("  >>> [Early Stop] LIBERO-Spatial 10 任务在线成功率已达 >= 90.0%，提前完成训练！", flush=True)
                break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[LIBERO-LegoFlow Done] 耗时 {time.time()-t0:.1f}s | 峰值显存 {peak_mb:.1f} MB | Best Val SR = {best_sr:.1f}%", flush=True)


if __name__ == "__main__":
    main()
