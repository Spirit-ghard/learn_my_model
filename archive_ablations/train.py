import argparse
import copy
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SO101Dataset
from model import MiniMyModelPolicy


def random_shift_and_jitter(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """GPU 向量化随机平移 ±pad 像素 + 亮度与轻色偏抖动"""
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
    bright = torch.empty(B, 1, 1, 1, device=img.device).uniform_(0.82, 1.18)
    tint = torch.empty(B, 3, 1, 1, device=img.device).uniform_(0.95, 1.05)
    return torch.clamp(out * bright * tint, 0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser(description="SO-101 mini_my_model 训练脚本")
    parser.add_argument("--data-dir", type=str, default="./data/so101_sim_blue_cube")
    parser.add_argument("--img-h", type=int, default=144)
    parser.add_argument("--img-w", type=int, default=192)
    parser.add_argument("--cache-path", type=str, default="./data/so101_blue_cube_200ep_144x192.npz")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--save-path", type=str, default="./checkpoints/mini_my_model.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train] 使用设备: {device} (bf16={use_bf16})")

    dataset = SO101Dataset(
        args.data_dir,
        cache_path=args.cache_path,
        chunk_size=args.chunk_size,
        img_h=args.img_h,
        img_w=args.img_w,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if os.name == "nt" else 2,
        pin_memory=(device.type == "cuda"),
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
    print(f"[Model] mini_my_model | chunk_size={args.chunk_size} | 参数量={policy.num_params_m():.2f}M | aug={not args.no_aug}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    joint_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.5], device=device).view(1, 1, 6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        policy.train()
        total_loss = 0.0
        for front, wrist, state, action_chunk in loader:
            front = front.to(device, non_blocking=True)
            wrist = wrist.to(device, non_blocking=True)
            state = state.to(device, non_blocking=True)
            action_chunk = action_chunk.to(device, non_blocking=True)

            if not args.no_aug:
                front = random_shift_and_jitter(front, pad=4)
                wrist = random_shift_and_jitter(wrist, pad=4)
                state = state + torch.randn_like(state) * 0.02

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = policy.compute_loss(front, wrist, state, action_chunk, joint_weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_policy, policy, decay=0.995)

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} | Loss = {avg_loss:.4f} | lr = {scheduler.get_last_lr()[0]:.6f}", flush=True)

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[Done] 训练完成！耗时 {time.time() - t0:.1f}s | 峰值显存 {peak_vram:.1f} MB")

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save({
        "encoder_type": "mini_my_model",
        "head_type": "transformer",
        "state_dim": 12,
        "chunk_size": args.chunk_size,
        "stats": dataset.stats(),
        "state_dict": ema_policy.state_dict(),
    }, args.save_path)
    print(f"[Saved] EMA 模型已保存至: {args.save_path}")


if __name__ == "__main__":
    main()
