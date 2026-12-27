import math
from typing import Optional, Tuple
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0 ** omega)
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
    return torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)


class SpatialSoftmax2d(nn.Module):
    """
    开源机器人策略经典积木 (Diffusion Policy / Robomimic)：
    将 (B, C, H, W) 特征图映射为 K 个亚像素级连续 2D 关键点坐标 (B, K*2) ∈ [-1, 1]，
    专门解决 7.6mm 细笔画与夹爪指尖的毫米级几何对齐问题。
    """
    def __init__(self, in_channels: int, num_kp: int = 64, temperature: float = 1.0):
        super().__init__()
        self.num_kp = num_kp
        self.proj = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(temperature), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, _, H, W = feat.shape
        heat = self.proj(feat)  # (B, K, H, W)
        temp = torch.exp(self.log_temp).clamp(min=1e-3, max=10.0)
        prob = F.softmax(heat.reshape(B, self.num_kp, -1) / temp, dim=-1)  # (B, K, H*W)

        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (H*W, 2)

        kp = torch.matmul(prob, coords)  # (B, K, 2)
        return kp.reshape(B, self.num_kp * 2)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class FlowDiTDecoderBlock(nn.Module):
    """
    带 AdaLN-Zero 时间步调制的 Diffusion/Flow Transformer 解码块：
    1. 时间调制 Self-Attention（建模 16 步动作块内部平滑物理协同）
    2. 时间调制 Cross-Attention（聚焦高分视觉特征 + SpatialSoftmax 关键点 + 历史状态）
    3. 时间调制 FFN
    """
    def __init__(self, d_model: int = 320, nhead: int = 8, dim_ff: int = 1280, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )

        # AdaLN-Zero: 输出 9 组 (shift, scale, gate)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, t_cond: torch.Tensor) -> torch.Tensor:
        params = self.adaLN(t_cond).unsqueeze(1).chunk(9, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = params

        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        sa_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x = x + g1 * sa_out

        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        ca_out, _ = self.cross_attn(h2, memory, memory, need_weights=False)
        x = x + g2 * ca_out

        h3 = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + g3 * self.ffn(h3)
        return x


class TimmViewTokenizer(nn.Module):
    """
    基于 timm 预训练 ConvNeXt-Tiny (ImageNet-22K, 纯 LayerNorm 零 BN 漂移) 的单视角高分编码器：
    融合 Stage-1 (8x, 18x24) 与 Stage-2 (16x, 9x12)：
    - keep_high_res=True (用于 wrist_cam): 输出 18x24=432 个高分空间 token + 4 个 SpatialSoftmax 亚像素坐标 token
    - keep_high_res=False (用于 front_cam): 输出 9x12=108 个多尺度融合 token + 4 个 SpatialSoftmax 亚像素坐标 token
    """
    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k",
        d_model: int = 320,
        num_kp: int = 64,
        keep_high_res: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        self.keep_high_res = keep_high_res
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2),
        )
        info = self.backbone.feature_info.channels()
        c1, c2 = info[0], info[1]  # ConvNeXt-Tiny: 192, 384

        # 在 18x24 高分特征上融合高层语义后提取 64 个亚像素 2D 关键点！
        self.up_c2 = nn.Conv2d(c2, c1, kernel_size=1)
        self.high_fuse = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1),
            nn.GroupNorm(8, c1),
            nn.GELU(),
        )
        self.spatial_softmax = SpatialSoftmax2d(c1, num_kp=num_kp)
        self.kp_to_tokens = nn.Sequential(
            nn.Linear(num_kp * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, 4 * d_model),
        )

        if keep_high_res:
            self.token_proj = nn.Sequential(
                nn.Conv2d(c1, d_model, kernel_size=1),
                nn.GroupNorm(8, d_model),
                nn.GELU(),
            )
        else:
            self.down_c1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)
            self.token_proj = nn.Sequential(
                nn.Conv2d(c1 + c2, d_model, kernel_size=1),
                nn.GroupNorm(8, d_model),
                nn.GELU(),
            )

        self.view_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.kp_pos = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.latent_proj = nn.Sequential(
            nn.Linear(num_kp * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_norm.shape[0]
        f1, f2 = self.backbone(x_norm)  # f1: (B, 192, 18, 24), f2: (B, 384, 9, 12)
        f2_up = F.interpolate(self.up_c2(f2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f_hi = self.high_fuse(torch.cat([f1, f2_up], dim=1))  # (B, 192, 18, 24)

        kp = self.spatial_softmax(f_hi)  # (B, 128) 精确亚像素 2D 关键点
        kp_tokens = self.kp_to_tokens(kp).view(B, 4, -1) + self.kp_pos

        if self.keep_high_res:
            grid_feat = self.token_proj(f_hi)  # (B, D, 18, 24)
        else:
            grid_feat = self.token_proj(torch.cat([self.down_c1(f_hi), f2], dim=1))  # (B, D, 9, 12)

        _, D, H, W = grid_feat.shape
        pos = build_2d_sincos_pos_embed(H, W, D, grid_feat.device).unsqueeze(0)
        spatial_tokens = grid_feat.flatten(2).transpose(1, 2) + pos
        all_tokens = torch.cat([kp_tokens, spatial_tokens], dim=1) + self.view_embed

        # 紧凑单向量表征 z_view，供 Roll-JEPA 隐空间未来预测使用
        pooled = grid_feat.mean(dim=(-2, -1))
        z_view = self.latent_proj(torch.cat([kp, pooled], dim=-1))
        return all_tokens, z_view


class LatentRollPredictor(nn.Module):
    """
    致敬 Roll-JEPA 的时间分块隐空间动作条件滚动预测器（仅训练期启用，推理 0 开销）：
    将 16 步专家动作分成 4 个短块 (4x4)，递推滚动更新视觉隐状态 z_t -> z_{t+16}。
    """
    def __init__(self, d_model: int = 320, action_dim: int = 6, block_steps: int = 4):
        super().__init__()
        self.block_steps = block_steps
        self.act_enc = nn.Sequential(
            nn.Linear(action_dim * block_steps, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.step_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, z_t: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        B, T, A = action_chunk.shape
        num_blocks = T // self.block_steps
        z = z_t
        for b in range(num_blocks):
            a_blk = action_chunk[:, b * self.block_steps : (b + 1) * self.block_steps].reshape(B, -1)
            a_emb = self.act_enc(a_blk)
            z = self.out_norm(z + self.step_mlp(torch.cat([z, a_emb], dim=-1)))
        return z


class RollFlowPolicy(nn.Module):
    """
    LIBERO-Ready 模块化具身策略 RollFlowPolicy：
    - 积木 1: 双独立 timm ConvNeXt-Tiny.fb_in22k 视觉编码器 + SpatialSoftmax2d 亚像素关键点 + 腕部 18x24 高分特征
    - 积木 2: 4 帧历史本体状态编码 + 多任务 Task ID 嵌入槽 (无缝兼容 LIBERO-40/90)
    - 积木 3: diffusers FlowMatchEulerDiscreteScheduler 条件流匹配 DiT 动作头 (消除 L1 多模态平均坍缩)
    - 积木 4: Roll-JEPA 动作分块隐空间未来预测器 (仅训练期启用，推理期零开销)
    """
    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k",
        d_model: int = 256,
        nhead: int = 8,
        num_dit_layers: int = 6,
        history_steps: int = 4,
        joint_dim: int = 6,
        action_dim: int = 6,
        chunk_size: int = 16,
        num_tasks: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()
        self.arch = "rollflow_convnext_dit_v3"
        self.backbone_name = backbone_name
        self.d_model = d_model
        self.history_steps = history_steps
        self.joint_dim = joint_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 双独立视觉骨干：均在 18x24 高分融合图上用 SpatialSoftmax 提取 64 个亚像素关键点 + 9x12 多尺度空间 token
        self.front_tokenizer = TimmViewTokenizer(
            backbone_name=backbone_name, d_model=d_model, num_kp=64, keep_high_res=False, pretrained=pretrained
        )
        self.wrist_tokenizer = TimmViewTokenizer(
            backbone_name=backbone_name, d_model=d_model, num_kp=64, keep_high_res=False, pretrained=pretrained
        )

        # 4 帧历史本体状态 (位置 + 相邻速度差分 -> 4 个时序状态 token)
        self.state_step_proj = nn.Sequential(
            nn.Linear(joint_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.state_time_pos = nn.Parameter(torch.randn(1, history_steps, d_model) * 0.02)

        # 多任务 / LIBERO 任务嵌入槽
        self.task_emb = nn.Embedding(num_tasks, d_model)
        self.memory_norm = nn.LayerNorm(d_model)

        # Flow Matching DiT 动作生成头
        self.act_in_proj = nn.Linear(action_dim, d_model)
        self.act_pos_emb = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.dit_blocks = nn.ModuleList([
            FlowDiTDecoderBlock(d_model=d_model, nhead=nhead, dim_ff=d_model * 4, dropout=0.05)
            for _ in range(num_dit_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.vel_head = nn.Linear(d_model, action_dim)

        # 开源 diffusers 流匹配调度器
        self.flow_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)

        # Roll-JEPA 训练期辅助模块（推理不调用）
        self.jepa_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.jepa_predictor = LatentRollPredictor(d_model=d_model, action_dim=action_dim, block_steps=4)

    def encode_observations(
        self,
        front_img: torch.Tensor,
        wrist_img: torch.Tensor,
        state_hist: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        state_hist: (B, H_steps, 12)  每步包含 [6 pos_norm, 6 vel_norm]
        返回: (memory_tokens, z_visual)
        """
        B = front_img.shape[0]
        f_norm = (front_img - self.im_mean) / self.im_std
        w_norm = (wrist_img - self.im_mean) / self.im_std

        tok_f, z_f = self.front_tokenizer(f_norm)  # (B, 112, D), (B, D)
        tok_w, z_w = self.wrist_tokenizer(w_norm)  # (B, 436, D), (B, D)
        tok_s = self.state_step_proj(state_hist) + self.state_time_pos  # (B, 4, D)

        if task_ids is None:
            task_ids = torch.zeros(B, dtype=torch.long, device=front_img.device)
        tok_task = self.task_emb(task_ids).unsqueeze(1)  # (B, 1, D)

        memory = self.memory_norm(torch.cat([tok_task, tok_s, tok_f, tok_w], dim=1))
        z_vis = self.jepa_fuse(torch.cat([z_f, z_w], dim=-1))
        return memory, z_vis

    @torch.no_grad()
    def encode_target_latent(self, front_img: torch.Tensor, wrist_img: torch.Tensor) -> torch.Tensor:
        f_norm = (front_img - self.im_mean) / self.im_std
        w_norm = (wrist_img - self.im_mean) / self.im_std
        _, z_f = self.front_tokenizer(f_norm)
        _, z_w = self.wrist_tokenizer(w_norm)
        return self.jepa_fuse(torch.cat([z_f, z_w], dim=-1))

    def predict_velocity(self, noisy_actions: torch.Tensor, t_cont: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.act_in_proj(noisy_actions) + self.act_pos_emb
        t_cond = self.time_mlp(t_cont)
        for blk in self.dit_blocks:
            x = blk(x, memory, t_cond)
        return self.vel_head(self.final_norm(x))

    def compute_loss(
        self,
        front_img: torch.Tensor,
        wrist_img: torch.Tensor,
        state_hist: torch.Tensor,
        action_chunk: torch.Tensor,
        joint_weights: torch.Tensor,
        future_front: Optional[torch.Tensor] = None,
        future_wrist: Optional[torch.Tensor] = None,
        ema_target_model: Optional["RollFlowPolicy"] = None,
        jepa_weight: float = 0.15,
    ) -> Tuple[torch.Tensor, dict]:
        B = front_img.shape[0]
        memory, z_t = self.encode_observations(front_img, wrist_img, state_hist)

        # 1. Conditional Flow Matching (Rectified Flow):
        #    x_t = (1 - t) * noise + t * action_chunk, 目标速度场 v* = action_chunk - noise
        #    采样 logit-normal 时间步分布 (SD3 / Pi0 标准技巧，集中学习中间关键过渡区)
        u = torch.randn(B, device=front_img.device)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)  # (B,) ∈ (0, 1)
        t_view = t.view(B, 1, 1)

        noise = torch.randn_like(action_chunk)
        x_t = (1.0 - t_view) * noise + t_view * action_chunk
        target_v = action_chunk - noise

        pred_v = self.predict_velocity(x_t, t, memory)
        flow_loss = (F.mse_loss(pred_v, target_v, reduction="none") * joint_weights).mean()

        # 2. Roll-JEPA 隐空间动作滚动预测辅助损失
        jepa_loss = torch.tensor(0.0, device=front_img.device)
        if (future_front is not None) and (ema_target_model is not None) and (jepa_weight > 0):
            with torch.no_grad():
                z_target = ema_target_model.encode_target_latent(future_front, future_wrist)
            z_pred = self.jepa_predictor(z_t, action_chunk)
            cos_loss = 1.0 - F.cosine_similarity(z_pred, z_target, dim=-1).mean()
            l1_lat = F.smooth_l1_loss(z_pred, z_target)
            jepa_loss = cos_loss + l1_lat

        total_loss = flow_loss + jepa_weight * jepa_loss
        return total_loss, {"flow": float(flow_loss.detach()), "jepa": float(jepa_loss.detach())}

    @torch.no_grad()
    def sample_actions(
        self,
        front_img: torch.Tensor,
        wrist_img: torch.Tensor,
        state_hist: torch.Tensor,
        num_steps: int = 8,
        noise_scale: float = 0.35,
        task_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        视觉骨干仅编码 1 次，随后用 Euler ODE 积分 num_steps 步生成清晰无折中的 16 步动作块！
        """
        B = front_img.shape[0]
        memory, _ = self.encode_observations(front_img, wrist_img, state_hist, task_ids=task_ids)

        x = torch.randn(B, self.chunk_size, self.action_dim, device=front_img.device, dtype=memory.dtype) * noise_scale
        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            t_curr = torch.full((B,), s * dt, device=front_img.device, dtype=torch.float32)
            v = self.predict_velocity(x, t_curr, memory)
            x = x + v * dt
        return x

    def num_params_m(self, inference_only: bool = True) -> float:
        total = sum(p.numel() for p in self.parameters())
        if inference_only:
            jepa_p = sum(p.numel() for p in self.jepa_fuse.parameters()) + sum(
                p.numel() for p in self.jepa_predictor.parameters()
            )
            return (total - jepa_p) / 1e6
        return total / 1e6
