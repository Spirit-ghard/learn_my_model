from typing import Optional, Tuple
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.normalization import AdaLayerNormContinuous


class SpatialSoftmax2d(nn.Module):
    """积木 1B (Robomimic / Diffusion Policy 经典空间关键点层)：将特征图转为 K 个连续 2D 坐标 (x, y) ∈ [-1, 1]"""
    def __init__(self, in_channels: int, num_kp: int = 64):
        super().__init__()
        self.num_kp = num_kp
        self.proj = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, _, H, W = feat.shape
        prob = F.softmax(self.proj(feat).reshape(B, self.num_kp, -1) / self.log_temp.exp().clamp(1e-3, 10.0), dim=-1)
        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        return torch.matmul(prob, coords).reshape(B, self.num_kp * 2)


class LegoViewEncoder(nn.Module):
    """积木 1A (timm 轻量预训练骨干 + 多尺度融合)：支持任意输入分辨率 (SO-101 144x192 / LIBERO 128x128)"""
    def __init__(self, backbone_name: str = "convnext_pico.d1_in1k", d_model: int = 192, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True, out_indices=(1, 2))
        c1, c2 = self.backbone.feature_info.channels()  # convnext_pico: (128, 256)

        self.up_c2 = nn.Conv2d(c2, c1, kernel_size=1)
        self.fuse_hi = nn.Sequential(nn.Conv2d(c1 * 2, c1, 3, padding=1), nn.GroupNorm(8, c1), nn.GELU())
        self.spatial_softmax = SpatialSoftmax2d(c1, num_kp=64)
        self.kp_mlp = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 4 * d_model))

        self.down_hi = nn.Conv2d(c1, c1, 3, stride=2, padding=1)
        self.token_proj = nn.Sequential(nn.Conv2d(c1 + c2, d_model, 1), nn.GroupNorm(8, d_model), nn.GELU())

        # 可插值 2D 位置编码：无需手写正余弦公式，自动适配任意相机分辨率！
        self.pos_grid = nn.Parameter(torch.randn(1, d_model, 8, 8) * 0.02)
        self.kp_pos = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.view_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B = x_norm.shape[0]
        f1, f2 = self.backbone(x_norm)  # 8x 高分图 + 16x 语义图
        f_hi = self.fuse_hi(torch.cat([f1, F.interpolate(self.up_c2(f2), size=f1.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        kp_tokens = self.kp_mlp(self.spatial_softmax(f_hi)).view(B, 4, -1) + self.kp_pos
        grid = self.token_proj(torch.cat([self.down_hi(f_hi), f2], dim=1))
        pos = F.interpolate(self.pos_grid, size=grid.shape[-2:], mode="bilinear", align_corners=False)
        spatial_tokens = (grid + pos).flatten(2).transpose(1, 2)
        return torch.cat([kp_tokens, spatial_tokens], dim=1) + self.view_emb


class LegoFlowBlock(nn.Module):
    """积木 3 (diffusers AdaLayerNormContinuous + PyTorch MultiheadAttention 标准解码层)"""
    def __init__(self, d_model: int = 192, nhead: int = 6):
        super().__init__()
        self.norm1 = AdaLayerNormContinuous(d_model, d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.05, batch_first=True)
        self.norm2 = AdaLayerNormContinuous(d_model, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.05, batch_first=True)
        self.norm3 = AdaLayerNormContinuous(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(0.05), nn.Linear(d_model * 3, d_model))

    def forward(self, x: torch.Tensor, memory: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(x, t_emb)
        x = x + self.self_attn(h1, h1, h1, need_weights=False)[0]
        h2 = self.norm2(x, t_emb)
        x = x + self.cross_attn(h2, memory, memory, need_weights=False)[0]
        h3 = self.norm3(x, t_emb)
        x = x + self.mlp(h3)
        return x


class LegoFlowPolicy(nn.Module):
    """
    < 12M 纯开源积木策略 (LegoFlowPolicy, ~11.2M 参数，同时兼容 SO101-SpellLZY 与 LIBERO 多任务 Benchmark)：
      1. 视觉积木: timm 预训练 ConvNeXt-Pico (3.75M x 2) + SpatialSoftmax2d 亚像素关键点
      2. 条件积木: 4 帧本体状态历史 + nn.Embedding 多任务槽 (LIBERO 10/90 任务直通)
      3. 生成积木: diffusers 官方 Timesteps + AdaLayerNormContinuous + FlowMatchEulerDiscreteScheduler (4 层)
    """
    def __init__(
        self,
        backbone_name: str = "convnext_pico.d1_in1k",
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        history_steps: int = 4,
        state_step_dim: int = 12,
        action_dim: int = 6,
        chunk_size: int = 16,
        num_tasks: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.history_steps = history_steps
        self.state_step_dim = state_step_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.num_tasks = num_tasks

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.front_encoder = LegoViewEncoder(backbone_name, d_model, pretrained=pretrained)
        self.wrist_encoder = LegoViewEncoder(backbone_name, d_model, pretrained=pretrained)

        self.state_proj = nn.Sequential(nn.Linear(state_step_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.state_pos = nn.Parameter(torch.randn(1, history_steps, d_model) * 0.02)
        self.task_emb = nn.Embedding(num_tasks, d_model)
        self.mem_norm = nn.LayerNorm(d_model)

        self.time_proj = Timesteps(num_channels=d_model, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_emb = TimestepEmbedding(in_channels=d_model, time_embed_dim=d_model)
        self.act_in = nn.Linear(action_dim, d_model)
        self.act_pos = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.blocks = nn.ModuleList([LegoFlowBlock(d_model, nhead) for _ in range(num_layers)])
        self.out_norm = AdaLayerNormContinuous(d_model, d_model)
        self.vel_head = nn.Linear(d_model, action_dim)

        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)

    def encode_memory(self, front_img: torch.Tensor, wrist_img: torch.Tensor, state_hist: torch.Tensor, task_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = front_img.shape[0]
        tok_f = self.front_encoder((front_img - self.im_mean) / self.im_std)
        tok_w = self.wrist_encoder((wrist_img - self.im_mean) / self.im_std)
        tok_s = self.state_proj(state_hist) + self.state_pos
        if task_ids is None:
            task_ids = torch.zeros(B, dtype=torch.long, device=front_img.device)
        tok_t = self.task_emb(task_ids).unsqueeze(1)
        return self.mem_norm(torch.cat([tok_t, tok_s, tok_f, tok_w], dim=1))

    def predict_velocity(self, x_t: torch.Tensor, timestep_1000: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.act_in(x_t) + self.act_pos
        t_emb = self.time_emb(self.time_proj(timestep_1000).to(x.dtype))
        for blk in self.blocks:
            x = blk(x, memory, t_emb)
        return self.vel_head(self.out_norm(x, t_emb))

    def compute_loss(
        self,
        front_img: torch.Tensor,
        wrist_img: torch.Tensor,
        state_hist: torch.Tensor,
        action_chunk: torch.Tensor,
        action_weights: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """与 diffusers FlowMatchEulerDiscreteScheduler 完全对齐的流匹配训练损失"""
        B = front_img.shape[0]
        memory = self.encode_memory(front_img, wrist_img, state_hist, task_ids=task_ids)

        sigma = torch.sigmoid(torch.randn(B, device=front_img.device)).clamp(1e-4, 1.0 - 1e-4)
        noise = torch.randn_like(action_chunk)
        x_t = (1.0 - sigma.view(B, 1, 1)) * action_chunk + sigma.view(B, 1, 1) * noise
        target_v = noise - action_chunk  # dx/dsigma = noise - clean (对应 scheduler.step 从 sigma=1 积分到 0)

        pred_v = self.predict_velocity(x_t, sigma * 1000.0, memory)
        err = F.mse_loss(pred_v, target_v, reduction="none")
        return (err * action_weights).mean() if action_weights is not None else err.mean()

    @torch.no_grad()
    def sample_actions(
        self,
        front_img: torch.Tensor,
        wrist_img: torch.Tensor,
        state_hist: torch.Tensor,
        num_steps: int = 10,
        noise_scale: float = 0.25,
        task_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """视觉只编码 1 次，直接调用 diffusers FlowMatchEulerDiscreteScheduler 采样 16 步动作块"""
        B = front_img.shape[0]
        memory = self.encode_memory(front_img, wrist_img, state_hist, task_ids=task_ids)
        self.scheduler.set_timesteps(num_steps, device=front_img.device)

        x = torch.randn(B, self.chunk_size, self.action_dim, device=front_img.device, dtype=torch.float32) * noise_scale
        for t in self.scheduler.timesteps:
            t_batch = t.expand(B)
            v = self.predict_velocity(x, t_batch, memory).float()
            x = self.scheduler.step(v, t, x).prev_sample
        return x

    def num_params_m(self) -> float:
        return sum(p.numel() for p in self.parameters()) / 1e6
