import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from model import build_2d_sincos_pos_embed


class LZYPolicyV2(nn.Module):
    """
    SO101-SpellLZY 升级版开源积木策略 (~14.2M 参数)：
    1. 视觉积木：开源预训练 ResNet-34 (Stage1~3) + 多尺度特征融合 (layer2 8x 锐利笔画边缘 + layer3 16x 语义)；
    2. 冻结预训练 BatchNorm 统计量（防闭环分布漂移）；
    3. 融合与解码积木：PyTorch nn.TransformerEncoder(3L) + nn.TransformerDecoder(4L), d_model=256, nhead=8；
    4. 16 步 Action Chunking 输出（兼容 Receding Horizon 与 ACT Temporal Ensembling）。
    """
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 768,
        state_dim: int = 12,
        action_dim: int = 6,
        chunk_size: int = 16,
        pretrained: bool = True,
    ):
        super().__init__()
        self.arch = "resnet34_fpn_transformer_v2"
        self.d_model = d_model
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

        weights = "DEFAULT" if pretrained else None
        res = models.resnet34(weights=weights)
        self.stem_l2 = nn.Sequential(
            res.conv1, res.bn1, res.relu, res.maxpool,
            res.layer1, res.layer2,
        )  # 8x 下采样 -> (B, 128, 18, 24)
        self.layer3 = res.layer3  # 16x 下采样 -> (B, 256, 9, 12)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 多尺度融合投影：128 (layer2 细粒度边缘) + 256 (layer3 高层语义) -> d_model
        self.l2_down = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)
        self.input_proj = nn.Sequential(
            nn.Conv2d(128 + 256, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )

        self.cam_embed = nn.Parameter(torch.randn(2, 1, d_model) * 0.02)
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.state_pos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)

        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, action_dim),
        )

    def train(self, mode: bool = True):
        """始终冻结预训练 ResNet-34 骨干内所有 BatchNorm 统计量"""
        super().train(mode)
        for mod in (self.stem_l2, self.layer3):
            for m in mod.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def _encode_image_tokens(self, img: torch.Tensor, cam_idx: int) -> torch.Tensor:
        x = (img - self.im_mean) / self.im_std
        f2 = self.stem_l2(x)              # (B, 128, 18, 24)
        f3 = self.layer3(f2)              # (B, 256, 9, 12)
        fused = torch.cat([self.l2_down(f2), f3], dim=1)  # (B, 384, 9, 12)
        feat = self.input_proj(fused)     # (B, D, 9, 12)
        B, D, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(H, W, D, feat.device).unsqueeze(0)
        return tokens + pos + self.cam_embed[cam_idx]

    def forward(self, front_img: torch.Tensor, wrist_img: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = front_img.shape[0]
        tok_front = self._encode_image_tokens(front_img, cam_idx=0)
        tok_wrist = self._encode_image_tokens(wrist_img, cam_idx=1)
        tok_state = self.state_proj(state).unsqueeze(1) + self.state_pos

        src = torch.cat([tok_state, tok_front, tok_wrist], dim=1)
        memory = self.transformer_encoder(src)

        queries = self.action_queries.expand(B, -1, -1)
        dec_out = self.transformer_decoder(queries, memory)
        return self.action_head(dec_out)

    def compute_loss(self, front_img, wrist_img, state, action_chunk, joint_weights) -> torch.Tensor:
        pred = self.forward(front_img, wrist_img, state)
        return (F.l1_loss(pred, action_chunk, reduction="none") * joint_weights).mean()

    def num_params_m(self) -> float:
        return sum(p.numel() for p in self.parameters()) / 1e6
