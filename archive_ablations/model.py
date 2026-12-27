import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    """标准 2D 正弦位置编码 (H*W, dim)"""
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


class MiniMyModelPolicy(nn.Module):
    """
    mini_my_model (5.05M 参数)：
    1. 共享开源预训练 ResNet-18（截断到 layer3，144x192 输入下保留 9x12=108 个空间 token）；
    2. 冻结骨干 BatchNorm 统计量（杜绝训练/推理 BN 漂移）；
    3. PyTorch 官方 nn.TransformerEncoder(2L) + nn.TransformerDecoder(3L) + 16 个可学习 Action Queries。
    """
    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        state_dim: int = 12,
        action_dim: int = 6,
        chunk_size: int = 16,
        pretrained: bool = True,
    ):
        super().__init__()
        self.encoder_type = "mini_my_model"
        self.head_type = "transformer"
        self.d_model = d_model
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

        weights = "DEFAULT" if pretrained else None
        res = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(
            res.conv1, res.bn1, res.relu, res.maxpool,
            res.layer1, res.layer2, res.layer3,
        )
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.input_proj = nn.Conv2d(256, d_model, kernel_size=1)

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
        self.action_head = nn.Linear(d_model, action_dim)

    def train(self, mode: bool = True):
        """保持预训练骨干里的 BatchNorm 处于 eval 冻结状态"""
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def _encode_image_tokens(self, img: torch.Tensor, cam_idx: int) -> torch.Tensor:
        x = (img - self.im_mean) / self.im_std
        feat = self.input_proj(self.backbone(x))  # (B, d_model, 9, 12)
        B, D, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 108, d_model)
        pos = build_2d_sincos_pos_embed(H, W, D, feat.device).unsqueeze(0)
        return tokens + pos + self.cam_embed[cam_idx]

    def forward(self, front_img: torch.Tensor, wrist_img: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = front_img.shape[0]
        tok_front = self._encode_image_tokens(front_img, cam_idx=0)        # (B, 108, D)
        tok_wrist = self._encode_image_tokens(wrist_img, cam_idx=1)        # (B, 108, D)
        tok_state = self.state_proj(state).unsqueeze(1) + self.state_pos   # (B, 1, D)

        src = torch.cat([tok_state, tok_front, tok_wrist], dim=1)          # (B, 217, D)
        memory = self.transformer_encoder(src)

        queries = self.action_queries.expand(B, -1, -1)                    # (B, 16, D)
        dec_out = self.transformer_decoder(queries, memory)                # (B, 16, D)
        return self.action_head(dec_out)                                   # (B, 16, 6)

    def compute_loss(self, front_img, wrist_img, state, action_chunk, joint_weights) -> torch.Tensor:
        pred = self.forward(front_img, wrist_img, state)
        return (F.l1_loss(pred, action_chunk, reduction="none") * joint_weights).mean()

    def num_params_m(self) -> float:
        return sum(p.numel() for p in self.parameters()) / 1e6
