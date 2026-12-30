import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .primitives import GatedDeltaNet, QSAAttention, RMSNorm, SwiGLU


class HybridBlock(nn.Module):
    """Single backbone layer: either Gated DeltaNet (3/4 layers) or QSA (1/4 layers) + dense SwiGLU."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_qsa = ((layer_idx + 1) % 4 == 0)
        resid_std = 0.02 / (2.0 * cfg.num_layers) ** 0.5

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if self.is_qsa:
            self.mixer = QSAAttention(
                dim=cfg.d_model,
                num_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                block_size=cfg.qsa_block_size,
                top_blocks=cfg.qsa_top_blocks,
                rope_theta=cfg.rope_theta,
                resid_scale_std=resid_std,
                eps=cfg.rms_norm_eps,
            )
        else:
            self.mixer = GatedDeltaNet(
                dim=cfg.d_model,
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                conv_kernel_size=cfg.conv_kernel_size,
                chunk_size=cfg.backbone_chunk_size,
                resid_scale_std=resid_std,
                eps=cfg.rms_norm_eps,
            )

        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden, resid_scale_std=resid_std)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed = self.attn_norm(x)
        if self.is_qsa:
            h = self.mixer(normed, valid_mask=valid_mask)
        else:
            h, _ = self.mixer(normed, valid_mask=valid_mask)
        x = x + h

        x = x + self.ffn(self.ffn_norm(x))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class Qwen4HybridBackbone(nn.Module):
    """Dense Qwen 4-style 3:1 causal hybrid backbone (3x Gated DeltaNet + 1x QSA, dense SwiGLU)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(
            [HybridBlock(cfg, layer_idx=i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def forward(
        self,
        chunks: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = chunks
        for layer in self.layers:
            x = layer(x, valid_mask=valid_mask)
        x = self.final_norm(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class MultiHorizonHead(nn.Module):
    """Lightweight horizon-conditioned residual-delta head: (h_k, n) -> predicted delta (y_{k+n} - h_k)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        half_freq = cfg.horizon_emb_dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(100.0), half_freq, dtype=torch.float32)
        )
        self.register_buffer("freqs", freqs, persistent=False)

        self.horizon_mlp = nn.Sequential(
            nn.Linear(cfg.horizon_emb_dim, cfg.horizon_emb_dim),
            nn.GELU(),
            nn.Linear(cfg.horizon_emb_dim, cfg.horizon_emb_dim),
        )

        self.net = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.horizon_emb_dim, cfg.horizon_hidden_dim),
            nn.GELU(),
            RMSNorm(cfg.horizon_hidden_dim, eps=cfg.rms_norm_eps),
            nn.Linear(cfg.horizon_hidden_dim, cfg.d_model),
        )
        # Small init on final delta projection so initial prediction starts near h_k
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def encode_horizon(self, horizon: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        log_h = math.log(float(horizon) + 1.0)
        angles = log_h * self.freqs.to(device=device)
        sin_cos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (H_emb,)
        return self.horizon_mlp(sin_cos.to(dtype))

    def forward(self, h: torch.Tensor, horizon: int) -> torch.Tensor:
        """Predict y_{k+horizon} = h_k + delta(h_k, horizon)."""
        B, K, _ = h.shape
        h_emb = self.encode_horizon(horizon, h.device, h.dtype)  # (H_emb,)
        h_emb = h_emb.view(1, 1, -1).expand(B, K, -1)
        delta = self.net(torch.cat([h, h_emb], dim=-1))
        return h + delta
