import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .primitives import GatedDeltaNet, RMSNorm


class _NCMByteBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, resid_scale_std: float) -> None:
        super().__init__()
        self.norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)
        self.mixer = GatedDeltaNet(
            dim=cfg.d_byte,
            num_heads=cfg.byte_num_heads,
            head_dim=cfg.byte_head_dim,
            conv_kernel_size=cfg.conv_kernel_size,
            chunk_size=cfg.byte_chunk_size,
            resid_scale_std=resid_scale_std,
            eps=cfg.rms_norm_eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.mixer(self.norm(x))
        return x + h


class UpsideDownNCMDecoder(nn.Module):
    """Gradient-isolated streaming Gated DeltaNet byte renderer with Joint Boundary Prediction (JBP).

    Strictly enforces a hard stop-gradient (.detach()) on incoming concept states so byte
    reconstruction gradients NEVER propagate into the JEPA encoder or backbone.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        resid_std = 0.02 / (2.0 * cfg.ncm_num_layers) ** 0.5

        # Concept conditioning down-projection: D_model -> d_byte
        self.concept_proj = nn.Linear(cfg.d_model, cfg.d_byte, bias=False)
        self.concept_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)

        # Previous-byte embedding (256 raw UTF-8 bytes + 1 internal BOS index 256 for step 0)
        self.bos_id = cfg.vocab_size
        self.byte_emb = nn.Embedding(cfg.vocab_size + 1, cfg.d_byte)
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)

        # Learned fusion of previous byte + active chunk concept
        self.fuse_proj = nn.Linear(2 * cfg.d_byte, cfg.d_byte, bias=False)
        self.fuse_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)

        # Streaming causal Gated DeltaNet byte core
        self.blocks = nn.ModuleList(
            [_NCMByteBlock(cfg, resid_std) for _ in range(cfg.ncm_num_layers)]
        )
        self.out_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)

        # Dual output heads (256 raw UTF-8 bytes + 1 JBP termination logit)
        self.byte_head = nn.Linear(cfg.d_byte, cfg.vocab_size)
        self.jbp_head = nn.Linear(cfg.d_byte, 1)

        # Calibrate JBP bias to log-odds of target boundary rate (1 / target_compression_ratio)
        rate = 1.0 / cfg.target_compression_ratio
        jbp_bias = math.log(rate / (1.0 - rate))
        nn.init.constant_(self.jbp_head.bias, jbp_bias)

    def forward(
        self,
        concepts: torch.Tensor,
        byte_to_chunk: torch.Tensor,
        target_bytes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced byte rendering & JBP supervision behind unconditional stop-gradient.

        Args:
            concepts: (B, K_max, D_model) concept states from T_theta (hard-detached inside!)
            byte_to_chunk: (B, L) long chunk index owning each byte t (chunk-ending semantics)
            target_bytes: (B, L) long raw UTF-8 bytes in [0, 255]

        Returns:
            byte_logits: (B, L, 256) FP32
            jbp_logits: (B, L) FP32
        """
        # Unconditional hard stop-gradient barrier (Invariant 2)
        concepts_sg = concepts.detach()
        B, L = target_bytes.shape

        # Project concept vectors to byte conditioning width
        cond_chunks = self.concept_norm(self.concept_proj(concepts_sg))  # (B, K_max, d_byte)
        gather_idx = byte_to_chunk.unsqueeze(-1).expand(-1, -1, self.cfg.d_byte)
        active_cond = torch.gather(cond_chunks, dim=1, index=gather_idx)  # (B, L, d_byte)

        # Shift target bytes right by 1 with internal BOS for teacher forcing
        bos = torch.full((B, 1), self.bos_id, device=target_bytes.device, dtype=torch.long)
        prev_bytes = torch.cat([bos, target_bytes[:, :-1]], dim=1)
        prev_emb = self.byte_emb(prev_bytes)

        x = self.fuse_norm(self.fuse_proj(torch.cat([prev_emb, active_cond], dim=-1)))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)

        # Mandatory FP32 output logits
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            byte_logits = F.linear(x_f, self.byte_head.weight.float(), self.byte_head.bias.float())
            jbp_logits = F.linear(
                x_f, self.jbp_head.weight.float(), self.jbp_head.bias.float()
            ).squeeze(-1)
        return byte_logits, jbp_logits
