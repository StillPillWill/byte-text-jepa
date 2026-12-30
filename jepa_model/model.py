import copy
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .backbone import MultiHorizonHead, Qwen4HybridBackbone
from .config import ModelConfig
from .hnet_frontend import ChunkOutput, HNetByteFrontEnd
from .ncm_decoder import UpsideDownNCMDecoder


@dataclass
class JEPAForwardOutput:
    chunk_out: ChunkOutput
    h_online: torch.Tensor  # (B, K_max, D_model) online causal concept states
    y_target: torch.Tensor  # (B, K_max, D_model) stop-grad full-context EMA target states
    preds_by_horizon: Dict[int, torch.Tensor]  # horizon n -> predicted y_{k+n} at index k


class ByteTextJEPA(nn.Module):
    """Unified Byte-Level Causal Text-JEPA (v0.1 Stability Prototype)."""

    def __init__(self, cfg: ModelConfig, include_ncm: bool = True) -> None:
        super().__init__()
        self.cfg = cfg

        # Online latent core
        self.byte_frontend = HNetByteFrontEnd(cfg)
        self.backbone = Qwen4HybridBackbone(cfg)
        self.horizon_head = MultiHorizonHead(cfg)

        # Full-context causal EMA target (stop-gradient, exact copy of online frontend + backbone)
        self.ema_frontend = copy.deepcopy(self.byte_frontend)
        self.ema_backbone = copy.deepcopy(self.backbone)
        for p in self.ema_frontend.parameters():
            p.requires_grad_(False)
        for p in self.ema_backbone.parameters():
            p.requires_grad_(False)

        # Optional decoupled Phase 2 / online diagnostic stop-grad NCM byte renderer
        self.ncm_decoder: Optional[UpsideDownNCMDecoder] = (
            UpsideDownNCMDecoder(cfg) if include_ncm else None
        )

    def core_parameters(self):
        """Parameters belonging strictly to the Phase 1 JEPA core (excludes EMA and NCM probe)."""
        for m in (self.byte_frontend, self.backbone, self.horizon_head):
            yield from m.parameters()

    def ncm_parameters(self):
        """Parameters belonging strictly to the stop-grad NCM byte renderer."""
        if self.ncm_decoder is not None:
            yield from self.ncm_decoder.parameters()

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
        """Exponential moving average update of target frontend and backbone."""
        for p_ema, p_on in zip(self.ema_frontend.parameters(), self.byte_frontend.parameters()):
            p_ema.data.lerp_(p_on.data, 1.0 - decay)
        for p_ema, p_on in zip(self.ema_backbone.parameters(), self.backbone.parameters()):
            p_ema.data.lerp_(p_on.data, 1.0 - decay)

    def forward(
        self,
        byte_ids: torch.Tensor,
        horizons: List[int],
    ) -> JEPAForwardOutput:
        # 1. Online dynamic byte-to-chunk compression
        chunk_out = self.byte_frontend(byte_ids)

        # 2. Online causal Qwen 4-style 3:1 hybrid backbone
        h_online = self.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)

        # 3. Full-context causal EMA target using exact online boundary positions (1-to-1 alignment)
        with torch.no_grad():
            u_ema = self.ema_frontend.encode_with_fixed_boundaries(
                byte_ids,
                chunk_end_indices=chunk_out.chunk_end_indices,
                valid_mask=chunk_out.valid_mask,
            )
            y_target = self.ema_backbone(u_ema, valid_mask=chunk_out.valid_mask)

        # 4. Multi-horizon residual-delta predictions
        preds_by_horizon: Dict[int, torch.Tensor] = {}
        K_max = h_online.shape[1]
        for n in horizons:
            if n < K_max:
                preds_by_horizon[n] = self.horizon_head(h_online[:, :-n, :], horizon=n)

        return JEPAForwardOutput(
            chunk_out=chunk_out,
            h_online=h_online,
            y_target=y_target,
            preds_by_horizon=preds_by_horizon,
        )

    def count_parameters(self) -> Dict[str, int]:
        def _n(m: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        return {
            "byte_frontend": _n(self.byte_frontend),
            "backbone": _n(self.backbone),
            "horizon_head": _n(self.horizon_head),
            "core_total": _n(self.byte_frontend) + _n(self.backbone) + _n(self.horizon_head),
            "ncm_decoder": _n(self.ncm_decoder),
        }
