import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .backbone import MultiHorizonHead, Qwen4HybridBackbone
from .config import ModelConfig
from .hnet_frontend import ChunkOutput, HNetByteFrontEnd
from .ncm_decoder import StopGradByteProbe


@dataclass
class JEPAForwardOutput:
    chunk_out: ChunkOutput
    h_online: torch.Tensor  # (B, K_max, D_model) online causal chunk concept states
    h_blocks: torch.Tensor  # (B, M, D_model) strictly causal summary per block i=0..M-1
    y_future_blocks: torch.Tensor  # (B, M-1, D_model) ZERO-OVERLAP EMA targets for blocks j=1..M-1
    preds_by_pair: Dict[Tuple[int, int], torch.Tensor]  # (i, j) with i < j -> predicted y^{(j)}
    temperature: torch.Tensor  # scalar bounded contrastive temperature in [temp_min, temp_max]
    num_blocks: int
    block_len_bytes: int


class ByteTextJEPA(nn.Module):
    """Zero-Overlap Multi-Block Byte-Level Causal Text-JEPA.

    Splits each byte window (B, L) into M contiguous blocks [B_0, ..., B_{M-1}]:
      1. Online causal model (byte_frontend + backbone) runs over the FULL L bytes in one pass.
         Block summary h^{(i)} aggregates chunks strictly within block i (causal history B_0..B_i).
      2. EMA target model (ema_frontend + ema_backbone, stop-grad) encodes each future block
         B_1..B_{M-1} INDEPENDENTLY from fresh zero state (ZERO byte overlap with B_0..B_i!).
      3. Multi-horizon head predicts unseen future block y^{(j)} from h^{(i)} across all pairs i < j.
    """

    def __init__(self, cfg: ModelConfig, include_ncm: bool = True) -> None:
        super().__init__()
        self.cfg = cfg

        # Online latent core
        self.byte_frontend = HNetByteFrontEnd(cfg)
        self.backbone = Qwen4HybridBackbone(cfg)
        self.horizon_head = MultiHorizonHead(cfg)

        # Learnable bounded contrastive temperature for zero-overlap multi-block InfoNCE
        self.log_temp = nn.Parameter(torch.tensor(math.log(cfg.temp_init), dtype=torch.float32))

        # EMA target (stop-gradient, exact copy of online frontend + backbone)
        self.ema_frontend = copy.deepcopy(self.byte_frontend)
        self.ema_backbone = copy.deepcopy(self.backbone)
        for p in self.ema_frontend.parameters():
            p.requires_grad_(False)
        for p in self.ema_backbone.parameters():
            p.requires_grad_(False)

        # Optional Phase 1 read-only stop-grad diagnostic byte probes (ZERO grad into core)
        self.ncm_decoder: Optional[StopGradByteProbe] = (
            StopGradByteProbe(cfg) if include_ncm else None
        )
        self.future_probe: Optional[StopGradByteProbe] = (
            StopGradByteProbe(cfg) if include_ncm else None
        )

    def core_parameters(self):
        """Parameters belonging strictly to the Phase 1 JEPA core (excludes EMA and probes)."""
        for m in (self.byte_frontend, self.backbone, self.horizon_head):
            yield from m.parameters()
        yield self.log_temp

    def ncm_parameters(self):
        """Parameters belonging strictly to the stop-grad diagnostic probes."""
        if self.ncm_decoder is not None:
            yield from self.ncm_decoder.parameters()
        if self.future_probe is not None:
            yield from self.future_probe.parameters()

    def get_temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp.float()).clamp(min=self.cfg.temp_min, max=self.cfg.temp_max)

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
        for p_ema, p_on in zip(self.ema_frontend.parameters(), self.byte_frontend.parameters()):
            p_ema.data.lerp_(p_on.data, 1.0 - decay)
        for p_ema, p_on in zip(self.ema_backbone.parameters(), self.backbone.parameters()):
            p_ema.data.lerp_(p_on.data, 1.0 - decay)

    @staticmethod
    def _pool_causal_blocks(
        h_online: torch.Tensor,
        chunk_end_indices: torch.Tensor,
        valid_mask: torch.Tensor,
        num_blocks: int,
        block_len: int,
    ) -> torch.Tensor:
        """Pool online chunk states into M strictly causal block summaries (B, M, D).

        For block i covering bytes [i*block_len, (i+1)*block_len):
          - Averages all valid chunks whose chunk_end_index t_k falls in [i*block_len, (i+1)*block_len).
          - If a sequence had zero chunk boundaries inside block i, falls back to the latest valid
            chunk with t_k < (i+1)*block_len (guaranteed 100% strictly causal!).
        """
        B, K, D = h_online.shape
        device = h_online.device
        block_vecs: List[torch.Tensor] = []

        for i in range(num_blocks):
            lo = i * block_len
            hi = (i + 1) * block_len
            in_block = valid_mask & (chunk_end_indices >= lo) & (chunk_end_indices < hi)  # (B, K)
            counts = in_block.float().sum(dim=1, keepdim=True)  # (B, 1)

            # Fallback mask: latest valid chunk strictly before hi (still 100% causal!)
            before_hi = valid_mask & (chunk_end_indices < hi)
            # Pick index of last True in before_hi (or 0 if none)
            pos_idx = torch.arange(K, device=device).unsqueeze(0).expand(B, K)
            masked_pos = torch.where(before_hi, pos_idx, torch.full_like(pos_idx, -1))
            last_idx = masked_pos.max(dim=1).values.clamp(min=0)  # (B,)
            fallback_vec = h_online[torch.arange(B, device=device), last_idx]  # (B, D)

            mean_vec = (h_online * in_block.unsqueeze(-1).to(h_online.dtype)).sum(dim=1) / counts.clamp(
                min=1.0
            ).to(h_online.dtype)
            has_any = counts > 0.5
            block_vecs.append(torch.where(has_any, mean_vec, fallback_vec))

        return torch.stack(block_vecs, dim=1)  # (B, M, D)

    def forward(
        self,
        byte_ids: torch.Tensor,
        horizons: Optional[List[int]] = None,
    ) -> JEPAForwardOutput:
        B, L = byte_ids.shape
        M = self.cfg.num_blocks
        block_len = L // M
        assert block_len >= 16, f"Sequence length {L} too short for {M} blocks"
        L_use = M * block_len
        if L_use != L:
            byte_ids = byte_ids[:, :L_use]

        # 1. Online causal forward pass over the full L_use bytes
        chunk_out = self.byte_frontend(byte_ids)
        h_online = self.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)
        h_blocks = self._pool_causal_blocks(
            h_online,
            chunk_out.chunk_end_indices,
            chunk_out.valid_mask,
            num_blocks=M,
            block_len=block_len,
        )  # (B, M, D)

        # 2. ZERO-OVERLAP target pass: encode each future block j=1..M-1 from FRESH ZERO STATE!
        # Shape: ((M-1)*B, block_len) -> zero bytes shared with blocks 0..j-1!
        future_slices = [byte_ids[:, j * block_len : (j + 1) * block_len] for j in range(1, M)]
        future_bytes = torch.cat(future_slices, dim=0)  # ((M-1)*B, block_len)

        if self.cfg.use_ema_target:
            with torch.no_grad():
                tgt_chunk_out = self.ema_frontend(future_bytes)
                tgt_h = self.ema_backbone(tgt_chunk_out.chunks, valid_mask=tgt_chunk_out.valid_mask)
                tgt_v = tgt_chunk_out.valid_mask.float().unsqueeze(-1)
                tgt_pooled = (tgt_h.float() * tgt_v).sum(dim=1) / tgt_v.sum(dim=1).clamp(min=1.0)
                y_future_blocks = tgt_pooled.view(M - 1, B, self.cfg.d_model).transpose(0, 1).to(h_online.dtype)
        else:
            # Siamese zero-lag encoding: gradients flow into BOTH prefix context and unseen future blocks
            # (symmetric InfoNCE + zero byte overlap prevents collapse with zero EMA lag!)
            tgt_chunk_out = self.byte_frontend(future_bytes)
            tgt_h = self.backbone(tgt_chunk_out.chunks, valid_mask=tgt_chunk_out.valid_mask)
            tgt_v = tgt_chunk_out.valid_mask.float().unsqueeze(-1)
            tgt_pooled = (tgt_h.float() * tgt_v).sum(dim=1) / tgt_v.sum(dim=1).clamp(min=1.0)
            y_future_blocks = tgt_pooled.view(M - 1, B, self.cfg.d_model).transpose(0, 1).to(h_online.dtype)

        # 3. Multi-horizon predictions for all strictly causal zero-overlap pairs (i, j) with 0 <= i < j < M
        allowed_h = set(horizons) if horizons is not None else None
        preds_by_pair: Dict[Tuple[int, int], torch.Tensor] = {}
        for i in range(M - 1):
            h_i = h_blocks[:, i : i + 1, :]  # (B, 1, D)
            for j in range(i + 1, M):
                gap = j - i
                if allowed_h is not None and gap not in allowed_h:
                    continue
                preds_by_pair[(i, j)] = self.horizon_head(h_i, horizon=gap).squeeze(1)  # (B, D)

        return JEPAForwardOutput(
            chunk_out=chunk_out,
            h_online=h_online,
            h_blocks=h_blocks,
            y_future_blocks=y_future_blocks,
            preds_by_pair=preds_by_pair,
            temperature=self.get_temperature(),
            num_blocks=M,
            block_len_bytes=block_len,
        )

    def count_parameters(self) -> Dict[str, int]:
        def _n(m: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        return {
            "byte_frontend": _n(self.byte_frontend),
            "backbone": _n(self.backbone),
            "horizon_head": _n(self.horizon_head),
            "core_total": _n(self.byte_frontend) + _n(self.backbone) + _n(self.horizon_head) + 1,
            "ncm_probes": _n(self.ncm_decoder) + _n(self.future_probe),
        }
