from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .primitives import GatedDeltaNet, RMSNorm


@dataclass
class ChunkOutput:
    """Outputs from the H-Net dynamic byte front-end (chunk-ending semantics)."""

    chunks: torch.Tensor  # (B, K_max, D_model) packed chunk vectors
    valid_mask: torch.Tensor  # (B, K_max) bool mask for real chunks vs right-padding
    boundary_probs: torch.Tensor  # (B, L) FP32 continuous router boundary probabilities
    boundary_mask: torch.Tensor  # (B, L) bool binary boundary decisions (chunk-ending)
    chunk_end_indices: torch.Tensor  # (B, K_max) long byte indices t_k (0 on padded slots)
    byte_to_chunk: torch.Tensor  # (B, L) long chunk index k in [0, K_max-1] owning byte t
    chunk_counts: torch.Tensor  # (B,) long number of chunks K_b per sequence


class _ByteDeltaBlock(nn.Module):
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


class HNetByteFrontEnd(nn.Module):
    """H-Net dynamic byte-to-chunk compressor using Gated DeltaNet and chunk-ending semantics.

    A boundary decision b_t = 1 at byte t_k TERMINATES chunk k = (t_{k-1}, t_k].
    Because the byte mixer is strictly causal, the vector extracted at t_k genuinely
    summarizes chunk k's bytes (t_{k-1}, t_k].
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        resid_std = 0.02 / (2.0 * cfg.byte_num_layers) ** 0.5

        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [_ByteDeltaBlock(cfg, resid_std) for _ in range(cfg.byte_num_layers)]
        )
        self.out_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)

        # Dynamic cosine-similarity router (variance-preserving random init; NEVER identity)
        self.router_q = nn.Linear(cfg.d_byte, cfg.d_byte, bias=False)
        self.router_k = nn.Linear(cfg.d_byte, cfg.d_byte, bias=False)
        nn.init.xavier_uniform_(self.router_q.weight)
        nn.init.xavier_uniform_(self.router_k.weight)

        # Biased nonlinear entry projection to D_model (breaks RMSNorm homogeneity so STE passes gradients)
        self.chunk_proj = nn.Linear(cfg.d_byte, cfg.d_model, bias=True)
        bound = 1.0 / (cfg.d_model ** 0.5)
        nn.init.uniform_(self.chunk_proj.bias, -bound, bound)

    def _encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        x = self.byte_emb(byte_ids)
        for blk in self.blocks:
            x = blk(x)
        return self.out_norm(x)

    def _route_bytes(self, h_byte: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute chunk-ending boundary probabilities and binary decisions in FP32.

        Chunk-ending semantics:
            - At position t < L-1, cosine similarity between h_t and h_{t-1} (or h_{t+1}? Wait:
              strictly causal! Only depends on bytes <= t: q_t vs k_{t-1}).
            - Specifically: if byte t is a sudden transition from byte t-1 (low cosine sim),
              or for chunk-ending: we emit a boundary at t when p_t >= 0.5, and force the
              final byte t = L-1 to b_{L-1} = 1 so no trailing bytes are ever dropped.
        """
        B, L, _ = h_byte.shape
        with torch.amp.autocast(device_type=h_byte.device.type, enabled=False):
            h_f = h_byte.float()
            q = F.normalize(F.linear(h_f, self.router_q.weight.float()), p=2, dim=-1, eps=1e-6)
            k = F.normalize(F.linear(h_f, self.router_k.weight.float()), p=2, dim=-1, eps=1e-6)

            # Strictly causal adjacent cosine similarity: sim_t = q_t . k_{t-1} for t >= 1
            sim = torch.zeros(B, L, device=h_byte.device, dtype=torch.float32)
            if L > 1:
                sim[:, 1:] = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
            # Convert similarity in [-1, 1] -> boundary prob in [0, 1] (opposite -> 1, identical -> 0)
            p = 0.5 * (1.0 - sim)
            p = p.clamp(1e-6, 1.0 - 1e-6)

            # Force the very last byte of each sequence to close the final chunk
            b = p >= 0.5
            b[:, -1] = True
            # Keep p differentiable at t < L-1; set final slot p to 1.0 cleanly
            p_final = p.clone()
            p_final[:, -1] = 1.0
            return p_final, b

    def _pack_chunks(
        self,
        h_byte: torch.Tensor,
        p: torch.Tensor,
        b: torch.Tensor,
        use_ste: bool = True,
    ) -> ChunkOutput:
        """Pack chunk-ending byte states into dense (B, K_max, D_model) tensors with STE confidence."""
        B, L, _ = h_byte.shape
        device = h_byte.device

        # Chunk ownership for each byte t under chunk-ending semantics:
        # Chunk k ends at boundary t_k, so byte t belongs to chunk = number of PRIOR boundaries strictly before t.
        # Example: b = [0, 0, 1, 0, 1] -> prior_b = [0, 0, 0, 1, 1] -> chunk 0 = {0,1,2}, chunk 1 = {3,4}.
        prior_b = F.pad(b[:, :-1].long(), (1, 0), value=0)
        byte_to_chunk = prior_b.cumsum(dim=-1)  # (B, L) in [0, K_b - 1]
        chunk_counts = b.long().sum(dim=-1)  # (B,) >= 1 because b[:, -1] = True
        K_max = int(chunk_counts.max().item())

        # Per-byte routing confidence: p_t on boundary bytes, (1 - p_t) on interior bytes
        byte_conf = torch.where(b, p, 1.0 - p)  # (B, L) FP32

        # Average routing confidence over all bytes belonging to chunk k (so BOTH boundary & non-boundary bytes get task gradients!)
        chunk_conf_sum = torch.zeros(B, K_max, device=device, dtype=torch.float32)
        chunk_len = torch.zeros(B, K_max, device=device, dtype=torch.float32)
        chunk_conf_sum.scatter_add_(1, byte_to_chunk, byte_conf)
        chunk_len.scatter_add_(1, byte_to_chunk, torch.ones_like(byte_conf))
        chunk_conf = chunk_conf_sum / chunk_len.clamp(min=1.0)  # (B, K_max) FP32

        # Gather chunk-ending byte indices t_k and states h_byte[t_k]
        # Build dense index tensor (B, K_max)
        chunk_end_indices = torch.zeros(B, K_max, device=device, dtype=torch.long)
        valid_mask = (
            torch.arange(K_max, device=device).unsqueeze(0) < chunk_counts.unsqueeze(1)
        )
        # Vectorized scatter of boundary byte indices into (B, K_max)
        b_positions = torch.nonzero(b, as_tuple=False)  # (total_chunks, 2): [batch_idx, byte_idx]
        b_batch = b_positions[:, 0]
        b_byte = b_positions[:, 1]
        b_chunk_id = byte_to_chunk[b_batch, b_byte]
        chunk_end_indices[b_batch, b_chunk_id] = b_byte

        gather_idx = chunk_end_indices.unsqueeze(-1).expand(-1, -1, self.cfg.d_byte)
        selected = torch.gather(h_byte, dim=1, index=gather_idx)  # (B, K_max, d_byte)

        if use_ste:
            # Forward value is identically 1.0; backward derivative equals d(chunk_conf)
            c_ste = (1.0 + chunk_conf - chunk_conf.detach()).to(selected.dtype)
            selected = selected * c_ste.unsqueeze(-1)

        # Biased nonlinear entry projection (breaks scale-invariance before backbone RMSNorm)
        chunks = F.gelu(self.chunk_proj(selected))
        chunks = chunks * valid_mask.unsqueeze(-1).to(chunks.dtype)

        return ChunkOutput(
            chunks=chunks,
            valid_mask=valid_mask,
            boundary_probs=p,
            boundary_mask=b,
            chunk_end_indices=chunk_end_indices,
            byte_to_chunk=byte_to_chunk,
            chunk_counts=chunk_counts,
        )

    def forward(self, byte_ids: torch.Tensor) -> ChunkOutput:
        h_byte = self._encode_bytes(byte_ids)
        p, b = self._route_bytes(h_byte)
        return self._pack_chunks(h_byte, p, b, use_ste=True)

    @torch.no_grad()
    def encode_with_fixed_boundaries(
        self,
        byte_ids: torch.Tensor,
        chunk_end_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode chunks for EMA target using exact online boundary indices (1-to-1 alignment)."""
        h_byte = self._encode_bytes(byte_ids)
        gather_idx = chunk_end_indices.unsqueeze(-1).expand(-1, -1, self.cfg.d_byte)
        selected = torch.gather(h_byte, dim=1, index=gather_idx)
        chunks = F.gelu(self.chunk_proj(selected))
        return chunks * valid_mask.unsqueeze(-1).to(chunks.dtype)
