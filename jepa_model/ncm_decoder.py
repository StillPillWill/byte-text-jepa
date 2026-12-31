import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .primitives import GatedDeltaNet, RMSNorm, SwiGLU


# ---------------------------------------------------------------------------
# Lightweight Phase 1 Read-Only Stop-Grad Diagnostic Probe
# ---------------------------------------------------------------------------
class StopGradByteProbe(nn.Module):
    """Tiny read-only probe used ONLY during Phase 1 stability monitoring (behind .detach())."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        resid_std = 0.02 / (2.0 * cfg.ncm_num_layers) ** 0.5
        self.concept_proj = nn.Linear(cfg.d_model, cfg.d_byte, bias=False)
        self.concept_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)
        self.bos_id = cfg.vocab_size
        self.byte_emb = nn.Embedding(cfg.vocab_size + 1, cfg.d_byte)
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)
        self.fuse_proj = nn.Linear(2 * cfg.d_byte, cfg.d_byte, bias=False)
        self.fuse_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps),
                        "mixer": GatedDeltaNet(
                            dim=cfg.d_byte,
                            num_heads=cfg.byte_num_heads,
                            head_dim=cfg.byte_head_dim,
                            conv_kernel_size=cfg.conv_kernel_size,
                            chunk_size=cfg.byte_chunk_size,
                            resid_scale_std=resid_std,
                            eps=cfg.rms_norm_eps,
                        ),
                    }
                )
                for _ in range(cfg.ncm_num_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.d_byte, eps=cfg.rms_norm_eps)
        self.byte_head = nn.Linear(cfg.d_byte, cfg.vocab_size)
        self.jbp_head = nn.Linear(cfg.d_byte, 1)
        rate = 1.0 / cfg.target_compression_ratio
        nn.init.constant_(self.jbp_head.bias, math.log(rate / (1.0 - rate)))

    def forward(
        self,
        concepts: torch.Tensor,
        byte_to_chunk: torch.Tensor,
        target_bytes: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = target_bytes.shape
        cond_chunks = self.concept_norm(self.concept_proj(concepts.detach()))
        gather_idx = byte_to_chunk.unsqueeze(-1).expand(-1, -1, self.cfg.d_byte)
        active_cond = torch.gather(cond_chunks, dim=1, index=gather_idx)

        bos = torch.full((B, 1), self.bos_id, device=target_bytes.device, dtype=torch.long)
        prev_bytes = torch.cat([bos, target_bytes[:, :-1]], dim=1)
        x = self.fuse_norm(self.fuse_proj(torch.cat([self.byte_emb(prev_bytes), active_cond], dim=-1)))
        for blk in self.blocks:
            h, _ = blk["mixer"](blk["norm"](x))
            x = x + h
        x = self.out_norm(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            byte_logits = F.linear(x_f, self.byte_head.weight.float(), self.byte_head.bias.float())
            jbp_logits = F.linear(x_f, self.jbp_head.weight.float(), self.jbp_head.bias.float()).squeeze(-1)
        return byte_logits, jbp_logits


# ---------------------------------------------------------------------------
# Paper-Faithful Next-Concept Modeling (Kumbong et al., 2026)
# Stage 2A: Multiscale Residual VQ-VAE Tokenizer
# Stage 2B: Next-Scale Parallel Coarse-to-Fine Transformer Generator
# ---------------------------------------------------------------------------
class _ConvResBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm2 = RMSNorm(dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        h = F.gelu(self.conv1(self.norm1(x).transpose(1, 2)).transpose(1, 2))
        h = self.conv2(self.norm2(h).transpose(1, 2)).transpose(1, 2)
        return x + h


class _EMACodebook(nn.Module):
    """Vector Quantizer with EMA codebook updates + dead-code restart (FP32)."""

    def __init__(self, codebook_size: int, dim: int, decay: float = 0.99, eps: float = 1e-5) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.dim = dim
        self.decay = decay
        self.eps = eps

        embed = torch.randn(codebook_size, dim) * (1.0 / math.sqrt(dim))
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.ones(codebook_size))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Quantize z: (B, L_s, D) -> (z_q_ste, indices, commit_loss, utilization)."""
        orig_dtype = z.dtype
        B, L_s, D = z.shape
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_f = z.float().reshape(-1, D)  # (N, D)
            e_f = self.embed.float()  # (V, D)

            # L2 distances: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z e^T
            dist = (
                z_f.pow(2).sum(dim=-1, keepdim=True)
                + e_f.pow(2).sum(dim=-1).unsqueeze(0)
                - 2.0 * (z_f @ e_f.T)
            )
            indices = dist.argmin(dim=-1)  # (N,)
            z_q = F.embedding(indices, e_f)  # (N, D)

            if self.training:
                with torch.no_grad():
                    z_det = z_f.detach()
                    one_hot = F.one_hot(indices, self.codebook_size).float()  # (N, V)
                    counts = one_hot.sum(dim=0)  # (V,)
                    dw = one_hot.T @ z_det  # (V, D)

                    self.cluster_size.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
                    self.embed_avg.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)

                    n_total = self.cluster_size.sum()
                    smoothed = (
                        (self.cluster_size + self.eps)
                        / (n_total + self.codebook_size * self.eps)
                        * n_total
                    )
                    self.embed.copy_(self.embed_avg / smoothed.unsqueeze(-1).clamp(min=1e-6))

                    # Dead-code restart: replace unused codes with random encoder vectors from batch
                    dead = self.cluster_size < 0.5
                    if dead.any() and z_det.shape[0] >= 4:
                        n_dead = int(dead.sum().item())
                        rand_idx = torch.randint(0, z_det.shape[0], (n_dead,), device=z.device)
                        repl = z_det[rand_idx]
                        self.embed[dead] = repl
                        self.embed_avg[dead] = repl
                        self.cluster_size[dead] = 1.0

            commit_loss = F.mse_loss(z_f, z_q.detach())
            z_q_ste = z_f + (z_q - z_f).detach()
            unique_codes = float(indices.unique().numel()) / float(self.codebook_size)

        return (
            z_q_ste.view(B, L_s, D).to(orig_dtype),
            indices.view(B, L_s),
            commit_loss,
            unique_codes,
        )

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, self.embed)


class MultiscaleRVQVAE(nn.Module):
    """NCM Stage 2A: Multiscale Residual VQ-VAE over raw UTF-8 bytes (Kumbong et al., 2026).

    Encodes a byte sequence of length L into S hierarchical discrete code scales
    (e.g. strides=(16, 4, 1) -> lengths (L/16, L/4, L)) and decodes the cumulative
    multiscale representation to all L byte logits in ONE parallel pass.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 192,
        codebook_size: int = 512,
        strides: Tuple[int, ...] = (16, 4, 1),
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.codebook_size = codebook_size
        self.strides = strides
        self.num_scales = len(strides)

        self.byte_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)

        self.encoder = nn.Sequential(
            _ConvResBlock1D(dim, kernel_size=5),
            _ConvResBlock1D(dim, kernel_size=3),
            _ConvResBlock1D(dim, kernel_size=3),
            RMSNorm(dim),
        )

        # Shared or per-scale EMA codebooks + per-scale refinement convs (phi_s)
        self.codebooks = nn.ModuleList([_EMACodebook(codebook_size, dim) for _ in strides])
        self.scale_refiners = nn.ModuleList(
            [nn.Conv1d(dim, dim, kernel_size=3, padding=1) for _ in strides]
        )

        self.decoder = nn.Sequential(
            _ConvResBlock1D(dim, kernel_size=3),
            _ConvResBlock1D(dim, kernel_size=3),
            _ConvResBlock1D(dim, kernel_size=5),
            RMSNorm(dim),
        )
        self.byte_head = nn.Linear(dim, vocab_size)

    def _upsample_and_refine(self, z_s: torch.Tensor, target_len: int, scale_idx: int) -> torch.Tensor:
        # z_s: (B, L_s, D) -> (B, target_len, D)
        x = z_s.transpose(1, 2)  # (B, D, L_s)
        if x.shape[-1] != target_len:
            x = F.interpolate(x, size=target_len, mode="nearest")
        x = x + self.scale_refiners[scale_idx](x)
        return x.transpose(1, 2)

    def encode_multiscale(
        self, byte_ids: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor, List[float]]:
        """Encode bytes -> (indices_per_scale, cum_up_inputs_for_next_scale, z_hat_final, commit_loss, utils)."""
        B, L = byte_ids.shape
        z = self.encoder(self.byte_emb(byte_ids))  # (B, L, D)

        residual = z
        z_hat = torch.zeros_like(z)
        indices_list: List[torch.Tensor] = []
        cum_states: List[torch.Tensor] = []  # cumulative state AFTER each scale (at full length L)
        commit_total = torch.zeros((), device=byte_ids.device, dtype=torch.float32)
        utils: List[float] = []

        for s, stride in enumerate(self.strides):
            if stride > 1:
                r_down = F.avg_pool1d(residual.transpose(1, 2), kernel_size=stride, stride=stride).transpose(1, 2)
            else:
                r_down = residual
            z_q, idx_s, c_loss, util = self.codebooks[s](r_down)
            z_up = self._upsample_and_refine(z_q, target_len=L, scale_idx=s)
            residual = residual - z_up
            z_hat = z_hat + z_up

            indices_list.append(idx_s)
            cum_states.append(z_hat)
            commit_total = commit_total + c_loss
            utils.append(util)

        return indices_list, cum_states, z_hat, commit_total, utils

    def decode_from_latent(self, z_hat: torch.Tensor) -> torch.Tensor:
        """Parallel VQ decoder: (B, L, D) -> (B, L, 256) FP32 byte logits."""
        h = self.decoder(z_hat)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            return F.linear(h.float(), self.byte_head.weight.float(), self.byte_head.bias.float())

    @torch.no_grad()
    def decode_from_indices(self, indices_list: List[torch.Tensor], target_len: int) -> torch.Tensor:
        """Reconstruct cumulative multiscale latent from discrete code indices and decode in 1 parallel pass."""
        z_hat = None
        for s, idx_s in enumerate(indices_list):
            e_s = self.codebooks[s].lookup(idx_s)
            z_up = self._upsample_and_refine(e_s, target_len=target_len, scale_idx=s)
            z_hat = z_up if z_hat is None else (z_hat + z_up)
        return self.decode_from_latent(z_hat)

    def forward(
        self, byte_ids: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor], List[float]]:
        """Decode at EVERY scale s=0..S-1 so coarse scales cannot collapse to unused codebooks."""
        indices_list, cum_states, _, commit_loss, utils = self.encode_multiscale(byte_ids)
        logits_per_scale = [self.decode_from_latent(z_s) for z_s in cum_states]
        return logits_per_scale, commit_loss, indices_list, utils


class _NextScaleBlock(nn.Module):
    """Standard Pre-RMSNorm Transformer block with explicit block-causal scale attention mask."""

    def __init__(self, dim: int, num_heads: int, ffn_hidden: int, resid_std: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=resid_std)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden, resid_scale_std=resid_std)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.o_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


class NextScaleNCMGenerator(nn.Module):
    """NCM Stage 2B: Next-Scale Parallel Coarse-to-Fine Transformer (Kumbong et al., 2026).

    Conditioned on permanently frozen JEPA concepts (prefix tokens behind .detach()),
    predicts ALL discrete codebook indices of Scale s in parallel conditioned on
    coarser Scales 0..s-1 via exact block-causal scale attention.
    Generates an entire L-byte sequence in just S=len(strides) parallel forward passes!
    """

    def __init__(
        self,
        jepa_dim: int,
        rvq_dim: int,
        codebook_size: int,
        strides: Tuple[int, ...] = (16, 4, 1),
        seq_len_bytes: int = 256,
        gen_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.strides = strides
        self.num_scales = len(strides)
        self.seq_len_bytes = seq_len_bytes
        self.scale_lens = [seq_len_bytes // s for s in strides]
        self.codebook_size = codebook_size
        self.gen_dim = gen_dim

        self.jepa_proj = nn.Linear(jepa_dim, gen_dim, bias=False)
        self.jepa_norm = RMSNorm(gen_dim)
        self.jepa_byte_pos_emb = nn.Embedding(seq_len_bytes, gen_dim)
        nn.init.normal_(self.jepa_byte_pos_emb.weight, mean=0.0, std=0.02)
        self.rvq_in_proj = nn.Linear(rvq_dim, gen_dim, bias=False)

        # Learnable scale-0 start queries + per-scale positional embeddings
        self.scale0_queries = nn.Parameter(torch.randn(1, self.scale_lens[0], gen_dim) * 0.02)
        self.scale_pos_embs = nn.ParameterList(
            [nn.Parameter(torch.randn(1, l_s, gen_dim) * 0.02) for l_s in self.scale_lens]
        )
        self.scale_id_embs = nn.Parameter(torch.randn(self.num_scales, gen_dim) * 0.02)

        resid_std = 0.02 / math.sqrt(2.0 * num_layers)
        ffn_hidden = int(round((gen_dim * 8 / 3) / 16) * 16)
        self.blocks = nn.ModuleList(
            [_NextScaleBlock(gen_dim, num_heads, ffn_hidden, resid_std) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(gen_dim)
        # Per-scale output heads predicting discrete codebook indices in parallel
        self.code_heads = nn.ModuleList([nn.Linear(gen_dim, codebook_size) for _ in strides])

    def _build_block_causal_mask(
        self,
        k_jepa: int,
        scale_lens: List[int],
        jepa_valid_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Exact VAR / NCM block-causal mask:
        - JEPA prefix attends to valid JEPA prefix.
        - Scale s attends to valid JEPA prefix + all Scales <= s (bidirectional within Scale s).
        """
        total_len = k_jepa + sum(scale_lens)
        # Assign block id: 0 for JEPA prefix, 1..S for scales
        block_ids = [0] * k_jepa
        for s_idx, l_s in enumerate(scale_lens):
            block_ids.extend([s_idx + 1] * l_s)
        b_id = torch.tensor(block_ids, device=device, dtype=torch.long)
        # Query i can attend to key j iff block_id[j] <= block_id[i]
        keep = b_id.unsqueeze(0) <= b_id.unsqueeze(1)  # (T, T)

        if jepa_valid_mask is not None:
            B = jepa_valid_mask.shape[0]
            scale_valid = torch.ones(B, sum(scale_lens), device=device, dtype=torch.bool)
            key_valid = torch.cat([jepa_valid_mask, scale_valid], dim=1)  # (B, T)
            eye = torch.eye(total_len, device=device, dtype=torch.bool).view(1, 1, total_len, total_len)
            return (keep.view(1, 1, total_len, total_len) & key_valid.view(B, 1, 1, total_len)) | eye
        return keep.view(1, 1, total_len, total_len)

    def forward(
        self,
        jepa_concepts: torch.Tensor,
        jepa_valid_mask: Optional[torch.Tensor],
        rvq_cum_states: List[torch.Tensor],
        chunk_end_indices: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Teacher-forced parallel next-scale forward pass across all S scales simultaneously.

        Args:
            jepa_concepts: (B, K, D_jepa) frozen JEPA concept states (hard-detached inside!)
            jepa_valid_mask: (B, K) bool mask
            rvq_cum_states: list of S cumulative RVQ latents (each (B, L, D_rvq));
                scale s (s >= 1) is conditioned on rvq_cum_states[s-1] pooled to length L_s.
            chunk_end_indices: Optional (B, K) byte end-indices of variable-length H-Net chunks.

        Returns:
            List of S logit tensors, each (B, L_s, codebook_size) in FP32.
        """
        B, K, _ = jepa_concepts.shape
        prefix = self.jepa_norm(self.jepa_proj(jepa_concepts.detach()))  # (B, K, gen_dim)
        if chunk_end_indices is not None:
            pos_ids = chunk_end_indices.detach().clamp(min=0, max=self.seq_len_bytes - 1)
            prefix = prefix + self.jepa_byte_pos_emb(pos_ids).to(prefix.dtype)

        scale_tokens: List[torch.Tensor] = []
        # Scale 0 input: learnable queries
        s0 = self.scale0_queries.expand(B, -1, -1) + self.scale_pos_embs[0] + self.scale_id_embs[0]
        scale_tokens.append(s0)

        # Scale s >= 1 input: cumulative coarser RVQ state downsampled to L_s
        for s in range(1, self.num_scales):
            stride = self.strides[s]
            prev_cum = rvq_cum_states[s - 1].detach()  # (B, L, D_rvq)
            if stride > 1:
                pooled = F.avg_pool1d(prev_cum.transpose(1, 2), kernel_size=stride, stride=stride).transpose(1, 2)
            else:
                pooled = prev_cum
            tok_s = self.rvq_in_proj(pooled) + self.scale_pos_embs[s] + self.scale_id_embs[s]
            scale_tokens.append(tok_s)

        x = torch.cat([prefix] + scale_tokens, dim=1)  # (B, K + sum(L_s), gen_dim)
        attn_mask = self._build_block_causal_mask(K, self.scale_lens, jepa_valid_mask, x.device)

        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.final_norm(x)

        logits_per_scale: List[torch.Tensor] = []
        offset = K
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            for s, l_s in enumerate(self.scale_lens):
                h_s = x[:, offset : offset + l_s, :].float()
                logits_s = F.linear(h_s, self.code_heads[s].weight.float(), self.code_heads[s].bias.float())
                logits_per_scale.append(logits_s)
                offset += l_s
        return logits_per_scale

    @torch.no_grad()
    def generate_parallel(
        self,
        jepa_concepts: torch.Tensor,
        jepa_valid_mask: Optional[torch.Tensor],
        rvq_vae: MultiscaleRVQVAE,
        temperature: float = 0.0,
        chunk_end_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Generate an entire L-byte sequence in S parallel coarse-to-fine scale steps!

        Returns:
            byte_ids: (B, L) long predicted UTF-8 bytes
            sampled_indices: list of S discrete code tensors (B, L_s)
        """
        B, K, _ = jepa_concepts.shape
        device = jepa_concepts.device
        prefix = self.jepa_norm(self.jepa_proj(jepa_concepts.detach()))
        if chunk_end_indices is not None:
            pos_ids = chunk_end_indices.detach().clamp(min=0, max=self.seq_len_bytes - 1)
            prefix = prefix + self.jepa_byte_pos_emb(pos_ids).to(prefix.dtype)

        sampled_indices: List[torch.Tensor] = []
        scale_tokens: List[torch.Tensor] = []
        z_hat_cum = torch.zeros(B, self.seq_len_bytes, rvq_vae.dim, device=device, dtype=prefix.dtype)

        for s in range(self.num_scales):
            if s == 0:
                tok_s = self.scale0_queries.expand(B, -1, -1) + self.scale_pos_embs[0] + self.scale_id_embs[0]
            else:
                stride = self.strides[s]
                if stride > 1:
                    pooled = F.avg_pool1d(z_hat_cum.transpose(1, 2), kernel_size=stride, stride=stride).transpose(1, 2)
                else:
                    pooled = z_hat_cum
                tok_s = self.rvq_in_proj(pooled) + self.scale_pos_embs[s] + self.scale_id_embs[s]
            scale_tokens.append(tok_s)

            # Run parallel next-scale forward pass up through Scale s
            cur_lens = self.scale_lens[: s + 1]
            x = torch.cat([prefix] + scale_tokens, dim=1)
            attn_mask = self._build_block_causal_mask(K, cur_lens, jepa_valid_mask, device)
            for blk in self.blocks:
                x = blk(x, attn_mask)
            x = self.final_norm(x)

            # Slice Scale s logits (all L_s positions predicted in parallel!)
            h_s = x[:, -self.scale_lens[s] :, :].float()
            logits_s = F.linear(h_s, self.code_heads[s].weight.float(), self.code_heads[s].bias.float())

            if temperature <= 0.0:
                idx_s = logits_s.argmax(dim=-1)  # (B, L_s)
            else:
                probs = F.softmax(logits_s / temperature, dim=-1)
                idx_s = torch.multinomial(probs.reshape(-1, self.codebook_size), 1).view(B, self.scale_lens[s])

            sampled_indices.append(idx_s)
            e_s = rvq_vae.codebooks[s].lookup(idx_s).to(prefix.dtype)
            z_up = rvq_vae._upsample_and_refine(e_s, target_len=self.seq_len_bytes, scale_idx=s)
            z_hat_cum = z_hat_cum + z_up

        # Final 1-pass parallel byte decode from cumulative multiscale RVQ representation
        byte_logits = rvq_vae.decode_from_latent(z_hat_cum)  # (B, L, 256)
        byte_ids = byte_logits.argmax(dim=-1)  # (B, L)
        return byte_ids, sampled_indices


# Backward-compatible alias for Phase 1 probe import
UpsideDownNCMDecoder = StopGradByteProbe
