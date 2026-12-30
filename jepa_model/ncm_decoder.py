import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .primitives import GatedDeltaNet, RMSNorm


class _ConceptExpanderBlock(nn.Module):
    """Coarse-level top-down concept refinement block (width D_model) mirroring the encoder hierarchy."""

    def __init__(self, cfg: ModelConfig, resid_scale_std: float) -> None:
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mixer = GatedDeltaNet(
            dim=cfg.d_model,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            conv_kernel_size=cfg.conv_kernel_size,
            chunk_size=cfg.backbone_chunk_size,
            resid_scale_std=resid_scale_std,
            eps=cfg.rms_norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h, _ = self.mixer(self.norm(x), valid_mask=valid_mask)
        x = x + h
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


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

        # Top-down Level 1: Coarse Concept Expander (width D_model, mirroring encoder hierarchy)
        self.concept_expander = nn.ModuleList(
            [_ConceptExpanderBlock(cfg, resid_std) for _ in range(cfg.ncm_num_layers)]
        )
        self.concept_expander_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        # Down-projection to byte conditioning width: D_model -> d_byte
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

    def _expand_concepts(
        self,
        concepts: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Top-down coarse concept refinement + down-projection to byte conditioning width."""
        c = concepts.detach()
        for blk in self.concept_expander:
            c = blk(c, valid_mask=valid_mask)
        c = self.concept_expander_norm(c)
        if valid_mask is not None:
            c = c * valid_mask.unsqueeze(-1).to(c.dtype)
        return self.concept_norm(self.concept_proj(c))

    def forward(
        self,
        concepts: torch.Tensor,
        byte_to_chunk: torch.Tensor,
        target_bytes: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced byte rendering & JBP supervision behind unconditional stop-gradient.

        Args:
            concepts: (B, K_max, D_model) concept states from T_theta (hard-detached inside!)
            byte_to_chunk: (B, L) long chunk index owning each byte t (chunk-ending semantics)
            target_bytes: (B, L) long raw UTF-8 bytes in [0, 255]
            valid_mask: Optional (B, K_max) bool mask for valid chunks vs right-padding

        Returns:
            byte_logits: (B, L, 256) FP32
            jbp_logits: (B, L) FP32
        """
        B, L = target_bytes.shape

        # Top-down coarse-to-fine expansion behind unconditional stop-gradient (Invariant 2)
        cond_chunks = self._expand_concepts(concepts, valid_mask=valid_mask)  # (B, K_max, d_byte)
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

    @torch.no_grad()
    def generate_from_concepts(
        self,
        concepts: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.9,
        jbp_threshold: float = 0.5,
        max_bytes_per_chunk: int = 24,
        max_total_bytes: int = 512,
        prefix_bytes: torch.Tensor = None,
        prefix_concepts: torch.Tensor = None,
        prefix_byte_to_chunk: torch.Tensor = None,
    ) -> Tuple[List[int], List[int]]:
        """Autoregressively render a single concept sequence (1, K, D_model) into raw UTF-8 bytes via JBP.

        Maintains continuous streaming Gated DeltaNet state across chunk boundaries.
        Returns (emitted_byte_ids, chunk_boundary_positions).
        """
        assert concepts.dim() == 3 and concepts.shape[0] == 1, "Pass single sequence (1, K, D_model)"
        device = concepts.device
        dtype = concepts.dtype
        K = concepts.shape[1]

        # Top-down coarse-to-fine concept expansion (include prefix concepts causally if present)
        if prefix_concepts is not None:
            full_concepts = torch.cat([prefix_concepts.detach(), concepts.detach()], dim=1)
            full_cond = self._expand_concepts(full_concepts)[0]
            k_pref = prefix_concepts.shape[1]
            pref_cond = full_cond[:k_pref]
            cond_all = full_cond[k_pref:]
        else:
            pref_cond = None
            cond_all = self._expand_concepts(concepts)[0]  # (K, d_byte)

        # Initialize streaming Gated DeltaNet states for each NCM byte block
        conv_states = [
            torch.zeros(1, 3 * self.cfg.d_byte, self.cfg.conv_kernel_size - 1, device=device, dtype=dtype)
            for _ in self.blocks
        ]
        rec_states = [
            torch.zeros(
                1,
                self.cfg.byte_num_heads,
                self.cfg.byte_head_dim,
                self.cfg.byte_head_dim,
                device=device,
                dtype=torch.float32,
            )
            for _ in self.blocks
        ]

        def _step_one(prev_b_id: int, cond_vec: torch.Tensor) -> Tuple[torch.Tensor, float]:
            prev_t = torch.tensor([prev_b_id], device=device, dtype=torch.long)
            prev_emb = self.byte_emb(prev_t)  # (1, d_byte)
            x = self.fuse_norm(self.fuse_proj(torch.cat([prev_emb, cond_vec.unsqueeze(0)], dim=-1)))
            for idx, blk in enumerate(self.blocks):
                h_step, conv_states[idx], rec_states[idx] = blk.mixer.step(
                    blk.norm(x), conv_states[idx], rec_states[idx]
                )
                x = x + h_step
            x = self.out_norm(x)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_f = x.float()
                b_logits = F.linear(x_f, self.byte_head.weight.float(), self.byte_head.bias.float())[0]
                j_logit = F.linear(x_f, self.jbp_head.weight.float(), self.jbp_head.bias.float())[0, 0]
                j_prob = float(torch.sigmoid(j_logit).item())
            return b_logits, j_prob

        # Optional warmup on prefix bytes/concepts so streaming state continues seamlessly
        prev_byte = self.bos_id
        if prefix_bytes is not None and pref_cond is not None and prefix_byte_to_chunk is not None:
            p_ids = prefix_bytes[0].tolist()
            p_b2c = prefix_byte_to_chunk[0].tolist()
            for b_val, c_idx in zip(p_ids, p_b2c):
                _step_one(prev_byte, pref_cond[c_idx])
                prev_byte = int(b_val)

        emitted: List[int] = []
        boundaries: List[int] = []
        chunk_idx = 0
        bytes_in_chunk = 0

        while chunk_idx < K and len(emitted) < max_total_bytes:
            b_logits, j_prob = _step_one(prev_byte, cond_all[chunk_idx])

            if temperature <= 0.0:
                next_byte = int(b_logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(b_logits / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = sorted_p.cumsum(dim=-1)
                    keep = cdf - sorted_p <= top_p
                    sorted_p = sorted_p * keep.float()
                    sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-8)
                    next_byte = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
                else:
                    next_byte = int(torch.multinomial(probs, 1).item())

            emitted.append(next_byte)
            prev_byte = next_byte
            bytes_in_chunk += 1

            if j_prob >= jbp_threshold or bytes_in_chunk >= max_bytes_per_chunk:
                boundaries.append(len(emitted) - 1)
                chunk_idx += 1
                bytes_in_chunk = 0

        return emitted, boundaries
