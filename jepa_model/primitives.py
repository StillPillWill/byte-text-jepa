import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization with mandatory FP32 denominator/rescaling."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms) * self.weight.float()
        return out.to(orig_dtype)


class SwiGLU(nn.Module):
    """Dense SwiGLU feed-forward sublayer."""

    def __init__(self, dim: int, hidden_dim: int, resid_scale_std: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=resid_scale_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q, k of shape (B, H, L, D_h) in FP32."""
    _, _, seq_len, head_dim = q.shape
    half = head_dim // 2
    device = q.device

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, L, half)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x1, x2 = x_f[..., :half], x_f[..., half:]
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.to(x.dtype)

    return _rotate(q), _rotate(k)


def _chunkwise_gated_deltanet_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise WY-representation Gated DeltaNet recurrence in FP32.

    Recurrence per head:
        S_t = exp(g_t) * S_{t-1} * (I - beta_t * k_t k_t^T)  [transposed: S_t in R^{d_k x d_v}]
            = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - exp(g_t) * S_{t-1}^T k_t)^T
        o_t = S_t^T q_t

    Args:
        q, k, v: (B, H, L, D) in FP32, with k L2-normalized.
        g: (B, H, L) in FP32, strictly <= 0 (log decay).
        beta: (B, H, L) in FP32, in [0, 1].
        chunk_size: WY chunk size C.
        initial_state: Optional (B, H, D, D) FP32 state.

    Returns:
        out: (B, H, L, D) FP32
        final_state: (B, H, D, D) FP32
    """
    B, H, L, D = q.shape
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        k = k.float()
        v = v.float()
        g = g.float()
        beta = beta.float()
        C = min(chunk_size, L)
        pad = (C - (L % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            g = F.pad(g, (0, pad))
            beta = F.pad(beta, (0, pad))

        L_pad = q.shape[2]
        num_chunks = L_pad // C

        q_c = q.view(B, H, num_chunks, C, D)
        k_c = k.view(B, H, num_chunks, C, D)
        v_c = v.view(B, H, num_chunks, C, D)
        g_c = g.view(B, H, num_chunks, C)
        beta_c = beta.view(B, H, num_chunks, C)

        # Cumulative log-decay inside each chunk: gamma_i = sum_{r<=i} g_r <= 0
        gamma = g_c.cumsum(dim=-1)  # (B, H, N_c, C)
        exp_gamma = torch.exp(gamma)  # in (0, 1]

        # Lower-triangular pairwise decay G_{ij} = exp(gamma_i - gamma_j) for i >= j, 0 for i < j
        tril_mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
        strict_tril_mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)

        diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # (B, H, N_c, C, C)
        diff = diff.masked_fill(~tril_mask, 0.0)
        G = torch.exp(diff) * tril_mask  # (B, H, N_c, C, C), entries in [0, 1]

        # Strictly lower-triangular WY matrix A_{ij} = beta_i * G_{ij} * (k_i^T k_j) for i > j
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, N_c, C, C)
        A = (beta_c.unsqueeze(-1) * G * kk).masked_fill(~strict_tril_mask, 0.0)

        eye = torch.eye(C, device=q.device, dtype=torch.float32)
        I_plus_A = eye + A  # unit lower-triangular

        # Parallel WY triangular solves across all chunks at once
        rhs_U = beta_c.unsqueeze(-1) * v_c  # (B, H, N_c, C, D)
        rhs_W = (beta_c * exp_gamma).unsqueeze(-1) * k_c  # (B, H, N_c, C, D)

        U = torch.linalg.solve_triangular(I_plus_A, rhs_U, upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(I_plus_A, rhs_W, upper=False, unitriangular=True)

        # Precompute intra-chunk q @ k^T * G
        qk_G = torch.matmul(q_c, k_c.transpose(-1, -2)) * G  # (B, H, N_c, C, C)
        q_exp_gamma = exp_gamma.unsqueeze(-1) * q_c  # (B, H, N_c, C, D)

        # State scaling factors for end-of-chunk update
        gamma_end = gamma[..., -1:]  # (B, H, N_c, 1)
        decay_end = torch.exp(gamma_end)  # (B, H, N_c, 1)
        k_to_end = torch.exp(gamma_end - gamma).unsqueeze(-1) * k_c  # (B, H, N_c, C, D)

        if initial_state is None:
            S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        else:
            S = initial_state.float()

        outputs = []
        for c in range(num_chunks):
            # Effective written values: U_eff = U_c - W_c @ S
            U_eff = U[:, :, c] - torch.matmul(W[:, :, c], S)  # (B, H, C, D)

            # Output: O_c = (exp(gamma) * Q_c) @ S + (Q_c K_c^T * G) @ U_eff
            o_c = torch.matmul(q_exp_gamma[:, :, c], S) + torch.matmul(qk_G[:, :, c], U_eff)
            outputs.append(o_c)

            # Recurrent state update: S = exp(gamma_C) * S + (exp(gamma_C - gamma) * K_c)^T @ U_eff
            S = decay_end[:, :, c].unsqueeze(-1) * S + torch.matmul(
                k_to_end[:, :, c].transpose(-1, -2), U_eff
            )

        out = torch.stack(outputs, dim=2).reshape(B, H, L_pad, D)
        if pad > 0:
            out = out[:, :, :L, :]
        return out, S


class GatedDeltaNet(nn.Module):
    """Causal Gated DeltaNet sequence mixer (unified primitive for byte & concept stages)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        conv_kernel_size: int = 4,
        chunk_size: int = 32,
        resid_scale_std: float = 0.02,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert num_heads * head_dim == dim
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size

        # Linear projections (bias-free)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.z_proj = nn.Linear(dim, dim, bias=False)  # output gate
        self.a_proj = nn.Linear(dim, num_heads, bias=False)  # decay logit
        self.b_proj = nn.Linear(dim, num_heads, bias=False)  # delta write rate logit
        self.o_proj = nn.Linear(dim, dim, bias=False)

        # Strictly causal depthwise conv1d on q, k, v
        self.qkv_conv = nn.Conv1d(
            3 * dim,
            3 * dim,
            kernel_size=conv_kernel_size,
            groups=3 * dim,
            padding=0,
            bias=True,
        )

        # Timescale parameters (initialized per spec: A in [1, 16], eff step in [0.001, 0.1])
        a_init = torch.empty(num_heads).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(a_init))

        dt_init = torch.exp(
            torch.empty(num_heads).uniform_(math.log(0.001), math.log(0.1))
        )
        # Invert softplus: x = log(exp(dt) - 1)
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_dt)

        self.head_norm = RMSNorm(head_dim, eps=eps)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=resid_scale_std)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        initial_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, L, D)
            valid_mask: Optional (B, L) boolean tensor (True for valid tokens, False for right-padding).
            initial_state: Optional (B, H, D_h, D_h) FP32 recurrent state.

        Returns:
            y: (B, L, D)
            final_state: (B, H, D_h, D_h) FP32
        """
        B, L, D = x.shape
        orig_dtype = x.dtype

        if valid_mask is not None:
            mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
            x = x * mask_f

        qkv = self.qkv_proj(x)  # (B, L, 3D)
        z = self.z_proj(x)  # (B, L, D)
        a = self.a_proj(x)  # (B, L, H)
        b = self.b_proj(x)  # (B, L, H)

        # Causal depthwise conv1d (left-padded with zeros)
        qkv_t = qkv.transpose(1, 2)  # (B, 3D, L)
        qkv_t = F.pad(qkv_t, (self.conv_kernel_size - 1, 0))
        qkv = F.silu(self.qkv_conv(qkv_t).transpose(1, 2))  # (B, L, 3D)

        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D_h)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # Mandatory FP32 precision for L2 norm, discretization, and delta recurrence
        q_f = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k_f = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        v_f = v.float()

        A = torch.exp(self.A_log.float()).view(1, self.num_heads, 1)
        dt_bias = self.dt_bias.float().view(1, self.num_heads, 1)
        # g <= 0 (log decay), clamped for numerical safety
        g_f = (-A * F.softplus(a.float().transpose(1, 2) + dt_bias)).clamp(min=-10.0)
        beta_f = torch.sigmoid(b.float().transpose(1, 2))

        if valid_mask is not None:
            m_hl = valid_mask.unsqueeze(1)  # (B, 1, L)
            m_hld = m_hl.unsqueeze(-1)
            q_f = q_f * m_hld
            k_f = k_f * m_hld
            v_f = v_f * m_hld
            g_f = g_f * m_hl  # g=0 -> exp(0)=1 identity decay on padded slots
            beta_f = beta_f * m_hl  # beta=0 -> zero state update on padded slots

        out_f, final_state = _chunkwise_gated_deltanet_fp32(
            q_f,
            k_f,
            v_f,
            g_f,
            beta_f,
            chunk_size=self.chunk_size,
            initial_state=initial_state,
        )

        # Per-head RMSNorm + SiLU gating
        out = self.head_norm(out_f).transpose(1, 2).reshape(B, L, D).to(orig_dtype)
        out = out * F.silu(z)
        out = self.o_proj(out)

        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(orig_dtype)
        return out, final_state

    def step(
        self,
        x_t: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step streaming recurrence for autoregressive NCM byte generation.

        Args:
            x_t: (B, D)
            conv_state: (B, 3D, K-1)
            rec_state: (B, H, D_h, D_h) FP32
        """
        B, D = x_t.shape
        orig_dtype = x_t.dtype

        qkv_in = self.qkv_proj(x_t)  # (B, 3D)
        z = self.z_proj(x_t)
        a = self.a_proj(x_t)
        b = self.b_proj(x_t)

        # Update causal conv window
        conv_window = torch.cat([conv_state, qkv_in.unsqueeze(-1)], dim=-1)  # (B, 3D, K)
        new_conv_state = conv_window[:, :, 1:]
        qkv = F.silu(
            (conv_window * self.qkv_conv.weight.squeeze(1)).sum(dim=-1)
            + self.qkv_conv.bias
        )

        q, k, v = qkv.chunk(3, dim=-1)
        q_f = F.normalize(q.view(B, self.num_heads, self.head_dim).float(), p=2, dim=-1, eps=1e-6)
        k_f = F.normalize(k.view(B, self.num_heads, self.head_dim).float(), p=2, dim=-1, eps=1e-6)
        v_f = v.view(B, self.num_heads, self.head_dim).float()

        A = torch.exp(self.A_log.float()).view(1, self.num_heads)
        dt_bias = self.dt_bias.float().view(1, self.num_heads)
        alpha = torch.exp((-A * F.softplus(a.float() + dt_bias)).clamp(min=-10.0))  # (B, H)
        beta = torch.sigmoid(b.float())  # (B, H)

        # Delta rule update in FP32
        S_decayed = alpha.unsqueeze(-1).unsqueeze(-1) * rec_state.float()  # (B, H, D_h, D_h)
        v_old = torch.einsum("bhij,bhi->bhj", S_decayed, k_f)  # S_decayed^T @ k
        u_eff = beta.unsqueeze(-1) * (v_f - v_old)
        new_rec_state = S_decayed + torch.einsum("bhi,bhj->bhij", k_f, u_eff)
        o_f = torch.einsum("bhij,bhi->bhj", new_rec_state, q_f)

        out = self.head_norm(o_f).reshape(B, D).to(orig_dtype)
        out = self.o_proj(out * F.silu(z))
        return out, new_conv_state, new_rec_state


class QSAAttention(nn.Module):
    """Qwen Sparse Attention (causal GQA with QK-Norm, RoPE, and block-4 pooling indexer)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 4,
        top_blocks: int = 32,
        rope_theta: float = 10000.0,
        resid_scale_std: float = 0.02,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.top_blocks = top_blocks
        self.rope_theta = rope_theta

        self.q_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=resid_scale_std)

    def _build_qsa_mask(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build causal (and when L > block_size * top_blocks, block-4 sparse) boolean keep-mask."""
        B, H, L, D = q.shape
        device = q.device
        causal = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))  # (L, L)

        if L <= self.block_size * self.top_blocks:
            keep = causal.view(1, 1, L, L).expand(B, 1, L, L)
        else:
            # Qwen 4 block-4 key pooling indexer (strict FP32, no grad through hard top-k selection)
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                bs = self.block_size
                pad = (bs - (L % bs)) % bs
                k_pad = F.pad(k.float(), (0, 0, 0, pad))
                num_blocks = k_pad.shape[2] // bs
                k_blocks = k_pad.view(B, H, num_blocks, bs, D).mean(dim=3)  # (B, H, N_b, D)
                # Score queries against pooled block keys
                block_scores = torch.matmul(q.float(), k_blocks.transpose(-1, -2)) / math.sqrt(D)
                # Causal block constraint: query i can only see blocks b where b*bs <= i
                q_block_idx = torch.arange(L, device=device) // bs  # (L,)
                b_idx = torch.arange(num_blocks, device=device)  # (N_b,)
                block_causal = b_idx.unsqueeze(0) <= q_block_idx.unsqueeze(1)  # (L, N_b)
                block_scores = block_scores.masked_fill(~block_causal.view(1, 1, L, num_blocks), -1e9)
                # Always select the current local block
                same_block = b_idx.unsqueeze(0) == q_block_idx.unsqueeze(1)
                block_scores = block_scores.masked_fill(same_block.view(1, 1, L, num_blocks), 1e9)

                k_sel = min(self.top_blocks, num_blocks)
                _, top_idx = torch.topk(block_scores, k=k_sel, dim=-1)  # (B, H, L, k_sel)
                block_keep = torch.zeros(B, H, L, num_blocks, device=device, dtype=torch.bool)
                block_keep.scatter_(-1, top_idx, True)
                token_keep = block_keep.repeat_interleave(bs, dim=-1)[..., :L]
                keep = token_keep & causal.view(1, 1, L, L)

        if valid_mask is not None:
            # Key validity mask (B, 1, 1, L); keep diagonal True to prevent NaN on padded query rows
            key_valid = valid_mask.view(B, 1, 1, L)
            eye = torch.eye(L, device=device, dtype=torch.bool).view(1, 1, L, L)
            keep = (keep & key_valid) | eye

        return keep

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        orig_dtype = x.dtype

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rotary_emb(q, k, theta=self.rope_theta)

        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        if valid_mask is None and L <= self.block_size * self.top_blocks:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            keep_mask = self._build_qsa_mask(q, k, valid_mask)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask)

        out = out.transpose(1, 2).reshape(B, L, D)
        out = self.o_proj(out)

        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(orig_dtype)
        return out
