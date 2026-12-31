import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import JEPAForwardOutput


class DualAxisSIGReg(nn.Module):
    """Dual-Axis Sketched Isotropic Gaussian Regularization (Epps-Pulley CF test in FP32).

    Applies isotropic N(0, I) regularization along TWO axes:
      1. Batch axis (across documents b at fixed chunk index k): kills step-counting clock cheats.
      2. Sequence axis (across chunks k within each document b): kills prefix-copy & collapse cheats.
    """

    def __init__(
        self,
        num_slices: int = 512,
        num_knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = t_max

        # Positive quadrature grid on [0, t_max] (symmetric integral -> 2x over positive half)
        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / float(num_knots - 1)
        trap_weights = torch.full((num_knots,), dt, dtype=torch.float32)
        trap_weights[0] = 0.5 * dt
        trap_weights[-1] = 0.5 * dt
        # Factor of 2 for symmetric [-t_max, t_max] domain, times Gaussian weight phi(t) = exp(-t^2/2)
        phi = torch.exp(-0.5 * t * t)
        quad_weights = 2.0 * trap_weights * phi

        self.register_buffer("t_grid", t, persistent=False)
        self.register_buffer("phi_target", phi, persistent=False)
        self.register_buffer("quad_weights", quad_weights, persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (sigreg_batch, sigreg_seq) in FP32.

        Args:
            h: (B, K, D) concept states
            valid_mask: (B, K) bool validity mask
        """
        B, K, D = h.shape
        device = h.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_f = h.float()
            mask_f = valid_mask.float()  # (B, K)

            # Sample M random unit directions on S^{D-1}
            dirs = torch.randn(D, self.num_slices, device=device, dtype=torch.float32)
            dirs = F.normalize(dirs, p=2, dim=0, eps=1e-8)  # (D, M)

            # Project raw h for Batch-Axis SIGReg (kills step-counting clock cheats, preserves doc means)
            X_batch = torch.matmul(h_f, dirs)  # (B, K, M)

            # Project within-document chunk DELTAS for Sequence-Axis SIGReg:
            # dh = (h_{k} - h_{k-1}) / sqrt(2) -> kills prefix-copying WITHOUT zeroing out document semantic means!
            if K > 1:
                dh_f = (h_f[:, 1:, :] - h_f[:, :-1, :]) * (1.0 / math.sqrt(2.0))
                X_seq = torch.matmul(dh_f, dirs)  # (B, K-1, M)
                mask_seq = (valid_mask[:, 1:] & valid_mask[:, :-1]).float()  # (B, K-1)
            else:
                X_seq = None
                mask_seq = None

            # Counts along each axis (require >= 4 valid samples for meaningful CF statistics)
            counts_batch = mask_f.sum(dim=0)  # (K,) valid docs at each chunk index k
            valid_k = counts_batch >= 4.0  # (K,)
            denom_b3 = counts_batch.clamp(min=1.0).view(K, 1, 1)
            mask_b4 = mask_f.view(B, K, 1, 1)
            valid_k_f = valid_k.float().view(K, 1, 1)
            norm_k = valid_k.float().sum().clamp(min=1.0) * self.num_slices

            if mask_seq is not None:
                counts_seq = mask_seq.sum(dim=1)  # (B,) valid delta transitions in each doc b
                valid_b = counts_seq >= 4.0  # (B,)
                denom_s3 = counts_seq.clamp(min=1.0).view(B, 1, 1)
                mask_s4 = mask_seq.view(B, K - 1, 1, 1)
                valid_b_f = valid_b.float().view(B, 1, 1)
                norm_b = valid_b.float().sum().clamp(min=1.0) * self.num_slices
            else:
                valid_b = torch.zeros(B, device=device, dtype=torch.bool)

            loss_batch = torch.zeros((), device=device, dtype=torch.float32)
            loss_seq = torch.zeros((), device=device, dtype=torch.float32)

            # Vectorized over all T knots in slice chunks of 128 to saturate T4 while keeping VRAM <80 MB
            slice_chunk = 128
            t_view = self.t_grid.view(1, 1, 1, self.num_knots)
            phi_view = self.phi_target.view(1, 1, self.num_knots)
            w_view = self.quad_weights.view(1, 1, self.num_knots)

            for s0 in range(0, self.num_slices, slice_chunk):
                s1 = min(s0 + slice_chunk, self.num_slices)

                if valid_k.any():
                    angles_b = X_batch[:, :, s0:s1].unsqueeze(-1) * t_view  # (B, K, C_m, T)
                    cos_b = torch.cos(angles_b) * mask_b4
                    sin_b = torch.sin(angles_b) * mask_b4
                    ecf_re_b = cos_b.sum(dim=0) / denom_b3  # (K, C_m, T)
                    ecf_im_b = sin_b.sum(dim=0) / denom_b3
                    err_b = ((ecf_re_b - phi_view).pow(2) + ecf_im_b.pow(2)) * w_view
                    loss_batch = loss_batch + (err_b * valid_k_f).sum() / norm_k

                if X_seq is not None and valid_b.any():
                    angles_s = X_seq[:, :, s0:s1].unsqueeze(-1) * t_view  # (B, K-1, C_m, T)
                    cos_s = torch.cos(angles_s) * mask_s4
                    sin_s = torch.sin(angles_s) * mask_s4
                    ecf_re_s = cos_s.sum(dim=1) / denom_s3  # (B, C_m, T)
                    ecf_im_s = sin_s.sum(dim=1) / denom_s3
                    err_s = ((ecf_re_s - phi_view).pow(2) + ecf_im_s.pow(2)) * w_view
                    loss_seq = loss_seq + (err_s * valid_b_f).sum() / norm_b

            return loss_batch, loss_seq


def hnet_ratio_loss(
    boundary_probs: torch.Tensor,
    boundary_mask: torch.Tensor,
    target_compression_ratio: float = 6.0,
) -> torch.Tensor:
    """H-Net compression ratio loss using exact STE boundary-rate matching (FP32).

    Excludes the forced final byte (L-1) so only learned boundary decisions are penalized.
    Uses straight-through boundary rate F_ste = mean(b - sg(p) + p) so skewed p_t
    distributions still converge accurately to F = 1 / target_compression_ratio.
    """
    p = boundary_probs[:, :-1].float()
    b = boundary_mask[:, :-1].float().detach()
    target_rate = 1.0 / float(target_compression_ratio)

    # Exact STE boundary rate: forward = actual binary rate F, backward = d(mean(p))
    f_ste = (b - p.detach() + p).mean()
    rate_mse = (f_ste - target_rate).pow(2)

    # Standard H-Net load-balancing term (centered around 0 at optimum)
    N = float(target_compression_ratio)
    F_actual = b.mean()
    G_prob = p.mean()
    lb = (N / (N - 1.0)) * ((N - 1.0) * F_actual * G_prob + (1.0 - F_actual) * (1.0 - G_prob))
    return 10.0 * rate_mse + 0.25 * (lb - 1.0).clamp(min=0.0)


def vicreg_var_cov_loss(
    h: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 per-dimension variance hinge + off-diagonal covariance penalty.

    Directly prevents dimensional/rank collapse (e.g. effRank dropping to 5/256),
    which 1D random projections (SIGReg) can miss when RMSNorm fixes total norm = sqrt(D).
    """
    device = h.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h_flat = h[valid_mask].float()  # (N_valid, D)
        N, D = h_flat.shape
        if N < 8:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, zero

        h_centered = h_flat - h_flat.mean(dim=0, keepdim=True)
        std = torch.sqrt(h_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()

        cov = (h_centered.T @ h_centered) / float(N - 1)  # (D, D)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(D)
        return var_loss, cov_loss


def zero_overlap_multiblock_jepa_loss(
    out: JEPAForwardOutput,
    cosine_weight: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Zero-overlap Multi-Block symmetric cross-document InfoNCE + cosine alignment loss (FP32).

    Every pair (i, j) with i < j matches predicted future block y_hat^{(i->j)} (from prefix B_0..B_i)
    against independently EMA-encoded unseen block y^{(j)} (fresh state on B_j, ZERO byte overlap)
    across all B documents in the batch at the EXACT same block index j.

    Mathematically blocks:
      - Prefix-hash shortcut (zero shared bytes between B_0..B_i and B_j)
      - Step-counting clock cheat (all negatives share identical block index j and fresh pos 0)
      - Splice/seam detector (context and target are never concatenated)
      - Over-whitening (InfoNCE preserves tight semantic clusters for high mKNN@10 / CKA)
    """
    device = out.h_blocks.device
    B = out.h_blocks.shape[0]
    temp = out.temperature.float()
    labels = torch.arange(B, device=device, dtype=torch.long)

    pair_losses: List[torch.Tensor] = []
    h1_losses: List[float] = []
    hfar_losses: List[float] = []

    with torch.amp.autocast(device_type=device.type, enabled=False):
        for (i, j), pred in out.preds_by_pair.items():
            # Keep gradients on y_future_blocks when Siamese (use_ema_target=False);
            # under EMA (use_ema_target=True), y_future_blocks already has requires_grad=False.
            tgt = out.y_future_blocks[:, j - 1, :].float()  # (B, D)
            pred_f = pred.float()  # (B, D)

            p_norm = F.normalize(pred_f, p=2, dim=-1, eps=1e-6)
            t_norm = F.normalize(tgt, p=2, dim=-1, eps=1e-6)

            logits = torch.matmul(p_norm, t_norm.T) / temp  # (B, B)
            nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            cos_loss = (1.0 - (p_norm * t_norm.detach()).sum(dim=-1)).mean()

            loss_ij = nce + cosine_weight * cos_loss
            pair_losses.append(loss_ij)

            if (j - i) == 1:
                h1_losses.append(float(nce.item()))
            else:
                hfar_losses.append(float(nce.item()))

    if not pair_losses:
        zero = out.h_online.sum() * 0.0
        return zero.float(), {}

    total = torch.stack(pair_losses).mean()
    metrics: Dict[str, float] = {
        "loss/nce_total": float(total.item()),
        "opt/temperature": float(temp.item()),
    }
    if h1_losses:
        metrics["loss/nce_h1"] = sum(h1_losses) / len(h1_losses)
    if hfar_losses:
        metrics["loss/nce_hfar"] = sum(hfar_losses) / len(hfar_losses)
    return total, metrics


# Backward-compatible alias
multi_horizon_jepa_loss = zero_overlap_multiblock_jepa_loss


def ncm_probe_loss(
    byte_logits: torch.Tensor,
    jbp_logits: torch.Tensor,
    target_bytes: torch.Tensor,
    boundary_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Phase 2 / online stop-grad NCM byte + JBP loss in FP32."""
    byte_ce = F.cross_entropy(
        byte_logits.reshape(-1, byte_logits.shape[-1]),
        target_bytes.reshape(-1),
    )
    jbp_targets = boundary_mask.float().detach()
    jbp_bce = F.binary_cross_entropy_with_logits(jbp_logits, jbp_targets)

    # Bits per byte (bpb) and JBP F1
    with torch.no_grad():
        bpb = float(byte_ce.item()) / math.log(2.0)
        preds = jbp_logits >= 0.0
        tp = (preds & boundary_mask).float().sum()
        fp = (preds & ~boundary_mask).float().sum()
        fn = (~preds & boundary_mask).float().sum()
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp(min=1.0)

    metrics = {
        "probe/byte_ce": float(byte_ce.item()),
        "probe/byte_bpb": bpb,
        "probe/jbp_bce": float(jbp_bce.item()),
        "probe/jbp_f1": float(f1.item()),
    }
    return byte_ce + jbp_bce, metrics


@torch.no_grad()
def compute_stability_diagnostics(out: JEPAForwardOutput) -> Dict[str, float]:
    """Comprehensive collapse, anti-clock, doc-SNR, and ZERO-OVERLAP predictive retrieval diagnostics."""
    h = out.h_online.detach().float()  # (B, K, D)
    valid = out.chunk_out.valid_mask  # (B, K)
    B, K, D = h.shape

    diag: Dict[str, float] = {}

    # 1. Flat valid representations -> Effective Rank & Per-Dim Std (collapse detection)
    h_flat = h[valid]  # (N_valid, D)
    if h_flat.shape[0] >= 8:
        std_per_dim = h_flat.std(dim=0)
        diag["geom/std_mean"] = float(std_per_dim.mean().item())
        diag["geom/std_min"] = float(std_per_dim.min().item())
        diag["geom/std_max"] = float(std_per_dim.max().item())
        diag["geom/norm_mean"] = float(h_flat.norm(dim=-1).mean().item())

        # Subsample to at most 1024 vectors for fast SVD effective rank
        h_svd = h_flat[:1024]
        h_centered = h_svd - h_svd.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(h_centered)
        p = (s.pow(2) + 1e-12)
        p = p / p.sum()
        entropy = -(p * torch.log(p)).sum()
        eff_rank = torch.exp(entropy)
        diag["geom/effective_rank"] = float(eff_rank.item())
        diag["geom/effective_rank_ratio"] = float(eff_rank.item() / D)

    # 1b. Document-level semantic geometry (catches regularizers that erase document means!)
    # Computes ANOVA-style between-doc vs within-doc variance and document-mean SNR + effective rank.
    if B >= 4:
        v_f = valid.float()  # (B, K)
        k_counts = v_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        doc_means = (h * v_f.unsqueeze(-1)).sum(dim=1) / k_counts  # (B, D)
        doc_mean_norm = doc_means.norm(dim=-1).mean()
        between_var = doc_means.var(dim=0, unbiased=False).mean()

        # Within-document residual variance around each doc's own mean
        resid = (h - doc_means.unsqueeze(1)) * v_f.unsqueeze(-1)
        within_var = resid.pow(2).sum() / (v_f.sum().clamp(min=1.0) * float(D))
        mean_k = k_counts.mean().clamp(min=1.0)
        # Under pure i.i.d. noise (zero doc signal), Var(doc_mean) = within_var / mean_k -> SNR = 1.0.
        # SNR < 1.0 means regularizer is actively crushing doc means! SNR >> 1.0 means strong doc semantics!
        doc_snr = between_var / (within_var / mean_k).clamp(min=1e-8)

        diag["geom/doc_mean_norm"] = float(doc_mean_norm.item())
        diag["geom/between_doc_var"] = float(between_var.item())
        diag["geom/within_doc_var"] = float(within_var.item())
        diag["geom/doc_mean_snr"] = float(doc_snr.item())

        dm_c = doc_means - doc_means.mean(dim=0, keepdim=True)
        s_dm = torch.linalg.svdvals(dm_c)
        p_dm = s_dm.pow(2) + 1e-12
        p_dm = p_dm / p_dm.sum()
        diag["geom/doc_mean_eff_rank"] = float(torch.exp(-(p_dm * torch.log(p_dm)).sum()).item())

    # 2. Consecutive chunk cosine similarity within same doc (prefix-copy detector)
    if K > 1:
        pair_v = valid[:, :-1] & valid[:, 1:]
        if pair_v.any():
            cos_consec = F.cosine_similarity(h[:, :-1], h[:, 1:], dim=-1, eps=1e-6)
            diag["geom/cos_sim_consecutive"] = float(
                (cos_consec * pair_v.float()).sum().item() / pair_v.float().sum().clamp(min=1.0).item()
            )

    # 3. Cross-document SAME-POSITION cosine similarity (step-counting clock cheat detector!)
    # If model cheats by outputting f(k), cross-doc similarity at the same k approaches 1.0.
    counts_k = valid.sum(dim=0)  # (K,)
    common_k = torch.nonzero(counts_k >= max(4, B // 2), as_tuple=False).squeeze(-1)
    if common_k.numel() > 0 and B >= 4:
        # Sample up to 16 positions for speed
        sel_k = common_k[:16]
        h_k = F.normalize(h[:, sel_k, :], p=2, dim=-1, eps=1e-6)  # (B, S, D)
        v_k = valid[:, sel_k]  # (B, S)
        # Pairwise cosine across batch at each position s: (S, B, B)
        h_sbd = h_k.transpose(0, 1)
        sim_sbb = torch.matmul(h_sbd, h_sbd.transpose(-1, -2))
        off_diag = ~torch.eye(B, device=h.device, dtype=torch.bool).unsqueeze(0)
        pair_valid_sbb = (v_k.transpose(0, 1).unsqueeze(-1) & v_k.transpose(0, 1).unsqueeze(-2)) & off_diag
        if pair_valid_sbb.any():
            diag["geom/cos_sim_cross_doc_same_pos"] = float(
                (sim_sbb * pair_valid_sbb.float()).sum().item()
                / pair_valid_sbb.float().sum().clamp(min=1.0).item()
            )

    # 4. ZERO-OVERLAP Cross-Document Retrieval Accuracy (100% un-gameable: zero shared bytes!)
    # Measures how accurately pred(h^{(i)}, j-i) identifies the true unseen future block y^{(j)}
    # among all B documents in the batch at the exact same block index j.
    if out.preds_by_pair and B >= 2:
        labels = torch.arange(B, device=h.device)
        accs_by_h: Dict[int, List[float]] = {}
        cos_by_h: Dict[int, List[float]] = {}
        copy_accs_h1: List[float] = []

        for (i, j), pred in out.preds_by_pair.items():
            gap = j - i
            p_n = F.normalize(pred.detach().float(), p=2, dim=-1, eps=1e-6)
            t_n = F.normalize(out.y_future_blocks[:, j - 1, :].detach().float(), p=2, dim=-1, eps=1e-6)
            sim = torch.matmul(p_n, t_n.T)  # (B, B)
            acc = float((sim.argmax(dim=-1) == labels).float().mean().item())
            pos_cos = float((p_n * t_n).sum(dim=-1).mean().item())
            accs_by_h.setdefault(gap, []).append(acc)
            cos_by_h.setdefault(gap, []).append(pos_cos)

            if gap == 1:
                # Baseline: raw h^{(i)} without horizon_head matching unseen y^{(i+1)}
                c_n = F.normalize(out.h_blocks[:, i, :].detach().float(), p=2, dim=-1, eps=1e-6)
                c_acc = float((torch.matmul(c_n, t_n.T).argmax(dim=-1) == labels).float().mean().item())
                copy_accs_h1.append(c_acc)

        for gap, vals in sorted(accs_by_h.items()):
            diag[f"diag/zero_overlap_ret_acc_h{gap}"] = sum(vals) / len(vals)
            diag[f"diag/zero_overlap_cos_h{gap}"] = sum(cos_by_h[gap]) / len(cos_by_h[gap])
        if 1 in accs_by_h:
            diag["diag/same_pos_retrieval_acc"] = diag["diag/zero_overlap_ret_acc_h1"]
            diag["diag/same_pos_retrieval_chance"] = 1.0 / float(B)
            diag["diag/copy_ret_acc_h1"] = sum(copy_accs_h1) / len(copy_accs_h1)
            diag["diag/gain_over_copy_h1"] = (
                diag["diag/zero_overlap_ret_acc_h1"] - diag["diag/copy_ret_acc_h1"]
            )

    # 5. Router & dynamic chunking health
    p_r = out.chunk_out.boundary_probs[:, :-1].float()
    b_r = out.chunk_out.boundary_mask
    L = b_r.shape[1]
    mean_chunks = out.chunk_out.chunk_counts.float().mean()
    diag["router/compression_ratio"] = float(L / mean_chunks.clamp(min=1.0).item())
    diag["router/boundary_prob_mean"] = float(p_r.mean().item())
    diag["router/boundary_prob_std"] = float(p_r.std().item())
    ent = -(p_r * torch.log(p_r.clamp(min=1e-6)) + (1.0 - p_r) * torch.log((1.0 - p_r).clamp(min=1e-6)))
    diag["router/boundary_entropy"] = float(ent.mean().item())

    # Chunk length distribution
    chunk_lens = []
    for b_idx in range(B):
        k_b = int(out.chunk_out.chunk_counts[b_idx].item())
        ends = out.chunk_out.chunk_end_indices[b_idx, :k_b]
        starts = F.pad(ends[:-1] + 1, (1, 0), value=0)
        lens = (ends - starts + 1).float()
        chunk_lens.append(lens)
    all_lens = torch.cat(chunk_lens)
    diag["router/chunk_len_min"] = float(all_lens.min().item())
    diag["router/chunk_len_p50"] = float(all_lens.median().item())
    diag["router/chunk_len_p95"] = float(torch.quantile(all_lens, 0.95).item())
    diag["router/chunk_len_max"] = float(all_lens.max().item())

    return diag
