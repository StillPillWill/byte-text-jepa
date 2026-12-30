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

            # Project: X in R^{B x K x M}
            X = torch.matmul(h_f, dirs)

            # Counts along each axis (require >= 4 valid samples for meaningful CF statistics)
            counts_batch = mask_f.sum(dim=0)  # (K,) valid docs at each chunk index k
            valid_k = counts_batch >= 4.0  # (K,)

            counts_seq = mask_f.sum(dim=1)  # (B,) valid chunks in each doc b
            valid_b = counts_seq >= 4.0  # (B,)

            mask_3d = mask_f.unsqueeze(-1)  # (B, K, 1)
            denom_batch = counts_batch.clamp(min=1.0).view(K, 1)  # (K, 1)
            denom_seq = counts_seq.clamp(min=1.0).view(B, 1)  # (B, 1)

            loss_batch = torch.zeros((), device=device, dtype=torch.float32)
            loss_seq = torch.zeros((), device=device, dtype=torch.float32)

            # Loop over T=17 knots to keep peak VRAM tiny on T4 while staying fully vectorized
            for idx in range(self.num_knots):
                t_val = self.t_grid[idx]
                phi_val = self.phi_target[idx]
                w_val = self.quad_weights[idx]

                angles = t_val * X  # (B, K, M)
                cos_x = torch.cos(angles) * mask_3d
                sin_x = torch.sin(angles) * mask_3d

                if valid_k.any():
                    ecf_re_b = cos_x.sum(dim=0) / denom_batch  # (K, M)
                    ecf_im_b = sin_x.sum(dim=0) / denom_batch  # (K, M)
                    err_b = (ecf_re_b - phi_val).pow(2) + ecf_im_b.pow(2)  # (K, M)
                    err_b_mean = (err_b * valid_k.float().unsqueeze(-1)).sum() / (
                        valid_k.float().sum().clamp(min=1.0) * self.num_slices
                    )
                    loss_batch = loss_batch + w_val * err_b_mean

                if valid_b.any():
                    ecf_re_s = cos_x.sum(dim=1) / denom_seq  # (B, M)
                    ecf_im_s = sin_x.sum(dim=1) / denom_seq  # (B, M)
                    err_s = (ecf_re_s - phi_val).pow(2) + ecf_im_s.pow(2)  # (B, M)
                    err_s_mean = (err_s * valid_b.float().unsqueeze(-1)).sum() / (
                        valid_b.float().sum().clamp(min=1.0) * self.num_slices
                    )
                    loss_seq = loss_seq + w_val * err_s_mean

            return loss_batch, loss_seq


def hnet_ratio_loss(
    boundary_probs: torch.Tensor,
    boundary_mask: torch.Tensor,
    target_compression_ratio: float = 6.0,
) -> torch.Tensor:
    """H-Net load-balancing compression ratio loss (FP32).

    Excludes the forced final byte (L-1) so only learned boundary decisions are penalized.
    Minimum = 1.0 when actual boundary fraction F equals 1 / target_compression_ratio;
    we return (loss - 1.0) + 0.5 * (G - 1/N)^2 so loss >= 0 and converges smoothly to 0.
    """
    p = boundary_probs[:, :-1].float()
    b = boundary_mask[:, :-1].float().detach()
    N = float(target_compression_ratio)

    F_actual = b.mean()  # detached actual boundary rate
    G_prob = p.mean()  # differentiable mean boundary probability

    # Standard H-Net ratio loss: gradient wrt G is (N/(N-1)) * (N*F - 1)
    lb = (N / (N - 1.0)) * ((N - 1.0) * F_actual * G_prob + (1.0 - F_actual) * (1.0 - G_prob))
    # Gentle quadratic anchor on G around 1/N to prevent limit-cycle oscillation around threshold 0.5
    anchor = (G_prob - (1.0 / N)).pow(2)
    return lb + 2.0 * anchor


def multi_horizon_jepa_loss(
    out: JEPAForwardOutput,
    cosine_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute multi-horizon smooth-L1 + cosine JEPA prediction loss in FP32."""
    valid_mask = out.chunk_out.valid_mask  # (B, K_max)
    y_target = out.y_target.detach().float()

    losses_by_h: List[torch.Tensor] = []
    metrics: Dict[str, float] = {}

    for n, pred in out.preds_by_horizon.items():
        tgt = y_target[:, n:, :]  # (B, K-n, D)
        pair_valid = valid_mask[:, :-n] & valid_mask[:, n:]  # (B, K-n)
        if not pair_valid.any():
            continue

        pred_f = pred.float()
        # Smooth L1 loss over valid pairs
        l1_per_pos = F.smooth_l1_loss(pred_f, tgt, reduction="none", beta=1.0).mean(dim=-1)
        l1_val = (l1_per_pos * pair_valid.float()).sum() / pair_valid.float().sum().clamp(min=1.0)

        # Cosine distance loss over valid pairs
        cos_sim = F.cosine_similarity(pred_f, tgt, dim=-1, eps=1e-6)
        cos_loss = ((1.0 - cos_sim) * pair_valid.float()).sum() / pair_valid.float().sum().clamp(
            min=1.0
        )

        h_loss = l1_val + cosine_weight * cos_loss
        losses_by_h.append(h_loss)

        if n == 1:
            metrics["loss/pred_h1_l1"] = float(l1_val.item())
            metrics["loss/pred_h1_cos"] = float(cos_loss.item())

    if not losses_by_h:
        zero = out.h_online.sum() * 0.0
        return zero.float(), metrics

    # Equal weight between h=1 and average of randomized horizons (if present)
    if len(losses_by_h) > 1 and 1 in out.preds_by_horizon:
        h1_loss = losses_by_h[0]
        rand_loss = torch.stack(losses_by_h[1:]).mean()
        total_pred = 0.5 * h1_loss + 0.5 * rand_loss
        metrics["loss/pred_h1"] = float(h1_loss.item())
        metrics["loss/pred_h_rand"] = float(rand_loss.item())
    else:
        total_pred = torch.stack(losses_by_h).mean()
        metrics["loss/pred_h1"] = float(total_pred.item())

    return total_pred, metrics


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
    """Comprehensive collapse, anti-clock, anti-prefix-copy, and predictive learning diagnostics."""
    h = out.h_online.detach().float()  # (B, K, D)
    y = out.y_target.detach().float()  # (B, K, D)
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

    # 4. Predictive quality vs trivial identity-copy baseline AND same-position retrieval accuracy!
    if 1 in out.preds_by_horizon and K > 1:
        pred1 = out.preds_by_horizon[1].detach().float()  # (B, K-1, D)
        tgt1 = y[:, 1:, :]  # (B, K-1, D)
        copy1 = h[:, :-1, :]  # trivial baseline: predict y_{k+1} = h_k
        pair_v = valid[:, :-1] & valid[:, 1:]

        if pair_v.any():
            n_pairs = pair_v.float().sum().clamp(min=1.0)
            pred_l1 = (F.smooth_l1_loss(pred1, tgt1, reduction="none").mean(dim=-1) * pair_v.float()).sum() / n_pairs
            copy_l1 = (F.smooth_l1_loss(copy1, tgt1, reduction="none").mean(dim=-1) * pair_v.float()).sum() / n_pairs
            gain = (copy_l1 - pred_l1) / copy_l1.clamp(min=1e-6)

            pred_cos = (F.cosine_similarity(pred1, tgt1, dim=-1, eps=1e-6) * pair_v.float()).sum() / n_pairs
            copy_cos = (F.cosine_similarity(copy1, tgt1, dim=-1, eps=1e-6) * pair_v.float()).sum() / n_pairs

            # Explained variance R^2
            tgt_valid = tgt1[pair_v]
            pred_valid = pred1[pair_v]
            mse_pred = (pred_valid - tgt_valid).pow(2).mean()
            var_tgt = tgt_valid.var(dim=0, unbiased=False).mean().clamp(min=1e-6)
            r2 = 1.0 - mse_pred / var_tgt

            diag["diag/pred_l1_h1"] = float(pred_l1.item())
            diag["diag/copy_baseline_l1_h1"] = float(copy_l1.item())
            diag["diag/gain_over_copy_h1"] = float(gain.item())
            diag["diag/pred_cos_h1"] = float(pred_cos.item())
            diag["diag/copy_cos_h1"] = float(copy_cos.item())
            diag["diag/pred_r2_h1"] = float(r2.item())

            # Same-position cross-document top-1 retrieval accuracy!
            # Matching pred_{b, k} against tgt_{b', k+1} at the EXACT same k across all docs b' in batch.
            # Clock cheats get pure chance (1/B); genuine semantic prediction climbs well above 1/B!
            full_valid_k = torch.nonzero(pair_v.all(dim=0), as_tuple=False).squeeze(-1)
            if full_valid_k.numel() > 0 and B >= 2:
                sel = full_valid_k[:16]
                p_norm = F.normalize(pred1[:, sel, :], p=2, dim=-1, eps=1e-6).transpose(0, 1)  # (S, B, D)
                t_norm = F.normalize(tgt1[:, sel, :], p=2, dim=-1, eps=1e-6).transpose(0, 1)  # (S, B, D)
                logits = torch.matmul(p_norm, t_norm.transpose(-1, -2))  # (S, B, B)
                top1 = logits.argmax(dim=-1)  # (S, B)
                labels = torch.arange(B, device=h.device).unsqueeze(0).expand_as(top1)
                acc = (top1 == labels).float().mean()
                diag["diag/same_pos_retrieval_acc"] = float(acc.item())
                diag["diag/same_pos_retrieval_chance"] = 1.0 / float(B)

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
