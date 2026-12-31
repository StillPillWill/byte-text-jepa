import torch
import torch.nn.functional as F

from jepa_model.config import ModelConfig
from jepa_model.losses import (
    DualAxisSIGReg,
    compute_stability_diagnostics,
    hnet_ratio_loss,
    multi_horizon_jepa_loss,
    ncm_probe_loss,
)
from jepa_model.model import ByteTextJEPA
from jepa_model.primitives import GatedDeltaNet, _chunkwise_gated_deltanet_fp32


def _naive_gated_deltanet_fp32(q, k, v, g, beta, initial_state=None):
    """Exact step-by-step reference recurrence for Gated DeltaNet."""
    B, H, L, D = q.shape
    S = (
        torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.clone().float()
    )
    outs = []
    for t in range(L):
        alpha = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        S_dec = alpha * S
        k_t = k[:, :, t, :]  # (B, H, D)
        v_t = v[:, :, t, :]
        q_t = q[:, :, t, :]
        b_t = beta[:, :, t].unsqueeze(-1)  # (B, H, 1)

        v_old = torch.einsum("bhij,bhi->bhj", S_dec, k_t)
        u_eff = b_t * (v_t - v_old)
        S = S_dec + torch.einsum("bhi,bhj->bhij", k_t, u_eff)
        o_t = torch.einsum("bhij,bhi->bhj", S, q_t)
        outs.append(o_t)
    return torch.stack(outs, dim=2), S


def test_chunkwise_deltanet_matches_reference_forward_and_backward():
    torch.manual_seed(0)
    B, H, L, D = 2, 4, 75, 16  # non-multiple of chunk_size=32
    q = F.normalize(torch.randn(B, H, L, D), p=2, dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(B, H, L, D), p=2, dim=-1).detach().requires_grad_(True)
    v = torch.randn(B, H, L, D, requires_grad=True)
    g = (-F.softplus(torch.randn(B, H, L)).clamp(max=5.0)).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, H, L)).detach().requires_grad_(True)

    # Clone leaves for reference
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    g_ref = g.detach().clone().requires_grad_(True)
    b_ref = beta.detach().clone().requires_grad_(True)

    out_wy, S_wy = _chunkwise_gated_deltanet_fp32(q, k, v, g, beta, chunk_size=32)
    out_ref, S_ref = _naive_gated_deltanet_fp32(q_ref, k_ref, v_ref, g_ref, b_ref)

    assert (out_wy - out_ref).abs().max().item() < 1e-4
    assert (S_wy - S_ref).abs().max().item() < 1e-4

    # Backward gradient parity across all 5 inputs
    grad_out = torch.randn_like(out_wy)
    (out_wy * grad_out).sum().backward()
    (out_ref * grad_out).sum().backward()

    for t1, t2 in [(q, q_ref), (k, k_ref), (v, v_ref), (g, g_ref), (beta, b_ref)]:
        assert (t1.grad - t2.grad).abs().max().item() < 2e-4


def test_deltanet_step_matches_forward():
    torch.manual_seed(1)
    layer = GatedDeltaNet(dim=64, num_heads=2, head_dim=32, conv_kernel_size=4, chunk_size=16)
    x = torch.randn(2, 20, 64)
    y_par, s_par = layer(x)

    conv_state = torch.zeros(2, 3 * 64, 3)
    rec_state = torch.zeros(2, 2, 32, 32)
    ys = []
    for t in range(20):
        y_t, conv_state, rec_state = layer.step(x[:, t], conv_state, rec_state)
        ys.append(y_t)
    y_seq = torch.stack(ys, dim=1)

    assert (y_par - y_seq).abs().max().item() < 1e-4
    assert (s_par - rec_state).abs().max().item() < 1e-4


def test_strict_causality():
    torch.manual_seed(2)
    cfg = ModelConfig(d_byte=64, byte_num_heads=2, d_model=128, num_layers=4, num_heads=4, num_kv_heads=2, ffn_hidden=256)
    model = ByteTextJEPA(cfg, include_ncm=False).eval()

    x1 = torch.randint(0, 256, (2, 128))
    x2 = x1.clone()
    # Mutate only the second half of bytes
    x2[:, 64:] = (x2[:, 64:] + 17) % 256

    with torch.no_grad():
        out1 = model(x1, horizons=[1])
        out2 = model(x2, horizons=[1])

    # Every chunk whose end byte t_k < 64 MUST be bit-for-bit identical (up to float tolerance)
    for b in range(2):
        k_prefix = int((out1.chunk_out.boundary_mask[b, :64]).sum().item())
        assert torch.equal(out1.chunk_out.boundary_mask[b, :64], out2.chunk_out.boundary_mask[b, :64])
        if k_prefix > 0:
            diff = (out1.h_online[b, :k_prefix] - out2.h_online[b, :k_prefix]).abs().max().item()
            assert diff < 1e-5, f"Causality violated in prefix chunks: max diff={diff}"

    # Zero-overlap target invariance: mutating prefix block 0 MUST NOT change y_future_blocks (blocks 1..M-1)
    x3 = x1.clone()
    blk_len = out1.block_len_bytes
    x3[:, :blk_len] = (x3[:, :blk_len] + 29) % 256
    with torch.no_grad():
        out3 = model(x3, horizons=[1])
    target_diff = (out1.y_future_blocks - out3.y_future_blocks).abs().max().item()
    assert target_diff == 0.0, f"Prefix leaked into future target blocks! diff={target_diff}"


def test_ncm_hard_stop_gradient_isolation():
    torch.manual_seed(3)
    cfg = ModelConfig(d_byte=64, byte_num_heads=2, d_model=128, num_layers=4, num_heads=4, num_kv_heads=2, ffn_hidden=256)
    model = ByteTextJEPA(cfg, include_ncm=True)

    byte_ids = torch.randint(0, 256, (4, 96))
    out = model(byte_ids, horizons=[1])

    # Backward ONLY through NCM decoder
    byte_logits, jbp_logits = model.ncm_decoder(
        out.h_online, out.chunk_out.byte_to_chunk, byte_ids
    )
    loss_ncm, _ = ncm_probe_loss(byte_logits, jbp_logits, byte_ids, out.chunk_out.boundary_mask)
    loss_ncm.backward()

    # Every core parameter MUST have zero/None gradient
    for name, p in list(model.byte_frontend.named_parameters()) + list(model.backbone.named_parameters()):
        assert p.grad is None, f"Gradient leaked into core parameter {name} from NCM decoder!"

    # NCM parameters MUST receive gradients
    ncm_grad_sum = sum(p.grad.abs().sum().item() for p in model.ncm_parameters() if p.grad is not None)
    assert ncm_grad_sum > 0.0


def test_router_receives_nonzero_task_gradients_without_ratio_loss():
    """Verify the biased nonlinear STE entry passes task gradients into router_q/router_k."""
    torch.manual_seed(4)
    cfg = ModelConfig(d_byte=64, byte_num_heads=2, d_model=128, num_layers=4, num_heads=4, num_kv_heads=2, ffn_hidden=256)
    model = ByteTextJEPA(cfg, include_ncm=False)

    byte_ids = torch.randint(0, 256, (4, 128))
    out = model(byte_ids, horizons=[1])
    loss_pred, _ = multi_horizon_jepa_loss(out)
    loss_pred.backward()

    q_grad = model.byte_frontend.router_q.weight.grad.abs().sum().item()
    k_grad = model.byte_frontend.router_k.weight.grad.abs().sum().item()
    assert q_grad > 0.0, "router_q received zero task gradient!"
    assert k_grad > 0.0, "router_k received zero task gradient!"


def test_dual_axis_sigreg_detects_clock_and_prefix_copy_cheats():
    torch.manual_seed(5)
    sigreg = DualAxisSIGReg(num_slices=256, num_knots=17, t_max=3.0)
    B, K, D = 16, 32, 64
    valid = torch.ones(B, K, dtype=torch.bool)

    # 1. Healthy isotropic Gaussian -> both losses tiny
    h_iso = torch.randn(B, K, D)
    sb_iso, ss_iso = sigreg(h_iso, valid)

    # 2. Pure step-counting clock cheat: h_{b, k} = f(k) (identical across docs b)
    clock = torch.randn(1, K, D).expand(B, K, D)
    sb_clk, ss_clk = sigreg(clock, valid)
    assert sb_clk > 5.0 * sb_iso, f"Batch SIGReg failed to catch clock cheat: {sb_clk} vs {sb_iso}"

    # 3. Pure prefix-copy cheat: h_{b, k} = g(b) (identical across chunks k)
    prefix = torch.randn(B, 1, D).expand(B, K, D)
    sb_pre, ss_pre = sigreg(prefix, valid)
    assert ss_pre > 5.0 * ss_iso, f"Seq SIGReg failed to catch prefix-copy cheat: {ss_pre} vs {ss_iso}"

    # 4. Semantic document-mean invariance: shifting each doc by a distinct mean mu_b must NOT penalize seq SIGReg
    doc_means = torch.randn(B, 1, D) * 3.0
    torch.manual_seed(99)
    _, ss_base = sigreg(h_iso, valid)
    torch.manual_seed(99)
    _, ss_shifted = sigreg(h_iso + doc_means, valid)
    assert abs(ss_base.item() - ss_shifted.item()) < 1e-4, (
        f"Seq SIGReg penalized document semantic mean: {ss_base} vs {ss_shifted}"
    )


def test_end_to_end_forward_backward_and_diagnostics():
    torch.manual_seed(6)
    cfg = ModelConfig()
    model = ByteTextJEPA(cfg, include_ncm=True)

    byte_ids = torch.randint(0, 256, (8, 128))
    out = model(byte_ids)
    loss_pred, _ = multi_horizon_jepa_loss(out)
    lr = hnet_ratio_loss(out.chunk_out.boundary_probs, out.chunk_out.boundary_mask)
    total = loss_pred + 0.5 * lr
    total.backward()

    diag = compute_stability_diagnostics(out)
    assert "geom/effective_rank" in diag
    assert "geom/doc_mean_snr" in diag
    assert "diag/zero_overlap_ret_acc_h1" in diag
    assert "router/compression_ratio" in diag
    assert torch.isfinite(total)


def test_ncm_streaming_jbp_generation_runs():
    """Verify paper-faithful Multiscale RVQ-VAE + Next-Scale Parallel NCM Generator."""
    from jepa_model.ncm_decoder import MultiscaleRVQVAE, NextScaleNCMGenerator

    torch.manual_seed(7)
    B, L, D_jepa = 2, 64, 128
    rvq = MultiscaleRVQVAE(vocab_size=256, dim=64, codebook_size=32, strides=(16, 4, 1))
    gen = NextScaleNCMGenerator(
        jepa_dim=D_jepa,
        rvq_dim=64,
        codebook_size=32,
        strides=(16, 4, 1),
        seq_len_bytes=L,
        gen_dim=64,
        num_layers=2,
        num_heads=4,
    )

    byte_ids = torch.randint(0, 256, (B, L))
    logits_per_scale, commit_loss, indices, utils = rvq(byte_ids)
    assert len(logits_per_scale) == 3 and all(l.shape == (B, L, 256) for l in logits_per_scale)
    assert [idx.shape for idx in indices] == [(B, 4), (B, 16), (B, 64)]

    jepa_h = torch.randn(B, 10, D_jepa, requires_grad=True)
    valid = torch.ones(B, 10, dtype=torch.bool)
    chunk_ends = torch.linspace(5, L - 1, 10, dtype=torch.long).unsqueeze(0).expand(B, -1)
    _, cum_states, _, _, _ = rvq.encode_multiscale(byte_ids)
    scale_logits = gen(jepa_h, valid, cum_states, chunk_end_indices=chunk_ends)
    assert [s.shape for s in scale_logits] == [(B, 4, 32), (B, 16, 32), (B, 64, 32)]

    # Verify hard stop-gradient into JEPA concepts
    sum(s.sum() for s in scale_logits).backward()
    assert jepa_h.grad is None, "Gradient leaked into JEPA concepts from NextScaleNCMGenerator!"

    # Verify 3-step parallel coarse-to-fine generation
    gen_bytes, sampled = gen.generate_parallel(
        jepa_h.detach(), valid, rvq, temperature=0.0, chunk_end_indices=chunk_ends
    )
    assert gen_bytes.shape == (B, L)
    assert [s.shape for s in sampled] == [(B, 4), (B, 16), (B, 64)]


def test_muon_optimizer_partition_and_step():
    from jepa_model.optim import Muon, partition_muon_and_adamw_params, zeropower_via_newtonschulz5

    torch.manual_seed(8)
    # Check Newton-Schulz orthogonality: X^T X approx I
    G = torch.randn(32, 16)
    O = zeropower_via_newtonschulz5(G, steps=5)
    gram = O.T @ O
    assert (gram - torch.eye(16)).abs().max().item() < 0.35

    cfg = ModelConfig(d_byte=64, byte_num_heads=2, d_model=128, num_layers=4, num_heads=4, num_kv_heads=2, ffn_hidden=256)
    model = ByteTextJEPA(cfg, include_ncm=True)
    muon_p, adamw_p = partition_muon_and_adamw_params(model)
    assert len(muon_p) > 0 and len(adamw_p) > 0
    assert all(p.ndim == 2 for p in muon_p)

    # Every core parameter is accounted for exactly once
    core_ids = {id(p) for p in model.core_parameters()}
    part_ids = {id(p) for p in muon_p} | {id(p) for p in adamw_p}
    assert core_ids == part_ids

    opt_m = Muon(muon_p, lr=0.015)
    opt_a = torch.optim.AdamW(adamw_p, lr=3e-4)
    out = model(torch.randint(0, 256, (4, 128)))
    loss, _ = multi_horizon_jepa_loss(out)
    loss.backward()
    opt_m.step()
    opt_a.step()


def test_zero_overlap_nce_blocks_clock_and_prefix_hash_shortcuts():
    """Verify both step-counting clocks and independent prefix hashes get chance-level InfoNCE loss."""
    import math
    from jepa_model.losses import zero_overlap_multiblock_jepa_loss
    from jepa_model.model import JEPAForwardOutput

    torch.manual_seed(9)
    B, M, D = 32, 4, 64
    chance_ce = math.log(B)
    temp = torch.tensor(0.1)

    def _dummy_out(preds, targets):
        dummy_h = torch.randn(B, 8, D)
        return JEPAForwardOutput(
            chunk_out=None,
            h_online=dummy_h,
            h_blocks=torch.randn(B, M, D),
            y_future_blocks=targets,
            preds_by_pair=preds,
            temperature=temp,
            num_blocks=M,
            block_len_bytes=128,
        )

    # 1. Pure clock cheat: identical vector across all docs b at each block j
    clock_tgt = torch.randn(1, M - 1, D).expand(B, M - 1, D)
    clock_pred = {(0, 1): clock_tgt[:, 0, :]}
    loss_clk, _ = zero_overlap_multiblock_jepa_loss(_dummy_out(clock_pred, clock_tgt), cosine_weight=0.0)
    assert abs(loss_clk.item() - chance_ce) < 1e-3, f"Clock cheat beat chance: {loss_clk.item()} vs {chance_ce}"

    # 2. Uncorrelated prefix-hash cheat: pred(B0) is a random doc hash independent of unseen B1
    hash_pred = {(0, 1): torch.randn(B, D)}
    unseen_tgt = torch.randn(B, M - 1, D)
    loss_hash, _ = zero_overlap_multiblock_jepa_loss(_dummy_out(hash_pred, unseen_tgt), cosine_weight=0.0)
    assert loss_hash.item() > chance_ce - 0.3, f"Prefix hash cheated InfoNCE: {loss_hash.item()} vs {chance_ce}"
