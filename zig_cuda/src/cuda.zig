const std = @import("std");

pub const Stream = ?*anyopaque;
pub const CublasHandle = ?*anyopaque;

pub const CudaMemcpyKind = enum(c_int) {
    host_to_host = 0,
    host_to_device = 1,
    device_to_host = 2,
    device_to_device = 3,
};

extern "c" fn cudaMalloc(devPtr: *?*anyopaque, size: usize) c_int;
extern "c" fn cudaFree(devPtr: ?*anyopaque) c_int;
extern "c" fn cudaHostAlloc(pHost: *?*anyopaque, size: usize, flags: c_uint) c_int;
extern "c" fn cudaFreeHost(ptr: ?*anyopaque) c_int;
extern "c" fn cudaMemGetInfo(free: *usize, total: *usize) c_int;
extern "c" fn cudaMemcpyAsync(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int, stream: Stream) c_int;
extern "c" fn cudaMemsetAsync(devPtr: ?*anyopaque, value: c_int, count: usize, stream: Stream) c_int;
extern "c" fn cudaStreamCreate(pStream: *Stream) c_int;
extern "c" fn cudaStreamDestroy(stream: Stream) c_int;
extern "c" fn cudaStreamSynchronize(stream: Stream) c_int;
extern "c" fn cudaGetErrorString(err: c_int) [*:0]const u8;

// =========================================================================
// 1. cuBLAS Handle & Tensor Core GEMMs (TF32 & 142-TFLOPS BF16)
// =========================================================================
pub extern "c" fn jepa_cublas_create() CublasHandle;
pub extern "c" fn jepa_cublas_destroy(handle: CublasHandle) void;

pub extern "c" fn jepa_gemm_f32(
    handle: CublasHandle, stream: Stream,
    trans_a: c_int, trans_b: c_int, M: c_int, N: c_int, K: c_int,
    alpha: f32, A: [*]const f32, B: [*]const f32, beta: f32, C: [*]f32,
) c_int;

pub extern "c" fn jepa_gemm_bf16(
    handle: CublasHandle, stream: Stream,
    trans_a: c_int, trans_b: c_int, M: c_int, N: c_int, K: c_int,
    alpha: f32, A: [*]const u16, B: [*]const u16, beta: f32, C: [*]u16,
) c_int;

pub extern "c" fn jepa_gemm_bf16_f32out(
    handle: CublasHandle, stream: Stream,
    trans_a: c_int, trans_b: c_int, M: c_int, N: c_int, K: c_int,
    alpha: f32, A: [*]const u16, B: [*]const u16, beta: f32, C: [*]f32,
) c_int;

// =========================================================================
// 2. Vectorized Elementwise, Fused Residual-RMSNorm, Casts, Conv1d, RoPE, Emb
// =========================================================================
pub extern "c" fn jepa_rmsnorm_fwd(
    stream: Stream, x: [*]const f32, weight: [*]const f32,
    out: [*]f32, inv_rms: ?[*]f32, rows: c_int, dim: c_int, eps: f32,
) void;

pub extern "c" fn jepa_residual_rmsnorm_fwd(
    stream: Stream, x: [*]f32, sublayer: [*]const f32, weight: [*]const f32,
    out: [*]f32, inv_rms: ?[*]f32, rows: c_int, dim: c_int, eps: f32,
) void;

pub extern "c" fn jepa_rmsnorm_bwd(
    stream: Stream, dout: [*]const f32, x: [*]const f32, weight: [*]const f32,
    inv_rms: [*]const f32, dx: [*]f32, dweight: [*]f32, rows: c_int, dim: c_int,
) void;

pub extern "c" fn jepa_swiglu_fwd(stream: Stream, gate: [*]const f32, up: [*]const f32, out: [*]f32, n: c_int) void;
pub extern "c" fn jepa_swiglu_bwd(
    stream: Stream, dout: [*]const f32, gate: [*]const f32, up: [*]const f32,
    dgate: [*]f32, dup: [*]f32, n: c_int,
) void;

pub extern "c" fn jepa_cast_f32_to_bf16(stream: Stream, src: [*]const f32, dst: [*]u16, n: c_int) void;
pub extern "c" fn jepa_cast_bf16_to_f32(stream: Stream, src: [*]const u16, dst: [*]f32, n: c_int) void;

pub extern "c" fn jepa_causal_conv1d_silu_fwd(
    stream: Stream, x: [*]const f32, weight: [*]const f32, bias: [*]const f32,
    out: [*]f32, B: c_int, L: c_int, C: c_int,
) void;

pub extern "c" fn jepa_causal_conv1d_silu_bwd(
    stream: Stream, dout: [*]const f32, x: [*]const f32, weight: [*]const f32, bias: [*]const f32,
    dx: [*]f32, dweight: [*]f32, dbias: [*]f32, B: c_int, L: c_int, C: c_int,
) void;

pub extern "c" fn jepa_rope_fwd(stream: Stream, q: [*]f32, k: [*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int, D_h: c_int, theta: f32) void;
pub extern "c" fn jepa_rope_bwd(stream: Stream, dq: [*]f32, dk: [*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int, D_h: c_int, theta: f32) void;

pub extern "c" fn jepa_embedding_fwd(stream: Stream, byte_ids: [*]const u8, table: [*]const f32, out: [*]f32, N: c_int, D: c_int) void;
pub extern "c" fn jepa_embedding_bwd(stream: Stream, byte_ids: [*]const u8, dout: [*]const f32, dtable: [*]f32, N: c_int, D: c_int) void;

pub extern "c" fn jepa_add_inplace(stream: Stream, a: [*]f32, b: [*]const f32, n: c_int) void;
pub extern "c" fn jepa_sub_inplace(stream: Stream, a: [*]f32, b: [*]const f32, n: c_int) void;
pub extern "c" fn jepa_add_row_bias_fwd(stream: Stream, x: [*]const f32, bias_row: [*]const f32, out: [*]f32, B: c_int, D: c_int) void;
pub extern "c" fn jepa_add_row_bias_bwd(stream: Stream, dx: [*]const f32, dbias_row: [*]f32, B: c_int, D: c_int, scale: f32) void;
pub extern "c" fn jepa_add_pos_emb_fwd(stream: Stream, x: [*]f32, pos_emb: [*]const f32, B: c_int, L: c_int, D: c_int) void;
pub extern "c" fn jepa_add_pos_emb_bwd(stream: Stream, dx: [*]const f32, dpos_emb: [*]f32, B: c_int, L: c_int, D: c_int) void;
pub extern "c" fn jepa_gather_i32_emb_fwd(stream: Stream, ids: [*]const i32, table: [*]const f32, out: [*]f32, N: c_int, D: c_int) void;
pub extern "c" fn jepa_gather_i32_emb_bwd(stream: Stream, ids: [*]const i32, dout: [*]const f32, dtable: [*]f32, N: c_int, D: c_int) void;
pub extern "c" fn jepa_u8_to_i32(stream: Stream, src: [*]const u8, dst: [*]i32, n: c_int) void;
pub extern "c" fn jepa_argmax_rows(stream: Stream, logits: [*]const f32, out_ids: [*]i32, N: c_int, V: c_int) void;
pub extern "c" fn jepa_ema_update(stream: Stream, ema: [*]f32, src: [*]const f32, n: c_int, decay: f32) void;
pub extern "c" fn jepa_qkv_split_bhl(stream: Stream, qkv: [*]const f32, q: [*]f32, k: [*]f32, v: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_qkv_merge_bhl(stream: Stream, dq: [*]const f32, dk: [*]const f32, dv: [*]const f32, dqkv: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_l2norm_hd32_fwd(stream: Stream, x: [*]const f32, y: [*]f32, N_vecs: c_int, eps: f32) void;
pub extern "c" fn jepa_l2norm_hd32_bwd(stream: Stream, dy: [*]const f32, x: [*]const f32, dx: [*]f32, N_vecs: c_int, eps: f32) void;
pub extern "c" fn jepa_deltanet_gate_fwd(stream: Stream, a_blh: [*]const f32, b_blh: [*]const f32, A_log: [*]const f32, dt_bias: [*]const f32, g_bhl: [*]f32, beta_bhl: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_deltanet_gate_bwd(stream: Stream, dg_bhl: [*]const f32, dbeta_bhl: [*]const f32, a_blh: [*]const f32, b_blh: [*]const f32, A_log: [*]const f32, dt_bias: [*]const f32, da_blh: [*]f32, db_blh: [*]f32, dA_log: [*]f32, ddt_bias: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_head_rmsnorm_silu_fwd(stream: Stream, o_bhl: [*]const f32, z_blh: [*]const f32, nw: [*]const f32, out_blh: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_head_rmsnorm_silu_bwd(stream: Stream, dout_blh: [*]const f32, o_bhl: [*]const f32, z_blh: [*]const f32, nw: [*]const f32, do_bhl: [*]f32, dz_blh: [*]f32, dnw: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_transpose_blhd_to_bhld(stream: Stream, src: [*]const f32, dst: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_transpose_bhld_to_blhd(stream: Stream, src: [*]const f32, dst: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_slice_future_blocks_u8(stream: Stream, src: [*]const u8, dst: [*]u8, B: c_int, L: c_int, M: c_int, blk_len: c_int) void;
pub extern "c" fn jepa_gather_block_slice(stream: Stream, h_blocks: [*]const f32, out: [*]f32, B: c_int, M: c_int, D: c_int, blk_idx: c_int) void;
pub extern "c" fn jepa_scatter_add_block_slice(stream: Stream, grad: [*]const f32, dh_blocks: [*]f32, B: c_int, M: c_int, D: c_int, blk_idx: c_int, scale: f32) void;

// =========================================================================
// 3. Phase 1 JEPA Sequence Mixers
// =========================================================================
pub extern "c" fn jepa_deltanet_sram_fwd(
    stream: Stream,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, beta: [*]const f32,
    valid_mask: ?[*]const u8, out: [*]f32, final_state: ?[*]f32, state_ckpts: ?[*]u16,
    B: c_int, H: c_int, L: c_int,
) void;

pub extern "c" fn jepa_deltanet_fused_fwd(
    stream: Stream,
    q_raw: [*]const f32, k_raw: [*]const f32, v: [*]const f32, z: [*]const f32,
    a_in: [*]const f32, b_in: [*]const f32,
    A_log: [*]const f32, dt_bias: [*]const f32, norm_w: [*]const f32,
    valid_mask: ?[*]const u8, out_gated: [*]f32, state_ckpts: ?[*]u16,
    B: c_int, H: c_int, L: c_int, rms_eps: f32,
) void;

pub extern "c" fn jepa_deltanet_sram_bwd(
    stream: Stream,
    dout: [*]const f32, q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, beta: [*]const f32,
    valid_mask: ?[*]const u8, state_ckpts: [*]const u16,
    dq: [*]f32, dk: [*]f32, dv: [*]f32, dg: [*]f32, dbeta: [*]f32,
    B: c_int, H: c_int, L: c_int,
) void;

pub extern "c" fn jepa_qsa_gqa_fwd(
    stream: Stream, q: [*]const f32, k: [*]const f32, v: [*]const f32,
    valid_mask: ?[*]const u8, out: [*]f32, lse: ?[*]f32,
    B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) void;

pub extern "c" fn jepa_qsa_gqa_bwd(
    stream: Stream, dout: [*]const f32, out: [*]const f32, lse: [*]const f32,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, valid_mask: ?[*]const u8,
    dq: [*]f32, dk: [*]f32, dv: [*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) void;

// =========================================================================
// 4. H-Net Router, InfoNCE, VICReg, Grad Clip, Muon (FP32 & BF16), AdamW
// =========================================================================
pub extern "c" fn jepa_hnet_route_and_pack(
    stream: Stream,
    h_byte: [*]const f32, router_q: [*]const f32, router_k: [*]const f32,
    probs: [*]f32, bmask: [*]u8, packed_h: [*]f32, chunk_conf: [*]f32,
    chunk_ends: [*]i32, valid_mask: [*]u8, chunk_counts: [*]i32,
    B: c_int, L: c_int, D_byte: c_int, K_cap: c_int,
) void;

pub extern "c" fn jepa_causal_block_pool(
    stream: Stream, h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
    h_blocks: [*]f32, B: c_int, K_cap: c_int, D: c_int, M: c_int, block_len: c_int,
) void;

pub extern "c" fn jepa_causal_block_pool_bwd(
    stream: Stream, dh_blocks: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
    dh_online: [*]f32, B: c_int, K_cap: c_int, D: c_int, M: c_int, block_len: c_int,
) void;

pub extern "c" fn jepa_hnet_pack_bwd(
    stream: Stream, dpacked_h: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
    dh_byte: [*]f32, B: c_int, L: c_int, D: c_int, K_cap: c_int,
) void;

pub extern "c" fn jepa_cosine_router_bwd(
    stream: Stream, dprobs: [*]const f32, rq: [*]const f32, rk: [*]const f32,
    d_rq: [*]f32, d_rk: [*]f32, B: c_int, L: c_int, D_byte: c_int,
) void;

pub extern "c" fn jepa_router_ratio_loss_bwd(
    stream: Stream, probs: [*]const f32, bmask: [*]const u8,
    dprobs: [*]f32, out_loss: [*]f32, scratch_2f: [*]f32,
    B: c_int, L: c_int, target_ratio: f32, loss_weight: f32,
) void;

pub extern "c" fn jepa_infonce_fwd_bwd(
    cublas: CublasHandle, stream: Stream,
    pred: [*]const f32, tgt: [*]const f32, dpred: [*]f32, dtgt: ?[*]f32,
    out_loss: [*]f32, out_acc: [*]f32, scratch: [*]f32,
    B: c_int, D: c_int, temp: f32, cosine_weight: f32,
) void;

pub extern "c" fn jepa_infonce_pool_fwd_bwd(
    cublas: CublasHandle, stream: Stream,
    pred: [*]const f32, pool: [*]const f32, dpred: ?[*]f32,
    out_loss: [*]f32, out_acc: [*]f32, out_indoc_acc: ?[*]f32,
    scratch: [*]f32,
    B: c_int, N_pool: c_int, M_blocks: c_int, block_j: c_int, D: c_int,
    temp: f32, cosine_weight: f32,
) void;

pub extern "c" fn jepa_vicreg_var_cov_fwd_bwd(
    cublas: CublasHandle, stream: Stream,
    h: [*]const f32, dh: [*]f32, out_var_loss: [*]f32, out_cov_loss: [*]f32,
    scratch: [*]f32, N: c_int, D: c_int, var_weight: f32, cov_weight: f32,
) void;

pub extern "c" fn jepa_grad_norm_sq_accum(
    stream: Stream, grad: [*]const f32, norm_sq: [*]f32, nonfinite_flag: ?[*]i32, n: c_int,
) void;

pub extern "c" fn jepa_grad_clip_scale(
    stream: Stream, grad: [*]f32, norm_sq: [*]const f32, n: c_int, max_norm: f32,
) void;

pub extern "c" fn jepa_adamw_step(
    stream: Stream, param: [*]f32, grad: [*]const f32, m: [*]f32, v: [*]f32,
    n: c_int, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: c_int,
) void;

pub extern "c" fn jepa_muon_step(
    cublas: CublasHandle, stream: Stream,
    param: [*]f32, grad: [*]const f32, mom_buf: [*]f32, scratch: [*]f32,
    rows: c_int, cols: c_int, lr: f32, momentum: f32, wd: f32,
) void;

pub extern "c" fn jepa_muon_step_bf16(
    cublas: CublasHandle, stream: Stream,
    param: [*]f32, grad: [*]const f32, mom_buf: [*]f32, scratch: [*]f32,
    rows: c_int, cols: c_int, lr: f32, momentum: f32, wd: f32,
) void;

// =========================================================================
// 5. Phase 2 NCM: Multiscale RVQ-VAE + Block-Causal Next-Scale Attention
// =========================================================================
pub extern "c" fn jepa_rvq_quantize_ema_fwd(
    cublas: CublasHandle, stream: Stream,
    z: [*]const f32, codebook: [*]f32, ema_cluster: [*]f32, ema_embed_sum: [*]f32,
    out_indices: [*]i32, out_z_q: [*]f32, out_commit_loss: [*]f32,
    scratch: [*]f32, N: c_int, V: c_int, D: c_int, update_ema: c_int, ema_decay: f32,
) void;

pub extern "c" fn jepa_rvq_bwd(
    stream: Stream, dz_q: [*]const f32, z: [*]const f32, z_q: [*]const f32,
    dz: [*]f32, N: c_int, D: c_int, commit_weight: f32,
) void;

pub extern "c" fn jepa_ncm_block_causal_fwd(
    stream: Stream, q: [*]const f32, k: [*]const f32, v: [*]const f32,
    scale_id: [*]const i32, valid_mask: ?[*]const u8,
    out: [*]f32, lse: ?[*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) void;

pub extern "c" fn jepa_ncm_block_causal_bwd(
    stream: Stream, dout: [*]const f32, out: [*]const f32, lse: [*]const f32,
    q: [*]const f32, k: [*]const f32, v: [*]const f32,
    scale_id: [*]const i32, valid_mask: ?[*]const u8,
    dq: [*]f32, dk: [*]f32, dv: [*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) void;

pub extern "c" fn jepa_cross_entropy_fwd_bwd(
    stream: Stream, logits: [*]const f32, targets: [*]const i32,
    dlogits: ?[*]f32, out_loss: [*]f32, out_acc: ?[*]f32,
    N: c_int, V: c_int, loss_scale: f32,
) void;

pub extern "c" fn jepa_downsample_avg_1d(stream: Stream, in: [*]const f32, out: [*]f32, B: c_int, L_in: c_int, D: c_int, stride: c_int) void;
pub extern "c" fn jepa_downsample_avg_bwd_1d(stream: Stream, dout: [*]const f32, din: [*]f32, B: c_int, L_in: c_int, D: c_int, stride: c_int) void;
pub extern "c" fn jepa_upsample_add_1d(stream: Stream, coarse: [*]const f32, fine_acc: [*]f32, B: c_int, L_fine: c_int, D: c_int, stride: c_int) void;
pub extern "c" fn jepa_upsample_add_bwd_1d(stream: Stream, dfine: [*]const f32, dcoarse: [*]f32, B: c_int, L_fine: c_int, D: c_int, stride: c_int) void;
pub extern "c" fn jepa_ncm_pack_seq(stream: Stream, cond: [*]const f32, s_proj: [*]const f32, pos_emb: [*]const f32, seq_out: [*]f32, B: c_int, L_seq: c_int, P_prefix: c_int, s0_len: c_int, D: c_int) void;
pub extern "c" fn jepa_ncm_unpack_grad(stream: Stream, dseq: [*]const f32, dcond: [*]f32, ds_proj: ?[*]f32, dpos_emb: ?[*]f32, B: c_int, L_seq: c_int, P_prefix: c_int, s0_len: c_int, D: c_int) void;
pub extern "c" fn jepa_ncm_strip_prefix(stream: Stream, seq_in: [*]const f32, out_no_prefix: [*]f32, B: c_int, L_seq: c_int, P_prefix: c_int, D: c_int) void;
pub extern "c" fn jepa_ncm_pad_prefix_grad(stream: Stream, dout_no_prefix: [*]const f32, dseq_out: [*]f32, B: c_int, L_seq: c_int, P_prefix: c_int, D: c_int) void;
pub extern "c" fn jepa_gather_ncm_prefix(stream: Stream, h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8, pred_1n: [*]const f32, prefix_out: [*]f32, B: c_int, K_cap: c_int, D: c_int, block_i: c_int, blk_len: c_int, P_prefix: c_int) void;
pub extern "c" fn jepa_scatter_ncm_prefix_bwd(stream: Stream, dprefix: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8, dh_online: ?[*]f32, dpred_out: ?[*]f32, B: c_int, K_cap: c_int, D: c_int, block_i: c_int, blk_len: c_int, P_prefix: c_int, chunk_scale: f32) void;
pub extern "c" fn jepa_hnet_dechunk_causal_fwd(stream: Stream, z_chunks: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8, probs: [*]const f32, h_byte: [*]const f32, out: [*]f32, B: c_int, L: c_int, K_cap: c_int, D: c_int) void;
pub extern "c" fn jepa_hnet_dechunk_causal_bwd(stream: Stream, dout: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8, probs: [*]const f32, dz_chunks: [*]f32, dh_byte_accum: ?[*]f32, B: c_int, L: c_int, K_cap: c_int, D: c_int, skip_scale: f32) void;
pub extern "c" fn jepa_selective_byte_ce_fwd_bwd(stream: Stream, logits: [*]const f32, conf_logit: [*]const f32, targets: [*]const u8, dlogits: ?[*]f32, dconf_logit: ?[*]f32, out_stats_4f: ?[*]f32, B: c_int, L: c_int, loss_scale: f32, aux_w: f32, abstain_tau: f32) void;
pub extern "c" fn jepa_clamped_grad_add(stream: Stream, jepa_grad: [*]f32, dec_grad: [*]const f32, jepa_norm_sq: [*]const f32, dec_norm_sq: [*]const f32, n: c_int, req_scale: f32, max_ratio: f32) void;

// =========================================================================
// Helpers: Streams, Memory Info, Pinned Host Buffers, Bump DeviceArena
// =========================================================================
pub fn check(err: c_int) void {
    if (err != 0) {
        std.debug.panic("CUDA error {d}: {s}", .{ err, cudaGetErrorString(err) });
    }
}

pub fn createStream() Stream {
    var s: Stream = null;
    check(cudaStreamCreate(&s));
    return s;
}

pub fn destroyStream(s: Stream) void {
    check(cudaStreamDestroy(s));
}

pub fn sync(s: Stream) void {
    check(cudaStreamSynchronize(s));
}

pub fn memcpyH2D(dst: anytype, src: anytype, bytes: usize, s: Stream) void {
    check(cudaMemcpyAsync(@ptrCast(dst), @ptrCast(src), bytes, @intFromEnum(CudaMemcpyKind.host_to_device), s));
}

pub fn memcpyD2H(dst: anytype, src: anytype, bytes: usize, s: Stream) void {
    check(cudaMemcpyAsync(@ptrCast(dst), @ptrCast(src), bytes, @intFromEnum(CudaMemcpyKind.device_to_host), s));
}

pub fn memcpyD2D(dst: anytype, src: anytype, bytes: usize, s: Stream) void {
    check(cudaMemcpyAsync(@ptrCast(dst), @ptrCast(src), bytes, @intFromEnum(CudaMemcpyKind.device_to_device), s));
}

pub fn memsetZero(dst: anytype, bytes: usize, s: Stream) void {
    check(cudaMemsetAsync(@ptrCast(dst), 0, bytes, s));
}

pub const MemInfo = struct {
    used_gb: f64,
    total_gb: f64,
};

pub fn memInfo() MemInfo {
    var free_b: usize = 0;
    var total_b: usize = 0;
    check(cudaMemGetInfo(&free_b, &total_b));
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    return .{
        .used_gb = @as(f64, @floatFromInt(total_b - free_b)) / gib,
        .total_gb = @as(f64, @floatFromInt(total_b)) / gib,
    };
}

/// Page-locked (pinned) host memory for zero-stall DMA H2D transfers (2x PCIe bandwidth).
pub const PinnedBytes = struct {
    slice: []u8,

    pub fn init(len: usize) PinnedBytes {
        var ptr: ?*anyopaque = null;
        check(cudaHostAlloc(&ptr, len, 0));
        const raw: [*]u8 = @ptrCast(ptr.?);
        return .{ .slice = raw[0..len] };
    }

    pub fn deinit(self: *PinnedBytes) void {
        check(cudaFreeHost(@ptrCast(self.slice.ptr)));
    }
};

/// Contiguous 256-byte-aligned bump GPU arena (zero per-step cudaMalloc overhead).
pub const DeviceArena = struct {
    base: [*]u8,
    capacity: usize,
    offset: usize,

    pub fn init(bytes: usize) DeviceArena {
        var ptr: ?*anyopaque = null;
        check(cudaMalloc(&ptr, bytes));
        return .{
            .base = @ptrCast(ptr.?),
            .capacity = bytes,
            .offset = 0,
        };
    }

    pub fn deinit(self: *DeviceArena) void {
        check(cudaFree(@ptrCast(self.base)));
    }

    pub fn alloc(self: *DeviceArena, comptime T: type, count: usize) [*]T {
        const alignment: usize = 256;
        const aligned = (self.offset + alignment - 1) & ~(alignment - 1);
        const bytes = count * @sizeOf(T);
        if (aligned + bytes > self.capacity) {
            std.debug.panic(
                "DeviceArena OOM: requested {d} MiB, remaining {d} MiB",
                .{ bytes / (1024 * 1024), (self.capacity - aligned) / (1024 * 1024) },
            );
        }
        const ptr: [*]T = @ptrCast(@alignCast(self.base + aligned));
        self.offset = aligned + bytes;
        return ptr;
    }

    pub fn usedMB(self: DeviceArena) f64 {
        return @as(f64, @floatFromInt(self.offset)) / (1024.0 * 1024.0);
    }

    pub fn reset(self: *DeviceArena) void {
        self.offset = 0;
    }
};
