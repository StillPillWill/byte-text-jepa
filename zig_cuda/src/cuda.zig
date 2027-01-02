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
pub extern "c" fn jepa_transpose_bhld_to_blhd_bf16out(stream: Stream, src: [*]const f32, dst: [*]u16, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_pred_build(stream: Stream, x_enc: [*]const f32, src_valid: [*]const u8, ctx_row: [*]const i32, pair_valid: [*]const u8, n: [*]const f32, q_emb: [*]const f32, amp: f32, z_tau: ?[*]const f32, tau: ?[*]const f32, out: [*]f32, out_valid: [*]u8, q_row: [*]i32, q_valid: [*]u8, qs: ?[*]i32, R: c_int, K: c_int, Lp: c_int, T: c_int, D: c_int) void;
pub extern "c" fn jepa_pred_build_bwd(stream: Stream, dout: [*]const f32, ctx_row: [*]const i32, pair_valid: [*]const u8, dx_enc: [*]f32, dq_emb: [*]f32, R: c_int, K: c_int, Lp: c_int, T: c_int, D: c_int) void;
pub extern "c" fn jepa_set_query_start(qs: ?[*]const i32) void;
pub extern "c" fn jepa_set_attn_bidirectional(bidir: c_int) void;
pub extern "c" fn jepa_fm_prep(stream: Stream, y_raw: [*]const f32, valid: ?[*]const u8, seed: u32, tau_override: f32, z_tau: [*]f32, v_tgt: [*]f32, tau_out: [*]f32, P: c_int, D: c_int) void;
pub extern "c" fn jepa_fm_vel_loss(stream: Stream, v_pred: [*]const f32, v_tgt: [*]const f32, z_tau: ?[*]const f32, y_raw: ?[*]const f32, tau: ?[*]const f32, valid: [*]const u8, n: [*]const f32, dv_pred: ?[*]f32, stats: ?[*]f32, cos_stats: ?[*]f32, scale: f32, P: c_int, D: c_int) void;
pub extern "c" fn jepa_fm_init_noise(stream: Stream, z: [*]f32, seed: u32, N: c_int) void;
pub extern "c" fn jepa_fm_euler_step(stream: Stream, z: [*]f32, v: [*]const f32, dt: f32, N: c_int) void;
pub extern "c" fn jepa_fill_f32(stream: Stream, dst: [*]f32, val: f32, N: c_int) void;
pub extern "c" fn jepa_dfm_mask_span(stream: Stream, tgt: [*]const u8, span_mask: [*]const u8, seed: u32, tau_override: f32, noisy_bytes: [*]u16, loss_mask: [*]u8, tau_out: [*]f32, R: c_int, span: c_int) void;
pub extern "c" fn jepa_dfm_add_byte_time_fwd(stream: Stream, h: [*]f32, noisy_bytes: [*]const u16, byte_emb: [*]const f32, tau: [*]const f32, R: c_int, span: c_int, D: c_int) void;
pub extern "c" fn jepa_dfm_add_byte_time_bwd(stream: Stream, dh: [*]const f32, noisy_bytes: [*]const u16, d_byte_emb: [*]f32, R: c_int, span: c_int, D: c_int) void;
pub extern "c" fn jepa_add_out(stream: Stream, a: [*]const f32, b: [*]const f32, out: [*]f32, n: c_int) void;
pub extern "c" fn jepa_rmsnorm_fwd_bf16out(stream: Stream, x: [*]const f32, weight: [*]const f32, out: [*]u16, inv_rms: ?[*]f32, rows: c_int, dim: c_int, eps: f32) void;
pub extern "c" fn jepa_residual_rmsnorm_fwd_bf16out(stream: Stream, x: [*]const f32, sub: [*]const f32, x_mid: [*]f32, weight: [*]const f32, out: [*]u16, inv_rms: ?[*]f32, rows: c_int, dim: c_int, eps: f32) void;
pub extern "c" fn jepa_swiglu_fwd_bf16out(stream: Stream, gate: [*]const f32, up: [*]const f32, out: [*]u16, n: c_int) void;
pub extern "c" fn jepa_swiglu_fwd_bf16(stream: Stream, gate: [*]const u16, up: [*]const u16, out: [*]u16, n: c_int) void;
pub extern "c" fn jepa_swiglu_bwd_bf16(stream: Stream, dout: [*]const f32, gate: [*]const u16, up: [*]const u16, dgate_bf16: [*]u16, dup_bf16: [*]u16, n: c_int) void;
pub extern "c" fn jepa_qkv_split_l2norm_bhl(stream: Stream, qkv: [*]const f32, q_raw: [*]f32, k_raw: [*]f32, q_norm: [*]f32, k_norm: [*]f32, v_bhl: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_l2norm_qkv_merge_bhl(stream: Stream, dq_norm: [*]const f32, dk_norm: [*]const f32, dv_bhl: [*]const f32, q_raw: [*]const f32, k_raw: [*]const f32, dqkv: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_count_gt_i32(stream: Stream, arr: [*]const i32, n: c_int, thresh: i32, acc: [*]i32) void;
pub extern "c" fn jepa_dfm_sel_bpb(stream: Stream, logits: [*]const f32, tgt: [*]const u8, loss_mask: [*]const u8, emit_eps: f32, out_2f: [*]f32, R: c_int, span: c_int) void;
pub extern "c" fn jepa_head_rmsnorm_silu_fwd_bf16out(stream: Stream, o_bhl: [*]const f32, z_blh: [*]const f32, nw: [*]const f32, out_blh: [*]u16, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_ema_update(stream: Stream, ema: [*]f32, src: [*]const f32, n: c_int, decay: f32) void;
pub extern "c" fn jepa_qkv_split_bhl(stream: Stream, qkv: [*]const f32, q: [*]f32, k: [*]f32, v: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_qkv_merge_bhl(stream: Stream, dq: [*]const f32, dk: [*]const f32, dv: [*]const f32, dqkv: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_l2norm_hd32_fwd(stream: Stream, x: [*]const f32, y: [*]f32, N_vecs: c_int, eps: f32) void;
pub extern "c" fn jepa_l2norm_hd32_bwd(stream: Stream, dy: [*]const f32, x: [*]const f32, dx: [*]f32, N_vecs: c_int, eps: f32) void;
pub extern "c" fn jepa_l2norm_scale_hd32_fwd(stream: Stream, x: [*]const f32, scale_h: [*]const f32, y: [*]f32, B: c_int, H: c_int, L: c_int, eps: f32) void;
pub extern "c" fn jepa_l2norm_scale_hd32_bwd(stream: Stream, dy: [*]const f32, x: [*]const f32, scale_h: [*]const f32, dx: [*]f32, dscale_h: [*]f32, B: c_int, H: c_int, L: c_int, eps: f32) void;
pub extern "c" fn jepa_deltanet_gate_fwd(stream: Stream, a_blh: [*]const f32, b_blh: [*]const f32, A_log: [*]const f32, dt_bias: [*]const f32, g_bhl: [*]f32, beta_bhl: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_deltanet_gate_bwd(stream: Stream, dg_bhl: [*]const f32, dbeta_bhl: [*]const f32, a_blh: [*]const f32, b_blh: [*]const f32, A_log: [*]const f32, dt_bias: [*]const f32, da_blh: [*]f32, db_blh: [*]f32, dA_log: [*]f32, ddt_bias: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_head_rmsnorm_silu_fwd(stream: Stream, o_bhl: [*]const f32, z_blh: [*]const f32, nw: [*]const f32, out_blh: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_head_rmsnorm_silu_bwd(stream: Stream, dout_blh: [*]const f32, o_bhl: [*]const f32, z_blh: [*]const f32, nw: [*]const f32, do_bhl: [*]f32, dz_blh: [*]f32, dnw: [*]f32, B: c_int, L: c_int, H: c_int, eps: f32) void;
pub extern "c" fn jepa_transpose_blhd_to_bhld(stream: Stream, src: [*]const f32, dst: [*]f32, B: c_int, L: c_int, H: c_int) void;
pub extern "c" fn jepa_transpose_bhld_to_blhd(stream: Stream, src: [*]const f32, dst: [*]f32, B: c_int, L: c_int, H: c_int) void;

// =========================================================================
// 3. Phase 1 JEPA Sequence Mixers
// =========================================================================
pub extern "c" fn jepa_deltanet_sram_fwd(
    stream: Stream,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, beta: [*]const f32,
    valid_mask: ?[*]const u8, out: [*]f32, final_state: ?[*]f32, state_ckpts: ?[*]u16,
    B: c_int, H: c_int, L: c_int,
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

pub extern "c" fn jepa_qsa_gqa_fwd_win(
    stream: Stream, q: [*]const f32, k: [*]const f32, v: [*]const f32,
    valid_mask: ?[*]const u8, out: [*]f32, lse: ?[*]f32,
    B: c_int, H_q: c_int, H_kv: c_int, L: c_int, window: c_int,
) void;

pub extern "c" fn jepa_qsa_gqa_bwd_win(
    stream: Stream, dout: [*]const f32, out: [*]const f32, lse: [*]const f32,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, valid_mask: ?[*]const u8,
    dq: [*]f32, dk: [*]f32, dv: [*]f32, B: c_int, H_q: c_int, H_kv: c_int, L: c_int, window: c_int,
) void;

// =========================================================================
// 4. H-Net Router, InfoNCE, VICReg, Grad Clip, Muon (FP32 & BF16), AdamW
// =========================================================================
pub extern "c" fn jepa_hnet_route_probs_only(
    stream: Stream,
    router_q: [*]const f32, router_k: [*]const f32,
    probs: [*]f32, bmask: [*]u8,
    B: c_int, L: c_int, D_byte: c_int,
) void;

pub extern "c" fn jepa_hnet_pack_from_ends(
    stream: Stream,
    h_byte: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
    packed_h: [*]f32, B: c_int, L: c_int, D_byte: c_int, K_cap: c_int,
) void;

pub extern "c" fn jepa_hnet_route_and_pack(
    stream: Stream,
    h_byte: [*]const f32, router_q: [*]const f32, router_k: [*]const f32,
    probs: [*]f32, bmask: [*]u8, packed_h: [*]f32, chunk_conf: [*]f32,
    chunk_ends: [*]i32, valid_mask: [*]u8, chunk_counts: [*]i32,
    B: c_int, L: c_int, D_byte: c_int, K_cap: c_int,
    raw_counts: ?[*]i32,
) void;



pub extern "c" fn jepa_hnet_pack_bwd(
    stream: Stream, dpacked_h: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
    dh_byte: [*]f32, B: c_int, L: c_int, D: c_int, K_cap: c_int,
) void;
pub extern "c" fn jepa_hnet_ste_bwd(
    stream: Stream, dpacked_h: [*]const f32, h_byte: [*]const f32,
    chunk_ends: [*]const i32, valid_mask: [*]const u8,
    dprobs: [*]f32, B: c_int, L: c_int, D: c_int, K_cap: c_int, ste_scale: f32,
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
    param: [*]f32, grad: [*]const f32, mom_buf: [*]f32, v_out: [*]f32, scratch: [*]f32,
    rows: c_int, cols: c_int, lr: f32, momentum: f32, wd: f32, step1: c_int,
) void;

pub extern "c" fn jepa_muon_step_bf16(
    cublas: CublasHandle, stream: Stream,
    param: [*]f32, grad: [*]const f32, mom_buf: [*]f32, v_out: [*]f32, scratch: [*]f32,
    rows: c_int, cols: c_int, lr: f32, momentum: f32, wd: f32, step1: c_int,
) void;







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

// CUDA events: used only for the per-phase GPU timing in the log (perf/ms_*).
pub const Event = ?*anyopaque;
extern "c" fn cudaEventCreate(e: *Event) c_int;
extern "c" fn cudaEventDestroy(e: Event) c_int;
extern "c" fn cudaEventRecord(e: Event, s: Stream) c_int;
extern "c" fn cudaEventElapsedTime(ms: *f32, start: Event, end: Event) c_int;

pub fn eventCreate() Event {
    var e: Event = null;
    check(cudaEventCreate(&e));
    return e;
}
pub fn eventDestroy(e: Event) void {
    check(cudaEventDestroy(e));
}
pub fn eventRecord(e: Event, s: Stream) void {
    check(cudaEventRecord(e, s));
}
/// Milliseconds between two recorded events; both must have completed (sync the stream first).
pub fn eventMs(start: Event, end: Event) f32 {
    var ms: f32 = 0;
    check(cudaEventElapsedTime(&ms, start, end));
    return ms;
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
    // Growable mode (initGrowable): no up-front reservation. Buffers >= GROW_BIG get their own cudaMalloc, smaller
    // ones are packed into GROW_SLAB slabs, so the arena holds what is asked for and no more. base/offset are then
    // the current slab, and the arena is NOT one contiguous block: never use it with .base (weights arenas do).
    grow: bool = false,
    blocks: ?*std.ArrayList(?*anyopaque) = null,
    used: usize = 0,

    const GROW_BIG: usize = 16 * 1024 * 1024;
    const GROW_SLAB: usize = 64 * 1024 * 1024;

    pub fn init(bytes: usize) DeviceArena {
        var ptr: ?*anyopaque = null;
        check(cudaMalloc(&ptr, bytes));
        return .{
            .base = @ptrCast(ptr.?),
            .capacity = bytes,
            .offset = 0,
        };
    }

    pub fn initGrowable() DeviceArena {
        const list = std.heap.page_allocator.create(std.ArrayList(?*anyopaque)) catch @panic("OOM");
        list.* = std.ArrayList(?*anyopaque).init(std.heap.page_allocator);
        return .{ .base = undefined, .capacity = 0, .offset = 0, .grow = true, .blocks = list };
    }

    fn growMalloc(self: *DeviceArena, bytes: usize) [*]u8 {
        var ptr: ?*anyopaque = null;
        const rc = cudaMalloc(&ptr, bytes);
        if (rc != 0) std.debug.panic("DeviceArena (growable) cudaMalloc of {d} MiB failed with {d} after {d} MiB: out of VRAM", .{ bytes >> 20, rc, self.used >> 20 });
        self.blocks.?.append(ptr) catch @panic("OOM");
        return @ptrCast(ptr.?);
    }

    pub fn deinit(self: *DeviceArena) void {
        if (self.grow) {
            for (self.blocks.?.items) |p| check(cudaFree(p));
            self.blocks.?.deinit();
            std.heap.page_allocator.destroy(self.blocks.?);
            return;
        }
        check(cudaFree(@ptrCast(self.base)));
    }

    pub fn alloc(self: *DeviceArena, comptime T: type, count: usize) [*]T {
        const alignment: usize = 256;
        const bytes = count * @sizeOf(T);
        if (self.grow) {
            self.used += bytes;
            if (bytes >= GROW_BIG) return @ptrCast(@alignCast(self.growMalloc(bytes)));
            var at = (self.offset + alignment - 1) & ~(alignment - 1);
            if (self.capacity == 0 or at + bytes > self.capacity) {
                self.base = self.growMalloc(GROW_SLAB);
                self.capacity = GROW_SLAB;
                at = 0;
            }
            self.offset = at + bytes;
            return @ptrCast(@alignCast(self.base + at));
        }
        const aligned = (self.offset + alignment - 1) & ~(alignment - 1);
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
        return @as(f64, @floatFromInt(if (self.grow) self.used else self.offset)) / (1024.0 * 1024.0);
    }

    pub fn reset(self: *DeviceArena) void {
        self.offset = 0;
    }
};

// ---- sweep_ops.cu: swept targets (D8-D10), D14 loss, state-only decoder helpers ----
pub extern "c" fn jepa_sep_prefix_count(stream: Stream, bytes: [*]const u8, cnt: [*]i32, B: c_int, L: c_int, sep: u8) void;
pub extern "c" fn jepa_sweep_sample_pairs(
    stream: Stream,
    bytes: [*]const u8, sepcnt: [*]const i32,
    on_ends: [*]const i32, on_counts: [*]const i32,
    ema_ends: [*]const i32, ema_counts: [*]const i32,
    B: c_int, K: c_int, L: c_int, S: c_int, T: c_int, k_lim: c_int,
    ctx_lo: c_int, ctx_hi: c_int, n_min: c_int, n_max: c_int, dec_span: c_int, sep: u8, seed: u32,
    pair_ctx_row: [*]i32, pair_tgt_row: [*]i32, pair_copy_row: [*]i32, pair_copy_valid: [*]u8, pair_n: [*]f32, pair_valid: [*]u8,
    ctx_row: [*]i32, ctx_b: [*]i32, ctx_end: [*]i32, ctx_span: [*]i32, ctx_valid: [*]u8,
    valid_count: [*]f32,
) void;
pub extern "c" fn jepa_gather_rows(stream: Stream, src: [*]const f32, idx: [*]const i32, valid: ?[*]const u8, dst: [*]f32, P: c_int, D: c_int) void;
pub extern "c" fn jepa_scatter_add_rows(stream: Stream, d_rows: [*]const f32, idx: [*]const i32, valid: ?[*]const u8, d_dst: [*]f32, P: c_int, D: c_int, scale: f32) void;
pub extern "c" fn jepa_add_horizon_sin(stream: Stream, in: [*]const f32, n: [*]const f32, out: [*]f32, P: c_int, D: c_int, amp: f32) void;
pub extern "c" fn jepa_pool_gather(stream: Stream, src: [*]const f32, row: [*]const i32, valid: [*]const u8, ch_valid: [*]const u8, ends: [*]const i32, sepcnt: [*]const i32, pair_n: ?[*]const f32, dst: [*]f32, P: c_int, K: c_int, L: c_int, D: c_int, W: c_int, dir: c_int) void;
pub extern "c" fn jepa_batch_center(stream: Stream, x: [*]const f32, valid: [*]const u8, out: [*]f32, scratch: [*]f32, P: c_int, D: c_int) void;
pub extern "c" fn jepa_posmean_penalty(stream: Stream, x: [*]const f32, valid: [*]const u8, dx: ?[*]f32, acc: [*]f32, B: c_int, K: c_int, D: c_int, w: f32, tau: f32) void;
pub extern "c" fn jepa_vicreg_masked(cublas: CublasHandle, stream: Stream, h: [*]const f32, mask: [*]const u8, dh: ?[*]f32, acc: [*]f32, scratch: [*]f32, N: c_int, D: c_int, var_w: f32, cov_w: f32) void;
pub extern "c" fn jepa_sample_doc_rows(stream: Stream, ends: [*]const i32, counts: [*]const i32, B: c_int, K: c_int, ctx_lo: c_int, seed: u32, doc_rows: [*]i32, doc_valid: [*]u8) void;
pub extern "c" fn jepa_axpy_f32(stream: Stream, dst: [*]f32, src: [*]const f32, alpha: f32, n: c_int) void;
pub extern "c" fn jepa_gather_chunk_lm_bytes(
    stream: Stream, bytes: [*]const u8, sepcnt: [*]const i32,
    ends: [*]const i32, valid: [*]const u8, tgt: [*]u8, mask: [*]u8,
    B: c_int, K: c_int, L: c_int, sep: u8,
) void;
pub extern "c" fn jepa_add_bias_fwd(stream: Stream, out: [*]f32, bias: [*]const f32, R: c_int, C: c_int) void;
pub extern "c" fn jepa_add_bias_bwd(stream: Stream, dout: [*]const f32, dbias: [*]f32, R: c_int, C: c_int) void;
pub extern "c" fn jepa_ln_cos_loss(stream: Stream, pred: [*]const f32, tgt: [*]const f32, valid: [*]const u8, n: [*]const f32, dpred: ?[*]f32, stats: [*]f32, valid_count: [*]const f32, scale: f32, P: c_int, D: c_int) void;
pub extern "c" fn jepa_ln_rows_fwd(stream: Stream, x: [*]const f32, y: [*]f32, inv_std: [*]f32, R: c_int, D: c_int) void;
pub extern "c" fn jepa_ln_rows_bwd(stream: Stream, y: [*]const f32, dy: [*]const f32, inv_std: [*]const f32, dx: [*]f32, R: c_int, D: c_int) void;
pub extern "c" fn jepa_repeat_add_pos_fwd(stream: Stream, in: [*]const f32, pos: [*]const f32, out: [*]f32, n_in: c_int, rep: c_int, D: c_int) void;
pub extern "c" fn jepa_repeat_add_pos_bwd(stream: Stream, dout: [*]const f32, din: ?[*]f32, dpos: ?[*]f32, n_in: c_int, rep: c_int, D: c_int) void;
pub extern "c" fn jepa_recon_span(stream: Stream, ctx_end: [*]const i32, ctx_valid: [*]const u8, end_out: [*]i32, span_out: [*]i32, R: c_int, span: c_int) void;
pub extern "c" fn jepa_gather_span_bytes(stream: Stream, bytes: [*]const u8, ctx_b: [*]const i32, ctx_end: [*]const i32, ctx_span: [*]const i32, ctx_valid: [*]const u8, tgt: [*]u8, mask: [*]u8, R: c_int, L: c_int, span: c_int) void;
pub extern "c" fn jepa_masked_byte_ce(stream: Stream, logits: [*]const f32, tgt: [*]const u8, mask: [*]const u8, dlogits: ?[*]f32, stats: [*]f32, n_masked_scratch: [*]f32, scale: f32, N: c_int) void;

// attn_gemm.cu: causal GQA attention on cuBLAS batched GEMMs (TF32 tensor cores on sm_80+). L <= 1024, no window.
// S / dS scratch: B * H_q * L * L floats each. Returns 0 on success.
pub extern "c" fn jepa_attn_gemm_fwd(
    cublas: CublasHandle, stream: Stream,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, valid_mask: ?[*]const u8,
    out: [*]f32, lse: [*]f32, S: [*]f32,
    B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) c_int;
pub extern "c" fn jepa_attn_gemm_bwd(
    cublas: CublasHandle, stream: Stream,
    dout: [*]const f32, out: [*]const f32, lse: [*]const f32,
    q: [*]const f32, k: [*]const f32, v: [*]const f32, valid_mask: ?[*]const u8,
    dq: [*]f32, dk: [*]f32, dv: [*]f32, S: [*]f32, dS: [*]f32,
    B: c_int, H_q: c_int, H_kv: c_int, L: c_int,
) c_int;
