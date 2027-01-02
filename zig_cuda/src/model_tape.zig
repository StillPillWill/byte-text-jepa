const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");

/// High-MFU v4 Pure Zig + CUDA Autograd Engine for RTX 3090 (sm_86, 24 GB):
///   - Online Zero-Recompute Cache + Forward-Only EMA Target Encoder (frees ~6.5 GB VRAM & ~1.5 s/step!)
///   - 100% Checkpoint-Compatible `w_arena` / `o_arena` layout -> warm-starts cleanly from existing 124.4M ckpt!
///   - Learned 4-Horizon Embeddings (`1n, 2n, 4n, 8n`) so each horizon predicts its specific future span!
///   - BF16-cached linear inputs + direct `beta=1.0` cuBLAS dx accumulation + FP16 DeltaNet checkpoints!

pub const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    w: [*]f32,
    dw: [*]f32,
    mom: [*]f32,
    v_out: [*]f32, // NorMuon per-output-neuron second moment (out_dim floats, <0.15% of mom)
    w_bf16: [*]u16,

    pub fn init(w_a: *cuda.DeviceArena, g_a: *cuda.DeviceArena, o_a: *cuda.DeviceArena, b_a: *cuda.DeviceArena, in_dim: usize, out_dim: usize) Linear {
        const n = in_dim * out_dim;
        return .{
            .in_dim = in_dim,
            .out_dim = out_dim,
            .w = w_a.alloc(f32, n),
            .dw = g_a.alloc(f32, n),
            .mom = o_a.alloc(f32, n),
            .v_out = o_a.alloc(f32, out_dim),
            .w_bf16 = b_a.alloc(u16, n),
        };
    }

    pub fn numel(self: Linear) usize {
        return self.in_dim * self.out_dim;
    }

    pub fn syncBf16(self: Linear, s: cuda.Stream) void {
        cuda.jepa_cast_f32_to_bf16(s, self.w, self.w_bf16, @intCast(self.numel()));
    }

    pub fn fwd(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x: [*]const f32, y: [*]f32, x_bf16: [*]u16, rows: usize, use_bf16: bool) void {
        if (use_bf16) {
            cuda.jepa_cast_f32_to_bf16(s, x, x_bf16, @intCast(rows * self.in_dim));
            _ = cuda.jepa_gemm_bf16_f32out(
                cublas, s, 0, 0,
                @intCast(rows), @intCast(self.out_dim), @intCast(self.in_dim),
                1.0, x_bf16, self.w_bf16, 0.0, y,
            );
        } else {
            _ = cuda.jepa_gemm_f32(
                cublas, s, 0, 0,
                @intCast(rows), @intCast(self.out_dim), @intCast(self.in_dim),
                1.0, x, self.w, 0.0, y,
            );
        }
    }

    pub fn fwdPrecast(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x_bf16: [*]const u16, y: [*]f32, rows: usize) void {
        _ = cuda.jepa_gemm_bf16_f32out(
            cublas, s, 0, 0,
            @intCast(rows), @intCast(self.out_dim), @intCast(self.in_dim),
            1.0, x_bf16, self.w_bf16, 0.0, y,
        );
    }

    pub fn fwdPrecastBf16(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x_bf16: [*]const u16, y_bf16: [*]u16, rows: usize) void {
        _ = cuda.jepa_gemm_bf16(
            cublas, s, 0, 0,
            @intCast(rows), @intCast(self.out_dim), @intCast(self.in_dim),
            1.0, x_bf16, self.w_bf16, 0.0, y_bf16,
        );
    }

    pub fn bwdPrecastDyBf16(
        self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_bf16: [*]const u16, dy_bf16: [*]const u16, dx: ?[*]f32,
        rows: usize, scale: f32, dx_accum: bool,
    ) void {
        _ = cuda.jepa_gemm_bf16_f32out(
            cublas, s, 1, 0,
            @intCast(self.in_dim), @intCast(self.out_dim), @intCast(rows),
            scale, x_bf16, dy_bf16, 1.0, self.dw,
        );
        if (dx) |dx_ptr| {
            _ = cuda.jepa_gemm_bf16_f32out(
                cublas, s, 0, 1,
                @intCast(rows), @intCast(self.in_dim), @intCast(self.out_dim),
                scale, dy_bf16, self.w_bf16, if (dx_accum) 1.0 else 0.0, dx_ptr,
            );
        }
    }

    pub fn bwdPrecast(
        self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_bf16: [*]const u16, dy: [*]const f32, dx: ?[*]f32,
        dy_bf16: [*]u16, rows: usize, scale: f32, dx_accum: bool,
    ) void {
        cuda.jepa_cast_f32_to_bf16(s, dy, dy_bf16, @intCast(rows * self.out_dim));
        _ = cuda.jepa_gemm_bf16_f32out(
            cublas, s, 1, 0,
            @intCast(self.in_dim), @intCast(self.out_dim), @intCast(rows),
            scale, x_bf16, dy_bf16, 1.0, self.dw,
        );
        if (dx) |dx_ptr| {
            _ = cuda.jepa_gemm_bf16_f32out(
                cublas, s, 0, 1,
                @intCast(rows), @intCast(self.in_dim), @intCast(self.out_dim),
                scale, dy_bf16, self.w_bf16, if (dx_accum) 1.0 else 0.0, dx_ptr,
            );
        }
    }

    pub fn bwdScaled(
        self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream,
        x: [*]const f32, dy: [*]const f32, dx: ?[*]f32,
        x_bf16: [*]u16, dy_bf16: [*]u16, rows: usize, scale: f32, use_bf16: bool,
    ) void {
        if (use_bf16) {
            cuda.jepa_cast_f32_to_bf16(s, x, x_bf16, @intCast(rows * self.in_dim));
            self.bwdPrecast(cublas, s, x_bf16, dy, dx, dy_bf16, rows, scale, false);
        } else {
            _ = cuda.jepa_gemm_f32(
                cublas, s, 1, 0,
                @intCast(self.in_dim), @intCast(self.out_dim), @intCast(rows),
                scale, x, dy, 1.0, self.dw,
            );
            if (dx) |dx_ptr| {
                _ = cuda.jepa_gemm_f32(
                    cublas, s, 0, 1,
                    @intCast(rows), @intCast(self.in_dim), @intCast(self.out_dim),
                    scale, dy, self.w, 0.0, dx_ptr,
                );
            }
        }
    }

    pub fn bwd(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x: [*]const f32, dy: [*]const f32, dx: ?[*]f32, x_bf16: [*]u16, dy_bf16: [*]u16, rows: usize, use_bf16: bool) void {
        self.bwdScaled(cublas, s, x, dy, dx, x_bf16, dy_bf16, rows, 1.0, use_bf16);
    }

    pub fn stepMuon(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32, lr: f32, mom_beta: f32, wd: f32, step1: usize, use_bf16: bool) void {
        if (use_bf16) {
            cuda.jepa_muon_step_bf16(cublas, s, self.w, self.dw, self.mom, self.v_out, scratch, @intCast(self.in_dim), @intCast(self.out_dim), lr, mom_beta, wd, @intCast(step1));
        } else {
            cuda.jepa_muon_step(cublas, s, self.w, self.dw, self.mom, self.v_out, scratch, @intCast(self.in_dim), @intCast(self.out_dim), lr, mom_beta, wd, @intCast(step1));
        }
    }
};

fn remapF32(ptr: [*]f32, old_base: [*]u8, new_base: [*]u8) [*]f32 {
    const off = @intFromPtr(ptr) - @intFromPtr(old_base);
    return @ptrFromInt(@intFromPtr(new_base) + off);
}

fn remapOptF32(ptr: ?[*]f32, old_base: [*]u8, new_base: [*]u8) ?[*]f32 {
    if (ptr) |p| return remapF32(p, old_base, new_base);
    return null;
}

fn remapU16(ptr: [*]u16, old_base: [*]u8, new_base: [*]u8) [*]u16 {
    const off = @intFromPtr(ptr) - @intFromPtr(old_base);
    return @ptrFromInt(@intFromPtr(new_base) + off);
}

fn remapLinear(src: Linear, wb: [*]u8, eb: [*]u8, bb: [*]u8, ebb: [*]u8) Linear {
    var dst = src;
    dst.w = remapF32(src.w, wb, eb);
    dst.w_bf16 = remapU16(src.w_bf16, bb, ebb);
    return dst;
}

pub const RmsNormParam = struct {
    dim: usize,
    w: [*]f32,
    dw: [*]f32,
    m: [*]f32,
    v: [*]f32,

    pub fn init(w_a: *cuda.DeviceArena, g_a: *cuda.DeviceArena, o_a: *cuda.DeviceArena, dim: usize) RmsNormParam {
        return .{
            .dim = dim,
            .w = w_a.alloc(f32, dim),
            .dw = g_a.alloc(f32, dim),
            .m = o_a.alloc(f32, dim),
            .v = o_a.alloc(f32, dim),
        };
    }

    pub fn stepAdamW(self: RmsNormParam, s: cuda.Stream, lr: f32, step1: usize) void {
        cuda.jepa_adamw_step(s, self.w, self.dw, self.m, self.v, @intCast(self.dim), lr, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
    }
};

fn remapNorm(src: RmsNormParam, wb: [*]u8, eb: [*]u8) RmsNormParam {
    var dst = src;
    dst.w = remapF32(src.w, wb, eb);
    return dst;
}

pub const SwiGLUBlock = struct {
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,

    pub fn init(w_a: *cuda.DeviceArena, g_a: *cuda.DeviceArena, o_a: *cuda.DeviceArena, b_a: *cuda.DeviceArena, d_model: usize, d_ff: usize) SwiGLUBlock {
        return .{
            .w_gate = Linear.init(w_a, g_a, o_a, b_a, d_model, d_ff),
            .w_up = Linear.init(w_a, g_a, o_a, b_a, d_model, d_ff),
            .w_down = Linear.init(w_a, g_a, o_a, b_a, d_ff, d_model),
        };
    }

    pub fn stepMuon(self: SwiGLUBlock, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32, lr: f32, mom: f32, wd: f32, step1: usize, bf16: bool) void {
        self.w_gate.stepMuon(cublas, s, scratch, lr, mom, wd, step1, bf16);
        self.w_up.stepMuon(cublas, s, scratch, lr, mom, wd, step1, bf16);
        self.w_down.stepMuon(cublas, s, scratch, lr, mom, wd, step1, bf16);
    }
};

pub const LayerFwdCache = struct {
    x_norm1_bf16: [*]u16,
    inv_rms1: [*]f32,
    x_mid: [*]f32,
    x_norm2_bf16: [*]u16,
    inv_rms2: [*]f32,
    qkv_raw: [*]f32,
    q_raw: [*]f32,
    k_raw: [*]f32,
    q_norm: [*]f32,
    k_norm: [*]f32,
    v_bhl: [*]f32,
    z_blh: [*]f32,
    a_blh: [*]f32,
    b_blh: [*]f32,
    g_bhl: [*]f32,
    beta_bhl: [*]f32,
    o_bhl: [*]f32,
    o_gated_bf16: [*]u16,
    ckpts: [*]u16,
    lse: [*]f32,
    ff_gate: [*]f32,
    ff_up: [*]f32,
    ff_gate_bf16: [*]u16,
    ff_up_bf16: [*]u16,
    // FFN recompute: gate/up are not stored; forward writes them to the scratch d_gate/d_up and backward recomputes
    // them from x_norm2_bf16 (same BF16 input, same GEMM -> same values). Saves 2 x rows x d_ff floats per layer.
    ffn_recompute: bool = false,
    // BF16 FFN cache: stores gate/up in BF16 (2x smaller than FP32) -> eliminates FFN recompute GEMMs AND dgate/dup casts!
    ffn_bf16_cache: bool = false,

    pub fn init(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize, kv_heads: usize, is_qsa: bool, alloc_ckpts: bool) LayerFwdCache {
        return initEx(a, max_rows, max_ck_slots, d_model, d_ff, num_heads, kv_heads, is_qsa, alloc_ckpts, false, false);
    }

    pub fn initRecompute(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize, kv_heads: usize, is_qsa: bool, alloc_ckpts: bool) LayerFwdCache {
        return initEx(a, max_rows, max_ck_slots, d_model, d_ff, num_heads, kv_heads, is_qsa, alloc_ckpts, true, false);
    }

    pub fn initBf16Ffn(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize, kv_heads: usize, is_qsa: bool, alloc_ckpts: bool) LayerFwdCache {
        return initEx(a, max_rows, max_ck_slots, d_model, d_ff, num_heads, kv_heads, is_qsa, alloc_ckpts, false, true);
    }

    fn initEx(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize, kv_heads: usize, is_qsa: bool, alloc_ckpts: bool, recompute: bool, bf16_ffn: bool) LayerFwdCache {
        const rd = max_rows * d_model;
        const rff = if (recompute or bf16_ffn) 1 else max_rows * d_ff;
        const rff_bf = if (bf16_ffn) max_rows * d_ff else 1;
        const bh_l = max_rows * num_heads;
        const kv_rd = max_rows * kv_heads * 32;
        return .{
            .x_norm1_bf16 = a.alloc(u16, rd),
            .inv_rms1 = a.alloc(f32, max_rows),
            .x_mid = a.alloc(f32, rd),
            .x_norm2_bf16 = a.alloc(u16, rd),
            .inv_rms2 = a.alloc(f32, max_rows),
            .qkv_raw = a.alloc(f32, if (is_qsa) kv_rd else max_rows * 3 * d_model),
            .q_raw = a.alloc(f32, rd),
            .k_raw = a.alloc(f32, if (is_qsa) kv_rd else rd),
            .q_norm = a.alloc(f32, rd),
            .k_norm = a.alloc(f32, if (is_qsa) kv_rd else rd),
            .v_bhl = a.alloc(f32, if (is_qsa) kv_rd else rd),
            .z_blh = a.alloc(f32, rd),
            .a_blh = a.alloc(f32, if (is_qsa) 1 else bh_l),
            .b_blh = a.alloc(f32, if (is_qsa) 1 else bh_l),
            .g_bhl = a.alloc(f32, if (is_qsa) 1 else bh_l),
            .beta_bhl = a.alloc(f32, if (is_qsa) 1 else bh_l),
            .o_bhl = a.alloc(f32, rd),
            .o_gated_bf16 = a.alloc(u16, rd),
            .ckpts = a.alloc(u16, if (!alloc_ckpts or is_qsa) 1 else max_ck_slots * num_heads * 32 * 32),
            .lse = a.alloc(f32, if (is_qsa) bh_l else 1),
            .ff_gate = a.alloc(f32, rff),
            .ff_up = a.alloc(f32, rff),
            .ff_gate_bf16 = a.alloc(u16, rff_bf),
            .ff_up_bf16 = a.alloc(u16, rff_bf),
            .ffn_recompute = recompute,
            .ffn_bf16_cache = bf16_ffn,
        };
    }
};

pub const LayerScratch = struct {
    x_bf16: [*]u16,
    dy_bf16: [*]u16,
    norm_tmp: [*]f32,
    o_gated_tmp: [*]f32,
    qkv_conv: [*]f32,
    sub_out: [*]f32,
    ff_act: [*]f32,
    d_sub: [*]f32,
    d_norm: [*]f32,
    d_gate: [*]f32,
    d_up: [*]f32,
    d_act: [*]f32,
    d_o_gated: [*]f32,
    d_o_bhl: [*]f32,
    d_z_blh: [*]f32,
    d_q_norm: [*]f32,
    d_k_norm: [*]f32,
    d_q_raw: [*]f32,
    d_k_raw: [*]f32,
    d_v_bhl: [*]f32,
    d_g_bhl: [*]f32,
    d_beta_bhl: [*]f32,
    d_a_blh: [*]f32,
    d_b_blh: [*]f32,
    d_qkv_conv: [*]f32,
    d_qkv_raw: [*]f32,
    // Score-matrix scratch for the GEMM attention (attn_gemm.cu): attn_cap floats each. null = use the reference kernels.
    attn_s: ?[*]f32 = null,
    attn_ds: ?[*]f32 = null,
    attn_cap: usize = 0,

    /// Gives this scratch its own arena for the GEMM attention's score matrices (cap floats each).
    /// With --attn-ref nothing is allocated (same memory footprint as before the GEMM path existed).
    pub fn addAttn(self: *LayerScratch, cap: usize) cuda.DeviceArena {
        if (attn_use_ref) return cuda.DeviceArena.init(4096);
        var a = cuda.DeviceArena.init(2 * cap * @sizeOf(f32) + 4096);
        self.attn_s = a.alloc(f32, cap);
        self.attn_ds = a.alloc(f32, cap);
        self.attn_cap = cap;
        return a;
    }

    pub fn init(a: *cuda.DeviceArena, max_rows: usize, d_model: usize, d_ff: usize, num_heads: usize) LayerScratch {
        const rd = max_rows * d_model;
        const r3d = max_rows * 3 * d_model;
        const rff = max_rows * d_ff;
        const bh_l = max_rows * num_heads;
        const bf_sz = @max(rff, r3d);
        return .{
            .x_bf16 = a.alloc(u16, bf_sz),
            .dy_bf16 = a.alloc(u16, bf_sz),
            .norm_tmp = a.alloc(f32, rd),
            .o_gated_tmp = a.alloc(f32, rd),
            .qkv_conv = a.alloc(f32, r3d),
            .sub_out = a.alloc(f32, rd),
            .ff_act = a.alloc(f32, rff),
            .d_sub = a.alloc(f32, rd),
            .d_norm = a.alloc(f32, rd),
            .d_gate = a.alloc(f32, rff),
            .d_up = a.alloc(f32, rff),
            .d_act = a.alloc(f32, rff),
            .d_o_gated = a.alloc(f32, rd),
            .d_o_bhl = a.alloc(f32, rd),
            .d_z_blh = a.alloc(f32, rd),
            .d_q_norm = a.alloc(f32, rd),
            .d_k_norm = a.alloc(f32, rd),
            .d_q_raw = a.alloc(f32, rd),
            .d_k_raw = a.alloc(f32, rd),
            .d_v_bhl = a.alloc(f32, rd),
            .d_g_bhl = a.alloc(f32, bh_l),
            .d_beta_bhl = a.alloc(f32, bh_l),
            .d_a_blh = a.alloc(f32, bh_l),
            .d_b_blh = a.alloc(f32, bh_l),
            .d_qkv_conv = a.alloc(f32, r3d),
            .d_qkv_raw = a.alloc(f32, r3d),
        };
    }
};

/// --attn-ref: run attention on the reference kernels (qsa_attn.cu) instead of the GEMM path, for A/B timing.
pub var attn_use_ref: bool = false;
/// True while the D16 predictor runs with several query tokens per row (jepa_set_query_start is set): only the GEMM
/// attention path implements the query mask, so the reference path must never run then.
pub var query_branch_active: bool = false;
/// Diagnostics (--diag-dir): called with each layer's input/output activations. tag: 'b' online bytes, 'B' EMA bytes,
/// 'o' online backbone, 'e' EMA backbone; l = 0 is the layer stack's input, l = i + 1 the output of layer i.
pub var diag_hook: ?*const fn (tag: u8, l: usize, x: [*]const f32) void = null;

fn useGemmAttn(sc: LayerScratch, B: usize, H: usize, L: usize) bool {
    return !attn_use_ref and sc.attn_s != null and L <= 1024 and B * H * L * L <= sc.attn_cap;
}

pub const HybridLayer = struct {
    is_qsa: bool,
    attn_window: c_int = 0, // >0: local sliding-window FlashAttention-2 (used for byte front-end so chunks stay local!)
    norm1: RmsNormParam,
    norm2: RmsNormParam,
    ffn: SwiGLUBlock,

    q_or_qkv: Linear,
    k_or_z: Linear,
    v_proj: ?Linear,
    a_proj: ?Linear,
    b_proj: ?Linear,
    o_proj: Linear,

    A_log: ?[*]f32, dA_log: ?[*]f32, m_A: ?[*]f32, v_A: ?[*]f32,
    dt_bias: ?[*]f32, ddt_bias: ?[*]f32, m_dt: ?[*]f32, v_dt: ?[*]f32,
    head_nw: ?RmsNormParam,
    q_scale: ?RmsNormParam, // per-head learnable Q sharpness scale (v17: removes 5.66 logit cap -> up to ~31!)
    conv_w: ?[*]f32, dconv_w: ?[*]f32, m_cw: ?[*]f32, v_cw: ?[*]f32,
    conv_b: ?[*]f32, dconv_b: ?[*]f32, m_cb: ?[*]f32, v_cb: ?[*]f32,

    pub fn init(
        w_a: *cuda.DeviceArena, g_a: *cuda.DeviceArena, o_a: *cuda.DeviceArena, b_a: *cuda.DeviceArena,
        d_model: usize, d_ff: usize, num_heads: usize, kv_heads: usize, is_qsa: bool,
    ) HybridLayer {
        if (is_qsa) {
            const kv_dim = kv_heads * 32;
            return .{
                .is_qsa = true,
                .norm1 = RmsNormParam.init(w_a, g_a, o_a, d_model),
                .norm2 = RmsNormParam.init(w_a, g_a, o_a, d_model),
                .ffn = SwiGLUBlock.init(w_a, g_a, o_a, b_a, d_model, d_ff),
                .q_or_qkv = Linear.init(w_a, g_a, o_a, b_a, d_model, d_model),
                .k_or_z = Linear.init(w_a, g_a, o_a, b_a, d_model, kv_dim),
                .v_proj = Linear.init(w_a, g_a, o_a, b_a, d_model, kv_dim),
                .a_proj = null, .b_proj = null,
                .o_proj = Linear.init(w_a, g_a, o_a, b_a, d_model, d_model),
                .A_log = null, .dA_log = null, .m_A = null, .v_A = null,
                .dt_bias = null, .ddt_bias = null, .m_dt = null, .v_dt = null,
                .head_nw = null,
                .q_scale = RmsNormParam.init(w_a, g_a, o_a, num_heads),
                .conv_w = null, .dconv_w = null, .m_cw = null, .v_cw = null,
                .conv_b = null, .dconv_b = null, .m_cb = null, .v_cb = null,
            };
        } else {
            const c3 = 3 * d_model;
            return .{
                .is_qsa = false,
                .norm1 = RmsNormParam.init(w_a, g_a, o_a, d_model),
                .norm2 = RmsNormParam.init(w_a, g_a, o_a, d_model),
                .ffn = SwiGLUBlock.init(w_a, g_a, o_a, b_a, d_model, d_ff),
                .q_or_qkv = Linear.init(w_a, g_a, o_a, b_a, d_model, c3),
                .k_or_z = Linear.init(w_a, g_a, o_a, b_a, d_model, d_model),
                .v_proj = null,
                .a_proj = Linear.init(w_a, g_a, o_a, b_a, d_model, num_heads),
                .b_proj = Linear.init(w_a, g_a, o_a, b_a, d_model, num_heads),
                .o_proj = Linear.init(w_a, g_a, o_a, b_a, d_model, d_model),
                .A_log = w_a.alloc(f32, num_heads), .dA_log = g_a.alloc(f32, num_heads), .m_A = o_a.alloc(f32, num_heads), .v_A = o_a.alloc(f32, num_heads),
                .dt_bias = w_a.alloc(f32, num_heads), .ddt_bias = g_a.alloc(f32, num_heads), .m_dt = o_a.alloc(f32, num_heads), .v_dt = o_a.alloc(f32, num_heads),
                .head_nw = RmsNormParam.init(w_a, g_a, o_a, 32),
                .q_scale = null,
                .conv_w = w_a.alloc(f32, c3 * 4), .dconv_w = g_a.alloc(f32, c3 * 4), .m_cw = o_a.alloc(f32, c3 * 4), .v_cw = o_a.alloc(f32, c3 * 4),
                .conv_b = w_a.alloc(f32, c3), .dconv_b = g_a.alloc(f32, c3), .m_cb = o_a.alloc(f32, c3), .v_cb = o_a.alloc(f32, c3),
            };
        }
    }

    pub fn remapEma(self: HybridLayer, wb: [*]u8, eb: [*]u8, bb: [*]u8, ebb: [*]u8) HybridLayer {
        var dst = self;
        dst.norm1 = remapNorm(self.norm1, wb, eb);
        dst.norm2 = remapNorm(self.norm2, wb, eb);
        dst.ffn.w_gate = remapLinear(self.ffn.w_gate, wb, eb, bb, ebb);
        dst.ffn.w_up = remapLinear(self.ffn.w_up, wb, eb, bb, ebb);
        dst.ffn.w_down = remapLinear(self.ffn.w_down, wb, eb, bb, ebb);
        dst.q_or_qkv = remapLinear(self.q_or_qkv, wb, eb, bb, ebb);
        dst.k_or_z = remapLinear(self.k_or_z, wb, eb, bb, ebb);
        dst.o_proj = remapLinear(self.o_proj, wb, eb, bb, ebb);
        if (self.v_proj) |vp| dst.v_proj = remapLinear(vp, wb, eb, bb, ebb);
        if (self.a_proj) |ap| dst.a_proj = remapLinear(ap, wb, eb, bb, ebb);
        if (self.b_proj) |bp| dst.b_proj = remapLinear(bp, wb, eb, bb, ebb);
        dst.A_log = remapOptF32(self.A_log, wb, eb);
        dst.dt_bias = remapOptF32(self.dt_bias, wb, eb);
        if (self.head_nw) |hn| dst.head_nw = remapNorm(hn, wb, eb);
        if (self.q_scale) |qs| dst.q_scale = remapNorm(qs, wb, eb);
        dst.conv_w = remapOptF32(self.conv_w, wb, eb);
        dst.conv_b = remapOptF32(self.conv_b, wb, eb);
        return dst;
    }

    pub fn syncBf16(self: HybridLayer, s: cuda.Stream) void {
        self.ffn.w_gate.syncBf16(s);
        self.ffn.w_up.syncBf16(s);
        self.ffn.w_down.syncBf16(s);
        self.q_or_qkv.syncBf16(s);
        self.k_or_z.syncBf16(s);
        self.o_proj.syncBf16(s);
        if (self.v_proj) |vp| vp.syncBf16(s);
        if (self.a_proj) |ap| ap.syncBf16(s);
        if (self.b_proj) |bp| bp.syncBf16(s);
    }

    pub fn forward(
        self: HybridLayer, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_in: [*]const f32, x_out: [*]f32, valid_mask: ?[*]const u8,
        c: LayerFwdCache, sc: LayerScratch,
        B: usize, L: usize, D: usize, d_ff: usize, H: usize, H_kv: usize, use_bf16: bool, save_ckpts: bool,
    ) void {
        const rows = B * L;
        if (use_bf16) {
            cuda.jepa_rmsnorm_fwd_bf16out(s, x_in, self.norm1.w, c.x_norm1_bf16, c.inv_rms1, @intCast(rows), @intCast(D), 1e-6);
        } else {
            cuda.jepa_rmsnorm_fwd(s, x_in, self.norm1.w, sc.norm_tmp, c.inv_rms1, @intCast(rows), @intCast(D), 1e-6);
            cuda.jepa_cast_f32_to_bf16(s, sc.norm_tmp, c.x_norm1_bf16, @intCast(rows * D));
        }

        if (!self.is_qsa) {
            if (use_bf16) {
                self.q_or_qkv.fwdPrecast(cublas, s, c.x_norm1_bf16, c.qkv_raw, rows);
                self.k_or_z.fwdPrecast(cublas, s, c.x_norm1_bf16, c.z_blh, rows);
                self.a_proj.?.fwdPrecast(cublas, s, c.x_norm1_bf16, c.a_blh, rows);
                self.b_proj.?.fwdPrecast(cublas, s, c.x_norm1_bf16, c.b_blh, rows);
            } else {
                self.q_or_qkv.fwd(cublas, s, sc.norm_tmp, c.qkv_raw, sc.x_bf16, rows, false);
                self.k_or_z.fwd(cublas, s, sc.norm_tmp, c.z_blh, sc.x_bf16, rows, false);
                self.a_proj.?.fwd(cublas, s, sc.norm_tmp, c.a_blh, sc.x_bf16, rows, false);
                self.b_proj.?.fwd(cublas, s, sc.norm_tmp, c.b_blh, sc.x_bf16, rows, false);
            }

            cuda.jepa_causal_conv1d_silu_fwd(s, c.qkv_raw, self.conv_w.?, self.conv_b.?, sc.qkv_conv, @intCast(B), @intCast(L), @intCast(3 * D));
            cuda.jepa_qkv_split_l2norm_bhl(s, sc.qkv_conv, c.q_raw, c.k_raw, c.q_norm, c.k_norm, c.v_bhl, @intCast(B), @intCast(L), @intCast(H), 1e-6);
            cuda.jepa_deltanet_gate_fwd(s, c.a_blh, c.b_blh, self.A_log.?, self.dt_bias.?, c.g_bhl, c.beta_bhl, @intCast(B), @intCast(L), @intCast(H));

            cuda.jepa_deltanet_sram_fwd(
                s, c.q_norm, c.k_norm, c.v_bhl, c.g_bhl, c.beta_bhl, valid_mask,
                c.o_bhl, null, if (save_ckpts) c.ckpts else null, @intCast(B), @intCast(H), @intCast(L),
            );
            if (use_bf16) {
                cuda.jepa_head_rmsnorm_silu_fwd_bf16out(s, c.o_bhl, c.z_blh, self.head_nw.?.w, c.o_gated_bf16, @intCast(B), @intCast(L), @intCast(H), 1e-6);
                self.o_proj.fwdPrecast(cublas, s, c.o_gated_bf16, sc.sub_out, rows);
            } else {
                cuda.jepa_head_rmsnorm_silu_fwd(s, c.o_bhl, c.z_blh, self.head_nw.?.w, sc.o_gated_tmp, @intCast(B), @intCast(L), @intCast(H), 1e-6);
                cuda.jepa_cast_f32_to_bf16(s, sc.o_gated_tmp, c.o_gated_bf16, @intCast(rows * D));
                self.o_proj.fwd(cublas, s, sc.o_gated_tmp, sc.sub_out, sc.x_bf16, rows, false);
            }
        } else {
            if (use_bf16) {
                self.q_or_qkv.fwdPrecast(cublas, s, c.x_norm1_bf16, c.z_blh, rows);
                self.k_or_z.fwdPrecast(cublas, s, c.x_norm1_bf16, c.qkv_raw, rows);
                self.v_proj.?.fwdPrecast(cublas, s, c.x_norm1_bf16, sc.qkv_conv, rows);
            } else {
                self.q_or_qkv.fwd(cublas, s, sc.norm_tmp, c.z_blh, sc.x_bf16, rows, false);
                self.k_or_z.fwd(cublas, s, sc.norm_tmp, c.qkv_raw, sc.x_bf16, rows, false);
                self.v_proj.?.fwd(cublas, s, sc.norm_tmp, sc.qkv_conv, sc.x_bf16, rows, false);
            }

            cuda.jepa_transpose_blhd_to_bhld(s, c.z_blh, c.q_raw, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_transpose_blhd_to_bhld(s, c.qkv_raw, c.k_raw, @intCast(B), @intCast(L), @intCast(H_kv));
            cuda.jepa_transpose_blhd_to_bhld(s, sc.qkv_conv, c.v_bhl, @intCast(B), @intCast(L), @intCast(H_kv));

            cuda.jepa_l2norm_scale_hd32_fwd(s, c.q_raw, self.q_scale.?.w, c.q_norm, @intCast(B), @intCast(H), @intCast(L), 1e-6);
            cuda.jepa_l2norm_hd32_fwd(s, c.k_raw, c.k_norm, @intCast(B * H_kv * L), 1e-6);
            cuda.jepa_rope_fwd(s, c.q_norm, c.k_norm, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), 32, 10000.0);

            if (query_branch_active and !useGemmAttn(sc, B, H, L)) std.debug.panic("query-branch predictor needs the GEMM attention path (B={d} L={d})", .{ B, L });
            if (self.attn_window > 0) {
                cuda.jepa_qsa_gqa_fwd_win(s, c.q_norm, c.k_norm, c.v_bhl, valid_mask, c.o_bhl, c.lse, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), self.attn_window);
            } else if (useGemmAttn(sc, B, H, L)) {
                const rc = cuda.jepa_attn_gemm_fwd(cublas, s, c.q_norm, c.k_norm, c.v_bhl, valid_mask, c.o_bhl, c.lse, sc.attn_s.?, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L));
                if (rc != 0) std.debug.panic("jepa_attn_gemm_fwd failed: {d}", .{rc});
            } else {
                cuda.jepa_qsa_gqa_fwd(s, c.q_norm, c.k_norm, c.v_bhl, valid_mask, c.o_bhl, c.lse, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L));
            }
            if (use_bf16) {
                cuda.jepa_transpose_bhld_to_blhd_bf16out(s, c.o_bhl, c.o_gated_bf16, @intCast(B), @intCast(L), @intCast(H));
                self.o_proj.fwdPrecast(cublas, s, c.o_gated_bf16, sc.sub_out, rows);
            } else {
                cuda.jepa_transpose_bhld_to_blhd(s, c.o_bhl, sc.o_gated_tmp, @intCast(B), @intCast(L), @intCast(H));
                cuda.jepa_cast_f32_to_bf16(s, sc.o_gated_tmp, c.o_gated_bf16, @intCast(rows * D));
                self.o_proj.fwd(cublas, s, sc.o_gated_tmp, sc.sub_out, sc.x_bf16, rows, false);
            }
        }

        if (use_bf16) {
            cuda.jepa_residual_rmsnorm_fwd_bf16out(s, x_in, sc.sub_out, c.x_mid, self.norm2.w, c.x_norm2_bf16, c.inv_rms2, @intCast(rows), @intCast(D), 1e-6);
        } else {
            cuda.memcpyD2D(c.x_mid, x_in, rows * D * @sizeOf(f32), s);
            cuda.jepa_residual_rmsnorm_fwd(s, c.x_mid, sc.sub_out, self.norm2.w, sc.norm_tmp, c.inv_rms2, @intCast(rows), @intCast(D), 1e-6);
            cuda.jepa_cast_f32_to_bf16(s, sc.norm_tmp, c.x_norm2_bf16, @intCast(rows * D));
        }

        if (use_bf16 and c.ffn_bf16_cache) {
            self.ffn.w_gate.fwdPrecastBf16(cublas, s, c.x_norm2_bf16, c.ff_gate_bf16, rows);
            self.ffn.w_up.fwdPrecastBf16(cublas, s, c.x_norm2_bf16, c.ff_up_bf16, rows);
            cuda.jepa_swiglu_fwd_bf16(s, c.ff_gate_bf16, c.ff_up_bf16, sc.x_bf16, @intCast(rows * d_ff));
            self.ffn.w_down.fwdPrecast(cublas, s, sc.x_bf16, sc.sub_out, rows);
        } else {
            const ff_gate = if (c.ffn_recompute) sc.d_gate else c.ff_gate;
            const ff_up = if (c.ffn_recompute) sc.d_up else c.ff_up;
            if (use_bf16) {
                self.ffn.w_gate.fwdPrecast(cublas, s, c.x_norm2_bf16, ff_gate, rows);
                self.ffn.w_up.fwdPrecast(cublas, s, c.x_norm2_bf16, ff_up, rows);
            } else {
                self.ffn.w_gate.fwd(cublas, s, sc.norm_tmp, ff_gate, sc.x_bf16, rows, false);
                self.ffn.w_up.fwd(cublas, s, sc.norm_tmp, ff_up, sc.x_bf16, rows, false);
            }
            if (use_bf16) {
                cuda.jepa_swiglu_fwd_bf16out(s, ff_gate, ff_up, sc.x_bf16, @intCast(rows * d_ff));
                self.ffn.w_down.fwdPrecast(cublas, s, sc.x_bf16, sc.sub_out, rows);
            } else {
                cuda.jepa_swiglu_fwd(s, ff_gate, ff_up, sc.ff_act, @intCast(rows * d_ff));
                self.ffn.w_down.fwd(cublas, s, sc.ff_act, sc.sub_out, sc.x_bf16, rows, false);
            }
        }
        cuda.jepa_add_out(s, c.x_mid, sc.sub_out, x_out, @intCast(rows * D));
    }

    pub fn backward(
        self: HybridLayer, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_in: [*]const f32, dx_inout: [*]f32, valid_mask: ?[*]const u8,
        c: LayerFwdCache, sc: LayerScratch,
        B: usize, L: usize, D: usize, d_ff: usize, H: usize, H_kv: usize, use_bf16: bool,
    ) void {
        const rows = B * L;
        if (use_bf16 and c.ffn_bf16_cache) {
            cuda.jepa_swiglu_fwd_bf16(s, c.ff_gate_bf16, c.ff_up_bf16, sc.x_bf16, @intCast(rows * d_ff));
            self.ffn.w_down.bwdPrecast(cublas, s, sc.x_bf16, dx_inout, sc.d_act, sc.dy_bf16, rows, 1.0, false);
            cuda.jepa_swiglu_bwd_bf16(s, sc.d_act, c.ff_gate_bf16, c.ff_up_bf16, sc.dy_bf16, sc.x_bf16, @intCast(rows * d_ff));
            self.ffn.w_gate.bwdPrecastDyBf16(cublas, s, c.x_norm2_bf16, sc.dy_bf16, sc.d_norm, rows, 1.0, false);
            self.ffn.w_up.bwdPrecastDyBf16(cublas, s, c.x_norm2_bf16, sc.x_bf16, sc.d_norm, rows, 1.0, true);
        } else {
            var ff_gate = c.ff_gate;
            var ff_up = c.ff_up;
            if (c.ffn_recompute) {
                // Recompute gate/up into d_gate/d_up from the stored BF16 input; swiglu_bwd below then overwrites them
                // in place with their gradients (one thread per element reads all inputs before writing).
                ff_gate = sc.d_gate;
                ff_up = sc.d_up;
                if (use_bf16) {
                    self.ffn.w_gate.fwdPrecast(cublas, s, c.x_norm2_bf16, ff_gate, rows);
                    self.ffn.w_up.fwdPrecast(cublas, s, c.x_norm2_bf16, ff_up, rows);
                } else {
                    cuda.jepa_cast_bf16_to_f32(s, c.x_norm2_bf16, sc.norm_tmp, @intCast(rows * D));
                    self.ffn.w_gate.fwd(cublas, s, sc.norm_tmp, ff_gate, sc.x_bf16, rows, false);
                    self.ffn.w_up.fwd(cublas, s, sc.norm_tmp, ff_up, sc.x_bf16, rows, false);
                }
            }
            if (use_bf16) {
                cuda.jepa_swiglu_fwd_bf16out(s, ff_gate, ff_up, sc.x_bf16, @intCast(rows * d_ff));
                self.ffn.w_down.bwdPrecast(cublas, s, sc.x_bf16, dx_inout, sc.d_act, sc.dy_bf16, rows, 1.0, false);
            } else {
                cuda.jepa_swiglu_fwd(s, ff_gate, ff_up, sc.ff_act, @intCast(rows * d_ff));
                self.ffn.w_down.bwd(cublas, s, sc.ff_act, dx_inout, sc.d_act, sc.x_bf16, sc.dy_bf16, rows, false);
            }
            cuda.jepa_swiglu_bwd(s, sc.d_act, ff_gate, ff_up, sc.d_gate, sc.d_up, @intCast(rows * d_ff));
            if (use_bf16) {
                self.ffn.w_gate.bwdPrecast(cublas, s, c.x_norm2_bf16, sc.d_gate, sc.d_norm, sc.dy_bf16, rows, 1.0, false);
                self.ffn.w_up.bwdPrecast(cublas, s, c.x_norm2_bf16, sc.d_up, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
            } else {
                cuda.jepa_cast_bf16_to_f32(s, c.x_norm2_bf16, sc.norm_tmp, @intCast(rows * D));
                self.ffn.w_gate.bwd(cublas, s, sc.norm_tmp, sc.d_gate, sc.d_norm, sc.x_bf16, sc.dy_bf16, rows, false);
                self.ffn.w_up.bwd(cublas, s, sc.norm_tmp, sc.d_up, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
            }
        }
        cuda.jepa_rmsnorm_bwd(s, sc.d_norm, c.x_mid, self.norm2.w, c.inv_rms2, sc.d_sub, self.norm2.dw, @intCast(rows), @intCast(D));
        cuda.jepa_add_inplace(s, dx_inout, sc.d_sub, @intCast(rows * D));

        if (use_bf16) {
            self.o_proj.bwdPrecast(cublas, s, c.o_gated_bf16, dx_inout, sc.d_o_gated, sc.dy_bf16, rows, 1.0, false);
        } else {
            cuda.jepa_cast_bf16_to_f32(s, c.o_gated_bf16, sc.o_gated_tmp, @intCast(rows * D));
            self.o_proj.bwd(cublas, s, sc.o_gated_tmp, dx_inout, sc.d_o_gated, sc.x_bf16, sc.dy_bf16, rows, false);
        }

        if (!self.is_qsa) {
            cuda.jepa_head_rmsnorm_silu_bwd(s, sc.d_o_gated, c.o_bhl, c.z_blh, self.head_nw.?.w, sc.d_o_bhl, sc.d_z_blh, self.head_nw.?.dw, @intCast(B), @intCast(L), @intCast(H), 1e-6);
            cuda.jepa_deltanet_sram_bwd(
                s, sc.d_o_bhl, c.q_norm, c.k_norm, c.v_bhl, c.g_bhl, c.beta_bhl, valid_mask, c.ckpts,
                sc.d_q_norm, sc.d_k_norm, sc.d_v_bhl, sc.d_g_bhl, sc.d_beta_bhl, @intCast(B), @intCast(H), @intCast(L),
            );
            cuda.jepa_deltanet_gate_bwd(
                s, sc.d_g_bhl, sc.d_beta_bhl, c.a_blh, c.b_blh, self.A_log.?, self.dt_bias.?,
                sc.d_a_blh, sc.d_b_blh, self.dA_log.?, self.ddt_bias.?, @intCast(B), @intCast(L), @intCast(H),
            );
            cuda.jepa_l2norm_qkv_merge_bhl(s, sc.d_q_norm, sc.d_k_norm, sc.d_v_bhl, c.q_raw, c.k_raw, sc.d_qkv_conv, @intCast(B), @intCast(L), @intCast(H), 1e-6);

            cuda.jepa_causal_conv1d_silu_bwd(s, sc.d_qkv_conv, c.qkv_raw, self.conv_w.?, self.conv_b.?, sc.d_qkv_raw, self.dconv_w.?, self.dconv_b.?, @intCast(B), @intCast(L), @intCast(3 * D));

            if (use_bf16) {
                self.q_or_qkv.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_qkv_raw, sc.d_norm, sc.dy_bf16, rows, 1.0, false);
                self.k_or_z.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_z_blh, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
                self.a_proj.?.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_a_blh, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
                self.b_proj.?.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_b_blh, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
            } else {
                cuda.jepa_cast_bf16_to_f32(s, c.x_norm1_bf16, sc.norm_tmp, @intCast(rows * D));
                self.q_or_qkv.bwd(cublas, s, sc.norm_tmp, sc.d_qkv_raw, sc.d_norm, sc.x_bf16, sc.dy_bf16, rows, false);
                self.k_or_z.bwd(cublas, s, sc.norm_tmp, sc.d_z_blh, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
                self.a_proj.?.bwd(cublas, s, sc.norm_tmp, sc.d_a_blh, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
                self.b_proj.?.bwd(cublas, s, sc.norm_tmp, sc.d_b_blh, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
            }
        } else {
            cuda.jepa_transpose_blhd_to_bhld(s, sc.d_o_gated, sc.d_o_bhl, @intCast(B), @intCast(L), @intCast(H));
            if (query_branch_active and !useGemmAttn(sc, B, H, L)) std.debug.panic("query-branch predictor needs the GEMM attention path (B={d} L={d})", .{ B, L });
            if (self.attn_window > 0) {
                cuda.jepa_qsa_gqa_bwd_win(
                    s, sc.d_o_bhl, c.o_bhl, c.lse, c.q_norm, c.k_norm, c.v_bhl, valid_mask,
                    sc.d_q_norm, sc.d_k_norm, sc.d_v_bhl, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), self.attn_window,
                );
            } else if (useGemmAttn(sc, B, H, L)) {
                const rc = cuda.jepa_attn_gemm_bwd(
                    cublas, s, sc.d_o_bhl, c.o_bhl, c.lse, c.q_norm, c.k_norm, c.v_bhl, valid_mask,
                    sc.d_q_norm, sc.d_k_norm, sc.d_v_bhl, sc.attn_s.?, sc.attn_ds.?, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L),
                );
                if (rc != 0) std.debug.panic("jepa_attn_gemm_bwd failed: {d}", .{rc});
            } else {
                cuda.jepa_qsa_gqa_bwd(
                    s, sc.d_o_bhl, c.o_bhl, c.lse, c.q_norm, c.k_norm, c.v_bhl, valid_mask,
                    sc.d_q_norm, sc.d_k_norm, sc.d_v_bhl, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L),
                );
            }
            cuda.jepa_rope_bwd(s, sc.d_q_norm, sc.d_k_norm, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), 32, 10000.0);
            cuda.jepa_l2norm_scale_hd32_bwd(s, sc.d_q_norm, c.q_raw, self.q_scale.?.w, sc.d_q_raw, self.q_scale.?.dw, @intCast(B), @intCast(H), @intCast(L), 1e-6);
            cuda.jepa_l2norm_hd32_bwd(s, sc.d_k_norm, c.k_raw, sc.d_k_raw, @intCast(B * H_kv * L), 1e-6);

            cuda.jepa_transpose_bhld_to_blhd(s, sc.d_q_raw, sc.d_z_blh, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_transpose_bhld_to_blhd(s, sc.d_k_raw, sc.d_qkv_raw, @intCast(B), @intCast(L), @intCast(H_kv));
            cuda.jepa_transpose_bhld_to_blhd(s, sc.d_v_bhl, sc.d_qkv_conv, @intCast(B), @intCast(L), @intCast(H_kv));

            if (use_bf16) {
                self.q_or_qkv.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_z_blh, sc.d_norm, sc.dy_bf16, rows, 1.0, false);
                self.k_or_z.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_qkv_raw, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
                self.v_proj.?.bwdPrecast(cublas, s, c.x_norm1_bf16, sc.d_qkv_conv, sc.d_norm, sc.dy_bf16, rows, 1.0, true);
            } else {
                cuda.jepa_cast_bf16_to_f32(s, c.x_norm1_bf16, sc.norm_tmp, @intCast(rows * D));
                self.q_or_qkv.bwd(cublas, s, sc.norm_tmp, sc.d_z_blh, sc.d_norm, sc.x_bf16, sc.dy_bf16, rows, false);
                self.k_or_z.bwd(cublas, s, sc.norm_tmp, sc.d_qkv_raw, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
                self.v_proj.?.bwd(cublas, s, sc.norm_tmp, sc.d_qkv_conv, sc.d_sub, sc.x_bf16, sc.dy_bf16, rows, false);
                cuda.jepa_add_inplace(s, sc.d_norm, sc.d_sub, @intCast(rows * D));
            }
        }

        cuda.jepa_rmsnorm_bwd(s, sc.d_norm, x_in, self.norm1.w, c.inv_rms1, sc.d_sub, self.norm1.dw, @intCast(rows), @intCast(D));
        cuda.jepa_add_inplace(s, dx_inout, sc.d_sub, @intCast(rows * D));
    }

    pub fn stepOptim(
        self: HybridLayer, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32,
        lr_muon: f32, lr_adamw: f32, mom: f32, wd: f32, step1: usize, bf16: bool, num_heads: usize, d_model: usize,
    ) void {
        self.norm1.stepAdamW(s, lr_adamw, step1);
        self.norm2.stepAdamW(s, lr_adamw, step1);
        self.ffn.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        self.q_or_qkv.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        self.k_or_z.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        self.o_proj.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        if (self.v_proj) |vp| vp.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        if (self.a_proj) |ap| ap.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        if (self.b_proj) |bp| bp.stepMuon(cublas, s, scratch, lr_muon, mom, wd, step1, bf16);
        if (self.q_scale) |qs| qs.stepAdamW(s, lr_adamw * 5.0, step1);
        if (!self.is_qsa) {
            cuda.jepa_adamw_step(s, self.A_log.?, self.dA_log.?, self.m_A.?, self.v_A.?, @intCast(num_heads), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
            cuda.jepa_adamw_step(s, self.dt_bias.?, self.ddt_bias.?, self.m_dt.?, self.v_dt.?, @intCast(num_heads), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
            self.head_nw.?.stepAdamW(s, lr_adamw, step1);
            cuda.jepa_adamw_step(s, self.conv_w.?, self.dconv_w.?, self.m_cw.?, self.v_cw.?, @intCast(3 * d_model * 4), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
            cuda.jepa_adamw_step(s, self.conv_b.?, self.dconv_b.?, self.m_cb.?, self.v_cb.?, @intCast(3 * d_model), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
        }
    }
};

fn fillGaussianLike(slice: []f32, std_dev: f32, rand: std.Random) void {
    const scale = 2.0 * std_dev;
    for (slice) |*v| {
        const u = (rand.float(f32) + rand.float(f32) + rand.float(f32)) - 1.5;
        v.* = u * scale;
    }
}

pub const JepaFullModel = struct {
    cfg: cfg_mod.ModelConfig,
    w_arena: cuda.DeviceArena,
    g_arena: cuda.DeviceArena,
    o_arena: cuda.DeviceArena,
    bf16_arena: cuda.DeviceArena,
    // EMA Target weight shadow arenas (forward-only, zero Target backward!)
    ema_w_arena: cuda.DeviceArena,
    ema_bf16_arena: cuda.DeviceArena,
    // Separate tiny arena for 4xD horizon embeddings (preserves 100% w_arena ckpt compatibility!)
    attn_arena: cuda.DeviceArena,
    act_arena: cuda.DeviceArena,

    emb_table: [*]f32,
    demb_table: [*]f32,
    m_emb: [*]f32,
    v_emb: [*]f32,
    ema_emb_table: [*]f32,

    byte_layers: []HybridLayer,
    ema_byte_layers: []HybridLayer,
    byte_inputs: [][*]f32,
    byte_caches: []LayerFwdCache,
    byte_sc: LayerScratch,
    byte_ff: usize,

    router_q: Linear,
    router_k: Linear,
    chunk_proj: Linear,
    ema_router_q: Linear,
    ema_router_k: Linear,
    ema_chunk_proj: Linear,

    layers: []HybridLayer,
    ema_layers: []HybridLayer,
    final_norm: RmsNormParam, // predictor output norm (after layer num_layers)
    ema_final_norm: RmsNormParam, // unused by the EMA pass since D16 (kept so the EMA arena mirrors the online one)
    enc_norm: RmsNormParam, // D16: world-state norm after layer enc_layers -> s(t)
    ema_enc_norm: RmsNormParam, // D16: the target's norm -> y
    q_emb: RmsNormParam, // D16: learned blank query token q; q(n) = q_emb + sinusoid(log n), AdamW
    pred_in: [*]f32, // (B*K, D) predictor input of the training pass: [x_1 .. x_k, q(n), 0 ..]
    pred_valid: [*]u8, // (B*K) training pass (read again by backwardPredictor)
    pred_valid_fo: [*]u8, // (B*K) forward-only passes, so they never clobber the training mask
    pred_qs: [*]i32, // (B*K, used R) first query slot per predictor row, training pass
    pred_qs_fo: [*]i32, // same, forward-only passes

    // Online zero-recompute cache + single shared forward-only EMA Target scratch!
    online_inputs: [][*]f32,
    online_caches: []LayerFwdCache,
    tgt_ping: [2][*]f32,
    tgt_fwd_cache: LayerFwdCache,
    wk: LayerScratch,

    pub fn init(allocator: std.mem.Allocator, cfg: cfg_mod.ModelConfig, stream: cuda.Stream) !JepaFullModel {
        const est_params = cfg.paramCountJepa() + 12 * 1024 * 1024;
        var w_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var g_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var o_a = cuda.DeviceArena.init((est_params * 3 / 2) * @sizeOf(f32));
        var b_a = cuda.DeviceArena.init(est_params * @sizeOf(u16));

        const B = cfg.batch_size;
        const L = cfg.seq_len;
        const K_cap = cfg.kCap();

        const on_rows = B * K_cap;
        const on_ck = B * ((K_cap + 7) / 8); // matches CKPT_STRIDE = 8 in deltanet.cu (2x less VRAM & HBM traffic!)
        const Lp = cfg.predLen();
        const pred_r = B * cfg.ctx_per_row;
        const pred_rows = @max(on_rows, pred_r * Lp);
        const pred_ck = @max(on_ck, pred_r * ((Lp + 7) / 8));
        // D1/D8: the EMA target now runs one causal pass over the full window (B x K_cap rows).
        const tg_rows = on_rows;
        const max_rows = @max(on_rows, pred_rows);

        const byte_ff = cfg.d_byte * 3;
        const max_byte_rows = B * L;
        const max_byte_ck = B * ((L + 7) / 8);

        // 10.6 GB activation arena: Online (6.8 GB) + Byte (1.4 GB) + 1x EMA Target fwd (0.5 GB) + Scratch (0.7 GB)!
        var act_a = cuda.DeviceArena.initGrowable(); // exact size: holds what is allocated below and no more

        const emb_n = cfg.vocab_size * cfg.d_byte;
        const emb_table = w_a.alloc(f32, emb_n);
        const demb_table = g_a.alloc(f32, emb_n);
        const m_emb = o_a.alloc(f32, emb_n);
        const v_emb = o_a.alloc(f32, emb_n);

        const byte_layers = try allocator.alloc(HybridLayer, cfg.byte_layers);
        const byte_caches = try allocator.alloc(LayerFwdCache, cfg.byte_layers);
        for (0..cfg.byte_layers) |bl| {
            const byte_qsa = cfg.enc_all_qsa;
            byte_layers[bl] = HybridLayer.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, byte_ff, cfg.byte_heads, cfg.byte_heads, byte_qsa);
            if (byte_qsa) byte_layers[bl].attn_window = 16; // local 16B FlashAttention-2 byte tokenizer
            byte_caches[bl] = if (cfg.use_bf16)
                LayerFwdCache.initBf16Ffn(&act_a, max_byte_rows, max_byte_ck, cfg.d_byte, byte_ff, cfg.byte_heads, cfg.byte_heads, byte_qsa, true)
            else
                LayerFwdCache.initRecompute(&act_a, max_byte_rows, max_byte_ck, cfg.d_byte, byte_ff, cfg.byte_heads, cfg.byte_heads, byte_qsa, true);
        }

        const router_q = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_byte);
        const router_k = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_byte);
        const chunk_proj = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_model);

        const layers = try allocator.alloc(HybridLayer, cfg.num_layers);
        const online_caches = try allocator.alloc(LayerFwdCache, cfg.num_layers);
        for (0..cfg.num_layers) |l| {
            // Predictor [enc_layers, num_layers): always 4L All-QSA multi-hop attention.
            // Encoder [0, enc_layers): All-QSA when cfg.enc_all_qsa, else [1 QSA + 3 DeltaNet] hybrid.
            const is_qsa = cfg.enc_all_qsa or (l >= cfg.enc_layers) or (l % 4 == 0);
            const l_rows = if (l >= cfg.enc_layers) pred_rows else on_rows;
            const l_ck = if (l >= cfg.enc_layers) pred_ck else on_ck;
            layers[l] = HybridLayer.init(&w_a, &g_a, &o_a, &b_a, cfg.d_model, cfg.ffn_hidden, cfg.num_heads, cfg.qsa_kv_heads, is_qsa);
            online_caches[l] = if (cfg.use_bf16)
                LayerFwdCache.initBf16Ffn(&act_a, l_rows, l_ck, cfg.d_model, cfg.ffn_hidden, cfg.num_heads, cfg.qsa_kv_heads, is_qsa, true)
            else
                LayerFwdCache.initRecompute(&act_a, l_rows, l_ck, cfg.d_model, cfg.ffn_hidden, cfg.num_heads, cfg.qsa_kv_heads, is_qsa, true);
        }

        const final_norm = RmsNormParam.init(&w_a, &g_a, &o_a, cfg.d_model);
        const enc_norm = RmsNormParam.init(&w_a, &g_a, &o_a, cfg.d_model);
        const q_emb = RmsNormParam.init(&w_a, &g_a, &o_a, cfg.d_model); // keeps the 0.02 Gaussian init below

        // Exact-size EMA Target weight shadow arenas (only ~745 MB total, frees 6.5+ GB!)
        var ema_w_a = cuda.DeviceArena.init(w_a.offset + 4096);
        ema_w_a.offset = w_a.offset;
        var ema_b_a = cuda.DeviceArena.init(b_a.offset + 4096);
        ema_b_a.offset = b_a.offset;

        const wb = w_a.base;
        const eb = ema_w_a.base;
        const bb = b_a.base;
        const ebb = ema_b_a.base;

        const ema_emb_table = remapF32(emb_table, wb, eb);
        const ema_byte_layers = try allocator.alloc(HybridLayer, cfg.byte_layers);
        for (0..cfg.byte_layers) |bl| ema_byte_layers[bl] = byte_layers[bl].remapEma(wb, eb, bb, ebb);
        const ema_router_q = remapLinear(router_q, wb, eb, bb, ebb);
        const ema_router_k = remapLinear(router_k, wb, eb, bb, ebb);
        const ema_chunk_proj = remapLinear(chunk_proj, wb, eb, bb, ebb);
        const ema_layers = try allocator.alloc(HybridLayer, cfg.num_layers);
        for (0..cfg.num_layers) |l| ema_layers[l] = layers[l].remapEma(wb, eb, bb, ebb);
        const ema_final_norm = remapNorm(final_norm, wb, eb);
        const ema_enc_norm = remapNorm(enc_norm, wb, eb);


        const byte_inputs = try allocator.alloc([*]f32, cfg.byte_layers + 1);
        for (0..cfg.byte_layers + 1) |bl| byte_inputs[bl] = act_a.alloc(f32, max_byte_rows * cfg.d_byte);
        const byte_sc = LayerScratch.init(&act_a, max_byte_rows, cfg.d_byte, byte_ff, cfg.byte_heads);

        const online_inputs = try allocator.alloc([*]f32, cfg.num_layers + 1);
        for (0..cfg.num_layers + 1) |l| {
            const in_rows = if (l > cfg.enc_layers) pred_rows else on_rows;
            online_inputs[l] = act_a.alloc(f32, in_rows * cfg.d_model);
        }
        const tgt_ping = [2][*]f32{
            act_a.alloc(f32, tg_rows * cfg.d_model),
            act_a.alloc(f32, tg_rows * cfg.d_model),
        };
        // Single reusable forward-only cache for EMA Target (allocated with is_qsa=false so it holds both DeltaNet & QSA!)
        var tgt_fwd_cache = LayerFwdCache.initRecompute(&act_a, tg_rows, 1, cfg.d_model, cfg.ffn_hidden, cfg.num_heads, cfg.qsa_kv_heads, false, false);
        tgt_fwd_cache.lse = act_a.alloc(f32, tg_rows * cfg.num_heads);
        var wk = LayerScratch.init(&act_a, max_rows, cfg.d_model, cfg.ffn_hidden, cfg.num_heads);
        // Backbone attention scratch covers both encoder (B*H*K_cap*K_cap) and predictor (pred_r*H*Lp*Lp).
        const attn_a = wk.addAttn(@max(on_rows * cfg.num_heads * K_cap, pred_rows * cfg.num_heads * Lp));

        std.debug.print("[mem] JEPA activation cache (EMA Target mode): {d:.2} GB (exact, growable arena)\n", .{act_a.usedMB() / 1024.0});

        const w_floats = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, w_floats);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(2026);
        const rand = prng.random();
        fillGaussianLike(h_init, 0.02, rand);
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);

        const resid_std: f32 = 0.02 / @sqrt(@as(f32, @floatFromInt(2 * cfg.num_layers)));
        const max_mat = @max(cfg.d_model * cfg.ffn_hidden, cfg.d_byte * cfg.d_byte);
        const h_tmp = try allocator.alloc(f32, max_mat);
        defer allocator.free(h_tmp);

        fillGaussianLike(h_tmp[0 .. cfg.d_byte * cfg.d_byte], 0.06, rand);
        cuda.memcpyH2D(router_q.w, h_tmp.ptr, cfg.d_byte * cfg.d_byte * @sizeOf(f32), stream);
        if (cfg.enc_all_qsa) {
            // Independent random router_k when byte front-end is QSA so comp starts ~2-4 B/c instead of 244 B/c!
            fillGaussianLike(h_tmp[0 .. cfg.d_byte * cfg.d_byte], 0.06, rand);
        } else {
            for (h_tmp[0 .. cfg.d_byte * cfg.d_byte]) |*v| v.* += (rand.float(f32) - 0.5) * 0.01;
        }
        cuda.memcpyH2D(router_k.w, h_tmp.ptr, cfg.d_byte * cfg.d_byte * @sizeOf(f32), stream);


        const ones = try allocator.alloc(f32, cfg.d_model);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        const qscale_init = try allocator.alloc(f32, @max(cfg.num_heads, cfg.byte_heads));
        defer allocator.free(qscale_init);
        for (qscale_init) |*v| v.* = 1.5;
        const dt_init = try allocator.alloc(f32, @max(cfg.num_heads, cfg.byte_heads));
        defer allocator.free(dt_init);
        for (dt_init) |*v| v.* = -3.0;

        cuda.memcpyH2D(final_norm.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
        cuda.memcpyH2D(enc_norm.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
        for (byte_layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, cfg.d_byte * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, cfg.d_byte * @sizeOf(f32), stream);
            if (ly.q_scale) |qs| cuda.memcpyH2D(qs.w, qscale_init.ptr, cfg.byte_heads * @sizeOf(f32), stream);
            if (!ly.is_qsa) {
                cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.A_log.?, ones.ptr, cfg.byte_heads * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.dt_bias.?, dt_init.ptr, cfg.byte_heads * @sizeOf(f32), stream);
            }
        }
        for (layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
            if (ly.q_scale) |qs| cuda.memcpyH2D(qs.w, qscale_init.ptr, cfg.num_heads * @sizeOf(f32), stream);
            fillGaussianLike(h_tmp[0 .. cfg.d_model * cfg.d_model], resid_std, rand);
            cuda.memcpyH2D(ly.o_proj.w, h_tmp.ptr, cfg.d_model * cfg.d_model * @sizeOf(f32), stream);
            fillGaussianLike(h_tmp[0 .. cfg.ffn_hidden * cfg.d_model], resid_std, rand);
            cuda.memcpyH2D(ly.ffn.w_down.w, h_tmp.ptr, cfg.ffn_hidden * cfg.d_model * @sizeOf(f32), stream);
            if (!ly.is_qsa) {
                cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.A_log.?, ones.ptr, cfg.num_heads * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.dt_bias.?, dt_init.ptr, cfg.num_heads * @sizeOf(f32), stream);
            }
        }

        cuda.memsetZero(g_a.base, g_a.offset, stream);
        cuda.memsetZero(o_a.base, o_a.offset, stream);

        const m = JepaFullModel{
            .cfg = cfg,
            .w_arena = w_a, .g_arena = g_a, .o_arena = o_a, .bf16_arena = b_a,
            .ema_w_arena = ema_w_a, .ema_bf16_arena = ema_b_a, .attn_arena = attn_a, .act_arena = act_a,
            .emb_table = emb_table, .demb_table = demb_table, .m_emb = m_emb, .v_emb = v_emb,
            .ema_emb_table = ema_emb_table,
            .byte_layers = byte_layers, .ema_byte_layers = ema_byte_layers,
            .byte_inputs = byte_inputs, .byte_caches = byte_caches, .byte_sc = byte_sc, .byte_ff = byte_ff,
            .router_q = router_q, .router_k = router_k, .chunk_proj = chunk_proj,
            .ema_router_q = ema_router_q, .ema_router_k = ema_router_k, .ema_chunk_proj = ema_chunk_proj,
            .layers = layers, .ema_layers = ema_layers,
            .final_norm = final_norm, .ema_final_norm = ema_final_norm,
            .enc_norm = enc_norm, .ema_enc_norm = ema_enc_norm,
            .q_emb = q_emb, .pred_in = act_a.alloc(f32, pred_rows * cfg.d_model), .pred_valid = act_a.alloc(u8, pred_rows), .pred_valid_fo = act_a.alloc(u8, on_rows),
            .pred_qs = act_a.alloc(i32, pred_rows), .pred_qs_fo = act_a.alloc(i32, on_rows),
            .online_inputs = online_inputs, .online_caches = online_caches,
            .tgt_ping = tgt_ping, .tgt_fwd_cache = tgt_fwd_cache,
            .wk = wk,
        };
        if (cfg.use_bf16) m.syncAllBf16(stream);
        m.syncEmaFromOnline(stream);
        cuda.sync(stream);
        return m;
    }

    pub fn deinit(self: *JepaFullModel, allocator: std.mem.Allocator) void {
        allocator.free(self.byte_layers);
        allocator.free(self.ema_byte_layers);
        allocator.free(self.byte_inputs);
        allocator.free(self.byte_caches);
        allocator.free(self.layers);
        allocator.free(self.ema_layers);
        allocator.free(self.online_inputs);
        allocator.free(self.online_caches);
        self.act_arena.deinit();
        self.attn_arena.deinit();
        self.ema_bf16_arena.deinit();
        self.ema_w_arena.deinit();
        self.bf16_arena.deinit();
        self.o_arena.deinit();
        self.g_arena.deinit();
        self.w_arena.deinit();
    }

    pub fn weightFloats(self: JepaFullModel) usize {
        return self.w_arena.offset / @sizeOf(f32);
    }

    pub fn optFloats(self: JepaFullModel) usize {
        return self.o_arena.offset / @sizeOf(f32);
    }

    pub fn zeroGrads(self: JepaFullModel, s: cuda.Stream) void {
        cuda.memsetZero(self.g_arena.base, self.g_arena.offset, s);
    }

    pub fn syncAllBf16(self: JepaFullModel, s: cuda.Stream) void {
        for (self.byte_layers) |ly| ly.syncBf16(s);
        self.router_q.syncBf16(s);
        self.router_k.syncBf16(s);
        self.chunk_proj.syncBf16(s);
        for (self.layers) |ly| ly.syncBf16(s);
    }

    pub fn syncEmaBf16(self: JepaFullModel, s: cuda.Stream) void {
        for (self.ema_byte_layers) |ly| ly.syncBf16(s);
        self.ema_router_q.syncBf16(s);
        self.ema_router_k.syncBf16(s);
        self.ema_chunk_proj.syncBf16(s);
        // Only encoder layers [0, enc_layers) are ever run in EMA forward; skip unused predictor layers!
        for (self.ema_layers[0..self.cfg.enc_layers]) |ly| ly.syncBf16(s);
    }

    pub fn syncEmaFromOnline(self: JepaFullModel, s: cuda.Stream) void {
        cuda.memcpyD2D(self.ema_w_arena.base, self.w_arena.base, self.w_arena.offset, s);
        if (self.cfg.use_bf16) cuda.memcpyD2D(self.ema_bf16_arena.base, self.bf16_arena.base, self.bf16_arena.offset, s);
    }

    pub fn updateEma(self: JepaFullModel, s: cuda.Stream, decay: f32) void {
        const dst: [*]f32 = @ptrCast(@alignCast(self.ema_w_arena.base));
        const src: [*]const f32 = @ptrCast(@alignCast(self.w_arena.base));
        if (self.cfg.enc_layers < self.cfg.num_layers) {
            // Update emb + byte_layers + router + chunk_proj + enc_layers[0..enc_layers), plus enc_norm; skip unused predictor layers!
            const enc_prefix_floats = (@intFromPtr(self.layers[self.cfg.enc_layers].norm1.w) - @intFromPtr(self.w_arena.base)) / @sizeOf(f32);
            cuda.jepa_ema_update(s, dst, src, @intCast(enc_prefix_floats), decay);
            cuda.jepa_ema_update(s, self.ema_enc_norm.w, self.enc_norm.w, @intCast(self.cfg.d_model), decay);
        } else {
            cuda.jepa_ema_update(s, dst, src, @intCast(self.weightFloats()), decay);
        }
        if (self.cfg.use_bf16) self.syncEmaBf16(s);
    }

    pub fn forwardByteFrontEnd(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, byte_ids: [*]const u8, B: usize, L: usize, save_ckpts: bool) [*]f32 {
        cuda.jepa_embedding_fwd(s, byte_ids, self.emb_table, self.byte_inputs[0], @intCast(B * L), @intCast(self.cfg.d_byte));
        if (diag_hook) |h| h('b', 0, self.byte_inputs[0]);
        for (0..self.cfg.byte_layers) |bl| {
            self.byte_layers[bl].forward(
                cublas, s, self.byte_inputs[bl], self.byte_inputs[bl + 1], null,
                self.byte_caches[bl], self.byte_sc, B, L, self.cfg.d_byte, self.byte_ff,
                self.cfg.byte_heads, self.cfg.byte_heads, self.cfg.use_bf16, save_ckpts,
            );
            if (diag_hook) |h| h('b', bl + 1, self.byte_inputs[bl + 1]);
        }
        return self.byte_inputs[self.cfg.byte_layers];
    }

    pub fn forwardByteFrontEndEma(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, byte_ids: [*]const u8, B: usize, L: usize) [*]f32 {
        cuda.jepa_embedding_fwd(s, byte_ids, self.ema_emb_table, self.byte_inputs[0], @intCast(B * L), @intCast(self.cfg.d_byte));
        if (diag_hook) |h| h('B', 0, self.byte_inputs[0]);
        for (0..self.cfg.byte_layers) |bl| {
            self.ema_byte_layers[bl].forward(
                cublas, s, self.byte_inputs[bl], self.byte_inputs[bl + 1], null,
                self.byte_caches[bl], self.byte_sc, B, L, self.cfg.d_byte, self.byte_ff,
                self.cfg.byte_heads, self.cfg.byte_heads, self.cfg.use_bf16, false,
            );
            if (diag_hook) |h| h('B', bl + 1, self.byte_inputs[bl + 1]);
        }
        return self.byte_inputs[self.cfg.byte_layers];
    }

    pub fn backwardByteFrontEnd(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, byte_ids: [*]const u8, dh_byte_inout: [*]f32, B: usize, L: usize) void {
        var bl: usize = self.cfg.byte_layers;
        while (bl > 0) {
            bl -= 1;
            self.byte_layers[bl].backward(
                cublas, s, self.byte_inputs[bl], dh_byte_inout, null,
                self.byte_caches[bl], self.byte_sc, B, L, self.cfg.d_byte, self.byte_ff,
                self.cfg.byte_heads, self.cfg.byte_heads, self.cfg.use_bf16,
            );
        }
        cuda.jepa_embedding_bwd(s, byte_ids, dh_byte_inout, self.demb_table, @intCast(B * L), @intCast(self.cfg.d_byte));
    }

    /// D16 world-building half: layers [0, enc_layers) over the chunk sequence; s_out = enc_norm(x_enc) is s(t).
    /// x_enc = online_inputs[enc_layers] stays live for the backward and as the predictor's source.
    pub fn forwardEncoderOnline(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, valid_mask: ?[*]const u8, s_out: [*]f32, s_inv: [*]f32, B: usize, K: usize, save_ckpts: bool) void {
        for (0..self.cfg.enc_layers) |l| {
            self.layers[l].forward(
                cublas, s, self.online_inputs[l], self.online_inputs[l + 1],
                valid_mask, self.online_caches[l], self.wk, B, K, self.cfg.d_model, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16, save_ckpts,
            );
            if (diag_hook) |h| h('o', l + 1, self.online_inputs[l + 1]);
        }
        cuda.jepa_rmsnorm_fwd(s, self.online_inputs[self.cfg.enc_layers], self.enc_norm.w, s_out, s_inv, @intCast(B * K), @intCast(self.cfg.d_model), 1e-6);
    }

    /// D16 predictor: layers [enc_layers, num_layers) over R rows of Lp slots. Row r is
    ///   [s_1 .. s_k, q(n_{r,0}) .. q(n_{r,T-1}), 0 ..],  s_j = x_src row (b_r, j) (the world states s_out =
    ///   enc_norm(x_enc), D16), k the context slot (chunk ending at t),
    ///   q(n) = q_emb + horizon_amp * sinusoid(log n).
    /// With T > 1 the query slots branch off the prefix (jepa_set_query_start): each query sees x_1 .. x_k and
    /// itself, never another query, and sits at position k + 1, so every query gives exactly what a row holding it
    /// alone would. No x sees any q. y_hat of pair p = r*T + m is final_norm(output at slot k + 1 + m).
    /// ctx_row / pair_valid / n: one entry per pair (ctx_row[r*T] gives b_r * K + k; K is the x_enc row stride).
    /// R * Lp <= B * K. train = true: online caches kept for backwardPredictor. train = false: forward only on the
    /// shared EMA scratch cache (online caches untouched), so it can run between the training forward and backward.
    pub fn predictorForward(
        self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_src: [*]const f32, ctx_row: [*]const i32, pair_valid: [*]const u8, n: [*]const f32, src_valid: [*]const u8,
        z_tau: ?[*]const f32, tau: ?[*]const f32,
        R: usize, K: usize, Lp: usize, T: usize, train: bool, h_out: [*]f32, inv_rms: [*]f32, q_row: [*]i32, q_valid: [*]u8, y_hat: [*]f32,
    ) void {
        const D = self.cfg.d_model;
        const enc = self.cfg.enc_layers;
        const x0: [*]f32 = if (train) self.pred_in else self.tgt_ping[0];
        const pv: [*]u8 = if (train) self.pred_valid else self.pred_valid_fo;
        const qs: [*]i32 = if (train) self.pred_qs else self.pred_qs_fo;
        cuda.jepa_pred_build(s, x_src, src_valid, ctx_row, pair_valid, n, self.q_emb.w, self.cfg.horizon_amp, z_tau, tau, x0, pv, q_row, q_valid, qs, @intCast(R), @intCast(K), @intCast(Lp), @intCast(T), @intCast(D));
        self.setQueryBranch(if (T > 1) qs else null);
        defer self.setQueryBranch(null);
        var x_in: [*]f32 = x0;
        for (enc..self.cfg.num_layers) |l| {
            const i = l - enc;
            const x_out: [*]f32 = if (train) self.online_inputs[l + 1] else self.tgt_ping[(i + 1) & 1];
            const cache = if (train) self.online_caches[l] else self.tgt_fwd_cache;
            self.layers[l].forward(
                cublas, s, x_in, x_out, pv, cache, self.wk, R, Lp, D, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16, train,
            );
            x_in = x_out;
        }
        cuda.jepa_rmsnorm_fwd(s, x_in, self.final_norm.w, h_out, inv_rms, @intCast(R * Lp), @intCast(D), 1e-6);
        cuda.jepa_gather_rows(s, h_out, q_row, q_valid, y_hat, @intCast(R * T), @intCast(D));
    }

    fn setQueryBranch(self: JepaFullModel, qs: ?[*]const i32) void {
        _ = self;
        cuda.jepa_set_query_start(qs);
        query_branch_active = qs != null;
    }

    /// Backward of the training predictorForward (same R, Lp, T). dh: (R*Lp, D) gradient wrt its h_out (nonzero only
    /// at query rows), overwritten. Adds the prefix slots' gradient into dx_enc (rows of x_src = s_out, stride K)
    /// and the query slots' into q_emb.
    pub fn backwardPredictor(
        self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream,
        dh: [*]f32, inv_rms: [*]const f32, ctx_row: [*]const i32, pair_valid: [*]const u8, R: usize, K: usize, Lp: usize, T: usize, dx_enc: [*]f32,
    ) void {
        const D = self.cfg.d_model;
        const enc = self.cfg.enc_layers;
        const rows = R * Lp;
        cuda.jepa_rmsnorm_bwd(s, dh, self.online_inputs[self.cfg.num_layers], self.final_norm.w, inv_rms, self.wk.d_sub, self.final_norm.dw, @intCast(rows), @intCast(D));
        cuda.memcpyD2D(dh, self.wk.d_sub, rows * D * @sizeOf(f32), s);
        self.setQueryBranch(if (T > 1) self.pred_qs else null);
        defer self.setQueryBranch(null);
        var l: usize = self.cfg.num_layers;
        while (l > enc) {
            l -= 1;
            const x_in: [*]const f32 = if (l == enc) self.pred_in else self.online_inputs[l];
            self.layers[l].backward(
                cublas, s, x_in, dh, self.pred_valid, self.online_caches[l], self.wk,
                R, Lp, D, self.cfg.ffn_hidden, self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16,
            );
        }
        cuda.jepa_pred_build_bwd(s, dh, ctx_row, pair_valid, dx_enc, self.q_emb.dw, @intCast(R), @intCast(K), @intCast(Lp), @intCast(T), @intCast(D));
    }

    /// EMA target backbone: when cfg.ema_target_layers > 1 (data2vec / DESIGN T2), averages the parameter-free
    /// LayerNormed outputs of the top K encoder layers (suppresses single-chunk last-layer recency noise).
    pub fn forwardBackboneEma(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, valid_mask: ?[*]const u8, h_out: [*]f32, inv_rms_final: [*]f32, B: usize, K: usize) void {
        if (diag_hook) |h| h('e', 0, self.tgt_ping[0]);
        const k_tgt = @max(@as(usize, 1), @min(self.cfg.ema_target_layers, self.cfg.enc_layers));
        const rows = B * K;
        const D = self.cfg.d_model;
        if (k_tgt > 1) {
            cuda.memsetZero(h_out, rows * D * @sizeOf(f32), s);
        }
        const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(k_tgt));
        for (0..self.cfg.enc_layers) |l| {
            const x_in = self.tgt_ping[l & 1];
            const x_out = self.tgt_ping[(l + 1) & 1];
            self.ema_layers[l].forward(
                cublas, s, x_in, x_out,
                valid_mask, self.tgt_fwd_cache, self.wk, B, K, D, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16, false,
            );
            if (diag_hook) |h| h('e', l + 1, x_out);
            if (k_tgt > 1 and l >= self.cfg.enc_layers - k_tgt) {
                cuda.jepa_ln_rows_fwd(s, x_out, self.wk.norm_tmp, inv_rms_final, @intCast(rows), @intCast(D));
                cuda.jepa_axpy_f32(s, h_out, self.wk.norm_tmp, inv_k, @intCast(rows * D));
            }
        }
        if (k_tgt <= 1) {
            const final_in = self.tgt_ping[self.cfg.enc_layers & 1];
            cuda.jepa_rmsnorm_fwd(s, final_in, self.ema_enc_norm.w, h_out, inv_rms_final, @intCast(rows), @intCast(D), 1e-6);
        }
    }

    /// Gain-free normalized world state x_hat = x_enc * inv_rms (enc_norm without its weight), for VICReg.
    pub fn finalXhat(self: JepaFullModel, s: cuda.Stream, ones: [*]const f32, xhat: [*]f32, inv_rms_tmp: [*]f32, B: usize, K: usize) void {
        cuda.jepa_rmsnorm_fwd(s, self.online_inputs[self.cfg.enc_layers], ones, xhat, inv_rms_tmp, @intCast(B * K), @intCast(self.cfg.d_model), 1e-6);
    }

    /// Backward of the world-building half. dh_inout: gradient wrt x_enc (from the predictor's prefix slots), in
    /// place. Two more gradients join at x_enc: ds_out wrt s_out (through enc_norm, optional) and xhat_grad wrt the
    /// gain-free x_hat (VICReg, unit-weight norm Jacobian; never reaches enc_norm.w). xhat_grad_tmp is scratch.
    pub fn backwardEncoderOnline(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, valid_mask: ?[*]const u8, dh_inout: [*]f32, s_inv: [*]const f32, B: usize, K: usize, ds_out: ?[*]const f32, xhat_grad: ?[*]const f32, ones: [*]const f32, dummy_dw: [*]f32, xhat_grad_tmp: [*]f32) void {
        const rows = B * K;
        const D = self.cfg.d_model;
        const enc = self.cfg.enc_layers;
        const x = self.online_inputs[enc];
        if (ds_out) |dg| {
            cuda.jepa_rmsnorm_bwd(s, dg, x, self.enc_norm.w, s_inv, xhat_grad_tmp, self.enc_norm.dw, @intCast(rows), @intCast(D));
            cuda.jepa_add_inplace(s, dh_inout, xhat_grad_tmp, @intCast(rows * D));
        }
        if (xhat_grad) |dg| {
            cuda.jepa_rmsnorm_bwd(s, dg, x, ones, s_inv, xhat_grad_tmp, dummy_dw, @intCast(rows), @intCast(D));
            cuda.jepa_add_inplace(s, dh_inout, xhat_grad_tmp, @intCast(rows * D));
        }
        var l: usize = enc;
        while (l > 0) {
            l -= 1;
            self.layers[l].backward(
                cublas, s, self.online_inputs[l], dh_inout, valid_mask, self.online_caches[l], self.wk,
                B, K, D, self.cfg.ffn_hidden, self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16,
            );
        }
    }

    pub fn clipAndStepAll(
        self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream,
        d_norm_sq: [*]f32, d_nonfinite: [*]i32, d_scratch: [*]f32,
        lr_muon: f32, lr_adamw: f32, mom: f32, step1: usize, ema_decay: f32, pred_lr_mult: f32,
    ) bool {
        const wf: c_int = @intCast(self.weightFloats());
        const g_ptr: [*]f32 = @ptrCast(@alignCast(self.g_arena.base));
        cuda.memsetZero(d_norm_sq, @sizeOf(f32), s);
        cuda.memsetZero(d_nonfinite, @sizeOf(i32), s);
        cuda.jepa_grad_norm_sq_accum(s, g_ptr, d_norm_sq, d_nonfinite, wf);

        // Hard NaN/Inf guard: NEVER apply nonfinite gradients to master weights!
        var h_nf: i32 = 0;
        var h_gn2: f32 = 0.0;
        cuda.memcpyD2H(&h_nf, d_nonfinite, @sizeOf(i32), s);
        cuda.memcpyD2H(&h_gn2, d_norm_sq, @sizeOf(f32), s);
        cuda.sync(s);
        if (h_nf != 0 or !std.math.isFinite(h_gn2)) {
            std.debug.print("[GUARD] JEPA step {d} skipped nonfinite grad (nf={d}, gn2={d}) — weights protected!\n", .{ step1, h_nf, h_gn2 });
            return false;
        }

        cuda.jepa_grad_clip_scale(s, g_ptr, d_norm_sq, wf, self.cfg.max_grad_norm);

        cuda.jepa_adamw_step(s, self.emb_table, self.demb_table, self.m_emb, self.v_emb, @intCast(self.cfg.vocab_size * self.cfg.d_byte), lr_adamw * 5.0, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
        for (self.byte_layers) |ly| {
            ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16, self.cfg.byte_heads, self.cfg.d_byte);
        }
        self.router_q.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16);
        self.router_k.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16);
        self.chunk_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16);

        // D16: the predictor (layers >= enc_layers, final_norm, q_emb) trains at pred_lr_mult x the base LR.
        for (self.layers, 0..) |ly, l| {
            const m: f32 = if (l >= self.cfg.enc_layers) pred_lr_mult else 1.0;
            ly.stepOptim(cublas, s, d_scratch, lr_muon * m, lr_adamw * m, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16, self.cfg.num_heads, self.cfg.d_model);
        }

        // Keep final_norm at base AdamW LR (1.0x) so pred_lr_mult never shrinks ||y_hat|| and blows up dpred!
        self.final_norm.stepAdamW(s, lr_adamw, step1);
        self.q_emb.stepAdamW(s, lr_adamw * pred_lr_mult * 2.0, step1);
        self.enc_norm.stepAdamW(s, lr_adamw, step1);


        if (self.cfg.use_bf16) self.syncAllBf16(s);
        self.updateEma(s, ema_decay);
        return true;
    }
};
