const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");

/// Full Multi-Layer Activation-Checkpointed Pure Zig + CUDA Autograd Engine (RTX 3090 sm_86):
///   - H-Net Byte Front-End: 2x Causal Gated DeltaNet (d_byte=256, H=8) + Dynamic Cosine Router
///   - Unified 3:1 Backbone: 16L (4 x [3x Gated DeltaNet + 1x Flash-QSA] + Dense SwiGLU)
///   - Zero-Overlap Multi-Block Siamese InfoNCE + VICReg + STE Router Ratio Loss
///   - Full BF16 Tensor Core FWD & BWD GEMMs (142 TFLOPS) with ONCE-per-step BF16 weight sync!

pub const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    w: [*]f32,
    dw: [*]f32,
    mom: [*]f32,
    w_bf16: [*]u16,

    pub fn init(w_a: *cuda.DeviceArena, g_a: *cuda.DeviceArena, o_a: *cuda.DeviceArena, b_a: *cuda.DeviceArena, in_dim: usize, out_dim: usize) Linear {
        const n = in_dim * out_dim;
        return .{
            .in_dim = in_dim,
            .out_dim = out_dim,
            .w = w_a.alloc(f32, n),
            .dw = g_a.alloc(f32, n),
            .mom = o_a.alloc(f32, n),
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

    /// BF16 Tensor Core Backward (142 TFLOPS): dw += scale * x^T @ dy; dx = scale * dy @ W^T
    pub fn bwdScaled(
        self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream,
        x: [*]const f32, dy: [*]const f32, dx: ?[*]f32,
        x_bf16: [*]u16, dy_bf16: [*]u16, rows: usize, scale: f32, use_bf16: bool,
    ) void {
        if (use_bf16) {
            cuda.jepa_cast_f32_to_bf16(s, x, x_bf16, @intCast(rows * self.in_dim));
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
                    scale, dy_bf16, self.w_bf16, 0.0, dx_ptr,
                );
            }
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

    pub fn stepMuon(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32, lr: f32, mom_beta: f32, wd: f32, use_bf16: bool) void {
        if (use_bf16) {
            cuda.jepa_muon_step_bf16(cublas, s, self.w, self.dw, self.mom, scratch, @intCast(self.in_dim), @intCast(self.out_dim), lr, mom_beta, wd);
        } else {
            cuda.jepa_muon_step(cublas, s, self.w, self.dw, self.mom, scratch, @intCast(self.in_dim), @intCast(self.out_dim), lr, mom_beta, wd);
        }
    }
};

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

    pub fn stepMuon(self: SwiGLUBlock, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32, lr: f32, mom: f32, wd: f32, bf16: bool) void {
        self.w_gate.stepMuon(cublas, s, scratch, lr, mom, wd, bf16);
        self.w_up.stepMuon(cublas, s, scratch, lr, mom, wd, bf16);
        self.w_down.stepMuon(cublas, s, scratch, lr, mom, wd, bf16);
    }
};

pub const LayerWorkBuf = struct {
    x_norm1: [*]f32,
    inv_rms1: [*]f32,
    x_mid: [*]f32,
    x_norm2: [*]f32,
    inv_rms2: [*]f32,
    x_bf16: [*]u16,
    dy_bf16: [*]u16,

    qkv_raw: [*]f32,
    qkv_conv: [*]f32,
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
    o_gated: [*]f32,
    sub_out: [*]f32,
    ckpts: [*]f32,
    lse: [*]f32,

    ff_gate: [*]f32,
    ff_up: [*]f32,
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

    pub fn init(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize) LayerWorkBuf {
        const rd = max_rows * d_model;
        const r3d = max_rows * 3 * d_model;
        const rff = max_rows * d_ff;
        const bh_l = max_rows * num_heads;
        const bf_sz = @max(rff, r3d);
        return .{
            .x_norm1 = a.alloc(f32, rd),
            .inv_rms1 = a.alloc(f32, max_rows),
            .x_mid = a.alloc(f32, rd),
            .x_norm2 = a.alloc(f32, rd),
            .inv_rms2 = a.alloc(f32, max_rows),
            .x_bf16 = a.alloc(u16, bf_sz),
            .dy_bf16 = a.alloc(u16, bf_sz),
            .qkv_raw = a.alloc(f32, r3d),
            .qkv_conv = a.alloc(f32, r3d),
            .q_raw = a.alloc(f32, rd),
            .k_raw = a.alloc(f32, rd),
            .q_norm = a.alloc(f32, rd),
            .k_norm = a.alloc(f32, rd),
            .v_bhl = a.alloc(f32, rd),
            .z_blh = a.alloc(f32, rd),
            .a_blh = a.alloc(f32, bh_l),
            .b_blh = a.alloc(f32, bh_l),
            .g_bhl = a.alloc(f32, bh_l),
            .beta_bhl = a.alloc(f32, bh_l),
            .o_bhl = a.alloc(f32, rd),
            .o_gated = a.alloc(f32, rd),
            .sub_out = a.alloc(f32, rd),
            .ckpts = a.alloc(f32, max_ck_slots * num_heads * 32 * 32),
            .lse = a.alloc(f32, bh_l),
            .ff_gate = a.alloc(f32, rff),
            .ff_up = a.alloc(f32, rff),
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

pub const HybridLayer = struct {
    is_qsa: bool,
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
                .conv_w = w_a.alloc(f32, c3 * 4), .dconv_w = g_a.alloc(f32, c3 * 4), .m_cw = o_a.alloc(f32, c3 * 4), .v_cw = o_a.alloc(f32, c3 * 4),
                .conv_b = w_a.alloc(f32, c3), .dconv_b = g_a.alloc(f32, c3), .m_cb = o_a.alloc(f32, c3), .v_cb = o_a.alloc(f32, c3),
            };
        }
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
        x_in: [*]const f32, x_out: [*]f32, valid_mask: ?[*]const u8, wk: LayerWorkBuf,
        B: usize, L: usize, D: usize, d_ff: usize, H: usize, H_kv: usize, use_bf16: bool, save_ckpts: bool,
    ) void {
        const rows = B * L;
        cuda.jepa_rmsnorm_fwd(s, x_in, self.norm1.w, wk.x_norm1, wk.inv_rms1, @intCast(rows), @intCast(D), 1e-6);

        if (!self.is_qsa) {
            self.q_or_qkv.fwd(cublas, s, wk.x_norm1, wk.qkv_raw, wk.x_bf16, rows, use_bf16);
            self.k_or_z.fwd(cublas, s, wk.x_norm1, wk.z_blh, wk.x_bf16, rows, use_bf16);
            self.a_proj.?.fwd(cublas, s, wk.x_norm1, wk.a_blh, wk.x_bf16, rows, use_bf16);
            self.b_proj.?.fwd(cublas, s, wk.x_norm1, wk.b_blh, wk.x_bf16, rows, use_bf16);

            cuda.jepa_causal_conv1d_silu_fwd(s, wk.qkv_raw, self.conv_w.?, self.conv_b.?, wk.qkv_conv, @intCast(B), @intCast(L), @intCast(3 * D));
            cuda.jepa_qkv_split_bhl(s, wk.qkv_conv, wk.q_raw, wk.k_raw, wk.v_bhl, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_l2norm_hd32_fwd(s, wk.q_raw, wk.q_norm, @intCast(B * H * L), 1e-6);
            cuda.jepa_l2norm_hd32_fwd(s, wk.k_raw, wk.k_norm, @intCast(B * H * L), 1e-6);
            cuda.jepa_deltanet_gate_fwd(s, wk.a_blh, wk.b_blh, self.A_log.?, self.dt_bias.?, wk.g_bhl, wk.beta_bhl, @intCast(B), @intCast(L), @intCast(H));

            cuda.jepa_deltanet_sram_fwd(
                s, wk.q_norm, wk.k_norm, wk.v_bhl, wk.g_bhl, wk.beta_bhl, valid_mask,
                wk.o_bhl, null, if (save_ckpts) wk.ckpts else null, @intCast(B), @intCast(H), @intCast(L),
            );
            cuda.jepa_head_rmsnorm_silu_fwd(s, wk.o_bhl, wk.z_blh, self.head_nw.?.w, wk.o_gated, @intCast(B), @intCast(L), @intCast(H), 1e-6);
            self.o_proj.fwd(cublas, s, wk.o_gated, wk.sub_out, wk.x_bf16, rows, use_bf16);
        } else {
            self.q_or_qkv.fwd(cublas, s, wk.x_norm1, wk.z_blh, wk.x_bf16, rows, use_bf16);
            self.k_or_z.fwd(cublas, s, wk.x_norm1, wk.qkv_raw, wk.x_bf16, rows, use_bf16);
            self.v_proj.?.fwd(cublas, s, wk.x_norm1, wk.qkv_conv, wk.x_bf16, rows, use_bf16);

            cuda.jepa_transpose_blhd_to_bhld(s, wk.z_blh, wk.q_raw, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_transpose_blhd_to_bhld(s, wk.qkv_raw, wk.k_raw, @intCast(B), @intCast(L), @intCast(H_kv));
            cuda.jepa_transpose_blhd_to_bhld(s, wk.qkv_conv, wk.v_bhl, @intCast(B), @intCast(L), @intCast(H_kv));

            cuda.jepa_l2norm_hd32_fwd(s, wk.q_raw, wk.q_norm, @intCast(B * H * L), 1e-6);
            cuda.jepa_l2norm_hd32_fwd(s, wk.k_raw, wk.k_norm, @intCast(B * H_kv * L), 1e-6);
            cuda.jepa_rope_fwd(s, wk.q_norm, wk.k_norm, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), 32, 10000.0);

            cuda.jepa_qsa_gqa_fwd(s, wk.q_norm, wk.k_norm, wk.v_bhl, valid_mask, wk.o_bhl, wk.lse, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L));
            cuda.jepa_transpose_bhld_to_blhd(s, wk.o_bhl, wk.o_gated, @intCast(B), @intCast(L), @intCast(H));
            self.o_proj.fwd(cublas, s, wk.o_gated, wk.sub_out, wk.x_bf16, rows, use_bf16);
        }

        cuda.memcpyD2D(wk.x_mid, x_in, rows * D * @sizeOf(f32), s);
        cuda.jepa_residual_rmsnorm_fwd(s, wk.x_mid, wk.sub_out, self.norm2.w, wk.x_norm2, wk.inv_rms2, @intCast(rows), @intCast(D), 1e-6);

        self.ffn.w_gate.fwd(cublas, s, wk.x_norm2, wk.ff_gate, wk.x_bf16, rows, use_bf16);
        self.ffn.w_up.fwd(cublas, s, wk.x_norm2, wk.ff_up, wk.x_bf16, rows, use_bf16);
        cuda.jepa_swiglu_fwd(s, wk.ff_gate, wk.ff_up, wk.ff_act, @intCast(rows * d_ff));
        self.ffn.w_down.fwd(cublas, s, wk.ff_act, wk.sub_out, wk.x_bf16, rows, use_bf16);

        cuda.memcpyD2D(x_out, wk.x_mid, rows * D * @sizeOf(f32), s);
        cuda.jepa_add_inplace(s, x_out, wk.sub_out, @intCast(rows * D));
    }

    pub fn backward(
        self: HybridLayer, cublas: cuda.CublasHandle, s: cuda.Stream,
        x_in: [*]const f32, dx_inout: [*]f32, valid_mask: ?[*]const u8, wk: LayerWorkBuf,
        B: usize, L: usize, D: usize, d_ff: usize, H: usize, H_kv: usize, use_bf16: bool,
    ) void {
        const rows = B * L;
        self.forward(cublas, s, x_in, wk.d_sub, valid_mask, wk, B, L, D, d_ff, H, H_kv, use_bf16, true);

        self.ffn.w_down.bwd(cublas, s, wk.ff_act, dx_inout, wk.d_act, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
        cuda.jepa_swiglu_bwd(s, wk.d_act, wk.ff_gate, wk.ff_up, wk.d_gate, wk.d_up, @intCast(rows * d_ff));
        self.ffn.w_gate.bwd(cublas, s, wk.x_norm2, wk.d_gate, wk.d_norm, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
        self.ffn.w_up.bwd(cublas, s, wk.x_norm2, wk.d_up, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
        cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
        cuda.jepa_rmsnorm_bwd(s, wk.d_norm, wk.x_mid, self.norm2.w, wk.inv_rms2, wk.d_sub, self.norm2.dw, @intCast(rows), @intCast(D));
        cuda.jepa_add_inplace(s, dx_inout, wk.d_sub, @intCast(rows * D));

        self.o_proj.bwd(cublas, s, wk.o_gated, dx_inout, wk.d_o_gated, wk.x_bf16, wk.dy_bf16, rows, use_bf16);

        if (!self.is_qsa) {
            cuda.jepa_head_rmsnorm_silu_bwd(s, wk.d_o_gated, wk.o_bhl, wk.z_blh, self.head_nw.?.w, wk.d_o_bhl, wk.d_z_blh, self.head_nw.?.dw, @intCast(B), @intCast(L), @intCast(H), 1e-6);
            cuda.jepa_deltanet_sram_bwd(
                s, wk.d_o_bhl, wk.q_norm, wk.k_norm, wk.v_bhl, wk.g_bhl, wk.beta_bhl, valid_mask, wk.ckpts,
                wk.d_q_norm, wk.d_k_norm, wk.d_v_bhl, wk.d_g_bhl, wk.d_beta_bhl, @intCast(B), @intCast(H), @intCast(L),
            );
            cuda.jepa_deltanet_gate_bwd(
                s, wk.d_g_bhl, wk.d_beta_bhl, wk.a_blh, wk.b_blh, self.A_log.?, self.dt_bias.?,
                wk.d_a_blh, wk.d_b_blh, self.dA_log.?, self.ddt_bias.?, @intCast(B), @intCast(L), @intCast(H),
            );
            cuda.jepa_l2norm_hd32_bwd(s, wk.d_q_norm, wk.q_raw, wk.d_q_raw, @intCast(B * H * L), 1e-6);
            cuda.jepa_l2norm_hd32_bwd(s, wk.d_k_norm, wk.k_raw, wk.d_k_raw, @intCast(B * H * L), 1e-6);
            cuda.jepa_qkv_merge_bhl(s, wk.d_q_raw, wk.d_k_raw, wk.d_v_bhl, wk.d_qkv_conv, @intCast(B), @intCast(L), @intCast(H));

            cuda.memsetZero(wk.d_qkv_raw, rows * 3 * D * @sizeOf(f32), s);
            cuda.jepa_causal_conv1d_silu_bwd(s, wk.d_qkv_conv, wk.qkv_raw, self.conv_w.?, self.conv_b.?, wk.d_qkv_raw, self.dconv_w.?, self.dconv_b.?, @intCast(B), @intCast(L), @intCast(3 * D));

            self.q_or_qkv.bwd(cublas, s, wk.x_norm1, wk.d_qkv_raw, wk.d_norm, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            self.k_or_z.bwd(cublas, s, wk.x_norm1, wk.d_z_blh, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.a_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_a_blh, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.b_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_b_blh, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
        } else {
            cuda.jepa_transpose_blhd_to_bhld(s, wk.d_o_gated, wk.d_o_bhl, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_qsa_gqa_bwd(
                s, wk.d_o_bhl, wk.o_bhl, wk.lse, wk.q_norm, wk.k_norm, wk.v_bhl, valid_mask,
                wk.d_q_norm, wk.d_k_norm, wk.d_v_bhl, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L),
            );
            cuda.jepa_rope_bwd(s, wk.d_q_norm, wk.d_k_norm, @intCast(B), @intCast(H), @intCast(H_kv), @intCast(L), 32, 10000.0);
            cuda.jepa_l2norm_hd32_bwd(s, wk.d_q_norm, wk.q_raw, wk.d_q_raw, @intCast(B * H * L), 1e-6);
            cuda.jepa_l2norm_hd32_bwd(s, wk.d_k_norm, wk.k_raw, wk.d_k_raw, @intCast(B * H_kv * L), 1e-6);

            cuda.jepa_transpose_bhld_to_blhd(s, wk.d_q_raw, wk.d_z_blh, @intCast(B), @intCast(L), @intCast(H));
            cuda.jepa_transpose_bhld_to_blhd(s, wk.d_k_raw, wk.d_qkv_raw, @intCast(B), @intCast(L), @intCast(H_kv));
            cuda.jepa_transpose_bhld_to_blhd(s, wk.d_v_bhl, wk.d_qkv_conv, @intCast(B), @intCast(L), @intCast(H_kv));

            self.q_or_qkv.bwd(cublas, s, wk.x_norm1, wk.d_z_blh, wk.d_norm, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            self.k_or_z.bwd(cublas, s, wk.x_norm1, wk.d_qkv_raw, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.v_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_qkv_conv, wk.d_sub, wk.x_bf16, wk.dy_bf16, rows, use_bf16);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
        }

        cuda.jepa_rmsnorm_bwd(s, wk.d_norm, x_in, self.norm1.w, wk.inv_rms1, wk.d_sub, self.norm1.dw, @intCast(rows), @intCast(D));
        cuda.jepa_add_inplace(s, dx_inout, wk.d_sub, @intCast(rows * D));
    }

    pub fn stepOptim(
        self: HybridLayer, cublas: cuda.CublasHandle, s: cuda.Stream, scratch: [*]f32,
        lr_muon: f32, lr_adamw: f32, mom: f32, wd: f32, step1: usize, bf16: bool, num_heads: usize, d_model: usize,
    ) void {
        self.norm1.stepAdamW(s, lr_adamw, step1);
        self.norm2.stepAdamW(s, lr_adamw, step1);
        self.ffn.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        self.q_or_qkv.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        self.k_or_z.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        self.o_proj.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        if (self.v_proj) |vp| vp.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        if (self.a_proj) |ap| ap.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
        if (self.b_proj) |bp| bp.stepMuon(cublas, s, scratch, lr_muon, mom, wd, bf16);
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
    // Sum of 3 uniforms (Irwin-Hall, zero mean, var=1/4 -> std=0.5) * 2 * std_dev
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
    act_arena: cuda.DeviceArena,

    emb_table: [*]f32,
    demb_table: [*]f32,
    m_emb: [*]f32,
    v_emb: [*]f32,

    // H-Net 2-Layer Byte Front-End (Causal Gated DeltaNet contextualizes raw UTF-8 bytes BEFORE chunking!)
    byte_layers: []HybridLayer,
    byte_inputs: [][*]f32,
    byte_wk: LayerWorkBuf,
    byte_ff: usize,

    router_q: Linear,
    router_k: Linear,
    chunk_proj: Linear,
    layers: []HybridLayer,
    final_norm: RmsNormParam,
    horizon_gate: Linear,
    horizon_up: Linear,
    horizon_down: Linear,

    layer_inputs: [][*]f32,
    wk: LayerWorkBuf,

    pub fn init(allocator: std.mem.Allocator, cfg: cfg_mod.ModelConfig, stream: cuda.Stream) !JepaFullModel {
        const est_params = cfg.paramCountJepa() + 12 * 1024 * 1024;
        var w_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var g_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var o_a = cuda.DeviceArena.init((est_params * 3 / 2) * @sizeOf(f32));
        var b_a = cuda.DeviceArena.init(est_params * @sizeOf(u16));

        const B = cfg.batch_size;
        const L = cfg.seq_len;
        const K_cap = cfg.kCap();
        const max_b_tgt = B * (cfg.num_blocks - 1);
        const k_tgt = @max(32, cfg.blockLen() / 2);
        const max_rows = @max(B * K_cap, max_b_tgt * k_tgt);
        const max_ck_slots = @max(B * ((K_cap + 7) / 8), max_b_tgt * ((k_tgt + 7) / 8));

        const byte_ff = cfg.d_byte * 3;
        const max_byte_rows = @max(B * L, max_b_tgt * cfg.blockLen());
        const max_byte_ck = @max(B * ((L + 7) / 8), max_b_tgt * ((cfg.blockLen() + 7) / 8));

        var act_a = cuda.DeviceArena.init(5 * 1024 * 1024 * 1024);

        const emb_n = cfg.vocab_size * cfg.d_byte;
        const emb_table = w_a.alloc(f32, emb_n);
        const demb_table = g_a.alloc(f32, emb_n);
        const m_emb = o_a.alloc(f32, emb_n);
        const v_emb = o_a.alloc(f32, emb_n);

        const byte_layers = try allocator.alloc(HybridLayer, cfg.byte_layers);
        for (0..cfg.byte_layers) |bl| {
            byte_layers[bl] = HybridLayer.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, byte_ff, cfg.byte_heads, cfg.byte_heads, false);
        }

        const router_q = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_byte);
        const router_k = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_byte);
        const chunk_proj = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_byte, cfg.d_model);

        const layers = try allocator.alloc(HybridLayer, cfg.num_layers);
        for (0..cfg.num_layers) |l| {
            const is_qsa = ((l + 1) % 4 == 0);
            layers[l] = HybridLayer.init(
                &w_a, &g_a, &o_a, &b_a,
                cfg.d_model, cfg.ffn_hidden, cfg.num_heads, cfg.qsa_kv_heads, is_qsa,
            );
        }

        const final_norm = RmsNormParam.init(&w_a, &g_a, &o_a, cfg.d_model);
        const horizon_gate = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_model, cfg.ffn_hidden);
        const horizon_up = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.d_model, cfg.ffn_hidden);
        const horizon_down = Linear.init(&w_a, &g_a, &o_a, &b_a, cfg.ffn_hidden, cfg.d_model);

        const byte_inputs = try allocator.alloc([*]f32, cfg.byte_layers + 1);
        for (0..cfg.byte_layers + 1) |bl| byte_inputs[bl] = act_a.alloc(f32, max_byte_rows * cfg.d_byte);
        const byte_wk = LayerWorkBuf.init(&act_a, max_byte_rows, max_byte_ck, cfg.d_byte, byte_ff, cfg.byte_heads);

        const layer_inputs = try allocator.alloc([*]f32, cfg.num_layers + 1);
        for (0..cfg.num_layers + 1) |l| layer_inputs[l] = act_a.alloc(f32, max_rows * cfg.d_model);
        const wk = LayerWorkBuf.init(&act_a, max_rows, max_ck_slots, cfg.d_model, cfg.ffn_hidden, cfg.num_heads);

        // Proper scaled Transformer/DeltaNet init (prevents deep 16L variance blowup & locks initial router ~6 B/c!)
        const w_floats = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, w_floats);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(2026);
        const rand = prng.random();
        fillGaussianLike(h_init, 0.02, rand);
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);

        // Residual output projection scaling: 0.02 / sqrt(2 * num_layers)
        const resid_std: f32 = 0.02 / @sqrt(@as(f32, @floatFromInt(2 * cfg.num_layers)));
        const max_mat = @max(cfg.d_model * cfg.ffn_hidden, cfg.d_byte * cfg.d_byte);
        const h_tmp = try allocator.alloc(f32, max_mat);
        defer allocator.free(h_tmp);

        // Initialize router_k.w = router_q.w + tiny noise so initial adjacent cosine sim is high (~0.7 -> ~5-6 B/c right from step 1!)
        fillGaussianLike(h_tmp[0 .. cfg.d_byte * cfg.d_byte], 0.06, rand);
        cuda.memcpyH2D(router_q.w, h_tmp.ptr, cfg.d_byte * cfg.d_byte * @sizeOf(f32), stream);
        for (h_tmp[0 .. cfg.d_byte * cfg.d_byte]) |*v| v.* += (rand.float(f32) - 0.5) * 0.01;
        cuda.memcpyH2D(router_k.w, h_tmp.ptr, cfg.d_byte * cfg.d_byte * @sizeOf(f32), stream);

        // Horizon down small so initial predictor starts near identity ctx_i
        fillGaussianLike(h_tmp[0 .. cfg.ffn_hidden * cfg.d_model], resid_std, rand);
        cuda.memcpyH2D(horizon_down.w, h_tmp.ptr, cfg.ffn_hidden * cfg.d_model * @sizeOf(f32), stream);

        const ones = try allocator.alloc(f32, cfg.d_model);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        const dt_init = try allocator.alloc(f32, @max(cfg.num_heads, cfg.byte_heads));
        defer allocator.free(dt_init);
        for (dt_init) |*v| v.* = -3.0;

        cuda.memcpyH2D(final_norm.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
        for (byte_layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, cfg.d_byte * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, cfg.d_byte * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.A_log.?, ones.ptr, cfg.byte_heads * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.dt_bias.?, dt_init.ptr, cfg.byte_heads * @sizeOf(f32), stream);
        }
        for (layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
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
            .w_arena = w_a, .g_arena = g_a, .o_arena = o_a, .bf16_arena = b_a, .act_arena = act_a,
            .emb_table = emb_table, .demb_table = demb_table, .m_emb = m_emb, .v_emb = v_emb,
            .byte_layers = byte_layers, .byte_inputs = byte_inputs, .byte_wk = byte_wk, .byte_ff = byte_ff,
            .router_q = router_q, .router_k = router_k, .chunk_proj = chunk_proj,
            .layers = layers, .final_norm = final_norm,
            .horizon_gate = horizon_gate, .horizon_up = horizon_up, .horizon_down = horizon_down,
            .layer_inputs = layer_inputs, .wk = wk,
        };
        if (cfg.use_bf16) m.syncAllBf16(stream);
        cuda.sync(stream);
        return m;
    }

    pub fn deinit(self: *JepaFullModel, allocator: std.mem.Allocator) void {
        allocator.free(self.byte_layers);
        allocator.free(self.byte_inputs);
        allocator.free(self.layers);
        allocator.free(self.layer_inputs);
        self.act_arena.deinit();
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

    /// Cast all FP32 master weights -> BF16 shadow ONCE per optimizer step (cuts cast traffic 4x!)
    pub fn syncAllBf16(self: JepaFullModel, s: cuda.Stream) void {
        for (self.byte_layers) |ly| ly.syncBf16(s);
        self.router_q.syncBf16(s);
        self.router_k.syncBf16(s);
        self.chunk_proj.syncBf16(s);
        for (self.layers) |ly| ly.syncBf16(s);
        self.horizon_gate.syncBf16(s);
        self.horizon_up.syncBf16(s);
        self.horizon_down.syncBf16(s);
    }

    /// 2-Layer Causal Gated DeltaNet Byte Front-End: byte_ids (B, L) -> byte_inputs[byte_layers] (B, L, d_byte)
    pub fn forwardByteFrontEnd(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, byte_ids: [*]const u8, B: usize, L: usize) [*]f32 {
        cuda.jepa_embedding_fwd(s, byte_ids, self.emb_table, self.byte_inputs[0], @intCast(B * L), @intCast(self.cfg.d_byte));
        for (0..self.cfg.byte_layers) |bl| {
            self.byte_layers[bl].forward(
                cublas, s, self.byte_inputs[bl], self.byte_inputs[bl + 1], null,
                self.byte_wk, B, L, self.cfg.d_byte, self.byte_ff,
                self.cfg.byte_heads, self.cfg.byte_heads, self.cfg.use_bf16, false,
            );
        }
        return self.byte_inputs[self.cfg.byte_layers];
    }

    pub fn backwardByteFrontEnd(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, byte_ids: [*]const u8, dh_byte_inout: [*]f32, B: usize, L: usize) void {
        var bl: usize = self.cfg.byte_layers;
        while (bl > 0) {
            bl -= 1;
            self.byte_layers[bl].backward(
                cublas, s, self.byte_inputs[bl], dh_byte_inout, null,
                self.byte_wk, B, L, self.cfg.d_byte, self.byte_ff,
                self.cfg.byte_heads, self.cfg.byte_heads, self.cfg.use_bf16,
            );
        }
        cuda.jepa_embedding_bwd(s, byte_ids, dh_byte_inout, self.demb_table, @intCast(B * L), @intCast(self.cfg.d_byte));
    }

    pub fn forwardBackbone(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, valid_mask: ?[*]const u8, h_out: [*]f32, inv_rms_final: [*]f32, B: usize, K: usize) void {
        for (0..self.cfg.num_layers) |l| {
            self.layers[l].forward(
                cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1],
                valid_mask, self.wk, B, K, self.cfg.d_model, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16, false,
            );
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[self.cfg.num_layers], self.final_norm.w, h_out, inv_rms_final, @intCast(B * K), @intCast(self.cfg.d_model), 1e-6);
    }

    pub fn backwardBackbone(self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, valid_mask: ?[*]const u8, dh_inout: [*]f32, inv_rms_final: [*]const f32, B: usize, K: usize) void {
        cuda.jepa_rmsnorm_bwd(s, dh_inout, self.layer_inputs[self.cfg.num_layers], self.final_norm.w, inv_rms_final, self.wk.d_sub, self.final_norm.dw, @intCast(B * K), @intCast(self.cfg.d_model));
        cuda.memcpyD2D(dh_inout, self.wk.d_sub, B * K * self.cfg.d_model * @sizeOf(f32), s);

        var l: usize = self.cfg.num_layers;
        while (l > 0) {
            l -= 1;
            self.layers[l].backward(
                cublas, s, self.layer_inputs[l], dh_inout, valid_mask, self.wk,
                B, K, self.cfg.d_model, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16,
            );
        }
    }

    pub fn clipAndStepAll(
        self: JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream,
        d_norm_sq: [*]f32, d_nonfinite: [*]i32, d_scratch: [*]f32,
        lr_muon: f32, lr_adamw: f32, mom: f32, step1: usize,
    ) void {
        const wf: c_int = @intCast(self.weightFloats());
        const g_ptr: [*]f32 = @ptrCast(@alignCast(self.g_arena.base));
        cuda.memsetZero(d_norm_sq, @sizeOf(f32), s);
        cuda.memsetZero(d_nonfinite, @sizeOf(i32), s);
        cuda.jepa_grad_norm_sq_accum(s, g_ptr, d_norm_sq, d_nonfinite, wf);
        cuda.jepa_grad_clip_scale(s, g_ptr, d_norm_sq, wf, self.cfg.max_grad_norm);

        cuda.jepa_adamw_step(s, self.emb_table, self.demb_table, self.m_emb, self.v_emb, @intCast(self.cfg.vocab_size * self.cfg.d_byte), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
        for (self.byte_layers) |ly| {
            ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16, self.cfg.byte_heads, self.cfg.d_byte);
        }
        self.router_q.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);
        self.router_k.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);
        self.chunk_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);

        for (self.layers) |ly| {
            ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, self.cfg.weight_decay, step1, self.cfg.use_bf16, self.cfg.num_heads, self.cfg.d_model);
        }

        self.final_norm.stepAdamW(s, lr_adamw, step1);
        self.horizon_gate.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);
        self.horizon_up.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);
        self.horizon_down.stepMuon(cublas, s, d_scratch, lr_muon, mom, self.cfg.weight_decay, self.cfg.use_bf16);

        if (self.cfg.use_bf16) self.syncAllBf16(s);
    }
};
