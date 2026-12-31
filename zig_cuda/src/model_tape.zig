const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");

/// Full Multi-Layer Activation-Checkpointed Pure Zig + CUDA Autograd Engine:
///   - Phase 1: ~122M Byte-Text-JEPA (16 layers = 4 x [3x Gated DeltaNet + 1x Flash-QSA] + SwiGLU)
///   - Phase 2: ~70M Scaled NCM (4-Scale RVQ-VAE V=2048 + 10L Block-Causal Next-Scale Transformer)
///
/// Memory Architecture (fits 192M params + B=32..64 cleanly inside 24 GB RTX 3090!):
///   - ALL FP32 master weights live in one contiguous `w_arena`
///   - ALL FP32 gradients live in one contiguous `g_arena`
///   - ALL Muon/AdamW optimizer states live in one contiguous `o_arena`
///   - Activation checkpointing saves ONLY per-layer input `layer_in[l]`, reusing ONE `LayerWorkBuf`
///     across all 16 layers for both forward and recomputed backward -> ~5 GB VRAM total!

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

    pub fn fwd(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x: [*]const f32, y: [*]f32, x_bf16: [*]u16, rows: usize, use_bf16: bool) void {
        if (use_bf16) {
            cuda.jepa_cast_f32_to_bf16(s, self.w, self.w_bf16, @intCast(self.numel()));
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

    pub fn bwd(self: Linear, cublas: cuda.CublasHandle, s: cuda.Stream, x: [*]const f32, dy: [*]const f32, dx: ?[*]f32, rows: usize) void {
        _ = cuda.jepa_gemm_f32(
            cublas, s, 1, 0,
            @intCast(self.in_dim), @intCast(self.out_dim), @intCast(rows),
            1.0, x, dy, 1.0, self.dw,
        );
        if (dx) |dx_ptr| {
            _ = cuda.jepa_gemm_f32(
                cublas, s, 0, 1,
                @intCast(rows), @intCast(self.in_dim), @intCast(self.out_dim),
                1.0, dy, self.w, 0.0, dx_ptr,
            );
        }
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

/// Shared per-layer workspace reused across all 16 layers (massive VRAM savings!).
pub const LayerWorkBuf = struct {
    x_norm1: [*]f32,
    inv_rms1: [*]f32,
    x_mid: [*]f32,
    x_norm2: [*]f32,
    inv_rms2: [*]f32,
    x_bf16: [*]u16,

    // Mixer intermediates
    qkv_raw: [*]f32, // (B, L, 3D)
    qkv_conv: [*]f32, // (B, L, 3D)
    q_raw: [*]f32, // (B, H, L, 32)
    k_raw: [*]f32, // (B, H, L, 32)
    q_norm: [*]f32, // (B, H, L, 32)
    k_norm: [*]f32, // (B, H, L, 32)
    v_bhl: [*]f32, // (B, H, L, 32)
    z_blh: [*]f32, // (B, L, D)
    a_blh: [*]f32, // (B, L, H)
    b_blh: [*]f32, // (B, L, H)
    g_bhl: [*]f32, // (B, H, L)
    beta_bhl: [*]f32, // (B, H, L)
    o_bhl: [*]f32, // (B, H, L, 32)
    o_gated: [*]f32, // (B, L, D)
    sub_out: [*]f32, // (B, L, D)
    ckpts: [*]f32, // (B, H, ceil(L/8), 32, 32)
    lse: [*]f32, // (B, H, L)

    // FFN intermediates
    ff_gate: [*]f32, // (B, L, d_ff)
    ff_up: [*]f32, // (B, L, d_ff)
    ff_act: [*]f32, // (B, L, d_ff)

    // Backward temps
    d_sub: [*]f32, // (B, L, D)
    d_norm: [*]f32, // (B, L, D)
    d_gate: [*]f32, // (B, L, d_ff)
    d_up: [*]f32, // (B, L, d_ff)
    d_act: [*]f32, // (B, L, d_ff)
    d_o_gated: [*]f32, // (B, L, D)
    d_o_bhl: [*]f32, // (B, H, L, 32)
    d_z_blh: [*]f32, // (B, L, D)
    d_q_norm: [*]f32, // (B, H, L, 32)
    d_k_norm: [*]f32, // (B, H, L, 32)
    d_q_raw: [*]f32, // (B, H, L, 32)
    d_k_raw: [*]f32, // (B, H, L, 32)
    d_v_bhl: [*]f32, // (B, H, L, 32)
    d_g_bhl: [*]f32, // (B, H, L)
    d_beta_bhl: [*]f32, // (B, H, L)
    d_a_blh: [*]f32, // (B, L, H)
    d_b_blh: [*]f32, // (B, L, H)
    d_qkv_conv: [*]f32, // (B, L, 3D)
    d_qkv_raw: [*]f32, // (B, L, 3D)

    pub fn init(a: *cuda.DeviceArena, max_rows: usize, max_ck_slots: usize, d_model: usize, d_ff: usize, num_heads: usize) LayerWorkBuf {
        const rd = max_rows * d_model;
        const r3d = max_rows * 3 * d_model;
        const rff = max_rows * d_ff;
        const bh_l = max_rows * num_heads;
        return .{
            .x_norm1 = a.alloc(f32, rd),
            .inv_rms1 = a.alloc(f32, max_rows),
            .x_mid = a.alloc(f32, rd),
            .x_norm2 = a.alloc(f32, rd),
            .inv_rms2 = a.alloc(f32, max_rows),
            .x_bf16 = a.alloc(u16, @max(rff, r3d)),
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

    A_log: ?[*]f32,
    dA_log: ?[*]f32,
    m_A: ?[*]f32,
    v_A: ?[*]f32,
    dt_bias: ?[*]f32,
    ddt_bias: ?[*]f32,
    m_dt: ?[*]f32,
    v_dt: ?[*]f32,
    head_nw: ?RmsNormParam,
    conv_w: ?[*]f32,
    dconv_w: ?[*]f32,
    m_cw: ?[*]f32,
    v_cw: ?[*]f32,
    conv_b: ?[*]f32,
    dconv_b: ?[*]f32,
    m_cb: ?[*]f32,
    v_cb: ?[*]f32,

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

    /// Exact forward pass for one hybrid layer (DeltaNet OR Flash-QSA + SwiGLU).
    /// Populates `wk` so backward can run immediately with zero extra allocation!
    pub fn forward(
        self: HybridLayer,
        cublas: cuda.CublasHandle,
        s: cuda.Stream,
        x_in: [*]const f32,
        x_out: [*]f32,
        valid_mask: ?[*]const u8,
        wk: LayerWorkBuf,
        B: usize,
        L: usize,
        D: usize,
        d_ff: usize,
        H: usize,
        H_kv: usize,
        use_bf16: bool,
        save_ckpts: bool,
    ) void {
        const rows = B * L;
        cuda.jepa_rmsnorm_fwd(s, x_in, self.norm1.w, wk.x_norm1, wk.inv_rms1, @intCast(rows), @intCast(D), 1e-6);

        if (!self.is_qsa) {
            // Gated DeltaNet Mixer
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
            // QSA Causal GQA + QK-Norm + RoPE + Flash-Tiled SRAM Attention
            self.q_or_qkv.fwd(cublas, s, wk.x_norm1, wk.z_blh, wk.x_bf16, rows, use_bf16); // reuse z_blh as q_blh
            self.k_or_z.fwd(cublas, s, wk.x_norm1, wk.qkv_raw, wk.x_bf16, rows, use_bf16); // k_blh
            self.v_proj.?.fwd(cublas, s, wk.x_norm1, wk.qkv_conv, wk.x_bf16, rows, use_bf16); // v_blh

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

        // Residual 1: x_mid = x_in + sub_out -> norm2
        cuda.memcpyD2D(wk.x_mid, x_in, rows * D * @sizeOf(f32), s);
        cuda.jepa_residual_rmsnorm_fwd(s, wk.x_mid, wk.sub_out, self.norm2.w, wk.x_norm2, wk.inv_rms2, @intCast(rows), @intCast(D), 1e-6);

        // Dense SwiGLU FFN
        self.ffn.w_gate.fwd(cublas, s, wk.x_norm2, wk.ff_gate, wk.x_bf16, rows, use_bf16);
        self.ffn.w_up.fwd(cublas, s, wk.x_norm2, wk.ff_up, wk.x_bf16, rows, use_bf16);
        cuda.jepa_swiglu_fwd(s, wk.ff_gate, wk.ff_up, wk.ff_act, @intCast(rows * d_ff));
        self.ffn.w_down.fwd(cublas, s, wk.ff_act, wk.sub_out, wk.x_bf16, rows, use_bf16);

        // Residual 2: x_out = x_mid + ffn_out
        cuda.memcpyD2D(x_out, wk.x_mid, rows * D * @sizeOf(f32), s);
        cuda.jepa_add_inplace(s, x_out, wk.sub_out, @intCast(rows * D));
    }

    /// Exact backward pass (recomputes forward into `wk`, then propagates `dx` in-place!).
    pub fn backward(
        self: HybridLayer,
        cublas: cuda.CublasHandle,
        s: cuda.Stream,
        x_in: [*]const f32,
        dx_inout: [*]f32, // in: d(x_out), out: d(x_in)
        valid_mask: ?[*]const u8,
        wk: LayerWorkBuf,
        B: usize,
        L: usize,
        D: usize,
        d_ff: usize,
        H: usize,
        H_kv: usize,
        use_bf16: bool,
    ) void {
        const rows = B * L;
        // Recompute layer intermediates + DeltaNet/QSA checkpoints into shared `wk`
        self.forward(cublas, s, x_in, wk.d_sub, valid_mask, wk, B, L, D, d_ff, H, H_kv, use_bf16, true);

        // 1. SwiGLU FFN backward (dx_inout currently holds d_out = d_x_mid + d_ffn_out)
        self.ffn.w_down.bwd(cublas, s, wk.ff_act, dx_inout, wk.d_act, rows);
        cuda.jepa_swiglu_bwd(s, wk.d_act, wk.ff_gate, wk.ff_up, wk.d_gate, wk.d_up, @intCast(rows * d_ff));
        self.ffn.w_gate.bwd(cublas, s, wk.x_norm2, wk.d_gate, wk.d_norm, rows);
        self.ffn.w_up.bwd(cublas, s, wk.x_norm2, wk.d_up, wk.d_sub, rows);
        cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
        cuda.jepa_rmsnorm_bwd(s, wk.d_norm, wk.x_mid, self.norm2.w, wk.inv_rms2, wk.d_sub, self.norm2.dw, @intCast(rows), @intCast(D));
        // d_x_mid = d_out + d_norm2_in
        cuda.jepa_add_inplace(s, dx_inout, wk.d_sub, @intCast(rows * D));

        // 2. Sequence mixer backward
        self.o_proj.bwd(cublas, s, wk.o_gated, dx_inout, wk.d_o_gated, rows);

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

            self.q_or_qkv.bwd(cublas, s, wk.x_norm1, wk.d_qkv_raw, wk.d_norm, rows);
            self.k_or_z.bwd(cublas, s, wk.x_norm1, wk.d_z_blh, wk.d_sub, rows);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.a_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_a_blh, wk.d_sub, rows);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.b_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_b_blh, wk.d_sub, rows);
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

            self.q_or_qkv.bwd(cublas, s, wk.x_norm1, wk.d_z_blh, wk.d_norm, rows);
            self.k_or_z.bwd(cublas, s, wk.x_norm1, wk.d_qkv_raw, wk.d_sub, rows);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
            self.v_proj.?.bwd(cublas, s, wk.x_norm1, wk.d_qkv_conv, wk.d_sub, rows);
            cuda.jepa_add_inplace(s, wk.d_norm, wk.d_sub, @intCast(rows * D));
        }

        // Norm1 backward + residual add into dx_inout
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

/// Full ~122M Byte-Level Text-JEPA Model (all 16 layers + activation checkpointing + zero-overlap Siamese InfoNCE).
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

    router_q: Linear,
    router_k: Linear,
    chunk_proj: Linear,
    layers: []HybridLayer,
    final_norm: RmsNormParam,
    horizon_gate: Linear,
    horizon_up: Linear,
    horizon_down: Linear,

    // Per-layer activation checkpoints + shared work buffer
    layer_inputs: [][*]f32,
    wk: LayerWorkBuf,

    pub fn init(allocator: std.mem.Allocator, cfg: cfg_mod.ModelConfig, stream: cuda.Stream) !JepaFullModel {
        const est_params = cfg.paramCountJepa() + 8 * 1024 * 1024;
        var w_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var g_a = cuda.DeviceArena.init(est_params * @sizeOf(f32));
        var o_a = cuda.DeviceArena.init((est_params * 3 / 2) * @sizeOf(f32));
        var b_a = cuda.DeviceArena.init(est_params * @sizeOf(u16));

        const B = cfg.batch_size;
        const K_cap = cfg.kCap();
        const max_b_tgt = B * (cfg.num_blocks - 1);
        const k_tgt = @max(32, cfg.blockLen() / 2);
        const max_rows = @max(B * K_cap, max_b_tgt * k_tgt);
        const max_ck_slots = @max(B * ((K_cap + 7) / 8), max_b_tgt * ((k_tgt + 7) / 8));

        // Activation arena: layer_in[num_layers + 1] + ONE shared LayerWorkBuf (~2.0 GB!)
        var act_a = cuda.DeviceArena.init(3 * 1024 * 1024 * 1024);

        const emb_n = cfg.vocab_size * cfg.d_byte;
        const emb_table = w_a.alloc(f32, emb_n);
        const demb_table = g_a.alloc(f32, emb_n);
        const m_emb = o_a.alloc(f32, emb_n);
        const v_emb = o_a.alloc(f32, emb_n);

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

        const layer_inputs = try allocator.alloc([*]f32, cfg.num_layers + 1);
        for (0..cfg.num_layers + 1) |l| {
            layer_inputs[l] = act_a.alloc(f32, max_rows * cfg.d_model);
        }
        const wk = LayerWorkBuf.init(&act_a, max_rows, max_ck_slots, cfg.d_model, cfg.ffn_hidden, cfg.num_heads);

        // Initialize weights (small Gaussian-like uniform; norms=1.0, A_log=1.0, dt_bias=-3.0)
        const w_floats = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, w_floats);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(2026);
        const rand = prng.random();
        for (h_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.04;
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);

        const ones = try allocator.alloc(f32, cfg.d_model);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        const dt_init = try allocator.alloc(f32, cfg.num_heads);
        defer allocator.free(dt_init);
        for (dt_init) |*v| v.* = -3.0;

        cuda.memcpyH2D(final_norm.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
        for (layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, cfg.d_model * @sizeOf(f32), stream);
            if (!ly.is_qsa) {
                cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.A_log.?, ones.ptr, cfg.num_heads * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.dt_bias.?, dt_init.ptr, cfg.num_heads * @sizeOf(f32), stream);
            }
        }

        cuda.memsetZero(g_a.base, g_a.offset, stream);
        cuda.memsetZero(o_a.base, o_a.offset, stream);
        cuda.sync(stream);

        return .{
            .cfg = cfg,
            .w_arena = w_a,
            .g_arena = g_a,
            .o_arena = o_a,
            .bf16_arena = b_a,
            .act_arena = act_a,
            .emb_table = emb_table,
            .demb_table = demb_table,
            .m_emb = m_emb,
            .v_emb = v_emb,
            .router_q = router_q,
            .router_k = router_k,
            .chunk_proj = chunk_proj,
            .layers = layers,
            .final_norm = final_norm,
            .horizon_gate = horizon_gate,
            .horizon_up = horizon_up,
            .horizon_down = horizon_down,
            .layer_inputs = layer_inputs,
            .wk = wk,
        };
    }

    pub fn deinit(self: *JepaFullModel, allocator: std.mem.Allocator) void {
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

    /// Forward all `num_layers` from `layer_inputs[0]` -> `layer_inputs[num_layers]`, then `final_norm` -> `h_out`.
    pub fn forwardBackbone(
        self: JepaFullModel,
        cublas: cuda.CublasHandle,
        s: cuda.Stream,
        valid_mask: ?[*]const u8,
        h_out: [*]f32,
        inv_rms_final: [*]f32,
        B: usize,
        K: usize,
    ) void {
        for (0..self.cfg.num_layers) |l| {
            self.layers[l].forward(
                cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1],
                valid_mask, self.wk, B, K, self.cfg.d_model, self.cfg.ffn_hidden,
                self.cfg.num_heads, self.cfg.qsa_kv_heads, self.cfg.use_bf16, false,
            );
        }
        cuda.jepa_rmsnorm_fwd(
            s, self.layer_inputs[self.cfg.num_layers], self.final_norm.w,
            h_out, inv_rms_final, @intCast(B * K), @intCast(self.cfg.d_model), 1e-6,
        );
    }

    /// Backward through `final_norm` and ALL `num_layers` in reverse order (`L-1 .. 0`), outputting `dx` at `layer_inputs[0]` into `dh_inout`!
    pub fn backwardBackbone(
        self: JepaFullModel,
        cublas: cuda.CublasHandle,
        s: cuda.Stream,
        valid_mask: ?[*]const u8,
        dh_inout: [*]f32,
        inv_rms_final: [*]const f32,
        B: usize,
        K: usize,
    ) void {
        cuda.jepa_rmsnorm_bwd(
            s, dh_inout, self.layer_inputs[self.cfg.num_layers], self.final_norm.w,
            inv_rms_final, self.wk.d_sub, self.final_norm.dw,
            @intCast(B * K), @intCast(self.cfg.d_model),
        );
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
        self: JepaFullModel,
        cublas: cuda.CublasHandle,
        s: cuda.Stream,
        d_norm_sq: [*]f32,
        d_nonfinite: [*]i32,
        d_scratch: [*]f32,
        lr_muon: f32,
        lr_adamw: f32,
        mom: f32,
        step1: usize,
    ) void {
        const wf: c_int = @intCast(self.weightFloats());
        const g_ptr: [*]f32 = @ptrCast(@alignCast(self.g_arena.base));
        cuda.memsetZero(d_norm_sq, @sizeOf(f32), s);
        cuda.memsetZero(d_nonfinite, @sizeOf(i32), s);
        cuda.jepa_grad_norm_sq_accum(s, g_ptr, d_norm_sq, d_nonfinite, wf);
        cuda.jepa_grad_clip_scale(s, g_ptr, d_norm_sq, wf, self.cfg.max_grad_norm);

        cuda.jepa_adamw_step(s, self.emb_table, self.demb_table, self.m_emb, self.v_emb, @intCast(self.cfg.vocab_size * self.cfg.d_byte), lr_adamw, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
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
    }
};
