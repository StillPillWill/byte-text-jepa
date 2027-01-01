const std = @import("std");
const cuda = @import("cuda.zig");
const tape = @import("model_tape.zig");

/// v5.3 Symmetric Scaled-Down JEPA-Mirror Reversed H-Net Adaptive Byte Decoder (~9.63M params):
///   - Strict-Causal Dechunker: projects JEPA concept chunks (768 -> 384) and byte skip (256 -> 384)
///     and causally EMA-upsamples them back to byte resolution using router probs:
///       z_tilde[t] = p[t-1]*z[k] + (1-p[t-1])*z_tilde[t-1] + skip_proj(h_byte[t-1])
///   - Scaled-Down 3:1 Hybrid Backbone Mirror (`d_dec=384, H=12, H_kv=4, d_ff=1408, 4L`):
///       [DeltaNet, DeltaNet, DeltaNet, QSA] — includes full FlashAttention-2 GQA/QSA (scale=sqrt(32))
///       so the decoder can directly copy rare names/terms from anywhere in the 2,048-byte context!
///   - 100% Full Byte CE + Distribution-Entropy Confidence (zero collapse, 4x stronger learning on hard bytes!)
///   - Dedicated Cosine LR Schedule for smooth annealing into low bpb.

pub const HNetDecMetrics = struct {
    dec_bpb: f32 = 0, // Exact standard next-byte bpb across all bytes (100% comparable to LLMs!)
    sel_bpb: f32 = 0, // Next-byte bpb on low-entropy committed bytes (H(p) <= ABSTAIN_TAU)
    commit_rate: f32 = 0, // Fraction of bytes with H(p) <= ABSTAIN_TAU
    sel_loss: f32 = 0, // Mean distribution Shannon entropy (nats)
};

pub const HNetRevDecoder = struct {
    pub const D_BYTE_IN: usize = 256;
    pub const D_DEC: usize = 384;
    pub const H_DEC: usize = 12; // 12 * 32 = 384
    pub const H_KV_DEC: usize = 4; // 3:1 GQA for QSA layer
    pub const FF_DEC: usize = 1408; // ~9.63M params total (3:1 Hybrid Mirror!)
    pub const NUM_LAYERS: usize = 4; // L0,L1,L2 = Gated DeltaNet | L3 = QSA FlashAttention-2!
    pub const AUX_W: f32 = 0.25;
    pub const ABSTAIN_TAU: f32 = 1.80; // ~2.60 bits entropy threshold for adaptive burst stopping
    pub const MAX_EMIT: usize = 12; // max bytes emitted per JEPA concept burst

    B: usize,
    L: usize,
    K_cap: usize,
    d_jepa: usize,
    use_bf16: bool,

    w_arena: cuda.DeviceArena,
    g_arena: cuda.DeviceArena,
    o_arena: cuda.DeviceArena,
    bf16_arena: cuda.DeviceArena,
    act_arena: cuda.DeviceArena,

    dechunk_proj: tape.Linear, // d_jepa (768) -> D_DEC (384)
    skip_proj: tape.Linear, // D_BYTE_IN (256) -> D_DEC (384)
    layers: []tape.HybridLayer, // 3x Gated DeltaNet + 1x QSA GQA (d=384, H=12, H_kv=4, ff=1408)
    final_norm: tape.RmsNormParam,
    byte_head: tape.Linear, // 384 -> 256 (UTF-8 byte logits)
    conf_head: tape.Linear, // 384 -> 1   (self-calibrated confidence logit)
    v_conf: [*]f32, // separate AdamW 2nd moment for conf_head

    layer_inputs: [][*]f32,
    layer_caches: []tape.LayerFwdCache,
    sc: tape.LayerScratch,

    d_z_chunks: [*]f32, // (B, K_cap, 384)
    d_dz_chunks: [*]f32, // (B, K_cap, 384)
    d_h_skip: [*]f32, // (B, L, 384)
    d_dh_skip: [*]f32, // (B, L, 384)
    d_h_final: [*]f32, // (B, L, 384)
    d_inv_rms_f: [*]f32, // (B, L)
    d_logits: [*]f32, // (B*L, 256)
    d_dlogits: [*]f32, // (B*L, 256)
    d_conf: [*]f32, // (B*L,)
    d_dconf: [*]f32, // (B*L,)
    d_dh: [*]f32, // (B, L, 384)
    d_dh_tmp: [*]f32, // (B, L, 384)
    d_stats_4f: [*]f32,
    d_norm_sq: [*]f32,
    d_jepa_nsq: [*]f32,
    d_nonfinite: [*]i32,

    pub fn init(allocator: std.mem.Allocator, B: usize, L: usize, K_cap: usize, d_jepa: usize, use_bf16: bool, stream: cuda.Stream) !HNetRevDecoder {
        // ~9.63M params -> 44 MB weights, 44 MB grads, 64 MB opt, 24 MB bf16
        var w_a = cuda.DeviceArena.init(48 * 1024 * 1024);
        var g_a = cuda.DeviceArena.init(48 * 1024 * 1024);
        var o_a = cuda.DeviceArena.init(64 * 1024 * 1024);
        var b_a = cuda.DeviceArena.init(24 * 1024 * 1024);
        // Activation cache for 3x DeltaNet + 1x QSA at B=16, L=2048, D=384, FF=1408 (~6.7 GB -> 22.2/23.6 GB VRAM!)
        var act_a = cuda.DeviceArena.init(7200 * 1024 * 1024);

        const dechunk_proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, d_jepa, D_DEC);
        const skip_proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_BYTE_IN, D_DEC);
        const layers = try allocator.alloc(tape.HybridLayer, NUM_LAYERS);
        const layer_caches = try allocator.alloc(tape.LayerFwdCache, NUM_LAYERS);
        const max_rows = B * L;
        const max_ck = B * ((L + 3) / 4);
        for (0..NUM_LAYERS) |l| {
            const is_qsa = ((l + 1) % 4 == 0); // 3:1 Hybrid Mirror: L0,L1,L2=DeltaNet, L3=QSA!
            const kv_h = if (is_qsa) H_KV_DEC else H_DEC;
            layers[l] = tape.HybridLayer.init(&w_a, &g_a, &o_a, &b_a, D_DEC, FF_DEC, H_DEC, kv_h, is_qsa);
            layer_caches[l] = tape.LayerFwdCache.init(&act_a, max_rows, max_ck, D_DEC, FF_DEC, H_DEC, kv_h, is_qsa, true);
        }
        const final_norm = tape.RmsNormParam.init(&w_a, &g_a, &o_a, D_DEC);
        const byte_head = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_DEC, 256);
        const conf_head = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_DEC, 1);
        const v_conf = o_a.alloc(f32, D_DEC);

        const layer_inputs = try allocator.alloc([*]f32, NUM_LAYERS + 1);
        for (0..NUM_LAYERS + 1) |l| layer_inputs[l] = act_a.alloc(f32, max_rows * D_DEC);
        const sc = tape.LayerScratch.init(&act_a, max_rows, D_DEC, FF_DEC, H_DEC);

        const d_z_chunks = act_a.alloc(f32, B * K_cap * D_DEC);
        const d_dz_chunks = act_a.alloc(f32, B * K_cap * D_DEC);
        const d_h_skip = act_a.alloc(f32, max_rows * D_DEC);
        const d_dh_skip = act_a.alloc(f32, max_rows * D_DEC);
        const d_h_final = act_a.alloc(f32, max_rows * D_DEC);
        const d_inv_rms_f = act_a.alloc(f32, max_rows);
        const d_logits = act_a.alloc(f32, max_rows * 256);
        const d_dlogits = act_a.alloc(f32, max_rows * 256);
        const d_conf = act_a.alloc(f32, max_rows);
        const d_dconf = act_a.alloc(f32, max_rows);
        const d_dh = act_a.alloc(f32, max_rows * D_DEC);
        const d_dh_tmp = act_a.alloc(f32, max_rows * D_DEC);
        const d_stats_4f = act_a.alloc(f32, 4);
        const d_norm_sq = act_a.alloc(f32, 1);
        const d_jepa_nsq = act_a.alloc(f32, 1);
        const d_nonfinite = act_a.alloc(i32, 1);

        // Clean Gaussian init + unit norms + standard DeltaNet dt_bias=-3.0
        const wf = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, wf);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(8842);
        const rand = prng.random();
        for (h_init) |*v| {
            const u = (rand.float(f32) + rand.float(f32) + rand.float(f32)) - 1.5;
            v.* = u * 0.03;
        }
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);

        const ones = try allocator.alloc(f32, D_DEC);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        var dt_init: [H_DEC]f32 = undefined;
        for (&dt_init) |*v| v.* = -3.0;

        cuda.memcpyH2D(final_norm.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
        for (layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
            if (!ly.is_qsa) {
                cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.A_log.?, ones.ptr, H_DEC * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.dt_bias.?, &dt_init, H_DEC * @sizeOf(f32), stream);
            }
        }
        cuda.memsetZero(conf_head.w, D_DEC * @sizeOf(f32), stream);
        cuda.memsetZero(g_a.base, g_a.offset, stream);
        cuda.memsetZero(o_a.base, o_a.offset, stream);

        const dec = HNetRevDecoder{
            .B = B, .L = L, .K_cap = K_cap, .d_jepa = d_jepa, .use_bf16 = use_bf16,
            .w_arena = w_a, .g_arena = g_a, .o_arena = o_a, .bf16_arena = b_a, .act_arena = act_a,
            .dechunk_proj = dechunk_proj, .skip_proj = skip_proj, .layers = layers, .final_norm = final_norm,
            .byte_head = byte_head, .conf_head = conf_head, .v_conf = v_conf,
            .layer_inputs = layer_inputs, .layer_caches = layer_caches, .sc = sc,
            .d_z_chunks = d_z_chunks, .d_dz_chunks = d_dz_chunks,
            .d_h_skip = d_h_skip, .d_dh_skip = d_dh_skip,
            .d_h_final = d_h_final, .d_inv_rms_f = d_inv_rms_f,
            .d_logits = d_logits, .d_dlogits = d_dlogits,
            .d_conf = d_conf, .d_dconf = d_dconf,
            .d_dh = d_dh, .d_dh_tmp = d_dh_tmp,
            .d_stats_4f = d_stats_4f, .d_norm_sq = d_norm_sq, .d_jepa_nsq = d_jepa_nsq, .d_nonfinite = d_nonfinite,
        };
        if (use_bf16) dec.syncAllBf16(stream);
        std.debug.print("[hnet-dec] v5.3 Scaled-Down JEPA-Mirror Decoder (3L DeltaNet + 1L QSA, d={d}, ff={d}) ready ({d:.2}M params | act={d:.2} GB)\n", .{
            D_DEC, FF_DEC, @as(f64, @floatFromInt(wf)) / 1e6, act_a.usedMB() / 1024.0,
        });
        cuda.sync(stream);
        return dec;
    }

    pub fn deinit(self: *HNetRevDecoder, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
        allocator.free(self.layer_caches);
        allocator.free(self.layer_inputs);
        self.act_arena.deinit();
        self.bf16_arena.deinit();
        self.o_arena.deinit();
        self.g_arena.deinit();
        self.w_arena.deinit();
    }

    pub fn weightFloats(self: HNetRevDecoder) usize {
        return self.w_arena.offset / @sizeOf(f32);
    }

    pub fn optFloats(self: HNetRevDecoder) usize {
        return self.o_arena.offset / @sizeOf(f32);
    }

    pub fn zeroGrads(self: HNetRevDecoder, s: cuda.Stream) void {
        cuda.memsetZero(self.g_arena.base, self.g_arena.offset, s);
    }

    pub fn syncAllBf16(self: HNetRevDecoder, s: cuda.Stream) void {
        self.dechunk_proj.syncBf16(s);
        self.skip_proj.syncBf16(s);
        for (self.layers) |ly| ly.syncBf16(s);
        self.byte_head.syncBf16(s);
        self.conf_head.syncBf16(s);
    }

    /// Dedicated cosine LR schedule for the 9.63M decoder (peak 0.005 -> floor 0.0008 over 12,000 dec steps).
    pub fn scheduledDecLr(dec_step: usize, peak_lr: f32) f32 {
        const warmup: usize = 150;
        const horizon: usize = 12000;
        if (dec_step < warmup) {
            return peak_lr * (@as(f32, @floatFromInt(dec_step + 1)) / @as(f32, @floatFromInt(warmup)));
        }
        const prog = @min(1.0, @as(f32, @floatFromInt(dec_step - warmup)) / @as(f32, @floatFromInt(horizon - warmup)));
        const cos_v = 0.5 * (1.0 + @cos(std.math.pi * prog));
        return peak_lr * (0.15 + 0.85 * cos_v);
    }

    pub fn forwardBackward(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32,
        chunk_ends: [*]const i32,
        valid_mask: [*]const u8,
        probs: [*]const f32,
        h_byte: [*]const f32,
        target_bytes: [*]const u8,
        micro_scale: f32,
        collect_metrics: bool,
        drop_skip: bool,
    ) HNetDecMetrics {
        const B = self.B;
        const L = self.L;
        const K_cap = self.K_cap;
        const rows = B * L;
        var met = HNetDecMetrics{};

        // 1. Causal Dechunk: project JEPA concepts (768 -> 384) & optional byte skip (50% skip-drop forces decoder to rely on JEPA!)
        self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, B * K_cap, self.use_bf16);
        if (drop_skip) {
            cuda.memsetZero(self.d_h_skip, rows * D_DEC * @sizeOf(f32), s);
        } else {
            self.skip_proj.fwd(cublas, s, h_byte, self.d_h_skip, self.sc.x_bf16, rows, self.use_bf16);
        }
        cuda.jepa_hnet_dechunk_causal_fwd(
            s, self.d_z_chunks, chunk_ends, valid_mask, probs, self.d_h_skip, self.layer_inputs[0],
            @intCast(B), @intCast(L), @intCast(K_cap), D_DEC,
        );

        // 2. Scaled-Down 3:1 Hybrid Backbone Mirror (3x DeltaNet + 1x QSA FlashAttention-2!)
        for (0..NUM_LAYERS) |l| {
            const kv_h = if (self.layers[l].is_qsa) H_KV_DEC else H_DEC;
            self.layers[l].forward(
                cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null,
                self.layer_caches[l], self.sc, B, L, D_DEC, FF_DEC, H_DEC, kv_h, self.use_bf16, true,
            );
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(rows), D_DEC, 1e-6);

        // 3. Dual Heads: 256-way byte logits + 1-way self-calibrated confidence logit
        self.byte_head.fwd(cublas, s, self.d_h_final, self.d_logits, self.sc.x_bf16, rows, self.use_bf16);
        self.conf_head.fwd(cublas, s, self.d_h_final, self.d_conf, self.sc.x_bf16, rows, false);

        // 4. 100% Full Byte CE + Distribution-Entropy Commit + Self-Calibrated Conf
        cuda.jepa_selective_byte_ce_fwd_bwd(
            s, self.d_logits, self.d_conf, target_bytes, self.d_dlogits, self.d_dconf,
            if (collect_metrics) self.d_stats_4f else null,
            @intCast(B), @intCast(L), micro_scale, AUX_W, ABSTAIN_TAU,
        );
        if (collect_metrics) {
            var st: [4]f32 = .{ 0, 0, 0, 0 };
            cuda.memcpyD2H(&st, self.d_stats_4f, 4 * @sizeOf(f32), s);
            cuda.sync(s);
            const inv_ln2: f32 = 1.0 / @log(@as(f32, 2.0));
            const total_active: f32 = @floatFromInt(B * (L - 1));
            met.dec_bpb = st[0] * inv_ln2;
            met.commit_rate = st[2] / total_active;
            met.sel_bpb = if (st[2] > 0.5) (st[1] / st[2]) * inv_ln2 else met.dec_bpb;
            met.sel_loss = st[3];
        }

        // 5. Backward through dual heads -> final_norm -> 3:1 Hybrid (QSA + 3x DeltaNet)
        self.byte_head.bwd(cublas, s, self.d_h_final, self.d_dlogits, self.d_dh, self.sc.x_bf16, self.sc.dy_bf16, rows, self.use_bf16);
        self.conf_head.bwd(cublas, s, self.d_h_final, self.d_dconf, self.d_dh_tmp, self.sc.x_bf16, self.sc.dy_bf16, rows, false);
        cuda.jepa_add_inplace(s, self.d_dh, self.d_dh_tmp, @intCast(rows * D_DEC));

        cuda.jepa_rmsnorm_bwd(s, self.d_dh, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_inv_rms_f, self.d_dh_tmp, self.final_norm.dw, @intCast(rows), D_DEC);
        cuda.memcpyD2D(self.d_dh, self.d_dh_tmp, rows * D_DEC * @sizeOf(f32), s);

        var l: usize = NUM_LAYERS;
        while (l > 0) {
            l -= 1;
            const kv_h = if (self.layers[l].is_qsa) H_KV_DEC else H_DEC;
            self.layers[l].backward(
                cublas, s, self.layer_inputs[l], self.d_dh, null,
                self.layer_caches[l], self.sc, B, L, D_DEC, FF_DEC, H_DEC, kv_h, self.use_bf16,
            );
        }
        return met;
    }

    /// Updates `dechunk_proj.dw` & `skip_proj.dw` (always scale=1.0), and optionally accumulates into JEPA
    /// with a HARD dynamic gradient-norm dominance clamp (`||g_dec_into_jepa|| <= 0.20 * ||g_jepa_own||`)
    /// so JEPA's own latent prediction signal is ALWAYS >= 5x stronger than the decoder signal!
    pub fn accumulateIntoJepa(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32,
        h_byte: [*]const f32,
        chunk_ends: [*]const i32,
        valid_mask: [*]const u8,
        probs: [*]const f32,
        dh_online_inout: ?[*]f32,
        dh_byte_inout: ?[*]f32,
        tmp_grad_buf: ?[*]f32,
        jepa_grad_scale: f32,
        drop_skip: bool,
    ) void {
        const rows = self.B * self.L;
        const rows_k = self.B * self.K_cap;
        const max_ratio: f32 = 0.20; // Hard rule: decoder signal <= 20% of JEPA's own signal!
        cuda.memsetZero(self.d_dh_skip, rows * D_DEC * @sizeOf(f32), s);
        cuda.jepa_hnet_dechunk_causal_bwd(
            s, self.d_dh, chunk_ends, valid_mask, probs, self.d_dz_chunks, self.d_dh_skip,
            @intCast(self.B), @intCast(self.L), @intCast(self.K_cap), D_DEC, 1.0,
        );
        // Always update skip_proj.dw ONCE (scale=1.0) when skip wasn't dropped; clamp dx <= 20% of JEPA's dh_byte!
        if (!drop_skip) {
            if (dh_byte_inout != null and jepa_grad_scale > 0.0) {
                const tmp = tmp_grad_buf.?;
                const n_b: c_int = @intCast(rows * D_BYTE_IN);
                if (self.use_bf16) {
                    cuda.jepa_cast_f32_to_bf16(s, h_byte, self.sc.x_bf16, n_b);
                    cuda.jepa_cast_f32_to_bf16(s, self.d_dh_skip, self.sc.dy_bf16, @intCast(rows * D_DEC));
                    _ = cuda.jepa_gemm_bf16_f32out(cublas, s, 1, 0, D_BYTE_IN, D_DEC, @intCast(rows), 1.0, self.sc.x_bf16, self.sc.dy_bf16, 1.0, self.skip_proj.dw);
                    _ = cuda.jepa_gemm_bf16_f32out(cublas, s, 0, 1, @intCast(rows), D_BYTE_IN, D_DEC, 1.0, self.sc.dy_bf16, self.skip_proj.w_bf16, 0.0, tmp);
                } else {
                    _ = cuda.jepa_gemm_f32(cublas, s, 1, 0, D_BYTE_IN, D_DEC, @intCast(rows), 1.0, h_byte, self.d_dh_skip, 1.0, self.skip_proj.dw);
                    _ = cuda.jepa_gemm_f32(cublas, s, 0, 1, @intCast(rows), D_BYTE_IN, D_DEC, 1.0, self.d_dh_skip, self.skip_proj.w, 0.0, tmp);
                }
                cuda.memsetZero(self.d_jepa_nsq, @sizeOf(f32), s);
                cuda.memsetZero(self.d_norm_sq, @sizeOf(f32), s);
                cuda.jepa_grad_norm_sq_accum(s, dh_byte_inout.?, self.d_jepa_nsq, null, n_b);
                cuda.jepa_grad_norm_sq_accum(s, tmp, self.d_norm_sq, null, n_b);
                cuda.jepa_clamped_grad_add(s, dh_byte_inout.?, tmp, self.d_jepa_nsq, self.d_norm_sq, n_b, jepa_grad_scale, max_ratio);
            } else if (jepa_grad_scale == 0.0) {
                self.skip_proj.bwd(cublas, s, h_byte, self.d_dh_skip, null, self.sc.x_bf16, self.sc.dy_bf16, rows, self.use_bf16);
            }
        }

        // Always update dechunk_proj.dw ONCE (scale=1.0); clamp dx <= 20% of JEPA's dh_online!
        if (dh_online_inout != null and jepa_grad_scale > 0.0) {
            const tmp = tmp_grad_buf.?;
            const n_k: c_int = @intCast(rows_k * self.d_jepa);
            if (self.use_bf16) {
                cuda.jepa_cast_f32_to_bf16(s, h_online, self.sc.x_bf16, n_k);
                cuda.jepa_cast_f32_to_bf16(s, self.d_dz_chunks, self.sc.dy_bf16, @intCast(rows_k * D_DEC));
                _ = cuda.jepa_gemm_bf16_f32out(cublas, s, 1, 0, @intCast(self.d_jepa), D_DEC, @intCast(rows_k), 1.0, self.sc.x_bf16, self.sc.dy_bf16, 1.0, self.dechunk_proj.dw);
                _ = cuda.jepa_gemm_bf16_f32out(cublas, s, 0, 1, @intCast(rows_k), @intCast(self.d_jepa), D_DEC, 1.0, self.sc.dy_bf16, self.dechunk_proj.w_bf16, 0.0, tmp);
            } else {
                _ = cuda.jepa_gemm_f32(cublas, s, 1, 0, @intCast(self.d_jepa), D_DEC, @intCast(rows_k), 1.0, h_online, self.d_dz_chunks, 1.0, self.dechunk_proj.dw);
                _ = cuda.jepa_gemm_f32(cublas, s, 0, 1, @intCast(rows_k), @intCast(self.d_jepa), D_DEC, 1.0, self.d_dz_chunks, self.dechunk_proj.w, 0.0, tmp);
            }
            cuda.memsetZero(self.d_jepa_nsq, @sizeOf(f32), s);
            cuda.memsetZero(self.d_norm_sq, @sizeOf(f32), s);
            cuda.jepa_grad_norm_sq_accum(s, dh_online_inout.?, self.d_jepa_nsq, null, n_k);
            cuda.jepa_grad_norm_sq_accum(s, tmp, self.d_norm_sq, null, n_k);
            cuda.jepa_clamped_grad_add(s, dh_online_inout.?, tmp, self.d_jepa_nsq, self.d_norm_sq, n_k, jepa_grad_scale, max_ratio);
        } else if (jepa_grad_scale == 0.0) {
            self.dechunk_proj.bwd(cublas, s, h_online, self.d_dz_chunks, null, self.sc.x_bf16, self.sc.dy_bf16, rows_k, self.use_bf16);
        }
    }

    /// Forward-only held-out evaluation on B * L bytes.
    /// Set `zero_jepa=true` to ablate JEPA concepts to 0 (tests decoder+skip alone),
    /// or `zero_skip=true` to ablate h_byte skip to 0 (tests JEPA concepts alone!).
    pub fn evalBatchAblated(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
        probs: [*]const f32, h_byte: [*]const f32, target_bytes: [*]const u8,
        zero_jepa: bool, zero_skip: bool,
    ) HNetDecMetrics {
        const B = self.B;
        const L = self.L;
        const K_cap = self.K_cap;
        const rows = B * L;
        if (zero_jepa) {
            cuda.memsetZero(self.d_z_chunks, B * K_cap * D_DEC * @sizeOf(f32), s);
        } else {
            self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, B * K_cap, self.use_bf16);
        }
        if (zero_skip) {
            cuda.memsetZero(self.d_h_skip, rows * D_DEC * @sizeOf(f32), s);
        } else {
            self.skip_proj.fwd(cublas, s, h_byte, self.d_h_skip, self.sc.x_bf16, rows, self.use_bf16);
        }
        cuda.jepa_hnet_dechunk_causal_fwd(s, self.d_z_chunks, chunk_ends, valid_mask, probs, self.d_h_skip, self.layer_inputs[0], @intCast(B), @intCast(L), @intCast(K_cap), D_DEC);
        for (0..NUM_LAYERS) |l| {
            const kv_h = if (self.layers[l].is_qsa) H_KV_DEC else H_DEC;
            self.layers[l].forward(cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null, self.layer_caches[l], self.sc, B, L, D_DEC, FF_DEC, H_DEC, kv_h, self.use_bf16, false);
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(rows), D_DEC, 1e-6);
        self.byte_head.fwd(cublas, s, self.d_h_final, self.d_logits, self.sc.x_bf16, rows, self.use_bf16);
        self.conf_head.fwd(cublas, s, self.d_h_final, self.d_conf, self.sc.x_bf16, rows, false);
        cuda.jepa_selective_byte_ce_fwd_bwd(s, self.d_logits, self.d_conf, target_bytes, null, null, self.d_stats_4f, @intCast(B), @intCast(L), 0.0, AUX_W, ABSTAIN_TAU);
        var st: [4]f32 = .{ 0, 0, 0, 0 };
        cuda.memcpyD2H(&st, self.d_stats_4f, 4 * @sizeOf(f32), s);
        cuda.sync(s);
        const inv_ln2: f32 = 1.0 / @log(@as(f32, 2.0));
        const total_active: f32 = @floatFromInt(B * (L - 1));
        return .{
            .dec_bpb = st[0] * inv_ln2,
            .commit_rate = st[2] / total_active,
            .sel_bpb = if (st[2] > 0.5) (st[1] / st[2]) * inv_ln2 else st[0] * inv_ln2,
            .sel_loss = st[3],
        };
    }

    pub fn evalBatch(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
        probs: [*]const f32, h_byte: [*]const f32, target_bytes: [*]const u8,
    ) HNetDecMetrics {
        return self.evalBatchAblated(cublas, s, h_online, chunk_ends, valid_mask, probs, h_byte, target_bytes, false, false);
    }

    pub fn predictNextByte(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
        probs: [*]const f32, h_byte: [*]const f32, L_cur: usize, K_cur: usize,
        temp: f32, rand: std.Random,
    ) struct { byte: u8, conf: f32 } {
        self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, K_cur, self.use_bf16);
        self.skip_proj.fwd(cublas, s, h_byte, self.d_h_skip, self.sc.x_bf16, L_cur, self.use_bf16);
        cuda.jepa_hnet_dechunk_causal_fwd(s, self.d_z_chunks, chunk_ends, valid_mask, probs, self.d_h_skip, self.layer_inputs[0], 1, @intCast(L_cur), @intCast(K_cur), D_DEC);
        for (0..NUM_LAYERS) |l| {
            const kv_h = if (self.layers[l].is_qsa) H_KV_DEC else H_DEC;
            self.layers[l].forward(cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null, self.layer_caches[l], self.sc, 1, L_cur, D_DEC, FF_DEC, H_DEC, kv_h, self.use_bf16, false);
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(L_cur), D_DEC, 1e-6);
        const last_h = self.d_h_final + (L_cur - 1) * D_DEC;
        self.byte_head.fwd(cublas, s, last_h, self.d_logits, self.sc.x_bf16, 1, self.use_bf16);
        self.conf_head.fwd(cublas, s, last_h, self.d_conf, self.sc.x_bf16, 1, false);

        var h_logits: [256]f32 = undefined;
        cuda.memcpyD2H(&h_logits, self.d_logits, 256 * @sizeOf(f32), s);
        cuda.sync(s);

        var mx_raw: f32 = -1e30;
        for (h_logits) |v| if (v > mx_raw) { mx_raw = v; };
        var sum_raw: f32 = 0.0;
        var p_raw: [256]f32 = undefined;
        for (h_logits, 0..) |v, i| {
            const e = @exp(v - mx_raw);
            p_raw[i] = e;
            sum_raw += e;
        }
        var ent: f32 = 0.0;
        const inv_raw = 1.0 / @max(sum_raw, 1e-12);
        for (p_raw) |e| {
            const p = e * inv_raw;
            if (p > 1e-12) ent -= p * @log(p);
        }
        const conf = @max(0.0, @min(1.0, 1.0 - ent / @log(@as(f32, 256.0))));
        if (temp <= 0.05) {
            var best_i: usize = 32;
            var best_v: f32 = -1e30;
            for (h_logits, 0..) |v, i| {
                if (v > best_v) { best_v = v; best_i = i; }
            }
            return .{ .byte = @intCast(best_i), .conf = conf };
        }
        var probs_h: [256]f32 = undefined;
        var sum: f32 = 0.0;
        for (h_logits, 0..) |v, i| {
            const p = @exp((v - mx_raw) / temp);
            probs_h[i] = p;
            sum += p;
        }
        const u = rand.float(f32) * sum;
        var acc: f32 = 0.0;
        for (probs_h, 0..) |p, i| {
            acc += p;
            if (acc >= u) return .{ .byte = @intCast(i), .conf = conf };
        }
        return .{ .byte = 32, .conf = conf };
    }

    pub fn clipAndStepAll(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        d_scratch: [*]f32, lr_muon: f32, lr_adamw: f32, mom: f32, wd: f32, step1: usize,
    ) bool {
        const gf: c_int = @intCast(self.g_arena.offset / @sizeOf(f32));
        const g_ptr: [*]f32 = @ptrCast(@alignCast(self.g_arena.base));
        cuda.memsetZero(self.d_norm_sq, @sizeOf(f32), s);
        cuda.memsetZero(self.d_nonfinite, @sizeOf(i32), s);
        cuda.jepa_grad_norm_sq_accum(s, g_ptr, self.d_norm_sq, self.d_nonfinite, gf);

        var h_nf: i32 = 0;
        var h_gn2: f32 = 0.0;
        cuda.memcpyD2H(&h_nf, self.d_nonfinite, @sizeOf(i32), s);
        cuda.memcpyD2H(&h_gn2, self.d_norm_sq, @sizeOf(f32), s);
        cuda.sync(s);
        if (h_nf != 0 or !std.math.isFinite(h_gn2)) {
            std.debug.print("[GUARD] HNet-Dec step {d} skipped nonfinite grad (nf={d}, gn2={d}) — weights protected!\n", .{ step1, h_nf, h_gn2 });
            return false;
        }

        cuda.jepa_grad_clip_scale(s, g_ptr, self.d_norm_sq, gf, 1.0);
        self.dechunk_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, self.use_bf16);
        self.skip_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, self.use_bf16);
        for (self.layers) |ly| ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, wd, step1, self.use_bf16, H_DEC, D_DEC);
        self.final_norm.stepAdamW(s, lr_adamw, step1);
        self.byte_head.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, self.use_bf16);
        cuda.jepa_adamw_step(s, self.conf_head.w, self.conf_head.dw, self.conf_head.mom, self.v_conf, D_DEC, lr_adamw * 2.0, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
        if (self.use_bf16) self.syncAllBf16(s);
        return true;
    }
};
