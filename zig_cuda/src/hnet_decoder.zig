const std = @import("std");
const cuda = @import("cuda.zig");
const tape = @import("model_tape.zig");

/// Symmetric Reversed H-Net Byte Decoder with Adaptive Confidence-Gated Emission (Pure Zig + CUDA):
///   - Strict-Causal Dechunker: projects JEPA concept chunks (768 -> 256) and causally EMA-upsamples
///     them back to byte resolution using router probs: z_tilde[t] = p[t-1]*z[k] + (1-p[t-1])*z_tilde[t-1] + h_byte[t-1]
///   - Mirror 4-Layer Gated DeltaNet Byte Back-End (d_byte=256, H=8, hd=32, d_ff=768, ~4.4M params)
///     reusing our v3 XOR-swizzled SRAM DeltaNet kernels!
///   - Selective Confidence / Commit Gate c_t = sigmoid(g_t):
///       L(t) = 0.25 * l_ce(t) + 0.75 * (c_t * l_ce(t) + (1 - c_t) * tau_abstain)
///     Lets the model output fewer bytes (receiving lesser penalty tau_abstain when uncertain) and commit
///     up to `max_emit` bytes per JEPA concept step when confident!
///   - Trains on ALL 2,048 bytes of ALL 128 docs per step (262 KB/step = 16x more data than RVQ-NCM!)
///     and logs exact standard `decBpb`, committed `selBpb`, and `commit%`!

pub const HNetDecMetrics = struct {
    dec_bpb: f32 = 0, // Exact standard next-byte bpb across all bytes (100% comparable to LLMs!)
    sel_bpb: f32 = 0, // Next-byte bpb on committed bytes (c_t >= 0.5)
    commit_rate: f32 = 0, // Fraction of bytes committed (c_t >= 0.5)
    sel_loss: f32 = 0, // Selective Chow's-Rule objective (nats)
};

pub const HNetRevDecoder = struct {
    pub const D_BYTE: usize = 256;
    pub const H_BYTE: usize = 8;
    pub const FF_BYTE: usize = 768;
    pub const NUM_LAYERS: usize = 4;
    pub const AUX_W: f32 = 0.25;
    pub const ABSTAIN_TAU: f32 = 1.80; // ~2.60 bpb lesser penalty when unsure!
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

    dechunk_proj: tape.Linear, // d_jepa (768) -> D_BYTE (256)
    layers: []tape.HybridLayer, // 4x Gated DeltaNet (d=256, H=8, hd=32)
    final_norm: tape.RmsNormParam,
    byte_head: tape.Linear, // 256 -> 256 (UTF-8 byte logits)
    conf_head: tape.Linear, // 256 -> 1   (confidence / commit gate logit)
    v_conf: [*]f32, // separate AdamW 2nd moment for conf_head

    layer_inputs: [][*]f32,
    layer_caches: []tape.LayerFwdCache,
    sc: tape.LayerScratch,

    d_z_chunks: [*]f32, // (B, K_cap, 256)
    d_dz_chunks: [*]f32, // (B, K_cap, 256)
    d_h_final: [*]f32, // (B, L, 256)
    d_inv_rms_f: [*]f32, // (B, L)
    d_logits: [*]f32, // (B*L, 256)
    d_dlogits: [*]f32, // (B*L, 256)
    d_conf: [*]f32, // (B*L,)
    d_dconf: [*]f32, // (B*L,)
    d_dh: [*]f32, // (B, L, 256)
    d_dh_tmp: [*]f32, // (B, L, 256)
    d_stats_4f: [*]f32,
    d_norm_sq: [*]f32,
    d_nonfinite: [*]i32,

    pub fn init(allocator: std.mem.Allocator, B: usize, L: usize, K_cap: usize, d_jepa: usize, use_bf16: bool, stream: cuda.Stream) !HNetRevDecoder {
        // ~4.4M params -> 24 MB weights, 24 MB grads, 36 MB opt, 12 MB bf16
        var w_a = cuda.DeviceArena.init(32 * 1024 * 1024);
        var g_a = cuda.DeviceArena.init(32 * 1024 * 1024);
        var o_a = cuda.DeviceArena.init(48 * 1024 * 1024);
        var b_a = cuda.DeviceArena.init(16 * 1024 * 1024);
        // Activation cache for 4x DeltaNet at B=16, L=2048, D=256 (~4.5 GB, fits cleanly in 6.5 GB headroom!)
        var act_a = cuda.DeviceArena.init(4800 * 1024 * 1024);

        const dechunk_proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, d_jepa, D_BYTE);
        const layers = try allocator.alloc(tape.HybridLayer, NUM_LAYERS);
        const layer_caches = try allocator.alloc(tape.LayerFwdCache, NUM_LAYERS);
        const max_rows = B * L;
        const max_ck = B * ((L + 3) / 4);
        for (0..NUM_LAYERS) |l| {
            layers[l] = tape.HybridLayer.init(&w_a, &g_a, &o_a, &b_a, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, false);
            layer_caches[l] = tape.LayerFwdCache.init(&act_a, max_rows, max_ck, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, false, true);
        }
        const final_norm = tape.RmsNormParam.init(&w_a, &g_a, &o_a, D_BYTE);
        const byte_head = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_BYTE, 256);
        const conf_head = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_BYTE, 1);
        const v_conf = o_a.alloc(f32, D_BYTE);

        const layer_inputs = try allocator.alloc([*]f32, NUM_LAYERS + 1);
        for (0..NUM_LAYERS + 1) |l| layer_inputs[l] = act_a.alloc(f32, max_rows * D_BYTE);
        const sc = tape.LayerScratch.init(&act_a, max_rows, D_BYTE, FF_BYTE, H_BYTE);

        const d_z_chunks = act_a.alloc(f32, B * K_cap * D_BYTE);
        const d_dz_chunks = act_a.alloc(f32, B * K_cap * D_BYTE);
        const d_h_final = act_a.alloc(f32, max_rows * D_BYTE);
        const d_inv_rms_f = act_a.alloc(f32, max_rows);
        const d_logits = act_a.alloc(f32, max_rows * 256);
        const d_dlogits = act_a.alloc(f32, max_rows * 256);
        const d_conf = act_a.alloc(f32, max_rows);
        const d_dconf = act_a.alloc(f32, max_rows);
        const d_dh = act_a.alloc(f32, max_rows * D_BYTE);
        const d_dh_tmp = act_a.alloc(f32, max_rows * D_BYTE);
        const d_stats_4f = act_a.alloc(f32, 4);
        const d_norm_sq = act_a.alloc(f32, 1);
        const d_nonfinite = act_a.alloc(i32, 1);

        // Clean Gaussian init + unit norms + standard DeltaNet dt_bias=-3.0
        const wf = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, wf);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(8842);
        const rand = prng.random();
        for (h_init) |*v| {
            const u = (rand.float(f32) + rand.float(f32) + rand.float(f32)) - 1.5;
            v.* = u * 0.04;
        }
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);

        const ones = try allocator.alloc(f32, D_BYTE);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        var dt_init: [H_BYTE]f32 = undefined;
        for (&dt_init) |*v| v.* = -3.0;

        cuda.memcpyH2D(final_norm.w, ones.ptr, D_BYTE * @sizeOf(f32), stream);
        for (layers) |ly| {
            cuda.memcpyH2D(ly.norm1.w, ones.ptr, D_BYTE * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.norm2.w, ones.ptr, D_BYTE * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.A_log.?, ones.ptr, H_BYTE * @sizeOf(f32), stream);
            cuda.memcpyH2D(ly.dt_bias.?, &dt_init, H_BYTE * @sizeOf(f32), stream);
        }
        // Start conf_head near zero -> initial c_t = 0.50 (unbiased!)
        cuda.memsetZero(conf_head.w, D_BYTE * @sizeOf(f32), stream);
        cuda.memsetZero(g_a.base, g_a.offset, stream);
        cuda.memsetZero(o_a.base, o_a.offset, stream);

        const dec = HNetRevDecoder{
            .B = B, .L = L, .K_cap = K_cap, .d_jepa = d_jepa, .use_bf16 = use_bf16,
            .w_arena = w_a, .g_arena = g_a, .o_arena = o_a, .bf16_arena = b_a, .act_arena = act_a,
            .dechunk_proj = dechunk_proj, .layers = layers, .final_norm = final_norm,
            .byte_head = byte_head, .conf_head = conf_head, .v_conf = v_conf,
            .layer_inputs = layer_inputs, .layer_caches = layer_caches, .sc = sc,
            .d_z_chunks = d_z_chunks, .d_dz_chunks = d_dz_chunks,
            .d_h_final = d_h_final, .d_inv_rms_f = d_inv_rms_f,
            .d_logits = d_logits, .d_dlogits = d_dlogits,
            .d_conf = d_conf, .d_dconf = d_dconf,
            .d_dh = d_dh, .d_dh_tmp = d_dh_tmp,
            .d_stats_4f = d_stats_4f, .d_norm_sq = d_norm_sq, .d_nonfinite = d_nonfinite,
        };
        if (use_bf16) dec.syncAllBf16(stream);
        std.debug.print("[hnet-dec] Reversed H-Net 4L DeltaNet Byte Decoder + Confidence Gate ready ({d:.2}M params | act={d:.2} GB)\n", .{
            @as(f64, @floatFromInt(wf)) / 1e6, act_a.usedMB() / 1024.0,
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
        for (self.layers) |ly| ly.syncBf16(s);
        self.byte_head.syncBf16(s);
        self.conf_head.syncBf16(s);
    }

    /// Forward + Backward over ALL B*L bytes (strictly causal: predicts byte[t] from chunks<t + h_byte[t-1]).
    /// Leaves `d_dz_chunks (B, K_cap, 256)` ready; call `accumulateIntoJepa(...)` AFTER `jepa_causal_block_pool_bwd`
    /// so joint gradients flow cleanly into BOTH `dh_online (16L JEPA)` and `dh_byte (2L byte front-end)`!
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
    ) HNetDecMetrics {
        const B = self.B;
        const L = self.L;
        const K_cap = self.K_cap;
        const rows = B * L;
        var met = HNetDecMetrics{};

        // 1. Causal Dechunk: project JEPA concepts (768 -> 256) and EMA-upsample into byte space + shifted h_byte[t-1]
        self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, B * K_cap, self.use_bf16);
        cuda.jepa_hnet_dechunk_causal_fwd(
            s, self.d_z_chunks, chunk_ends, valid_mask, probs, h_byte, self.layer_inputs[0],
            @intCast(B), @intCast(L), @intCast(K_cap), D_BYTE,
        );

        // 2. Mirror 4-Layer Gated DeltaNet Byte Decoder (v3 SRAM kernels!)
        for (0..NUM_LAYERS) |l| {
            self.layers[l].forward(
                cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null,
                self.layer_caches[l], self.sc, B, L, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, self.use_bf16, true,
            );
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(rows), D_BYTE, 1e-6);

        // 3. Dual Heads: 256-way byte logits + 1-way confidence/commit gate
        self.byte_head.fwd(cublas, s, self.d_h_final, self.d_logits, self.sc.x_bf16, rows, self.use_bf16);
        self.conf_head.fwd(cublas, s, self.d_h_final, self.d_conf, self.sc.x_bf16, rows, false);

        // 4. Selective Confidence-Gated Byte CE (exact bpb + lesser abstention penalty tau when unsure!)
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

        // 5. Backward through dual heads -> final_norm -> 4L DeltaNet
        self.byte_head.bwd(cublas, s, self.d_h_final, self.d_dlogits, self.d_dh, self.sc.x_bf16, self.sc.dy_bf16, rows, self.use_bf16);
        self.conf_head.bwd(cublas, s, self.d_h_final, self.d_dconf, self.d_dh_tmp, self.sc.x_bf16, self.sc.dy_bf16, rows, false);
        cuda.jepa_add_inplace(s, self.d_dh, self.d_dh_tmp, @intCast(rows * D_BYTE));

        cuda.jepa_rmsnorm_bwd(s, self.d_dh, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_inv_rms_f, self.d_dh_tmp, self.final_norm.dw, @intCast(rows), D_BYTE);
        cuda.memcpyD2D(self.d_dh, self.d_dh_tmp, rows * D_BYTE * @sizeOf(f32), s);

        var l: usize = NUM_LAYERS;
        while (l > 0) {
            l -= 1;
            self.layers[l].backward(
                cublas, s, self.layer_inputs[l], self.d_dh, null,
                self.layer_caches[l], self.sc, B, L, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, self.use_bf16,
            );
        }
        return met;
    }

    /// Accumulates reversed H-Net decoder gradients into JEPA's `dh_online` and `dh_byte`!
    pub fn accumulateIntoJepa(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32,
        chunk_ends: [*]const i32,
        valid_mask: [*]const u8,
        probs: [*]const f32,
        dh_online_inout: ?[*]f32,
        dh_byte_inout: ?[*]f32,
        jepa_grad_scale: f32,
    ) void {
        cuda.jepa_hnet_dechunk_causal_bwd(
            s, self.d_dh, chunk_ends, valid_mask, probs, self.d_dz_chunks,
            if (jepa_grad_scale > 0.0) dh_byte_inout else null,
            @intCast(self.B), @intCast(self.L), @intCast(self.K_cap), D_BYTE, jepa_grad_scale,
        );
        // Always update dechunk_proj.dw with scale=1.0; optionally accumulate dx into JEPA's dh_online with jepa_grad_scale!
        if (dh_online_inout != null and jepa_grad_scale > 0.0) {
            const rows_k = self.B * self.K_cap;
            if (self.use_bf16) {
                cuda.jepa_cast_f32_to_bf16(s, h_online, self.sc.x_bf16, @intCast(rows_k * self.d_jepa));
                cuda.jepa_cast_f32_to_bf16(s, self.d_dz_chunks, self.sc.dy_bf16, @intCast(rows_k * D_BYTE));
                _ = cuda.jepa_gemm_bf16_f32out(
                    cublas, s, 1, 0,
                    @intCast(self.d_jepa), D_BYTE, @intCast(rows_k),
                    1.0, self.sc.x_bf16, self.sc.dy_bf16, 1.0, self.dechunk_proj.dw,
                );
                _ = cuda.jepa_gemm_bf16_f32out(
                    cublas, s, 0, 1,
                    @intCast(rows_k), @intCast(self.d_jepa), D_BYTE,
                    jepa_grad_scale, self.sc.dy_bf16, self.dechunk_proj.w_bf16, 1.0, dh_online_inout.?,
                );
            } else {
                // FP32 fallback: dW with scale=1, dx accumulated with jepa_grad_scale
                _ = cuda.jepa_gemm_f32(cublas, s, 1, 0, @intCast(self.d_jepa), D_BYTE, @intCast(rows_k), 1.0, h_online, self.d_dz_chunks, 1.0, self.dechunk_proj.dw);
                _ = cuda.jepa_gemm_f32(cublas, s, 0, 1, @intCast(rows_k), @intCast(self.d_jepa), D_BYTE, jepa_grad_scale, self.d_dz_chunks, self.dechunk_proj.w, 1.0, dh_online_inout.?);
            }
        } else {
            self.dechunk_proj.bwd(cublas, s, h_online, self.d_dz_chunks, null, self.sc.x_bf16, self.sc.dy_bf16, self.B * self.K_cap, self.use_bf16);
        }
    }

    /// Forward-only held-out evaluation on B * L bytes (returns exact held-out decBpb, selBpb, commit%)
    pub fn evalBatch(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
        probs: [*]const f32, h_byte: [*]const f32, target_bytes: [*]const u8,
    ) HNetDecMetrics {
        const B = self.B;
        const L = self.L;
        const K_cap = self.K_cap;
        const rows = B * L;
        self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, B * K_cap, self.use_bf16);
        cuda.jepa_hnet_dechunk_causal_fwd(s, self.d_z_chunks, chunk_ends, valid_mask, probs, h_byte, self.layer_inputs[0], @intCast(B), @intCast(L), @intCast(K_cap), D_BYTE);
        for (0..NUM_LAYERS) |l| {
            self.layers[l].forward(cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null, self.layer_caches[l], self.sc, B, L, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, self.use_bf16, false);
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(rows), D_BYTE, 1e-6);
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

    /// Predict the next byte & confidence gate at position `pos` (B=1, L_cur = pos + 1) using already-computed JEPA states.
    pub fn predictNextByte(
        self: HNetRevDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        h_online: [*]const f32, chunk_ends: [*]const i32, valid_mask: [*]const u8,
        probs: [*]const f32, h_byte: [*]const f32, L_cur: usize, K_cur: usize,
        temp: f32, rand: std.Random,
    ) struct { byte: u8, conf: f32 } {
        self.dechunk_proj.fwd(cublas, s, h_online, self.d_z_chunks, self.sc.x_bf16, K_cur, self.use_bf16);
        cuda.jepa_hnet_dechunk_causal_fwd(s, self.d_z_chunks, chunk_ends, valid_mask, probs, h_byte, self.layer_inputs[0], 1, @intCast(L_cur), @intCast(K_cur), D_BYTE);
        for (0..NUM_LAYERS) |l| {
            self.layers[l].forward(cublas, s, self.layer_inputs[l], self.layer_inputs[l + 1], null, self.layer_caches[l], self.sc, 1, L_cur, D_BYTE, FF_BYTE, H_BYTE, H_BYTE, self.use_bf16, false);
        }
        cuda.jepa_rmsnorm_fwd(s, self.layer_inputs[NUM_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(L_cur), D_BYTE, 1e-6);
        const last_h = self.d_h_final + (L_cur - 1) * D_BYTE;
        self.byte_head.fwd(cublas, s, last_h, self.d_logits, self.sc.x_bf16, 1, self.use_bf16);
        self.conf_head.fwd(cublas, s, last_h, self.d_conf, self.sc.x_bf16, 1, false);

        var h_logits: [256]f32 = undefined;
        var h_conf: f32 = 0.0;
        cuda.memcpyD2H(&h_logits, self.d_logits, 256 * @sizeOf(f32), s);
        cuda.memcpyD2H(&h_conf, self.d_conf, @sizeOf(f32), s);
        cuda.sync(s);

        // Compute exact Shannon entropy H(p) directly from the 256-way byte distribution (collapse-proof confidence!)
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
        // dist_conf = 1 - H(p)/ln(256) in [0, 1]; high when distribution is sharp, low at word/thought boundaries!
        const conf = @max(0.0, @min(1.0, 1.0 - ent / @log(@as(f32, 256.0))));
        _ = h_conf;
        if (temp <= 0.05) {
            var best_i: usize = 32;
            var best_v: f32 = -1e30;
            for (h_logits, 0..) |v, i| {
                if (v > best_v) { best_v = v; best_i = i; }
            }
            return .{ .byte = @intCast(best_i), .conf = conf };
        }
        // Temperature sampling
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
        for (self.layers) |ly| ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, wd, step1, self.use_bf16, H_BYTE, D_BYTE);
        self.final_norm.stepAdamW(s, lr_adamw, step1);
        self.byte_head.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, self.use_bf16);
        // 1-col conf_head uses AdamW (256 weights) with proper separate m & v buffers
        cuda.jepa_adamw_step(s, self.conf_head.w, self.conf_head.dw, self.conf_head.mom, self.v_conf, D_BYTE, lr_adamw * 2.0, 0.9, 0.95, 1e-8, 0.0, @intCast(step1));
        if (self.use_bf16) self.syncAllBf16(s);
        return true;
    }
};
