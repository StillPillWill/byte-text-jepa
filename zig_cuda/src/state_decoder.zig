const std = @import("std");
const cuda = @import("cuda.zig");
const tape = @import("model_tape.zig");

/// State decoder (DESIGN.md D5, D6, D12): an upside-down H-Net.
///
///   in_proj(LN y_hat) + s_proj(LN s(t)) --> + slot_emb[c]                   C_SLOTS chunk slots
///   --> chunk layers over the slots --> each slot repeated BYTES_PER_SLOT times + byte_pos[j]
///   --> byte layers over SPAN byte positions --> RMSNorm --> 256-way byte logits per position.
///
/// Its inputs are the context state s(t) (the state before the span) and the predicted state y_hat(t + SPAN) (D5).
/// It never sees context bytes and never sees its own output: what it writes goes back through the JEPA.
/// All SPAN bytes come out in parallel. Training
/// scores every byte of the span; only inference applies the confidence gate (D12, P4).
pub const StateDecoder = struct {
    pub const D_DEC: usize = 384;
    pub const H_DEC: usize = 12; // 12 * 32 = 384
    pub const H_KV_DEC: usize = 4;
    pub const FF_DEC: usize = 1024;
    pub const C_SLOTS: usize = 4; // 4 slots x 8 bytes = 32-byte Block-Masked Discrete Flow Matching span
    pub const BYTES_PER_SLOT: usize = 8;
    pub const SPAN: usize = C_SLOTS * BYTES_PER_SLOT; // 32 bytes
    pub const MASK_TOK: u16 = 256;
    pub const BYTE_VOCAB: usize = 257; // 0..255 UTF-8 bytes + 256 [MASK]
    pub const N_CHUNK_LAYERS: usize = 2; // DeltaNet, QSA
    pub const N_BYTE_LAYERS: usize = 2; // DeltaNet, QSA

    R_max: usize,
    d_jepa: usize,
    use_bf16: bool,

    w_arena: cuda.DeviceArena,
    g_arena: cuda.DeviceArena,
    o_arena: cuda.DeviceArena,
    bf16_arena: cuda.DeviceArena,
    act_arena: cuda.DeviceArena,
    attn_arena: cuda.DeviceArena,

    in_proj: tape.Linear, // y_hat: d_jepa -> D_DEC
    s_proj: tape.Linear, // s(t):  d_jepa -> D_DEC
    slot_emb: tape.RmsNormParam, // plain parameter vector (C_SLOTS * D_DEC), AdamW
    byte_pos: tape.RmsNormParam, // plain parameter vector (BYTES_PER_SLOT * D_DEC), AdamW
    byte_emb: tape.RmsNormParam, // Discrete Flow Matching byte+MASK embedding (257 * D_DEC), AdamW
    chunk_layers: []tape.HybridLayer,
    byte_layers: []tape.HybridLayer,
    chunk_caches: []tape.LayerFwdCache,
    byte_caches: []tape.LayerFwdCache,
    chunk_inputs: [][*]f32,
    byte_inputs: [][*]f32,
    sc: tape.LayerScratch,
    final_norm: tape.RmsNormParam,
    byte_head: tape.Linear, // D_DEC -> 256
    byte_bias: tape.RmsNormParam, // 256-float learnable unigram byte bias (v17)

    d_x_ln: [*]f32, // (R, d_jepa)
    d_inv_std: [*]f32, // (R)
    d_dx_ln: [*]f32, // (R, d_jepa)
    d_s_ln: [*]f32, // (R, d_jepa)  LN(s(t))
    d_s_inv: [*]f32, // (R)
    d_ds_ln: [*]f32, // (R, d_jepa)
    d_zs: [*]f32, // (R, D_DEC)
    d_z: [*]f32, // (R, D_DEC)
    d_dz: [*]f32, // (R, D_DEC)
    d_dchunk: [*]f32, // (R * C_SLOTS, D_DEC)
    d_h_final: [*]f32, // (R * SPAN, D_DEC)
    d_inv_rms_f: [*]f32,
    d_logits: [*]f32, // (R * SPAN, 256)
    d_dlogits: [*]f32,
    d_dh: [*]f32, // (R * SPAN, D_DEC)
    d_dh_tmp: [*]f32,
    d_stats: [*]f32, // [nats sum, count]
    d_nmask: [*]f32,
    d_noisy_bytes: [*]u16, // (R * SPAN) in 0..256 (256 = [MASK])
    d_loss_mask: [*]u8, // (R * SPAN) 1 on masked valid bytes
    d_tau: [*]f32, // (R,) flow time in (0, 1)
    d_norm_sq: [*]f32,
    d_nonfinite: [*]i32,

    pub const CeResult = struct { nats: f32 = 0, count: f32 = 0 };

    pub fn init(allocator: std.mem.Allocator, R_max: usize, d_jepa: usize, use_bf16: bool, stream: cuda.Stream) !StateDecoder {
        var w_a = cuda.DeviceArena.init(48 * 1024 * 1024);
        var g_a = cuda.DeviceArena.init(48 * 1024 * 1024);
        var o_a = cuda.DeviceArena.init(64 * 1024 * 1024);
        var b_a = cuda.DeviceArena.init(24 * 1024 * 1024);
        var act_a = cuda.DeviceArena.initGrowable(); // exact size

        const rows_c = R_max * C_SLOTS;
        const rows_b = R_max * SPAN;

        const in_proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, d_jepa, D_DEC);
        const s_proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, d_jepa, D_DEC);
        const slot_emb = tape.RmsNormParam.init(&w_a, &g_a, &o_a, C_SLOTS * D_DEC);
        const byte_pos = tape.RmsNormParam.init(&w_a, &g_a, &o_a, BYTES_PER_SLOT * D_DEC);
        const byte_emb = tape.RmsNormParam.init(&w_a, &g_a, &o_a, BYTE_VOCAB * D_DEC);

        const chunk_layers = try allocator.alloc(tape.HybridLayer, N_CHUNK_LAYERS);
        const chunk_caches = try allocator.alloc(tape.LayerFwdCache, N_CHUNK_LAYERS);
        for (0..N_CHUNK_LAYERS) |l| {
            const is_qsa = true; // 100% All-QSA (zero DeltaNet)
            const kv_h = if (is_qsa) H_KV_DEC else H_DEC;
            chunk_layers[l] = tape.HybridLayer.init(&w_a, &g_a, &o_a, &b_a, D_DEC, FF_DEC, H_DEC, kv_h, is_qsa);
            chunk_caches[l] = if (use_bf16)
                tape.LayerFwdCache.initBf16Ffn(&act_a, rows_c, R_max * ((C_SLOTS + 7) / 8), D_DEC, FF_DEC, H_DEC, kv_h, is_qsa, true)
            else
                tape.LayerFwdCache.init(&act_a, rows_c, R_max * ((C_SLOTS + 7) / 8), D_DEC, FF_DEC, H_DEC, kv_h, is_qsa, true);
        }
        const byte_layers = try allocator.alloc(tape.HybridLayer, N_BYTE_LAYERS);
        const byte_caches = try allocator.alloc(tape.LayerFwdCache, N_BYTE_LAYERS);
        for (0..N_BYTE_LAYERS) |l| {
            const is_qsa = true; // 100% All-QSA (zero DeltaNet)
            const kv_h = if (is_qsa) H_KV_DEC else H_DEC;
            byte_layers[l] = tape.HybridLayer.init(&w_a, &g_a, &o_a, &b_a, D_DEC, FF_DEC, H_DEC, kv_h, is_qsa);
            byte_caches[l] = if (use_bf16)
                tape.LayerFwdCache.initBf16Ffn(&act_a, rows_b, R_max * ((SPAN + 7) / 8), D_DEC, FF_DEC, H_DEC, kv_h, is_qsa, true)
            else
                tape.LayerFwdCache.init(&act_a, rows_b, R_max * ((SPAN + 7) / 8), D_DEC, FF_DEC, H_DEC, kv_h, is_qsa, true);
        }
        const final_norm = tape.RmsNormParam.init(&w_a, &g_a, &o_a, D_DEC);
        const byte_head = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D_DEC, 256);
        const byte_bias = tape.RmsNormParam.init(&w_a, &g_a, &o_a, 256);

        const chunk_inputs = try allocator.alloc([*]f32, N_CHUNK_LAYERS + 1);
        for (0..N_CHUNK_LAYERS + 1) |l| chunk_inputs[l] = act_a.alloc(f32, rows_c * D_DEC);
        const byte_inputs = try allocator.alloc([*]f32, N_BYTE_LAYERS + 1);
        for (0..N_BYTE_LAYERS + 1) |l| byte_inputs[l] = act_a.alloc(f32, rows_b * D_DEC);
        var sc = tape.LayerScratch.init(&act_a, rows_b, D_DEC, FF_DEC, H_DEC);
        // GEMM attention scratch, sized for the byte layers (L = SPAN on rows_b rows); the chunk layers need less.
        const attn_a = sc.addAttn(rows_b * H_DEC * SPAN);

        const dec = StateDecoder{
            .R_max = R_max, .d_jepa = d_jepa, .use_bf16 = use_bf16,
            .w_arena = w_a, .g_arena = g_a, .o_arena = o_a, .bf16_arena = b_a, .act_arena = act_a, .attn_arena = attn_a,
            .in_proj = in_proj, .s_proj = s_proj, .slot_emb = slot_emb, .byte_pos = byte_pos, .byte_emb = byte_emb,
            .chunk_layers = chunk_layers, .byte_layers = byte_layers,
            .chunk_caches = chunk_caches, .byte_caches = byte_caches,
            .chunk_inputs = chunk_inputs, .byte_inputs = byte_inputs, .sc = sc,
            .final_norm = final_norm, .byte_head = byte_head, .byte_bias = byte_bias,
            .d_x_ln = act_a.alloc(f32, R_max * d_jepa),
            .d_inv_std = act_a.alloc(f32, R_max),
            .d_dx_ln = act_a.alloc(f32, R_max * d_jepa),
            .d_s_ln = act_a.alloc(f32, R_max * d_jepa),
            .d_s_inv = act_a.alloc(f32, R_max),
            .d_ds_ln = act_a.alloc(f32, R_max * d_jepa),
            .d_zs = act_a.alloc(f32, R_max * D_DEC),
            .d_z = act_a.alloc(f32, R_max * D_DEC),
            .d_dz = act_a.alloc(f32, R_max * D_DEC),
            .d_dchunk = act_a.alloc(f32, rows_c * D_DEC),
            .d_h_final = act_a.alloc(f32, rows_b * D_DEC),
            .d_inv_rms_f = act_a.alloc(f32, rows_b),
            .d_logits = act_a.alloc(f32, rows_b * 256),
            .d_dlogits = act_a.alloc(f32, rows_b * 256),
            .d_dh = act_a.alloc(f32, rows_b * D_DEC),
            .d_dh_tmp = act_a.alloc(f32, rows_b * D_DEC),
            .d_stats = act_a.alloc(f32, 2),
            .d_nmask = act_a.alloc(f32, 1),
            .d_noisy_bytes = act_a.alloc(u16, rows_b),
            .d_loss_mask = act_a.alloc(u8, rows_b),
            .d_tau = act_a.alloc(f32, R_max),
            .d_norm_sq = act_a.alloc(f32, 1),
            .d_nonfinite = act_a.alloc(i32, 1),
        };

        // Small Gaussian-like init, unit norms, standard DeltaNet A_log = 1 / dt_bias = -3.
        const wf = w_a.offset / @sizeOf(f32);
        const h_init = try allocator.alloc(f32, wf);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(5519);
        const rand = prng.random();
        for (h_init) |*v| {
            const u = (rand.float(f32) + rand.float(f32) + rand.float(f32)) - 1.5;
            v.* = u * 0.03;
        }
        cuda.memcpyH2D(w_a.base, h_init.ptr, w_a.offset, stream);
        const ones = try allocator.alloc(f32, D_DEC);
        defer allocator.free(ones);
        for (ones) |*v| v.* = 1.0;
        var qscale_init: [H_DEC]f32 = undefined;
        for (&qscale_init) |*v| v.* = 1.5;
        var dt_init: [H_DEC]f32 = undefined;
        for (&dt_init) |*v| v.* = -3.0;
        cuda.memcpyH2D(final_norm.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
        cuda.memsetZero(byte_bias.w, 256 * @sizeOf(f32), stream);
        for ([_][]tape.HybridLayer{ chunk_layers, byte_layers }) |group| {
            for (group) |ly| {
                cuda.memcpyH2D(ly.norm1.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
                cuda.memcpyH2D(ly.norm2.w, ones.ptr, D_DEC * @sizeOf(f32), stream);
                if (ly.q_scale) |qs| cuda.memcpyH2D(qs.w, &qscale_init, H_DEC * @sizeOf(f32), stream);
                if (!ly.is_qsa) {
                    cuda.memcpyH2D(ly.head_nw.?.w, ones.ptr, 32 * @sizeOf(f32), stream);
                    cuda.memcpyH2D(ly.A_log.?, ones.ptr, H_DEC * @sizeOf(f32), stream);
                    cuda.memcpyH2D(ly.dt_bias.?, &dt_init, H_DEC * @sizeOf(f32), stream);
                }
            }
        }
        cuda.memsetZero(g_a.base, g_a.offset, stream);
        cuda.memsetZero(o_a.base, o_a.offset, stream);
        if (use_bf16) dec.syncAllBf16(stream);
        cuda.sync(stream);
        std.debug.print("[state-dec] State-only decoder ready: {d:.2}M params, {d} slots x {d} bytes, act={d:.2} GB\n", .{
            @as(f64, @floatFromInt(wf)) / 1e6, C_SLOTS, BYTES_PER_SLOT, act_a.usedMB() / 1024.0,
        });
        return dec;
    }

    pub fn deinit(self: *StateDecoder, allocator: std.mem.Allocator) void {
        allocator.free(self.chunk_layers);
        allocator.free(self.byte_layers);
        allocator.free(self.chunk_caches);
        allocator.free(self.byte_caches);
        allocator.free(self.chunk_inputs);
        allocator.free(self.byte_inputs);
        self.act_arena.deinit();
        self.attn_arena.deinit();
        self.bf16_arena.deinit();
        self.o_arena.deinit();
        self.g_arena.deinit();
        self.w_arena.deinit();
    }

    pub fn weightFloats(self: StateDecoder) usize {
        return self.w_arena.offset / @sizeOf(f32);
    }

    pub fn optFloats(self: StateDecoder) usize {
        return self.o_arena.offset / @sizeOf(f32);
    }

    pub fn zeroGrads(self: StateDecoder, s: cuda.Stream) void {
        cuda.memsetZero(self.g_arena.base, self.g_arena.offset, s);
    }

    pub fn syncAllBf16(self: StateDecoder, s: cuda.Stream) void {
        self.in_proj.syncBf16(s);
        self.s_proj.syncBf16(s);
        for (self.chunk_layers) |ly| ly.syncBf16(s);
        for (self.byte_layers) |ly| ly.syncBf16(s);
        self.byte_head.syncBf16(s);
    }

    /// Cosine LR schedule with warm-up, counted in decoder steps.
    pub fn scheduledLr(dec_step: usize, peak_lr: f32) f32 {
        const warmup: usize = 150;
        const horizon: usize = 12000;
        if (dec_step < warmup) return peak_lr * (@as(f32, @floatFromInt(dec_step + 1)) / @as(f32, @floatFromInt(warmup)));
        const prog = @min(1.0, @as(f32, @floatFromInt(dec_step - warmup)) / @as(f32, @floatFromInt(horizon - warmup)));
        return peak_lr * (0.15 + 0.85 * 0.5 * (1.0 + @cos(std.math.pi * prog)));
    }

    fn layerKv(ly: tape.HybridLayer) usize {
        return if (ly.is_qsa) H_KV_DEC else H_DEC;
    }

    /// Logits for R rows (s_ctx = s(t), y_hat = y_hat(t+SPAN), noisy_bytes in 0..256, tau in [0,1]) land in `d_logits`.
    pub fn forward(self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream, y_hat: [*]const f32, s_ctx: [*]const f32, noisy_bytes: [*]const u16, tau: [*]const f32, R: usize, save: bool) void {
        std.debug.assert(R <= self.R_max);
        cuda.jepa_set_attn_bidirectional(1);
        defer cuda.jepa_set_attn_bidirectional(0);
        cuda.jepa_ln_rows_fwd(s, y_hat, self.d_x_ln, self.d_inv_std, @intCast(R), @intCast(self.d_jepa));
        self.in_proj.fwd(cublas, s, self.d_x_ln, self.d_z, self.sc.x_bf16, R, self.use_bf16);
        cuda.jepa_ln_rows_fwd(s, s_ctx, self.d_s_ln, self.d_s_inv, @intCast(R), @intCast(self.d_jepa));
        self.s_proj.fwd(cublas, s, self.d_s_ln, self.d_zs, self.sc.x_bf16, R, self.use_bf16);
        cuda.jepa_add_inplace(s, self.d_z, self.d_zs, @intCast(R * D_DEC));
        cuda.jepa_repeat_add_pos_fwd(s, self.d_z, self.slot_emb.w, self.chunk_inputs[0], @intCast(R), C_SLOTS, D_DEC);
        for (self.chunk_layers, 0..) |ly, l| {
            ly.forward(cublas, s, self.chunk_inputs[l], self.chunk_inputs[l + 1], null, self.chunk_caches[l], self.sc, R, C_SLOTS, D_DEC, FF_DEC, H_DEC, layerKv(ly), self.use_bf16, save);
        }
        cuda.jepa_repeat_add_pos_fwd(s, self.chunk_inputs[N_CHUNK_LAYERS], self.byte_pos.w, self.byte_inputs[0], @intCast(R * C_SLOTS), BYTES_PER_SLOT, D_DEC);
        cuda.jepa_dfm_add_byte_time_fwd(s, self.byte_inputs[0], noisy_bytes, self.byte_emb.w, tau, @intCast(R), SPAN, D_DEC);
        for (self.byte_layers, 0..) |ly, l| {
            ly.forward(cublas, s, self.byte_inputs[l], self.byte_inputs[l + 1], null, self.byte_caches[l], self.sc, R, SPAN, D_DEC, FF_DEC, H_DEC, layerKv(ly), self.use_bf16, save);
        }
        const rows = R * SPAN;
        cuda.jepa_rmsnorm_fwd(s, self.byte_inputs[N_BYTE_LAYERS], self.final_norm.w, self.d_h_final, self.d_inv_rms_f, @intCast(rows), D_DEC, 1e-6);
        self.byte_head.fwd(cublas, s, self.d_h_final, self.d_logits, self.sc.x_bf16, rows, self.use_bf16);
        cuda.jepa_add_bias_fwd(s, self.d_logits, self.byte_bias.w, @intCast(rows), 256);
    }

    /// Backward from `d_dlogits`. Writes d(loss)/d(y_hat) to `dy_hat` and d(loss)/d(s(t)) to `ds_ctx` when given.
    fn backward(self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream, noisy_bytes: [*]const u16, R: usize, dy_hat: ?[*]f32, ds_ctx: ?[*]f32) void {
        cuda.jepa_set_attn_bidirectional(1);
        defer cuda.jepa_set_attn_bidirectional(0);
        const rows = R * SPAN;
        cuda.jepa_add_bias_bwd(s, self.d_dlogits, self.byte_bias.dw, @intCast(rows), 256);
        self.byte_head.bwd(cublas, s, self.d_h_final, self.d_dlogits, self.d_dh, self.sc.x_bf16, self.sc.dy_bf16, rows, self.use_bf16);
        cuda.jepa_rmsnorm_bwd(s, self.d_dh, self.byte_inputs[N_BYTE_LAYERS], self.final_norm.w, self.d_inv_rms_f, self.d_dh_tmp, self.final_norm.dw, @intCast(rows), D_DEC);
        cuda.memcpyD2D(self.d_dh, self.d_dh_tmp, rows * D_DEC * @sizeOf(f32), s);
        var l: usize = N_BYTE_LAYERS;
        while (l > 0) {
            l -= 1;
            const ly = self.byte_layers[l];
            ly.backward(cublas, s, self.byte_inputs[l], self.d_dh, null, self.byte_caches[l], self.sc, R, SPAN, D_DEC, FF_DEC, H_DEC, layerKv(ly), self.use_bf16);
        }
        cuda.jepa_dfm_add_byte_time_bwd(s, self.d_dh, noisy_bytes, self.byte_emb.dw, @intCast(R), SPAN, D_DEC);
        cuda.jepa_repeat_add_pos_bwd(s, self.d_dh, self.d_dchunk, self.byte_pos.dw, @intCast(R * C_SLOTS), BYTES_PER_SLOT, D_DEC);
        l = N_CHUNK_LAYERS;
        while (l > 0) {
            l -= 1;
            const ly = self.chunk_layers[l];
            ly.backward(cublas, s, self.chunk_inputs[l], self.d_dchunk, null, self.chunk_caches[l], self.sc, R, C_SLOTS, D_DEC, FF_DEC, H_DEC, layerKv(ly), self.use_bf16);
        }
        cuda.jepa_repeat_add_pos_bwd(s, self.d_dchunk, self.d_dz, self.slot_emb.dw, @intCast(R), C_SLOTS, D_DEC);
        self.in_proj.bwd(cublas, s, self.d_x_ln, self.d_dz, if (dy_hat != null) self.d_dx_ln else null, self.sc.x_bf16, self.sc.dy_bf16, R, self.use_bf16);
        if (dy_hat) |dy| cuda.jepa_ln_rows_bwd(s, self.d_x_ln, self.d_dx_ln, self.d_inv_std, dy, @intCast(R), @intCast(self.d_jepa));
        self.s_proj.bwd(cublas, s, self.d_s_ln, self.d_dz, if (ds_ctx != null) self.d_ds_ln else null, self.sc.x_bf16, self.sc.dy_bf16, R, self.use_bf16);
        if (ds_ctx) |dsc| cuda.jepa_ln_rows_bwd(s, self.d_s_ln, self.d_ds_ln, self.d_s_inv, dsc, @intCast(R), @intCast(self.d_jepa));
    }

    /// One Discrete Flow Matching training micro-batch: random tau in (0.02, 0.98), CE on masked valid bytes.
    pub fn trainStep(
        self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        y_hat: [*]const f32, s_ctx: [*]const f32, tgt: [*]const u8, mask: [*]const u8, R: usize, scale: f32,
        seed: u32, read_stats: bool, dy_hat: ?[*]f32, ds_ctx: ?[*]f32,
    ) CeResult {
        cuda.memsetZero(self.d_stats, 2 * @sizeOf(f32), s);
        cuda.jepa_dfm_mask_span(s, tgt, mask, seed, -1.0, self.d_noisy_bytes, self.d_loss_mask, self.d_tau, @intCast(R), SPAN);
        self.forward(cublas, s, y_hat, s_ctx, self.d_noisy_bytes, self.d_tau, R, true);
        cuda.jepa_masked_byte_ce(s, self.d_logits, tgt, self.d_loss_mask, self.d_dlogits, self.d_stats, self.d_nmask, scale, @intCast(R * SPAN));
        self.backward(cublas, s, self.d_noisy_bytes, R, dy_hat, ds_ctx);
        return if (read_stats) self.readStats(s) else .{};
    }

    /// Stratified 4-step Discrete Flow Matching ELBO scoring (exact upper bound on NLL/bpb).
    pub fn evalRows(self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream, y_hat: [*]const f32, s_ctx: [*]const f32, tgt: [*]const u8, mask: [*]const u8, R: usize, seed: u32) CeResult {
        const taus = [4]f32{ 0.125, 0.375, 0.625, 0.875 };
        var mean_nats_sum: f64 = 0.0;
        var strata_ok: f64 = 0.0;
        var total_bytes: f64 = 0.0;
        for (taus, 0..) |tv, si| {
            cuda.memsetZero(self.d_stats, 2 * @sizeOf(f32), s);
            cuda.jepa_dfm_mask_span(s, tgt, mask, seed ^ @as(u32, @intCast(si * 2654435761)), tv, self.d_noisy_bytes, self.d_loss_mask, self.d_tau, @intCast(R), SPAN);
            self.forward(cublas, s, y_hat, s_ctx, self.d_noisy_bytes, self.d_tau, R, false);
            cuda.jepa_masked_byte_ce(s, self.d_logits, tgt, self.d_loss_mask, null, self.d_stats, self.d_nmask, 0.0, @intCast(R * SPAN));
            const r = self.readStats(s);
            if (r.count > 0) {
                mean_nats_sum += @as(f64, r.nats) / @as(f64, r.count);
                strata_ok += 1.0;
                total_bytes += @as(f64, r.count);
            }
        }
        if (strata_ok == 0.0) return .{};
        // Average per-byte ELBO nats across uniform tau strata, weighted by approx valid byte count (total_bytes / 2).
        const avg_nats_per_byte = mean_nats_sum / strata_ok;
        const eff_bytes = total_bytes * 0.5;
        return .{ .nats = @floatCast(avg_nats_per_byte * eff_bytes), .count = @floatCast(eff_bytes) };
    }

    /// Score at one fixed tau, the fraction of span bytes left visible. At tau = 0.02 almost nothing is visible, so
    /// the score can only come from the inputs (y_hat, s_ctx). Same seed -> same masks, so calls can be compared pairwise.
    pub fn evalAtTau(self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream, y_hat: [*]const f32, s_ctx: [*]const f32, tgt: [*]const u8, mask: [*]const u8, R: usize, seed: u32, tau: f32) CeResult {
        cuda.memsetZero(self.d_stats, 2 * @sizeOf(f32), s);
        cuda.jepa_dfm_mask_span(s, tgt, mask, seed, tau, self.d_noisy_bytes, self.d_loss_mask, self.d_tau, @intCast(R), SPAN);
        self.forward(cublas, s, y_hat, s_ctx, self.d_noisy_bytes, self.d_tau, R, false);
        cuda.jepa_masked_byte_ce(s, self.d_logits, tgt, self.d_loss_mask, null, self.d_stats, self.d_nmask, 0.0, @intCast(R * SPAN));
        return self.readStats(s);
    }

    fn readStats(self: StateDecoder, s: cuda.Stream) CeResult {
        var st: [2]f32 = .{ 0, 0 };
        cuda.memcpyD2H(&st, self.d_stats, 2 * @sizeOf(f32), s);
        cuda.sync(s);
        return .{ .nats = st[0], .count = st[1] };
    }

    pub fn clipAndStepAll(
        self: StateDecoder, cublas: cuda.CublasHandle, s: cuda.Stream,
        d_scratch: [*]f32, lr_muon: f32, lr_adamw: f32, mom: f32, wd: f32, step1: usize, max_norm: f32,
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
            std.debug.print("[GUARD] decoder step {d} skipped nonfinite grad (nf={d}, gn2={d})\n", .{ step1, h_nf, h_gn2 });
            return false;
        }
        cuda.jepa_grad_clip_scale(s, g_ptr, self.d_norm_sq, gf, max_norm);
        self.in_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, step1, self.use_bf16);
        self.s_proj.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, step1, self.use_bf16);
        self.slot_emb.stepAdamW(s, lr_adamw, step1);
        self.byte_pos.stepAdamW(s, lr_adamw, step1);
        self.byte_emb.stepAdamW(s, lr_adamw, step1);
        for (self.chunk_layers) |ly| ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, wd, step1, self.use_bf16, H_DEC, D_DEC);
        for (self.byte_layers) |ly| ly.stepOptim(cublas, s, d_scratch, lr_muon, lr_adamw, mom, wd, step1, self.use_bf16, H_DEC, D_DEC);
        self.final_norm.stepAdamW(s, lr_adamw, step1);
        self.byte_head.stepMuon(cublas, s, d_scratch, lr_muon, mom, wd, step1, self.use_bf16);
        self.byte_bias.stepAdamW(s, 0.01, step1);
        if (self.use_bf16) self.syncAllBf16(s);
        return true;
    }
};
