const std = @import("std");

pub const TrainStage = enum {
    jepa,
    bench,
    profile,
};

pub const ModelConfig = struct {
    // Shared byte vocabulary (raw UTF-8 bytes 0..255)
    vocab_size: usize = 256,

    // =========================================================================
    // Phase 1: Byte-Level Text-JEPA Core (~122.2M params default for RTX 3090)
    // =========================================================================
    // H-Net dynamic byte front-end (2x Gated DeltaNet, head_dim=32 register-resident)
    d_byte: usize = 256,
    byte_layers: usize = 2,
    byte_heads: usize = 8,
    head_dim: usize = 32,
    target_compression: f32 = 6.0,

    // Unified Qwen 4-style 3:1 causal hybrid backbone (4 x [3x DeltaNet + 1x QSA])
    d_model: usize = 768,
    num_layers: usize = 16,
    // D16 (owner): the backbone is split, not extended. Layers [0, enc_layers) build the world state s(t) (and, as
    // their EMA copy, the target y); layers [enc_layers, num_layers) + the horizon head are the predictor.
    // 12 / 4: three [1 QSA + 3 DeltaNet] blocks build the world, the fourth block predicts.
    enc_layers: usize = 12,
    // Architecture switch: false = 2L Byte DN + [1QSA+3DN] enc + 4L All-QSA pred;
    // true = 100% All-QSA (2L 16B-window Flash QSA bytes + All-QSA enc + 4L All-QSA pred).
    enc_all_qsa: bool = false,
    num_heads: usize = 24, // 24 * 32 = 768
    qsa_kv_heads: usize = 6, // 4:1 GQA
    ffn_hidden: usize = 2048, // multiple of 128 for Tensor Cores

    seq_len: usize = 2048,
    batch_size: usize = 32, // 32 x 4 grad_accum = 128 docs/step (262 KB/step)
    grad_accum: usize = 4,
    ratio_loss_weight: f32 = 0.05,
    // D13 (revised 2027-01-02): Document-Queue VICReg on gain-free online states x_hat (1 sampled chunk per document
    // + stop-grad FIFO queue of Q >= 1024 past documents, VR_STD_FLOOR=0.6). Variance/covariance are enforced strictly
    // across DIFFERENT documents so within-document chunks stay predictable and semantic dims can grow above std 1.0.
    vicreg_var_weight: f32 = 0.25,
    vicreg_cov_weight: f32 = 0.002,
    // Batch-centred JEPA loss: subtract the batch mean of predictions and targets before cosine (1 = on, hot-swappable).
    loss_center: f32 = 1.0,
    // Span-pooled targets: 1 = single chunk (no smearing). Hot-swappable.
    tgt_pool: u32 = 1,
    // Light shared-vector guard across documents at each chunk position (belt-and-suspenders against clock vectors).
    posmean_weight: f32 = 0.25,
    posmean_tau: f32 = 0.10,
    // Top-K LayerNormed EMA encoder layers averaged for the target y(t+n) (data2vec / DESIGN T2; 1 = final layer only).
    ema_target_layers: usize = 4,
    // Predictor runs faster than encoder (BYOL/DirectPred) so it stays converged to the EMA target; hot-swappable.
    pred_lr_mult: f32 = 4.0,
    ema_decay: f32 = 0.999, // slow EMA target: cosine ramp 0.996 -> 0.999 over 5k steps after startup warmup
    // D11: scales the decoder's gradient into the JEPA (predictor + encoder). 0 = stop-gradient (default).
    dec_grad_weight: f32 = 0.0,
    recon_weight: f32 = 0.0, // T3: weight of the reconstruction head's s(t) gradient (rebuild the SPAN bytes just read); 0 = off
    // Dense per-chunk LLM-JEPA anchor: single linear readout s(k) -> next 8B on ALL K chunks, strictly
    // norm-capped at <= lm_max_ratio * ||ds_jepa|| (when lm_min_ratio >= 0, cosine-anneals to lm_min_ratio over
    // steps 300..700 — set lm_min_ratio=0.0 for bootstrap-only -> 100% pure JEPA!). 0 = off.
    lm_anchor_weight: f32 = 0.0,
    lm_max_ratio: f32 = 0.50,
    lm_min_ratio: f32 = -1.0,

    // D8/D9/P5 swept targets: short-horizon bootstrap curriculum (n_min=6..n_max=32 bytes = ~1..5 chunks, minimal
    // byte-offset phase drift!). Both n_min and n_max are hot-swappable in live_config.kv to widen 32->128->512->1024.
    ctx_lo: usize = 256, // contexts are router chunk ends in [ctx_lo, ctx_hi] (bytes)
    ctx_hi: usize = 1024,
    n_min: usize = 6, // horizon floor (bytes): ~1 chunk ahead
    n_max: usize = 32, // horizon cap (bytes): short-horizon bootstrap (~5 chunks), widen live via live_config.kv!
    ctx_per_row: usize = 4, // D16: context cutoffs t per window (4 on 190m, 8 on small -> 4x denser JEPA & decoder!)
    tgt_per_ctx: usize = 8, // D16: query tokens per cutoff (branched, each sees only s_1..s_k), horizons log-uniform in [n_min, n_max]
    horizon_amp: f32 = 0.35, // scaled sinusoidal amp

    // D5/D12 Block-Masked Discrete Flow Matching state decoder.
    dec_span: usize = 32, // bytes decoded after t via 8-step Block-Masked DFM
    dec_horizon: usize = 32, // hot-swappable horizon n passed to decoder y_hat(t + dec_horizon) (no arch/ckpt change!)
    emit_eps: f32 = 0.5, // P4: emit the longest run whose summed doubt sum(1 - p_i) stays <= emit_eps

    // =========================================================================
    // Full Training Run Schedule, Stability & Persistence
    // =========================================================================
    muon_lr: f32 = 3e-4, // RMS-matched Cautious NorMuon (0.2 * sqrt(max(in, out)) * lr -> AdamW-equivalent scale!)
    adamw_lr: f32 = 3e-4,
    weight_decay: f32 = 0.01,
    max_grad_norm: f32 = 1.0,
    steps: usize = 30000, // ~3.93 GB raw code (~1B BPE-equiv tokens)
    warmup_steps: usize = 300,
    min_lr_ratio: f32 = 0.10,
    use_bf16: bool = true,

    log_interval: usize = 10,
    eval_interval: usize = 250,
    ckpt_interval: usize = 500, // frequent Google Drive checkpoints!

    pub fn kCap(self: ModelConfig) usize {
        // ~6 B/c -> ~171 chunks for 1024B (cap 208), ~341 for 2048B (cap 416); mult of 4!
        if (self.seq_len == 1024) return 208;
        if (self.seq_len == 2048) return 416;
        return @max(64, self.seq_len / 4);
    }

    /// Predictor row length Lp (multiple of 16): holds prefix chunks up to ctx_hi plus tgt_per_ctx queries.
    pub fn predLen(self: ModelConfig) usize {
        const half = (self.kCap() / 2) / 16 * 16;
        return @min(self.kCap(), @max(@as(usize, 48), half));
    }

    pub fn paramCountJepa(self: ModelConfig) usize {
        const emb = self.vocab_size * self.d_byte;
        const byte_ffn = 3 * self.d_byte * (self.d_byte * 3);
        const byte_mix = 5 * self.d_byte * self.d_byte;
        const byte_total = self.byte_layers * (byte_mix + byte_ffn) + 2 * self.d_byte * self.d_byte + self.d_byte * self.d_model;

        const n_qsa = self.num_layers / 4;
        const n_delta = self.num_layers - n_qsa;
        const ffn = 3 * self.d_model * self.ffn_hidden;
        const delta_mix = 5 * self.d_model * self.d_model;
        const qsa_mix = self.d_model * (2 * self.d_model + 2 * self.qsa_kv_heads * self.head_dim);
        const backbone = n_delta * (delta_mix + ffn) + n_qsa * (qsa_mix + ffn);

        const horizon = 2 * self.d_model * self.ffn_hidden + 16 * self.d_model;
        return emb + byte_total + backbone + horizon;
    }

    /// Linear warmup + cosine decay schedule.
    pub fn scheduledLr(self: ModelConfig, step: usize, base_lr: f32, total_steps: usize) f32 {
        const w = @min(self.warmup_steps, total_steps / 5 + 1);
        if (step < w) {
            return base_lr * (@as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(w)));
        }
        const denom = @max(1, total_steps - w);
        const prog = @min(1.0, @as(f32, @floatFromInt(step - w)) / @as(f32, @floatFromInt(denom)));
        const cos_val = 0.5 * (1.0 + @cos(std.math.pi * prog));
        return base_lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos_val);
    }

    /// Muon momentum warmup (0.85 -> 0.95 over first 300 steps, Keller Jordan convention).
    pub fn muonMomentum(step: usize) f32 {
        const frac = @min(1.0, @as(f32, @floatFromInt(step)) / 300.0);
        return 0.85 + 0.10 * frac;
    }

    /// Default 190M preset (124M JEPA + 7.4M state decoder)
    pub fn rtx3090Full190M() ModelConfig {
        return .{};
    }

    /// Leaner preset: 12-layer backbone
    pub fn rtx3090Medium140M() ModelConfig {
        var c = ModelConfig{};
        c.num_layers = 12;
        c.enc_layers = 8; // D16: two world-building blocks, one predictor block
        c.steps = 20000;
        return c;
    }

    /// Fast smoke-test preset (8L d=256 JEPA, fits easily on local GTX 1080)
    pub fn smallSmoke() ModelConfig {
        return .{
            .d_byte = 128,
            .byte_layers = 2,
            .byte_heads = 4,
            .d_model = 256,
            .num_layers = 8,
            .enc_layers = 4, // D16: one world-building block, one predictor block
            .ema_target_layers = 2, // top 2 of 4 encoder layers averaged
            .num_heads = 8,
            .qsa_kv_heads = 2,
            .ffn_hidden = 688,
            .seq_len = 512,
            .ctx_lo = 128,
            .ctx_hi = 256,
            .ctx_per_row = 2,
            .tgt_per_ctx = 16,
            .n_min = 6,
            .n_max = 32,
            .batch_size = 32,
            .grad_accum = 2,
            .steps = 3000,
            .warmup_steps = 100,
            .muon_lr = 4e-4,
            .adamw_lr = 4e-4,
            .pred_lr_mult = 4.0,
            .ema_decay = 0.999,
        };
    }
};
