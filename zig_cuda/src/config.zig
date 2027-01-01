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
    num_heads: usize = 24, // 24 * 32 = 768
    qsa_kv_heads: usize = 6, // 4:1 GQA
    ffn_hidden: usize = 2048, // multiple of 128 for Tensor Cores

    seq_len: usize = 2048,
    batch_size: usize = 16, // 16 x 8 grad_accum = 128 docs/step (262 KB/step)
    grad_accum: usize = 8,
    ratio_loss_weight: f32 = 0.30,
    // D13 (revised 2027-01-01): VICReg on the online states s(t), all valid chunks of the micro-batch.
    // The diag run showed the online encoder collapsing first (predictor -> average target); this rules it out.
    // VICReg paper ratios (inv : var : cov = 25 : 25 : 1), with the ln-cos loss as the invariance term.
    vicreg_var_weight: f32 = 1.0,
    vicreg_cov_weight: f32 = 0.04,
    // Predictor (horizon_gate/up/down) learning rate = base LR x this. BYOL/DirectPred-style JEPAs train the
    // predictor faster than the encoder so it tracks the current encoder; hot-swappable, set from the live run.
    pred_lr_mult: f32 = 1.0,
    ema_decay: f32 = 0.992,
    // D11: scales the decoder's gradient into the JEPA (predictor + encoder). 0 = stop-gradient (default).
    dec_grad_weight: f32 = 0.0,

    // D8/D9/P5 swept targets (phase 1: horizon capped inside the window).
    ctx_lo: usize = 768, // contexts are router chunk ends in [ctx_lo, ctx_hi] (bytes)
    ctx_hi: usize = 1024,
    n_min: usize = 128, // horizon floor (bytes)
    n_max: usize = 1024, // horizon cap (bytes)
    ctx_per_row: usize = 16, // context positions sampled per window (was 4: <1% of chunks got a gradient; 16 costs ~1% step time)
    tgt_per_ctx: usize = 8, // targets per context, log-uniform in n
    horizon_amp: f32 = 1.0, // amplitude of the sinusoidal log-n horizon features

    // D5/D12 state-only decoder.
    dec_span: usize = 128, // bytes decoded from y_hat(t + dec_span)
    emit_eps: f32 = 0.5, // P4: emit the longest run whose summed doubt sum(1 - p_i) stays <= emit_eps

    // =========================================================================
    // Full Training Run Schedule, Stability & Persistence
    // =========================================================================
    muon_lr: f32 = 0.006, // slightly tuned for d=768 16L
    adamw_lr: f32 = 3e-4,
    weight_decay: f32 = 0.01,
    max_grad_norm: f32 = 1.0,
    steps: usize = 30000, // ~3.93 GB raw code (~1B BPE-equiv tokens)
    warmup_steps: usize = 1000,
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
        c.steps = 20000;
        return c;
    }

    /// Fast smoke-test preset (8L d=256 JEPA)
    pub fn smallSmoke() ModelConfig {
        return .{
            .d_byte = 128,
            .byte_layers = 2,
            .byte_heads = 4,
            .d_model = 256,
            .num_layers = 8,
            .num_heads = 8,
            .qsa_kv_heads = 2,
            .ffn_hidden = 688,
            .seq_len = 512,
            .ctx_lo = 128,
            .ctx_hi = 256,
            .n_max = 256,
            .batch_size = 32,
            .grad_accum = 2,
            .steps = 3000,
            .warmup_steps = 100,
            .muon_lr = 0.008,
        };
    }
};
