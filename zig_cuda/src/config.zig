const std = @import("std");

pub const TrainStage = enum {
    jepa,
    ncm_rvq,
    ncm_gen,
    all,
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

    // Zero-overlap multi-block Siamese InfoNCE + light VICReg floor
    seq_len: usize = 2048,
    num_blocks: usize = 16, // 16 x 128B blocks -> 1n, 2n, 4n, 8n (128B..1024B) zero-overlap!
    batch_size: usize = 16, // 16 x 8 grad_accum = 128 docs/step (262 KB/step)
    grad_accum: usize = 8,
    temp: f32 = 0.10,
    cosine_weight: f32 = 0.15,
    vicreg_var_weight: f32 = 0.10,
    vicreg_cov_weight: f32 = 0.015,
    ratio_loss_weight: f32 = 0.30,
    ema_decay: f32 = 0.992,
    ncm_grad_weight: f32 = 0.35, // joint-grad flow from concurrent NCM -> JEPA backbone (hot-swappable!)

    // =========================================================================
    // Phase 2: Scaled-Up Multiscale NCM Decoder (~70.5M params, ~12x v0.1!)
    //   Combined system: 122.2M JEPA + 70.5M NCM = ~192.7M params
    // =========================================================================
    // Stage 2A: 4-Scale Residual VQ-VAE (strides = 16, 8, 4, 1)
    d_vae: usize = 512,
    rvq_codebook_size: usize = 2048,
    rvq_num_scales: usize = 4,
    rvq_strides: [4]usize = .{ 16, 8, 4, 1 },
    rvq_ema_decay: f32 = 0.99,
    rvq_commit_weight: f32 = 0.25,
    rvq_steps: usize = 8000,

    // Stage 2B: 10-Layer Block-Causal Next-Scale Parallel Transformer
    d_ncm: usize = 768,
    ncm_layers: usize = 10,
    ncm_heads: usize = 24, // 24 * 32 = 768
    ncm_kv_heads: usize = 8, // 3:1 GQA
    ncm_ffn_hidden: usize = 2048,
    ncm_steps: usize = 20000,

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
    keep_ckpts: usize = 3,

    pub fn blockLen(self: ModelConfig) usize {
        return self.seq_len / self.num_blocks;
    }

    pub fn kCap(self: ModelConfig) usize {
        // ~6 B/c -> ~171 chunks for 1024B (cap 208), ~341 for 2048B (cap 416); mult of 4!
        if (self.seq_len == 1024) return 208;
        if (self.seq_len == 2048) return 416;
        return @max(64, self.seq_len / 4);
    }

    pub fn kTgt(self: ModelConfig) usize {
        // Each 128B future block at ~6 B/c is ~21 chunks; 32 gives +50% headroom (cuts target FLOPs 2x!)
        return @max(24, self.blockLen() / 4);
    }

    pub fn ncmTotalScaleTokens(self: ModelConfig) usize {
        var total: usize = 0;
        for (0..self.rvq_num_scales) |s| {
            total += self.seq_len / self.rvq_strides[s];
        }
        return total;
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

        const horizon = 2 * self.d_model * self.ffn_hidden + self.num_blocks * self.d_model;
        return emb + byte_total + backbone + horizon;
    }

    pub fn paramCountNcm(self: ModelConfig) usize {
        // Stage 2A RVQ-VAE: encoder + decoder conv stacks + 4 codebooks + byte head
        const rvq_codebooks = self.rvq_num_scales * self.rvq_codebook_size * self.d_vae;
        const rvq_convs = 16 * self.d_vae * self.d_vae * 3 + self.vocab_size * self.d_vae * 2;
        const rvq_total = rvq_codebooks + rvq_convs;

        // Stage 2B Next-Scale Parallel Transformer
        const ncm_ffn = 3 * self.d_ncm * self.ncm_ffn_hidden;
        const ncm_attn = self.d_ncm * (2 * self.d_ncm + 2 * self.ncm_kv_heads * self.head_dim);
        const ncm_heads = 2 * self.rvq_codebook_size * self.d_ncm + self.d_model * self.d_ncm;
        const gen_total = self.ncm_layers * (ncm_attn + ncm_ffn) + ncm_heads;

        return rvq_total + gen_total;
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

    /// Default 190M RTX 3090 full run (~122M JEPA + ~70M NCM = ~192M total)
    pub fn rtx3090Full190M() ModelConfig {
        return .{};
    }

    /// Leaner 140M preset (12L d=768 JEPA ~94M + 8L d=768 NCM ~54M = ~148M total)
    pub fn rtx3090Medium140M() ModelConfig {
        var c = ModelConfig{};
        c.num_layers = 12;
        c.ncm_layers = 8;
        c.steps = 20000;
        c.ncm_steps = 15000;
        return c;
    }

    /// Fast smoke-test preset (8L d=256 JEPA ~7M + 4L d=256 NCM ~6M)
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
            .num_blocks = 4,
            .batch_size = 32,
            .grad_accum = 2,
            .d_vae = 256,
            .rvq_codebook_size = 512,
            .d_ncm = 256,
            .ncm_layers = 4,
            .ncm_heads = 8,
            .ncm_kv_heads = 2,
            .ncm_ffn_hidden = 688,
            .steps = 3000,
            .warmup_steps = 100,
            .rvq_steps = 1000,
            .ncm_steps = 2000,
            .muon_lr = 0.008,
        };
    }
};
