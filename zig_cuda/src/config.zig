pub const ModelConfig = struct {
    vocab_size: usize = 256,

    // H-Net dynamic byte front-end (Gated DeltaNet, head_dim=32 register-resident!)
    d_byte: usize = 128,
    byte_layers: usize = 2,
    byte_heads: usize = 4,
    head_dim: usize = 32,
    target_compression: f32 = 6.0,

    // Unified Qwen 4-style 3:1 causal hybrid backbone (3x Gated DeltaNet + 1x QSA)
    d_model: usize = 256,
    num_layers: usize = 8,
    num_heads: usize = 8,
    ffn_hidden: usize = 688,

    // Zero-overlap multi-block Siamese InfoNCE
    seq_len: usize = 512,
    num_blocks: usize = 4,
    batch_size: usize = 64, // RTX 3090 (24 GB) easily fits bs=64 directly with zero grad_accum!
    temp: f32 = 0.10,
    cosine_weight: f32 = 0.15,

    // Optimization (Muon on 2D hidden matrices + AdamW on embeddings/norms/gates)
    muon_lr: f32 = 0.008,
    adamw_lr: f32 = 3e-4,
    steps: usize = 3000,

    pub fn blockLen(self: ModelConfig) usize {
        return self.seq_len / self.num_blocks;
    }

    pub fn kCap(self: ModelConfig) usize {
        // Fixed upper bound on chunks per sequence (zero dynamic reallocation per step)
        return self.seq_len / 2;
    }

    /// Preset for scaled RTX 3090 24 GB run (~45M params, 1024B context, 8 blocks = 28 pairs/seq!)
    pub fn rtx3090Scaled() ModelConfig {
        return .{
            .d_byte = 128,
            .byte_layers = 2,
            .byte_heads = 4,
            .d_model = 512,
            .num_layers = 12,
            .num_heads = 16,
            .ffn_hidden = 1376,
            .seq_len = 1024,
            .num_blocks = 8,
            .batch_size = 32,
            .steps = 10000,
        };
    }
};
