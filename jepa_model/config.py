from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ModelConfig:
    """v0.1 Small Stability Prototype configuration (~10-15M parameters)."""

    # Raw UTF-8 byte interface
    vocab_size: int = 256

    # H-Net dynamic byte front-end (E_byte)
    d_byte: int = 128
    byte_num_layers: int = 2
    byte_num_heads: int = 4
    byte_head_dim: int = 32
    conv_kernel_size: int = 4
    target_compression_ratio: float = 6.0
    byte_chunk_size: int = 64  # WY chunk size for byte-level Gated DeltaNet

    # Unified Qwen 4-style 3:1 causal hybrid backbone (T_theta)
    d_model: int = 256
    num_layers: int = 8  # 2 repeating [3x Gated DeltaNet + 1x QSA] blocks
    num_heads: int = 8
    num_kv_heads: int = 4  # GQA for QSA layers
    head_dim: int = 32
    ffn_hidden: int = 688  # Dense SwiGLU (~8/3 * d_model, multiple of 16)
    backbone_chunk_size: int = 32  # WY chunk size for concept-level Gated DeltaNet
    qsa_block_size: int = 4  # Block-4 pooling indexer for Qwen Sparse Attention
    qsa_top_blocks: int = 32  # Active sparse blocks (exact GQA when K <= qsa_block_size * qsa_top_blocks)
    rope_theta: float = 10000.0

    # Multi-block zero-overlap JEPA structure
    num_blocks: int = 4  # Split seq_len into M non-overlapping blocks (e.g. 4 x 128 bytes)
    use_ema_target: bool = False  # False = Siamese zero-lag (InfoNCE prevents collapse with zero lag)
    temp_init: float = 0.10
    temp_min: float = 0.04
    temp_max: float = 0.25

    # Multi-horizon residual prediction head
    horizon_emb_dim: int = 64
    horizon_hidden_dim: int = 512

    # Upside-Down NCM byte renderer (Phase 2 / online stop-grad probe)
    ncm_num_layers: int = 2

    # Numerical hygiene
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        assert self.num_layers % 4 == 0, "num_layers must be a multiple of 4 for 3:1 hybrid pattern"
        assert self.byte_num_heads * self.byte_head_dim == self.d_byte
        assert self.num_heads * self.head_dim == self.d_model
        assert self.num_heads % self.num_kv_heads == 0


@dataclass
class TrainConfig:
    """Phase 1 stability test training & monitoring hyperparameters (T4-friendly)."""

    # Dataset
    dataset: str = "codeparrot"  # "codeparrot", "stack-smol-xs", or "stdlib"
    seq_len_bytes: int = 512
    batch_size: int = 16
    grad_accum_steps: int = 2

    # Optimization
    total_steps: int = 3000
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 150
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    use_amp_fp16: bool = True  # T4 native fp16 + GradScaler (never bf16 on T4)

    # EMA target schedule
    ema_decay_start: float = 0.99
    ema_decay_end: float = 0.999

    # Multi-block zero-overlap InfoNCE + light anti-collapse floor (no over-whitening!)
    cosine_loss_weight: float = 0.15
    vicreg_var_weight: float = 0.10
    vicreg_cov_weight: float = 0.005

    # H-Net router compression ratio loss
    router_ratio_weight: float = 0.5

    # Online stop-grad NCM probe (zero gradients into JEPA core)
    enable_ncm_probe: bool = True
    ncm_probe_lr: float = 1e-3

    # Logging & checkpointing
    wandb_project: str = "byte-text-jepa-stability"
    wandb_run_name: str = ""
    wandb_mode: str = "online"  # "online", "offline", or "disabled"
    log_every: int = 10
    diag_every: int = 50
    viz_every: int = 250
    save_every: int = 1000
    output_dir: str = "./checkpoints"
    seed: int = 42
