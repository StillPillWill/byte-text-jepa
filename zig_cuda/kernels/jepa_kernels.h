#ifndef JEPA_KERNELS_H
#define JEPA_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define JEPA_API __declspec(dllexport)
#else
#define JEPA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* jepa_stream_t;
typedef void* jepa_cublas_t;

/* cuBLAS handle lifecycle (RTX 3090 Ampere BF16/TF32 Tensor Cores) */
JEPA_API jepa_cublas_t jepa_cublas_create(void);
JEPA_API void jepa_cublas_destroy(jepa_cublas_t handle);

/* Row-major GEMM: C = alpha * op(A) @ op(B) + beta * C (FP32 storage, TF32/BF16 Tensor Core compute on sm_86+) */
JEPA_API int jepa_gemm_f32(
    jepa_cublas_t handle,
    jepa_stream_t stream,
    int trans_a,
    int trans_b,
    int M, int N, int K,
    float alpha,
    const float* A,
    const float* B,
    float beta,
    float* C
);

/* Fused FP32 RMSNorm (warp-reduced) */
JEPA_API void jepa_rmsnorm_fwd(
    jepa_stream_t stream,
    const float* x,
    const float* weight,
    float* out,
    float* inv_rms,
    int rows,
    int dim,
    float eps
);

JEPA_API void jepa_rmsnorm_bwd(
    jepa_stream_t stream,
    const float* dout,
    const float* x,
    const float* weight,
    const float* inv_rms,
    float* dx,
    float* dweight,
    int rows,
    int dim
);

/* Fused SwiGLU: out = silu(gate) * up */
JEPA_API void jepa_swiglu_fwd(
    jepa_stream_t stream,
    const float* gate,
    const float* up,
    float* out,
    int n
);

JEPA_API void jepa_swiglu_bwd(
    jepa_stream_t stream,
    const float* dout,
    const float* gate,
    const float* up,
    float* dgate,
    float* dup,
    int n
);

/* Fused Causal Depthwise Conv1d (kernel_size=4) + SiLU */
JEPA_API void jepa_causal_conv1d_silu_fwd(
    jepa_stream_t stream,
    const float* x,       /* (B, L, C) */
    const float* weight,  /* (C, 4) */
    const float* bias,    /* (C,) */
    float* out,           /* (B, L, C) */
    int B, int L, int C
);

JEPA_API void jepa_causal_conv1d_silu_bwd(
    jepa_stream_t stream,
    const float* dout,    /* (B, L, C) */
    const float* x,       /* (B, L, C) */
    const float* weight,  /* (C, 4) */
    const float* bias,    /* (C,) */
    float* dx,            /* (B, L, C) */
    float* dweight,       /* (C, 4) accumulated via atomicAdd */
    float* dbias,         /* (C,) accumulated via atomicAdd */
    int B, int L, int C
);

/* Fused FP32 RoPE for (B, H, L, D_h) */
JEPA_API void jepa_rope_fwd(
    jepa_stream_t stream,
    float* q,
    float* k,
    int B, int H_q, int H_kv, int L, int D_h,
    float theta
);

JEPA_API void jepa_rope_bwd(
    jepa_stream_t stream,
    float* dq,
    float* dk,
    int B, int H_q, int H_kv, int L, int D_h,
    float theta
);

/* Fused On-Chip SRAM Gated DeltaNet (head_dim == 32, 4 KB shared memory per (B, H) block!)
 * q, k, v, out: (B, H, L, 32) FP32 (k L2-normalized)
 * g: (B, H, L) FP32 log-decay <= 0
 * beta: (B, H, L) FP32 write rate in [0, 1]
 * valid_mask: optional (B, L) uint8 (1=valid, 0=pad) or NULL
 * state_ckpts: (B, H, ceil(L/32), 32, 32) FP32 checkpoints for exact SRAM backward
 */
JEPA_API void jepa_deltanet_sram_fwd(
    jepa_stream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const uint8_t* valid_mask,
    float* out,
    float* final_state,
    float* state_ckpts,
    int B, int H, int L
);

JEPA_API void jepa_deltanet_sram_bwd(
    jepa_stream_t stream,
    const float* dout,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const uint8_t* valid_mask,
    const float* state_ckpts,
    float* dq,
    float* dk,
    float* dv,
    float* dg,
    float* dbeta,
    int B, int H, int L
);

/* Fused Causal GQA / QSA Attention (head_dim == 32, online softmax in FP32) */
JEPA_API void jepa_qsa_gqa_fwd(
    jepa_stream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const uint8_t* valid_mask,
    float* out,
    float* lse,
    int B, int H_q, int H_kv, int L
);

JEPA_API void jepa_qsa_gqa_bwd(
    jepa_stream_t stream,
    const float* dout,
    const float* out,
    const float* lse,
    const float* q,
    const float* k,
    const float* v,
    const uint8_t* valid_mask,
    float* dq,
    float* dk,
    float* dv,
    int B, int H_q, int H_kv, int L
);

/* Fused H-Net Dynamic Cosine Router + Chunk-Ending Packer (zero CPU-GPU sync) */
JEPA_API void jepa_hnet_route_and_pack(
    jepa_stream_t stream,
    const float* h_byte,
    const float* router_q,
    const float* router_k,
    float* probs,
    uint8_t* bmask,
    float* packed_h,
    float* chunk_conf,
    int32_t* chunk_ends,
    uint8_t* valid_mask,
    int32_t* chunk_counts,
    int B, int L, int D_byte, int K_cap
);

/* Fused Strictly-Causal Multi-Block Pooler for Zero-Overlap JEPA */
JEPA_API void jepa_causal_block_pool(
    jepa_stream_t stream,
    const float* h_online,
    const int32_t* chunk_ends,
    const uint8_t* valid_mask,
    float* h_blocks,
    int B, int K_cap, int D, int M, int block_len
);

/* Fused Symmetric Cross-Document InfoNCE + Cosine Alignment (FP32) */
JEPA_API void jepa_infonce_fwd_bwd(
    jepa_stream_t stream,
    const float* pred,    /* (B, D) */
    const float* tgt,     /* (B, D) */
    float* dpred,         /* (B, D) */
    float* dtgt,          /* (B, D) or NULL if EMA stop-grad */
    float* out_loss,      /* scalar device float */
    float* out_acc,       /* scalar device float (top-1 retrieval accuracy) */
    int B, int D,
    float temp,
    float cosine_weight
);

/* Fused Embedding Lookup + Residual Add */
JEPA_API void jepa_embedding_fwd(
    jepa_stream_t stream,
    const uint8_t* byte_ids, /* (B, L) raw UTF-8 bytes 0..255 */
    const float* table,      /* (256, D) */
    float* out,              /* (B, L, D) */
    int N, int D
);

JEPA_API void jepa_embedding_bwd(
    jepa_stream_t stream,
    const uint8_t* byte_ids,
    const float* dout,
    float* dtable,
    int N, int D
);

/* Fused AdamW Parameter Step */
JEPA_API void jepa_adamw_step(
    jepa_stream_t stream,
    float* param,
    const float* grad,
    float* m,
    float* v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    int step
);

/* Fused Muon 5-step Quintic Newton-Schulz Orthogonalized Update (uses cuBLAS Tensor Cores) */
JEPA_API void jepa_muon_step(
    jepa_cublas_t cublas,
    jepa_stream_t stream,
    float* param,         /* (rows, cols) */
    const float* grad,    /* (rows, cols) */
    float* mom_buf,       /* (rows, cols) */
    float* scratch,       /* >= 3 * max(rows, cols)^2 floats */
    int rows,
    int cols,
    float lr,
    float momentum,
    float wd
);

#ifdef __cplusplus
}
#endif

#endif /* JEPA_KERNELS_H */
