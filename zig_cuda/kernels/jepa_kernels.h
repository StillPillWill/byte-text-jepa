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

/* =========================================================================
 * 1. cuBLAS Handle & RTX 3090 Tensor Core GEMMs (TF32 & 142-TFLOPS BF16)
 * ========================================================================= */
JEPA_API jepa_cublas_t jepa_cublas_create(void);
JEPA_API void jepa_cublas_destroy(jepa_cublas_t handle);

JEPA_API int jepa_gemm_f32(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float* A, const float* B,
    float beta, float* C
);

JEPA_API int jepa_gemm_bf16(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t* A, const uint16_t* B,
    float beta, uint16_t* C
);

JEPA_API int jepa_gemm_bf16_f32out(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t* A, const uint16_t* B,
    float beta, float* C
);

/* =========================================================================
 * 2. Vectorized Elementwise, Fused Residual-RMSNorm, Casts, Conv1d, RoPE, Emb
 * ========================================================================= */
JEPA_API void jepa_rmsnorm_fwd(
    jepa_stream_t stream, const float* x, const float* weight,
    float* out, float* inv_rms, int rows, int dim, float eps
);

JEPA_API void jepa_residual_rmsnorm_fwd(
    jepa_stream_t stream, float* x, const float* sublayer, const float* weight,
    float* out, float* inv_rms, int rows, int dim, float eps
);

JEPA_API void jepa_rmsnorm_bwd(
    jepa_stream_t stream, const float* dout, const float* x, const float* weight,
    const float* inv_rms, float* dx, float* dweight, int rows, int dim
);

JEPA_API void jepa_swiglu_fwd(
    jepa_stream_t stream, const float* gate, const float* up, float* out, int n
);

JEPA_API void jepa_swiglu_bwd(
    jepa_stream_t stream, const float* dout, const float* gate, const float* up,
    float* dgate, float* dup, int n
);

JEPA_API void jepa_cast_f32_to_bf16(jepa_stream_t stream, const float* src, uint16_t* dst, int n);
JEPA_API void jepa_cast_bf16_to_f32(jepa_stream_t stream, const uint16_t* src, float* dst, int n);

JEPA_API void jepa_causal_conv1d_silu_fwd(
    jepa_stream_t stream, const float* x, const float* weight, const float* bias,
    float* out, int B, int L, int C
);

JEPA_API void jepa_causal_conv1d_silu_bwd(
    jepa_stream_t stream, const float* dout, const float* x, const float* weight, const float* bias,
    float* dx, float* dweight, float* dbias, int B, int L, int C
);

JEPA_API void jepa_rope_fwd(
    jepa_stream_t stream, float* q, float* k,
    int B, int H_q, int H_kv, int L, int D_h, float theta
);

JEPA_API void jepa_rope_bwd(
    jepa_stream_t stream, float* dq, float* dk,
    int B, int H_q, int H_kv, int L, int D_h, float theta
);

JEPA_API void jepa_embedding_fwd(
    jepa_stream_t stream, const uint8_t* byte_ids, const float* table, float* out, int N, int D
);

JEPA_API void jepa_embedding_bwd(
    jepa_stream_t stream, const uint8_t* byte_ids, const float* dout, float* dtable, int N, int D
);

JEPA_API void jepa_add_inplace(jepa_stream_t stream, float* a, const float* b, int n);
JEPA_API void jepa_sub_inplace(jepa_stream_t stream, float* a, const float* b, int n);
JEPA_API void jepa_add_row_bias_fwd(jepa_stream_t stream, const float* x, const float* bias_row, float* out, int B, int D);
JEPA_API void jepa_add_row_bias_bwd(jepa_stream_t stream, const float* dx, float* dbias_row, int B, int D, float scale);
JEPA_API void jepa_add_pos_emb_fwd(jepa_stream_t stream, float* x, const float* pos_emb, int B, int L, int D);
JEPA_API void jepa_add_pos_emb_bwd(jepa_stream_t stream, const float* dx, float* dpos_emb, int B, int L, int D);
JEPA_API void jepa_gather_i32_emb_fwd(jepa_stream_t stream, const int32_t* ids, const float* table, float* out, int N, int D);
JEPA_API void jepa_gather_i32_emb_bwd(jepa_stream_t stream, const int32_t* ids, const float* dout, float* dtable, int N, int D);
JEPA_API void jepa_u8_to_i32(jepa_stream_t stream, const uint8_t* src, int32_t* dst, int n);
JEPA_API void jepa_argmax_rows(jepa_stream_t stream, const float* logits, int32_t* out_ids, int N, int V);
JEPA_API void jepa_ema_update(jepa_stream_t stream, float* ema, const float* src, int n, float decay);
JEPA_API void jepa_qkv_split_bhl(jepa_stream_t stream, const float* qkv, float* q, float* k, float* v, int B, int L, int H);
JEPA_API void jepa_qkv_merge_bhl(jepa_stream_t stream, const float* dq, const float* dk, const float* dv, float* dqkv, int B, int L, int H);
JEPA_API void jepa_l2norm_hd32_fwd(jepa_stream_t stream, const float* x, float* y, int N_vecs, float eps);
JEPA_API void jepa_l2norm_hd32_bwd(jepa_stream_t stream, const float* dy, const float* x, float* dx, int N_vecs, float eps);
JEPA_API void jepa_deltanet_gate_fwd(
    jepa_stream_t stream, const float* a_blh, const float* b_blh,
    const float* A_log, const float* dt_bias, float* g_bhl, float* beta_bhl, int B, int L, int H
);
JEPA_API void jepa_deltanet_gate_bwd(
    jepa_stream_t stream, const float* dg_bhl, const float* dbeta_bhl,
    const float* a_blh, const float* b_blh, const float* A_log, const float* dt_bias,
    float* da_blh, float* db_blh, float* dA_log, float* ddt_bias, int B, int L, int H
);
JEPA_API void jepa_head_rmsnorm_silu_fwd(
    jepa_stream_t stream, const float* o_bhl, const float* z_blh, const float* nw,
    float* out_blh, int B, int L, int H, float eps
);
JEPA_API void jepa_head_rmsnorm_silu_bwd(
    jepa_stream_t stream, const float* dout_blh, const float* o_bhl, const float* z_blh, const float* nw,
    float* do_bhl, float* dz_blh, float* dnw, int B, int L, int H, float eps
);
JEPA_API void jepa_transpose_blhd_to_bhld(jepa_stream_t stream, const float* src, float* dst, int B, int L, int H);
JEPA_API void jepa_transpose_bhld_to_blhd(jepa_stream_t stream, const float* src, float* dst, int B, int L, int H);
JEPA_API void jepa_slice_future_blocks_u8(jepa_stream_t stream, const uint8_t* src, uint8_t* dst, int B, int L, int M, int blk_len);
JEPA_API void jepa_gather_block_slice(jepa_stream_t stream, const float* h_blocks, float* out, int B, int M, int D, int blk_idx);
JEPA_API void jepa_scatter_add_block_slice(jepa_stream_t stream, const float* grad, float* dh_blocks, int B, int M, int D, int blk_idx, float scale);

/* =========================================================================
 * 3. Phase 1 JEPA Core Sequence Mixers (Register-Resident DeltaNet & Flash QSA)
 * ========================================================================= */
JEPA_API void jepa_deltanet_sram_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    float* out, float* final_state, uint16_t* state_ckpts,
    int B, int H, int L
);

JEPA_API void jepa_deltanet_fused_fwd(
    jepa_stream_t stream,
    const float* q_raw, const float* k_raw, const float* v, const float* z,
    const float* a_in, const float* b_in,
    const float* A_log, const float* dt_bias, const float* norm_w,
    const uint8_t* valid_mask,
    float* out_gated, uint16_t* state_ckpts,
    int B, int H, int L, float rms_eps
);

JEPA_API void jepa_deltanet_sram_bwd(
    jepa_stream_t stream,
    const float* dout, const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    const uint16_t* state_ckpts,
    float* dq, float* dk, float* dv, float* dg, float* dbeta,
    int B, int H, int L
);

JEPA_API void jepa_qsa_gqa_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* out, float* lse, int B, int H_q, int H_kv, int L
);

JEPA_API void jepa_qsa_gqa_bwd(
    jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, int B, int H_q, int H_kv, int L
);

/* =========================================================================
 * 4. H-Net Router, Multi-Block Pooling, InfoNCE, VICReg, Grad Clip, Optimizers
 * ========================================================================= */
JEPA_API void jepa_hnet_route_and_pack(
    jepa_stream_t stream,
    const float* h_byte, const float* router_q, const float* router_k,
    float* probs, uint8_t* bmask, float* packed_h, float* chunk_conf,
    int32_t* chunk_ends, uint8_t* valid_mask, int32_t* chunk_counts,
    int B, int L, int D_byte, int K_cap
);

JEPA_API void jepa_causal_block_pool(
    jepa_stream_t stream,
    const float* h_online, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* h_blocks, int B, int K_cap, int D, int M, int block_len
);

JEPA_API void jepa_causal_block_pool_bwd(
    jepa_stream_t stream,
    const float* dh_blocks, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_online, int B, int K_cap, int D, int M, int block_len
);

JEPA_API void jepa_hnet_pack_bwd(
    jepa_stream_t stream,
    const float* dpacked_h, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_byte, int B, int L, int D, int K_cap
);

JEPA_API void jepa_cosine_router_bwd(
    jepa_stream_t stream,
    const float* dprobs, const float* rq, const float* rk,
    float* d_rq, float* d_rk, int B, int L, int D_byte
);

JEPA_API void jepa_router_ratio_loss_bwd(
    jepa_stream_t stream,
    const float* probs, const uint8_t* bmask,
    float* dprobs, float* out_loss, float* scratch_2f,
    int B, int L, float target_ratio, float loss_weight
);

/* Zero-malloc cuBLAS Tensor-Core InfoNCE. Scratch >= (2*B*D + 3*B*B + 2*B) floats */
JEPA_API void jepa_infonce_fwd_bwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* pred, const float* tgt,
    float* dpred, float* dtgt,
    float* out_loss, float* out_acc,
    float* scratch,
    int B, int D, float temp, float cosine_weight
);

/* All-blocks Hard-Negative InfoNCE (EMA Target, 1-sided query->pool):
 *   pred: (B, D), pool: (N_pool, D) where N_pool = B * M_blocks, positive for b is b*M_blocks + block_j.
 *   Computes BOTH full-pool top-1 acc AND strict in-document top-1 acc (kills topic cheating!).
 *   Scratch >= ((B + N_pool)*D + 2*B*N_pool + B + N_pool) floats */
JEPA_API void jepa_infonce_pool_fwd_bwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* pred, const float* pool,
    float* dpred,
    float* out_loss, float* out_acc, float* out_indoc_acc,
    float* scratch,
    int B, int N_pool, int M_blocks, int block_j, int D,
    float temp, float cosine_weight
);

/* Exact FP32 VICReg Var+Cov. Scratch >= (N*D + D*D + 2*D) floats */
JEPA_API void jepa_vicreg_var_cov_fwd_bwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* h, float* dh,
    float* out_var_loss, float* out_cov_loss,
    float* scratch,
    int N, int D, float var_weight, float cov_weight
);

JEPA_API void jepa_grad_norm_sq_accum(
    jepa_stream_t stream, const float* grad, float* norm_sq, int32_t* nonfinite_flag, int n
);

JEPA_API void jepa_grad_clip_scale(
    jepa_stream_t stream, float* grad, const float* norm_sq, int n, float max_norm
);

JEPA_API void jepa_adamw_step(
    jepa_stream_t stream,
    float* param, const float* grad, float* m, float* v,
    int n, float lr, float beta1, float beta2, float eps, float wd, int step
);

JEPA_API void jepa_muon_step(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* scratch,
    int rows, int cols, float lr, float momentum, float wd
);

JEPA_API void jepa_muon_step_bf16(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* scratch,
    int rows, int cols, float lr, float momentum, float wd
);

/* =========================================================================
 * 5. Phase 2 Next-Concept Modeling (NCM): Multiscale RVQ + Block-Causal Attn
 * ========================================================================= */
JEPA_API void jepa_rvq_quantize_ema_fwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* z, float* codebook, float* ema_cluster, float* ema_embed_sum,
    int32_t* out_indices, float* out_z_q, float* out_commit_loss,
    float* scratch, int N, int V, int D, int update_ema, float ema_decay
);

JEPA_API void jepa_rvq_bwd(
    jepa_stream_t stream,
    const float* dz_q, const float* z, const float* z_q, float* dz,
    int N, int D, float commit_weight
);

JEPA_API void jepa_ncm_block_causal_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const int32_t* scale_id, const uint8_t* valid_mask,
    float* out, float* lse, int B, int H_q, int H_kv, int L
);

JEPA_API void jepa_ncm_block_causal_bwd(
    jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v,
    const int32_t* scale_id, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, int B, int H_q, int H_kv, int L
);

JEPA_API void jepa_cross_entropy_fwd_bwd(
    jepa_stream_t stream,
    const float* logits, const int32_t* targets,
    float* dlogits, float* out_loss, float* out_acc,
    int N, int V, float loss_scale
);

JEPA_API void jepa_downsample_avg_1d(
    jepa_stream_t stream, const float* in, float* out, int B, int L_in, int D, int stride
);

JEPA_API void jepa_downsample_avg_bwd_1d(
    jepa_stream_t stream, const float* dout, float* din, int B, int L_in, int D, int stride
);

JEPA_API void jepa_upsample_add_1d(
    jepa_stream_t stream, const float* coarse, float* fine_acc, int B, int L_fine, int D, int stride
);

JEPA_API void jepa_upsample_add_bwd_1d(
    jepa_stream_t stream, const float* dfine, float* dcoarse, int B, int L_fine, int D, int stride
);

JEPA_API void jepa_ncm_pack_seq(
    jepa_stream_t stream, const float* cond, const float* s_proj, const float* pos_emb,
    float* seq_out, int B, int L_seq, int P_prefix, int s0_len, int D
);

JEPA_API void jepa_ncm_unpack_grad(
    jepa_stream_t stream, const float* dseq, float* dcond, float* ds_proj, float* dpos_emb,
    int B, int L_seq, int P_prefix, int s0_len, int D
);

JEPA_API void jepa_ncm_strip_prefix(
    jepa_stream_t stream, const float* seq_in, float* out_no_prefix, int B, int L_seq, int P_prefix, int D
);

JEPA_API void jepa_ncm_pad_prefix_grad(
    jepa_stream_t stream, const float* dout_no_prefix, float* dseq_out, int B, int L_seq, int P_prefix, int D
);

JEPA_API void jepa_gather_ncm_prefix(
    jepa_stream_t stream, const float* h_online, const int32_t* chunk_ends, const uint8_t* valid_mask,
    const float* pred_1n, float* prefix_out, int B, int K_cap, int D, int block_i, int blk_len, int P_prefix
);

JEPA_API void jepa_scatter_ncm_prefix_bwd(
    jepa_stream_t stream, const float* dprefix, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_online, float* dpred_out, int B, int K_cap, int D, int block_i, int blk_len, int P_prefix, float chunk_scale
);

JEPA_API void jepa_hnet_dechunk_causal_fwd(
    jepa_stream_t stream,
    const float* z_chunks, const int32_t* chunk_ends, const uint8_t* valid_mask,
    const float* probs, const float* h_byte, float* out,
    int B, int L, int K_cap, int D
);

JEPA_API void jepa_hnet_dechunk_causal_bwd(
    jepa_stream_t stream,
    const float* dout, const int32_t* chunk_ends, const uint8_t* valid_mask,
    const float* probs, float* dz_chunks, float* dh_byte_accum,
    int B, int L, int K_cap, int D, float skip_scale
);

JEPA_API void jepa_selective_byte_ce_fwd_bwd(
    jepa_stream_t stream,
    const float* logits, const float* conf_logit, const uint8_t* targets,
    float* dlogits, float* dconf_logit, float* out_stats_4f,
    int B, int L, float loss_scale, float aux_w, float abstain_tau
);

JEPA_API void jepa_clamped_grad_add(
    jepa_stream_t stream,
    float* jepa_grad, const float* dec_grad,
    const float* jepa_norm_sq, const float* dec_norm_sq,
    int n, float req_scale, float max_ratio
);

#ifdef __cplusplus
}
#endif

#endif /* JEPA_KERNELS_H */
