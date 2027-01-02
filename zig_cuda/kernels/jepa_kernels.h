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
JEPA_API void jepa_transpose_bhld_to_blhd_bf16out(jepa_stream_t stream, const float* src, uint16_t* dst, int B, int L, int H);
JEPA_API void jepa_pred_build(jepa_stream_t stream, const float* x_enc, const uint8_t* src_valid, const int32_t* ctx_row, const uint8_t* pair_valid, const float* n, const float* q_emb, float amp, const float* z_tau, const float* tau, float* out, uint8_t* out_valid, int32_t* q_row, uint8_t* q_valid, int32_t* qs, int R, int K, int Lp, int T, int D);
JEPA_API void jepa_pred_build_bwd(jepa_stream_t stream, const float* dout, const int32_t* ctx_row, const uint8_t* pair_valid, float* dx_enc, float* dq_emb, int R, int K, int Lp, int T, int D);
JEPA_API void jepa_set_query_start(const int32_t* qs);
JEPA_API void jepa_set_attn_bidirectional(int bidir);
JEPA_API void jepa_fm_prep(jepa_stream_t stream, const float* y_raw, const uint8_t* valid, uint32_t seed, float tau_override, float* z_tau, float* v_tgt, float* tau_out, int P, int D);
JEPA_API void jepa_fm_vel_loss(jepa_stream_t stream, const float* v_pred, const float* v_tgt, const float* z_tau, const float* y_raw, const float* tau, const uint8_t* valid, const float* n, float* dv_pred, float* stats, float* cos_stats, float scale, int P, int D);
JEPA_API void jepa_fm_init_noise(jepa_stream_t stream, float* z, uint32_t seed, int N);
JEPA_API void jepa_fm_euler_step(jepa_stream_t stream, float* z, const float* v, float dt, int N);
JEPA_API void jepa_fill_f32(jepa_stream_t stream, float* dst, float val, int N);
JEPA_API void jepa_dfm_mask_span(jepa_stream_t stream, const uint8_t* tgt, const uint8_t* span_mask, uint32_t seed, float tau_override, uint16_t* noisy_bytes, uint8_t* loss_mask, float* tau_out, int R, int span);
JEPA_API void jepa_dfm_add_byte_time_fwd(jepa_stream_t stream, float* h, const uint16_t* noisy_bytes, const float* byte_emb, const float* tau, int R, int span, int D);
JEPA_API void jepa_dfm_add_byte_time_bwd(jepa_stream_t stream, const float* dh, const uint16_t* noisy_bytes, float* d_byte_emb, int R, int span, int D);
JEPA_API void jepa_add_out(jepa_stream_t stream, const float* a, const float* b, float* out, int n);
JEPA_API void jepa_rmsnorm_fwd_bf16out(jepa_stream_t stream, const float* x, const float* weight, uint16_t* out, float* inv_rms, int rows, int dim, float eps);
JEPA_API void jepa_residual_rmsnorm_fwd_bf16out(jepa_stream_t stream, const float* x, const float* sub, float* x_mid, const float* weight, uint16_t* out, float* inv_rms, int rows, int dim, float eps);
JEPA_API void jepa_swiglu_fwd_bf16out(jepa_stream_t stream, const float* gate, const float* up, uint16_t* out, int n);
JEPA_API void jepa_swiglu_fwd_bf16(jepa_stream_t stream, const uint16_t* gate, const uint16_t* up, uint16_t* out, int n);
JEPA_API void jepa_swiglu_bwd_bf16(jepa_stream_t stream, const float* dout, const uint16_t* gate, const uint16_t* up, uint16_t* dgate_bf16, uint16_t* dup_bf16, int n);
JEPA_API void jepa_qkv_split_l2norm_bhl(jepa_stream_t stream, const float* qkv, float* q_raw, float* k_raw, float* q_norm, float* k_norm, float* v_bhl, int B, int L, int H, float eps);
JEPA_API void jepa_l2norm_qkv_merge_bhl(jepa_stream_t stream, const float* dq_norm, const float* dk_norm, const float* dv_bhl, const float* q_raw, const float* k_raw, float* dqkv, int B, int L, int H, float eps);
JEPA_API void jepa_count_gt_i32(jepa_stream_t stream, const int32_t* arr, int n, int32_t thresh, int32_t* acc);
JEPA_API void jepa_dfm_sel_bpb(jepa_stream_t stream, const float* logits, const uint8_t* tgt, const uint8_t* loss_mask, float emit_eps, float* out_2f, int R, int span);
JEPA_API void jepa_head_rmsnorm_silu_fwd_bf16out(jepa_stream_t stream, const float* o_bhl, const float* z_blh, const float* nw, uint16_t* out_blh, int B, int L, int H, float eps);
JEPA_API void jepa_ema_update(jepa_stream_t stream, float* ema, const float* src, int n, float decay);
JEPA_API void jepa_qkv_split_bhl(jepa_stream_t stream, const float* qkv, float* q, float* k, float* v, int B, int L, int H);
JEPA_API void jepa_qkv_merge_bhl(jepa_stream_t stream, const float* dq, const float* dk, const float* dv, float* dqkv, int B, int L, int H);
JEPA_API void jepa_l2norm_hd32_fwd(jepa_stream_t stream, const float* x, float* y, int N_vecs, float eps);
JEPA_API void jepa_l2norm_hd32_bwd(jepa_stream_t stream, const float* dy, const float* x, float* dx, int N_vecs, float eps);
JEPA_API void jepa_l2norm_scale_hd32_fwd(jepa_stream_t stream, const float* x, const float* scale_h, float* y, int B, int H, int L, float eps);
JEPA_API void jepa_l2norm_scale_hd32_bwd(jepa_stream_t stream, const float* dy, const float* x, const float* scale_h, float* dx, float* dscale_h, int B, int H, int L, float eps);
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
JEPA_API void jepa_deltanet_sram_fwd_ref(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    float* out, float* final_state, uint16_t* state_ckpts,
    int B, int H, int L
);


JEPA_API void jepa_deltanet_sram_bwd(
    jepa_stream_t stream,
    const float* dout, const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    const uint16_t* state_ckpts,
    float* dq, float* dk, float* dv, float* dg, float* dbeta,
    int B, int H, int L
);
JEPA_API void jepa_deltanet_sram_bwd_ref(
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

JEPA_API void jepa_qsa_gqa_fwd_win(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* out, float* lse, int B, int H_q, int H_kv, int L, int window
);

JEPA_API void jepa_qsa_gqa_bwd_win(
    jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, int B, int H_q, int H_kv, int L, int window
);

/* =========================================================================
 * 4. H-Net Router, Multi-Block Pooling, InfoNCE, VICReg, Grad Clip, Optimizers
 * ========================================================================= */
JEPA_API void jepa_hnet_route_probs_only(
    jepa_stream_t stream,
    const float* router_q, const float* router_k,
    float* probs, uint8_t* bmask,
    int B, int L, int D_byte
);
JEPA_API void jepa_hnet_pack_from_ends(
    jepa_stream_t stream,
    const float* h_byte, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* packed_h, int B, int L, int D_byte, int K_cap
);
JEPA_API void jepa_hnet_route_and_pack(
    jepa_stream_t stream,
    const float* h_byte, const float* router_q, const float* router_k,
    float* probs, uint8_t* bmask, float* packed_h, float* chunk_conf,
    int32_t* chunk_ends, uint8_t* valid_mask, int32_t* chunk_counts,
    int B, int L, int D_byte, int K_cap,
    int32_t* raw_counts /* optional, may be nullptr */
);



JEPA_API void jepa_hnet_pack_bwd(
    jepa_stream_t stream,
    const float* dpacked_h, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_byte, int B, int L, int D, int K_cap
);
JEPA_API void jepa_hnet_ste_bwd(
    jepa_stream_t stream,
    const float* dpacked_h, const float* h_byte,
    const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dprobs, int B, int L, int D, int K_cap, float ste_scale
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

/* All-blocks Hard-Negative InfoNCE (EMA Target, 1-sided query->pool):
 *   pred: (B, D), pool: (N_pool, D) where N_pool = B * M_blocks, positive for b is b*M_blocks + block_j.
 *   Computes BOTH full-pool top-1 acc AND strict in-document top-1 acc (kills topic cheating!).
 *   Scratch >= ((B + N_pool)*D + 2*B*N_pool + B + N_pool) floats */

/* Exact FP32 VICReg Var+Cov. Scratch >= (N*D + D*D + 2*D) floats */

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
    float* param, const float* grad, float* mom_buf, float* v_out, float* scratch,
    int rows, int cols, float lr, float momentum, float wd, int step1
);

JEPA_API void jepa_muon_step_bf16(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* v_out, float* scratch,
    int rows, int cols, float lr, float momentum, float wd, int step1
);

/* =========================================================================
 * 5. Phase 2 Next-Concept Modeling (NCM): Multiscale RVQ + Block-Causal Attn
 * ========================================================================= */




















/* =========================================================================
 * Swept targets, D14 loss and state-only decoder helpers (sweep_ops.cu)
 * ========================================================================= */
JEPA_API void jepa_sep_prefix_count(jepa_stream_t stream, const uint8_t* bytes, int32_t* cnt, int B, int L, uint8_t sep);
JEPA_API void jepa_sweep_sample_pairs(
    jepa_stream_t stream,
    const uint8_t* bytes, const int32_t* sepcnt,
    const int32_t* on_ends, const int32_t* on_counts,
    const int32_t* ema_ends, const int32_t* ema_counts,
    int B, int K, int L, int S, int T, int k_lim,
    int ctx_lo, int ctx_hi, int n_min, int n_max, int dec_span, uint8_t sep, uint32_t seed,
    int32_t* pair_ctx_row, int32_t* pair_tgt_row, int32_t* pair_copy_row, uint8_t* pair_copy_valid, float* pair_n, uint8_t* pair_valid,
    int32_t* ctx_row, int32_t* ctx_b, int32_t* ctx_end, int32_t* ctx_span, uint8_t* ctx_valid,
    float* valid_count);
JEPA_API void jepa_gather_rows(jepa_stream_t stream, const float* src, const int32_t* idx, const uint8_t* valid, float* dst, int P, int D);
JEPA_API void jepa_scatter_add_rows(jepa_stream_t stream, const float* d_rows, const int32_t* idx, const uint8_t* valid, float* d_dst, int P, int D, float scale);
JEPA_API void jepa_add_horizon_sin(jepa_stream_t stream, const float* in, const float* n, float* out, int P, int D, float amp);
JEPA_API void jepa_pool_gather(jepa_stream_t stream, const float* src, const int32_t* row, const uint8_t* valid, const uint8_t* ch_valid, const int32_t* ends, const int32_t* sepcnt, const float* pair_n, float* dst, int P, int K, int L, int D, int W, int dir);
JEPA_API void jepa_batch_center(jepa_stream_t stream, const float* x, const uint8_t* valid, float* out, float* scratch, int P, int D);
JEPA_API void jepa_posmean_penalty(jepa_stream_t stream, const float* x, const uint8_t* valid, float* dx,
                                   float* acc, int B, int K, int D, float w, float tau);
JEPA_API void jepa_vicreg_masked(jepa_cublas_t cublas, jepa_stream_t stream, const float* h, const uint8_t* mask, float* dh,
                                 float* acc, float* scratch, int N, int D, float var_w, float cov_w);
JEPA_API void jepa_sample_doc_rows(jepa_stream_t stream, const int32_t* ends, const int32_t* counts,
                                   int B, int K, int ctx_lo, uint32_t seed, int32_t* doc_rows, uint8_t* doc_valid);
JEPA_API void jepa_axpy_f32(jepa_stream_t stream, float* dst, const float* src, float alpha, int n);
JEPA_API void jepa_gather_chunk_lm_bytes(
    jepa_stream_t stream, const uint8_t* bytes, const int32_t* sepcnt,
    const int32_t* ends, const uint8_t* valid, uint8_t* tgt, uint8_t* mask,
    int B, int K, int L, uint8_t sep
);
JEPA_API void jepa_add_bias_fwd(jepa_stream_t stream, float* out, const float* bias, int R, int C);
JEPA_API void jepa_add_bias_bwd(jepa_stream_t stream, const float* dout, float* dbias, int R, int C);
JEPA_API void jepa_ln_cos_loss(jepa_stream_t stream, const float* pred, const float* tgt, const uint8_t* valid, const float* n,
    float* dpred, float* stats, const float* valid_count, float scale, int P, int D);
JEPA_API void jepa_ln_rows_fwd(jepa_stream_t stream, const float* x, float* y, float* inv_std, int R, int D);
JEPA_API void jepa_ln_rows_bwd(jepa_stream_t stream, const float* y, const float* dy, const float* inv_std, float* dx, int R, int D);
JEPA_API void jepa_repeat_add_pos_fwd(jepa_stream_t stream, const float* in, const float* pos, float* out, int n_in, int rep, int D);
JEPA_API void jepa_repeat_add_pos_bwd(jepa_stream_t stream, const float* dout, float* din, float* dpos, int n_in, int rep, int D);
JEPA_API void jepa_gather_span_bytes(jepa_stream_t stream, const uint8_t* bytes, const int32_t* ctx_b, const int32_t* ctx_end,
    const int32_t* ctx_span, const uint8_t* ctx_valid, uint8_t* tgt, uint8_t* mask, int R, int L, int span);
JEPA_API void jepa_recon_span(jepa_stream_t stream, const int32_t* ctx_end, const uint8_t* ctx_valid, int32_t* end_out, int32_t* span_out, int R, int span);
JEPA_API void jepa_masked_byte_ce(jepa_stream_t stream, const float* logits, const uint8_t* tgt, const uint8_t* mask, float* dlogits,
    float* stats, float* n_masked_scratch, float scale, int N);

/* attn_gemm.cu: causal GQA attention on cuBLAS batched GEMMs (tensor cores via TF32 on sm_80+). L <= 1024, no window.
 * S and dS scratch are each B*H_q*L*L floats. Return 0 on success. */
JEPA_API int jepa_gemm_f32_sb(jepa_cublas_t handle, jepa_stream_t stream, int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float* A, long long stride_a, const float* B, long long stride_b,
    float beta, float* C, long long stride_c, int batch);
JEPA_API int jepa_attn_gemm_fwd(jepa_cublas_t cublas, jepa_stream_t stream,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* out, float* lse, float* S, int B, int H_q, int H_kv, int L);
JEPA_API int jepa_attn_gemm_bwd(jepa_cublas_t cublas, jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, float* S, float* dS, int B, int H_q, int H_kv, int L);

#ifdef __cplusplus
}
#endif

#endif /* JEPA_KERNELS_H */
