#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

/* =========================================================================
 * RTX 3090 (Ampere sm_86) High-Throughput Register-Resident Gated DeltaNet (HD=32)
 *
 * v3 Optimizations:
 *   1. 4-Warp Multi-Head Forward with FP16 State Checkpoints:
 *      Cuts checkpoint HBM traffic & VRAM in HALF (2x less memory bandwidth!).
 *   2. Row-Major dS_row[32] Backward with XOR-Swizzled FP16 SRAM (`s_Sdec`):
 *      - ZERO warp-shuffle reductions for `dq[i]` (eliminates 160 shuffles/step!)
 *      - ZERO warp-shuffle reductions for `dk[i]` (eliminates 160 shuffles/step!)
 *      - 4-way ILP butterfly reduction for `du_eff[0..31]`
 *      - XOR-swizzled `s_Sdec[wid][local][i][j ^ i]` gives 0 bank conflicts on
 *        BOTH column writes (fwd replay) and row reads (bwd)!
 *      - Half-precision SRAM (`18.5 KB`/block -> 5 blocks = 10 warps/SM on 3090!)
 * ========================================================================= */

static constexpr int HD = 32;
// 1 warp/block = 128..384 blocks across all 82 RTX 3090 SMs (fixes 61% idle SMs at B=16, H=8/12!)
static constexpr int WARPS_PER_BLK = 1;
static constexpr int BWD_WARPS = 1;
static constexpr int CKPT_STRIDE = 4;

__global__ void k_deltanet_sram_fwd_4w(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ out,
    float* __restrict__ final_state,
    uint16_t* __restrict__ state_ckpts,
    int B, int H, int L
) {
    int wid = threadIdx.x >> 5;   // 0..3
    int j = threadIdx.x & 31;     // 0..31 (column j of S)
    int bh = blockIdx.x * WARPS_PER_BLK + wid;
    if (bh >= B * H) return;
    int b = bh / H;

    float S_col[HD];
    #pragma unroll
    for (int i = 0; i < HD; ++i) S_col[i] = 0.0f;

    size_t bh_base = (size_t)bh * L;
    int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;

    for (int t = 0; t < L; ++t) {
        if (state_ckpts != nullptr && (t % CKPT_STRIDE == 0)) {
            int c_idx = t / CKPT_STRIDE;
            __half* dst = reinterpret_cast<__half*>(state_ckpts) + (((size_t)bh * num_ckpts + c_idx) * HD * HD);
            #pragma unroll
            for (int i = 0; i < HD; ++i) dst[i * HD + j] = __float2half(S_col[i]);
        }

        uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
        size_t vec_off = (bh_base + t) * HD;

        if (!is_valid) {
            out[vec_off + j] = 0.0f;
            continue;
        }

        float qj = q[vec_off + j];
        float kj = k[vec_off + j];
        float vj = v[vec_off + j];
        float alpha = expf(g[bh_base + t]);
        float bt = beta[bh_base + t];

        float v_old = 0.0f;
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float ki = __shfl_sync(0xffffffffu, kj, i);
            S_col[i] *= alpha;
            v_old += S_col[i] * ki;
        }

        float u_eff = bt * (vj - v_old);
        float oj = 0.0f;
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float ki = __shfl_sync(0xffffffffu, kj, i);
            float qi = __shfl_sync(0xffffffffu, qj, i);
            S_col[i] += ki * u_eff;
            oj += S_col[i] * qi;
        }

        out[vec_off + j] = oj;
    }

    if (final_state != nullptr) {
        float* dst = final_state + (size_t)bh * HD * HD;
        #pragma unroll
        for (int i = 0; i < HD; ++i) dst[i * HD + j] = S_col[i];
    }
}

__global__ void k_deltanet_fused_layer_fwd(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v,
    const float* __restrict__ z,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ out_gated,
    uint16_t* __restrict__ state_ckpts,
    int B, int H, int L, float rms_eps
) {
    int wid = threadIdx.x >> 5;
    int j = threadIdx.x & 31;
    int bh = blockIdx.x * WARPS_PER_BLK + wid;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;

    float A_val = expf(A_log[h]);
    float dt_b = dt_bias[h];
    float nw = norm_w[j];

    float S_col[HD];
    #pragma unroll
    for (int i = 0; i < HD; ++i) S_col[i] = 0.0f;

    size_t bh_base = (size_t)bh * L;
    int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;

    for (int t = 0; t < L; ++t) {
        if (state_ckpts != nullptr && (t % CKPT_STRIDE == 0)) {
            int c_idx = t / CKPT_STRIDE;
            __half* dst = reinterpret_cast<__half*>(state_ckpts) + (((size_t)bh * num_ckpts + c_idx) * HD * HD);
            #pragma unroll
            for (int i = 0; i < HD; ++i) dst[i * HD + j] = __float2half(S_col[i]);
        }

        uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
        size_t vec_off = (bh_base + t) * HD;
        if (!is_valid) {
            out_gated[vec_off + j] = 0.0f;
            continue;
        }

        float qj = q_raw[vec_off + j];
        float kj = k_raw[vec_off + j];
        float vj = v[vec_off + j];
        float zj = z[vec_off + j];

        float q_sq = qj * qj, k_sq = kj * kj;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
            k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
        }
        qj *= rsqrtf(q_sq + 1e-12f);
        kj *= rsqrtf(k_sq + 1e-12f);

        float a_dt = a_in[bh_base + t] + dt_b;
        float sp = (a_dt > 20.0f) ? a_dt : log1pf(expf(a_dt));
        float g_val = fmaxf(-A_val * sp, -10.0f);
        float alpha = expf(g_val);
        float bt = 1.0f / (1.0f + expf(-b_in[bh_base + t]));

        float v_old = 0.0f;
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float ki = __shfl_sync(0xffffffffu, kj, i);
            S_col[i] *= alpha;
            v_old += S_col[i] * ki;
        }

        float u_eff = bt * (vj - v_old);
        float oj = 0.0f;
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float ki = __shfl_sync(0xffffffffu, kj, i);
            float qi = __shfl_sync(0xffffffffu, qj, i);
            S_col[i] += ki * u_eff;
            oj += S_col[i] * qi;
        }

        float o_sq = oj * oj;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        }
        float ir = rsqrtf(o_sq * (1.0f / 32.0f) + rms_eps);
        float silu_z = zj / (1.0f + expf(-zj));
        out_gated[vec_off + j] = (oj * ir * nw) * silu_z;
    }
}

/* v3 Row-Major dS_row[32] Backward:
 *   - Lane `i` owns ROW `i` of dS (`dS_row[0..31] = dS[i, 0..31]`).
 *   - XOR-swizzled FP16 `s_Sdec[wid][local][i][j ^ i]` = 16 KB/block -> 5 blocks (10 warps/SM)!
 *   - ZERO reductions for `dq[i]` and ZERO reductions for `dk[i]`!
 *   - 4-way ILP butterfly reduction for `du_eff[0..31]`. */
__global__ void k_deltanet_sram_bwd_v3(
    const float* __restrict__ dout,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const uint8_t* __restrict__ valid_mask,
    const uint16_t* __restrict__ state_ckpts,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dg,
    float* __restrict__ dbeta,
    int B, int H, int L
) {
    int wid = threadIdx.x >> 5;   // 0..1
    int lane = threadIdx.x & 31;  // column j in replay, row i in backward!
    int bh = blockIdx.x * BWD_WARPS + wid;
    if (bh >= B * H) return;
    int b = bh / H;

    float dS_row[HD];
    #pragma unroll
    for (int j = 0; j < HD; ++j) dS_row[j] = 0.0f;

    // 2 warps x 4 steps x 32x32 x 2B = 16 KB SRAM (XOR-swizzled -> 0 bank conflicts!)
    __shared__ __half s_Sdec[BWD_WARPS][CKPT_STRIDE][HD][HD];
    __shared__ float s_u[BWD_WARPS][CKPT_STRIDE][HD];
    __shared__ float s_vold[BWD_WARPS][CKPT_STRIDE][HD];

    size_t bh_base = (size_t)bh * L;
    int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;

    for (int c = num_ckpts - 1; c >= 0; --c) {
        int t_start = c * CKPT_STRIDE;
        int t_end = min(t_start + CKPT_STRIDE, L);

        // --- Forward replay from FP16 checkpoint (lane = column j) ---
        {
            float S_col[HD];
            const __half* src = reinterpret_cast<const __half*>(state_ckpts) + (((size_t)bh * num_ckpts + c) * HD * HD);
            #pragma unroll
            for (int i = 0; i < HD; ++i) S_col[i] = __half2float(src[i * HD + lane]);

            for (int t = t_start; t < t_end; ++t) {
                int local = t - t_start;
                uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
                if (!is_valid) {
                    s_u[wid][local][lane] = 0.0f;
                    s_vold[wid][local][lane] = 0.0f;
                    continue;
                }
                size_t vec_off = (bh_base + t) * HD;
                float kj = k[vec_off + lane];
                float vj = v[vec_off + lane];
                float alpha = expf(g[bh_base + t]);
                float bt = beta[bh_base + t];

                float v_old = 0.0f;
                #pragma unroll
                for (int i = 0; i < HD; ++i) {
                    float ki = __shfl_sync(0xffffffffu, kj, i);
                    S_col[i] *= alpha;
                    s_Sdec[wid][local][i][lane ^ i] = __float2half(S_col[i]);
                    v_old += S_col[i] * ki;
                }
                float u_eff = bt * (vj - v_old);
                s_vold[wid][local][lane] = v_old;
                s_u[wid][local][lane] = u_eff;
                #pragma unroll
                for (int i = 0; i < HD; ++i) {
                    float ki = __shfl_sync(0xffffffffu, kj, i);
                    S_col[i] += ki * u_eff;
                }
            }
        }
        __syncwarp();

        // --- Backward pass (lane = row i of dS_row[0..31]) ---
        int i = lane;
        for (int t = t_end - 1; t >= t_start; --t) {
            int local = t - t_start;
            uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
            size_t vec_off = (bh_base + t) * HD;

            if (!is_valid) {
                dq[vec_off + i] = 0.0f;
                dk[vec_off + i] = 0.0f;
                dv[vec_off + i] = 0.0f;
                if (i == 0) {
                    dg[bh_base + t] = 0.0f;
                    dbeta[bh_base + t] = 0.0f;
                }
                continue;
            }

            float doi = dout[vec_off + i];
            float qi  = q[vec_off + i];
            float ki  = k[vec_off + i];
            float vi  = v[vec_off + i];
            float ui  = s_u[wid][local][i];
            float v_old_i = s_vold[wid][local][i];
            float alpha = expf(g[bh_base + t]);
            float bt = beta[bh_base + t];

            // 1. dq[i] = sum_j S_t[i, j] * do[j]  AND  dS[i, j] += q[i] * do[j]  (ZERO reductions!)
            float dq_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float do_j = __shfl_sync(0xffffffffu, doi, j);
                float u_j  = __shfl_sync(0xffffffffu, ui, j);
                float sdec_ij = __half2float(s_Sdec[wid][local][i][j ^ i]);
                dq_i += (sdec_ij + ki * u_j) * do_j;
                dS_row[j] += qi * do_j;
            }
            dq[vec_off + i] = dq_i;

            // 2. du_eff[j] = sum_i k[i] * dS[i, j]  (4-way ILP butterfly -> lane j gets du_eff[j])
            float du_i = 0.0f;
            #pragma unroll
            for (int j0 = 0; j0 < HD; j0 += 4) {
                float v0 = ki * dS_row[j0 + 0];
                float v1 = ki * dS_row[j0 + 1];
                float v2 = ki * dS_row[j0 + 2];
                float v3 = ki * dS_row[j0 + 3];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, off);
                    v2 += __shfl_xor_sync(0xffffffffu, v2, off);
                    v3 += __shfl_xor_sync(0xffffffffu, v3, off);
                }
                if (i == j0 + 0) du_i = v0;
                if (i == j0 + 1) du_i = v1;
                if (i == j0 + 2) du_i = v2;
                if (i == j0 + 3) du_i = v3;
            }

            // 3. dv[j], dbeta, dv_old[j]
            dv[vec_off + i] = bt * du_i;
            float dv_old_i = -bt * du_i;

            float db_part = du_i * (vi - v_old_i);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) db_part += __shfl_down_sync(0xffffffffu, db_part, off);
            if (i == 0) dbeta[bh_base + t] = db_part;

            // 4. dk[i], dS_dec, dg, dS_{t-1}  (ALL fused, ZERO reductions for dk!)
            float dk_i = 0.0f;
            float dg_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float u_j = __shfl_sync(0xffffffffu, ui, j);
                float dv_old_j = __shfl_sync(0xffffffffu, dv_old_i, j);
                float sdec_ij = __half2float(s_Sdec[wid][local][i][j ^ i]);
                float ds_ij = dS_row[j];
                dk_i += ds_ij * u_j + sdec_ij * dv_old_j;
                ds_ij += ki * dv_old_j;
                dg_i += ds_ij * sdec_ij;
                dS_row[j] = ds_ij * alpha;
            }
            dk[vec_off + i] = dk_i;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dg_i += __shfl_down_sync(0xffffffffu, dg_i, off);
            if (i == 0) dg[bh_base + t] = dg_i;
        }
    }
}

void jepa_deltanet_sram_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    float* out, float* final_state, uint16_t* state_ckpts,
    int B, int H, int L
) {
    int total_bh = B * H;
    int blocks = (total_bh + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    k_deltanet_sram_fwd_4w<<<blocks, WARPS_PER_BLK * HD, 0, (cudaStream_t)stream>>>(
        q, k, v, g, beta, valid_mask, out, final_state, state_ckpts, B, H, L
    );
}

void jepa_deltanet_fused_fwd(
    jepa_stream_t stream,
    const float* q_raw, const float* k_raw, const float* v, const float* z,
    const float* a_in, const float* b_in,
    const float* A_log, const float* dt_bias, const float* norm_w,
    const uint8_t* valid_mask,
    float* out_gated, uint16_t* state_ckpts,
    int B, int H, int L, float rms_eps
) {
    int total_bh = B * H;
    int blocks = (total_bh + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    k_deltanet_fused_layer_fwd<<<blocks, WARPS_PER_BLK * HD, 0, (cudaStream_t)stream>>>(
        q_raw, k_raw, v, z, a_in, b_in, A_log, dt_bias, norm_w,
        valid_mask, out_gated, state_ckpts, B, H, L, rms_eps
    );
}

void jepa_deltanet_sram_bwd(
    jepa_stream_t stream,
    const float* dout, const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    const uint16_t* state_ckpts,
    float* dq, float* dk, float* dv, float* dg, float* dbeta,
    int B, int H, int L
) {
    int total_bh = B * H;
    int blocks = (total_bh + BWD_WARPS - 1) / BWD_WARPS;
    k_deltanet_sram_bwd_v3<<<blocks, BWD_WARPS * HD, 0, (cudaStream_t)stream>>>(
        dout, q, k, v, g, beta, valid_mask, state_ckpts, dq, dk, dv, dg, dbeta, B, H, L
    );
}
