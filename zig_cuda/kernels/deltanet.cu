#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

/* =========================================================================
 * RTX 3090 (Ampere sm_86) Optimized Register-Resident Gated DeltaNet (HD=32)
 *
 * Optimizations over v1:
 *   1. 4-Warp Multi-Head Blocks (128 threads/block = 4 (B, H) heads per block):
 *      Lifts SM occupancy from 33% (16 warps/SM cap) to 100% (48 warps/SM on sm_86)!
 *   2. Zero-SRAM-Conflict Register Broadcast via __shfl_sync:
 *      Eliminates shared memory sq[]/sk[] completely in forward pass — pure warp-shuffle
 *      register reads! Zero __syncthreads(), zero SRAM bank conflicts!
 *   3. Fused Full-Layer Forward Mega-Kernel (jepa_deltanet_fused_fwd):
 *      Fuses L2-norm(q, k) + gate discretization (-exp(A_log)*softplus(a+dt_bias), sigmoid(b))
 *      + register-resident 32x32 DeltaNet + per-head RMSNorm(o) * silu(z) in ONE kernel!
 *      Eliminates 4 intermediate global-memory tensor roundtrips!
 * ========================================================================= */

static constexpr int HD = 32;
static constexpr int WARPS_PER_BLK = 4;
static constexpr int BWD_WARPS = 2;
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
    float* __restrict__ state_ckpts,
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
            float* dst = state_ckpts + (((size_t)bh * num_ckpts + c_idx) * HD * HD);
            #pragma unroll
            for (int i = 0; i < HD; ++i) dst[i * HD + j] = S_col[i];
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

        // Pure warp-shuffle broadcast of k[i] — zero shared memory, zero bank conflicts!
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

/* Fused Full-Layer Mega-Kernel:
 * Raw (q_raw, k_raw, v, z, a, b) -> L2Norm(q,k) + Gate(A_log, dt_bias) + DeltaNet + RMSNorm(o)*SiLU(z)
 * Eliminates 4 global-memory tensor roundtrips per Gated DeltaNet layer! */
__global__ void k_deltanet_fused_layer_fwd(
    const float* __restrict__ q_raw,      /* (B, H, L, 32) */
    const float* __restrict__ k_raw,      /* (B, H, L, 32) */
    const float* __restrict__ v,          /* (B, H, L, 32) */
    const float* __restrict__ z,          /* (B, H, L, 32) output gate */
    const float* __restrict__ a_in,       /* (B, H, L) decay logit */
    const float* __restrict__ b_in,       /* (B, H, L) write rate logit */
    const float* __restrict__ A_log,      /* (H,) */
    const float* __restrict__ dt_bias,    /* (H,) */
    const float* __restrict__ norm_w,     /* (32,) per-head RMSNorm weight */
    const uint8_t* __restrict__ valid_mask,/* optional (B, L) */
    float* __restrict__ out_gated,        /* (B, H, L, 32) final gated normalized output */
    float* __restrict__ state_ckpts,      /* optional checkpoints */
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
            float* dst = state_ckpts + (((size_t)bh * num_ckpts + c_idx) * HD * HD);
            #pragma unroll
            for (int i = 0; i < HD; ++i) dst[i * HD + j] = S_col[i];
        }

        uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
        size_t vec_off = (bh_base + t) * HD;
        if (!is_valid) {
            out_gated[vec_off + j] = 0.0f;
            continue;
        }

        // In-register L2-normalize q and k via warp XOR reduction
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

        // In-register discretization: g = clamp(-A * softplus(a + dt_bias), min=-10.0)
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

        // In-register per-head RMSNorm(o) * SiLU(z)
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

__global__ void k_deltanet_sram_bwd_2w(
    const float* __restrict__ dout,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ state_ckpts,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dg,
    float* __restrict__ dbeta,
    int B, int H, int L
) {
    int wid = threadIdx.x >> 5;   // 0..1
    int j = threadIdx.x & 31;     // 0..31
    int bh = blockIdx.x * BWD_WARPS + wid;
    if (bh >= B * H) return;
    int b = bh / H;

    float dS_col[HD];
    #pragma unroll
    for (int i = 0; i < HD; ++i) dS_col[i] = 0.0f;

    // 2 warps x 4 steps x 32x32 = 32 KB SRAM -> 6 warps/SM (2x occupancy on RTX 3090!)
    __shared__ float s_Sdec[BWD_WARPS][CKPT_STRIDE][HD][HD];
    __shared__ float s_u[BWD_WARPS][CKPT_STRIDE][HD];
    __shared__ float s_vold[BWD_WARPS][CKPT_STRIDE][HD];
    __shared__ float s_dq[BWD_WARPS][HD];
    __shared__ float s_dk[BWD_WARPS][HD];

    size_t bh_base = (size_t)bh * L;
    int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;

    for (int c = num_ckpts - 1; c >= 0; --c) {
        int t_start = c * CKPT_STRIDE;
        int t_end = min(t_start + CKPT_STRIDE, L);

        float S_col[HD];
        const float* src = state_ckpts + (((size_t)bh * num_ckpts + c) * HD * HD);
        #pragma unroll
        for (int i = 0; i < HD; ++i) S_col[i] = src[i * HD + j];

        for (int t = t_start; t < t_end; ++t) {
            int local = t - t_start;
            uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
            if (!is_valid) {
                s_u[wid][local][j] = 0.0f;
                s_vold[wid][local][j] = 0.0f;
                continue;
            }
            size_t vec_off = (bh_base + t) * HD;
            float kj = k[vec_off + j];
            float vj = v[vec_off + j];
            float alpha = expf(g[bh_base + t]);
            float bt = beta[bh_base + t];

            float v_old = 0.0f;
            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float ki = __shfl_sync(0xffffffffu, kj, i);
                S_col[i] *= alpha;
                s_Sdec[wid][local][i][j] = S_col[i];
                v_old += S_col[i] * ki;
            }
            float u_eff = bt * (vj - v_old);
            s_vold[wid][local][j] = v_old;
            s_u[wid][local][j] = u_eff;
            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float ki = __shfl_sync(0xffffffffu, kj, i);
                S_col[i] += ki * u_eff;
            }
        }

        for (int t = t_end - 1; t >= t_start; --t) {
            int local = t - t_start;
            uint8_t is_valid = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
            size_t vec_off = (bh_base + t) * HD;

            if (!is_valid) {
                dq[vec_off + j] = 0.0f;
                dk[vec_off + j] = 0.0f;
                dv[vec_off + j] = 0.0f;
                if (j == 0) {
                    dg[bh_base + t] = 0.0f;
                    dbeta[bh_base + t] = 0.0f;
                }
                continue;
            }

            float doj = dout[vec_off + j];
            float qj = q[vec_off + j];
            float kj = k[vec_off + j];
            float vj = v[vec_off + j];
            float alpha = expf(g[bh_base + t]);
            float bt = beta[bh_base + t];
            float u_eff = s_u[wid][local][j];
            float v_old = s_vold[wid][local][j];

            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float qi = __shfl_sync(0xffffffffu, qj, i);
                float ki = __shfl_sync(0xffffffffu, kj, i);
                float s_t_ij = s_Sdec[wid][local][i][j] + ki * u_eff;
                dS_col[i] += qi * doj;
                float val = s_t_ij * doj;
                for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
                if (j == 0) s_dq[wid][i] = val;
            }
            __syncwarp();
            dq[vec_off + j] = s_dq[wid][j];

            float du_eff = 0.0f;
            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float ki = __shfl_sync(0xffffffffu, kj, i);
                du_eff += dS_col[i] * ki;
            }
            float dv_old = -bt * du_eff;

            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float val = dS_col[i] * u_eff + s_Sdec[wid][local][i][j] * dv_old;
                for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
                if (j == 0) s_dk[wid][i] = val;
            }
            __syncwarp();
            dk[vec_off + j] = s_dk[wid][j];

            dv[vec_off + j] = bt * du_eff;

            float db_part = du_eff * (vj - v_old);
            for (int off = 16; off > 0; off >>= 1) db_part += __shfl_down_sync(0xffffffffu, db_part, off);
            if (j == 0) dbeta[bh_base + t] = db_part;

            float dg_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < HD; ++i) {
                float ki = __shfl_sync(0xffffffffu, kj, i);
                dS_col[i] += ki * dv_old;
                dg_part += dS_col[i] * s_Sdec[wid][local][i][j];
                dS_col[i] *= alpha;
            }
            for (int off = 16; off > 0; off >>= 1) dg_part += __shfl_down_sync(0xffffffffu, dg_part, off);
            if (j == 0) dg[bh_base + t] = dg_part;
        }
    }
}

void jepa_deltanet_sram_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    float* out, float* final_state, float* state_ckpts,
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
    float* out_gated, float* state_ckpts,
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
    const float* state_ckpts,
    float* dq, float* dk, float* dv, float* dg, float* dbeta,
    int B, int H, int L
) {
    int total_bh = B * H;
    int blocks = (total_bh + BWD_WARPS - 1) / BWD_WARPS;
    k_deltanet_sram_bwd_2w<<<blocks, BWD_WARPS * HD, 0, (cudaStream_t)stream>>>(
        dout, q, k, v, g, beta, valid_mask, state_ckpts, dq, dk, dv, dg, dbeta, B, H, L
    );
}
