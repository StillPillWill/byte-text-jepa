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

/* =========================================================================================================
 * Chunk-parallel DeltaNet backward (used by jepa_deltanet_sram_bwd). Same gradients as k_deltanet_sram_bwd_v3.
 * The only quantity carried across steps in the backward is the 32x32 state gradient dS, and its recurrence is linear:
 *     dS_{t-1} = H_t (dS_t + q_t do_t^T),   H_t = alpha_t (I - beta_t k_t k_t^T)      (invalid step: H = I, no term)
 * so over a chunk of ch steps  dS_start = P dS_end + R,  P = H_1..H_C,  R = sum_t (H_1..H_t) q_t do_t^T,
 * which depends only on the chunk's own q/k/do/g/beta. Three kernels:
 *   1. k_dnc_pr      (all chunks in parallel)  P, R per chunk; lane i holds row i, no cross-lane reductions
 *   2. k_dnc_chain   (sequential over chunks)  dS_end of every chunk, one 32x32 matmul per chunk
 *   3. k_dnc_bwd_steps (all chunks in parallel) the v3 per-step arithmetic, seeded with the chunk's dS_end
 * Before: one warp per (b, h) walked all L steps (128 warps for the byte layers). Now ~B*H*L/16 warps work at once.
 * ========================================================================================================= */
// Chunk length ch (a multiple of CKPT_STRIDE) is picked per call so that B*H*nch warps fill the GPU: the P/R pass
// costs about as much as the step pass, so chunks are only cut as finely as needed for occupancy. nch == 1 is the
// plain serial walk (no P/R pass, no chain).
#ifndef DNC_TARGET_WARPS
#define DNC_TARGET_WARPS 512   // swept on the 3090: 512 best (byte x2.3, backbone x1.07, decoder = serial)
#endif

// One warp per (bh, chunk). Writes P and R (row-major 32x32 each) for the chunk.
__global__ void k_dnc_pr(const float* __restrict__ dout, const float* __restrict__ q, const float* __restrict__ k,
                         const float* __restrict__ g, const float* __restrict__ beta, const uint8_t* __restrict__ valid_mask,
                         float* __restrict__ Pbuf, float* __restrict__ Rbuf, int B, int H, int L, int nch, int ch) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bh = blockIdx.x * BWD_WARPS + wid;
    if (bh >= B * H) return;
    const int chunk = blockIdx.y;
    const int b = bh / H;
    const size_t bh_base = (size_t)bh * L;
    float P[HD], R[HD];
    #pragma unroll
    for (int j = 0; j < HD; ++j) { P[j] = (j == lane) ? 1.0f : 0.0f; R[j] = 0.0f; }
    const int t0 = chunk * ch, t1 = min(L, t0 + ch);
    for (int t = t0; t < t1; ++t) {
        const uint8_t ok = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + t];
        if (!ok) continue;
        const size_t off = (bh_base + t) * HD;
        const float kl = k[off + lane], ql = q[off + lane], dl = dout[off + lane];
        const float alpha = expf(g[bh_base + t]);
        const float bt = beta[bh_base + t];
        // P <- P H_t = alpha (P - beta (P k) k^T)
        float pk = 0.0f;
        #pragma unroll
        for (int j = 0; j < HD; ++j) pk += P[j] * __shfl_sync(0xffffffffu, kl, j);
        const float c = bt * pk;
        #pragma unroll
        for (int j = 0; j < HD; ++j) P[j] = alpha * (P[j] - c * __shfl_sync(0xffffffffu, kl, j));
        // R += (P q) do^T
        float w = 0.0f;
        #pragma unroll
        for (int j = 0; j < HD; ++j) w += P[j] * __shfl_sync(0xffffffffu, ql, j);
        #pragma unroll
        for (int j = 0; j < HD; ++j) R[j] += w * __shfl_sync(0xffffffffu, dl, j);
    }
    const size_t base = (((size_t)bh * nch + chunk) * HD + lane) * HD;
    #pragma unroll
    for (int j = 0; j < HD; ++j) { Pbuf[base + j] = P[j]; Rbuf[base + j] = R[j]; }
}

// One warp per bh, chunks in reverse. Overwrites each chunk's R slot with its dS_end (R is read first).
__global__ void k_dnc_chain(const float* __restrict__ Pbuf, float* __restrict__ Rbuf, int BH, int nch) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bh = blockIdx.x * BWD_WARPS + wid;
    __shared__ float sdS[BWD_WARPS][HD][HD + 1];
    if (bh >= BH) return;
    #pragma unroll
    for (int j = 0; j < HD; ++j) sdS[wid][lane][j] = 0.0f;
    __syncwarp();
    for (int c = nch - 1; c >= 0; --c) {
        const size_t base = (((size_t)bh * nch + c) * HD + lane) * HD;
        float Pr[HD], nw[HD];
        #pragma unroll
        for (int j = 0; j < HD; ++j) { Pr[j] = Pbuf[base + j]; nw[j] = Rbuf[base + j]; }
        #pragma unroll
        for (int j = 0; j < HD; ++j) Rbuf[base + j] = sdS[wid][lane][j];  // dS_end of chunk c
        #pragma unroll 4
        for (int m = 0; m < HD; ++m) {
            const float pm = Pr[m];
            #pragma unroll
            for (int j = 0; j < HD; ++j) nw[j] += pm * sdS[wid][m][j];
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < HD; ++j) sdS[wid][lane][j] = nw[j];  // dS_start of c = dS_end of c-1
        __syncwarp();
    }
}

__global__ void k_dnc_bwd_steps(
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
    const float* __restrict__ dS_end,   // [bh][chunk][i][j]: gradient wrt the state after the chunk's last step; null = 0
    int B, int H, int L, int ch
) {
    int wid = threadIdx.x >> 5;   // 0..1
    int lane = threadIdx.x & 31;  // column j in replay, row i in backward!
    int bh = blockIdx.x * BWD_WARPS + wid;
    if (bh >= B * H) return;
    int b = bh / H;

    const int chunk = blockIdx.y;
    const int nch = gridDim.y;
    float dS_row[HD];
    {
        const float* src = dS_end + (((size_t)bh * nch + chunk) * HD + lane) * HD;
        #pragma unroll
        for (int j = 0; j < HD; ++j) dS_row[j] = (dS_end == nullptr) ? 0.0f : src[j];
    }

    // 2 warps x 4 steps x 32x32 x 2B = 16 KB SRAM (XOR-swizzled -> 0 bank conflicts!)
    __shared__ __half s_Sdec[BWD_WARPS][CKPT_STRIDE][HD][HD];
    __shared__ float s_u[BWD_WARPS][CKPT_STRIDE][HD];
    __shared__ float s_vold[BWD_WARPS][CKPT_STRIDE][HD];

    size_t bh_base = (size_t)bh * L;
    int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;

    const int segs = ch / CKPT_STRIDE;
    const int c_lo = chunk * segs;
    const int c_hi = min(num_ckpts, c_lo + segs);
    for (int c = c_hi - 1; c >= c_lo; --c) {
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

/* DeltaNet forward, tiled (used by jepa_deltanet_sram_fwd): same math and outputs as k_deltanet_sram_fwd_4w.
   The warp loads TILE steps of q/k/v (+g, beta, mask) at once with coalesced float4 loads into shared memory, and
   prefetches the next tile into registers while it computes the current one, so the serial recurrence no longer
   waits on a global load every step. Inside a step, q and k are read as broadcast float4 from shared memory and the
// two 32-term dot products use 4 independent accumulators. Checked equal to the reference to 5e-7 (tests/gpu). */

namespace dnv3 {
static constexpr int HD = 32;
static constexpr int WARPS = 4;
static constexpr int TILE = 16;            // steps per tile
static constexpr int CKPT_STRIDE = 4;
static constexpr int F4_PER_LANE = TILE * HD / 4 / 32;  // float4 per lane per tensor per tile (= 4)

struct TileRegs {
    float4 q[F4_PER_LANE], k[F4_PER_LANE], v[F4_PER_LANE];
    float gb;        // lanes 0..15: g[t0+lane], lanes 16..31: beta[t0+lane-16]
    uint8_t m;       // lanes 0..15: valid[t0+lane]
};

__device__ __forceinline__ void load_tile(TileRegs& r, const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ g,
                                          const float* __restrict__ beta, const uint8_t* __restrict__ vm,
                                          size_t bh_base, size_t mask_base, int t0, int L, int lane) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* q4 = reinterpret_cast<const float4*>(q + (bh_base + t0) * HD);
    const float4* k4 = reinterpret_cast<const float4*>(k + (bh_base + t0) * HD);
    const float4* v4 = reinterpret_cast<const float4*>(v + (bh_base + t0) * HD);
#pragma unroll
    for (int c = 0; c < F4_PER_LANE; c++) {
        const int idx = c * 32 + lane;           // float4 index inside the tile
        const bool ok = t0 + idx / (HD / 4) < L;  // 8 float4 per step
        r.q[c] = ok ? __ldg(q4 + idx) : z;
        r.k[c] = ok ? __ldg(k4 + idx) : z;
        r.v[c] = ok ? __ldg(v4 + idx) : z;
    }
    const int s = lane & (TILE - 1);
    const bool ok = t0 + s < L;
    r.gb = ok ? (lane < TILE ? __ldg(g + bh_base + t0 + s) : __ldg(beta + bh_base + t0 + s)) : 0.f;
    r.m = (ok && lane < TILE) ? ((vm == nullptr) ? 1 : vm[mask_base + t0 + s]) : 0;
}

struct TileSmem {
    float4 q[TILE * HD / 4], k[TILE * HD / 4], v[TILE * HD / 4];
    float g[TILE], beta[TILE];
    uint8_t m[TILE];
};

__device__ __forceinline__ void store_tile(TileSmem& s, const TileRegs& r, int lane) {
#pragma unroll
    for (int c = 0; c < F4_PER_LANE; c++) {
        s.q[c * 32 + lane] = r.q[c];
        s.k[c * 32 + lane] = r.k[c];
        s.v[c * 32 + lane] = r.v[c];
    }
    if (lane < TILE) { s.g[lane] = r.gb; s.m[lane] = r.m; }
    else s.beta[lane - TILE] = r.gb;
}

__global__ void __launch_bounds__(WARPS * 32) k_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, const uint8_t* __restrict__ valid_mask,
    float* __restrict__ out, float* __restrict__ final_state, uint16_t* __restrict__ state_ckpts,
    int B, int H, int L) {
    __shared__ TileSmem smem[WARPS];
    const int wid = threadIdx.x >> 5;
    const int j = threadIdx.x & 31;
    const int bh = blockIdx.x * WARPS + wid;
    if (bh >= B * H) return;
    TileSmem& ts = smem[wid];
    const int b = bh / H;
    const size_t bh_base = (size_t)bh * L;
    const size_t mask_base = (size_t)b * L;
    const int num_ckpts = (L + CKPT_STRIDE - 1) / CKPT_STRIDE;
    const float* vs = reinterpret_cast<const float*>(ts.v);

    float S[HD];
#pragma unroll
    for (int i = 0; i < HD; ++i) S[i] = 0.0f;

    TileRegs nxt;
    load_tile(nxt, q, k, v, g, beta, valid_mask, bh_base, mask_base, 0, L, j);
    for (int t0 = 0; t0 < L; t0 += TILE) {
        __syncwarp();
        store_tile(ts, nxt, j);
        __syncwarp();
        if (t0 + TILE < L) load_tile(nxt, q, k, v, g, beta, valid_mask, bh_base, mask_base, t0 + TILE, L, j);
        const int n_steps = min(TILE, L - t0);
        for (int s = 0; s < n_steps; ++s) {
            const int t = t0 + s;
            if (state_ckpts != nullptr && (t % CKPT_STRIDE == 0)) {
                __half* dst = reinterpret_cast<__half*>(state_ckpts) + (((size_t)bh * num_ckpts + t / CKPT_STRIDE) * HD * HD);
#pragma unroll
                for (int i = 0; i < HD; ++i) dst[i * HD + j] = __float2half(S[i]);
            }
            const size_t off = (bh_base + t) * HD;
            if (!ts.m[s]) {
                out[off + j] = 0.0f;
                continue;
            }
            const float alpha = __expf(ts.g[s]);
            const float bt = ts.beta[s];
            const float vj = vs[s * HD + j];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int c = 0; c < HD / 4; ++c) {
                const float4 kk = ts.k[s * (HD / 4) + c];
                const int i = 4 * c;
                S[i] *= alpha; S[i + 1] *= alpha; S[i + 2] *= alpha; S[i + 3] *= alpha;
                a0 = fmaf(S[i], kk.x, a0);
                a1 = fmaf(S[i + 1], kk.y, a1);
                a2 = fmaf(S[i + 2], kk.z, a2);
                a3 = fmaf(S[i + 3], kk.w, a3);
            }
            const float u = bt * (vj - ((a0 + a1) + (a2 + a3)));
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int c = 0; c < HD / 4; ++c) {
                const float4 kk = ts.k[s * (HD / 4) + c];
                const float4 qq = ts.q[s * (HD / 4) + c];
                const int i = 4 * c;
                S[i] = fmaf(kk.x, u, S[i]);
                S[i + 1] = fmaf(kk.y, u, S[i + 1]);
                S[i + 2] = fmaf(kk.z, u, S[i + 2]);
                S[i + 3] = fmaf(kk.w, u, S[i + 3]);
                o0 = fmaf(S[i], qq.x, o0);
                o1 = fmaf(S[i + 1], qq.y, o1);
                o2 = fmaf(S[i + 2], qq.z, o2);
                o3 = fmaf(S[i + 3], qq.w, o3);
            }
            out[off + j] = (o0 + o1) + (o2 + o3);
        }
    }
    if (final_state != nullptr) {
        float* dst = final_state + (size_t)bh * HD * HD;
#pragma unroll
        for (int i = 0; i < HD; ++i) dst[i * HD + j] = S[i];
    }
}
}  // namespace dnv3

void jepa_deltanet_sram_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const uint8_t* valid_mask,
    float* out, float* final_state, uint16_t* state_ckpts,
    int B, int H, int L
) {
    int blocks = (B * H + dnv3::WARPS - 1) / dnv3::WARPS;
    dnv3::k_fwd<<<blocks, dnv3::WARPS * 32, 0, (cudaStream_t)stream>>>(
        q, k, v, g, beta, valid_mask, out, final_state, state_ckpts, B, H, L
    );
}

/* Reference forward (the previous kernel), kept for tests/gpu comparisons. */
void jepa_deltanet_sram_fwd_ref(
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
    int want = (DNC_TARGET_WARPS + total_bh - 1) / total_bh;          // chunks per sequence for a full GPU
    want = max(1, min(want, (L + CKPT_STRIDE - 1) / CKPT_STRIDE));
    int ch = (L + want - 1) / want;
    ch = ((ch + CKPT_STRIDE - 1) / CKPT_STRIDE) * CKPT_STRIDE;
    const int nch = (L + ch - 1) / ch;
    cudaStream_t s = (cudaStream_t)stream;
    const float* dS_end = nullptr;
    if (nch > 1) {
        // Scratch P / R (R becomes dS_end): 2 x B*H*nch*32*32 floats, grown on demand and kept.
        static float* s_buf = nullptr;
        static size_t s_cap = 0;
        const size_t need = (size_t)2 * total_bh * nch * HD * HD;
        if (need > s_cap) {
            if (s_buf) cudaFree(s_buf);
            cudaMalloc(&s_buf, need * sizeof(float));
            s_cap = need;
        }
        float* Pbuf = s_buf;
        float* Rbuf = s_buf + need / 2;
        const dim3 g2((unsigned)blocks, (unsigned)nch);
        k_dnc_pr<<<g2, BWD_WARPS * HD, 0, s>>>(dout, q, k, g, beta, valid_mask, Pbuf, Rbuf, B, H, L, nch, ch);
        k_dnc_chain<<<blocks, BWD_WARPS * HD, 0, s>>>(Pbuf, Rbuf, total_bh, nch);
        dS_end = Rbuf;
    }
    const dim3 grid((unsigned)blocks, (unsigned)nch);
    k_dnc_bwd_steps<<<grid, BWD_WARPS * HD, 0, s>>>(
        dout, q, k, v, g, beta, valid_mask, state_ckpts, dq, dk, dv, dg, dbeta, dS_end, B, H, L, ch
    );
}

void jepa_deltanet_sram_bwd_ref(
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
