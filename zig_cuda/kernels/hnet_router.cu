#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

/* =========================================================================
 * RTX 3090 (sm_86) Optimized H-Net Dynamic Cosine Router + Warp-Ballot Packer
 *   1. k_cosine_router_probs_w32: 1 warp per byte, float4 loads, zero SRAM!
 *   2. k_pack_chunk_ending_ballot: __ballot_sync + __popc 32-byte parallel
 *      boundary prefix-sum + float4 coalesced chunk gather!
 *   3. k_causal_block_pool_f4: single-scan bounds + float4 coalesced pooling!
 *   4. jepa_router_ratio_loss_bwd: exact FP32 STE boundary-rate + H-Net LB loss!
 * ========================================================================= */

static __device__ __forceinline__ float warp_reduce_sum_h(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_cosine_router_probs_w32(
    const float* __restrict__ q,   /* (B, L, D_byte) */
    const float* __restrict__ k,   /* (B, L, D_byte) */
    float* __restrict__ probs,     /* (B, L) FP32 */
    uint8_t* __restrict__ bmask,   /* (B, L) uint8 */
    int B, int L, int D
) {
    // 4 warps per block = 4 tokens per block (128 threads/block -> 100% SM occupancy)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bl = blockIdx.x * 4 + wid;
    if (bl >= B * L) return;
    int t = bl % L;

    if (t == L - 1) {
        if (lane == 0) { probs[bl] = 1.0f; bmask[bl] = 1; }
        return;
    }
    if (t == 0) {
        if (lane == 0) { probs[bl] = 0.5f; bmask[bl] = 1; }
        return;
    }

    int D4 = D >> 2;
    const float4* qt = reinterpret_cast<const float4*>(q + (size_t)bl * D);
    const float4* km1 = reinterpret_cast<const float4*>(k + (size_t)(bl - 1) * D);

    float dq = 0.0f, dk = 0.0f, dot = 0.0f;
    for (int i = lane; i < D4; i += 32) {
        float4 qv = qt[i];
        float4 kv = km1[i];
        dq += qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        dk += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    }

    dq = warp_reduce_sum_h(dq);
    dk = warp_reduce_sum_h(dk);
    dot = warp_reduce_sum_h(dot);

    if (lane == 0) {
        float sim = dot * rsqrtf(dq + 1e-12f) * rsqrtf(dk + 1e-12f);
        float p = fminf(fmaxf(0.5f * (1.0f - sim), 1e-6f), 1.0f - 1e-6f);
        probs[bl] = p;
        bmask[bl] = (p >= 0.5f) ? 1 : 0;
    }
}

/* Warp-ballot parallel boundary scan + vectorized float4 chunk-ending gather */
__global__ void k_pack_chunk_ending_ballot(
    const float* __restrict__ h_byte,    /* (B, L, D_byte) */
    const float* __restrict__ probs,     /* (B, L) */
    const uint8_t* __restrict__ bmask,   /* (B, L) */
    float* __restrict__ packed_h,        /* (B, K_cap, D_byte) */
    float* __restrict__ chunk_conf,      /* (B, K_cap) */
    int32_t* __restrict__ chunk_ends,    /* (B, K_cap) */
    uint8_t* __restrict__ valid_mask,    /* (B, K_cap) */
    int32_t* __restrict__ chunk_counts,  /* (B,) */
    int B, int L, int D, int K_cap,
    int32_t* __restrict__ raw_counts     /* optional (B,): boundary count before the K_cap clamp */
) {
    int b = blockIdx.x;
    if (b >= B) return;

    __shared__ int s_ends[1024];
    __shared__ float s_ps_conf[2049]; // inclusive prefix sum (supports seq_len up to 2048!)
    __shared__ int s_count;

    const float* pb = probs + (size_t)b * L;
    const uint8_t* bb = bmask + (size_t)b * L;

    // Warp 0: 32-byte parallel ballot scan for boundary positions + prefix-sum of byte confidences!
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int k_offset = 0;
        float running_conf = 0.0f;
        if (lane == 0) s_ps_conf[0] = 0.0f;

        for (int base = 0; base < L; base += 32) {
            int t = base + lane;
            bool in_rng = (t < L);
            uint8_t is_end = in_rng ? bb[t] : 0;
            float c_val = in_rng ? (is_end ? pb[t] : (1.0f - pb[t])) : 0.0f;

            // Warp inclusive scan of c_val
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, c_val, off);
                if (lane >= off) c_val += prev;
            }
            if (in_rng) s_ps_conf[t + 1] = running_conf + c_val;
            running_conf += __shfl_sync(0xffffffffu, c_val, 31);

            // Warp ballot prefix-count of boundary bits (32 bytes in 1 cycle!)
            unsigned mask = __ballot_sync(0xffffffffu, is_end != 0);
            int local_rank = __popc(mask & ((1u << lane) - 1u));
            if (is_end) {
                int k = k_offset + local_rank;
                if (k < K_cap) s_ends[k] = t;
            }
            k_offset += __popc(mask);
        }
        if (lane == 0) {
            int final_k = (k_offset < K_cap) ? k_offset : K_cap;
            s_count = final_k;
            chunk_counts[b] = final_k;
            if (raw_counts != nullptr) raw_counts[b] = k_offset;
        }
    }
    __syncthreads();

    int K_b = s_count;
    float* dst_c = chunk_conf + (size_t)b * K_cap;
    int32_t* dst_e = chunk_ends + (size_t)b * K_cap;
    uint8_t* dst_v = valid_mask + (size_t)b * K_cap;

    // Parallel O(1) chunk-averaged confidence using prefix sum s_ps_conf!
    for (int k = threadIdx.x; k < K_cap; k += blockDim.x) {
        if (k < K_b) {
            int end_t = s_ends[k];
            int start_t = (k == 0) ? 0 : (s_ends[k - 1] + 1);
            float avg_c = (s_ps_conf[end_t + 1] - s_ps_conf[start_t]) / (float)(end_t - start_t + 1);
            dst_e[k] = end_t;
            dst_c[k] = avg_c;
            dst_v[k] = 1;
        } else {
            dst_e[k] = 0;
            dst_c[k] = 0.0f;
            dst_v[k] = 0;
        }
    }

    // Causal Intra-Chunk Mean+End Pooling (v17.1): 0.5 * h_byte[t_k] + 0.5 * mean(h_byte[start_t..t_k]).
    // 100% strictly causal (only bytes <= t_k) and preserves ALL ~6 bytes per chunk instead of throwing away 5/6!
    int D4 = D >> 2;
    const float4* hb4 = reinterpret_cast<const float4*>(h_byte + (size_t)b * L * D);
    float4* dst_h4 = reinterpret_cast<float4*>(packed_h + (size_t)b * K_cap * D);
    int total4 = K_cap * D4;
    for (int idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        int k = idx / D4;
        int d4 = idx % D4;
        if (k < K_b) {
            int end_t = s_ends[k];
            int start_t = (k == 0) ? 0 : (s_ends[k - 1] + 1);
            int len = end_t - start_t + 1;
            if (len < 1) { start_t = end_t; len = 1; }
            float w_mean = 0.5f / (float)len;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = start_t; t <= end_t; ++t) {
                float4 v = hb4[(size_t)t * D4 + d4];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            float4 ve = hb4[(size_t)end_t * D4 + d4];
            dst_h4[idx] = make_float4(
                acc.x * w_mean + 0.5f * ve.x,
                acc.y * w_mean + 0.5f * ve.y,
                acc.z * w_mean + 0.5f * ve.z,
                acc.w * w_mean + 0.5f * ve.w
            );
        } else {
            dst_h4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

__global__ void k_causal_block_pool_f4(
    const float* __restrict__ h_online,
    const int32_t* __restrict__ chunk_ends,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ h_blocks,
    int B, int K_cap, int D, int M, int block_len
) {
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int i = bm % M;
    int lo = i * block_len;
    int hi = (i + 1) * block_len;

    const int32_t* eb = chunk_ends + (size_t)b * K_cap;
    const uint8_t* vb = valid_mask + (size_t)b * K_cap;

    // Thread 0 finds [k_lo, k_hi) and last_valid ONCE (zero repeated index scans!)
    __shared__ int s_klo, s_khi, s_last;
    if (threadIdx.x == 0) {
        int klo = -1, khi = -1, last_v = 0;
        for (int k = 0; k < K_cap; ++k) {
            if (!vb[k]) break;
            int tk = eb[k];
            if (tk < hi) last_v = k;
            if (tk >= lo && tk < hi) {
                if (klo < 0) klo = k;
                khi = k + 1;
            }
        }
        s_klo = klo;
        s_khi = khi;
        s_last = last_v;
    }
    __syncthreads();

    int D4 = D >> 2;
    const float4* hb4 = reinterpret_cast<const float4*>(h_online + (size_t)b * K_cap * D);
    float4* out4 = reinterpret_cast<float4*>(h_blocks + (size_t)bm * D);
    int klo = s_klo, khi = s_khi, last_v = s_last;

    if (klo >= 0) {
        // 50% causal boundary chunk (khi-1) + 50% block mean -> preserves exact sentence boundary for in-doc prediction!
        float half_inv = 0.5f / (float)(khi - klo);
        int k_last = khi - 1;
        for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = klo; k < khi; ++k) {
                float4 v = hb4[(size_t)k * D4 + d4];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            float4 vl = hb4[(size_t)k_last * D4 + d4];
            acc.x = acc.x * half_inv + 0.5f * vl.x;
            acc.y = acc.y * half_inv + 0.5f * vl.y;
            acc.z = acc.z * half_inv + 0.5f * vl.z;
            acc.w = acc.w * half_inv + 0.5f * vl.w;
            out4[d4] = acc;
        }
    } else {
        for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
            out4[d4] = hb4[(size_t)last_v * D4 + d4];
        }
    }
}

/* Exact FP32 H-Net STE Boundary-Rate + Load-Balancing Ratio Loss & dprobs */
__global__ void k_router_ratio_accum(
    const float* __restrict__ probs, const uint8_t* __restrict__ bmask,
    float* __restrict__ sum_b, float* __restrict__ sum_p, int B, int L
) {
    int Lm1 = L - 1;
    int total = B * Lm1;
    float sb = 0.0f, sp = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        int b = idx / Lm1;
        int t = idx % Lm1;
        size_t off = (size_t)b * L + t;
        sb += (float)bmask[off];
        sp += probs[off];
    }
    __shared__ float s1[8], s2[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sb = warp_reduce_sum_h(sb);
    sp = warp_reduce_sum_h(sp);
    if (lane == 0) { s1[wid] = sb; s2[wid] = sp; }
    __syncthreads();
    int nw = blockDim.x >> 5;
    float t1 = (threadIdx.x < nw) ? s1[lane] : 0.0f;
    float t2 = (threadIdx.x < nw) ? s2[lane] : 0.0f;
    if (wid == 0) { t1 = warp_reduce_sum_h(t1); t2 = warp_reduce_sum_h(t2); }
    if (threadIdx.x == 0) {
        atomicAdd(sum_b, t1);
        atomicAdd(sum_p, t2);
    }
}

__global__ void k_router_ratio_bwd(
    const float* __restrict__ sum_b, const float* __restrict__ sum_p,
    float* __restrict__ dprobs, float* __restrict__ out_loss,
    int B, int L, float target_ratio, float loss_weight
) {
    int Lm1 = L - 1;
    int total = B * Lm1;
    float inv_n = 1.0f / (float)total;
    float F_act = (*sum_b) * inv_n;
    float G_prob = (*sum_p) * inv_n;
    float target_rate = 1.0f / target_ratio;
    float N = target_ratio;

    float rate_diff = F_act - target_rate;
    float lb = (N / (N - 1.0f)) * ((N - 1.0f) * F_act * G_prob + (1.0f - F_act) * (1.0f - G_prob));
    float lb_excess = fmaxf(lb - 1.0f, 0.0f);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_loss = 10.0f * rate_diff * rate_diff + 0.25f * lb_excess;
    }

    // dL/dp_t (exact STE derivative wrt mean(p) + active LB hinge)
    float d_rate = 20.0f * rate_diff * inv_n;
    float d_lb = (lb > 1.0f) ? (0.25f * (N / (N - 1.0f)) * (N * F_act - 1.0f) * inv_n) : 0.0f;
    float dp = loss_weight * (d_rate + d_lb);

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < B * L; idx += blockDim.x * gridDim.x) {
        int t = idx % L;
        dprobs[idx] = (t < Lm1) ? dp : 0.0f;
    }
}

__global__ void k_pack_from_ends_f4(
    const float* __restrict__ h_byte,
    const int32_t* __restrict__ chunk_ends,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ packed_h,
    int B, int L, int D, int K_cap
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int D4 = D >> 2;
    const float4* hb4 = reinterpret_cast<const float4*>(h_byte + (size_t)b * L * D);
    float4* dst4 = reinterpret_cast<float4*>(packed_h + (size_t)b * K_cap * D);
    const int32_t* ends = chunk_ends + (size_t)b * K_cap;
    const uint8_t* valid = valid_mask + (size_t)b * K_cap;
    const int total4 = K_cap * D4;
    for (int idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const int k = idx / D4;
        const int d4 = idx % D4;
        if (valid[k]) {
            const int end_t = ends[k];
            int start_t = (k == 0) ? 0 : (ends[k - 1] + 1);
            int len = end_t - start_t + 1;
            if (len < 1) { start_t = end_t; len = 1; }
            const float w_mean = 0.5f / (float)len;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = start_t; t <= end_t; ++t) {
                float4 v = hb4[(size_t)t * D4 + d4];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            float4 ve = hb4[(size_t)end_t * D4 + d4];
            dst4[idx] = make_float4(
                acc.x * w_mean + 0.5f * ve.x,
                acc.y * w_mean + 0.5f * ve.y,
                acc.z * w_mean + 0.5f * ve.z,
                acc.w * w_mean + 0.5f * ve.w
            );
        } else {
            dst4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

void jepa_hnet_route_probs_only(
    jepa_stream_t stream,
    const float* router_q,
    const float* router_k,
    float* probs,
    uint8_t* bmask,
    int B, int L, int D_byte
) {
    cudaStream_t s = (cudaStream_t)stream;
    int router_blocks = (B * L + 3) / 4;
    k_cosine_router_probs_w32<<<router_blocks, 128, 0, s>>>(router_q, router_k, probs, bmask, B, L, D_byte);
}

void jepa_hnet_pack_from_ends(
    jepa_stream_t stream,
    const float* h_byte,
    const int32_t* chunk_ends,
    const uint8_t* valid_mask,
    float* packed_h,
    int B, int L, int D_byte, int K_cap
) {
    k_pack_from_ends_f4<<<B, 256, 0, (cudaStream_t)stream>>>(h_byte, chunk_ends, valid_mask, packed_h, B, L, D_byte, K_cap);
}

void jepa_hnet_route_and_pack(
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
    int B, int L, int D_byte, int K_cap,
    int32_t* raw_counts
) {
    cudaStream_t s = (cudaStream_t)stream;
    int router_blocks = (B * L + 3) / 4;
    k_cosine_router_probs_w32<<<router_blocks, 128, 0, s>>>(router_q, router_k, probs, bmask, B, L, D_byte);
    k_pack_chunk_ending_ballot<<<B, 256, 0, s>>>(
        h_byte, probs, bmask, packed_h, chunk_conf, chunk_ends, valid_mask, chunk_counts,
        B, L, D_byte, K_cap, raw_counts
    );
}

void jepa_router_ratio_loss_bwd(
    jepa_stream_t stream,
    const float* probs,
    const uint8_t* bmask,
    float* dprobs,
    float* out_loss,
    float* scratch_2f,
    int B, int L,
    float target_ratio,
    float loss_weight
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(scratch_2f, 0, 2 * sizeof(float), s);
    int total = B * (L - 1);
    int blocks = (total + 255) / 256;
    if (blocks > 256) blocks = 256;
    k_router_ratio_accum<<<blocks, 256, 0, s>>>(probs, bmask, scratch_2f, scratch_2f + 1, B, L);
    int b2 = (B * L + 255) / 256;
    if (b2 > 256) b2 = 256;
    k_router_ratio_bwd<<<b2, 256, 0, s>>>(
        scratch_2f, scratch_2f + 1, dprobs, out_loss, B, L, target_ratio, loss_weight
    );
}

/* Exact backward of Causal Intra-Chunk Mean+End Pooling (v17.1):
 *   Chunks [start_t .. end_t] partition [0 .. ends[K_b-1]] disjointly -> zero race conditions, zero atomics!
 *   Gives 100% of bytes in every word/chunk direct residual gradient instead of only 1/6! */
__global__ void k_hnet_pack_bwd(
    const float* __restrict__ dpacked_h,
    const int32_t* __restrict__ chunk_ends,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ dh_byte,
    int B, int L, int D, int K_cap
) {
    int bk = blockIdx.x;
    if (bk >= B * K_cap) return;
    int b = bk / K_cap;
    int k = bk % K_cap;
    if (!valid_mask[(size_t)b * K_cap + k]) return;
    int end_t = chunk_ends[(size_t)b * K_cap + k];
    int start_t = (k == 0) ? 0 : (chunk_ends[(size_t)b * K_cap + k - 1] + 1);
    int len = end_t - start_t + 1;
    if (len < 1) { start_t = end_t; len = 1; }
    float w_mean = 0.5f / (float)len;
    float w_end = 0.5f + w_mean;
    const float* src = dpacked_h + (size_t)bk * D;
    float* hb_base = dh_byte + (size_t)b * L * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = src[d];
        float gm = g * w_mean;
        for (int t = start_t; t < end_t; ++t) {
            hb_base[(size_t)t * D + d] = gm;
        }
        hb_base[(size_t)end_t * D + d] = g * w_end;
    }
}

void jepa_hnet_pack_bwd(
    jepa_stream_t stream,
    const float* dpacked_h, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_byte, int B, int L, int D, int K_cap
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(dh_byte, 0, (size_t)B * L * D * sizeof(float), s);
    k_hnet_pack_bwd<<<B * K_cap, 128, 0, s>>>(dpacked_h, chunk_ends, valid_mask, dh_byte, B, L, D, K_cap);
}

/* Zero-mean per-document H-Net Straight-Through confidence gradient into router probs:
 *   For valid chunks k of doc b ending at t_k: g_k = dot(dpacked_h[b, k], h_byte[b, t_k]).
 *   Subtracting mean_k(g_k) keeps net push on compression ratio == 0 while teaching router_q/k
 *   consistent word/space/morpheme boundaries directly from JEPA! */
__global__ void k_hnet_ste_bwd(
    const float* __restrict__ dpacked_h,
    const float* __restrict__ h_byte,
    const int32_t* __restrict__ chunk_ends,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ dprobs,
    int L, int D, int K_cap, float ste_scale
) {
    __shared__ float s_g[512];
    __shared__ float s_mean;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int K_lim = (K_cap < 512) ? K_cap : 512;

    for (int k = tid; k < K_lim; k += blockDim.x) {
        if (valid_mask[(size_t)b * K_cap + k]) {
            int t_k = chunk_ends[(size_t)b * K_cap + k];
            if (t_k > 0 && t_k < L - 1) {
                const float* dp = dpacked_h + ((size_t)b * K_cap + k) * D;
                const float* hb = h_byte + ((size_t)b * L + t_k) * D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += dp[d] * hb[d];
                s_g[k] = acc;
            } else {
                s_g[k] = 0.0f;
            }
        } else {
            s_g[k] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        int cnt = 0;
        for (int k = 0; k < K_lim; ++k) {
            if (valid_mask[(size_t)b * K_cap + k]) {
                int t_k = chunk_ends[(size_t)b * K_cap + k];
                if (t_k > 0 && t_k < L - 1) { sum += s_g[k]; cnt++; }
            }
        }
        s_mean = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
    }
    __syncthreads();
    const float m = s_mean;
    for (int k = tid; k < K_lim; k += blockDim.x) {
        if (valid_mask[(size_t)b * K_cap + k]) {
            int t_k = chunk_ends[(size_t)b * K_cap + k];
            if (t_k > 0 && t_k < L - 1) {
                dprobs[(size_t)b * L + t_k] += ste_scale * (s_g[k] - m);
            }
        }
    }
}

void jepa_hnet_ste_bwd(
    jepa_stream_t stream,
    const float* dpacked_h, const float* h_byte,
    const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dprobs, int B, int L, int D, int K_cap, float ste_scale
) {
    if (B <= 0 || K_cap <= 0 || ste_scale == 0.0f) return;
    k_hnet_ste_bwd<<<B, 128, 0, (cudaStream_t)stream>>>(dpacked_h, h_byte, chunk_ends, valid_mask, dprobs, L, D, K_cap, ste_scale);
}

/* Exact backward of k_cosine_router_probs_w32: dprobs (B, L) -> d_rq (B, L, D), d_rk (B, L, D)
 * p_t = 0.5 * (1 - q_hat_t . k_hat_{t-1})  =>  dp/dsim = -0.5
 * dL/dq_t     = (-0.5 * dprobs[t]) * (k_hat_{t-1} - sim_t * q_hat_t) / ||q_t||
 * dL/dk_{t-1} = (-0.5 * dprobs[t]) * (q_hat_t     - sim_t * k_hat_{t-1}) / ||k_{t-1}||
 */
__global__ void k_cosine_router_bwd_w32(
    const float* __restrict__ dprobs,
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ dq,
    float* __restrict__ dk,
    int B, int L, int D
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bl = blockIdx.x * 4 + wid;
    if (bl >= B * L) return;
    int t = bl % L;
    if (t == 0 || t == L - 1) return;

    float dsim = -0.5f * dprobs[bl];
    if (dsim == 0.0f) return;

    int D4 = D >> 2;
    const float4* qt = reinterpret_cast<const float4*>(q + (size_t)bl * D);
    const float4* km1 = reinterpret_cast<const float4*>(k + (size_t)(bl - 1) * D);

    float nq = 0.0f, nk = 0.0f, dot = 0.0f;
    for (int i = lane; i < D4; i += 32) {
        float4 qv = qt[i], kv = km1[i];
        nq += qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w;
        nk += kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
        dot += qv.x*kv.x + qv.y*kv.y + qv.z*kv.z + qv.w*kv.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nq += __shfl_xor_sync(0xffffffffu, nq, off);
        nk += __shfl_xor_sync(0xffffffffu, nk, off);
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }

    float inv_q = rsqrtf(nq + 1e-12f);
    float inv_k = rsqrtf(nk + 1e-12f);
    float sim = dot * inv_q * inv_k;

    float4* dqt = reinterpret_cast<float4*>(dq + (size_t)bl * D);
    float4* dkm1 = reinterpret_cast<float4*>(dk + (size_t)(bl - 1) * D);
    for (int i = lane; i < D4; i += 32) {
        float4 qv = qt[i], kv = km1[i];
        float4 qh = make_float4(qv.x*inv_q, qv.y*inv_q, qv.z*inv_q, qv.w*inv_q);
        float4 kh = make_float4(kv.x*inv_k, kv.y*inv_k, kv.z*inv_k, kv.w*inv_k);
        float4 gq = make_float4(
            dsim * (kh.x - sim * qh.x) * inv_q,
            dsim * (kh.y - sim * qh.y) * inv_q,
            dsim * (kh.z - sim * qh.z) * inv_q,
            dsim * (kh.w - sim * qh.w) * inv_q
        );
        float4 gk = make_float4(
            dsim * (qh.x - sim * kh.x) * inv_k,
            dsim * (qh.y - sim * kh.y) * inv_k,
            dsim * (qh.z - sim * kh.z) * inv_k,
            dsim * (qh.w - sim * kh.w) * inv_k
        );
        dqt[i] = gq;
        dkm1[i] = gk;
    }
}

void jepa_cosine_router_bwd(
    jepa_stream_t stream,
    const float* dprobs, const float* rq, const float* rk,
    float* d_rq, float* d_rk, int B, int L, int D_byte
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(d_rq, 0, (size_t)B * L * D_byte * sizeof(float), s);
    cudaMemsetAsync(d_rk, 0, (size_t)B * L * D_byte * sizeof(float), s);
    k_cosine_router_bwd_w32<<<(B * L + 3) / 4, 128, 0, s>>>(dprobs, rq, rk, d_rq, d_rk, B, L, D_byte);
}
