#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

/* =========================================================================
 * Architecture-Specific Fused H-Net Dynamic Cosine Router + Chunk-Ending Packer
 * (Eliminates ~12 separate PyTorch launches & zero CPU-GPU sync on RTX 3090!)
 *
 * Step 1: k_cosine_router_probs
 *   Computes unit-normalized q_t . k_{t-1} in FP32 -> p_t = 0.5 * (1 - sim_t)
 *   Forces b_{L-1} = 1, p_{L-1} = 1.0 (chunk-ending semantics).
 *
 * Step 2: k_pack_chunk_ending
 *   Single-block per sequence b: scans L bytes, assigns byte_to_chunk[b, t],
 *   computes chunk-averaged routing confidence c_k = mean_{t in chunk k} conf_t,
 *   gathers h_byte[t_k] into packed_chunks[b, k, :] (padded up to K_cap with valid_mask).
 *
 * Step 3: k_causal_block_pool
 *   Pools online chunk states strictly within each of M non-overlapping blocks
 *   [i * block_len, (i+1) * block_len) with strictly causal fallback.
 * ========================================================================= */

__global__ void k_cosine_router_probs(
    const float* __restrict__ q,   /* (B, L, D_byte) */
    const float* __restrict__ k,   /* (B, L, D_byte) */
    float* __restrict__ probs,     /* (B, L) FP32 */
    uint8_t* __restrict__ bmask,   /* (B, L) uint8 */
    int B, int L, int D
) {
    int bl = blockIdx.x;
    if (bl >= B * L) return;
    int t = bl % L;

    if (t == L - 1) {
        if (threadIdx.x == 0) {
            probs[bl] = 1.0f;
            bmask[bl] = 1;
        }
        return;
    }
    if (t == 0) {
        if (threadIdx.x == 0) {
            probs[bl] = 0.5f;
            bmask[bl] = 1; // or 0; match PyTorch: sim[:, 0] = 0 -> p = 0.5 -> b = 1
        }
        return;
    }

    const float* qt = q + (size_t)bl * D;
    const float* km1 = k + (size_t)(bl - 1) * D;

    float dq = 0.0f, dk = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qv = qt[d];
        float kv = km1[d];
        dq += qv * qv;
        dk += kv * kv;
        dot += qv * kv;
    }

    __shared__ float smem[96];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        dq += __shfl_down_sync(0xffffffffu, dq, off);
        dk += __shfl_down_sync(0xffffffffu, dk, off);
        dot += __shfl_down_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) {
        smem[wid] = dq;
        smem[32 + wid] = dk;
        smem[64 + wid] = dot;
    }
    __syncthreads();

    if (wid == 0) {
        int nw = blockDim.x >> 5;
        dq = (lane < nw) ? smem[lane] : 0.0f;
        dk = (lane < nw) ? smem[32 + lane] : 0.0f;
        dot = (lane < nw) ? smem[64 + lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            dq += __shfl_down_sync(0xffffffffu, dq, off);
            dk += __shfl_down_sync(0xffffffffu, dk, off);
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) {
            float sim = dot * rsqrtf(dq + 1e-12f) * rsqrtf(dk + 1e-12f);
            float p = fminf(fmaxf(0.5f * (1.0f - sim), 1e-6f), 1.0f - 1e-6f);
            probs[bl] = p;
            bmask[bl] = (p >= 0.5f) ? 1 : 0;
        }
    }
}

__global__ void k_pack_chunk_ending(
    const float* __restrict__ h_byte,    /* (B, L, D_byte) */
    const float* __restrict__ probs,     /* (B, L) */
    const uint8_t* __restrict__ bmask,   /* (B, L) */
    float* __restrict__ packed_h,        /* (B, K_cap, D_byte) */
    float* __restrict__ chunk_conf,      /* (B, K_cap) */
    int32_t* __restrict__ chunk_ends,    /* (B, K_cap) */
    uint8_t* __restrict__ valid_mask,    /* (B, K_cap) */
    int32_t* __restrict__ chunk_counts,  /* (B,) */
    int B, int L, int D, int K_cap
) {
    int b = blockIdx.x;
    if (b >= B) return;

    __shared__ int s_ends[1024];
    __shared__ float s_conf[1024];
    __shared__ int s_count;

    // Thread 0 performs fast linear scan over L <= 1024 bytes (~2 microseconds in L1)
    if (threadIdx.x == 0) {
        int k = 0;
        float conf_sum = 0.0f;
        int len = 0;
        const float* pb = probs + (size_t)b * L;
        const uint8_t* bb = bmask + (size_t)b * L;
        for (int t = 0; t < L; ++t) {
            uint8_t is_end = bb[t];
            conf_sum += is_end ? pb[t] : (1.0f - pb[t]);
            len += 1;
            if (is_end && k < K_cap) {
                s_ends[k] = t;
                s_conf[k] = conf_sum / (float)len;
                k++;
                conf_sum = 0.0f;
                len = 0;
            }
        }
        s_count = k;
        chunk_counts[b] = k;
    }
    __syncthreads();

    int K_b = s_count;
    const float* hb = h_byte + (size_t)b * L * D;
    float* dst_h = packed_h + (size_t)b * K_cap * D;
    float* dst_c = chunk_conf + (size_t)b * K_cap;
    int32_t* dst_e = chunk_ends + (size_t)b * K_cap;
    uint8_t* dst_v = valid_mask + (size_t)b * K_cap;

    for (int k = threadIdx.x; k < K_cap; k += blockDim.x) {
        if (k < K_b) {
            dst_e[k] = s_ends[k];
            dst_c[k] = s_conf[k];
            dst_v[k] = 1;
        } else {
            dst_e[k] = 0;
            dst_c[k] = 0.0f;
            dst_v[k] = 0;
        }
    }
    __syncthreads();

    // Parallel gather of h_byte[t_k] -> packed_h[k]
    int total = K_cap * D;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int k = idx / D;
        int d = idx % D;
        if (k < K_b) {
            int t_k = s_ends[k];
            dst_h[idx] = hb[(size_t)t_k * D + d];
        } else {
            dst_h[idx] = 0.0f;
        }
    }
}

__global__ void k_causal_block_pool(
    const float* __restrict__ h_online,    /* (B, K_cap, D) */
    const int32_t* __restrict__ chunk_ends,/* (B, K_cap) */
    const uint8_t* __restrict__ valid_mask,/* (B, K_cap) */
    float* __restrict__ h_blocks,          /* (B, M, D) */
    int B, int K_cap, int D, int M, int block_len
) {
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int i = bm % M;
    int lo = i * block_len;
    int hi = (i + 1) * block_len;

    const float* hb = h_online + (size_t)b * K_cap * D;
    const int32_t* eb = chunk_ends + (size_t)b * K_cap;
    const uint8_t* vb = valid_mask + (size_t)b * K_cap;
    float* out = h_blocks + (size_t)bm * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        int count = 0;
        int last_valid = 0;
        for (int k = 0; k < K_cap; ++k) {
            if (!vb[k]) break;
            int tk = eb[k];
            if (tk < hi) last_valid = k;
            if (tk >= lo && tk < hi) {
                sum += hb[(size_t)k * D + d];
                count++;
            }
        }
        out[d] = (count > 0) ? (sum / (float)count) : hb[(size_t)last_valid * D + d];
    }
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
    int B, int L, int D_byte, int K_cap
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_cosine_router_probs<<<B * L, 128, 0, s>>>(router_q, router_k, probs, bmask, B, L, D_byte);
    k_pack_chunk_ending<<<B, 256, 0, s>>>(
        h_byte, probs, bmask, packed_h, chunk_conf, chunk_ends, valid_mask, chunk_counts,
        B, L, D_byte, K_cap
    );
}

void jepa_causal_block_pool(
    jepa_stream_t stream,
    const float* h_online,
    const int32_t* chunk_ends,
    const uint8_t* valid_mask,
    float* h_blocks,
    int B, int K_cap, int D, int M, int block_len
) {
    k_causal_block_pool<<<B * M, 256, 0, (cudaStream_t)stream>>>(
        h_online, chunk_ends, valid_mask, h_blocks, B, K_cap, D, M, block_len
    );
}
