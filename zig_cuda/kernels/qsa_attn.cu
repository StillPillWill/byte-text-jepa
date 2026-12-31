#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

/* =========================================================================
 * Fused Causal GQA / QSA Attention (head_dim == 32) for RTX 3090 (sm_86)
 *   - 1 CUDA block per (batch, head, query_pos), 32 threads (1 warp)
 *   - Online numerically stable softmax in FP32 with causal + padding mask
 *   - Exact backward pass (dq, dk, dv) via atomicAdd on GQA kv_heads
 * ========================================================================= */

static constexpr int HD = 32;

__global__ void k_qsa_gqa_fwd(
    const float* __restrict__ q,          /* (B, H_q, L, 32) */
    const float* __restrict__ k,          /* (B, H_kv, L, 32) */
    const float* __restrict__ v,          /* (B, H_kv, L, 32) */
    const uint8_t* __restrict__ valid_mask,/* optional (B, L) */
    float* __restrict__ out,              /* (B, H_q, L, 32) */
    float* __restrict__ lse,              /* (B, H_q, L) log-sum-exp for exact backward */
    int B, int H_q, int H_kv, int L
) {
    int bhq = blockIdx.x;
    int t = blockIdx.y;
    if (bhq >= B * H_q || t >= L) return;

    int b = bhq / H_q;
    int hq = bhq % H_q;
    int groups = H_q / H_kv;
    int hkv = hq / groups;
    int d = threadIdx.x; // 0..31

    if (valid_mask != nullptr && !valid_mask[(size_t)b * L + t]) {
        out[((size_t)bhq * L + t) * HD + d] = 0.0f;
        if (d == 0 && lse != nullptr) lse[(size_t)bhq * L + t] = 0.0f;
        return;
    }

    const float scale = rsqrtf((float)HD);
    float qd = q[((size_t)bhq * L + t) * HD + d];

    const float* k_base = k + ((size_t)b * H_kv + hkv) * L * HD;
    const float* v_base = v + ((size_t)b * H_kv + hkv) * L * HD;

    // Online softmax over causal keys s = 0..t
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int s = 0; s <= t; ++s) {
        if (valid_mask != nullptr && !valid_mask[(size_t)b * L + s]) continue;
        float ks = k_base[(size_t)s * HD + d];
        float vs = v_base[(size_t)s * HD + d];

        float dot = qd * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float score = dot * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * vs;
        m_max = m_new;
    }

    out[((size_t)bhq * L + t) * HD + d] = acc / fmaxf(l_sum, 1e-12f);
    if (d == 0 && lse != nullptr) {
        lse[(size_t)bhq * L + t] = m_max + logf(fmaxf(l_sum, 1e-12f));
    }
}

__global__ void k_qsa_gqa_bwd(
    const float* __restrict__ dout,       /* (B, H_q, L, 32) */
    const float* __restrict__ out,        /* (B, H_q, L, 32) */
    const float* __restrict__ lse,        /* (B, H_q, L) */
    const float* __restrict__ q,          /* (B, H_q, L, 32) */
    const float* __restrict__ k,          /* (B, H_kv, L, 32) */
    const float* __restrict__ v,          /* (B, H_kv, L, 32) */
    const uint8_t* __restrict__ valid_mask,/* optional (B, L) */
    float* __restrict__ dq,               /* (B, H_q, L, 32) */
    float* __restrict__ dk,               /* (B, H_kv, L, 32) zero-init before launch */
    float* __restrict__ dv,               /* (B, H_kv, L, 32) zero-init before launch */
    int B, int H_q, int H_kv, int L
) {
    int bhq = blockIdx.x;
    int t = blockIdx.y;
    if (bhq >= B * H_q || t >= L) return;

    int b = bhq / H_q;
    int hq = bhq % H_q;
    int groups = H_q / H_kv;
    int hkv = hq / groups;
    int d = threadIdx.x; // 0..31

    size_t q_off = ((size_t)bhq * L + t) * HD;
    if (valid_mask != nullptr && !valid_mask[(size_t)b * L + t]) {
        dq[q_off + d] = 0.0f;
        return;
    }

    const float scale = rsqrtf((float)HD);
    float qd = q[q_off + d];
    float dod = dout[q_off + d];
    float od = out[q_off + d];
    float lse_t = lse[(size_t)bhq * L + t];

    // D_t = sum_d dout_t[d] * out_t[d]
    float D_t = dod * od;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) D_t += __shfl_xor_sync(0xffffffffu, D_t, off);

    const float* k_base = k + ((size_t)b * H_kv + hkv) * L * HD;
    const float* v_base = v + ((size_t)b * H_kv + hkv) * L * HD;
    float* dk_base = dk + ((size_t)b * H_kv + hkv) * L * HD;
    float* dv_base = dv + ((size_t)b * H_kv + hkv) * L * HD;

    float dqd = 0.0f;
    for (int s = 0; s <= t; ++s) {
        if (valid_mask != nullptr && !valid_mask[(size_t)b * L + s]) continue;
        float ks = k_base[(size_t)s * HD + d];
        float vs = v_base[(size_t)s * HD + d];

        float dot = qd * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float p = expf(dot * scale - lse_t);

        float dp = dod * vs;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dp += __shfl_xor_sync(0xffffffffu, dp, off);
        float ds = p * (dp - D_t) * scale;

        dqd += ds * ks;
        atomicAdd(&dk_base[(size_t)s * HD + d], ds * qd);
        atomicAdd(&dv_base[(size_t)s * HD + d], p * dod);
    }
    dq[q_off + d] = dqd;
}

void jepa_qsa_gqa_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* out, float* lse, int B, int H_q, int H_kv, int L
) {
    dim3 grid(B * H_q, L);
    k_qsa_gqa_fwd<<<grid, HD, 0, (cudaStream_t)stream>>>(q, k, v, valid_mask, out, lse, B, H_q, H_kv, L);
}

void jepa_qsa_gqa_bwd(
    jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, int B, int H_q, int H_kv, int L
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(dk, 0, (size_t)B * H_kv * L * HD * sizeof(float), s);
    cudaMemsetAsync(dv, 0, (size_t)B * H_kv * L * HD * sizeof(float), s);
    dim3 grid(B * H_q, L);
    k_qsa_gqa_bwd<<<grid, HD, 0, s>>>(dout, out, lse, q, k, v, valid_mask, dq, dk, dv, B, H_q, H_kv, L);
}
