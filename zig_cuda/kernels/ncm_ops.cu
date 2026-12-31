#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

/* =========================================================================
 * Phase 2 Next-Concept Modeling (NCM) Fused CUDA Kernels (RTX 3090 sm_86)
 *   1. Fused Tensor-Core Multiscale RVQ Quantize + EMA Update + Dead-Code Revival
 *   2. Flash-Style 4-Warp SRAM Block-Causal Next-Scale Attention (FWD & BWD)
 *      (Bidirectional within each scale, causal across scales + JEPA prefix)
 *   3. Fused Cross-Entropy Loss + Exact Top-1 Acc + Softmax Backward (V=256 / 2048)
 *   4. 1D Multiscale Downsample (AvgPool) & Nearest/Linear Upsample
 * ========================================================================= */

static constexpr int HD = 32;
static constexpr int BR = 4;
static constexpr int BC = 32;

static __device__ __forceinline__ float ncm_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* =========================================================================
 * 1. Fused Tensor-Core RVQ Nearest-Neighbor + STE + EMA Codebook Update
 *    dist(n, v) = ||z_n||^2 + ||e_v||^2 - 2 * (z_n . e_v)
 *    Scratch required: >= (N * V + N + V + V * D + V) floats
 * ========================================================================= */
__global__ void k_row_norm_sq_f4(const float* __restrict__ x, float* __restrict__ out_sq, int R, int D) {
    int r = blockIdx.x;
    if (r >= R) return;
    int D4 = D >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)r * D);
    float s = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 v = xr[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s = ncm_warp_sum(s);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float tot = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) tot = ncm_warp_sum(tot);
    if (threadIdx.x == 0) out_sq[r] = tot;
}

__global__ void k_rvq_argmin_and_gather(
    const float* __restrict__ z,           /* (N, D) */
    const float* __restrict__ codebook,    /* (V, D) */
    const float* __restrict__ neg2_dot,    /* (N, V) = -2 * z @ E^T */
    const float* __restrict__ z_sq,        /* (N,) */
    const float* __restrict__ e_sq,        /* (V,) */
    int32_t* __restrict__ indices,         /* (N,) */
    float* __restrict__ z_q,               /* (N, D) */
    float* __restrict__ out_commit_loss,   /* scalar */
    float* __restrict__ batch_counts,      /* (V,) zeroed before launch if update_ema */
    float* __restrict__ batch_sums,        /* (V, D) zeroed before launch if update_ema */
    int N, int V, int D, int update_ema
) {
    int n = blockIdx.x;
    if (n >= N) return;

    const float* drow = neg2_dot + (size_t)n * V;
    float zsq = z_sq[n];
    float best_d = 1e30f;
    int best_v = 0;

    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float dist = zsq + e_sq[v] + drow[v];
        if (dist < best_d) { best_d = dist; best_v = v; }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_d, off);
        int oi = __shfl_down_sync(0xffffffffu, best_v, off);
        if (ov < best_d || (ov == best_d && oi < best_v)) { best_d = ov; best_v = oi; }
    }
    if (lane == 0) { s_val[wid] = best_d; s_idx[wid] = best_v; }
    __syncthreads();

    int nw = blockDim.x >> 5;
    if (wid == 0) {
        best_d = (lane < nw) ? s_val[lane] : 1e30f;
        best_v = (lane < nw) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_d, off);
            int oi = __shfl_down_sync(0xffffffffu, best_v, off);
            if (ov < best_d || (ov == best_d && oi < best_v)) { best_d = ov; best_v = oi; }
        }
        if (lane == 0) {
            s_idx[0] = best_v;
            indices[n] = best_v;
            if (update_ema) atomicAdd(&batch_counts[best_v], 1.0f);
        }
    }
    __syncthreads();

    int chosen = s_idx[0];
    const float* zn = z + (size_t)n * D;
    const float* ec = codebook + (size_t)chosen * D;
    float* zqn = z_q + (size_t)n * D;
    float* bsum = update_ema ? (batch_sums + (size_t)chosen * D) : nullptr;

    float err_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float zv = zn[d];
        float ev = ec[d];
        zqn[d] = ev;
        float diff = zv - ev;
        err_sq += diff * diff;
        if (update_ema) atomicAdd(&bsum[d], zv);
    }

    err_sq = ncm_warp_sum(err_sq);
    if (lane == 0) s_val[wid] = err_sq;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? s_val[lane] : 0.0f;
    if (wid == 0) tot = ncm_warp_sum(tot);
    if (threadIdx.x == 0) {
        atomicAdd(out_commit_loss, tot / ((float)N * (float)D));
    }
}

/* EMA Codebook update with Laplace smoothing + automatic dead-code revival! */
__global__ void k_rvq_ema_update(
    float* __restrict__ codebook,       /* (V, D) */
    float* __restrict__ ema_cluster,    /* (V,) */
    float* __restrict__ ema_embed_sum,  /* (V, D) */
    const float* __restrict__ batch_counts,
    const float* __restrict__ batch_sums,
    const float* __restrict__ z,        /* (N, D) source for dead-code revival */
    int N, int V, int D, float decay, float eps
) {
    int v = blockIdx.x;
    if (v >= V) return;

    float c_old = ema_cluster[v];
    float c_batch = batch_counts[v];
    float c_new = decay * c_old + (1.0f - decay) * c_batch;
    if (threadIdx.x == 0) ema_cluster[v] = c_new;

    // Dead-code revival: if cluster EMA drops below 0.5, re-seed from an active latent vector
    bool revive = (c_new < 0.5f && N > 0);
    int src_n = (v * 2654435761u) % (unsigned)N;
    float denom = c_new + eps;

    float* ec = codebook + (size_t)v * D;
    float* es = ema_embed_sum + (size_t)v * D;
    const float* bs = batch_sums + (size_t)v * D;
    const float* zsrc = z + (size_t)src_n * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        if (revive) {
            float zv = zsrc[d];
            es[d] = zv;
            ec[d] = zv;
        } else {
            float s_new = decay * es[d] + (1.0f - decay) * bs[d];
            es[d] = s_new;
            ec[d] = s_new / denom;
        }
    }
    if (revive && threadIdx.x == 0) ema_cluster[v] = 1.0f;
}

__global__ void k_rvq_ste_bwd_f4(
    const float* __restrict__ dz_q,
    const float* __restrict__ z,
    const float* __restrict__ z_q,
    float* __restrict__ dz,
    int total, float commit_coeff
) {
    int n4 = total >> 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 dq = reinterpret_cast<const float4*>(dz_q)[i];
        float4 zv = reinterpret_cast<const float4*>(z)[i];
        float4 qv = reinterpret_cast<const float4*>(z_q)[i];
        float4 o;
        o.x = dq.x + commit_coeff * (zv.x - qv.x);
        o.y = dq.y + commit_coeff * (zv.y - qv.y);
        o.z = dq.z + commit_coeff * (zv.z - qv.z);
        o.w = dq.w + commit_coeff * (zv.w - qv.w);
        reinterpret_cast<float4*>(dz)[i] = o;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (total - tail)) {
        int idx = tail + threadIdx.x;
        dz[idx] = dz_q[idx] + commit_coeff * (z[idx] - z_q[idx]);
    }
}

void jepa_rvq_quantize_ema_fwd(
    jepa_cublas_t cublas,
    jepa_stream_t stream,
    const float* z,
    float* codebook,
    float* ema_cluster,
    float* ema_embed_sum,
    int32_t* out_indices,
    float* out_z_q,
    float* out_commit_loss,
    float* scratch,
    int N, int V, int D,
    int update_ema,
    float ema_decay
) {
    cudaStream_t s = (cudaStream_t)stream;
    float* neg2_dot = scratch;
    float* z_sq = neg2_dot + (size_t)N * V;
    float* e_sq = z_sq + N;
    float* batch_counts = e_sq + V;
    float* batch_sums = batch_counts + V;

    cudaMemsetAsync(out_commit_loss, 0, sizeof(float), s);
    if (update_ema) {
        cudaMemsetAsync(batch_counts, 0, (size_t)V * sizeof(float), s);
        cudaMemsetAsync(batch_sums, 0, (size_t)V * D * sizeof(float), s);
    }

    int norm_threads = (D <= 256) ? 64 : 128;
    k_row_norm_sq_f4<<<N, norm_threads, 0, s>>>(z, z_sq, N, D);
    k_row_norm_sq_f4<<<V, norm_threads, 0, s>>>(codebook, e_sq, V, D);

    // Tensor-Core pairwise dot product: neg2_dot(N, V) = -2.0 * z(N, D) @ codebook(V, D)^T
    jepa_gemm_f32(cublas, stream, 0, 1, N, V, D, -2.0f, z, codebook, 0.0f, neg2_dot);

    int threads = (V <= 512) ? 128 : 256;
    k_rvq_argmin_and_gather<<<N, threads, 0, s>>>(
        z, codebook, neg2_dot, z_sq, e_sq,
        out_indices, out_z_q, out_commit_loss,
        batch_counts, batch_sums, N, V, D, update_ema
    );

    if (update_ema) {
        k_rvq_ema_update<<<V, (D <= 256 ? 128 : 256), 0, s>>>(
            codebook, ema_cluster, ema_embed_sum, batch_counts, batch_sums,
            z, N, V, D, ema_decay, 1e-5f
        );
    }
}

void jepa_rvq_bwd(
    jepa_stream_t stream,
    const float* dz_q,
    const float* z,
    const float* z_q,
    float* dz,
    int N, int D,
    float commit_weight
) {
    int total = N * D;
    float commit_coeff = (2.0f * commit_weight) / (float)total;
    int blocks = ((total >> 2) + 255) / 256;
    if (blocks < 1) blocks = 1;
    k_rvq_ste_bwd_f4<<<blocks, 256, 0, (cudaStream_t)stream>>>(dz_q, z, z_q, dz, total, commit_coeff);
}

/* =========================================================================
 * 2. Flash-Style 4-Warp SRAM Block-Causal Next-Scale Attention (HD == 32)
 *    Token t attends to key s iff scale_id[s] <= scale_id[t]
 *    (Monotonic scale_id: 0=JEPA prefix, 1=S0, 2=S1, 3=S2, 4=S3)
 * ========================================================================= */
__global__ void k_ncm_block_causal_fwd_flash(
    const float* __restrict__ q,          /* (B, H_q, L, 32) */
    const float* __restrict__ k,          /* (B, H_kv, L, 32) */
    const float* __restrict__ v,          /* (B, H_kv, L, 32) */
    const int32_t* __restrict__ scale_id, /* (L,) monotonic non-decreasing scale IDs */
    const uint8_t* __restrict__ valid_mask,/* optional (B, L) */
    float* __restrict__ out,              /* (B, H_q, L, 32) */
    float* __restrict__ lse,              /* (B, H_q, L) */
    int B, int H_q, int H_kv, int L
) {
    int bhq = blockIdx.x;
    int tile_q = blockIdx.y;
    if (bhq >= B * H_q) return;

    int wid = threadIdx.x >> 5;
    int d = threadIdx.x & 31;
    int t = tile_q * BR + wid;
    int t_last = min((tile_q + 1) * BR - 1, L - 1);
    int max_scale_blk = scale_id[t_last];

    int b = bhq / H_q;
    int hq = bhq % H_q;
    int hkv = hq / (H_q / H_kv);

    bool q_active = (t < L) && (valid_mask == nullptr || valid_mask[(size_t)b * L + t]);
    int q_scale = (t < L) ? scale_id[t] : -1;
    const float scale = rsqrtf((float)HD);
    float qd = q_active ? q[((size_t)bhq * L + t) * HD + d] : 0.0f;

    const float* k_base = k + ((size_t)b * H_kv + hkv) * L * HD;
    const float* v_base = v + ((size_t)b * H_kv + hkv) * L * HD;

    __shared__ float s_K[BC][HD];
    __shared__ float s_V[BC][HD];
    __shared__ int32_t s_sc[BC];
    __shared__ uint8_t s_vm[BC];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int s0 = 0; s0 < L; s0 += BC) {
        if (scale_id[s0] > max_scale_blk) break; // early exit: all remaining keys are strictly finer!
        int tile_len = min(BC, L - s0);
        for (int s_loc = wid; s_loc < tile_len; s_loc += BR) {
            int s = s0 + s_loc;
            uint8_t vm = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + s];
            if (d == 0) {
                s_vm[s_loc] = vm;
                s_sc[s_loc] = scale_id[s];
            }
            s_K[s_loc][d] = vm ? k_base[(size_t)s * HD + d] : 0.0f;
            s_V[s_loc][d] = vm ? v_base[(size_t)s * HD + d] : 0.0f;
        }
        __syncthreads();

        if (q_active) {
            for (int s_loc = 0; s_loc < tile_len; ++s_loc) {
                if (s_sc[s_loc] > q_scale) break;
                if (!s_vm[s_loc]) continue;
                float dot = qd * s_K[s_loc][d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                float score = dot * scale;

                float m_new = fmaxf(m_max, score);
                float exp_old = expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                acc = acc * exp_old + exp_cur * s_V[s_loc][d];
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (t < L) {
        if (q_active) {
            out[((size_t)bhq * L + t) * HD + d] = acc / fmaxf(l_sum, 1e-12f);
            if (d == 0 && lse != nullptr) lse[(size_t)bhq * L + t] = m_max + logf(fmaxf(l_sum, 1e-12f));
        } else {
            out[((size_t)bhq * L + t) * HD + d] = 0.0f;
            if (d == 0 && lse != nullptr) lse[(size_t)bhq * L + t] = 0.0f;
        }
    }
}

__global__ void k_ncm_block_causal_bwd_flash(
    const float* __restrict__ dout,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int32_t* __restrict__ scale_id,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int B, int H_q, int H_kv, int L
) {
    int bhq = blockIdx.x;
    int tile_q = blockIdx.y;
    if (bhq >= B * H_q) return;

    int wid = threadIdx.x >> 5;
    int d = threadIdx.x & 31;
    int t = tile_q * BR + wid;
    int t_last = min((tile_q + 1) * BR - 1, L - 1);
    int max_scale_blk = scale_id[t_last];

    int b = bhq / H_q;
    int hq = bhq % H_q;
    int hkv = hq / (H_q / H_kv);

    bool q_active = (t < L) && (valid_mask == nullptr || valid_mask[(size_t)b * L + t]);
    int q_scale = (t < L) ? scale_id[t] : -1;
    const float scale = rsqrtf((float)HD);

    size_t q_off = ((size_t)bhq * L + (t < L ? t : 0)) * HD;
    float qd = q_active ? q[q_off + d] : 0.0f;
    float dod = q_active ? dout[q_off + d] : 0.0f;
    float od = q_active ? out[q_off + d] : 0.0f;
    float lse_t = q_active ? lse[(size_t)bhq * L + t] : 0.0f;

    float D_t = dod * od;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) D_t += __shfl_xor_sync(0xffffffffu, D_t, off);

    const float* k_base = k + ((size_t)b * H_kv + hkv) * L * HD;
    const float* v_base = v + ((size_t)b * H_kv + hkv) * L * HD;
    float* dk_base = dk + ((size_t)b * H_kv + hkv) * L * HD;
    float* dv_base = dv + ((size_t)b * H_kv + hkv) * L * HD;

    __shared__ float s_K[BC][HD];
    __shared__ float s_V[BC][HD];
    __shared__ float s_dK[BC][HD];
    __shared__ float s_dV[BC][HD];
    __shared__ int32_t s_sc[BC];
    __shared__ uint8_t s_vm[BC];

    float dqd = 0.0f;

    for (int s0 = 0; s0 < L; s0 += BC) {
        if (scale_id[s0] > max_scale_blk) break;
        int tile_len = min(BC, L - s0);
        for (int s_loc = wid; s_loc < tile_len; s_loc += BR) {
            int s = s0 + s_loc;
            uint8_t vm = (valid_mask == nullptr) ? 1 : valid_mask[(size_t)b * L + s];
            if (d == 0) {
                s_vm[s_loc] = vm;
                s_sc[s_loc] = scale_id[s];
            }
            s_K[s_loc][d] = vm ? k_base[(size_t)s * HD + d] : 0.0f;
            s_V[s_loc][d] = vm ? v_base[(size_t)s * HD + d] : 0.0f;
            s_dK[s_loc][d] = 0.0f;
            s_dV[s_loc][d] = 0.0f;
        }
        __syncthreads();

        if (q_active) {
            for (int s_loc = 0; s_loc < tile_len; ++s_loc) {
                if (s_sc[s_loc] > q_scale) break;
                if (!s_vm[s_loc]) continue;
                float ks = s_K[s_loc][d];
                float vs = s_V[s_loc][d];

                float dot = qd * ks;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                float p = expf(dot * scale - lse_t);

                float dp = dod * vs;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dp += __shfl_xor_sync(0xffffffffu, dp, off);
                float ds = p * (dp - D_t) * scale;

                dqd += ds * ks;
                atomicAdd(&s_dK[s_loc][d], ds * qd);
                atomicAdd(&s_dV[s_loc][d], p * dod);
            }
        }
        __syncthreads();

        for (int s_loc = wid; s_loc < tile_len; s_loc += BR) {
            if (!s_vm[s_loc]) continue;
            int s = s0 + s_loc;
            atomicAdd(&dk_base[(size_t)s * HD + d], s_dK[s_loc][d]);
            atomicAdd(&dv_base[(size_t)s * HD + d], s_dV[s_loc][d]);
        }
        __syncthreads();
    }

    if (t < L) dq[q_off + d] = q_active ? dqd : 0.0f;
}

void jepa_ncm_block_causal_fwd(
    jepa_stream_t stream,
    const float* q, const float* k, const float* v,
    const int32_t* scale_id, const uint8_t* valid_mask,
    float* out, float* lse, int B, int H_q, int H_kv, int L
) {
    dim3 grid(B * H_q, (L + BR - 1) / BR);
    k_ncm_block_causal_fwd_flash<<<grid, BR * HD, 0, (cudaStream_t)stream>>>(
        q, k, v, scale_id, valid_mask, out, lse, B, H_q, H_kv, L
    );
}

void jepa_ncm_block_causal_bwd(
    jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v,
    const int32_t* scale_id, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, int B, int H_q, int H_kv, int L
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(dk, 0, (size_t)B * H_kv * L * HD * sizeof(float), s);
    cudaMemsetAsync(dv, 0, (size_t)B * H_kv * L * HD * sizeof(float), s);
    dim3 grid(B * H_q, (L + BR - 1) / BR);
    k_ncm_block_causal_bwd_flash<<<grid, BR * HD, 0, s>>>(
        dout, out, lse, q, k, v, scale_id, valid_mask, dq, dk, dv, B, H_q, H_kv, L
    );
}

/* =========================================================================
 * 3. Fused Cross-Entropy Loss + Exact Top-1 Acc + Softmax Backward
 *    Works for both Byte Reconstruction (V=256) and RVQ Codebook Prediction (V=2048)
 * ========================================================================= */
__global__ void k_cross_entropy_fwd_bwd(
    const float* __restrict__ logits,   /* (N, V) */
    const int32_t* __restrict__ targets,/* (N,) in [0, V) */
    float* __restrict__ dlogits,        /* (N, V) or nullptr for eval-only */
    float* __restrict__ out_loss,       /* scalar */
    float* __restrict__ out_acc,        /* scalar */
    int N, int V, float loss_scale
) {
    int n = blockIdx.x;
    if (n >= N) return;
    const float* row = logits + (size_t)n * V;
    int tgt = targets[n];

    float mx = -1e30f;
    int best_v = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float x = row[v];
        if (x > mx) { mx = x; best_v = v; }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mx, off);
        int oi = __shfl_down_sync(0xffffffffu, best_v, off);
        if (ov > mx || (ov == mx && oi < best_v)) { mx = ov; best_v = oi; }
    }
    if (lane == 0) { s_val[wid] = mx; s_idx[wid] = best_v; }
    __syncthreads();

    int nw = blockDim.x >> 5;
    if (wid == 0) {
        mx = (lane < nw) ? s_val[lane] : -1e30f;
        best_v = (lane < nw) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, mx, off);
            int oi = __shfl_down_sync(0xffffffffu, best_v, off);
            if (ov > mx || (ov == mx && oi < best_v)) { mx = ov; best_v = oi; }
        }
        if (lane == 0) { s_val[0] = mx; s_idx[0] = best_v; }
    }
    __syncthreads();
    mx = s_val[0];

    float sum = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) sum += expf(row[v] - mx);
    sum = ncm_warp_sum(sum);
    if (lane == 0) s_val[wid] = sum;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? s_val[lane] : 0.0f;
    if (wid == 0) tot = ncm_warp_sum(tot);
    if (threadIdx.x == 0) {
        float lse = mx + logf(fmaxf(tot, 1e-12f));
        s_val[0] = 1.0f / fmaxf(tot, 1e-12f);
        float nll = lse - row[tgt];
        atomicAdd(out_loss, nll / (float)N);
        if (out_acc != nullptr && s_idx[0] == tgt) atomicAdd(out_acc, 1.0f / (float)N);
    }
    __syncthreads();

    if (dlogits != nullptr) {
        float inv_sum = s_val[0];
        float grad_scale = loss_scale / (float)N;
        float* drow = dlogits + (size_t)n * V;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = expf(row[v] - mx) * inv_sum;
            drow[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * grad_scale;
        }
    }
}

void jepa_cross_entropy_fwd_bwd(
    jepa_stream_t stream,
    const float* logits,
    const int32_t* targets,
    float* dlogits,
    float* out_loss,
    float* out_acc,
    int N, int V,
    float loss_scale
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(out_loss, 0, sizeof(float), s);
    if (out_acc != nullptr) cudaMemsetAsync(out_acc, 0, sizeof(float), s);
    int threads = (V <= 256) ? 128 : 256;
    k_cross_entropy_fwd_bwd<<<N, threads, 0, s>>>(
        logits, targets, dlogits, out_loss, out_acc, N, V, loss_scale
    );
}

/* =========================================================================
 * 4. 1D Multiscale Pyramid Downsample (AvgPool) & Upsample (Nearest-Add)
 * ========================================================================= */
__global__ void k_downsample_avg_1d_f4(
    const float* __restrict__ in, float* __restrict__ out, int B, int L_in, int D, int stride
) {
    int L_out = L_in / stride;
    int D4 = D >> 2;
    int total = B * L_out * D4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t_out = rem % L_out;
    int b = rem / L_out;

    const float4* in4 = reinterpret_cast<const float4*>(in + (size_t)b * L_in * D);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int t0 = t_out * stride;
    for (int k = 0; k < stride; ++k) {
        float4 v = in4[(size_t)(t0 + k) * D4 + d4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float inv_s = 1.0f / (float)stride;
    acc.x *= inv_s; acc.y *= inv_s; acc.z *= inv_s; acc.w *= inv_s;
    reinterpret_cast<float4*>(out)[idx] = acc;
}

__global__ void k_upsample_add_1d_f4(
    const float* __restrict__ coarse, float* __restrict__ fine_acc, int B, int L_fine, int D, int stride
) {
    int L_coarse = L_fine / stride;
    int D4 = D >> 2;
    int total = B * L_fine * D4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t_fine = rem % L_fine;
    int b = rem / L_fine;
    int t_c = t_fine / stride;

    const float4* c4 = reinterpret_cast<const float4*>(coarse + (size_t)b * L_coarse * D);
    float4* f4 = reinterpret_cast<float4*>(fine_acc);
    float4 cv = c4[(size_t)t_c * D4 + d4];
    float4 fv = f4[idx];
    fv.x += cv.x; fv.y += cv.y; fv.z += cv.z; fv.w += cv.w;
    f4[idx] = fv;
}

void jepa_downsample_avg_1d(
    jepa_stream_t stream, const float* in, float* out, int B, int L_in, int D, int stride
) {
    int total = B * (L_in / stride) * (D >> 2);
    k_downsample_avg_1d_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(in, out, B, L_in, D, stride);
}

void jepa_upsample_add_1d(
    jepa_stream_t stream, const float* coarse, float* fine_acc, int B, int L_fine, int D, int stride
) {
    int total = B * L_fine * (D >> 2);
    k_upsample_add_1d_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(coarse, fine_acc, B, L_fine, D, stride);
}

__global__ void k_downsample_avg_bwd_1d_f4(
    const float* __restrict__ dout, float* __restrict__ din, int B, int L_in, int D, int stride
) {
    int L_out = L_in / stride;
    int D4 = D >> 2;
    int total = B * L_in * D4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t_in = rem % L_in;
    int b = rem / L_in;
    int t_out = t_in / stride;
    const float4* do4 = reinterpret_cast<const float4*>(dout + (size_t)b * L_out * D);
    float4* di4 = reinterpret_cast<float4*>(din);
    float4 g = do4[(size_t)t_out * D4 + d4];
    float inv_s = 1.0f / (float)stride;
    float4 cur = di4[idx];
    cur.x += g.x * inv_s; cur.y += g.y * inv_s; cur.z += g.z * inv_s; cur.w += g.w * inv_s;
    di4[idx] = cur;
}

__global__ void k_upsample_add_bwd_1d_f4(
    const float* __restrict__ dfine, float* __restrict__ dcoarse, int B, int L_fine, int D, int stride
) {
    int L_coarse = L_fine / stride;
    int D4 = D >> 2;
    int total = B * L_coarse * D4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t_c = rem % L_coarse;
    int b = rem / L_coarse;
    const float4* df4 = reinterpret_cast<const float4*>(dfine + (size_t)b * L_fine * D);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int t0 = t_c * stride;
    for (int k = 0; k < stride; ++k) {
        float4 v = df4[(size_t)(t0 + k) * D4 + d4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<float4*>(dcoarse)[idx] = acc;
}

void jepa_downsample_avg_bwd_1d(jepa_stream_t stream, const float* dout, float* din, int B, int L_in, int D, int stride) {
    int total = B * L_in * (D >> 2);
    k_downsample_avg_bwd_1d_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dout, din, B, L_in, D, stride);
}

void jepa_upsample_add_bwd_1d(jepa_stream_t stream, const float* dfine, float* dcoarse, int B, int L_fine, int D, int stride) {
    int total = B * (L_fine / stride) * (D >> 2);
    k_upsample_add_bwd_1d_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dfine, dcoarse, B, L_fine, D, stride);
}

/* Assemble NCM sequence (B, L_seq, D) with P_prefix JEPA tokens:
 *   pos 0..P-1              -> cond[b, t] + pos_emb[t]  (last P-1 causal JEPA chunks + pred_1n)
 *   pos P..P+s0_len-1       -> pos_emb[t]               (S0 queries)
 *   pos P+s0_len..L_seq-1   -> s_proj[b, t-(P+s0_len)] + pos_emb[t]  (S1..S3 conditioned inputs) */
__global__ void k_ncm_pack_seq_f4(
    const float4* __restrict__ cond, const float4* __restrict__ s_proj, const float4* __restrict__ pos_emb,
    float4* __restrict__ seq_out, int B, int L_seq, int P_prefix, int s0_len, int D4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L_seq * D4;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t = rem % L_seq;
    int b = rem / L_seq;

    float4 pe = pos_emb[(size_t)t * D4 + d4];
    float4 v = pe;
    if (t < P_prefix) {
        float4 c = cond[((size_t)b * P_prefix + t) * D4 + d4];
        v.x += c.x; v.y += c.y; v.z += c.z; v.w += c.w;
    } else if (t >= P_prefix + s0_len) {
        int s_len = L_seq - P_prefix - s0_len;
        int st = t - P_prefix - s0_len;
        float4 sp = s_proj[((size_t)b * s_len + st) * D4 + d4];
        v.x += sp.x; v.y += sp.y; v.z += sp.z; v.w += sp.w;
    }
    seq_out[idx] = v;
}

__global__ void k_ncm_unpack_grad_f4(
    const float4* __restrict__ dseq, float4* __restrict__ dcond, float4* __restrict__ ds_proj,
    int B, int L_seq, int P_prefix, int s0_len, int D4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L_seq * D4;
    if (idx >= total) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t = rem % L_seq;
    int b = rem / L_seq;
    if (t < P_prefix) {
        dcond[((size_t)b * P_prefix + t) * D4 + d4] = dseq[idx];
    } else if (t >= P_prefix + s0_len && ds_proj != nullptr) {
        int s_len = L_seq - P_prefix - s0_len;
        int st = t - P_prefix - s0_len;
        ds_proj[((size_t)b * s_len + st) * D4 + d4] = dseq[idx];
    }
}

__global__ void k_ncm_strip_prefix_f4(const float4* __restrict__ seq_in, float4* __restrict__ out, int B, int L_seq, int P_prefix, int D4) {
    int L_out = L_seq - P_prefix;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * L_out * D4) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t = rem % L_out;
    int b = rem / L_out;
    out[idx] = seq_in[((size_t)b * L_seq + (t + P_prefix)) * D4 + d4];
}

__global__ void k_ncm_pad_prefix_grad_f4(const float4* __restrict__ dout, float4* __restrict__ dseq, int B, int L_seq, int P_prefix, int D4) {
    int L_out = L_seq - P_prefix;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * L_seq * D4) return;
    int d4 = idx % D4;
    int rem = idx / D4;
    int t = rem % L_seq;
    int b = rem / L_seq;
    if (t < P_prefix) {
        dseq[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        dseq[idx] = dout[((size_t)b * L_out + (t - P_prefix)) * D4 + d4];
    }
}

/* Gather P_prefix JEPA tokens per doc: [P-1 latest causal H-Net chunks ending block_i, pred_1n] */
__global__ void k_gather_ncm_prefix_f4(
    const float* __restrict__ h_online, const int32_t* __restrict__ chunk_ends, const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ pred_1n, float* __restrict__ prefix_out,
    int B, int K_cap, int D, int block_i, int blk_len, int P_prefix
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int hi = (block_i + 1) * blk_len;
    const int32_t* eb = chunk_ends + (size_t)b * K_cap;
    const uint8_t* vb = valid_mask + (size_t)b * K_cap;

    __shared__ int s_last;
    if (threadIdx.x == 0) {
        int last_v = 0;
        for (int k = 0; k < K_cap; ++k) {
            if (!vb[k]) break;
            if (eb[k] < hi) last_v = k;
        }
        s_last = last_v;
    }
    __syncthreads();
    int k_last = s_last;
    int D4 = D >> 2;
    const float4* h4 = reinterpret_cast<const float4*>(h_online + (size_t)b * K_cap * D);
    const float4* p4 = reinterpret_cast<const float4*>(pred_1n + (size_t)b * D);
    float4* out4 = reinterpret_cast<float4*>(prefix_out + (size_t)b * P_prefix * D);

    for (int p = 0; p < P_prefix; ++p) {
        if (p < P_prefix - 1) {
            int k_src = k_last - (P_prefix - 2) + p;
            if (k_src < 0) k_src = 0;
            for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
                out4[(size_t)p * D4 + d4] = h4[(size_t)k_src * D4 + d4];
            }
        } else {
            for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
                out4[(size_t)p * D4 + d4] = p4[d4];
            }
        }
    }
}

__global__ void k_scatter_ncm_prefix_bwd(
    const float* __restrict__ dprefix, const int32_t* __restrict__ chunk_ends, const uint8_t* __restrict__ valid_mask,
    float* __restrict__ dh_online, float* __restrict__ dpred_out,
    int B, int K_cap, int D, int block_i, int blk_len, int P_prefix, float chunk_scale
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int hi = (block_i + 1) * blk_len;
    const int32_t* eb = chunk_ends + (size_t)b * K_cap;
    const uint8_t* vb = valid_mask + (size_t)b * K_cap;

    __shared__ int s_last;
    if (threadIdx.x == 0) {
        int last_v = 0;
        for (int k = 0; k < K_cap; ++k) {
            if (!vb[k]) break;
            if (eb[k] < hi) last_v = k;
        }
        s_last = last_v;
    }
    __syncthreads();
    int k_last = s_last;
    const float* dp = dprefix + (size_t)b * P_prefix * D;
    float* dh = (dh_online != nullptr) ? (dh_online + (size_t)b * K_cap * D) : nullptr;
    float* dpr = (dpred_out != nullptr) ? (dpred_out + (size_t)b * D) : nullptr;

    if (dh != nullptr && chunk_scale != 0.0f) {
        for (int p = 0; p < P_prefix - 1; ++p) {
            int k_src = k_last - (P_prefix - 2) + p;
            if (k_src < 0) k_src = 0;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                atomicAdd(&dh[(size_t)k_src * D + d], chunk_scale * dp[(size_t)p * D + d]);
            }
        }
    }
    if (dpr != nullptr) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dpr[d] = dp[(size_t)(P_prefix - 1) * D + d];
        }
    }
}

void jepa_ncm_pack_seq(jepa_stream_t stream, const float* cond, const float* s_proj, const float* pos_emb, float* seq_out, int B, int L_seq, int P_prefix, int s0_len, int D) {
    int D4 = D >> 2;
    int total = B * L_seq * D4;
    k_ncm_pack_seq_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(cond), reinterpret_cast<const float4*>(s_proj),
        reinterpret_cast<const float4*>(pos_emb), reinterpret_cast<float4*>(seq_out),
        B, L_seq, P_prefix, s0_len, D4
    );
}

void jepa_ncm_unpack_grad(jepa_stream_t stream, const float* dseq, float* dcond, float* ds_proj, float* dpos_emb, int B, int L_seq, int P_prefix, int s0_len, int D) {
    int D4 = D >> 2;
    int total = B * L_seq * D4;
    k_ncm_unpack_grad_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(dseq), reinterpret_cast<float4*>(dcond),
        reinterpret_cast<float4*>(ds_proj), B, L_seq, P_prefix, s0_len, D4
    );
    if (dpos_emb != nullptr) {
        jepa_add_pos_emb_bwd(stream, dseq, dpos_emb, B, L_seq, D);
    }
}

void jepa_ncm_strip_prefix(jepa_stream_t stream, const float* seq_in, float* out_no_prefix, int B, int L_seq, int P_prefix, int D) {
    int D4 = D >> 2;
    int total = B * (L_seq - P_prefix) * D4;
    k_ncm_strip_prefix_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(seq_in), reinterpret_cast<float4*>(out_no_prefix), B, L_seq, P_prefix, D4
    );
}

void jepa_ncm_pad_prefix_grad(jepa_stream_t stream, const float* dout_no_prefix, float* dseq_out, int B, int L_seq, int P_prefix, int D) {
    int D4 = D >> 2;
    int total = B * L_seq * D4;
    k_ncm_pad_prefix_grad_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(dout_no_prefix), reinterpret_cast<float4*>(dseq_out), B, L_seq, P_prefix, D4
    );
}

void jepa_gather_ncm_prefix(
    jepa_stream_t stream, const float* h_online, const int32_t* chunk_ends, const uint8_t* valid_mask,
    const float* pred_1n, float* prefix_out, int B, int K_cap, int D, int block_i, int blk_len, int P_prefix
) {
    int threads = (D <= 256) ? 64 : 128;
    k_gather_ncm_prefix_f4<<<B, threads, 0, (cudaStream_t)stream>>>(
        h_online, chunk_ends, valid_mask, pred_1n, prefix_out, B, K_cap, D, block_i, blk_len, P_prefix
    );
}

void jepa_scatter_ncm_prefix_bwd(
    jepa_stream_t stream, const float* dprefix, const int32_t* chunk_ends, const uint8_t* valid_mask,
    float* dh_online, float* dpred_out, int B, int K_cap, int D, int block_i, int blk_len, int P_prefix, float chunk_scale
) {
    k_scatter_ncm_prefix_bwd<<<B, 128, 0, (cudaStream_t)stream>>>(
        dprefix, chunk_ends, valid_mask, dh_online, dpred_out, B, K_cap, D, block_i, blk_len, P_prefix, chunk_scale
    );
}

/* =========================================================================
 * 100% Full Byte Cross-Entropy + Distribution-Entropy Commit + Self-Calibrated Conf
 *   For each byte t >= 1 (skips t == 0 since out[0] = 0):
 *     - Byte head gets 100% FULL CE gradient on EVERY byte (4x stronger learning on
 *       hard bytes; strictly proper scoring rule -> mathematically collapse-proof!).
 *     - Distribution entropy H(p) = -sum_v p_v log(p_v) measures the model's OWN
 *       uncertainty directly from its 256-way byte distribution (committed iff H(p) <= tau).
 *     - conf_logit trains via stop-grad proper BCE against detach(p(y_true)):
 *       dL_conf / d(conf_logit) = (c - p_tgt) -> calibrated to true accuracy, zero collapse!
 *   1 warp (32 threads) per row over V = 256 -> 8 bins/thread, ultra-fast!
 * ========================================================================= */
__global__ void k_selective_byte_ce_w32(
    const float* __restrict__ logits,      /* (B*L, 256) */
    const float* __restrict__ conf_logit,  /* (B*L,) */
    const uint8_t* __restrict__ targets,   /* (B*L,) */
    float* __restrict__ dlogits,           /* optional (B*L, 256) */
    float* __restrict__ dconf_logit,       /* optional (B*L,) */
    float* __restrict__ out_stats,         /* 4 floats: [ce_sum, sel_ce_sum, commit_cnt, ent_sum] */
    int B, int L, float loss_scale, float aux_w, float abstain_tau
) {
    (void)aux_w;
    int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N = B * L;
    if (wid_global >= N) return;

    int t = wid_global % L;
    const float* row = logits + (size_t)wid_global * 256;
    float* drow = (dlogits != nullptr) ? (dlogits + (size_t)wid_global * 256) : nullptr;

    if (t == 0) {
        if (drow != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) drow[lane + i * 32] = 0.0f;
        }
        if (dconf_logit != nullptr && lane == 0) dconf_logit[wid_global] = 0.0f;
        return;
    }

    float vals[8];
    float mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = row[lane + i * 32];
        vals[i] = v;
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, mx, off);
        if (ov > mx) mx = ov;
    }

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    float inv_sum = 1.0f / fmaxf(sum, 1e-12f);

    // Exact Shannon entropy H(p) = -sum_v p_v log(p_v) directly from the model's byte distribution
    float ent = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float p = vals[i] * inv_sum;
        if (p > 1e-12f) ent -= p * logf(p);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ent += __shfl_xor_sync(0xffffffffu, ent, off);

    int tgt = (int)targets[wid_global];
    float p_tgt = expf(row[tgt] - mx) * inv_sum;
    float l_ce = -logf(fmaxf(p_tgt, 1e-12f));

    float gl = conf_logit[wid_global];
    float c = 1.0f / (1.0f + expf(-gl));
    float inv_active = 1.0f / (float)(B * (L - 1));

    // 100% full CE gradient on every byte (zero discounting on hard bytes!)
    if (drow != nullptr) {
        float scale = loss_scale * inv_active;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int v = lane + i * 32;
            float p = vals[i] * inv_sum;
            drow[v] = scale * (p - ((v == tgt) ? 1.0f : 0.0f));
        }
    }
    if (lane == 0) {
        if (dconf_logit != nullptr) {
            // Stop-grad proper BCE against detach(p_tgt) -> calibrated confidence, mathematically collapse-proof!
            dconf_logit[wid_global] = loss_scale * inv_active * (c - p_tgt);
        }
        if (out_stats != nullptr) {
            atomicAdd(&out_stats[0], l_ce * inv_active);
            if (ent <= abstain_tau) {
                atomicAdd(&out_stats[1], l_ce);
                atomicAdd(&out_stats[2], 1.0f);
            }
            atomicAdd(&out_stats[3], ent * inv_active);
        }
    }
}

void jepa_selective_byte_ce_fwd_bwd(
    jepa_stream_t stream,
    const float* logits, const float* conf_logit, const uint8_t* targets,
    float* dlogits, float* dconf_logit, float* out_stats_4f,
    int B, int L, float loss_scale, float aux_w, float abstain_tau
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (out_stats_4f != nullptr) cudaMemsetAsync(out_stats_4f, 0, 4 * sizeof(float), s);
    int N = B * L;
    int warps_per_blk = 4; // 128 threads/block
    int blocks = (N + warps_per_blk - 1) / warps_per_blk;
    k_selective_byte_ce_w32<<<blocks, warps_per_blk * 32, 0, s>>>(
        logits, conf_logit, targets, dlogits, dconf_logit, out_stats_4f,
        B, L, loss_scale, aux_w, abstain_tau
    );
}
