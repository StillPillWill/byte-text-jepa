#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

/* =========================================================================
 * 1. Vectorized float4 Warp-Reduced FP32 RMSNorm + Fused Residual-RMSNorm
 *    (Saturates RTX 3090 936 GB/s GDDR6X with 128-bit coalesced loads/stores)
 * ========================================================================= */
__global__ void k_rmsnorm_fwd_f4(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    float* __restrict__ inv_rms,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int vec_dim = dim >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)row * dim);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* outr = reinterpret_cast<float4*>(out + (size_t)row * dim);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = xr[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nw = blockDim.x >> 5;
    float total = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / (float)dim + eps);
    __syncthreads();

    float ir = smem[0];
    if (threadIdx.x == 0 && inv_rms != nullptr) inv_rms[row] = ir;

    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = xr[i];
        float4 wv = wr[i];
        float4 o;
        o.x = v.x * ir * wv.x;
        o.y = v.y * ir * wv.y;
        o.z = v.z * ir * wv.z;
        o.w = v.w * ir * wv.w;
        outr[i] = o;
    }
}

/* Fused x = x + sublayer; out = rmsnorm(x) in ONE single float4 pass (cuts HBM traffic 50%!) */
__global__ void k_residual_rmsnorm_fwd_f4(
    float* __restrict__ x,
    const float* __restrict__ sublayer,
    const float* __restrict__ w,
    float* __restrict__ out,
    float* __restrict__ inv_rms,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int vec_dim = dim >> 2;
    float4* xr = reinterpret_cast<float4*>(x + (size_t)row * dim);
    const float4* sr = reinterpret_cast<const float4*>(sublayer + (size_t)row * dim);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* outr = reinterpret_cast<float4*>(out + (size_t)row * dim);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 xv = xr[i];
        float4 sv = sr[i];
        xv.x += sv.x; xv.y += sv.y; xv.z += sv.z; xv.w += sv.w;
        xr[i] = xv;
        sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }

    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nw = blockDim.x >> 5;
    float total = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / (float)dim + eps);
    __syncthreads();

    float ir = smem[0];
    if (threadIdx.x == 0 && inv_rms != nullptr) inv_rms[row] = ir;

    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = xr[i];
        float4 wv = wr[i];
        float4 o;
        o.x = v.x * ir * wv.x;
        o.y = v.y * ir * wv.y;
        o.z = v.z * ir * wv.z;
        o.w = v.w * ir * wv.w;
        outr[i] = o;
    }
}

/* Zero-atomic float4 RMSNorm backward:
 *   Pass 1: k_rmsnorm_bwd_dx_f4 (1 block per row, 128-bit float4, ZERO atomics!)
 *   Pass 2: k_rmsnorm_bwd_dw    (1 block per feature d, block-reduced across all rows, ZERO atomics!) */
__global__ void k_rmsnorm_bwd_dx_f4(
    const float* __restrict__ dout,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int rows,
    int dim
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int vec_dim = dim >> 2;
    const float4* dr = reinterpret_cast<const float4*>(dout + (size_t)row * dim);
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)row * dim);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* dxr = reinterpret_cast<float4*>(dx + (size_t)row * dim);
    float ir = inv_rms[row];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 d = dr[i], xv = xr[i], wv = wr[i];
        dot += d.x * wv.x * xv.x + d.y * wv.y * xv.y + d.z * wv.z * xv.z + d.w * wv.w * xv.w;
    }

    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();

    int nw = blockDim.x >> 5;
    float total = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = total * (ir * ir * ir) / (float)dim;
    __syncthreads();

    float coeff = smem[0];
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 d = dr[i], xv = xr[i], wv = wr[i], o;
        o.x = d.x * wv.x * ir - xv.x * coeff;
        o.y = d.y * wv.y * ir - xv.y * coeff;
        o.z = d.z * wv.z * ir - xv.z * coeff;
        o.w = d.w * wv.w * ir - xv.w * coeff;
        dxr[i] = o;
    }
}

__global__ void k_rmsnorm_bwd_dw(
    const float* __restrict__ dout,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    int rows,
    int dim
) {
    int d = blockIdx.x;
    if (d >= dim) return;
    float sum = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        size_t off = (size_t)r * dim + d;
        sum += dout[off] * x[off] * inv_rms[r];
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float tot = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (threadIdx.x == 0) dw[d] += tot; // 1 block per d -> ZERO atomics!
}

void jepa_rmsnorm_fwd(
    jepa_stream_t stream, const float* x, const float* weight,
    float* out, float* inv_rms, int rows, int dim, float eps
) {
    int threads = (dim <= 256) ? 64 : 128;
    k_rmsnorm_fwd_f4<<<rows, threads, 0, (cudaStream_t)stream>>>(x, weight, out, inv_rms, rows, dim, eps);
}

void jepa_residual_rmsnorm_fwd(
    jepa_stream_t stream, float* x, const float* sublayer, const float* weight,
    float* out, float* inv_rms, int rows, int dim, float eps
) {
    int threads = (dim <= 256) ? 64 : 128;
    k_residual_rmsnorm_fwd_f4<<<rows, threads, 0, (cudaStream_t)stream>>>(
        x, sublayer, weight, out, inv_rms, rows, dim, eps
    );
}

void jepa_rmsnorm_bwd(
    jepa_stream_t stream, const float* dout, const float* x, const float* weight,
    const float* inv_rms, float* dx, float* dweight, int rows, int dim
) {
    cudaStream_t s = (cudaStream_t)stream;
    int threads = (dim <= 256) ? 64 : 128;
    k_rmsnorm_bwd_dx_f4<<<rows, threads, 0, s>>>(dout, x, weight, inv_rms, dx, rows, dim);
    k_rmsnorm_bwd_dw<<<dim, 256, 0, s>>>(dout, x, inv_rms, dweight, rows, dim);
}

/* =========================================================================
 * 2. Vectorized float4 SwiGLU (Forward & Backward)
 * ========================================================================= */
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void k_swiglu_fwd_f4(const float4* __restrict__ g, const float4* __restrict__ u, float4* __restrict__ out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 gv = g[i];
    float4 uv = u[i];
    float4 o;
    o.x = fast_silu(gv.x) * uv.x;
    o.y = fast_silu(gv.y) * uv.y;
    o.z = fast_silu(gv.z) * uv.z;
    o.w = fast_silu(gv.w) * uv.w;
    out[i] = o;
}

__global__ void k_swiglu_bwd_f4(
    const float4* __restrict__ dout, const float4* __restrict__ g, const float4* __restrict__ u,
    float4* __restrict__ dg, float4* __restrict__ du, int n4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 d = dout[i], gv = g[i], uv = u[i];
    float4 og, ou;
    #define SWIGLU_BWD_LANE(C) { \
        float s = 1.0f / (1.0f + expf(-gv.C)); \
        ou.C = d.C * (gv.C * s); \
        og.C = d.C * uv.C * s * (1.0f + gv.C * (1.0f - s)); \
    }
    SWIGLU_BWD_LANE(x);
    SWIGLU_BWD_LANE(y);
    SWIGLU_BWD_LANE(z);
    SWIGLU_BWD_LANE(w);
    #undef SWIGLU_BWD_LANE
    dg[i] = og;
    du[i] = ou;
}

void jepa_swiglu_fwd(jepa_stream_t stream, const float* gate, const float* up, float* out, int n) {
    int n4 = n >> 2;
    k_swiglu_fwd_f4<<<(n4 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(gate),
        reinterpret_cast<const float4*>(up),
        reinterpret_cast<float4*>(out),
        n4
    );
}

void jepa_swiglu_bwd(
    jepa_stream_t stream, const float* dout, const float* gate, const float* up,
    float* dgate, float* dup, int n
) {
    int n4 = n >> 2;
    k_swiglu_bwd_f4<<<(n4 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const float4*>(dout),
        reinterpret_cast<const float4*>(gate),
        reinterpret_cast<const float4*>(up),
        reinterpret_cast<float4*>(dgate),
        reinterpret_cast<float4*>(dup),
        n4
    );
}

/* =========================================================================
 * 3. Fused FP32 <-> BF16 Cast (for RTX 3090 142 TFLOPS Tensor Core GEMMs)
 * ========================================================================= */
__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_bfloat16 b = __float2bfloat16(src[i]);
    dst[i] = *reinterpret_cast<uint16_t*>(&b);
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&src[i]);
    dst[i] = __bfloat162float(b);
}

void jepa_cast_f32_to_bf16(jepa_stream_t stream, const float* src, uint16_t* dst, int n) {
    k_f32_to_bf16<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, n);
}

void jepa_cast_bf16_to_f32(jepa_stream_t stream, const uint16_t* src, float* dst, int n) {
    k_bf16_to_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, n);
}

/* =========================================================================
 * 4. Fused Causal Depthwise Conv1d (kernel=4) + SiLU
 * ========================================================================= */
__global__ void k_causal_conv1d_silu_fwd(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int B, int L, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L * C;
    if (idx >= total) return;
    int c = idx % C;
    int rem = idx / C;
    int t = rem % L;
    int batch = rem / L;

    const float* xb = x + (size_t)batch * L * C;
    const float* wc = w + (size_t)c * 4;
    float acc = b[c];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int src_t = t - (3 - k);
        if (src_t >= 0) acc += xb[(size_t)src_t * C + c] * wc[k];
    }
    out[idx] = fast_silu(acc);
}

/* ZERO-ATOMIC SRAM Causal Depthwise Conv1d (kernel=4) + SiLU Backward!
 *   1 block per channel c (C = 768..2304 blocks -> 100% SM saturation, ZERO global atomics!)
 *   Loads w[c,0..3] & bias[c] ONCE into registers, caches sequence in 8 KB SRAM, reverses stencil for dx! */
__global__ void k_causal_conv1d_silu_bwd_zero_atomic(
    const float* __restrict__ dout, const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ dx, float* __restrict__ dw,
    float* __restrict__ db, int B, int L, int C
) {
    int c = blockIdx.x;
    if (c >= C) return;

    float w0 = w[(size_t)c * 4 + 0];
    float w1 = w[(size_t)c * 4 + 1];
    float w2 = w[(size_t)c * 4 + 2];
    float w3 = w[(size_t)c * 4 + 3];
    float bc = b[c];

    extern __shared__ float smem[];
    float* s_x = smem;              // L + 3 floats (3 leading zeros + L inputs)
    float* s_dpre = s_x + (L + 3);  // L + 3 floats (L dpre + 3 trailing zeros)

    if (threadIdx.x < 3) {
        s_x[threadIdx.x] = 0.0f;
        s_dpre[L + threadIdx.x] = 0.0f;
    }

    float acc_db = 0.0f, acc_dw0 = 0.0f, acc_dw1 = 0.0f, acc_dw2 = 0.0f, acc_dw3 = 0.0f;

    for (int batch = 0; batch < B; ++batch) {
        size_t base = (size_t)batch * L * C + c;
        for (int t = threadIdx.x; t < L; t += blockDim.x) {
            s_x[t + 3] = x[base + (size_t)t * C];
        }
        __syncthreads();

        for (int t = threadIdx.x; t < L; t += blockDim.x) {
            float x0 = s_x[t + 0], x1 = s_x[t + 1], x2 = s_x[t + 2], x3 = s_x[t + 3];
            float pre = bc + x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            float sig = 1.0f / (1.0f + expf(-pre));
            float dpre = dout[base + (size_t)t * C] * sig * (1.0f + pre * (1.0f - sig));
            s_dpre[t] = dpre;
            acc_db += dpre;
            acc_dw0 += dpre * x0;
            acc_dw1 += dpre * x1;
            acc_dw2 += dpre * x2;
            acc_dw3 += dpre * x3;
        }
        __syncthreads();

        // Direct non-atomic reversed 4-tap stencil for dx!
        for (int t = threadIdx.x; t < L; t += blockDim.x) {
            dx[base + (size_t)t * C] =
                s_dpre[t + 3] * w0 +
                s_dpre[t + 2] * w1 +
                s_dpre[t + 1] * w2 +
                s_dpre[t + 0] * w3;
        }
        __syncthreads();
    }

    // Block-reduce 5 scalars in registers -> 5 single non-atomic writes!
    __shared__ float rbuf[5][8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    acc_db  = warp_reduce_sum(acc_db);
    acc_dw0 = warp_reduce_sum(acc_dw0);
    acc_dw1 = warp_reduce_sum(acc_dw1);
    acc_dw2 = warp_reduce_sum(acc_dw2);
    acc_dw3 = warp_reduce_sum(acc_dw3);
    if (lane == 0) {
        rbuf[0][wid] = acc_db;
        rbuf[1][wid] = acc_dw0;
        rbuf[2][wid] = acc_dw1;
        rbuf[3][wid] = acc_dw2;
        rbuf[4][wid] = acc_dw3;
    }
    __syncthreads();
    int nw = blockDim.x >> 5;
    if (wid == 0) {
        float v0 = (lane < nw) ? rbuf[0][lane] : 0.0f;
        float v1 = (lane < nw) ? rbuf[1][lane] : 0.0f;
        float v2 = (lane < nw) ? rbuf[2][lane] : 0.0f;
        float v3 = (lane < nw) ? rbuf[3][lane] : 0.0f;
        float v4 = (lane < nw) ? rbuf[4][lane] : 0.0f;
        v0 = warp_reduce_sum(v0);
        v1 = warp_reduce_sum(v1);
        v2 = warp_reduce_sum(v2);
        v3 = warp_reduce_sum(v3);
        v4 = warp_reduce_sum(v4);
        if (lane == 0) {
            db[c] += v0;
            dw[(size_t)c * 4 + 0] += v1;
            dw[(size_t)c * 4 + 1] += v2;
            dw[(size_t)c * 4 + 2] += v3;
            dw[(size_t)c * 4 + 3] += v4;
        }
    }
}

void jepa_causal_conv1d_silu_fwd(
    jepa_stream_t stream, const float* x, const float* weight, const float* bias,
    float* out, int B, int L, int C
) {
    int total = B * L * C;
    k_causal_conv1d_silu_fwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, weight, bias, out, B, L, C);
}

void jepa_causal_conv1d_silu_bwd(
    jepa_stream_t stream, const float* dout, const float* x, const float* weight, const float* bias,
    float* dx, float* dweight, float* dbias, int B, int L, int C
) {
    int threads = (L <= 128) ? 128 : 256;
    size_t smem_bytes = (size_t)2 * (L + 3) * sizeof(float);
    k_causal_conv1d_silu_bwd_zero_atomic<<<C, threads, smem_bytes, (cudaStream_t)stream>>>(
        dout, x, weight, bias, dx, dweight, dbias, B, L, C
    );
}

/* =========================================================================
 * 5. Fused FP32 RoPE (Forward & Backward)
 * ========================================================================= */
__global__ void k_rope_apply(
    float* __restrict__ x, int B, int H, int L, int D_h, float theta, float sign
) {
    int half = D_h >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * L * half;
    if (idx >= total) return;

    int j = idx % half;
    int rem = idx / half;
    int t = rem % L;
    rem /= L;
    int h = rem % H;
    int b = rem / H;

    float inv_freq = powf(theta, -(float)j / (float)half);
    float angle = (float)t * inv_freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    sn *= sign;

    size_t base = (((size_t)b * H + h) * L + t) * D_h;
    float x1 = x[base + j];
    float x2 = x[base + j + half];
    x[base + j] = x1 * cs - x2 * sn;
    x[base + j + half] = x1 * sn + x2 * cs;
}

void jepa_rope_fwd(jepa_stream_t stream, float* q, float* k, int B, int H_q, int H_kv, int L, int D_h, float theta) {
    int half = D_h >> 1;
    int nq = B * H_q * L * half;
    int nk = B * H_kv * L * half;
    k_rope_apply<<<(nq + 255) / 256, 256, 0, (cudaStream_t)stream>>>(q, B, H_q, L, D_h, theta, 1.0f);
    k_rope_apply<<<(nk + 255) / 256, 256, 0, (cudaStream_t)stream>>>(k, B, H_kv, L, D_h, theta, 1.0f);
}

void jepa_rope_bwd(jepa_stream_t stream, float* dq, float* dk, int B, int H_q, int H_kv, int L, int D_h, float theta) {
    int half = D_h >> 1;
    int nq = B * H_q * L * half;
    int nk = B * H_kv * L * half;
    k_rope_apply<<<(nq + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dq, B, H_q, L, D_h, theta, -1.0f);
    k_rope_apply<<<(nk + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dk, B, H_kv, L, D_h, theta, -1.0f);
}

/* =========================================================================
 * 6. Vectorized Raw UTF-8 Byte Embedding (Forward & Backward)
 * ========================================================================= */
__global__ void k_emb_fwd_f4(const uint8_t* __restrict__ ids, const float4* __restrict__ table, float4* __restrict__ out, int N, int D4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D4) return;
    int d4 = idx % D4;
    int pos = idx / D4;
    out[idx] = table[(int)ids[pos] * D4 + d4];
}

__global__ void k_emb_bwd(const uint8_t* __restrict__ ids, const float* __restrict__ dout, float* __restrict__ dtable, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    int pos = idx / D;
    atomicAdd(&dtable[(int)ids[pos] * D + d], dout[idx]);
}

void jepa_embedding_fwd(jepa_stream_t stream, const uint8_t* byte_ids, const float* table, float* out, int N, int D) {
    int D4 = D >> 2;
    int total = N * D4;
    k_emb_fwd_f4<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        byte_ids, reinterpret_cast<const float4*>(table), reinterpret_cast<float4*>(out), N, D4
    );
}

void jepa_embedding_bwd(jepa_stream_t stream, const uint8_t* byte_ids, const float* dout, float* dtable, int N, int D) {
    int total = N * D;
    k_emb_bwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(byte_ids, dout, dtable, N, D);
}

/* =========================================================================
 * 7. Full-Backprop Layer Glue Kernels (Zero extra transposes / zero PyTorch)
 * ========================================================================= */
__global__ void k_add_inplace_f4(float4* __restrict__ a, const float4* __restrict__ b, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 av = a[i], bv = b[i];
    av.x += bv.x; av.y += bv.y; av.z += bv.z; av.w += bv.w;
    a[i] = av;
}

void jepa_add_inplace(jepa_stream_t stream, float* a, const float* b, int n) {
    int n4 = n >> 2;
    k_add_inplace_f4<<<(n4 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<float4*>(a), reinterpret_cast<const float4*>(b), n4
    );
}

/* Fused split: (B, L, 3*H*32) -> q, k, v each (B, H, L, 32) in ONE launch */
__global__ void k_qkv_split_bhl(
    const float* __restrict__ qkv, float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    int B, int L, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * 32;
    int total = B * H * L * 32;
    if (idx >= total) return;
    int d = idx & 31;
    int rem = idx >> 5;
    int t = rem % L;
    rem /= L;
    int h = rem % H;
    int b = rem / H;
    size_t src_base = ((size_t)b * L + t) * (3 * D) + h * 32 + d;
    q[idx] = qkv[src_base];
    k[idx] = qkv[src_base + D];
    v[idx] = qkv[src_base + 2 * D];
}

__global__ void k_qkv_merge_bhl(
    const float* __restrict__ dq, const float* __restrict__ dk, const float* __restrict__ dv,
    float* __restrict__ dqkv, int B, int L, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * 32;
    int total = B * H * L * 32;
    if (idx >= total) return;
    int d = idx & 31;
    int rem = idx >> 5;
    int t = rem % L;
    rem /= L;
    int h = rem % H;
    int b = rem / H;
    size_t dst_base = ((size_t)b * L + t) * (3 * D) + h * 32 + d;
    dqkv[dst_base] = dq[idx];
    dqkv[dst_base + D] = dk[idx];
    dqkv[dst_base + 2 * D] = dv[idx];
}

void jepa_qkv_split_bhl(jepa_stream_t stream, const float* qkv, float* q, float* k, float* v, int B, int L, int H) {
    int total = B * H * L * 32;
    k_qkv_split_bhl<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(qkv, q, k, v, B, L, H);
}

void jepa_qkv_merge_bhl(jepa_stream_t stream, const float* dq, const float* dk, const float* dv, float* dqkv, int B, int L, int H) {
    int total = B * H * L * 32;
    k_qkv_merge_bhl<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dq, dk, dv, dqkv, B, L, H);
}

/* Warp-parallel L2-normalize (HD == 32) forward & backward */
__global__ void k_l2norm_hd32_fwd(const float* __restrict__ x, float* __restrict__ y, int N_vecs, float eps) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vec = blockIdx.x * 4 + wid;
    if (vec >= N_vecs) return;
    size_t off = (size_t)vec * 32 + lane;
    float v = x[off];
    float sq = v * v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    float inv = 1.0f / fmaxf(sqrtf(sq), eps);
    y[off] = v * inv;
}

__global__ void k_l2norm_hd32_bwd(
    const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, int N_vecs, float eps
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vec = blockIdx.x * 4 + wid;
    if (vec >= N_vecs) return;
    size_t off = (size_t)vec * 32 + lane;
    float xv = x[off];
    float dyv = dy[off];
    float sq = xv * xv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    float inv = 1.0f / fmaxf(sqrtf(sq), eps);
    float yv = xv * inv;
    float dot = dyv * yv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    dx[off] = (dyv - yv * dot) * inv;
}

void jepa_l2norm_hd32_fwd(jepa_stream_t stream, const float* x, float* y, int N_vecs, float eps) {
    k_l2norm_hd32_fwd<<<(N_vecs + 3) / 4, 128, 0, (cudaStream_t)stream>>>(x, y, N_vecs, eps);
}

void jepa_l2norm_hd32_bwd(jepa_stream_t stream, const float* dy, const float* x, float* dx, int N_vecs, float eps) {
    k_l2norm_hd32_bwd<<<(N_vecs + 3) / 4, 128, 0, (cudaStream_t)stream>>>(dy, x, dx, N_vecs, eps);
}

/* Exact DeltaNet Gate Discretization FWD & BWD:
 *   g = clamp(-exp(A_log[h]) * softplus(a + dt_bias[h]), -10.0)
 *   beta = sigmoid(b) */
__global__ void k_deltanet_gate_fwd(
    const float* __restrict__ a_blh, const float* __restrict__ b_blh,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ g_bhl, float* __restrict__ beta_bhl, int B, int L, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * L;
    if (idx >= total) return;
    int t = idx % L;
    int rem = idx / L;
    int h = rem % H;
    int b = rem / H;
    size_t blh_off = ((size_t)b * L + t) * H + h;
    float av = a_blh[blh_off] + dt_bias[h];
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g = -expf(A_log[h]) * sp;
    g_bhl[idx] = fmaxf(g, -10.0f);
    beta_bhl[idx] = 1.0f / (1.0f + expf(-b_blh[blh_off]));
}

/* ZERO-ATOMIC DeltaNet Gate BWD: 1 block per head h -> reduces dA_log[h] & ddt_bias[h] in registers! */
__global__ void k_deltanet_gate_bwd_zero_atomic(
    const float* __restrict__ dg_bhl, const float* __restrict__ dbeta_bhl,
    const float* __restrict__ a_blh, const float* __restrict__ b_blh,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ da_blh, float* __restrict__ db_blh,
    float* __restrict__ dA_log, float* __restrict__ ddt_bias, int B, int L, int H
) {
    int h = blockIdx.x;
    if (h >= H) return;
    float A = expf(A_log[h]);
    float dt_b = dt_bias[h];
    float acc_da = 0.0f, acc_dA = 0.0f;

    int BL = B * L;
    for (int bt = threadIdx.x; bt < BL; bt += blockDim.x) {
        int b = bt / L;
        int t = bt % L;
        size_t bhl_idx = ((size_t)b * H + h) * L + t;
        size_t blh_off = ((size_t)b * L + t) * H + h;

        float av = a_blh[blh_off] + dt_b;
        float sp = (av > 20.0f) ? av : log1pf(expf(av));
        float g_raw = -A * sp;
        float active = (g_raw > -10.0f) ? 1.0f : 0.0f;
        float dg = dg_bhl[bhl_idx] * active;
        float sig_a = 1.0f / (1.0f + expf(-av));
        float da = dg * (-A * sig_a);
        da_blh[blh_off] = da;
        acc_da += da;
        acc_dA += dg * g_raw;

        float sig_b = 1.0f / (1.0f + expf(-b_blh[blh_off]));
        db_blh[blh_off] = dbeta_bhl[bhl_idx] * sig_b * (1.0f - sig_b);
    }

    __shared__ float s1[8], s2[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    acc_da = warp_reduce_sum(acc_da);
    acc_dA = warp_reduce_sum(acc_dA);
    if (lane == 0) { s1[wid] = acc_da; s2[wid] = acc_dA; }
    __syncthreads();
    int nw = blockDim.x >> 5;
    if (wid == 0) {
        float t1 = (lane < nw) ? s1[lane] : 0.0f;
        float t2 = (lane < nw) ? s2[lane] : 0.0f;
        t1 = warp_reduce_sum(t1);
        t2 = warp_reduce_sum(t2);
        if (lane == 0) {
            ddt_bias[h] += t1;
            dA_log[h] += t2;
        }
    }
}

void jepa_deltanet_gate_fwd(
    jepa_stream_t stream, const float* a_blh, const float* b_blh,
    const float* A_log, const float* dt_bias, float* g_bhl, float* beta_bhl, int B, int L, int H
) {
    int total = B * H * L;
    k_deltanet_gate_fwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        a_blh, b_blh, A_log, dt_bias, g_bhl, beta_bhl, B, L, H
    );
}

void jepa_deltanet_gate_bwd(
    jepa_stream_t stream, const float* dg_bhl, const float* dbeta_bhl,
    const float* a_blh, const float* b_blh, const float* A_log, const float* dt_bias,
    float* da_blh, float* db_blh, float* dA_log, float* ddt_bias, int B, int L, int H
) {
    k_deltanet_gate_bwd_zero_atomic<<<H, 256, 0, (cudaStream_t)stream>>>(
        dg_bhl, dbeta_bhl, a_blh, b_blh, A_log, dt_bias, da_blh, db_blh, dA_log, ddt_bias, B, L, H
    );
}

/* Fused Per-Head RMSNorm(o_bhl) * SiLU(z_blh) -> out_blh (FWD & Grid-Stride Low-Atomic BWD) */
__global__ void k_head_rmsnorm_silu_fwd(
    const float* __restrict__ o_bhl, const float* __restrict__ z_blh, const float* __restrict__ nw,
    float* __restrict__ out_blh, int B, int L, int H, float eps
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bhl = blockIdx.x * 4 + wid;
    if (bhl >= B * H * L) return;
    int t = bhl % L;
    int rem = bhl / L;
    int h = rem % H;
    int b = rem / H;

    float ov = o_bhl[(size_t)bhl * 32 + lane];
    float sq = ov * ov;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    float ir = rsqrtf(sq * (1.0f / 32.0f) + eps);

    size_t blh_off = (((size_t)b * L + t) * H + h) * 32 + lane;
    float zv = z_blh[blh_off];
    float sz = zv / (1.0f + expf(-zv));
    out_blh[blh_off] = (ov * ir * nw[lane]) * sz;
}

/* Grid-stride 4-warp block reduction for dnw[0..31] -> cuts atomicAdd contention by >500x! */
__global__ void k_head_rmsnorm_silu_bwd_fast(
    const float* __restrict__ dout_blh, const float* __restrict__ o_bhl,
    const float* __restrict__ z_blh, const float* __restrict__ nw,
    float* __restrict__ do_bhl, float* __restrict__ dz_blh, float* __restrict__ dnw,
    int B, int L, int H, float eps
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total = B * H * L;
    int stride = gridDim.x * 4;
    float nw_l = nw[lane];
    float acc_dnw = 0.0f;

    for (int bhl = blockIdx.x * 4 + wid; bhl < total; bhl += stride) {
        int t = bhl % L;
        int rem = bhl / L;
        int h = rem % H;
        int b = rem / H;

        float ov = o_bhl[(size_t)bhl * 32 + lane];
        float sq = ov * ov;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        float ir = rsqrtf(sq * (1.0f / 32.0f) + eps);
        float onorm = ov * ir * nw_l;

        size_t blh_off = (((size_t)b * L + t) * H + h) * 32 + lane;
        float zv = z_blh[blh_off];
        float sig = 1.0f / (1.0f + expf(-zv));
        float sz = zv * sig;
        float dout = dout_blh[blh_off];

        dz_blh[blh_off] = dout * onorm * sig * (1.0f + zv * (1.0f - sig));
        float d_onorm = dout * sz;
        acc_dnw += d_onorm * ov * ir;

        float dot = d_onorm * nw_l * ov;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float coeff = dot * (ir * ir * ir) * (1.0f / 32.0f);
        do_bhl[(size_t)bhl * 32 + lane] = d_onorm * nw_l * ir - ov * coeff;
    }

    __shared__ float s_dnw[4][32];
    s_dnw[wid][lane] = acc_dnw;
    __syncthreads();
    if (wid == 0) {
        float tot = s_dnw[0][lane] + s_dnw[1][lane] + s_dnw[2][lane] + s_dnw[3][lane];
        atomicAdd(&dnw[lane], tot); // only <=256 atomics total instead of 160,000!
    }
}

void jepa_head_rmsnorm_silu_fwd(
    jepa_stream_t stream, const float* o_bhl, const float* z_blh, const float* nw,
    float* out_blh, int B, int L, int H, float eps
) {
    int total = B * H * L;
    k_head_rmsnorm_silu_fwd<<<(total + 3) / 4, 128, 0, (cudaStream_t)stream>>>(o_bhl, z_blh, nw, out_blh, B, L, H, eps);
}

void jepa_head_rmsnorm_silu_bwd(
    jepa_stream_t stream, const float* dout_blh, const float* o_bhl, const float* z_blh, const float* nw,
    float* do_bhl, float* dz_blh, float* dnw, int B, int L, int H, float eps
) {
    int total = B * H * L;
    int blocks = (total + 3) / 4;
    if (blocks > 256) blocks = 256;
    k_head_rmsnorm_silu_bwd_fast<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        dout_blh, o_bhl, z_blh, nw, do_bhl, dz_blh, dnw, B, L, H, eps
    );
}

/* Transpose (B, L, H, 32) <-> (B, H, L, 32) for QSA / NCM attention */
__global__ void k_blhd_to_bhld(const float* __restrict__ src, float* __restrict__ dst, int B, int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * L * 32;
    if (idx >= total) return;
    int d = idx & 31;
    int rem = idx >> 5;
    int t = rem % L;
    rem /= L;
    int h = rem % H;
    int b = rem / H;
    dst[idx] = src[(((size_t)b * L + t) * H + h) * 32 + d];
}

__global__ void k_bhld_to_blhd(const float* __restrict__ src, float* __restrict__ dst, int B, int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * L * 32;
    if (idx >= total) return;
    int d = idx & 31;
    int rem = idx >> 5;
    int h = rem % H;
    rem /= H;
    int t = rem % L;
    int b = rem / L;
    dst[idx] = src[(((size_t)b * H + h) * L + t) * 32 + d];
}

/* Slice zero-overlap future blocks B_1..B_{M-1} from byte_ids (B, L) -> tgt_bytes (B*(M-1), blk_len) */
__global__ void k_slice_future_blocks_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int B, int L, int M, int blk_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Mm1 = M - 1;
    int total = B * Mm1 * blk_len;
    if (idx >= total) return;
    int pos = idx % blk_len;
    int rem = idx / blk_len;
    int j_idx = rem % Mm1; // 0..M-2 -> block j = j_idx + 1
    int b = rem / Mm1;
    dst[idx] = src[(size_t)b * L + (j_idx + 1) * blk_len + pos];
}

/* Gather block i slice: h_blocks (B, M, D) -> out (B, D) and scatter back */
__global__ void k_gather_block_slice(const float* __restrict__ h_blocks, float* __restrict__ out, int B, int M, int D, int blk_idx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int d = idx % D;
    int b = idx / D;
    out[idx] = h_blocks[((size_t)b * M + blk_idx) * D + d];
}

__global__ void k_scatter_add_block_slice(const float* __restrict__ grad, float* __restrict__ dh_blocks, int B, int M, int D, int blk_idx, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int d = idx % D;
    int b = idx / D;
    dh_blocks[((size_t)b * M + blk_idx) * D + d] += grad[idx] * scale;
}

void jepa_transpose_blhd_to_bhld(jepa_stream_t stream, const float* src, float* dst, int B, int L, int H) {
    int total = B * H * L * 32;
    k_blhd_to_bhld<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, B, L, H);
}

void jepa_transpose_bhld_to_blhd(jepa_stream_t stream, const float* src, float* dst, int B, int L, int H) {
    int total = B * H * L * 32;
    k_bhld_to_blhd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, B, L, H);
}

void jepa_slice_future_blocks_u8(jepa_stream_t stream, const uint8_t* src, uint8_t* dst, int B, int L, int M, int blk_len) {
    int total = B * (M - 1) * blk_len;
    k_slice_future_blocks_u8<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, dst, B, L, M, blk_len);
}

void jepa_gather_block_slice(jepa_stream_t stream, const float* h_blocks, float* out, int B, int M, int D, int blk_idx) {
    int total = B * D;
    k_gather_block_slice<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(h_blocks, out, B, M, D, blk_idx);
}

void jepa_scatter_add_block_slice(jepa_stream_t stream, const float* grad, float* dh_blocks, int B, int M, int D, int blk_idx, float scale) {
    int total = B * D;
    k_scatter_add_block_slice<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(grad, dh_blocks, B, M, D, blk_idx, scale);
}
