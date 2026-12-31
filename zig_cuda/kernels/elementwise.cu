#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

/* =========================================================================
 * 1. Fused Warp-Reduced FP32 RMSNorm (Forward & Backward)
 * ========================================================================= */
__global__ void k_rmsnorm_fwd(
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
    const float* xr = x + (size_t)row * dim;
    float* outr = out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    float total = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / (float)dim + eps);
    __syncthreads();

    float ir = smem[0];
    if (threadIdx.x == 0 && inv_rms != nullptr) inv_rms[row] = ir;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        outr[i] = xr[i] * ir * w[i];
    }
}

__global__ void k_rmsnorm_bwd(
    const float* __restrict__ dout,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ dw,
    int rows,
    int dim
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* dr = dout + (size_t)row * dim;
    const float* xr = x + (size_t)row * dim;
    float* dxr = dx + (size_t)row * dim;
    float ir = inv_rms[row];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float dyw = dr[i] * w[i];
        dot += dyw * xr[i];
        atomicAdd(&dw[i], dr[i] * xr[i] * ir);
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();

    float total = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = total * (ir * ir * ir) / (float)dim;
    __syncthreads();

    float coeff = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dxr[i] = dr[i] * w[i] * ir - xr[i] * coeff;
    }
}

void jepa_rmsnorm_fwd(
    jepa_stream_t stream, const float* x, const float* weight,
    float* out, float* inv_rms, int rows, int dim, float eps
) {
    int threads = (dim <= 128) ? 128 : 256;
    k_rmsnorm_fwd<<<rows, threads, 0, (cudaStream_t)stream>>>(x, weight, out, inv_rms, rows, dim, eps);
}

void jepa_rmsnorm_bwd(
    jepa_stream_t stream, const float* dout, const float* x, const float* weight,
    const float* inv_rms, float* dx, float* dweight, int rows, int dim
) {
    int threads = (dim <= 128) ? 128 : 256;
    k_rmsnorm_bwd<<<rows, threads, 0, (cudaStream_t)stream>>>(dout, x, weight, inv_rms, dx, dweight, rows, dim);
}

/* =========================================================================
 * 2. Fused SwiGLU (Forward & Backward)
 * ========================================================================= */
__global__ void k_swiglu_fwd(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    float sig = 1.0f / (1.0f + expf(-gv));
    out[i] = (gv * sig) * u[i];
}

__global__ void k_swiglu_bwd(
    const float* __restrict__ dout, const float* __restrict__ g, const float* __restrict__ u,
    float* __restrict__ dg, float* __restrict__ du, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = dout[i];
    float gv = g[i];
    float uv = u[i];
    float sig = 1.0f / (1.0f + expf(-gv));
    float silu = gv * sig;
    du[i] = d * silu;
    dg[i] = d * uv * sig * (1.0f + gv * (1.0f - sig));
}

void jepa_swiglu_fwd(jepa_stream_t stream, const float* gate, const float* up, float* out, int n) {
    int blocks = (n + 255) / 256;
    k_swiglu_fwd<<<blocks, 256, 0, (cudaStream_t)stream>>>(gate, up, out, n);
}

void jepa_swiglu_bwd(
    jepa_stream_t stream, const float* dout, const float* gate, const float* up,
    float* dgate, float* dup, int n
) {
    int blocks = (n + 255) / 256;
    k_swiglu_bwd<<<blocks, 256, 0, (cudaStream_t)stream>>>(dout, gate, up, dgate, dup, n);
}

/* =========================================================================
 * 3. Fused Causal Depthwise Conv1d (kernel=4) + SiLU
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
        if (src_t >= 0) {
            acc += xb[(size_t)src_t * C + c] * wc[k];
        }
    }
    float sig = 1.0f / (1.0f + expf(-acc));
    out[idx] = acc * sig;
}

__global__ void k_causal_conv1d_silu_bwd(
    const float* __restrict__ dout, const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ dx, float* __restrict__ dw,
    float* __restrict__ db, int B, int L, int C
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
    float sig = 1.0f / (1.0f + expf(-acc));
    float dpre = dout[idx] * sig * (1.0f + acc * (1.0f - sig));

    atomicAdd(&db[c], dpre);
    float* dxb = dx + (size_t)batch * L * C;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int src_t = t - (3 - k);
        if (src_t >= 0) {
            atomicAdd(&dw[(size_t)c * 4 + k], dpre * xb[(size_t)src_t * C + c]);
            atomicAdd(&dxb[(size_t)src_t * C + c], dpre * wc[k]);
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
    int total = B * L * C;
    k_causal_conv1d_silu_bwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        dout, x, weight, bias, dx, dweight, dbias, B, L, C
    );
}

/* =========================================================================
 * 4. Fused FP32 RoPE (Forward & Backward)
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
    float cs = cosf(angle);
    float sn = sign * sinf(angle);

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
 * 5. Raw UTF-8 Byte Embedding (Forward & Backward)
 * ========================================================================= */
__global__ void k_emb_fwd(const uint8_t* __restrict__ ids, const float* __restrict__ table, float* __restrict__ out, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    int pos = idx / D;
    out[idx] = table[(int)ids[pos] * D + d];
}

__global__ void k_emb_bwd(const uint8_t* __restrict__ ids, const float* __restrict__ dout, float* __restrict__ dtable, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    int pos = idx / D;
    atomicAdd(&dtable[(int)ids[pos] * D + d], dout[idx]);
}

void jepa_embedding_fwd(jepa_stream_t stream, const uint8_t* byte_ids, const float* table, float* out, int N, int D) {
    int total = N * D;
    k_emb_fwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(byte_ids, table, out, N, D);
}

void jepa_embedding_bwd(jepa_stream_t stream, const uint8_t* byte_ids, const float* dout, float* dtable, int N, int D) {
    int total = N * D;
    k_emb_bwd<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(byte_ids, dout, dtable, N, D);
}
