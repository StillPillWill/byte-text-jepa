#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <math.h>

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

/* =========================================================================
 * 1. cuBLAS Handle & RTX 3090 Tensor Core GEMM Wrappers (TF32 & 142-TFLOPS BF16)
 * ========================================================================= */
jepa_cublas_t jepa_cublas_create(void) {
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
    return (jepa_cublas_t)handle;
}

void jepa_cublas_destroy(jepa_cublas_t handle) {
    if (handle != nullptr) cublasDestroy((cublasHandle_t)handle);
}

int jepa_gemm_f32(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const float* A, const float* B,
    float beta, float* C
) {
    cublasHandle_t h = (cublasHandle_t)handle;
    cublasSetStream(h, (cudaStream_t)stream);
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasStatus_t st = cublasSgemm(
        h, op_b, op_a,
        N, M, K,
        &alpha, B, ldb, A, lda,
        &beta, C, N
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

int jepa_gemm_bf16(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const uint16_t* A, const uint16_t* B,
    float beta, uint16_t* C
) {
    cublasHandle_t h = (cublasHandle_t)handle;
    cublasSetStream(h, (cudaStream_t)stream);
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasStatus_t st = cublasGemmEx(
        h, op_b, op_a,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, ldb,
        A, CUDA_R_16BF, lda,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

int jepa_gemm_bf16_f32out(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const uint16_t* A, const uint16_t* B,
    float beta, float* C
) {
    cublasHandle_t h = (cublasHandle_t)handle;
    cublasSetStream(h, (cudaStream_t)stream);
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasStatus_t st = cublasGemmEx(
        h, op_b, op_a,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, ldb,
        A, CUDA_R_16BF, lda,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

__global__ void k_ema_update_f4(float* __restrict__ ema, const float* __restrict__ src, int n, float decay, float one_m_decay) {
    int n4 = n >> 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 e = reinterpret_cast<float4*>(ema)[i];
        float4 s = reinterpret_cast<const float4*>(src)[i];
        e.x = decay * e.x + one_m_decay * s.x;
        e.y = decay * e.y + one_m_decay * s.y;
        e.z = decay * e.z + one_m_decay * s.z;
        e.w = decay * e.w + one_m_decay * s.w;
        reinterpret_cast<float4*>(ema)[i] = e;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        int idx = tail + threadIdx.x;
        ema[idx] = decay * ema[idx] + one_m_decay * src[idx];
    }
}

void jepa_ema_update(jepa_stream_t stream, float* ema, const float* src, int n, float decay) {
    int n4 = n >> 2;
    int blocks = (n4 + 255) / 256;
    if (blocks < 1) blocks = 1;
    k_ema_update_f4<<<blocks, 256, 0, (cudaStream_t)stream>>>(ema, src, n, decay, 1.0f - decay);
}

/* =========================================================================
 * 4. Global Grad-Norm Accumulation + Branchless Clipping + NaN/Inf Guard
 * ========================================================================= */
__global__ void k_grad_norm_sq_f4(
    const float* __restrict__ g, float* __restrict__ norm_sq, int32_t* __restrict__ nonfinite_flag, int n
) {
    int n4 = n >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float s = 0.0f;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
        float4 v = g4[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) bad = 1;
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    // Scalar tail
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        float v = g[tail + threadIdx.x];
        if (!isfinite(v)) bad = 1;
        s += v * v;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s = warp_sum(s);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float tot = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) tot = warp_sum(tot);
    if (threadIdx.x == 0 && tot > 0.0f) atomicAdd(norm_sq, tot);
    if (bad && nonfinite_flag != nullptr) atomicOr(nonfinite_flag, 1);
}

__global__ void k_grad_scale_by_clip_f4(
    float* __restrict__ g, const float* __restrict__ norm_sq, int n, float max_norm
) {
    float norm = sqrtf(*norm_sq);
    float scale = (norm > max_norm) ? (max_norm / (norm + 1e-6f)) : 1.0f;
    if (scale >= 1.0f) return;
    int n4 = n >> 2;
    float4* g4 = reinterpret_cast<float4*>(g);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = g4[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        g4[i] = v;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) g[tail + threadIdx.x] *= scale;
}

void jepa_grad_norm_sq_accum(
    jepa_stream_t stream, const float* grad, float* norm_sq, int32_t* nonfinite_flag, int n
) {
    int blocks = ((n >> 2) + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 512) blocks = 512;
    k_grad_norm_sq_f4<<<blocks, 256, 0, (cudaStream_t)stream>>>(grad, norm_sq, nonfinite_flag, n);
}

void jepa_grad_clip_scale(
    jepa_stream_t stream, float* grad, const float* norm_sq, int n, float max_norm
) {
    int blocks = ((n >> 2) + 255) / 256;
    if (blocks < 1) blocks = 1;
    k_grad_scale_by_clip_f4<<<blocks, 256, 0, (cudaStream_t)stream>>>(grad, norm_sq, n, max_norm);
}

/* =========================================================================
 * 5. Vectorized float4 AdamW & Warp-Reduced Muon (FP32 & BF16 Newton-Schulz)
 * ========================================================================= */
__global__ void k_adamw_step_f4(
    float* __restrict__ p, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    int n, float lr, float b1, float b2, float eps, float wd_factor,
    float inv_bc1, float inv_bc2
) {
    int n4 = n >> 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 pv = reinterpret_cast<float4*>(p)[i];
        float4 gv = reinterpret_cast<const float4*>(g)[i];
        float4 mv = reinterpret_cast<float4*>(m)[i];
        float4 vv = reinterpret_cast<float4*>(v)[i];
        #define ADAMW_LANE(C) { \
            mv.C = b1 * mv.C + (1.0f - b1) * gv.C; \
            vv.C = b2 * vv.C + (1.0f - b2) * gv.C * gv.C; \
            pv.C = pv.C * wd_factor - lr * (mv.C * inv_bc1) / (sqrtf(vv.C * inv_bc2) + eps); \
        }
        ADAMW_LANE(x); ADAMW_LANE(y); ADAMW_LANE(z); ADAMW_LANE(w);
        #undef ADAMW_LANE
        reinterpret_cast<float4*>(p)[i] = pv;
        reinterpret_cast<float4*>(m)[i] = mv;
        reinterpret_cast<float4*>(v)[i] = vv;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        int idx = tail + threadIdx.x;
        float gi = g[idx];
        float mi = b1 * m[idx] + (1.0f - b1) * gi;
        float vi = b2 * v[idx] + (1.0f - b2) * gi * gi;
        m[idx] = mi; v[idx] = vi;
        p[idx] = p[idx] * wd_factor - lr * (mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps);
    }
}

void jepa_adamw_step(
    jepa_stream_t stream, float* param, const float* grad, float* m, float* v,
    int n, float lr, float beta1, float beta2, float eps, float wd, int step
) {
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
    int blocks = ((n >> 2) + 255) / 256;
    if (blocks < 1) blocks = 1;
    k_adamw_step_f4<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        param, grad, m, v, n, lr, beta1, beta2, eps, 1.0f - lr * wd, inv_bc1, inv_bc2
    );
}

/* Block-level warp-reduced Nesterov + Frobenius norm (256x less atomic contention!) */
__global__ void k_muon_nesterov_norm_f4(
    const float* __restrict__ grad, float* __restrict__ buf, float* __restrict__ X,
    float* __restrict__ norm_sq, int n, float beta
) {
    int n4 = n >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    float4* b4 = reinterpret_cast<float4*>(buf);
    float4* x4 = reinterpret_cast<float4*>(X);

    float s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
        float4 g = g4[i], b = b4[i], u;
        b.x = beta * b.x + g.x; u.x = g.x + beta * b.x;
        b.y = beta * b.y + g.y; u.y = g.y + beta * b.y;
        b.z = beta * b.z + g.z; u.z = g.z + beta * b.z;
        b.w = beta * b.w + g.w; u.w = g.w + beta * b.w;
        b4[i] = b; x4[i] = u;
        s += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        int idx = tail + threadIdx.x;
        float g = grad[idx];
        float b = beta * buf[idx] + g;
        buf[idx] = b;
        float u = g + beta * b;
        X[idx] = u;
        s += u * u;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s = warp_sum(s);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float tot = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) tot = warp_sum(tot);
    if (threadIdx.x == 0 && tot > 0.0f) atomicAdd(norm_sq, tot);
}

__global__ void k_scale_by_inv_norm_f4(float* __restrict__ X, const float* __restrict__ norm_sq, int n) {
    float inv = rsqrtf(*norm_sq + 1e-12f);
    int n4 = n >> 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<float4*>(X)[i];
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        reinterpret_cast<float4*>(X)[i] = v;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) X[tail + threadIdx.x] *= inv;
}

__global__ void k_scale_to_bf16_f4(
    const float* __restrict__ X, uint16_t* __restrict__ X_bf16, const float* __restrict__ norm_sq, int n
) {
    float inv = rsqrtf(*norm_sq + 1e-12f);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        __nv_bfloat16 b = __float2bfloat16(X[i] * inv);
        X_bf16[i] = *reinterpret_cast<uint16_t*>(&b);
    }
}

/* Bmat = a*I + b*A + c*A^2 (fuses ns_a*I into Bmat -> beta=0 GEMM, zero aliasing, 20% less HBM!) */
__global__ void k_lincomb_iab(
    float* __restrict__ Bmat, const float* __restrict__ A, const float* __restrict__ A2,
    int r, float a_diag, float b, float c
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = r * r;
    if (idx >= total) return;
    int row = idx / r;
    int col = idx % r;
    float diag = (row == col) ? a_diag : 0.0f;
    Bmat[idx] = diag + b * A[idx] + c * A2[idx];
}

__global__ void k_lincomb_iab_bf16(
    uint16_t* __restrict__ Bmat, const uint16_t* __restrict__ A, const uint16_t* __restrict__ A2,
    int r, float a_diag, float b, float c
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = r * r;
    if (idx >= total) return;
    int row = idx / r;
    int col = idx % r;
    float diag = (row == col) ? a_diag : 0.0f;
    float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&A[idx]));
    float a2v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&A2[idx]));
    __nv_bfloat16 res = __float2bfloat16(diag + b * av + c * a2v);
    Bmat[idx] = *reinterpret_cast<uint16_t*>(&res);
}

__global__ void k_muon_apply_f4(
    float* __restrict__ p, const float* __restrict__ orth, int n, float lr_scale, float wd_factor
) {
    int n4 = n >> 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 pv = reinterpret_cast<float4*>(p)[i];
        float4 ov = reinterpret_cast<const float4*>(orth)[i];
        pv.x = pv.x * wd_factor - lr_scale * ov.x;
        pv.y = pv.y * wd_factor - lr_scale * ov.y;
        pv.z = pv.z * wd_factor - lr_scale * ov.z;
        pv.w = pv.w * wd_factor - lr_scale * ov.w;
        reinterpret_cast<float4*>(p)[i] = pv;
    }
    int tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        int idx = tail + threadIdx.x;
        p[idx] = p[idx] * wd_factor - lr_scale * orth[idx];
    }
}

/* Cautious NorMuon: column-wise (output-neuron) second moment v_out[cols] + Frobenius preservation +
 * Moonlight/Kimi K2 RMS-matched scaling 0.2*sqrt(max(rows, cols)) + Cautious masking (orth * grad > 0). */
__global__ void k_normuon_col_stats_f32(
    const float* __restrict__ O, const float* __restrict__ grad,
    float* __restrict__ v_out, float* __restrict__ col_scale, float* __restrict__ norms,
    int rows, int cols, float beta2, float inv_bc2
) {
    __shared__ float s_sq[8];
    __shared__ float s_pos[8];
    const int j = blockIdx.x;
    if (j >= cols) return;
    float sq = 0.0f, pos = 0.0f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const size_t idx = (size_t)i * cols + j;
        const float ov = O[idx];
        const float g = grad[idx];
        sq += ov * ov;
        if (ov * g > 0.0f) pos += 1.0f;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sq = warp_sum(sq);
    pos = warp_sum(pos);
    if (lane == 0) { s_sq[wid] = sq; s_pos[wid] = pos; }
    __syncthreads();
    const int nw = blockDim.x >> 5;
    if (wid == 0) {
        float t1 = (lane < nw) ? s_sq[lane] : 0.0f;
        float t2 = (lane < nw) ? s_pos[lane] : 0.0f;
        t1 = warp_sum(t1);
        t2 = warp_sum(t2);
        if (lane == 0) {
            const float ms = t1 / (float)rows;
            const float v = beta2 * v_out[j] + (1.0f - beta2) * ms;
            v_out[j] = v;
            const float inv_s = rsqrtf(v * inv_bc2 + 1e-8f);
            col_scale[j] = inv_s;
            atomicAdd(&norms[0], t1);
            atomicAdd(&norms[1], t1 * inv_s * inv_s);
            atomicAdd(&norms[2], t2);
        }
    }
}

__global__ void k_normuon_col_stats_bf16(
    const uint16_t* __restrict__ O_bf16, const float* __restrict__ grad,
    float* __restrict__ v_out, float* __restrict__ col_scale, float* __restrict__ norms,
    int rows, int cols, float beta2, float inv_bc2
) {
    __shared__ float s_sq[8];
    __shared__ float s_pos[8];
    const int j = blockIdx.x;
    if (j >= cols) return;
    float sq = 0.0f, pos = 0.0f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const size_t idx = (size_t)i * cols + j;
        const float ov = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&O_bf16[idx]));
        const float g = grad[idx];
        sq += ov * ov;
        if (ov * g > 0.0f) pos += 1.0f;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sq = warp_sum(sq);
    pos = warp_sum(pos);
    if (lane == 0) { s_sq[wid] = sq; s_pos[wid] = pos; }
    __syncthreads();
    const int nw = blockDim.x >> 5;
    if (wid == 0) {
        float t1 = (lane < nw) ? s_sq[lane] : 0.0f;
        float t2 = (lane < nw) ? s_pos[lane] : 0.0f;
        t1 = warp_sum(t1);
        t2 = warp_sum(t2);
        if (lane == 0) {
            const float ms = t1 / (float)rows;
            const float v = beta2 * v_out[j] + (1.0f - beta2) * ms;
            v_out[j] = v;
            const float inv_s = rsqrtf(v * inv_bc2 + 1e-8f);
            col_scale[j] = inv_s;
            atomicAdd(&norms[0], t1);
            atomicAdd(&norms[1], t1 * inv_s * inv_s);
            atomicAdd(&norms[2], t2);
        }
    }
}

__global__ void k_normuon_cautious_apply_f32(
    float* __restrict__ p, const float* __restrict__ O, const float* __restrict__ grad,
    const float* __restrict__ col_scale, const float* __restrict__ norms,
    int n, int cols, float lr_rms, float wd_factor
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float n0 = norms[0];
    const float n1 = norms[1];
    const float frob = (n0 > 0.0f && n1 > 1e-12f) ? sqrtf(n0 / n1) : 0.0f;
    const float active_frac = fmaxf(norms[2] / (float)n, 0.1f);
    const float step_scale = lr_rms * frob / active_frac;
    const float ov = O[idx];
    const float g = grad[idx];
    const float u = (ov * g > 0.0f) ? (ov * col_scale[idx % cols]) : 0.0f;
    p[idx] = p[idx] * wd_factor - step_scale * u;
}

__global__ void k_normuon_cautious_apply_bf16(
    float* __restrict__ p, const uint16_t* __restrict__ O_bf16, const float* __restrict__ grad,
    const float* __restrict__ col_scale, const float* __restrict__ norms,
    int n, int cols, float lr_rms, float wd_factor
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float n0 = norms[0];
    const float n1 = norms[1];
    const float frob = (n0 > 0.0f && n1 > 1e-12f) ? sqrtf(n0 / n1) : 0.0f;
    const float active_frac = fmaxf(norms[2] / (float)n, 0.1f);
    const float step_scale = lr_rms * frob / active_frac;
    const float ov = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&O_bf16[idx]));
    const float g = grad[idx];
    const float u = (ov * g > 0.0f) ? (ov * col_scale[idx % cols]) : 0.0f;
    p[idx] = p[idx] * wd_factor - step_scale * u;
}

void jepa_muon_step(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* v_out, float* scratch,
    int rows, int cols, float lr, float momentum, float wd, int step1
) {
    cudaStream_t s = (cudaStream_t)stream;
    int n = rows * cols;
    int r = (rows <= cols) ? rows : cols;
    int c = (rows <= cols) ? cols : rows;
    int transposed = (rows > cols) ? 1 : 0;

    float* X_in = scratch;
    float* X_out = X_in + n;
    float* A = X_out + n;
    float* A2 = A + r * r;
    float* Bmat = A2 + r * r;
    float* norm_sq = Bmat + r * r;
    float* norms = norm_sq + 16;
    float* col_scale = norms + 16;

    int blocks_n4 = ((n >> 2) + 255) / 256;
    if (blocks_n4 < 1) blocks_n4 = 1;
    int blocks_rr = (r * r + 255) / 256;

    cudaMemsetAsync(norm_sq, 0, sizeof(float), s);
    k_muon_nesterov_norm_f4<<<(blocks_n4 > 512 ? 512 : blocks_n4), 256, 0, s>>>(grad, mom_buf, X_in, norm_sq, n, momentum);
    k_scale_by_inv_norm_f4<<<blocks_n4, 256, 0, s>>>(X_in, norm_sq, n);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; ++it) {
        if (!transposed) {
            jepa_gemm_f32(cublas, stream, 0, 1, r, r, c, 1.0f, X_in, X_in, 0.0f, A);
            jepa_gemm_f32(cublas, stream, 0, 0, r, r, r, 1.0f, A, A, 0.0f, A2);
            k_lincomb_iab<<<blocks_rr, 256, 0, s>>>(Bmat, A, A2, r, ns_a, ns_b, ns_c);
            jepa_gemm_f32(cublas, stream, 0, 0, r, c, r, 1.0f, Bmat, X_in, 0.0f, X_out);
        } else {
            jepa_gemm_f32(cublas, stream, 1, 0, r, r, c, 1.0f, X_in, X_in, 0.0f, A);
            jepa_gemm_f32(cublas, stream, 0, 0, r, r, r, 1.0f, A, A, 0.0f, A2);
            k_lincomb_iab<<<blocks_rr, 256, 0, s>>>(Bmat, A, A2, r, ns_a, ns_b, ns_c);
            jepa_gemm_f32(cublas, stream, 0, 0, c, r, r, 1.0f, X_in, Bmat, 0.0f, X_out);
        }
        float* tmp = X_in; X_in = X_out; X_out = tmp;
    }

    const float beta2 = 0.95f;
    const float inv_bc2 = 1.0f / fmaxf(1.0f - powf(beta2, (float)(step1 > 0 ? step1 : 1)), 1e-6f);
    cudaMemsetAsync(norms, 0, 3 * sizeof(float), s);
    k_normuon_col_stats_f32<<<cols, 256, 0, s>>>(X_in, grad, v_out, col_scale, norms, rows, cols, beta2, inv_bc2);
    const float rms_scale = 0.2f * sqrtf((float)(rows > cols ? rows : cols));
    k_normuon_cautious_apply_f32<<<(n + 255) / 256, 256, 0, s>>>(param, X_in, grad, col_scale, norms, n, cols, lr * rms_scale, 1.0f - lr * wd);
}

/* RTX 3090 (sm_86) 142-TFLOPS BF16 Tensor Core Newton-Schulz Cautious NorMuon */
void jepa_muon_step_bf16(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* v_out, float* scratch,
    int rows, int cols, float lr, float momentum, float wd, int step1
) {
    cudaStream_t s = (cudaStream_t)stream;
    int n = rows * cols;
    int r = (rows <= cols) ? rows : cols;
    int c = (rows <= cols) ? cols : rows;
    int transposed = (rows > cols) ? 1 : 0;

    float* X_f32 = scratch;
    float* norm_sq = X_f32 + n;
    float* norms = norm_sq + 16;
    float* col_scale = norms + 16;
    int col_al = (cols + 31) & ~31;
    int n_al = (n + 31) & ~31;
    int rr_al = (r * r + 31) & ~31;
    uint16_t* X_in = reinterpret_cast<uint16_t*>(col_scale + col_al);
    uint16_t* X_out = X_in + n_al;
    uint16_t* A_bf = X_out + n_al;
    uint16_t* A2_bf = A_bf + rr_al;
    uint16_t* B_bf = A2_bf + rr_al;

    int blocks_n4 = ((n >> 2) + 255) / 256;
    if (blocks_n4 < 1) blocks_n4 = 1;
    int blocks_rr = (r * r + 255) / 256;

    cudaMemsetAsync(norm_sq, 0, sizeof(float), s);
    k_muon_nesterov_norm_f4<<<(blocks_n4 > 512 ? 512 : blocks_n4), 256, 0, s>>>(grad, mom_buf, X_f32, norm_sq, n, momentum);
    k_scale_to_bf16_f4<<<(n + 255) / 256, 256, 0, s>>>(X_f32, X_in, norm_sq, n);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; ++it) {
        if (!transposed) {
            jepa_gemm_bf16(cublas, stream, 0, 1, r, r, c, 1.0f, X_in, X_in, 0.0f, A_bf);
            jepa_gemm_bf16(cublas, stream, 0, 0, r, r, r, 1.0f, A_bf, A_bf, 0.0f, A2_bf);
            k_lincomb_iab_bf16<<<blocks_rr, 256, 0, s>>>(B_bf, A_bf, A2_bf, r, ns_a, ns_b, ns_c);
            jepa_gemm_bf16(cublas, stream, 0, 0, r, c, r, 1.0f, B_bf, X_in, 0.0f, X_out);
        } else {
            jepa_gemm_bf16(cublas, stream, 1, 0, r, r, c, 1.0f, X_in, X_in, 0.0f, A_bf);
            jepa_gemm_bf16(cublas, stream, 0, 0, r, r, r, 1.0f, A_bf, A_bf, 0.0f, A2_bf);
            k_lincomb_iab_bf16<<<blocks_rr, 256, 0, s>>>(B_bf, A_bf, A2_bf, r, ns_a, ns_b, ns_c);
            jepa_gemm_bf16(cublas, stream, 0, 0, c, r, r, 1.0f, X_in, B_bf, 0.0f, X_out);
        }
        uint16_t* tmp = X_in; X_in = X_out; X_out = tmp;
    }

    const float beta2 = 0.95f;
    const float inv_bc2 = 1.0f / fmaxf(1.0f - powf(beta2, (float)(step1 > 0 ? step1 : 1)), 1e-6f);
    cudaMemsetAsync(norms, 0, 3 * sizeof(float), s);
    k_normuon_col_stats_bf16<<<cols, 256, 0, s>>>(X_in, grad, v_out, col_scale, norms, rows, cols, beta2, inv_bc2);
    const float rms_scale = 0.2f * sqrtf((float)(rows > cols ? rows : cols));
    k_normuon_cautious_apply_bf16<<<(n + 255) / 256, 256, 0, s>>>(param, X_in, grad, col_scale, norms, n, cols, lr * rms_scale, 1.0f - lr * wd);
}
