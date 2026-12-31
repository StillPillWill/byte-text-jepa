#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>

/* =========================================================================
 * 1. cuBLAS Handle & RTX 3090 Tensor Core GEMM Wrapper
 * ========================================================================= */
jepa_cublas_t jepa_cublas_create(void) {
    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    // Enable TF32 Tensor Cores on Ampere+ (RTX 3090 sm_86); safe no-op on older GPUs
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
    return (jepa_cublas_t)handle;
}

void jepa_cublas_destroy(jepa_cublas_t handle) {
    if (handle != nullptr) cublasDestroy((cublasHandle_t)handle);
}

int jepa_gemm_f32(
    jepa_cublas_t handle,
    jepa_stream_t stream,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    const float* A,
    const float* B,
    float beta,
    float* C
) {
    cublasHandle_t h = (cublasHandle_t)handle;
    cublasSetStream(h, (cudaStream_t)stream);
    // Row-major C(M,N) = op(A)(M,K) @ op(B)(K,N) <-> Col-major C^T(N,M) = op(B)^T @ op(A)^T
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

/* =========================================================================
 * 2. Fused Symmetric Cross-Document InfoNCE + Cosine Alignment
 * ========================================================================= */
__global__ void k_l2norm_rows(const float* __restrict__ x, float* __restrict__ xn, float* __restrict__ inv_n, int B, int D) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xb = x + (size_t)b * D;
    float* xnb = xn + (size_t)b * D;

    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xb[i];
        s += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    }
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot + 1e-12f);
    __syncthreads();
    float ir = smem[0];
    if (threadIdx.x == 0) inv_n[b] = ir;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xnb[i] = xb[i] * ir;
}

__global__ void k_infonce_sim_softmax_bwd(
    const float* __restrict__ pn,
    const float* __restrict__ tn,
    const float* __restrict__ p_inv,
    const float* __restrict__ t_inv,
    float* __restrict__ dpred,
    float* __restrict__ dtgt,
    float* __restrict__ out_loss,
    float* __restrict__ out_acc,
    int B, int D, float temp, float cosine_weight
) {
    // Simple exact kernel for B <= 128: single block computes (B, B) similarity, symmetric CE, and grads
    extern __shared__ float smem[];
    float* sim = smem;               // B * B
    float* prob_row = sim + B * B;   // B * B
    float* prob_col = prob_row + B * B; // B * B

    int tid = threadIdx.x;
    int stride = blockDim.x;
    float inv_t = 1.0f / temp;

    // 1. Compute scaled cosine similarity matrix sim[i, j] = (pn[i] . tn[j]) / temp
    for (int idx = tid; idx < B * B; idx += stride) {
        int i = idx / B, j = idx % B;
        float dot = 0.0f;
        const float* pi = pn + (size_t)i * D;
        const float* tj = tn + (size_t)j * D;
        for (int d = 0; d < D; ++d) dot += pi[d] * tj[d];
        sim[idx] = dot * inv_t;
    }
    __syncthreads();

    // 2. Row softmax & accuracy
    for (int i = tid; i < B; i += stride) {
        float mx = -1e30f;
        int argm = 0;
        for (int j = 0; j < B; ++j) {
            float v = sim[i * B + j];
            if (v > mx) { mx = v; argm = j; }
        }
        float sum = 0.0f;
        for (int j = 0; j < B; ++j) {
            float e = expf(sim[i * B + j] - mx);
            prob_row[i * B + j] = e;
            sum += e;
        }
        for (int j = 0; j < B; ++j) prob_row[i * B + j] /= sum;
        // Reuse diagonal for loss/acc accumulation
        atomicAdd(out_loss, -0.5f * logf(fmaxf(prob_row[i * B + i], 1e-12f)) / (float)B);
        atomicAdd(out_loss, cosine_weight * (1.0f - sim[i * B + i] * temp) / (float)B);
        if (argm == i) atomicAdd(out_acc, 1.0f / (float)B);
    }

    // 3. Column softmax
    for (int j = tid; j < B; j += stride) {
        float mx = -1e30f;
        for (int i = 0; i < B; ++i) mx = fmaxf(mx, sim[i * B + j]);
        float sum = 0.0f;
        for (int i = 0; i < B; ++i) {
            float e = expf(sim[i * B + j] - mx);
            prob_col[i * B + j] = e;
            sum += e;
        }
        for (int i = 0; i < B; ++i) prob_col[i * B + j] /= sum;
        atomicAdd(out_loss, -0.5f * logf(fmaxf(prob_col[j * B + j], 1e-12f)) / (float)B);
    }
    __syncthreads();

    // 4. Gradient wrt normalized vectors -> chain rule through L2 normalize
    for (int i = tid; i < B; i += stride) {
        float dot_dp = 0.0f;
        const float* pi = pn + (size_t)i * D;
        float* dpi = dpred + (size_t)i * D;
        for (int d = 0; d < D; ++d) {
            float g_pn = 0.0f;
            for (int j = 0; j < B; ++j) {
                float dsim = 0.5f * ((prob_row[i * B + j] - (i == j ? 1.0f : 0.0f))
                                   + (prob_col[i * B + j] - (i == j ? 1.0f : 0.0f))) / (float)B;
                float g_cos = (i == j) ? (-cosine_weight / (float)B) : 0.0f;
                g_pn += (dsim * inv_t + g_cos) * tn[(size_t)j * D + d];
            }
            dpi[d] = g_pn;
            dot_dp += g_pn * pi[d];
        }
        float ir = p_inv[i];
        for (int d = 0; d < D; ++d) dpi[d] = (dpi[d] - pi[d] * dot_dp) * ir;
    }

    if (dtgt != nullptr) {
        for (int j = tid; j < B; j += stride) {
            float dot_dt = 0.0f;
            const float* tj = tn + (size_t)j * D;
            float* dtj = dtgt + (size_t)j * D;
            for (int d = 0; d < D; ++d) {
                float g_tn = 0.0f;
                for (int i = 0; i < B; ++i) {
                    float dsim = 0.5f * ((prob_row[i * B + j] - (i == j ? 1.0f : 0.0f))
                                       + (prob_col[i * B + j] - (i == j ? 1.0f : 0.0f))) / (float)B;
                    g_tn += (dsim * inv_t) * pn[(size_t)i * D + d];
                }
                dtj[d] = g_tn;
                dot_dt += g_tn * tj[d];
            }
            float ir = t_inv[j];
            for (int d = 0; d < D; ++d) dtj[d] = (dtj[d] - tj[d] * dot_dt) * ir;
        }
    }
}

void jepa_infonce_fwd_bwd(
    jepa_stream_t stream,
    const float* pred, const float* tgt,
    float* dpred, float* dtgt,
    float* out_loss, float* out_acc,
    int B, int D, float temp, float cosine_weight
) {
    cudaStream_t s = (cudaStream_t)stream;
    float *pn, *tn, *p_inv, *t_inv;
    cudaMallocAsync(&pn, (size_t)B * D * sizeof(float), s);
    cudaMallocAsync(&tn, (size_t)B * D * sizeof(float), s);
    cudaMallocAsync(&p_inv, (size_t)B * sizeof(float), s);
    cudaMallocAsync(&t_inv, (size_t)B * sizeof(float), s);
    cudaMemsetAsync(out_loss, 0, sizeof(float), s);
    cudaMemsetAsync(out_acc, 0, sizeof(float), s);

    k_l2norm_rows<<<B, 128, 0, s>>>(pred, pn, p_inv, B, D);
    k_l2norm_rows<<<B, 128, 0, s>>>(tgt, tn, t_inv, B, D);

    size_t smem_bytes = (size_t)3 * B * B * sizeof(float);
    k_infonce_sim_softmax_bwd<<<1, 256, smem_bytes, s>>>(
        pn, tn, p_inv, t_inv, dpred, dtgt, out_loss, out_acc, B, D, temp, cosine_weight
    );

    cudaFreeAsync(pn, s);
    cudaFreeAsync(tn, s);
    cudaFreeAsync(p_inv, s);
    cudaFreeAsync(t_inv, s);
}

/* =========================================================================
 * 3. Fused AdamW & Muon (5-Step Quintic Newton-Schulz via cuBLAS)
 * ========================================================================= */
__global__ void k_adamw_step(
    float* __restrict__ p, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    int n, float lr, float b1, float b2, float eps, float wd,
    float inv_bc1, float inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float pi = p[i] * (1.0f - lr * wd);
    p[i] = pi - lr * m_hat / (sqrtf(v_hat) + eps);
}

void jepa_adamw_step(
    jepa_stream_t stream, float* param, const float* grad, float* m, float* v,
    int n, float lr, float beta1, float beta2, float eps, float wd, int step
) {
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
    k_adamw_step<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        param, grad, m, v, n, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2
    );
}

__global__ void k_muon_nesterov_norm(
    const float* __restrict__ grad, float* __restrict__ buf, float* __restrict__ X,
    float* __restrict__ norm_sq, int n, float beta
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float b = beta * buf[i] + g;
    buf[i] = b;
    float u = g + beta * b; // Nesterov momentum
    X[i] = u;
    atomicAdd(norm_sq, u * u);
}

__global__ void k_scale_by_inv_norm(float* __restrict__ X, const float* __restrict__ norm_sq, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv = rsqrtf(*norm_sq + 1e-12f);
    X[i] *= inv;
}

__global__ void k_lincomb_ab(float* __restrict__ Bmat, const float* __restrict__ A, const float* __restrict__ A2, int n, float b, float c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Bmat[i] = b * A[i] + c * A2[i];
}

__global__ void k_muon_apply(float* __restrict__ p, const float* __restrict__ orth, int n, float lr_scale, float wd_factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = p[i] * wd_factor - lr_scale * orth[i];
}

void jepa_muon_step(
    jepa_cublas_t cublas, jepa_stream_t stream,
    float* param, const float* grad, float* mom_buf, float* scratch,
    int rows, int cols, float lr, float momentum, float wd
) {
    cudaStream_t s = (cudaStream_t)stream;
    int n = rows * cols;
    int r = (rows <= cols) ? rows : cols;
    int c = (rows <= cols) ? cols : rows;
    int transposed = (rows > cols) ? 1 : 0;

    float* X = scratch;
    float* A = X + n;
    float* A2 = A + r * r;
    float* Bmat = A2 + r * r;
    float* norm_sq = Bmat + r * r;

    cudaMemsetAsync(norm_sq, 0, sizeof(float), s);
    k_muon_nesterov_norm<<<(n + 255) / 256, 256, 0, s>>>(grad, mom_buf, X, norm_sq, n, momentum);
    k_scale_by_inv_norm<<<(n + 255) / 256, 256, 0, s>>>(X, norm_sq, n);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; ++it) {
        if (!transposed) {
            // A = X @ X^T  (r x r)
            jepa_gemm_f32(cublas, stream, 0, 1, r, r, c, 1.0f, X, X, 0.0f, A);
            // A2 = A @ A   (r x r)
            jepa_gemm_f32(cublas, stream, 0, 0, r, r, r, 1.0f, A, A, 0.0f, A2);
            k_lincomb_ab<<<(r * r + 255) / 256, 256, 0, s>>>(Bmat, A, A2, r * r, ns_b, ns_c);
            // X = a * X + Bmat @ X
            jepa_gemm_f32(cublas, stream, 0, 0, r, c, r, 1.0f, Bmat, X, ns_a, X);
        } else {
            // X stored as (c x r); A = X^T @ X (r x r)
            jepa_gemm_f32(cublas, stream, 1, 0, r, r, c, 1.0f, X, X, 0.0f, A);
            jepa_gemm_f32(cublas, stream, 0, 0, r, r, r, 1.0f, A, A, 0.0f, A2);
            k_lincomb_ab<<<(r * r + 255) / 256, 256, 0, s>>>(Bmat, A, A2, r * r, ns_b, ns_c);
            // X = a * X + X @ Bmat
            jepa_gemm_f32(cublas, stream, 0, 0, c, r, r, 1.0f, X, Bmat, ns_a, X);
        }
    }

    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    k_muon_apply<<<(n + 255) / 256, 256, 0, s>>>(param, X, n, lr * aspect, 1.0f - lr * wd);
}
