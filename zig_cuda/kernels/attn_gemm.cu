#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>

/* =========================================================================
 * Causal GQA attention on cuBLAS batched GEMMs (tensor cores on sm_80+).
 *
 * Same math as k_qsa_gqa_fwd_flash / k_qsa_gqa_bwd_* in qsa_attn.cu, for the no-window case (L <= 1024):
 *   S = sqrt(HD) * q.k ; causal (key s <= query t) ; key s and query t must both be valid in valid_mask ;
 *   invalid queries give out = 0, lse = 0 and no gradient ; invalid keys get zero dk, dv.
 *
 * Layout: q, out, dout, dq are [B, H_q, L, HD]; k, v, dk, dv are [B, H_kv, L, HD]; lse is [B, H_q, L].
 * The G = H_q / H_kv query heads that share one kv head are contiguous, so for each (b, kv head) the queries form
 * one [G*L, HD] matrix and every product is a strided batched GEMM with batch = B * H_kv.
 *
 * Precision (as FlashAttention): every GEMM takes BF16 inputs and accumulates in FP32 on the tensor cores. q, k, v
 * and dO are cast to BF16 once per call; S, the softmax statistics, dP and D_t stay FP32; P and dS are written as
 * BF16 into their own row's slot of the FP32 buffer (BF16 leading dimension 2L), so no extra scratch and no
 * cross-row race (each warp reads its whole row before writing it).
 *
 * Scratch: S and dS are each B * H_q * L * L floats (the full score matrix; the causal upper half is written as 0).
 * ========================================================================= */

static constexpr int AG_HD = 32;
extern const int32_t* g_jepa_qs;  // D16 query branching (elementwise.cu): a query slot attends to the prefix and itself
extern int g_jepa_bidir;          // Discrete Flow Matching decoder: bidirectional attention over the span slots
static constexpr int AG_MAX_PER_LANE = 32;  // L <= 1024

int jepa_gemm_f32_sb(
    jepa_cublas_t handle, jepa_stream_t stream,
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float* A, long long stride_a, const float* B, long long stride_b,
    float beta, float* C, long long stride_c, int batch
) {
    // Row-major semantics, tight leading dimensions, same convention as jepa_gemm_f32.
    cublasHandle_t h = (cublasHandle_t)handle;
    cublasSetStream(h, (cudaStream_t)stream);
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasStatus_t st = cublasSgemmStridedBatched(
        h, op_b, op_a, N, M, K,
        &alpha, B, ldb, stride_b, A, lda, stride_a,
        &beta, C, N, stride_c, batch
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

/* Row-major strided batched GEMM, BF16 A/B, FP32 C, explicit row strides (lda/ldb in elements as stored). */
static int ag_gemm_bf16_sb(
    cublasHandle_t h, int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t* A, int lda, long long sA, const uint16_t* B, int ldb, long long sB,
    float beta, float* C, int ldc, long long sC, int batch
) {
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        h, op_b, op_a, N, M, K,
        &alpha, B, CUDA_R_16BF, ldb, sB, A, CUDA_R_16BF, lda, sA,
        &beta, C, CUDA_R_32F, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

/* BF16 copies of q, k, v, dout: one grow-on-demand device buffer, kept across calls (single compute stream). */
static uint16_t* ag_bf16_scratch(size_t elems) {
    static uint16_t* buf = nullptr;
    static size_t cap = 0;
    if (elems > cap) {
        if (buf) cudaFree(buf);
        cudaMalloc(&buf, elems * sizeof(uint16_t));
        cap = elems;
    }
    return buf;
}

__device__ __forceinline__ uint16_t ag_f2bf(float x) {  // round to nearest even
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* One warp per score row r = (b*H_q + hq)*L + t. In place: S -> P (BF16, in the row's own slot). */
__global__ void k_attn_softmax_rows(
    float* __restrict__ S, float* __restrict__ lse, const uint8_t* __restrict__ valid_mask,
    int H_q, int L, int rows, const int32_t* __restrict__ qs, int bidir
) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    int t = r % L;
    int b = (r / L) / H_q;
    const uint8_t* vm = (valid_mask == nullptr) ? nullptr : valid_mask + (size_t)b * L;
    float* row = S + (size_t)r * L;
    bool q_ok = (vm == nullptr) || vm[t];
    const int q0 = (qs != nullptr) ? qs[b] : -1;
    const bool is_q = (q0 >= 0 && t >= q0);
    int n_per = (L + 31) >> 5;

    float vals[AG_MAX_PER_LANE];
    float m = -1e30f;
#pragma unroll
    for (int i = 0; i < AG_MAX_PER_LANE; ++i) {
        vals[i] = -1e30f;
        if (i < n_per) {
            int j = lane + 32 * i;
            if (q_ok && (bidir || j <= t) && (vm == nullptr || vm[j]) && (!is_q || j < q0 || j == t)) vals[i] = row[j];
            m = fmaxf(m, vals[i]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));

    float l = 0.0f;
#pragma unroll
    for (int i = 0; i < AG_MAX_PER_LANE; ++i) {
        if (i < n_per) {
            float p = (vals[i] > -1e29f) ? __expf(vals[i] - m) : 0.0f;
            vals[i] = p;
            l += p;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);

    float inv_l = q_ok ? 1.0f / fmaxf(l, 1e-12f) : 0.0f;
    __syncwarp();  // every lane has read its part of the row before any lane overwrites it
    uint16_t* prow = reinterpret_cast<uint16_t*>(row);  // P as BF16, row stride 2L elements
#pragma unroll
    for (int i = 0; i < AG_MAX_PER_LANE; ++i) {
        if (i < n_per) {
            int j = lane + 32 * i;
            if (j < L) prow[j] = ag_f2bf(vals[i] * inv_l);
        }
    }
    if (lane == 0 && lse != nullptr) lse[r] = q_ok ? (m + logf(fmaxf(l, 1e-12f))) : 0.0f;
}

/* One warp per row. In: S (scaled scores, recomputed), dP = dO V^T. Out in place (BF16): S -> P, dP -> dS. */
__global__ void k_attn_ds_rows(
    float* __restrict__ S, float* __restrict__ dP, const float* __restrict__ lse,
    const float* __restrict__ dout, const float* __restrict__ out, const uint8_t* __restrict__ valid_mask,
    int H_q, int L, int rows, float scale, const int32_t* __restrict__ qs, int bidir
) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    int t = r % L;
    int b = (r / L) / H_q;
    const uint8_t* vm = (valid_mask == nullptr) ? nullptr : valid_mask + (size_t)b * L;
    bool q_ok = (vm == nullptr) || vm[t];
    const int q0 = (qs != nullptr) ? qs[b] : -1;
    const bool is_q = (q0 >= 0 && t >= q0);

    float Dt = dout[(size_t)r * AG_HD + lane] * out[(size_t)r * AG_HD + lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) Dt += __shfl_xor_sync(0xffffffffu, Dt, off);
    float lse_t = lse[r];

    float* srow = S + (size_t)r * L;
    float* drow = dP + (size_t)r * L;
    uint16_t* prow = reinterpret_cast<uint16_t*>(srow);   // P  as BF16 in the row's own slot
    uint16_t* dsrow = reinterpret_cast<uint16_t*>(drow);  // dS as BF16 in the row's own slot
    for (int base = 0; base < L; base += 32) {  // uniform trip count: every lane reaches the __syncwarp
        const int j = base + lane;
        float p = 0.0f, ds = 0.0f;
        if (j < L && q_ok && (bidir || j <= t) && (vm == nullptr || vm[j]) && (!is_q || j < q0 || j == t)) {
            p = __expf(srow[j] - lse_t);
            ds = p * (drow[j] - Dt) * scale;
        }
        __syncwarp();  // BF16 element j overlaps FP32 element j/2, read in this or an earlier iteration
        if (j < L) {
            prow[j] = ag_f2bf(p);
            dsrow[j] = ag_f2bf(ds);
        }
        __syncwarp();
    }
}

static inline int ag_rows_blocks(int rows) { return (rows + 7) / 8; }  // 8 warps (256 threads) per block

int jepa_attn_gemm_fwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* out, float* lse, float* S,
    int B, int H_q, int H_kv, int L
) {
    if (L > 32 * AG_MAX_PER_LANE || (H_q % H_kv) != 0) return -1;
    const int G = H_q / H_kv;
    const int GL = G * L;
    const int batch = B * H_kv;
    const float scale = sqrtf((float)AG_HD);
    const long long sQ = (long long)GL * AG_HD, sK = (long long)L * AG_HD, sS = (long long)GL * L;
    const size_t nq = (size_t)batch * sQ, nk = (size_t)batch * sK;
    uint16_t* qb = ag_bf16_scratch(nq + 2 * nk + nq);
    uint16_t* kb = qb + nq;
    uint16_t* vb = kb + nk;
    jepa_cast_f32_to_bf16(stream, q, qb, (int)nq);
    jepa_cast_f32_to_bf16(stream, k, kb, (int)nk);
    jepa_cast_f32_to_bf16(stream, v, vb, (int)nk);
    cublasHandle_t h = (cublasHandle_t)cublas;
    cublasSetStream(h, (cudaStream_t)stream);
    int rc = ag_gemm_bf16_sb(h, 0, 1, GL, L, AG_HD, scale, qb, AG_HD, sQ, kb, AG_HD, sK, 0.0f, S, L, sS, batch);
    if (rc) return rc;
    const int rows = B * H_q * L;
    k_attn_softmax_rows<<<ag_rows_blocks(rows), 256, 0, (cudaStream_t)stream>>>(S, lse, valid_mask, H_q, L, rows, g_jepa_qs, g_jepa_bidir);
    const uint16_t* Pb = reinterpret_cast<const uint16_t*>(S);
    return ag_gemm_bf16_sb(h, 0, 0, GL, AG_HD, L, 1.0f, Pb, 2 * L, 2 * sS, vb, AG_HD, sK, 0.0f, out, AG_HD, sQ, batch);
}

int jepa_attn_gemm_bwd(
    jepa_cublas_t cublas, jepa_stream_t stream,
    const float* dout, const float* out, const float* lse,
    const float* q, const float* k, const float* v, const uint8_t* valid_mask,
    float* dq, float* dk, float* dv, float* S, float* dS,
    int B, int H_q, int H_kv, int L
) {
    if (L > 32 * AG_MAX_PER_LANE || (H_q % H_kv) != 0) return -1;
    const int G = H_q / H_kv;
    const int GL = G * L;
    const int batch = B * H_kv;
    const float scale = sqrtf((float)AG_HD);
    const long long sQ = (long long)GL * AG_HD, sK = (long long)L * AG_HD, sS = (long long)GL * L;
    const size_t nq = (size_t)batch * sQ, nk = (size_t)batch * sK;
    uint16_t* qb = ag_bf16_scratch(nq + 2 * nk + nq);
    uint16_t* kb = qb + nq;
    uint16_t* vb = kb + nk;
    uint16_t* dob = vb + nk;
    jepa_cast_f32_to_bf16(stream, q, qb, (int)nq);
    jepa_cast_f32_to_bf16(stream, k, kb, (int)nk);
    jepa_cast_f32_to_bf16(stream, v, vb, (int)nk);
    jepa_cast_f32_to_bf16(stream, dout, dob, (int)nq);
    cublasHandle_t h = (cublasHandle_t)cublas;
    cublasSetStream(h, (cudaStream_t)stream);
    int rc;
    if ((rc = ag_gemm_bf16_sb(h, 0, 1, GL, L, AG_HD, scale, qb, AG_HD, sQ, kb, AG_HD, sK, 0.0f, S, L, sS, batch))) return rc;
    if ((rc = ag_gemm_bf16_sb(h, 0, 1, GL, L, AG_HD, 1.0f, dob, AG_HD, sQ, vb, AG_HD, sK, 0.0f, dS, L, sS, batch))) return rc;
    const int rows = B * H_q * L;
    k_attn_ds_rows<<<ag_rows_blocks(rows), 256, 0, (cudaStream_t)stream>>>(S, dS, lse, dout, out, valid_mask, H_q, L, rows, scale, g_jepa_qs, g_jepa_bidir);
    const uint16_t* Pb = reinterpret_cast<const uint16_t*>(S);
    const uint16_t* dSb = reinterpret_cast<const uint16_t*>(dS);
    if ((rc = ag_gemm_bf16_sb(h, 0, 0, GL, AG_HD, L, 1.0f, dSb, 2 * L, 2 * sS, kb, AG_HD, sK, 0.0f, dq, AG_HD, sQ, batch))) return rc;
    if ((rc = ag_gemm_bf16_sb(h, 1, 0, L, AG_HD, GL, 1.0f, dSb, 2 * L, 2 * sS, qb, AG_HD, sQ, 0.0f, dk, AG_HD, sK, batch))) return rc;
    return ag_gemm_bf16_sb(h, 1, 0, L, AG_HD, GL, 1.0f, Pb, 2 * L, 2 * sS, dob, AG_HD, sQ, 0.0f, dv, AG_HD, sK, batch);
}
