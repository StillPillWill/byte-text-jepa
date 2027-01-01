// Kernels for the DESIGN.md target pipeline:
//   D8/D9  swept, prefix-inclusive targets (pair sampling at router chunk boundaries)
//   D10    document-separator masking (0xFF)
//   D14    1 - cos(LN(y_hat), LN(y)) regression loss, reported per horizon bucket
//   D5/D12 state-only decoder helpers (slot/byte upsampling, span targets, masked byte CE)
#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float sw_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static __device__ __forceinline__ float sw_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block-wide sum. `sh` must hold >= 32 floats. Every thread returns the total.
static __device__ float sw_block_sum(float v, float* sh) {
    v = sw_warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = (lane < nw) ? sh[lane] : 0.0f;
        t = sw_warp_sum(t);
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads(); // nobody may overwrite sh before every thread has read the result
    return r;
}

static __device__ __forceinline__ uint32_t sw_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static __device__ __forceinline__ float sw_rand01(uint32_t seed, uint32_t a, uint32_t b) {
    const uint32_t h = sw_hash(seed ^ sw_hash(a * 0x9E3779B9U ^ sw_hash(b + 0x85ebca6bU)));
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

// First index i in [0, n) with a[i] >= v (n if none). `a` is sorted ascending.
static __device__ __forceinline__ int sw_lower_bound(const int32_t* a, int n, int v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (a[m] < v) lo = m + 1; else hi = m;
    }
    return lo;
}

static __device__ __forceinline__ int sw_bucket(float n) {
    return (n < 256.0f) ? 0 : (n < 512.0f) ? 1 : (n < 1024.0f) ? 2 : 3;
}

/* ------------------------------------------------------------------------- *
 * D10: inclusive prefix count of separator bytes per row.
 * ------------------------------------------------------------------------- */
__global__ void k_sep_prefix_count(const uint8_t* bytes, int32_t* cnt, int L, uint8_t sep) {
    const int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    const uint8_t* x = bytes + (size_t)b * L;
    int32_t* o = cnt + (size_t)b * L;
    int c = 0;
    for (int i = 0; i < L; i++) {
        c += (x[i] == sep);
        o[i] = c;
    }
}

extern "C" JEPA_API void jepa_sep_prefix_count(jepa_stream_t stream, const uint8_t* bytes, int32_t* cnt, int B, int L, uint8_t sep) {
    k_sep_prefix_count<<<B, 32, 0, (cudaStream_t)stream>>>(bytes, cnt, L, sep);
}

/* ------------------------------------------------------------------------- *
 * D8/D9/D10 + P5: sample (context, target) pairs.
 * One thread per context slot (b, s). The context is a random ONLINE router chunk end e in [ctx_lo, ctx_hi].
 * Each of its T targets draws n log-uniformly in [n_min, min(n_max, L-1-e)] and takes the first EMA chunk
 * ending at or after e + n. Pairs whose target lies past a document separator are invalid.
 * Row indices address (B*K, D) state buffers.
 * ------------------------------------------------------------------------- */
__global__ void k_sweep_sample_pairs(
    const uint8_t* bytes, const int32_t* sepcnt,
    const int32_t* on_ends, const int32_t* on_counts,
    const int32_t* ema_ends, const int32_t* ema_counts,
    int B, int K, int L, int S, int T,
    int ctx_lo, int ctx_hi, int n_min, int n_max, int dec_span, uint8_t sep, uint32_t seed,
    int32_t* pair_ctx_row, int32_t* pair_tgt_row, int32_t* pair_copy_row, uint8_t* pair_copy_valid, float* pair_n, uint8_t* pair_valid,
    int32_t* ctx_row, int32_t* ctx_b, int32_t* ctx_end, int32_t* ctx_span, uint8_t* ctx_valid,
    float* valid_count
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= B * S) return;
    const int b = c / S;
    const int32_t* oe = on_ends + (size_t)b * K;
    const int32_t* ee = ema_ends + (size_t)b * K;
    const int on_n = on_counts[b];
    const int ema_n = ema_counts[b];
    const int32_t* sc = sepcnt + (size_t)b * L;

    int e = -1;
    int k_ctx = -1;
    {
        const int i0 = sw_lower_bound(oe, on_n, ctx_lo);
        const int i1 = sw_lower_bound(oe, on_n, ctx_hi + 1);
        if (i1 > i0) {
            int k = i0 + (int)(sw_rand01(seed, (uint32_t)c, 0x51u) * (float)(i1 - i0));
            if (k >= i1) k = i1 - 1;
            k_ctx = k;
            e = oe[k];
        }
    }
    const bool cvalid = (k_ctx >= 0) && (e < L - 1);

    // Decoder context: the span after e, stopped at the window end or right after a separator (the decoder learns
    // to end a document; it never decodes the next document's bytes from this one's state).
    int span = 0;
    if (cvalid) {
        const int lim = min(dec_span, L - 1 - e);
        span = lim;
        for (int j = 1; j <= lim; j++) {
            if (bytes[(size_t)b * L + e + j] == sep) { span = j; break; }
        }
    }
    // Decoder rows: only the first DEC_S contexts of each window (decoder cost stays fixed as S grows).
    const int DEC_S = S < 4 ? S : 4;
    const int si = c - b * S;
    if (si < DEC_S) {
        const int r = b * DEC_S + si;
        ctx_row[r] = cvalid ? (b * K + k_ctx) : 0;
        ctx_b[r] = b;
        ctx_end[r] = cvalid ? e : 0;
        ctx_span[r] = span;
        ctx_valid[r] = (cvalid && span > 0) ? 1 : 0;
    }

    // Copy baseline: the last EMA chunk ending at or before e (the EMA state "at t").
    const int kc = cvalid ? (sw_lower_bound(ee, ema_n, e + 1) - 1) : -1;

    int n_valid = 0;
    for (int j = 0; j < T; j++) {
        const int p = c * T + j;
        bool ok = cvalid;
        int kq = 0;
        float n_act = 0.0f;
        if (ok) {
            const int nmax_eff = min(n_max, L - 1 - e);
            if (nmax_eff < n_min) ok = false;
            if (ok) {
                const float u = sw_rand01(seed, (uint32_t)p, 0xA7u);
                const float n = (float)n_min * expf(u * logf((float)nmax_eff / (float)n_min));
                const int q_want = e + (int)ceilf(n);
                kq = sw_lower_bound(ee, ema_n, q_want);
                if (kq >= ema_n) ok = false;
                if (ok) {
                    const int q = ee[kq];
                    if (sc[q] - sc[e] > 0) ok = false; // D10: target lies in a later document
                    n_act = (float)(q - e);
                }
            }
        }
        pair_ctx_row[p] = cvalid ? (b * K + k_ctx) : 0;
        pair_tgt_row[p] = ok ? (b * K + kq) : 0;
        pair_copy_row[p] = (ok && kc >= 0) ? (b * K + kc) : -1;
        pair_copy_valid[p] = (ok && kc >= 0) ? 1 : 0;
        pair_n[p] = n_act;
        pair_valid[p] = ok ? 1 : 0;
        n_valid += ok ? 1 : 0;
    }
    if (n_valid > 0) atomicAdd(valid_count, (float)n_valid);
}

extern "C" JEPA_API void jepa_sweep_sample_pairs(
    jepa_stream_t stream,
    const uint8_t* bytes, const int32_t* sepcnt,
    const int32_t* on_ends, const int32_t* on_counts,
    const int32_t* ema_ends, const int32_t* ema_counts,
    int B, int K, int L, int S, int T,
    int ctx_lo, int ctx_hi, int n_min, int n_max, int dec_span, uint8_t sep, uint32_t seed,
    int32_t* pair_ctx_row, int32_t* pair_tgt_row, int32_t* pair_copy_row, uint8_t* pair_copy_valid, float* pair_n, uint8_t* pair_valid,
    int32_t* ctx_row, int32_t* ctx_b, int32_t* ctx_end, int32_t* ctx_span, uint8_t* ctx_valid,
    float* valid_count
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(valid_count, 0, sizeof(float), s);
    const int n = B * S;
    k_sweep_sample_pairs<<<(n + 63) / 64, 64, 0, s>>>(
        bytes, sepcnt, on_ends, on_counts, ema_ends, ema_counts, B, K, L, S, T,
        ctx_lo, ctx_hi, n_min, n_max, dec_span, sep, seed,
        pair_ctx_row, pair_tgt_row, pair_copy_row, pair_copy_valid, pair_n, pair_valid,
        ctx_row, ctx_b, ctx_end, ctx_span, ctx_valid, valid_count);
}

/* ------------------------------------------------------------------------- *
 * Row gather / scatter-add for (rows, D) buffers. Invalid or negative rows give zeros / are skipped.
 * ------------------------------------------------------------------------- */
__global__ void k_gather_rows(const float* src, const int32_t* idx, const uint8_t* valid, float* dst, int D) {
    const int p = blockIdx.x;
    const int r = idx[p];
    const bool ok = (r >= 0) && (valid == nullptr || valid[p] != 0);
    const float* sr = src + (size_t)(ok ? r : 0) * D;
    float* dr = dst + (size_t)p * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dr[d] = ok ? sr[d] : 0.0f;
}

extern "C" JEPA_API void jepa_gather_rows(jepa_stream_t stream, const float* src, const int32_t* idx, const uint8_t* valid, float* dst, int P, int D) {
    if (P <= 0) return;
    k_gather_rows<<<P, 256, 0, (cudaStream_t)stream>>>(src, idx, valid, dst, D);
}

__global__ void k_scatter_add_rows(const float* d_rows, const int32_t* idx, const uint8_t* valid, float* d_dst, int D, float scale) {
    const int p = blockIdx.x;
    const int r = idx[p];
    if (r < 0 || (valid != nullptr && valid[p] == 0)) return;
    const float* sr = d_rows + (size_t)p * D;
    float* dr = d_dst + (size_t)r * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(&dr[d], scale * sr[d]);
}

extern "C" JEPA_API void jepa_scatter_add_rows(jepa_stream_t stream, const float* d_rows, const int32_t* idx, const uint8_t* valid, float* d_dst, int P, int D, float scale) {
    if (P <= 0) return;
    k_scatter_add_rows<<<P, 256, 0, (cudaStream_t)stream>>>(d_rows, idx, valid, d_dst, D, scale);
}

/* ------------------------------------------------------------------------- *
 * D8: continuous horizon input. out = in + sinusoid(log n), no parameters (replaces the learned 4-row table).
 * ------------------------------------------------------------------------- */
__global__ void k_add_horizon_sin(const float* in, const float* n, float* out, int D, float amp) {
    const int p = blockIdx.x;
    const float x = logf(fmaxf(n[p], 1.0f));
    const int half = D / 2;
    const float lw0 = logf(0.5f);
    const float lw1 = logf(200.0f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int i = d >> 1;
        const float frac = (half > 1) ? (float)i / (float)(half - 1) : 0.0f;
        const float w = expf(lw0 + frac * (lw1 - lw0));
        const float f = (d & 1) ? cosf(w * x) : sinf(w * x);
        out[(size_t)p * D + d] = in[(size_t)p * D + d] + amp * f;
    }
}

extern "C" JEPA_API void jepa_add_horizon_sin(jepa_stream_t stream, const float* in, const float* n, float* out, int P, int D, float amp) {
    if (P <= 0) return;
    k_add_horizon_sin<<<P, 256, 0, (cudaStream_t)stream>>>(in, n, out, D, amp);
}

/* ------------------------------------------------------------------------- *
 * D14: loss = 1 - cos(pred - mean(pred), tgt - mean(tgt)) per valid row (parameter-free LN + cosine; the
 * LN's division by std cancels inside the cosine). Gradient is d(mean loss)/d(pred) * scale, where the
 * mean is over *valid_count (device scalar, so no host sync is needed).
 * stats (10 floats, accumulated): [0] loss sum, [1] count, [2..5] loss sum per n bucket, [6..9] count per bucket.
 * Buckets: n < 256, < 512, < 1024, >= 1024 bytes.
 * ------------------------------------------------------------------------- */
__global__ void k_ln_cos_loss(
    const float* pred, const float* tgt, const uint8_t* valid, const float* n,
    float* dpred, float* stats, const float* valid_count, float scale, int D
) {
    __shared__ float sh[32];
    const int p = blockIdx.x;
    const bool ok = valid[p] != 0;
    const float* x = pred + (size_t)p * D;
    const float* y = tgt + (size_t)p * D;
    if (!ok) {
        if (dpred != nullptr) for (int d = threadIdx.x; d < D; d += blockDim.x) dpred[(size_t)p * D + d] = 0.0f;
        return; // whole block returns together: no barrier is skipped by part of the block
    }
    float sx = 0.0f, sy = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { sx += x[d]; sy += y[d]; }
    const float mx = sw_block_sum(sx, sh) / (float)D;
    const float my = sw_block_sum(sy, sh) / (float)D;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float u = x[d] - mx;
        const float v = y[d] - my;
        uu += u * u; vv += v * v; uv += u * v;
    }
    uu = sw_block_sum(uu, sh);
    vv = sw_block_sum(vv, sh);
    uv = sw_block_sum(uv, sh);
    const float nu = sqrtf(uu) + 1e-6f;
    const float nv = sqrtf(vv) + 1e-6f;
    const float cs = uv / (nu * nv);
    const float loss = 1.0f - cs;
    if (threadIdx.x == 0) {
        const int bk = sw_bucket(n[p]);
        atomicAdd(&stats[0], loss);
        atomicAdd(&stats[1], 1.0f);
        atomicAdd(&stats[2 + bk], loss);
        atomicAdd(&stats[6 + bk], 1.0f);
    }
    if (dpred == nullptr) return;
    // Per-pair weight is fixed (1/P), not 1/valid_count: a micro-batch with 1 valid pair must not push as hard as one
    // with 500. The gradient now scales with the valid fraction; the logged mean loss still averages valid pairs.
    (void)valid_count;
    const float g = scale / (float)gridDim.x;  // one block per pair: gridDim.x == P
    // dloss/du = -(v/(|u||v|) - cs * u/|u|^2); then remove the mean (centering backward).
    float sdu = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float u = x[d] - mx;
        const float v = y[d] - my;
        sdu += -(v / (nu * nv) - cs * u / (nu * nu));
    }
    const float mdu = sw_block_sum(sdu, sh) / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float u = x[d] - mx;
        const float v = y[d] - my;
        const float du = -(v / (nu * nv) - cs * u / (nu * nu));
        dpred[(size_t)p * D + d] = g * (du - mdu);
    }
}

extern "C" JEPA_API void jepa_ln_cos_loss(
    jepa_stream_t stream, const float* pred, const float* tgt, const uint8_t* valid, const float* n,
    float* dpred, float* stats, const float* valid_count, float scale, int P, int D
) {
    if (P <= 0) return;
    k_ln_cos_loss<<<P, 256, 0, (cudaStream_t)stream>>>(pred, tgt, valid, n, dpred, stats, valid_count, scale, D);
}

/* ------------------------------------------------------------------------- *
 * Parameter-free layer norm over rows (decoder input normalization), with backward.
 * ------------------------------------------------------------------------- */
__global__ void k_ln_rows_fwd(const float* x, float* y, float* inv_std, int D) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * D;
    float s = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += xr[d];
    const float m = sw_block_sum(s, sh) / (float)D;
    float q = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float u = xr[d] - m; q += u * u; }
    const float var = sw_block_sum(q, sh) / (float)D;
    const float is = rsqrtf(var + 1e-5f);
    if (threadIdx.x == 0) inv_std[r] = is;
    for (int d = threadIdx.x; d < D; d += blockDim.x) y[(size_t)r * D + d] = (xr[d] - m) * is;
}

extern "C" JEPA_API void jepa_ln_rows_fwd(jepa_stream_t stream, const float* x, float* y, float* inv_std, int R, int D) {
    if (R <= 0) return;
    k_ln_rows_fwd<<<R, 256, 0, (cudaStream_t)stream>>>(x, y, inv_std, D);
}

// dx = inv_std * (dy - mean(dy) - y * mean(dy * y)), with y the normalized output.
__global__ void k_ln_rows_bwd(const float* y, const float* dy, const float* inv_std, float* dx, int D) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* yr = y + (size_t)r * D;
    const float* gr = dy + (size_t)r * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { s1 += gr[d]; s2 += gr[d] * yr[d]; }
    const float m1 = sw_block_sum(s1, sh) / (float)D;
    const float m2 = sw_block_sum(s2, sh) / (float)D;
    const float is = inv_std[r];
    for (int d = threadIdx.x; d < D; d += blockDim.x) dx[(size_t)r * D + d] = is * (gr[d] - m1 - yr[d] * m2);
}

extern "C" JEPA_API void jepa_ln_rows_bwd(jepa_stream_t stream, const float* y, const float* dy, const float* inv_std, float* dx, int R, int D) {
    if (R <= 0) return;
    k_ln_rows_bwd<<<R, 256, 0, (cudaStream_t)stream>>>(y, dy, inv_std, dx, D);
}

/* ------------------------------------------------------------------------- *
 * Decoder upsampling: out[i, :] = in[i / rep, :] + pos[i % rep, :]  (N_out = N_in * rep rows).
 * ------------------------------------------------------------------------- */
__global__ void k_repeat_add_pos_fwd(const float* in, const float* pos, float* out, int n_out, int rep, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_out * D;
    if (i >= total) return;
    const int row = (int)(i / D);
    const int d = (int)(i % D);
    out[i] = in[(size_t)(row / rep) * D + d] + pos[(size_t)(row % rep) * D + d];
}

extern "C" JEPA_API void jepa_repeat_add_pos_fwd(jepa_stream_t stream, const float* in, const float* pos, float* out, int n_in, int rep, int D) {
    const size_t total = (size_t)n_in * rep * D;
    if (total == 0) return;
    k_repeat_add_pos_fwd<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, pos, out, n_in * rep, rep, D);
}

__global__ void k_repeat_add_pos_bwd_in(const float* dout, float* din, int n_in, int rep, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_in * D) return;
    const int k = (int)(i / D);
    const int d = (int)(i % D);
    float acc = 0.0f;
    for (int j = 0; j < rep; j++) acc += dout[((size_t)k * rep + j) * D + d];
    din[i] = acc;
}

__global__ void k_repeat_add_pos_bwd_pos(const float* dout, float* dpos, int n_in, int rep, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rep * D) return;
    const int j = (int)(i / D);
    const int d = (int)(i % D);
    float acc = 0.0f;
    for (int k = 0; k < n_in; k++) acc += dout[((size_t)k * rep + j) * D + d];
    dpos[i] += acc;
}

extern "C" JEPA_API void jepa_repeat_add_pos_bwd(jepa_stream_t stream, const float* dout, float* din, float* dpos, int n_in, int rep, int D) {
    cudaStream_t s = (cudaStream_t)stream;
    if (din != nullptr) {
        const size_t t = (size_t)n_in * D;
        k_repeat_add_pos_bwd_in<<<(unsigned)((t + 255) / 256), 256, 0, s>>>(dout, din, n_in, rep, D);
    }
    if (dpos != nullptr) {
        const size_t t = (size_t)rep * D;
        k_repeat_add_pos_bwd_pos<<<(unsigned)((t + 255) / 256), 256, 0, s>>>(dout, dpos, n_in, rep, D);
    }
}

/* ------------------------------------------------------------------------- *
 * D5: decoder targets. Row r decodes the bytes after ctx_end[r] in row ctx_b[r]:
 *   tgt[r, j] = bytes[b, e + 1 + j],  mask[r, j] = ctx_valid[r] && j < ctx_span[r].
 * ------------------------------------------------------------------------- */
__global__ void k_gather_span_bytes(
    const uint8_t* bytes, const int32_t* ctx_b, const int32_t* ctx_end, const int32_t* ctx_span, const uint8_t* ctx_valid,
    uint8_t* tgt, uint8_t* mask, int L, int span
) {
    const int r = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= span) return;
    const bool ok = ctx_valid[r] != 0 && j < ctx_span[r];
    const int pos = ctx_end[r] + 1 + j;
    const bool inb = ok && pos < L;
    tgt[(size_t)r * span + j] = inb ? bytes[(size_t)ctx_b[r] * L + pos] : 0;
    mask[(size_t)r * span + j] = inb ? 1 : 0;
}

extern "C" JEPA_API void jepa_gather_span_bytes(
    jepa_stream_t stream, const uint8_t* bytes, const int32_t* ctx_b, const int32_t* ctx_end, const int32_t* ctx_span,
    const uint8_t* ctx_valid, uint8_t* tgt, uint8_t* mask, int R, int L, int span
) {
    if (R <= 0) return;
    k_gather_span_bytes<<<R, (span + 31) / 32 * 32, 0, (cudaStream_t)stream>>>(bytes, ctx_b, ctx_end, ctx_span, ctx_valid, tgt, mask, L, span);
}

/* ------------------------------------------------------------------------- *
 * Masked 256-way byte cross-entropy. One warp per row. dlogits = scale * (softmax - onehot) / n_masked.
 * stats (2 floats, accumulated): [0] sum of nats over masked rows, [1] number of masked rows.
 * ------------------------------------------------------------------------- */
__global__ void k_mask_count(const uint8_t* mask, int N, float* cnt) {
    __shared__ float sh[32];
    float c = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) c += mask[i] ? 1.0f : 0.0f;
    c = sw_block_sum(c, sh);
    if (threadIdx.x == 0) cnt[0] = c;
}

__global__ void k_masked_byte_ce(
    const float* logits, const uint8_t* tgt, const uint8_t* mask, float* dlogits,
    float* stats, const float* n_masked, float scale, int N
) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const float* lr = logits + (size_t)warp * 256;
    const bool ok = mask[warp] != 0;
    if (!ok) {
        if (dlogits != nullptr) for (int i = lane; i < 256; i += 32) dlogits[(size_t)warp * 256 + i] = 0.0f;
        return;
    }
    float v[8];
    float mx = -1e30f;
#pragma unroll
    for (int t = 0; t < 8; t++) { v[t] = lr[lane + 32 * t]; mx = fmaxf(mx, v[t]); }
    mx = sw_warp_max(mx);
    float se = 0.0f;
#pragma unroll
    for (int t = 0; t < 8; t++) { v[t] = expf(v[t] - mx); se += v[t]; }
    se = sw_warp_sum(se);
    const int y = tgt[warp];
    const float lse = mx + logf(se);
    if (lane == 0) {
        atomicAdd(&stats[0], lse - lr[y]);
        atomicAdd(&stats[1], 1.0f);
    }
    if (dlogits == nullptr) return;
    const float g = scale / fmaxf(n_masked[0], 1.0f);
    const float inv = 1.0f / se;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        const int i = lane + 32 * t;
        dlogits[(size_t)warp * 256 + i] = g * (v[t] * inv - (i == y ? 1.0f : 0.0f));
    }
}

extern "C" JEPA_API void jepa_masked_byte_ce(
    jepa_stream_t stream, const float* logits, const uint8_t* tgt, const uint8_t* mask, float* dlogits,
    float* stats, float* n_masked_scratch, float scale, int N
) {
    if (N <= 0) return;
    cudaStream_t s = (cudaStream_t)stream;
    k_mask_count<<<1, 256, 0, s>>>(mask, N, n_masked_scratch);
    const int threads = 256;
    const int blocks = (int)(((size_t)N * 32 + threads - 1) / threads);
    k_masked_byte_ce<<<blocks, threads, 0, s>>>(logits, tgt, mask, dlogits, stats, n_masked_scratch, scale, N);
}

/* =========================================================================
 * D13 (revised): VICReg variance + covariance on the online states s(t).
 * Rows with mask == 0 (padding chunk slots) are excluded from every statistic and get no gradient.
 *   var = (1/D) sum_d relu(1 - std_d),   std_d = sqrt(var_d + 1e-4) over valid rows
 *   cov = (1/D) sum_{i != j} C_ij^2,       C = hc^T hc / (n - 1)
 * acc[0] += var, acc[1] += cov (caller zeroes acc per step); acc[2..3] = n, 1/(n-1) (scratch).
 * dh += var_w * dvar/dh + cov_w * (4 / D) * hc C_off / (n - 1)   (exact: C is symmetric)
 * scratch: N*D + D*D + D floats.
 * ========================================================================= */
static __device__ __forceinline__ float vr_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = sw_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float t = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) t = sw_warp_sum(t);
    if (threadIdx.x == 0) smem[0] = t;
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

__global__ void k_vr_count(const uint8_t* __restrict__ mask, int N, float* __restrict__ acc) {
    __shared__ float smem[32];
    float c = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) c += mask[i] ? 1.0f : 0.0f;
    c = vr_block_sum(c, smem);
    if (threadIdx.x == 0) {
        acc[2] = c;
        acc[3] = c > 1.5f ? 1.0f / (c - 1.0f) : 0.0f;
    }
}

__global__ void k_vr_center(const float* __restrict__ h, const uint8_t* __restrict__ mask, float* __restrict__ hc,
                            float* __restrict__ coeff, float* __restrict__ acc, int N, int D) {
    __shared__ float smem[32];
    int d = blockIdx.x;
    float n = acc[2];
    bool ok = n >= 8.0f;
    float sum = 0.0f;
    for (int r = threadIdx.x; r < N; r += blockDim.x) if (mask[r]) sum += h[(size_t)r * D + d];
    float m = vr_block_sum(sum, smem) / fmaxf(n, 1.0f);
    float sq = 0.0f;
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
        float c = (ok && mask[r]) ? h[(size_t)r * D + d] - m : 0.0f;
        hc[(size_t)r * D + d] = c;
        sq += c * c;
    }
    sq = vr_block_sum(sq, smem);
    if (threadIdx.x == 0) {
        float std_d = sqrtf(sq / fmaxf(n, 1.0f) + 1e-4f);
        if (ok && std_d < 1.0f) {
            atomicAdd(&acc[0], (1.0f - std_d) / (float)D);
            coeff[d] = -1.0f / ((float)D * n * std_d);
        } else {
            coeff[d] = 0.0f;
        }
    }
}

__global__ void k_vr_cov(float* __restrict__ cov, float* __restrict__ acc, int D) {
    __shared__ float smem[32];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float inv = acc[3];
    bool ok = acc[2] >= 8.0f;
    float v2 = 0.0f;
    if (idx < D * D) {
        int r = idx / D, c = idx % D;
        float v = (r == c || !ok) ? 0.0f : cov[idx] * inv;
        v2 = v * v;
        cov[idx] = v * inv;  // C_off / (n - 1), ready for the gradient GEMM
    }
    v2 = vr_block_sum(v2, smem);
    if (threadIdx.x == 0 && v2 != 0.0f) atomicAdd(&acc[1], v2 / (float)D);
}

__global__ void k_vr_add_var_grad(const float* __restrict__ hc, const float* __restrict__ coeff, float* __restrict__ dh,
                                  int N, int D, float var_w) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * D) return;
    dh[idx] += var_w * coeff[idx % D] * hc[idx];
}

void jepa_vicreg_masked(jepa_cublas_t cublas, jepa_stream_t stream, const float* h, const uint8_t* mask, float* dh,
                        float* acc, float* scratch, int N, int D, float var_w, float cov_w) {
    cudaStream_t s = (cudaStream_t)stream;
    float* hc = scratch;
    float* cov = hc + (size_t)N * D;
    float* coeff = cov + (size_t)D * D;
    k_vr_count<<<1, 1024, 0, s>>>(mask, N, acc);
    k_vr_center<<<D, 256, 0, s>>>(h, mask, hc, coeff, acc, N, D);
    jepa_gemm_f32(cublas, stream, 1, 0, D, D, N, 1.0f, hc, hc, 0.0f, cov);  // raw hc^T hc
    k_vr_cov<<<(D * D + 255) / 256, 256, 0, s>>>(cov, acc, D);
    if (dh == nullptr) return;
    if (cov_w != 0.0f) jepa_gemm_f32(cublas, stream, 0, 0, N, D, D, 4.0f * cov_w / (float)D, hc, cov, 1.0f, dh);
    if (var_w != 0.0f) {
        size_t nd = (size_t)N * D;
        k_vr_add_var_grad<<<(unsigned)((nd + 255) / 256), 256, 0, s>>>(hc, coeff, dh, N, D, var_w);
    }
}

