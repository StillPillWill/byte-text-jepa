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
    return (n < 128.0f) ? 0 : (n < 256.0f) ? 1 : (n < 512.0f) ? 2 : 3;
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
    int B, int K, int L, int S, int T, int k_lim,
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
    // k_ctx <= k_lim: the D16 predictor row (Lp slots) must hold the context and its T query tokens after it.
    const bool cvalid = (k_ctx >= 0) && (k_ctx <= k_lim) && (e < L - 1);

    // Decoder context (v18): 50% exact next-chunk span (matches val/bpb & P4 first-chunk emission, fixing the
    // 81% train/val span mismatch!) + 50% full dec_span (32B, preserves multi-chunk parallel generation).
    // Always stopped at the window end or right after a 0xFF doc separator (zero cross-doc leak).
    const int DEC_S = S < 8 ? S : 8;
    const int si = c - b * S;
    int span = 0;
    if (cvalid) {
        int lim = min(dec_span, L - 1 - e);
        if ((si & 1) == 0 && (k_ctx + 1) < on_n) {
            const int ch_span = oe[k_ctx + 1] - e;
            if (ch_span > 0 && ch_span < lim) lim = ch_span;
        }
        span = lim;
        for (int j = 1; j <= lim; j++) {
            if (bytes[(size_t)b * L + e + j] == sep) { span = j; break; }
        }
    }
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
    int B, int K, int L, int S, int T, int k_lim,
    int ctx_lo, int ctx_hi, int n_min, int n_max, int dec_span, uint8_t sep, uint32_t seed,
    int32_t* pair_ctx_row, int32_t* pair_tgt_row, int32_t* pair_copy_row, uint8_t* pair_copy_valid, float* pair_n, uint8_t* pair_valid,
    int32_t* ctx_row, int32_t* ctx_b, int32_t* ctx_end, int32_t* ctx_span, uint8_t* ctx_valid,
    float* valid_count
) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(valid_count, 0, sizeof(float), s);
    const int n = B * S;
    k_sweep_sample_pairs<<<(n + 63) / 64, 64, 0, s>>>(
        bytes, sepcnt, on_ends, on_counts, ema_ends, ema_counts, B, K, L, S, T, k_lim,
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

/* T3 reconstruction anchor: the `span` bytes that end at ctx_end (the bytes s(t) has just read), in reading order.
 * Writes an end/span pair that jepa_gather_span_bytes turns into bytes ctx_end - span + 1 .. ctx_end. */
__global__ void k_recon_span(const int32_t* ctx_end, const uint8_t* ctx_valid, int32_t* end_out, int32_t* span_out, int R, int span) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const int e = ctx_end[r];
    const int sp = (ctx_valid[r] != 0) ? min(span, e + 1) : 0;
    end_out[r] = e - sp;
    span_out[r] = sp;
}

extern "C" JEPA_API void jepa_recon_span(jepa_stream_t stream, const int32_t* ctx_end, const uint8_t* ctx_valid, int32_t* end_out, int32_t* span_out, int R, int span) {
    if (R <= 0) return;
    k_recon_span<<<(R + 127) / 128, 128, 0, (cudaStream_t)stream>>>(ctx_end, ctx_valid, end_out, span_out, R, span);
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

// D13 variance floor on gain-free, unit-RMS document states x_hat. Applied strictly across DIFFERENT documents
// (1 sampled chunk per document + FIFO queue of Q >= 1024 past documents). Floor 0.6 keeps every dimension alive
// (>= 36% of average energy across 1024 docs -> zero collapse) while allowing strong semantic dimensions to grow
// above std 1.0 instead of forcing flat spherical isotropy (which 1.0 mathematically demanded on unit-RMS rows).
#define VR_STD_FLOOR 0.6f

/* Sample 1 valid chunk row per document b (preferring chunks ending >= ctx_lo so the state carries document context). */
__global__ void k_sample_doc_rows(
    const int32_t* __restrict__ ends, const int32_t* __restrict__ counts,
    int B, int K, int ctx_lo, uint32_t seed,
    int32_t* __restrict__ doc_rows, uint8_t* __restrict__ doc_valid
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int cnt = counts[b];
    if (cnt <= 0) {
        doc_rows[b] = 0;
        doc_valid[b] = 0;
        return;
    }
    const int32_t* eb = ends + (size_t)b * K;
    const int i0 = sw_lower_bound(eb, cnt, ctx_lo);
    int k;
    if (i0 < cnt) {
        k = i0 + (int)(sw_rand01(seed, (uint32_t)b, 0xD0Cu) * (float)(cnt - i0));
        if (k >= cnt) k = cnt - 1;
    } else {
        k = cnt - 1;
    }
    doc_rows[b] = b * K + k;
    doc_valid[b] = 1;
}

extern "C" JEPA_API void jepa_sample_doc_rows(
    jepa_stream_t stream, const int32_t* ends, const int32_t* counts,
    int B, int K, int ctx_lo, uint32_t seed, int32_t* doc_rows, uint8_t* doc_valid
) {
    if (B <= 0) return;
    k_sample_doc_rows<<<(B + 63) / 64, 64, 0, (cudaStream_t)stream>>>(ends, counts, B, K, ctx_lo, seed, doc_rows, doc_valid);
}

/* dst[i] += alpha * src[i] (used for data2vec-style top-K LayerNormed EMA target accumulation). */
__global__ void k_axpy_f32(float* __restrict__ dst, const float* __restrict__ src, float alpha, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}

extern "C" JEPA_API void jepa_axpy_f32(jepa_stream_t stream, float* dst, const float* src, float alpha, int n) {
    if (n <= 0) return;
    k_axpy_f32<<<(unsigned)(((size_t)n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(dst, src, alpha, (size_t)n);
}

/* Dense per-chunk predictive grounding targets (v18 pure-future next4 LLM-JEPA anchor):
 * For every valid chunk k ending at e, gather 4 FUTURE byte targets [e+1 .. e+4] (strictly before any 0xFF doc sep).
 * Zero past/current bytes -> never forces s(k) / y(k) into a local character hash, AND 2x sharper SNR than next8
 * (stops wasting 50% of the capped aux gradient budget on noisy unigram positions e+5..e+8!).
 * Output shapes: tgt (B*K*4), mask (B*K*4). */
__global__ void k_gather_chunk_lm_bytes(
    const uint8_t* __restrict__ bytes, const int32_t* __restrict__ sepcnt,
    const int32_t* __restrict__ ends, const uint8_t* __restrict__ valid,
    uint8_t* __restrict__ tgt, uint8_t* __restrict__ mask,
    int K, int L, uint8_t sep
) {
    const int row = blockIdx.x;
    const int m = threadIdx.x;
    if (m >= 4) return;
    const size_t out_idx = (size_t)row * 4 + m;
    if (!valid[row]) {
        tgt[out_idx] = 0;
        mask[out_idx] = 0;
        return;
    }
    const int b = row / K;
    const int e = ends[row];
    if (e < 0 || e >= L) {
        tgt[out_idx] = 0;
        mask[out_idx] = 0;
        return;
    }
    const uint8_t* bx = bytes + (size_t)b * L;
    const int32_t* sc = sepcnt + (size_t)b * L;
    const int sep_e = sc[e];
    const int pos = e + 1 + m;
    const bool ok = (pos >= 0 && pos < L && bx[e] != sep && sc[pos - 1] == sep_e);
    tgt[out_idx] = ok ? bx[pos] : 0;
    mask[out_idx] = ok ? 1 : 0;
}

extern "C" JEPA_API void jepa_gather_chunk_lm_bytes(
    jepa_stream_t stream, const uint8_t* bytes, const int32_t* sepcnt,
    const int32_t* ends, const uint8_t* valid, uint8_t* tgt, uint8_t* mask,
    int B, int K, int L, uint8_t sep
) {
    if (B <= 0 || K <= 0) return;
    k_gather_chunk_lm_bytes<<<B * K, 32, 0, (cudaStream_t)stream>>>(bytes, sepcnt, ends, valid, tgt, mask, K, L, sep);
}

/* Row-wise bias add & backward sum over rows: out[r, c] += bias[c], dbias[c] += sum_r dout[r, c]. */
__global__ void k_add_bias_fwd(float* __restrict__ out, const float* __restrict__ bias, int R, int C) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)R * C) out[i] += bias[i % C];
}

__global__ void k_add_bias_bwd(const float* __restrict__ dout, float* __restrict__ dbias, int R, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += dout[(size_t)r * C + c];
    dbias[c] += s;
}

extern "C" JEPA_API void jepa_add_bias_fwd(jepa_stream_t stream, float* out, const float* bias, int R, int C) {
    const size_t n = (size_t)R * C;
    if (n == 0) return;
    k_add_bias_fwd<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(out, bias, R, C);
}

extern "C" JEPA_API void jepa_add_bias_bwd(jepa_stream_t stream, const float* dout, float* dbias, int R, int C) {
    if (R <= 0 || C <= 0) return;
    k_add_bias_bwd<<<(C + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dout, dbias, R, C);
}

/* Span-pooled targets (v18.1: Horizon-Proportional Multi-Scale Pooling).
 * Near horizons (n <= 32B) pool W = tgt_pool (4 chunks ~24B, phrase-scale).
 * Far horizons (n = 64..256+B) smoothly widen W_eff = clamp(round(n / 8), W, 32) chunks so distant targets
 * average out unpredictable word-order phase jitter while preserving sentence/paragraph semantics!
 * dir = +1: chunks k .. k+W_eff-1 (targets, strictly >= t+n); dir = -1: chunks k-W_eff+1 .. k (copy baseline, <= t).
 * Chunks that are invalid or in another document (separator count differs) are skipped. */
__global__ void k_pool_gather(const float* __restrict__ src, const int32_t* __restrict__ row, const uint8_t* __restrict__ valid,
                              const uint8_t* __restrict__ ch_valid, const int32_t* __restrict__ ends,
                              const int32_t* __restrict__ sepcnt, const float* __restrict__ pair_n,
                              float* __restrict__ dst, int K, int L, int D, int W, int dir) {
    const int p = blockIdx.x;
    float* o = dst + (size_t)p * D;
    if (!valid[p]) { for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = 0.0f; return; }
    const int r = row[p], b = r / K, k = r % K;
    auto docof = [&](int rr) { int e = ends[rr]; e = e < 0 ? 0 : (e >= L ? L - 1 : e); return sepcnt[(size_t)b * L + e]; };
    const int d0 = docof(r);
    int W_eff = W;
    if (pair_n != nullptr) {
        int wn = (int)lrintf(pair_n[p] * 0.125f);
        if (wn > W_eff) W_eff = wn;
        if (W_eff > 32) W_eff = 32;
    }
    int cnt = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = 0.0f;
    for (int j = 0; j < W_eff; ++j) {
        const int kk = k + dir * j;
        if (kk < 0 || kk >= K) break;
        const int rr = b * K + kk;
        if (j > 0 && (!ch_valid[rr] || docof(rr) != d0)) break;
        ++cnt;
        for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] += src[(size_t)rr * D + d];
    }
    const float inv = 1.0f / (float)(cnt > 0 ? cnt : 1);
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] *= inv;
}

extern "C" JEPA_API void jepa_pool_gather(jepa_stream_t stream, const float* src, const int32_t* row, const uint8_t* valid,
                                          const uint8_t* ch_valid, const int32_t* ends, const int32_t* sepcnt, const float* pair_n,
                                          float* dst, int P, int K, int L, int D, int W, int dir) {
    if (P <= 0) return;
    k_pool_gather<<<P, 256, 0, (cudaStream_t)stream>>>(src, row, valid, ch_valid, ends, sepcnt, pair_n, dst, K, L, D, W < 1 ? 1 : W, dir);
}

/* Batch centring for the JEPA loss (BYOL/SimSiam-style batch statistics). out[p] = x[p] - mean over valid rows of x,
 * for valid rows; invalid rows are copied. Applied to predictions and targets before 1 - cos(LN(.), LN(.)), a component
 * every pair shares (one shared vector, the collapse seen at floor 0.2) scores nothing: only what differs between pairs
 * can lower the loss. Backward is the same op on the gradient (d/dx of x - mean = I - 1/N over valid rows). In-place ok.
 * scratch: D + 1 floats (column sums, valid count). */
__global__ void k_bc_colsum(const float* __restrict__ x, const uint8_t* __restrict__ valid, float* __restrict__ sums,
                            int P, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f, cnt = 0.0f;
    for (int p = blockIdx.y; p < P; p += gridDim.y) {
        if (!valid[p]) continue;
        cnt += 1.0f;
        if (d < D) acc += x[(size_t)p * D + d];
    }
    if (d < D) atomicAdd(&sums[d], acc);
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&sums[D], cnt);
}

__global__ void k_bc_sub(const float* x, const uint8_t* __restrict__ valid, const float* __restrict__ sums, float* out,
                         int P, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)P * D) return;
    const int p = (int)(i / D), d = (int)(i % D);
    const float c = fmaxf(sums[D], 1.0f);
    out[i] = valid[p] ? x[i] - sums[d] / c : x[i];
}

extern "C" JEPA_API void jepa_batch_center(jepa_stream_t stream, const float* x, const uint8_t* valid, float* out,
                                           float* scratch, int P, int D) {
    if (P <= 0) return;
    cudaStream_t st = (cudaStream_t)stream;
    cudaMemsetAsync(scratch, 0, (size_t)(D + 1) * sizeof(float), st);
    dim3 g((D + 255) / 256, 64);
    k_bc_colsum<<<g, 256, 0, st>>>(x, valid, scratch, P, D);
    const size_t n = (size_t)P * D;
    k_bc_sub<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, valid, scratch, out, P, D);
}

/* Shared-vector guard (replaces the isotropy demand of the 1.0 variance floor).
 * For each chunk position k, m_k = mean over the valid documents b of x_hat[b, k, :]. A component every document shares
 * at position k (one shared vector = the collapse seen at floor 0.2, or a position-only "clock") shows up in m_k;
 * document-specific content averages out (random unit-RMS rows give |m_k|^2 / D ~ 1 / n_k ~ 0.03 for 32 documents).
 *   penalty = (1 / K_active) * sum_k relu(|m_k|^2 / D - tau - 1 / n_k)   (1 / n_k = noise floor of the mean)
 *   d penalty / d x[b,k,:] = (1 / K_active) * 2 m_k / (D n_k)   when the hinge is active
 * acc (accumulated): [0] penalty sum, [1] sum of |m_k|^2 / D over active k, [2] active k count.
 * Positions with fewer than 8 valid documents are skipped (m_k too noisy). K_active is estimated as K (the cap) so no
 * host sync is needed; the penalty is then a slight underestimate when the last positions are empty. */
__global__ void k_posmean_penalty(const float* __restrict__ x, const uint8_t* __restrict__ valid, float* __restrict__ dx,
                                  float* __restrict__ acc, int B, int K, int D, float w, float tau) {
    __shared__ float smem[32];
    __shared__ float s_coef;
    const int k = blockIdx.x;
    int n = 0;
    for (int b = 0; b < B; ++b) n += valid[(size_t)b * K + k] ? 1 : 0;
    if (n < 8) return;  // whole block returns together
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int b = 0; b < B; ++b) if (valid[(size_t)b * K + k]) s += x[((size_t)b * K + k) * D + d];
        const float m = s / (float)n;
        sq += m * m;
    }
    const float msq = vr_block_sum(sq, smem) / (float)D;
    if (threadIdx.x == 0) {
        atomicAdd(&acc[1], msq);
        atomicAdd(&acc[2], 1.0f);
        // Threshold above the noise floor: n independent unit-RMS rows give E|m|^2/D = 1/n with no shared vector.
        const float thr = tau + 1.0f / (float)n;
        const bool on = msq > thr;
        if (on) atomicAdd(&acc[0], (msq - thr) / (float)K);
        s_coef = (on && dx != nullptr) ? w * 2.0f / ((float)K * (float)D * (float)n) : 0.0f;
    }
    __syncthreads();
    const float coef = s_coef;
    if (coef == 0.0f) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int b = 0; b < B; ++b) if (valid[(size_t)b * K + k]) s += x[((size_t)b * K + k) * D + d];
        const float g = coef * (s / (float)n);
        for (int b = 0; b < B; ++b) if (valid[(size_t)b * K + k]) dx[((size_t)b * K + k) * D + d] += g;
    }
}

extern "C" JEPA_API void jepa_posmean_penalty(jepa_stream_t stream, const float* x, const uint8_t* valid, float* dx,
                                              float* acc, int B, int K, int D, float w, float tau) {
    if (B <= 0 || K <= 0) return;
    k_posmean_penalty<<<K, 256, 0, (cudaStream_t)stream>>>(x, valid, dx, acc, B, K, D, w, tau);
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
        if (ok && std_d < VR_STD_FLOOR) {
            atomicAdd(&acc[0], (VR_STD_FLOOR - std_d) / (float)D);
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

/* ------------------------------------------------------------------------- *
 * D16 predictor input. Row r (one block per (r, slot j)): slots j <= k copy x_enc row (b, j) with its valid flag,
 * slot k+1 is the query q(n_r) = q_emb + amp * sinusoid(log n_r) (same features as k_add_horizon_sin), later slots
 * are zero and invalid. ctx_row[r] = b*K + k. q_row[r] = r*K + k + 1 (the y_hat row of the predictor output).
 * ------------------------------------------------------------------------- */
static __device__ __forceinline__ float horizon_feat(float n, int d, int D) {
    const float x = logf(fmaxf(n, 1.0f));
    const int half = D / 2;
    const int i = d >> 1;
    const float frac = (half > 1) ? (float)i / (float)(half - 1) : 0.0f;
    const float w = expf(logf(0.5f) + frac * (logf(200.0f) - logf(0.5f)));
    return (d & 1) ? cosf(w * x) : sinf(w * x);
}

static __device__ __forceinline__ float time_feat(float tau, int d, int D) {
    const int half = D / 2;
    const int i = d >> 1;
    const float frac = (half > 1) ? (float)i / (float)(half - 1) : 0.0f;
    const float w = expf(logf(1.0f) + frac * (logf(1000.0f) - logf(1.0f)));
    return (d & 1) ? cosf(w * tau) : sinf(w * tau);
}

/* D16 + Flow Matching predictor input. Row r (one per context; pairs p = r*T + m share it) has Lp slots:
 *   slots 0..k      the world states x_enc[b, 0..k] of the context's window (k = ctx_row[r*T] % K)
 *   slots k+1..k+T  query tokens q(n_p) = (z_tau ? z_tau[p] + amp*time_feat(tau[p]) : 0) + q_emb + amp*horizon_feat(n_p)
 *   the rest        zeros, invalid.
 * qs[r] = k+1 marks the query slots for the branching kernels (each query sees the prefix and itself only);
 * -1 when the row has no valid pair. q_row[p] = r*Lp + k+1+m: the row of h_out holding pair p's prediction. */
__global__ void k_pred_build(const float* x_enc, const uint8_t* src_valid, const int32_t* ctx_row, const uint8_t* pair_valid,
                             const float* n, const float* q_emb, float amp, const float* z_tau, const float* tau,
                             float* out, uint8_t* out_valid, int32_t* q_row, uint8_t* q_valid, int32_t* qs, int K, int Lp, int T, int D) {
    const int r = blockIdx.y, j = blockIdx.x;
    bool rv = false;
    for (int m = 0; m < T; ++m) rv |= (pair_valid[r * T + m] != 0);
    const int cr = ctx_row[r * T];
    const int b = rv ? cr / K : 0;
    const int k = rv ? cr % K : -2;
    rv = rv && (k + T < Lp);
    float* o = out + ((size_t)r * Lp + j) * D;
    const int m = j - (k + 1);
    if (rv && j <= k) {
        const float* src = x_enc + ((size_t)b * K + j) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = src[d];
        if (threadIdx.x == 0) out_valid[(size_t)r * Lp + j] = src_valid[(size_t)b * K + j];
    } else if (rv && m >= 0 && m < T && pair_valid[r * T + m]) {
        const int p = r * T + m;
        const float nr = n[p];
        const float* zt = (z_tau != nullptr) ? (z_tau + (size_t)p * D) : nullptr;
        const float tp = (tau != nullptr) ? tau[p] : 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            // Blank horizon query into 4L All-QSA predictor (no s_k identity-copy shortcut!).
            float v = q_emb[d] + amp * horizon_feat(nr, d, D);
            if (zt != nullptr) v += zt[d] + amp * time_feat(tp, d, D);
            o[d] = v;
        }
        if (threadIdx.x == 0) out_valid[(size_t)r * Lp + j] = 1;
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = 0.0f;
        if (threadIdx.x == 0) out_valid[(size_t)r * Lp + j] = 0;
    }
    if (j < T && threadIdx.x == 0) {
        const bool ok = rv && pair_valid[r * T + j];
        q_row[r * T + j] = ok ? r * Lp + k + 1 + j : 0;
        q_valid[r * T + j] = ok ? 1 : 0;
    }
    if (j == 0 && threadIdx.x == 0 && qs != nullptr) qs[r] = rv ? k + 1 : -1;
}

extern "C" JEPA_API void jepa_pred_build(jepa_stream_t stream, const float* x_enc, const uint8_t* src_valid, const int32_t* ctx_row,
                                         const uint8_t* pair_valid, const float* n, const float* q_emb, float amp,
                                         const float* z_tau, const float* tau, float* out,
                                         uint8_t* out_valid, int32_t* q_row, uint8_t* q_valid, int32_t* qs, int R, int K, int Lp, int T, int D) {
    if (R <= 0) return;
    k_pred_build<<<dim3((unsigned)Lp, (unsigned)R), 128, 0, (cudaStream_t)stream>>>(x_enc, src_valid, ctx_row, pair_valid, n, q_emb, amp, z_tau, tau, out, out_valid, q_row, q_valid, qs, K, Lp, T, D);
}

/* Backward of k_pred_build: prefix slots add into dx_enc rows; the query slots are summed per row, then into dq_emb. */
__global__ void k_pred_build_bwd(const float* dout, const int32_t* ctx_row, const uint8_t* pair_valid, float* dx_enc, float* dq_emb,
                                 int K, int Lp, int T, int D) {
    const int r = blockIdx.y, j = blockIdx.x;
    bool rv = false;
    for (int m = 0; m < T; ++m) rv |= (pair_valid[r * T + m] != 0);
    if (!rv) return;
    const int b = ctx_row[r * T] / K, k = ctx_row[r * T] % K;
    if (k + T >= Lp) return;
    if (j <= k) {
        const float* g = dout + ((size_t)r * Lp + j) * D;
        float* dst = dx_enc + ((size_t)b * K + j) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(dst + d, g[d]);
    } else if (j == k + 1) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int m = 0; m < T; ++m)
                if (pair_valid[r * T + m]) acc += dout[((size_t)r * Lp + k + 1 + m) * D + d];
            atomicAdd(dq_emb + d, acc);
        }
    }
}

extern "C" JEPA_API void jepa_pred_build_bwd(jepa_stream_t stream, const float* dout, const int32_t* ctx_row, const uint8_t* pair_valid,
                                             float* dx_enc, float* dq_emb, int R, int K, int Lp, int T, int D) {
    if (R <= 0) return;
    k_pred_build_bwd<<<dim3((unsigned)Lp, (unsigned)R), 128, 0, (cudaStream_t)stream>>>(dout, ctx_row, pair_valid, dx_enc, dq_emb, K, Lp, T, D);
}

/* =========================================================================
 * Continuous Flow Matching (x1-prediction, RMSNorm-matched) for JEPA Predictor:
 *   y_ln = LN(y_raw)  (exact mean=0, RMS=1.0 -> matches final_norm!),  z_0 ~ N(0, I),  tau ~ U(0.02, 0.98)
 *   z_tau = (1 - tau) * z_0 + tau * y_ln,   target = y_ln
 *   loss = mean_d (y_pred - y_ln)^2,   dy_pred = (scale / P) * (2 / D) * (y_pred - y_ln)
 *   Euler step: z_{tau+dt} = (1 - alpha)*z_tau + alpha*y_pred,  alpha = dt / (1 - tau)
 * ========================================================================= */
static __device__ __forceinline__ float sw_randn(uint32_t seed, uint32_t idx) {
    float u1 = fmaxf(sw_rand01(seed, idx, 0x31u), 1e-6f);
    float u2 = sw_rand01(seed, idx, 0x97u);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

__global__ void k_fm_prep(const float* y_raw, const uint8_t* valid, uint32_t seed, float tau_override,
                          float* z_tau, float* y_ln_out, float* tau_out, int D) {
    __shared__ float sh[32];
    const int p = blockIdx.x;
    const bool ok = (valid == nullptr || valid[p] != 0);
    // Logit-Normal tau = sigmoid(N(0, 1)) clamped to [0.02, 0.98] (SD3 / JiT): concentrates denoising on high-signal middle tau!
    const float z_tn = sw_randn(seed ^ 0x9E3779B9u, (uint32_t)p);
    const float tp = (tau_override >= 0.0f) ? tau_override : fminf(fmaxf(1.0f / (1.0f + expf(-z_tn)), 0.02f), 0.98f);
    if (threadIdx.x == 0) tau_out[p] = tp;
    if (!ok) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            z_tau[(size_t)p * D + d] = 0.0f;
            y_ln_out[(size_t)p * D + d] = 0.0f;
        }
        return;
    }
    const float* yr = y_raw + (size_t)p * D;
    float s = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += yr[d];
    const float m = sw_block_sum(s, sh) / (float)D;
    float q = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float u = yr[d] - m; q += u * u; }
    const float is = rsqrtf(sw_block_sum(q, sh) / (float)D + 1e-5f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float y_ln = (yr[d] - m) * is;
        const float z0 = sw_randn(seed, (uint32_t)((size_t)p * D + d));
        z_tau[(size_t)p * D + d] = (1.0f - tp) * z0 + tp * y_ln;
        y_ln_out[(size_t)p * D + d] = y_ln;
    }
}

extern "C" JEPA_API void jepa_fm_prep(jepa_stream_t stream, const float* y_raw, const uint8_t* valid, uint32_t seed, float tau_override,
                                      float* z_tau, float* v_tgt, float* tau_out, int P, int D) {
    if (P <= 0) return;
    k_fm_prep<<<P, 256, 0, (cudaStream_t)stream>>>(y_raw, valid, seed, tau_override, z_tau, v_tgt, tau_out, D);
}

__global__ void k_fm_vel_loss(const float* v_pred, const float* v_tgt, const float* z_tau, const float* y_raw,
                              const float* tau, const uint8_t* valid, const float* n,
                              float* dv_pred, float* stats, float* cos_stats, float scale, int D) {
    __shared__ float sh[32];
    const int p = blockIdx.x;
    const bool ok = valid[p] != 0;
    if (!ok) {
        if (dv_pred != nullptr) for (int d = threadIdx.x; d < D; d += blockDim.x) dv_pred[(size_t)p * D + d] = 0.0f;
        return;
    }
    const float* vp = v_pred + (size_t)p * D;
    const float* vt = v_tgt + (size_t)p * D;
    const float g = scale / ((float)gridDim.x * (float)D) * 2.0f;
    float mse = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = vp[d] - vt[d];
        mse += diff * diff;
        if (dv_pred != nullptr) dv_pred[(size_t)p * D + d] = g * diff;
    }
    mse = sw_block_sum(mse, sh) / (float)D;
    if (threadIdx.x == 0 && stats != nullptr) {
        const int bk = sw_bucket(n[p]);
        atomicAdd(&stats[0], mse);
        atomicAdd(&stats[1], 1.0f);
        atomicAdd(&stats[2 + bk], mse);
        atomicAdd(&stats[6 + bk], 1.0f);
    }
    if (cos_stats != nullptr && y_raw != nullptr) {
        const float* yr = y_raw + (size_t)p * D;
        float sx = 0.0f, sy = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            sx += vp[d];
            sy += yr[d];
        }
        const float mx = sw_block_sum(sx, sh) / (float)D;
        const float my = sw_block_sum(sy, sh) / (float)D;
        float uu = 0.0f, vv = 0.0f, uv = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float u = vp[d] - mx;
            const float v = yr[d] - my;
            uu += u * u; vv += v * v; uv += u * v;
        }
        uu = sw_block_sum(uu, sh);
        vv = sw_block_sum(vv, sh);
        uv = sw_block_sum(uv, sh);
        const float closs = 1.0f - uv / ((sqrtf(uu) + 1e-6f) * (sqrtf(vv) + 1e-6f));
        if (threadIdx.x == 0) {
            const int bk = sw_bucket(n[p]);
            atomicAdd(&cos_stats[0], closs);
            atomicAdd(&cos_stats[1], 1.0f);
            atomicAdd(&cos_stats[2 + bk], closs);
            atomicAdd(&cos_stats[6 + bk], 1.0f);
        }
    }
}

extern "C" JEPA_API void jepa_fm_vel_loss(jepa_stream_t stream, const float* v_pred, const float* v_tgt,
                                          const float* z_tau, const float* y_raw, const float* tau,
                                          const uint8_t* valid, const float* n, float* dv_pred,
                                          float* stats, float* cos_stats, float scale, int P, int D) {
    if (P <= 0) return;
    k_fm_vel_loss<<<P, 256, 0, (cudaStream_t)stream>>>(v_pred, v_tgt, z_tau, y_raw, tau, valid, n, dv_pred, stats, cos_stats, scale, D);
}

__global__ void k_fm_init_noise(float* z, uint32_t seed, size_t N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) z[i] = sw_randn(seed, (uint32_t)i);
}

extern "C" JEPA_API void jepa_fm_init_noise(jepa_stream_t stream, float* z, uint32_t seed, int N) {
    if (N <= 0) return;
    k_fm_init_noise<<<(unsigned)(((size_t)N + 255) / 256), 256, 0, (cudaStream_t)stream>>>(z, seed, (size_t)N);
}

__global__ void k_fm_euler_step(float* z, const float* y_pred, float alpha, size_t N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) z[i] = (1.0f - alpha) * z[i] + alpha * y_pred[i];
}

extern "C" JEPA_API void jepa_fm_euler_step(jepa_stream_t stream, float* z, const float* y_pred, float alpha, int N) {
    if (N <= 0) return;
    k_fm_euler_step<<<(unsigned)(((size_t)N + 255) / 256), 256, 0, (cudaStream_t)stream>>>(z, y_pred, alpha, (size_t)N);
}

__global__ void k_fill_f32(float* dst, float val, size_t N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = val;
}

extern "C" JEPA_API void jepa_fill_f32(jepa_stream_t stream, float* dst, float val, int N) {
    if (N <= 0) return;
    k_fill_f32<<<(unsigned)(((size_t)N + 255) / 256), 256, 0, (cudaStream_t)stream>>>(dst, val, (size_t)N);
}

/* =========================================================================
 * Block-Masked Discrete Flow Matching for Parallel Span Decoder:
 *   vocab 0..255 = UTF-8 bytes, 256 = [MASK].
 *   Masks contiguous 4-byte blocks (random phase 0..3) instead of isolated single bytes so the decoder
 *   cannot cheat via single-letter spelling fill-in and must rely on (s(t), y_hat).
 *   During training (tau_override < 0), tau = u^2 skews toward heavier masking (mean 67% masked).
 * ========================================================================= */
__global__ void k_dfm_mask_span(const uint8_t* tgt, const uint8_t* span_mask, uint32_t seed, float tau_override,
                                uint16_t* noisy_bytes, uint8_t* loss_mask, float* tau_out, int span) {
    const int r = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= span) return;
    const float u_t = sw_rand01(seed, (uint32_t)r, 0xD1u);
    const float tp = (tau_override >= 0.0f) ? tau_override : (0.02f + 0.94f * (u_t * u_t));
    if (j == 0) tau_out[r] = tp;
    const size_t idx = (size_t)r * span + j;
    if (span_mask[idx] == 0) {
        noisy_bytes[idx] = 256;
        loss_mask[idx] = 0;
        return;
    }
    const int phase = (int)(sw_rand01(seed, (uint32_t)r, 0xD5u) * 4.0f) & 3;
    const int blk = (j + phase) >> 2;
    const float u = sw_rand01(seed, (uint32_t)(r * 64 + blk), 0xD9u);
    const bool masked = (u >= tp);
    noisy_bytes[idx] = masked ? 256 : (uint16_t)tgt[idx];
    loss_mask[idx] = masked ? 1 : 0;
}

extern "C" JEPA_API void jepa_dfm_mask_span(jepa_stream_t stream, const uint8_t* tgt, const uint8_t* span_mask, uint32_t seed,
                                            float tau_override, uint16_t* noisy_bytes, uint8_t* loss_mask, float* tau_out, int R, int span) {
    if (R <= 0) return;
    k_dfm_mask_span<<<R, ((span + 31) / 32) * 32, 0, (cudaStream_t)stream>>>(tgt, span_mask, seed, tau_override, noisy_bytes, loss_mask, tau_out, span);
}

__global__ void k_dfm_add_byte_time_fwd(float* h, const uint16_t* noisy_bytes, const float* byte_emb, const float* tau, int N_rows, int span, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N_rows * D) return;
    const int row = (int)(i / D);
    const int d = (int)(i % D);
    const int r = row / span;
    const int tok = (int)noisy_bytes[row];
    h[i] += byte_emb[(size_t)tok * D + d] + 0.5f * time_feat(tau[r], d, D);
}

extern "C" JEPA_API void jepa_dfm_add_byte_time_fwd(jepa_stream_t stream, float* h, const uint16_t* noisy_bytes, const float* byte_emb,
                                                    const float* tau, int R, int span, int D) {
    const size_t total = (size_t)R * span * D;
    if (total == 0) return;
    k_dfm_add_byte_time_fwd<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(h, noisy_bytes, byte_emb, tau, R * span, span, D);
}

__global__ void k_dfm_add_byte_time_bwd(const float* dh, const uint16_t* noisy_bytes, float* d_byte_emb, int N_rows, int D) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N_rows * D;
    if (i >= total) return;
    const int row = (int)(i / D);
    const int d = (int)(i % D);
    const int tok = (int)noisy_bytes[row];
    atomicAdd(&d_byte_emb[(size_t)tok * D + d], dh[i]);
}

extern "C" JEPA_API void jepa_dfm_add_byte_time_bwd(jepa_stream_t stream, const float* dh, const uint16_t* noisy_bytes,
                                                    float* d_byte_emb, int R, int span, int D) {
    const size_t total = (size_t)R * span * D;
    if (total == 0) return;
    k_dfm_add_byte_time_bwd<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(dh, noisy_bytes, d_byte_emb, R * span, D);
}

/* Async device counter: *acc += count(arr[i] > thresh) — eliminates mid-step cudaStreamSynchronize stalls! */
__global__ void k_count_gt_i32(const int32_t* arr, int n, int32_t thresh, int32_t* acc) {
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += (arr[i] > thresh) ? 1 : 0;
    c = (int)sw_warp_sum((float)c);
    if ((threadIdx.x & 31) == 0 && c > 0) atomicAdd(acc, c);
}

extern "C" JEPA_API void jepa_count_gt_i32(jepa_stream_t stream, const int32_t* arr, int n, int32_t thresh, int32_t* acc) {
    if (n <= 0) return;
    k_count_gt_i32<<<1, 64, 0, (cudaStream_t)stream>>>(arr, n, thresh, acc);
}

/* P4 Selective BPB over strictly masked ([MASK]=256) bytes: emits longest masked prefix with sum(1 - p_max) <= emit_eps */
__global__ void k_dfm_sel_bpb(
    const float* __restrict__ logits, const uint8_t* __restrict__ tgt,
    const uint8_t* __restrict__ loss_mask, float emit_eps,
    float* __restrict__ out_2f, int span
) {
    __shared__ float s_buf[8];
    __shared__ int s_stop;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    float doubt = 0.0f, nats = 0.0f;
    int emitted = 0;
    if (tid == 0) s_stop = 0;
    __syncthreads();
    for (int j = 0; j < span; ++j) {
        const int pos = r * span + j;
        if (loss_mask[pos] == 0) continue;
        const float* lg = logits + (size_t)pos * 256;
        const float v = lg[tid];
        float vm = sw_warp_max(v);
        if (lane == 0) s_buf[wid] = vm;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? s_buf[lane] : -1e30f;
            m = sw_warp_max(m);
            if (lane == 0) s_buf[0] = m;
        }
        __syncthreads();
        const float mx = s_buf[0];
        __syncthreads();
        const float ex = expf(v - mx);
        float es = sw_warp_sum(ex);
        if (lane == 0) s_buf[wid] = es;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? s_buf[lane] : 0.0f;
            s = sw_warp_sum(s);
            if (lane == 0) s_buf[0] = s;
        }
        __syncthreads();
        const float sum_exp = fmaxf(s_buf[0], 1e-12f);
        if (tid == 0) {
            const float p_max = 1.0f / sum_exp;
            const float d_j = 1.0f - p_max;
            if (emitted > 0 && doubt + d_j > emit_eps) {
                s_stop = 1;
            } else {
                const int tb = (int)tgt[pos];
                const float ce = logf(sum_exp) - (lg[tb] - mx);
                doubt += d_j;
                nats += ce;
                emitted += 1;
            }
        }
        __syncthreads();
        if (s_stop) break;
    }
    if (tid == 0 && emitted > 0) {
        atomicAdd(&out_2f[0], nats);
        atomicAdd(&out_2f[1], (float)emitted);
    }
}

extern "C" JEPA_API void jepa_dfm_sel_bpb(
    jepa_stream_t stream, const float* logits, const uint8_t* tgt,
    const uint8_t* loss_mask, float emit_eps, float* out_2f, int R, int span
) {
    if (R <= 0) return;
    k_dfm_sel_bpb<<<R, 256, 0, (cudaStream_t)stream>>>(logits, tgt, loss_mask, emit_eps, out_2f, span);
}
