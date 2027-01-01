// Fused BF16-output elementwise kernels vs the FP32 kernel + jepa_cast_f32_to_bf16 they replace: must be bit-identical.
#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
static std::vector<float> rnd(size_t n, unsigned seed) { std::vector<float> v(n); srand(seed); for (auto& x : v) x = (rand() / (float)RAND_MAX - 0.5f) * 4.0f; return v; }
template <class T> static T* up(const std::vector<T>& h) { T* d; cudaMalloc(&d, h.size() * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h; }
static int fails = 0;
template <class T> static void same(const char* name, const T* a, const T* b, size_t n) {
    auto x = down(a, n), y = down(b, n); size_t bad = 0;
    for (size_t i = 0; i < n; ++i) if (memcmp(&x[i], &y[i], sizeof(T))) ++bad;
    printf("  %-28s %s (%zu/%zu differ)\n", name, bad ? "FAIL" : "bit-exact", bad, n); fails += bad != 0;
}
int main() {
    const int rows = 1664, D = 768, F = 2048, B = 4, L = 104, H = 24;
    float *x = up(rnd((size_t)rows * D, 1)), *sub = up(rnd((size_t)rows * D, 2)), *w = up(rnd(D, 3));
    float *g = up(rnd((size_t)rows * F, 4)), *u = up(rnd((size_t)rows * F, 5)), *nw = up(rnd(32, 6));
    float *tmp, *xm_ref, *xm_new, *ir_ref, *ir_new, *o_ref;
    uint16_t *b_ref, *b_new;
    cudaMalloc(&tmp, (size_t)rows * F * 4); cudaMalloc(&xm_ref, (size_t)rows * D * 4); cudaMalloc(&xm_new, (size_t)rows * D * 4);
    cudaMalloc(&ir_ref, rows * 4); cudaMalloc(&ir_new, rows * 4); cudaMalloc(&o_ref, (size_t)rows * D * 4);
    cudaMalloc(&b_ref, (size_t)rows * F * 2); cudaMalloc(&b_new, (size_t)rows * F * 2);
    // rmsnorm
    jepa_rmsnorm_fwd(0, x, w, tmp, ir_ref, rows, D, 1e-6f); jepa_cast_f32_to_bf16(0, tmp, b_ref, rows * D);
    jepa_rmsnorm_fwd_bf16out(0, x, w, b_new, ir_new, rows, D, 1e-6f);
    same("rmsnorm bf16", b_ref, b_new, (size_t)rows * D); same("rmsnorm inv_rms", ir_ref, ir_new, rows);
    // residual rmsnorm
    cudaMemcpy(xm_ref, x, (size_t)rows * D * 4, cudaMemcpyDeviceToDevice);
    jepa_residual_rmsnorm_fwd(0, xm_ref, sub, w, tmp, ir_ref, rows, D, 1e-6f); jepa_cast_f32_to_bf16(0, tmp, b_ref, rows * D);
    jepa_residual_rmsnorm_fwd_bf16out(0, x, sub, xm_new, w, b_new, ir_new, rows, D, 1e-6f);
    same("residual rmsnorm bf16", b_ref, b_new, (size_t)rows * D); same("residual x_mid", xm_ref, xm_new, (size_t)rows * D);
    same("residual inv_rms", ir_ref, ir_new, rows);
    // swiglu
    jepa_swiglu_fwd(0, g, u, tmp, rows * F); jepa_cast_f32_to_bf16(0, tmp, b_ref, rows * F);
    jepa_swiglu_fwd_bf16out(0, g, u, b_new, rows * F);
    same("swiglu bf16", b_ref, b_new, (size_t)rows * F);
    // add_out
    cudaMemcpy(o_ref, x, (size_t)rows * D * 4, cudaMemcpyDeviceToDevice); jepa_add_inplace(0, o_ref, sub, rows * D);
    jepa_add_out(0, x, sub, tmp, rows * D);
    same("add_out", o_ref, tmp, (size_t)rows * D);
    // head rmsnorm silu (o: [B,H,L,32], z: [B,L,H,32]; B*L*H*32 == rows*D)
    jepa_head_rmsnorm_silu_fwd(0, g, u, nw, tmp, B, L, H, 1e-6f); jepa_cast_f32_to_bf16(0, tmp, b_ref, B * L * H * 32);
    jepa_head_rmsnorm_silu_fwd_bf16out(0, g, u, nw, b_new, B, L, H, 1e-6f);
    same("head rmsnorm silu bf16", b_ref, b_new, (size_t)B * L * H * 32);
    // transpose
    jepa_transpose_bhld_to_blhd(0, g, tmp, B, L, H); jepa_cast_f32_to_bf16(0, tmp, b_ref, B * L * H * 32);
    jepa_transpose_bhld_to_blhd_bf16out(0, g, b_new, B, L, H);
    same("transpose bf16", b_ref, b_new, (size_t)B * L * H * 32);
    cudaError_t e = cudaDeviceSynchronize();
    printf("[fused] %s\n", (fails || e) ? "FAILED" : "ALL BIT-EXACT");
    return fails || e;
}
