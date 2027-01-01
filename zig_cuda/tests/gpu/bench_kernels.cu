// Kernel benchmarks at the model's production shapes, for deciding what to optimize next.
//  1. DeltaNet: tiled forward (production) vs reference forward (exactness check + time); backward time.
//  2. cuBLAS GEMM throughput at the backbone / byte front-end / decoder / Muon shapes, BF16 and TF32.
//  3. Memory bandwidth (device copy) = the ceiling for every elementwise kernel.
// Exit code 0 = the DeltaNet exactness check passed.
#include "jepa_kernels.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

template <typename F> static float timeit(F f, int reps) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}
static float* dev(const std::vector<float>& h) { float* d; CK(cudaMalloc(&d, h.size() * 4)); CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return d; }
static int failures = 0;

static void bench_deltanet(const char* name, int B, int H, int L, bool ragged) {
    size_t n = (size_t)B * H * L * 32, nl = (size_t)B * H * L;
    std::mt19937 rng(7); std::normal_distribution<float> N(0, 1); std::uniform_real_distribution<float> U(0, 1);
    std::vector<float> q(n), k(n), v(n), g(nl), be(nl);
    for (size_t r = 0; r < nl; r++) {
        float sq = 0, sk = 0;
        for (int i = 0; i < 32; i++) { q[r*32+i] = N(rng); k[r*32+i] = N(rng); v[r*32+i] = N(rng); sq += q[r*32+i]*q[r*32+i]; sk += k[r*32+i]*k[r*32+i]; }
        for (int i = 0; i < 32; i++) { q[r*32+i] /= sqrtf(sq); k[r*32+i] /= sqrtf(sk); }
        g[r] = -0.3f * U(rng); be[r] = U(rng);
    }
    std::vector<uint8_t> vm((size_t)B * L, 1);
    if (ragged) for (int b = 0; b < B; b++) { int c = L / 2 + (int)(U(rng) * L / 2); for (int t = 0; t < L; t++) vm[(size_t)b*L+t] = t < c; }
    uint8_t* dvm; CK(cudaMalloc(&dvm, vm.size())); CK(cudaMemcpy(dvm, vm.data(), vm.size(), cudaMemcpyHostToDevice));
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dg = dev(g), *db = dev(be);
    std::vector<float> z(n), zs((size_t)B * H * 1024);
    float *o1 = dev(z), *o2 = dev(z), *f1 = dev(zs), *f2 = dev(zs);
    float *gq = dev(z), *gk = dev(z), *gv = dev(z), *gg = dev(std::vector<float>(nl)), *gb = dev(std::vector<float>(nl));
    size_t ckn = (size_t)B * H * ((L + 3) / 4) * 1024;
    uint16_t *c1, *c2; CK(cudaMalloc(&c1, ckn * 2)); CK(cudaMalloc(&c2, ckn * 2));
    jepa_deltanet_sram_fwd_ref(0, dq, dk, dv, dg, db, dvm, o1, f1, c1, B, H, L);
    jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, dvm, o2, f2, c2, B, H, L);
    CK(cudaDeviceSynchronize());
    std::vector<float> h1(n), h2(n), s1(zs.size()), s2(zs.size());
    std::vector<uint16_t> k1(ckn), k2(ckn);
    CK(cudaMemcpy(h1.data(), o1, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2.data(), o2, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s1.data(), f1, zs.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s2.data(), f2, zs.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(k1.data(), c1, ckn * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(k2.data(), c2, ckn * 2, cudaMemcpyDeviceToHost));
    double md = 0, sd = 0; size_t ckbad = 0;
    for (size_t i = 0; i < n; i++) md = fmax(md, fabs(h1[i] - h2[i]));
    for (size_t i = 0; i < s1.size(); i++) sd = fmax(sd, fabs(s1[i] - s2[i]));
    for (size_t i = 0; i < ckn; i++) ckbad += abs((int)k1[i] - (int)k2[i]) > 2;
    bool ok = md < 1e-5 && sd < 1e-5 && ckbad < ckn / 100000 + 2;
    if (!ok) failures++;
    float tr = timeit([&] { jepa_deltanet_sram_fwd_ref(0, dq, dk, dv, dg, db, dvm, o1, nullptr, c1, B, H, L); }, 10);
    float tn = timeit([&] { jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, dvm, o2, nullptr, c2, B, H, L); }, 10);
    float tne = timeit([&] { jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, dvm, o2, nullptr, nullptr, B, H, L); }, 10);
    // Backward: chunk-parallel vs v3 reference, same inputs.
    float *rq = dev(z), *rk = dev(z), *rv = dev(z), *rg = dev(std::vector<float>(nl)), *rb = dev(std::vector<float>(nl));
    jepa_deltanet_sram_bwd_ref(0, o1, dq, dk, dv, dg, db, dvm, c1, rq, rk, rv, rg, rb, B, H, L);
    jepa_deltanet_sram_bwd(0, o1, dq, dk, dv, dg, db, dvm, c1, gq, gk, gv, gg, gb, B, H, L);
    CK(cudaDeviceSynchronize());
    double bd = 0, bmax = 0;
    auto cmp = [&](float* a, float* b2, size_t m) {
        std::vector<float> x(m), y(m);
        CK(cudaMemcpy(x.data(), a, m * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b2, m * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < m; i++) { bd = fmax(bd, fabs(x[i] - y[i])); bmax = fmax(bmax, fabs(x[i])); }
    };
    cmp(rq, gq, n); cmp(rk, gk, n); cmp(rv, gv, n); cmp(rg, gg, nl); cmp(rb, gb, nl);
    bool bok = bd <= 1e-5 * fmax(1.0, bmax);
    if (!bok) failures++;
    float tbr = timeit([&] { jepa_deltanet_sram_bwd_ref(0, o1, dq, dk, dv, dg, db, dvm, c1, rq, rk, rv, rg, rb, B, H, L); }, 10);
    float tb = timeit([&] { jepa_deltanet_sram_bwd(0, o1, dq, dk, dv, dg, db, dvm, c1, gq, gk, gv, gg, gb, B, H, L); }, 10);
    printf("  %-30s fwd ref %6.2f -> tiled %6.2f ms (x%.2f; no-ckpt %6.2f)  bwd ref %6.2f -> chunked %6.2f ms (x%.2f, diff %.1e of max %.1e %s) | max|diff| out %.1e state %.1e ckpt-off %zu %s\n",
           name, tr, tn, tr / tn, tne, tbr, tb, tbr / tb, bd, bmax, bok ? "ok" : "FAIL", md, sd, ckbad, ok ? "ok" : "FAIL");
    cudaFree(rq); cudaFree(rk); cudaFree(rv); cudaFree(rg); cudaFree(rb);
    cudaFree(dvm); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(o1); cudaFree(o2);
    cudaFree(f1); cudaFree(f2); cudaFree(gq); cudaFree(gk); cudaFree(gv); cudaFree(gg); cudaFree(gb); cudaFree(c1); cudaFree(c2);
}

static void bench_gemm(cublasHandle_t cb, const char* name, int M, int N, int K, int reps) {
    // y[M,N] = x[M,K] W[N,K]^T, as Linear.fwdPrecast does (BF16 in, FP32 out, FP32 compute).
    uint16_t *x, *w; float *y, *xf, *wf;
    CK(cudaMalloc(&x, (size_t)M * K * 2)); CK(cudaMalloc(&w, (size_t)N * K * 2)); CK(cudaMalloc(&y, (size_t)M * N * 4));
    CK(cudaMalloc(&xf, (size_t)M * K * 4)); CK(cudaMalloc(&wf, (size_t)N * K * 4));
    CK(cudaMemset(x, 0, (size_t)M * K * 2)); CK(cudaMemset(w, 0, (size_t)N * K * 2));
    CK(cudaMemset(xf, 0, (size_t)M * K * 4)); CK(cudaMemset(wf, 0, (size_t)N * K * 4));
    jepa_cublas_t jc = (jepa_cublas_t)cb;
    float tb = timeit([&] { jepa_gemm_bf16_f32out(jc, 0, 0, 1, M, N, K, 1.0f, x, w, 0.0f, y); }, reps);
    float tt = timeit([&] { jepa_gemm_f32(jc, 0, 0, 1, M, N, K, 1.0f, xf, wf, 0.0f, y); }, reps);
    double fl = 2.0 * M * N * K;
    printf("  %-34s M=%6d N=%5d K=%5d  BF16 %7.3f ms %6.1f TFLOPS | TF32 %7.3f ms %6.1f TFLOPS\n",
           name, M, N, K, tb, fl / tb / 1e9, tt, fl / tt / 1e9);
    cudaFree(x); cudaFree(w); cudaFree(y); cudaFree(xf); cudaFree(wf);
}

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("[bench] GPU %s (sm_%d%d), %d SMs, %.0f MHz, %.1f GB\n", p.name, p.major, p.minor, p.multiProcessorCount, p.clockRate / 1e3, p.totalGlobalMem / 1e9);

    printf("[bench] DeltaNet (per layer, per micro-batch of 16 x 2048 bytes)\n");
    bench_deltanet("byte front-end B16 H8 L2048", 16, 8, 2048, false);
    bench_deltanet("backbone B16 H24 L416 ragged", 16, 24, 416, true);
    bench_deltanet("decoder bytes B64 H12 L128", 64, 12, 128, false);
    bench_deltanet("decoder chunks B64 H12 L16", 64, 12, 16, false);

    cublasHandle_t cb; cublasCreate(&cb); cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH);
    printf("[bench] GEMM throughput (cuBLAS, y = x W^T)\n");
    const int R = 16 * 416;  // backbone rows per micro-batch (B x K_cap)
    bench_gemm(cb, "backbone DeltaNet qkv", R, 2304, 768, 20);
    bench_gemm(cb, "backbone z / o_proj", R, 768, 768, 20);
    bench_gemm(cb, "backbone a/b gate (N = heads)", R, 24, 768, 20);
    bench_gemm(cb, "backbone QSA k/v (GQA)", R, 192, 768, 20);
    bench_gemm(cb, "backbone FFN gate/up", R, 2048, 768, 20);
    bench_gemm(cb, "backbone FFN down", R, 768, 2048, 20);
    bench_gemm(cb, "backbone FFN gate+up fused", R, 4096, 768, 20);
    bench_gemm(cb, "byte front-end qkv", 16 * 2048, 768, 256, 20);
    bench_gemm(cb, "byte front-end FFN up", 16 * 2048, 768, 256, 20);
    bench_gemm(cb, "byte front-end FFN down", 16 * 2048, 256, 768, 20);
    bench_gemm(cb, "decoder byte FFN up", 64 * 128, 1024, 384, 20);
    bench_gemm(cb, "Muon X X^T (768 x 2048)", 768, 768, 2048, 20);
    bench_gemm(cb, "Muon A A (768)", 768, 768, 768, 20);
    cublasDestroy(cb);

    printf("[bench] Memory bandwidth\n");
    size_t nb = 512ull << 20;
    void *a, *b; CK(cudaMalloc(&a, nb)); CK(cudaMalloc(&b, nb));
    float tc = timeit([&] { cudaMemcpyAsync(b, a, nb, cudaMemcpyDeviceToDevice); }, 10);
    printf("  device copy 512 MB: %.3f ms -> %.0f GB/s (read + write)\n", tc, 2.0 * nb / (tc * 1e-3) / 1e9);
    cudaFree(a); cudaFree(b);

    printf("[bench] %s\n", failures ? "DELTANET CHECK FAILED" : "ALL CHECKS PASSED");
    return failures ? 1 : 0;
}
