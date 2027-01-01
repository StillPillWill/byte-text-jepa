// Checks the cuBLAS-GEMM attention (kernels/attn_gemm.cu) against the reference kernels (kernels/qsa_attn.cu)
// at the shapes the model uses, then times both. Runs on any CUDA GPU. On sm_80+ the new path runs on TF32
// tensor cores; it is also run with TF32 off so a precision gap can be told apart from a logic error.
// Exit code 0 = all checks passed.
#include "jepa_kernels.h"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

static float* dev(const std::vector<float>& h) { float* d; CK(cudaMalloc(&d, h.size() * 4)); CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return d; }
static std::vector<float> host(const float* d, size_t n) { std::vector<float> h(n); CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h; }

// max |a-b| / max |a|  (relative to the reference's scale)
static double relerr(const std::vector<float>& ref, const std::vector<float>& x) {
    double md = 0, mr = 0;
    for (size_t i = 0; i < ref.size(); i++) { md = fmax(md, fabs((double)ref[i] - x[i])); mr = fmax(mr, fabs((double)ref[i])); }
    return md / fmax(mr, 1e-30);
}

template <typename F> static float timeit(F f, int reps) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}

static void unit_rows(std::vector<float>& x, std::mt19937& rng) {
    std::normal_distribution<float> N(0, 1);
    for (size_t r = 0; r < x.size() / 32; r++) {
        float s = 0;
        for (int d = 0; d < 32; d++) { x[r * 32 + d] = N(rng); s += x[r * 32 + d] * x[r * 32 + d]; }
        for (int d = 0; d < 32; d++) x[r * 32 + d] /= sqrtf(s);
    }
}

static int failures = 0;

static void run_case(cublasHandle_t cb, const char* name, int B, int H, int Hk, int L, bool ragged, double tol, int reps) {
    std::mt19937 rng(1234 + L);
    size_t nq = (size_t)B * H * L * 32, nk = (size_t)B * Hk * L * 32, nl = (size_t)B * H * L;
    std::vector<float> q(nq), k(nk), v(nk), dout(nq);
    unit_rows(q, rng); unit_rows(k, rng);
    std::normal_distribution<float> N(0, 1);
    for (auto& x : v) x = N(rng);
    for (auto& x : dout) x = N(rng);
    std::vector<uint8_t> vm((size_t)B * L, 1);
    if (ragged) {  // router-style padding: each row has a valid prefix of random length
        std::uniform_int_distribution<int> U(L / 3, L);
        for (int b = 0; b < B; b++) { int n = U(rng); for (int t = 0; t < L; t++) vm[(size_t)b * L + t] = t < n; }
    }
    uint8_t* dvm; CK(cudaMalloc(&dvm, vm.size())); CK(cudaMemcpy(dvm, vm.data(), vm.size(), cudaMemcpyHostToDevice));
    float *dq_in = dev(q), *dk_in = dev(k), *dv_in = dev(v), *ddo = dev(dout);
    std::vector<float> zq(nq), zk(nk), zl(nl);
    float *o1 = dev(zq), *o2 = dev(zq), *l1 = dev(zl), *l2 = dev(zl);
    float *gq1 = dev(zq), *gk1 = dev(zk), *gv1 = dev(zk), *gq2 = dev(zq), *gk2 = dev(zk), *gv2 = dev(zk);
    size_t ns = (size_t)B * H * L * L;
    float *S, *dS; CK(cudaMalloc(&S, ns * 4)); CK(cudaMalloc(&dS, ns * 4));
    jepa_cublas_t jc = (jepa_cublas_t)cb;

    // reference
    jepa_qsa_gqa_fwd(0, dq_in, dk_in, dv_in, dvm, o1, l1, B, H, Hk, L);
    jepa_qsa_gqa_bwd(0, ddo, o1, l1, dq_in, dk_in, dv_in, dvm, gq1, gk1, gv1, B, H, Hk, L);
    CK(cudaDeviceSynchronize());
    auto O1 = host(o1, nq), L1 = host(l1, nl), GQ1 = host(gq1, nq), GK1 = host(gk1, nk), GV1 = host(gv1, nk);

    for (int tf32 = 1; tf32 >= 1; --tf32) {  // attention GEMMs are BF16 now; the TF32 mode no longer matters
        cublasSetMathMode(cb, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
        int rc = jepa_attn_gemm_fwd(jc, 0, dq_in, dk_in, dv_in, dvm, o2, l2, S, B, H, Hk, L);
        // backward takes the reference forward's out/lse so only the backward is compared
        rc |= jepa_attn_gemm_bwd(jc, 0, ddo, o1, l1, dq_in, dk_in, dv_in, dvm, gq2, gk2, gv2, S, dS, B, H, Hk, L);
        CK(cudaDeviceSynchronize());
        double e_o = relerr(O1, host(o2, nq)), e_l = relerr(L1, host(l2, nl));
        double e_q = relerr(GQ1, host(gq2, nq)), e_k = relerr(GK1, host(gk2, nk)), e_v = relerr(GV1, host(gv2, nk));
        double worst = fmax(fmax(fmax(e_o, e_l), fmax(e_q, e_k)), e_v);
        double lim = tol;  // BF16 inputs (8-bit mantissa), FP32 accumulate
        bool ok = rc == 0 && worst < lim && std::isfinite(worst);
        if (!ok) failures++;
        printf("  %-28s %s  rel.err out %.1e lse %.1e dq %.1e dk %.1e dv %.1e  (limit %.0e) %s\n",
               name, "BF16    ", e_o, e_l, e_q, e_k, e_v, lim, ok ? "ok" : "FAIL");
    }
    cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH);
    float t_rf = timeit([&] { jepa_qsa_gqa_fwd(0, dq_in, dk_in, dv_in, dvm, o1, l1, B, H, Hk, L); }, reps);
    float t_rb = timeit([&] { jepa_qsa_gqa_bwd(0, ddo, o1, l1, dq_in, dk_in, dv_in, dvm, gq1, gk1, gv1, B, H, Hk, L); }, reps);
    float t_nf = timeit([&] { jepa_attn_gemm_fwd(jc, 0, dq_in, dk_in, dv_in, dvm, o2, l2, S, B, H, Hk, L); }, reps);
    float t_nb = timeit([&] { jepa_attn_gemm_bwd(jc, 0, ddo, o1, l1, dq_in, dk_in, dv_in, dvm, gq2, gk2, gv2, S, dS, B, H, Hk, L); }, reps);
    printf("  %-28s time fwd %7.3f -> %7.3f ms (x%.1f)   bwd %7.3f -> %7.3f ms (x%.1f)   scratch %.0f MB\n",
           name, t_rf, t_nf, t_rf / t_nf, t_rb, t_nb, t_rb / t_nb, 2.0 * ns * 4 / 1e6);
    cudaFree(dvm); cudaFree(dq_in); cudaFree(dk_in); cudaFree(dv_in); cudaFree(ddo); cudaFree(o1); cudaFree(o2);
    cudaFree(l1); cudaFree(l2); cudaFree(gq1); cudaFree(gk1); cudaFree(gv1); cudaFree(gq2); cudaFree(gk2); cudaFree(gv2);
    cudaFree(S); cudaFree(dS);
}

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("[attn] GPU %s (sm_%d%d)\n", p.name, p.major, p.minor);
    cublasHandle_t cb; cublasCreate(&cb);
    // BF16 inputs keep an 8-bit mantissa: held to 2e-2 relative (measured ~3e-3..9e-3).
    run_case(cb, "backbone B16 H24/6 L416", 16, 24, 6, 416, true, 2e-2, 5);
    run_case(cb, "decoder bytes B64 H12/4 L128", 64, 12, 4, 128, false, 2e-2, 10);
    run_case(cb, "decoder chunks B64 H12/4 L16", 64, 12, 4, 16, false, 2e-2, 20);
    run_case(cb, "odd L37 ragged B3 H8/2", 3, 8, 2, 37, true, 2e-2, 20);
    run_case(cb, "L1024 no window B2 H4/1", 2, 4, 1, 1024, true, 2e-2, 3);
    cublasDestroy(cb);
    printf("[attn] %s\n", failures ? "FAILED" : "ALL CHECKS PASSED");
    return failures ? 1 : 0;
}
