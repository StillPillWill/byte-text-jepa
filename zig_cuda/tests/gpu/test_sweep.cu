// Numerical checks for kernels/sweep_ops.cu (runs on any CUDA GPU; no BF16 needed).
#include "../../kernels/sweep_ops.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); g_fail++; } } while (0)

template <typename T> T* dev(const std::vector<T>& h) {
    T* d; cudaMalloc(&d, h.size() * sizeof(T) + 16);
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <typename T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
static float frand() { return (float)rand() / RAND_MAX * 2.f - 1.f; }

static double cpu_lncos_loss(const float* x, const float* y, int D) {
    double mx = 0, my = 0;
    for (int i = 0; i < D; i++) { mx += x[i]; my += y[i]; }
    mx /= D; my /= D;
    double uu = 0, vv = 0, uv = 0;
    for (int i = 0; i < D; i++) { double u = x[i] - mx, v = y[i] - my; uu += u * u; vv += v * v; uv += u * v; }
    return 1.0 - uv / ((sqrt(uu) + 1e-6) * (sqrt(vv) + 1e-6));
}

void test_ln_cos() {
    const int P = 6, D = 96;
    std::vector<float> x(P * D), y(P * D), n = {130, 300, 700, 1500, 200, 900};
    std::vector<uint8_t> valid = {1, 1, 1, 1, 0, 1};
    for (auto& v : x) v = frand();
    for (auto& v : y) v = frand();
    for (int i = 0; i < D; i++) y[2 * D + i] = 0.7f * x[2 * D + i] + 0.1f * y[2 * D + i] + 3.0f; // near-aligned row with offset
    float vc = 5.0f, scale = 0.5f;
    float* dx = dev(x); float* dy = dev(y); float* dn = dev(n); uint8_t* dv = dev(valid);
    float* dvc = dev(std::vector<float>{vc});
    float* dg = dev(std::vector<float>(P * D, 123.f));
    float* ds = dev(std::vector<float>(10, 0.f));
    jepa_ln_cos_loss(0, dx, dy, dv, dn, dg, ds, dvc, scale, P, D);
    auto g = host(dg, P * D); auto st = host(ds, 10);
    double lsum = 0; int cnt = 0;
    double bsum[4] = {0}, bcnt[4] = {0};
    for (int p = 0; p < P; p++) if (valid[p]) {
        double l = cpu_lncos_loss(&x[p * D], &y[p * D], D);
        lsum += l; cnt++;
        int bk = n[p] < 256 ? 0 : n[p] < 512 ? 1 : n[p] < 1024 ? 2 : 3;
        bsum[bk] += l; bcnt[bk] += 1;
    }
    CHECK(fabs(st[0] - lsum) < 1e-4, "ln_cos loss sum %f vs %f", st[0], lsum);
    CHECK(st[1] == cnt, "ln_cos count %f vs %d", st[1], cnt);
    for (int b = 0; b < 4; b++) CHECK(fabs(st[2 + b] - bsum[b]) < 1e-4 && st[6 + b] == bcnt[b], "bucket %d", b);
    // finite-difference gradient of scale/P * sum(loss)
    double maxerr = 0, maxg = 0;
    for (int p = 0; p < P; p++) for (int i = 0; i < D; i += 7) {
        double gfd = 0;
        if (valid[p]) {
            std::vector<float> xp(x.begin() + p * D, x.begin() + (p + 1) * D), xm = xp;
            const float h = 1e-3f;
            xp[i] += h; xm[i] -= h;
            gfd = (cpu_lncos_loss(xp.data(), &y[p * D], D) - cpu_lncos_loss(xm.data(), &y[p * D], D)) / (2 * h) * scale / P;  // fixed per-pair weight 1/P (not 1/valid_count)
        }
        maxerr = std::max(maxerr, fabs(gfd - g[p * D + i]));
        maxg = std::max(maxg, fabs(gfd));
    }
    CHECK(maxerr < 0.02 * maxg + 1e-7, "ln_cos grad err %g (max |g| %g)", maxerr, maxg);
    for (int i = 0; i < D; i++) CHECK(g[4 * D + i] == 0.f, "invalid row grad not zero");
    printf("ln_cos_loss: loss ok, grad max err %.2e (max |g| %.2e)\n", maxerr, maxg);
}

void test_ln_rows() {
    const int R = 3, D = 64;
    std::vector<float> x(R * D), dyv(R * D);
    for (auto& v : x) v = frand() * 2 + 0.5f;
    for (auto& v : dyv) v = frand();
    float* dx = dev(x); float* dy = dev(std::vector<float>(R * D)); float* dis = dev(std::vector<float>(R));
    jepa_ln_rows_fwd(0, dx, dy, dis, R, D);
    float* ddy = dev(dyv); float* ddx = dev(std::vector<float>(R * D));
    jepa_ln_rows_bwd(0, dy, ddy, dis, ddx, R, D);
    auto y = host(dy, R * D); auto gx = host(ddx, R * D);
    auto f = [&](const std::vector<float>& xx, int r) {
        double m = 0; for (int i = 0; i < D; i++) m += xx[r * D + i]; m /= D;
        double v = 0; for (int i = 0; i < D; i++) v += (xx[r * D + i] - m) * (xx[r * D + i] - m); v /= D;
        double is = 1.0 / sqrt(v + 1e-5), o = 0;
        for (int i = 0; i < D; i++) o += dyv[r * D + i] * (xx[r * D + i] - m) * is;
        return o;
    };
    double maxerr = 0;
    for (int r = 0; r < R; r++) for (int i = 0; i < D; i += 5) {
        auto xp = x, xm = x; xp[r * D + i] += 1e-3f; xm[r * D + i] -= 1e-3f;
        double gfd = (f(xp, r) - f(xm, r)) / 2e-3;
        maxerr = std::max(maxerr, fabs(gfd - gx[r * D + i]));
    }
    double m = 0, s = 0; for (int i = 0; i < D; i++) { m += y[i]; s += y[i] * y[i]; }
    CHECK(fabs(m / D) < 1e-4 && fabs(s / D - 1) < 1e-2, "ln_rows output not normalized");
    CHECK(maxerr < 2e-3, "ln_rows grad err %g", maxerr);
    printf("ln_rows: fwd ok, bwd max err %.2e\n", maxerr);
}

void test_repeat_pos() {
    const int N = 3, rep = 4, D = 8;
    std::vector<float> in(N * D), pos(rep * D), dout(N * rep * D);
    for (auto& v : in) v = frand();
    for (auto& v : pos) v = frand();
    for (auto& v : dout) v = frand();
    float* din_ = dev(in); float* dpos = dev(pos); float* dout_ = dev(std::vector<float>(N * rep * D));
    jepa_repeat_add_pos_fwd(0, din_, dpos, dout_, N, rep, D);
    auto o = host(dout_, N * rep * D);
    double e1 = 0;
    for (int i = 0; i < N * rep; i++) for (int d = 0; d < D; d++) e1 = std::max(e1, (double)fabs(o[i * D + d] - (in[(i / rep) * D + d] + pos[(i % rep) * D + d])));
    float* ddo = dev(dout); float* ddin = dev(std::vector<float>(N * D)); float* ddpos = dev(std::vector<float>(rep * D, 1.0f));
    jepa_repeat_add_pos_bwd(0, ddo, ddin, ddpos, N, rep, D);
    auto gi = host(ddin, N * D); auto gp = host(ddpos, rep * D);
    double e2 = 0;
    for (int k = 0; k < N; k++) for (int d = 0; d < D; d++) { double a = 0; for (int j = 0; j < rep; j++) a += dout[(k * rep + j) * D + d]; e2 = std::max(e2, fabs(a - gi[k * D + d])); }
    for (int j = 0; j < rep; j++) for (int d = 0; d < D; d++) { double a = 1.0; for (int k = 0; k < N; k++) a += dout[(k * rep + j) * D + d]; e2 = std::max(e2, fabs(a - gp[j * D + d])); }
    CHECK(e1 < 1e-6 && e2 < 1e-5, "repeat_add_pos err %g %g", e1, e2);
    printf("repeat_add_pos: fwd err %.1e, bwd err %.1e (dpos accumulates)\n", e1, e2);
}

void test_ce() {
    const int N = 37;
    std::vector<float> lg(N * 256);
    for (auto& v : lg) v = frand() * 3;
    std::vector<uint8_t> tgt(N), mask(N);
    for (int i = 0; i < N; i++) { tgt[i] = rand() % 256; mask[i] = (i % 5) != 0; }
    float* dl = dev(lg); uint8_t* dt = dev(tgt); uint8_t* dm = dev(mask);
    float* dg = dev(std::vector<float>(N * 256, 9.f)); float* ds = dev(std::vector<float>(2, 0.f)); float* dc = dev(std::vector<float>(1));
    jepa_masked_byte_ce(0, dl, dt, dm, dg, ds, dc, 2.0f, N);
    auto g = host(dg, N * 256); auto st = host(ds, 2);
    double tot = 0; int cnt = 0; double ge = 0;
    for (int i = 0; i < N; i++) {
        if (!mask[i]) { for (int c = 0; c < 256; c++) CHECK(g[i * 256 + c] == 0.f, "masked CE row grad"); continue; }
        cnt++;
    }
    for (int i = 0; i < N; i++) if (mask[i]) {
        double mx = -1e30; for (int c = 0; c < 256; c++) mx = std::max(mx, (double)lg[i * 256 + c]);
        double z = 0; for (int c = 0; c < 256; c++) z += exp(lg[i * 256 + c] - mx);
        tot += mx + log(z) - lg[i * 256 + tgt[i]];
        for (int c = 0; c < 256; c++) {
            double p = exp(lg[i * 256 + c] - mx) / z - (c == tgt[i]);
            ge = std::max(ge, fabs(2.0 / cnt * p - g[i * 256 + c]));
        }
    }
    CHECK(fabs(st[0] - tot) < 1e-3 && st[1] == cnt, "CE loss %f vs %f, count %f vs %d", st[0], tot, st[1], cnt);
    CHECK(ge < 1e-5, "CE grad err %g", ge);
    printf("masked_byte_ce: loss ok (%.3f nats/byte), grad err %.1e\n", tot / cnt, ge);
}

void test_sampler() {
    const int B = 4, L = 2048, K = 416, S = 4, T = 8;
    const int ctx_lo = 768, ctx_hi = 1024, n_min = 128, n_max = 1024, span_max = 128;
    std::vector<uint8_t> bytes(B * L);
    for (auto& v : bytes) v = 'a' + rand() % 26;
    bytes[0 * L + 1100] = 0xFF;            // row 0: separator after the context range
    bytes[1 * L + 900] = 0xFF;             // row 1: separator inside the context range
    bytes[2 * L + 1030] = 0xFF;            // row 2: separator just after contexts
    // synthetic chunk ends: online every 5-7 bytes, EMA every 4-8 bytes, last forced at L-1
    std::vector<int32_t> oe(B * K, 0), ee(B * K, 0), oc(B), ec(B);
    for (int b = 0; b < B; b++) {
        int k = 0, t = 0;
        while (true) { t += 5 + rand() % 3; if (t >= L - 1 || k >= K - 1) break; oe[b * K + k++] = t; }
        oe[b * K + k++] = L - 1; oc[b] = k;
        k = 0; t = 0;
        while (true) { t += 4 + rand() % 5; if (t >= L - 1 || k >= K - 1) break; ee[b * K + k++] = t; }
        ee[b * K + k++] = L - 1; ec[b] = k;
    }
    uint8_t* db = dev(bytes);
    int32_t* dsep = dev(std::vector<int32_t>(B * L));
    jepa_sep_prefix_count(0, db, dsep, B, L, 0xFF);
    auto sep = host(dsep, B * L);
    CHECK(sep[0 * L + 1099] == 0 && sep[0 * L + 1100] == 1 && sep[0 * L + 2047] == 1, "sep prefix count");
    int P = B * S * T, R = B * S;
    int32_t *pc = dev(std::vector<int32_t>(P)), *pt = dev(std::vector<int32_t>(P)), *pcp = dev(std::vector<int32_t>(P));
    uint8_t *pcv = dev(std::vector<uint8_t>(P)), *pv = dev(std::vector<uint8_t>(P));
    float* pn = dev(std::vector<float>(P));
    int32_t *cr = dev(std::vector<int32_t>(R)), *cb = dev(std::vector<int32_t>(R)), *ce = dev(std::vector<int32_t>(R)), *cs = dev(std::vector<int32_t>(R));
    uint8_t* cv = dev(std::vector<uint8_t>(R));
    float* vc = dev(std::vector<float>{77.f});
    int32_t *doe = dev(oe), *dee = dev(ee), *doc = dev(oc), *dec = dev(ec);
    jepa_sweep_sample_pairs(0, db, dsep, doe, doc, dee, dec, B, K, L, S, T, ctx_lo, ctx_hi, n_min, n_max, span_max, 0xFF, 12345u,
                            pc, pt, pcp, pcv, pn, pv, cr, cb, ce, cs, cv, vc);
    auto hpc = host(pc, P), hpt = host(pt, P), hpcp = host(pcp, P); auto hpcv = host(pcv, P), hpv = host(pv, P);
    auto hpn = host(pn, P); auto hcr = host(cr, R), hcb = host(cb, R), hce = host(ce, R), hcs = host(cs, R); auto hcv = host(cv, R);
    auto hvc = host(vc, 1);
    int nvalid = 0, ninvalid_sep = 0;
    double nmin_seen = 1e9, nmax_seen = 0;
    for (int c = 0; c < R; c++) {
        int b = c / S;
        CHECK(hcb[c] == b, "ctx_b");
        int k = hcr[c] - b * K;
        CHECK(k >= 0 && k < oc[b], "ctx row in range");
        int e = oe[b * K + k];
        CHECK(e == hce[c] && e >= ctx_lo && e <= ctx_hi, "ctx end %d in [lo,hi]", e);
        // decoder span: up to 128, stops right after a separator
        int span = std::min(span_max, L - 1 - e);
        for (int j = 1; j <= span; j++) if (bytes[b * L + e + j] == 0xFF) { span = j; break; }
        CHECK(hcs[c] == span, "ctx span %d vs %d (row %d e %d)", hcs[c], span, b, e);
        for (int j = 0; j < T; j++) {
            int p = c * T + j;
            CHECK(hpc[p] == hcr[c], "pair ctx row");
            int kq = hpt[p] - b * K;
            int q = ee[b * K + kq];
            bool crosses = false;
            if (hpv[p]) {
                for (int i = e + 1; i <= q; i++) crosses |= bytes[b * L + i] == 0xFF;
                CHECK(!crosses, "valid pair crosses a separator");
                CHECK(hpn[p] == (float)(q - e), "n_act == q - e");
                CHECK(q - e >= n_min, "n >= n_min");
                CHECK(kq == 0 || ee[b * K + kq - 1] - e < hpn[p], "target is the FIRST EMA chunk past e+n");
                nvalid++;
                nmin_seen = std::min(nmin_seen, (double)hpn[p]); nmax_seen = std::max(nmax_seen, (double)hpn[p]);
                if (hpcv[p]) {
                    int kc = hpcp[p] - b * K;
                    CHECK(ee[b * K + kc] <= e && (kc + 1 >= ec[b] || ee[b * K + kc + 1] > e), "copy row is the last EMA chunk <= e");
                }
            } else {
                ninvalid_sep++;
            }
        }
    }
    CHECK(hvc[0] == nvalid, "valid count %f vs %d", hvc[0], nvalid);
    printf("sampler: %d/%d pairs valid (%d masked), n in [%.0f, %.0f], all invariants checked\n", nvalid, P, ninvalid_sep, nmin_seen, nmax_seen);

    // span gather
    uint8_t* dt = dev(std::vector<uint8_t>(R * span_max)); uint8_t* dm = dev(std::vector<uint8_t>(R * span_max));
    jepa_gather_span_bytes(0, db, cb, ce, cs, cv, dt, dm, R, L, span_max);
    auto ht = host(dt, R * span_max); auto hm = host(dm, R * span_max);
    for (int r = 0; r < R; r++) for (int j = 0; j < span_max; j++) {
        bool on = hcv[r] && j < hcs[r];
        CHECK(hm[r * span_max + j] == on, "span mask");
        if (on) CHECK(ht[r * span_max + j] == bytes[hcb[r] * L + hce[r] + 1 + j], "span byte");
    }
    printf("gather_span_bytes: ok\n");
}

void test_gather_scatter() {
    const int Nsrc = 5, P = 4, D = 7;
    std::vector<float> src(Nsrc * D); for (auto& v : src) v = frand();
    std::vector<int32_t> idx = {3, 0, 3, -1}; std::vector<uint8_t> val = {1, 1, 0, 1};
    float* ds = dev(src); int32_t* di = dev(idx); uint8_t* dv = dev(val); float* dd = dev(std::vector<float>(P * D, 5.f));
    jepa_gather_rows(0, ds, di, dv, dd, P, D);
    auto g = host(dd, P * D);
    for (int d = 0; d < D; d++) {
        CHECK(g[0 * D + d] == src[3 * D + d] && g[1 * D + d] == src[d] && g[2 * D + d] == 0 && g[3 * D + d] == 0, "gather");
    }
    float* acc = dev(std::vector<float>(Nsrc * D, 0.f));
    jepa_scatter_add_rows(0, dd, di, dv, acc, P, D, 2.0f);
    auto a = host(acc, Nsrc * D);
    for (int d = 0; d < D; d++) CHECK(fabsf(a[3 * D + d] - 2 * src[3 * D + d]) < 1e-6 && fabsf(a[d] - 2 * src[d]) < 1e-6, "scatter");
    printf("gather/scatter rows: ok\n");
}

void test_horizon_sin() {
    const int P = 3, D = 16;
    std::vector<float> in(P * D, 0.f), n = {128, 129, 1024};
    float* di = dev(in); float* dn = dev(n); float* dout = dev(std::vector<float>(P * D));
    jepa_add_horizon_sin(0, di, dn, dout, P, D, 1.0f);
    auto o = host(dout, P * D);
    double d01 = 0, d02 = 0;
    for (int i = 0; i < D; i++) { d01 += fabs(o[i] - o[D + i]); d02 += fabs(o[i] - o[2 * D + i]); }
    CHECK(d01 > 1e-3 && d02 > d01, "horizon features distinguish n");
    printf("add_horizon_sin: |f(128)-f(129)|=%.3f |f(128)-f(1024)|=%.3f\n", d01, d02);
}

int main() {
    srand(7);
    test_ln_cos();
    test_ln_rows();
    test_repeat_pos();
    test_ce();
    test_sampler();
    test_gather_scatter();
    test_horizon_sin();
    cudaError_t e = cudaDeviceSynchronize();
    CHECK(e == cudaSuccess, "cuda error %s", cudaGetErrorString(e));
    printf(g_fail ? "\n%d CHECK(S) FAILED\n" : "\nALL CHECKS PASSED\n", g_fail);
    return g_fail != 0;
}
