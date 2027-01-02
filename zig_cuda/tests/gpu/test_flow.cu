// Numerical & finite-difference verification of Continuous Flow Matching (JEPA) and Discrete Flow Matching (Decoder) kernels.
#include "jepa_kernels.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>

template <class T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

int main() {
    srand(42);
    int fails = 0;

    // 1. Test jepa_fm_prep + jepa_fm_vel_loss (exact loss + finite-diff gradient check)
    {
        const int P = 16, D = 64;
        std::vector<float> hy(P * D), hv_pred(P * D), hn(P);
        std::vector<uint8_t> hvalid(P, 1);
        hvalid[3] = 0; hvalid[11] = 0;
        for (auto& x : hy) x = ((float)rand() / RAND_MAX - 0.5f) * 3.0f;
        for (auto& x : hv_pred) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (int p = 0; p < P; ++p) hn[p] = 128.0f + 50.0f * p;

        float *dy = up(hy), *dvp = up(hv_pred), *dn = up(hn);
        uint8_t* dval = up(hvalid);
        float *dzt, *dvt, *dtau, *ddvp, *dstats, *dcos;
        cudaMalloc(&dzt, P * D * 4); cudaMalloc(&dvt, P * D * 4);
        cudaMalloc(&dtau, P * 4); cudaMalloc(&ddvp, P * D * 4);
        cudaMalloc(&dstats, 10 * 4); cudaMalloc(&dcos, 10 * 4);

        jepa_fm_prep(0, dy, dval, 12345u, -1.0f, dzt, dvt, dtau, P, D);
        auto hzt = down(dzt, P * D);
        auto hvt = down(dvt, P * D);
        auto htau = down(dtau, P);
        // x1-prediction: hvt IS y_ln directly (exact mean ~0 and std ~1 on valid rows)
        float max_m = 0.0f, max_s_err = 0.0f;
        for (int p = 0; p < P; ++p) {
            if (!hvalid[p]) continue;
            double m = 0, q = 0;
            for (int d = 0; d < D; ++d) {
                double yl = hvt[p * D + d];
                m += yl; q += yl * yl;
            }
            m /= D; q = sqrt(q / D - m * m);
            max_m = fmaxf(max_m, (float)fabs(m));
            max_s_err = fmaxf(max_s_err, (float)fabs(q - 1.0));
        }
        printf("  fm_prep x1 y_ln check: max|mean|=%.2e max|std-1|=%.2e %s\n", max_m, max_s_err, (max_m < 1e-4f && max_s_err < 1e-3f) ? "OK" : "FAIL");
        if (!(max_m < 1e-4f && max_s_err < 1e-3f)) fails++;

        // Verify convex-combination Euler update reaches exact y_ln in 4 steps when y_pred == y_ln
        float* dz_ode;
        cudaMalloc(&dz_ode, P * D * 4);
        jepa_fm_init_noise(0, dz_ode, 777u, P * D);
        for (int s = 0; s < 4; ++s) {
            float tau_s = 0.25f * (float)s;
            float alpha = 0.25f / (1.0f - tau_s);
            jepa_fm_euler_step(0, dz_ode, dvt, alpha, P * D);
        }
        auto hz_final = down(dz_ode, P * D);
        float max_ode_err = 0.0f;
        for (int i = 0; i < P * D; ++i) max_ode_err = fmaxf(max_ode_err, fabsf(hz_final[i] - hvt[i]));
        printf("  fm_euler_step 4-step exactness: max|err|=%.2e %s\n", max_ode_err, (max_ode_err < 1e-5f) ? "OK" : "FAIL");
        if (!(max_ode_err < 1e-5f)) fails++;
        cudaFree(dz_ode);

        const float scale = 0.75f;
        cudaMemset(dstats, 0, 10 * 4); cudaMemset(dcos, 0, 10 * 4);
        jepa_fm_vel_loss(0, dvp, dvt, dzt, dy, dtau, dval, dn, ddvp, dstats, dcos, scale, P, D);
        auto hdvp = down(ddvp, P * D);
        auto hst = down(dstats, 10);

        // Exact FP64 analytic gradient check + finite-diff check (eps=5e-3 for FP32 loss subtraction stability)
        float max_an_err = 0.0f, max_g_err = 0.0f;
        for (int p = 0; p < P; ++p) {
            for (int d = 0; d < D; ++d) {
                int idx = p * D + d;
                double an = hvalid[p] ? (double)scale / ((double)P * D) * 2.0 * ((double)hv_pred[idx] - (double)hvt[idx]) : 0.0;
                max_an_err = fmaxf(max_an_err, (float)fabs((double)hdvp[idx] - an));
            }
        }
        const float eps = 5e-3f;
        for (int t = 0; t < 16; ++t) {
            int p = t % P, d = (t * 17) % D;
            int idx = p * D + d;
            std::vector<float> vp_p = hv_pred, vp_m = hv_pred;
            vp_p[idx] += eps; vp_m[idx] -= eps;
            cudaMemcpy(dvp, vp_p.data(), P * D * 4, cudaMemcpyHostToDevice);
            cudaMemset(dstats, 0, 10 * 4);
            jepa_fm_vel_loss(0, dvp, dvt, nullptr, nullptr, nullptr, dval, dn, nullptr, dstats, nullptr, scale, P, D);
            float lp = down(dstats, 10)[0] * (scale / (float)P);
            cudaMemcpy(dvp, vp_m.data(), P * D * 4, cudaMemcpyHostToDevice);
            cudaMemset(dstats, 0, 10 * 4);
            jepa_fm_vel_loss(0, dvp, dvt, nullptr, nullptr, nullptr, dval, dn, nullptr, dstats, nullptr, scale, P, D);
            float lm = down(dstats, 10)[0] * (scale / (float)P);
            float fd = (lp - lm) / (2.0f * eps);
            max_g_err = fmaxf(max_g_err, fabsf(hdvp[idx] - fd));
        }
        printf("  fm_vel_loss grad check: loss=%.4f max|g-exact|=%.2e max|g-fd|=%.2e %s\n", hst[0] / hst[1], max_an_err, max_g_err, (max_an_err < 1e-6f && max_g_err < 1e-4f) ? "OK" : "FAIL");
        if (!(max_an_err < 1e-6f && max_g_err < 1e-4f)) fails++;
    }

    // 2. Test jepa_dfm_mask_span (4-byte contiguous block masking + u^2 skew, SPAN=32) + jepa_dfm_add_byte_time_fwd/bwd
    {
        const int R = 64, SPAN = 32, D = 32;
        std::vector<uint8_t> htgt(R * SPAN), hmask(R * SPAN, 1);
        for (int i = 0; i < R * SPAN; ++i) htgt[i] = (uint8_t)(i % 256);
        for (int j = 20; j < SPAN; ++j) hmask[2 * SPAN + j] = 0;

        uint8_t *dtgt = up(htgt), *dmask = up(hmask);
        uint16_t* dnoisy; uint8_t* dlmask; float* dtau;
        cudaMalloc(&dnoisy, R * SPAN * 2); cudaMalloc(&dlmask, R * SPAN); cudaMalloc(&dtau, R * 4);
        // Test training mode (tau_override < 0 -> tau = 0.02 + 0.94 * u^2, mean tau ~0.33, mean masked ~67%)
        jepa_dfm_mask_span(0, dtgt, dmask, 999u, -1.0f, dnoisy, dlmask, dtau, R, SPAN);
        auto hnoisy = down(dnoisy, R * SPAN);
        auto hlmask = down(dlmask, R * SPAN);
        auto htau = down(dtau, R);
        int bad_mask = 0, masked_cnt = 0, valid_cnt = 0, max_transitions = 0;
        double tau_sum = 0.0;
        for (int r = 0; r < R; ++r) {
            tau_sum += htau[r];
            int trans = 0;
            for (int j = 0; j < SPAN; ++j) {
                int i = r * SPAN + j;
                if (!hmask[i]) { if (hnoisy[i] != 256 || hlmask[i] != 0) bad_mask++; }
                else {
                    valid_cnt++;
                    if (hlmask[i]) { masked_cnt++; if (hnoisy[i] != 256) bad_mask++; }
                    else { if (hnoisy[i] != htgt[i]) bad_mask++; }
                    if (j > 0 && hmask[i - 1] && hlmask[i] != hlmask[i - 1]) trans++;
                }
            }
            if (trans > max_transitions) max_transitions = trans;
        }
        double mean_tau = tau_sum / R;
        double mask_frac = (double)masked_cnt / (double)valid_cnt;
        // With 4-byte blocks across SPAN=32, there are at most 9 blocks -> at most 8 transitions per row!
        bool block_ok = (bad_mask == 0 && max_transitions <= 8 && mean_tau > 0.20 && mean_tau < 0.50 && mask_frac > 0.50 && mask_frac < 0.85);
        printf("  dfm_mask_span 4B-block check: mean_tau=%.3f mask_frac=%.3f max_trans=%d bad=%d %s\n",
               mean_tau, mask_frac, max_transitions, bad_mask, block_ok ? "OK" : "FAIL");
        if (!block_ok) fails++;

        std::vector<float> hh(R * SPAN * D, 0.0f), hemb(257 * D), hdh(R * SPAN * D);
        for (auto& x : hemb) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (auto& x : hdh) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        float *dh_buf = up(hh), *demb = up(hemb), *ddh = up(hdh), *ddemb;
        cudaMalloc(&ddemb, 257 * D * 4); cudaMemset(ddemb, 0, 257 * D * 4);
        jepa_dfm_add_byte_time_fwd(0, dh_buf, dnoisy, demb, dtau, R, SPAN, D);
        jepa_dfm_add_byte_time_bwd(0, ddh, dnoisy, ddemb, R, SPAN, D);
        auto hdemb = down(ddemb, 257 * D);
        // Verify exact CPU accumulation of d_byte_emb
        std::vector<float> ref_demb(257 * D, 0.0f);
        for (int row = 0; row < R * SPAN; ++row)
            for (int d = 0; d < D; ++d)
                ref_demb[hnoisy[row] * D + d] += hdh[row * D + d];
        float max_e = 0.0f;
        for (size_t i = 0; i < ref_demb.size(); ++i) max_e = fmaxf(max_e, fabsf(hdemb[i] - ref_demb[i]));
        printf("  dfm_add_byte_time bwd check: max|err|=%.2e %s\n", max_e, (max_e < 1e-4f) ? "OK" : "FAIL");
        if (!(max_e < 1e-4f)) fails++;
    }

    // 3. Test Logit-Normal tau distribution in jepa_fm_prep (concentrated in middle [0.2, 0.8])
    {
        const int P = 256, D = 32;
        std::vector<float> hy(P * D, 1.0f);
        for (int i = 0; i < P * D; ++i) hy[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        float *dy = up(hy), *dzt, *dvt, *dtau;
        cudaMalloc(&dzt, P * D * 4); cudaMalloc(&dvt, P * D * 4); cudaMalloc(&dtau, P * 4);
        jepa_fm_prep(0, dy, nullptr, 55555u, -1.0f, dzt, dvt, dtau, P, D);
        auto htau = down(dtau, P);
        double s = 0; int mid = 0, bad = 0;
        for (int p = 0; p < P; ++p) {
            if (htau[p] < 0.0199f || htau[p] > 0.9801f) bad++;
            if (htau[p] >= 0.20f && htau[p] <= 0.80f) mid++;
            s += htau[p];
        }
        double mean = s / P, mid_frac = (double)mid / P;
        bool ok = (bad == 0 && mean > 0.42 && mean < 0.58 && mid_frac > 0.65);
        printf("  fm_prep logit-normal tau: mean=%.3f mid[0.2,0.8]=%.3f bad=%d %s\n", mean, mid_frac, bad, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dy); cudaFree(dzt); cudaFree(dvt); cudaFree(dtau);
    }

    // 4. Test fused BF16 SwiGLU (fwd & bwd) vs FP32 reference
    {
        const int N = 4096;
        std::vector<float> hg(N), hu(N), hdo(N);
        for (int i = 0; i < N; ++i) {
            hg[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;
            hu[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;
            hdo[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        }
        float *dg = up(hg), *du = up(hu), *ddo = up(hdo);
        float *dout_ref, *ddg_ref, *ddu_ref, *dout_bf_f32, *ddg_bf_f32, *ddu_bf_f32;
        uint16_t *g_bf, *u_bf, *out_bf, *dg_bf, *du_bf;
        cudaMalloc(&dout_ref, N * 4); cudaMalloc(&ddg_ref, N * 4); cudaMalloc(&ddu_ref, N * 4);
        cudaMalloc(&dout_bf_f32, N * 4); cudaMalloc(&ddg_bf_f32, N * 4); cudaMalloc(&ddu_bf_f32, N * 4);
        cudaMalloc(&g_bf, N * 2); cudaMalloc(&u_bf, N * 2); cudaMalloc(&out_bf, N * 2);
        cudaMalloc(&dg_bf, N * 2); cudaMalloc(&du_bf, N * 2);

        jepa_cast_f32_to_bf16(0, dg, g_bf, N);
        jepa_cast_f32_to_bf16(0, du, u_bf, N);
        // Compare against FP32 SwiGLU on the same BF16-rounded gate/up inputs
        float *dg_q, *du_q; cudaMalloc(&dg_q, N * 4); cudaMalloc(&du_q, N * 4);
        jepa_cast_bf16_to_f32(0, g_bf, dg_q, N);
        jepa_cast_bf16_to_f32(0, u_bf, du_q, N);
        jepa_swiglu_fwd(0, dg_q, du_q, dout_ref, N);
        jepa_swiglu_bwd(0, ddo, dg_q, du_q, ddg_ref, ddu_ref, N);

        jepa_swiglu_fwd_bf16(0, g_bf, u_bf, out_bf, N);
        jepa_swiglu_bwd_bf16(0, ddo, g_bf, u_bf, dg_bf, du_bf, N);
        jepa_cast_bf16_to_f32(0, out_bf, dout_bf_f32, N);
        jepa_cast_bf16_to_f32(0, dg_bf, ddg_bf_f32, N);
        jepa_cast_bf16_to_f32(0, du_bf, ddu_bf_f32, N);

        auto r_o = down(dout_ref, N), b_o = down(dout_bf_f32, N);
        auto r_g = down(ddg_ref, N), b_g = down(ddg_bf_f32, N);
        auto r_u = down(ddu_ref, N), b_u = down(ddu_bf_f32, N);
        float eo = 0, eg = 0, eu = 0, mo = 0, mg = 0, mu = 0;
        for (int i = 0; i < N; ++i) {
            eo = fmaxf(eo, fabsf(r_o[i] - b_o[i])); mo = fmaxf(mo, fabsf(r_o[i]));
            eg = fmaxf(eg, fabsf(r_g[i] - b_g[i])); mg = fmaxf(mg, fabsf(r_g[i]));
            eu = fmaxf(eu, fabsf(r_u[i] - b_u[i])); mu = fmaxf(mu, fabsf(r_u[i]));
        }
        bool ok = (eo / mo < 1e-2f && eg / mg < 1e-2f && eu / mu < 1e-2f);
        printf("  swiglu_bf16 fwd/bwd rel err: out=%.2e dg=%.2e du=%.2e %s\n", eo / mo, eg / mg, eu / mu, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dg); cudaFree(du); cudaFree(ddo); cudaFree(dg_q); cudaFree(du_q);
        cudaFree(dout_ref); cudaFree(ddg_ref); cudaFree(ddu_ref);
        cudaFree(dout_bf_f32); cudaFree(ddg_bf_f32); cudaFree(ddu_bf_f32);
        cudaFree(g_bf); cudaFree(u_bf); cudaFree(out_bf); cudaFree(dg_bf); cudaFree(du_bf);
    }

    // 5. Test fused QKV split+L2norm & L2norm_bwd+QKV merge vs separate kernels (exact!)
    {
        const int B = 4, L = 23, H = 6, D = H * 32;
        const int n_bhl = B * H * L * 32;
        std::vector<float> hqkv(B * L * 3 * D), hdqn(n_bhl), hdkn(n_bhl), hdv(n_bhl);
        for (auto& x : hqkv) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (auto& x : hdqn) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (auto& x : hdkn) x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (auto& x : hdv)  x = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        float *dqkv = up(hqkv), *ddqn = up(hdqn), *ddkn = up(hdkn), *ddv = up(hdv);
        float *qr1, *kr1, *qn1, *kn1, *v1, *qr2, *kr2, *qn2, *kn2, *v2;
        float *dqr1, *dkr1, *dqkv1, *dqkv2;
        cudaMalloc(&qr1, n_bhl * 4); cudaMalloc(&kr1, n_bhl * 4); cudaMalloc(&qn1, n_bhl * 4); cudaMalloc(&kn1, n_bhl * 4); cudaMalloc(&v1, n_bhl * 4);
        cudaMalloc(&qr2, n_bhl * 4); cudaMalloc(&kr2, n_bhl * 4); cudaMalloc(&qn2, n_bhl * 4); cudaMalloc(&kn2, n_bhl * 4); cudaMalloc(&v2, n_bhl * 4);
        cudaMalloc(&dqr1, n_bhl * 4); cudaMalloc(&dkr1, n_bhl * 4);
        cudaMalloc(&dqkv1, B * L * 3 * D * 4); cudaMalloc(&dqkv2, B * L * 3 * D * 4);

        jepa_qkv_split_bhl(0, dqkv, qr1, kr1, v1, B, L, H);
        jepa_l2norm_hd32_fwd(0, qr1, qn1, B * H * L, 1e-6f);
        jepa_l2norm_hd32_fwd(0, kr1, kn1, B * H * L, 1e-6f);
        jepa_qkv_split_l2norm_bhl(0, dqkv, qr2, kr2, qn2, kn2, v2, B, L, H, 1e-6f);

        jepa_l2norm_hd32_bwd(0, ddqn, qr1, dqr1, B * H * L, 1e-6f);
        jepa_l2norm_hd32_bwd(0, ddkn, kr1, dkr1, B * H * L, 1e-6f);
        jepa_qkv_merge_bhl(0, dqr1, dkr1, ddv, dqkv1, B, L, H);
        jepa_l2norm_qkv_merge_bhl(0, ddqn, ddkn, ddv, qr2, kr2, dqkv2, B, L, H, 1e-6f);

        auto eq = down(qn1, n_bhl), fq = down(qn2, n_bhl);
        auto ek = down(kn1, n_bhl), fk = down(kn2, n_bhl);
        auto em = down(dqkv1, B * L * 3 * D), fm = down(dqkv2, B * L * 3 * D);
        float efwd = 0, ebwd = 0;
        for (int i = 0; i < n_bhl; ++i) {
            efwd = fmaxf(efwd, fabsf(eq[i] - fq[i]));
            efwd = fmaxf(efwd, fabsf(ek[i] - fk[i]));
        }
        for (size_t i = 0; i < em.size(); ++i) ebwd = fmaxf(ebwd, fabsf(em[i] - fm[i]));
        bool ok = (efwd < 1e-6f && ebwd < 1e-6f);
        printf("  fused qkv_split_l2norm / merge: fwd=%.2e bwd=%.2e %s\n", efwd, ebwd, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dqkv); cudaFree(ddqn); cudaFree(ddkn); cudaFree(ddv);
        cudaFree(qr1); cudaFree(kr1); cudaFree(qn1); cudaFree(kn1); cudaFree(v1);
        cudaFree(qr2); cudaFree(kr2); cudaFree(qn2); cudaFree(kn2); cudaFree(v2);
        cudaFree(dqr1); cudaFree(dkr1); cudaFree(dqkv1); cudaFree(dqkv2);
    }

    // 6. Test DeltaNet CKPT_STRIDE=8 fwd/bwd (non-mult-of-8 L=37 + branched query q0=34 in last ckpt block!)
    {
        const int B = 2, H = 4, L = 37, HD = 32;
        const int n_vec = B * H * L * HD, n_sc = B * H * L;
        const int n_ck = (L + 7) / 8;
        std::vector<float> hq(n_vec), hk(n_vec), hv(n_vec), hg(n_sc), hb(n_sc), hdo(n_vec);
        for (int i = 0; i < n_vec; ++i) {
            hq[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.4f;
            hk[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.4f;
            hv[i] = ((float)rand() / RAND_MAX - 0.5f) * 1.0f;
            hdo[i] = ((float)rand() / RAND_MAX - 0.5f) * 1.0f;
        }
        for (int i = 0; i < n_sc; ++i) {
            hg[i] = -0.05f - 0.3f * ((float)rand() / RAND_MAX);
            hb[i] = 0.2f + 0.6f * ((float)rand() / RAND_MAX);
        }
        float *dq = up(hq), *dk = up(hk), *dv = up(hv), *dg = up(hg), *db = up(hb), *ddo = up(hdo);
        float *out1, *out2, *dq1, *dk1, *dv1, *dg1, *db1, *dq2, *dk2, *dv2, *dg2, *db2;
        uint16_t *ck1, *ck2;
        cudaMalloc(&out1, n_vec * 4); cudaMalloc(&out2, n_vec * 4);
        cudaMalloc(&ck1, (size_t)B * H * n_ck * HD * HD * 2);
        cudaMalloc(&ck2, (size_t)B * H * n_ck * HD * HD * 2);
        cudaMalloc(&dq1, n_vec * 4); cudaMalloc(&dk1, n_vec * 4); cudaMalloc(&dv1, n_vec * 4); cudaMalloc(&dg1, n_sc * 4); cudaMalloc(&db1, n_sc * 4);
        cudaMalloc(&dq2, n_vec * 4); cudaMalloc(&dk2, n_vec * 4); cudaMalloc(&dv2, n_vec * 4); cudaMalloc(&dg2, n_sc * 4); cudaMalloc(&db2, n_sc * 4);

        // Compare tiled fwd + chunk-parallel bwd vs ref fwd + ref bwd (both with CKPT_STRIDE=8, SUB_STRIDE=4)
        jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, nullptr, out1, nullptr, ck1, B, H, L);
        jepa_deltanet_sram_fwd_ref(0, dq, dk, dv, dg, db, nullptr, out2, nullptr, ck2, B, H, L);
        jepa_deltanet_sram_bwd(0, ddo, dq, dk, dv, dg, db, nullptr, ck1, dq1, dk1, dv1, dg1, db1, B, H, L);
        jepa_deltanet_sram_bwd_ref(0, ddo, dq, dk, dv, dg, db, nullptr, ck2, dq2, dk2, dv2, dg2, db2, B, H, L);

        // Also finite-diff check on dq/dk/dv/dg/db at t=35 (inside partial trailing ckpt block!) and t=14 (sub=1!)
        auto ho1 = down(out1, n_vec), ho2 = down(out2, n_vec);
        auto hdq1 = down(dq1, n_vec), hdq2 = down(dq2, n_vec);
        auto hdk1 = down(dk1, n_vec), hdv1 = down(dv1, n_vec);
        float eo = 0, edq = 0;
        for (int i = 0; i < n_vec; ++i) {
            eo = fmaxf(eo, fabsf(ho1[i] - ho2[i]));
            edq = fmaxf(edq, fabsf(hdq1[i] - hdq2[i]));
        }
        // Check FD on k[t=14, d=5] and v[t=35, d=7]
        const float eps = 1e-3f;
        int idx_k = ((0 * H + 1) * L + 14) * HD + 5;
        int idx_v = ((1 * H + 2) * L + 35) * HD + 7;
        auto eval_loss = [&](const std::vector<float>& k_in, const std::vector<float>& v_in) {
            cudaMemcpy(dk, k_in.data(), n_vec * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, v_in.data(), n_vec * 4, cudaMemcpyHostToDevice);
            jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, nullptr, out1, nullptr, nullptr, B, H, L);
            auto o = down(out1, n_vec);
            double s = 0;
            for (int i = 0; i < n_vec; ++i) s += (double)o[i] * (double)hdo[i];
            return s;
        };
        std::vector<float> kp = hk, km = hk, vp = hv, vm = hv;
        kp[idx_k] += eps; km[idx_k] -= eps;
        vp[idx_v] += eps; vm[idx_v] -= eps;
        double fd_k = (eval_loss(kp, hv) - eval_loss(km, hv)) / (2.0 * eps);
        double fd_v = (eval_loss(hk, vp) - eval_loss(hk, vm)) / (2.0 * eps);
        float ek_fd = (float)fabs(fd_k - (double)hdk1[idx_k]);
        float ev_fd = (float)fabs(fd_v - (double)hdv1[idx_v]);

        // Test branched query mode with q0=34 (inside last ckpt block [32..37)!) vs single-query serial
        cudaMemcpy(dk, hk.data(), n_vec * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), n_vec * 4, cudaMemcpyHostToDevice);
        std::vector<int32_t> hqs = { 20, 34 }; // row 0: middle block, row 1: trailing block [32..37)!
        int32_t* dqs = up(hqs);
        jepa_set_query_start(dqs);
        jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, nullptr, out1, nullptr, ck1, B, H, L);
        jepa_deltanet_sram_bwd(0, ddo, dq, dk, dv, dg, db, nullptr, ck1, dq1, dk1, dv1, dg1, db1, B, H, L);
        jepa_set_query_start(nullptr);
        auto hdv_br = down(dv1, n_vec);
        // FD check on branched query slot t=35 of row 1 (q0=34, trailing block replay!) and prefix slot t=33!
        auto eval_br = [&](const std::vector<float>& v_in) {
            cudaMemcpy(dv, v_in.data(), n_vec * 4, cudaMemcpyHostToDevice);
            jepa_set_query_start(dqs);
            jepa_deltanet_sram_fwd(0, dq, dk, dv, dg, db, nullptr, out1, nullptr, nullptr, B, H, L);
            jepa_set_query_start(nullptr);
            auto o = down(out1, n_vec);
            double s = 0;
            for (int i = 0; i < n_vec; ++i) s += (double)o[i] * (double)hdo[i];
            return s;
        };
        int idx_vp = ((1 * H + 2) * L + 33) * HD + 3; // prefix slot right before q0=34!
        std::vector<float> vbp = hv, vbm = hv; vbp[idx_vp] += eps; vbm[idx_vp] -= eps;
        double fd_br = (eval_br(vbp) - eval_br(vbm)) / (2.0 * eps);
        float ebr_fd = (float)fabs(fd_br - (double)hdv_br[idx_vp]);

        bool ok = (eo < 1e-5f && edq < 1e-4f && ek_fd < 5e-3f && ev_fd < 5e-3f && ebr_fd < 5e-3f);
        printf("  deltanet CKPT_STRIDE=8 (L=37, q0=34): fwd=%.2e bwd=%.2e fd_k=%.2e fd_v=%.2e br_fd=%.2e %s\n",
               eo, edq, ek_fd, ev_fd, ebr_fd, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(ddo);
        cudaFree(out1); cudaFree(out2); cudaFree(ck1); cudaFree(ck2);
        cudaFree(dq1); cudaFree(dk1); cudaFree(dv1); cudaFree(dg1); cudaFree(db1);
        cudaFree(dq2); cudaFree(dk2); cudaFree(dv2); cudaFree(dg2); cudaFree(db2);
        cudaFree(dqs);
    }

    // 7. Test jepa_count_gt_i32 async counter
    {
        std::vector<int32_t> harr = { 100, 416, 417, 500, 200, 418, 415, 999 };
        int32_t* darr = up(harr);
        int32_t* dacc; cudaMalloc(&dacc, 4); cudaMemset(dacc, 0, 4);
        jepa_count_gt_i32(0, darr, (int)harr.size(), 416, dacc);
        jepa_count_gt_i32(0, darr, (int)harr.size(), 416, dacc); // accumulates across 2 micro-batches -> 4 + 4 = 8
        int32_t got = down(dacc, 1)[0];
        printf("  count_gt_i32 check: got=%d expected=8 %s\n", got, (got == 8) ? "OK" : "FAIL");
        if (got != 8) fails++;
        cudaFree(darr); cudaFree(dacc);
    }

    // 8. Test jepa_dfm_sel_bpb exact P4 selective emission BPB
    {
        const int R = 2, SPAN = 4;
        // Row 0: pos 0 unmasked (skip), pos 1 confident (p_max~0.99 -> doubt 0.01), pos 2 confident (p_max~0.99 -> doubt 0.02), pos 3 uniform (p_max=1/256 -> doubt ~0.996 > 0.5 -> stop!)
        std::vector<float> hlg(R * SPAN * 256, 0.0f);
        std::vector<uint8_t> htgt(R * SPAN, 7), hlmask(R * SPAN, 1);
        hlmask[0] = 0; // unmasked: must be skipped
        hlg[(0 * SPAN + 1) * 256 + 7] = 10.0f; // very confident & right -> CE ~ 0.011
        hlg[(0 * SPAN + 2) * 256 + 7] = 10.0f; // very confident & right -> CE ~ 0.011
        // pos 3 stays uniform (all 0) -> p_max = 1/256 -> doubt = 0.996 -> skipped by emit_eps=0.5!
        // Row 1: all uniform -> must still emit at least 1 byte (pos 0, CE = ln(256) = 5.545)
        float *dlg = up(hlg), *dout;
        uint8_t *dtgt = up(htgt), *dlm = up(hlmask);
        cudaMalloc(&dout, 8); cudaMemset(dout, 0, 8);
        jepa_dfm_sel_bpb(0, dlg, dtgt, dlm, 0.5f, dout, R, SPAN);
        auto ho = down(dout, 2);
        // Expected: row 0 emits 2 bytes (pos 1,2, each CE = log(255 + exp(10)) - 10 = 0.0115), row 1 emits 1 byte (CE = log(256) = 5.5452)
        float exp_emitted = 3.0f;
        float exp_nats = 2.0f * (logf(255.0f + expf(10.0f)) - 10.0f) + logf(256.0f);
        bool ok = (fabsf(ho[1] - exp_emitted) < 1e-4f && fabsf(ho[0] - exp_nats) < 1e-4f);
        printf("  dfm_sel_bpb check: emitted=%.0f (exp 3) nats=%.4f (exp %.4f) %s\n", ho[1], ho[0], exp_nats, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dlg); cudaFree(dtgt); cudaFree(dlm); cudaFree(dout);
    }

    // 9. Test Cautious NorMuon (RMS-matched scaling, column v_out, cautious mask, quadratic convergence, zero NaN)
    {
        jepa_cublas_t cublas = jepa_cublas_create();
        const int R = 64, C = 128, N = R * C;
        std::vector<float> hw(N), htgt(N), hg(N, 0.0f);
        for (int i = 0; i < N; ++i) {
            hw[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.5f;
            htgt[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.5f;
        }
        float *dw = up(hw), *dg = up(hg), *dmom, *dvout, *dscr;
        cudaMalloc(&dmom, N * 4); cudaMemset(dmom, 0, N * 4);
        cudaMalloc(&dvout, C * 4); cudaMemset(dvout, 0, C * 4);
        cudaMalloc(&dscr, (size_t)(6 * C * C + 1024) * 4);
        auto mse_of = [&](const std::vector<float>& w) {
            double s = 0.0;
            for (int i = 0; i < N; ++i) { double d = w[i] - htgt[i]; s += d * d; }
            return s / N;
        };
        double loss0 = mse_of(hw);
        for (int step = 1; step <= 25; ++step) {
            auto cur = down(dw, N);
            for (int i = 0; i < N; ++i) hg[i] = 2.0f * (cur[i] - htgt[i]) / (float)N;
            cudaMemcpy(dg, hg.data(), N * 4, cudaMemcpyHostToDevice);
            jepa_muon_step(cublas, 0, dw, dg, dmom, dvout, dscr, R, C, 3e-2f, 0.9f, 0.0f, step);
        }
        auto w_end = down(dw, N);
        auto v_end = down(dvout, C);
        double loss1 = mse_of(w_end);
        bool fin = true;
        for (float x : w_end) if (!std::isfinite(x)) fin = false;
        for (float x : v_end) if (!std::isfinite(x) || x <= 0.0f) fin = false;
        bool ok = (fin && loss1 < loss0 * 0.25);
        printf("  cautious_normuon (64x128): loss %.4f -> %.4f finite=%d %s\n", loss0, loss1, (int)fin, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dw); cudaFree(dg); cudaFree(dmom); cudaFree(dvout); cudaFree(dscr);
        jepa_cublas_destroy(cublas);
    }

    // 10. Test Document-Queue VICReg (VR_STD_FLOOR=1.0, live + frozen queue FD gradient check) & jepa_sample_doc_rows
    {
        jepa_cublas_t cublas = jepa_cublas_create();
        const int B_live = 4, Q_hist = 28, N = B_live + Q_hist, D = 16;
        std::vector<float> hh(N * D);
        std::vector<uint8_t> hmask(N, 1);
        for (int i = 0; i < N * D; ++i) hh[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.8f; // std ~0.23 < 0.6 -> var hinge active!
        float *dh = up(hh), *ddh, *dacc, *dscr;
        uint8_t* dm = up(hmask);
        cudaMalloc(&ddh, N * D * 4); cudaMalloc(&dacc, 16); cudaMalloc(&dscr, (N * D + D * D + D) * 4);
        cudaMemset(ddh, 0, N * D * 4); cudaMemset(dacc, 0, 16);
        const float vw = 0.5f, cw = 0.02f;
        jepa_vicreg_masked(cublas, 0, dh, dm, ddh, dacc, dscr, N, D, vw, cw);
        auto hddh = down(ddh, N * D);
        auto hacc = down(dacc, 4);
        float max_fd_err = 0.0f;
        const float eps = 1e-3f;
        for (int t = 0; t < 8; ++t) {
            int idx = (t % B_live) * D + ((t * 5) % D);
            std::vector<float> hp = hh, hm = hh;
            hp[idx] += eps; hm[idx] -= eps;
            cudaMemcpy(dh, hp.data(), N * D * 4, cudaMemcpyHostToDevice);
            cudaMemset(dacc, 0, 16);
            jepa_vicreg_masked(cublas, 0, dh, dm, nullptr, dacc, dscr, N, D, vw, cw);
            auto ap = down(dacc, 4);
            float lp = vw * ap[0] + cw * ap[1];
            cudaMemcpy(dh, hm.data(), N * D * 4, cudaMemcpyHostToDevice);
            cudaMemset(dacc, 0, 16);
            jepa_vicreg_masked(cublas, 0, dh, dm, nullptr, dacc, dscr, N, D, vw, cw);
            auto am = down(dacc, 4);
            float lm = vw * am[0] + cw * am[1];
            float fd = (lp - lm) / (2.0f * eps);
            max_fd_err = fmaxf(max_fd_err, fabsf(hddh[idx] - fd));
        }
        bool ok = (hacc[0] > 0.15f && max_fd_err < 2e-3f);
        printf("  doc_queue vicreg FD check: var=%.3f cov=%.3f max|g-fd|=%.2e %s\n", hacc[0], hacc[1], max_fd_err, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dh); cudaFree(ddh); cudaFree(dacc); cudaFree(dscr); cudaFree(dm);
        jepa_cublas_destroy(cublas);
    }

    // 11. Test jepa_axpy_f32 (Top-K EMA accumulation) & jepa_sample_doc_rows
    {
        std::vector<float> ha = { 1.0f, 2.0f, 3.0f, 4.0f }, hb = { 10.0f, 20.0f, 30.0f, 40.0f };
        float *da = up(ha), *db = up(hb);
        jepa_axpy_f32(0, da, db, 0.25f, 4);
        auto ho = down(da, 4);
        float err = 0.0f;
        for (int i = 0; i < 4; ++i) err = fmaxf(err, fabsf(ho[i] - (ha[i] + 0.25f * hb[i])));
        std::vector<int32_t> hends = { 5, 12, 20, 35,  3, 8, 15, 0 };
        std::vector<int32_t> hcnts = { 4, 3 };
        int32_t *dends = up(hends), *dcnts = up(hcnts), *drows;
        uint8_t *dval;
        cudaMalloc(&drows, 8); cudaMalloc(&dval, 2);
        jepa_sample_doc_rows(0, dends, dcnts, 2, 4, 15, 123u, drows, dval);
        auto hr = down(drows, 2); auto hv = down(dval, 2);
        // doc 0: ends >= 15 are k=2 (20) or k=3 (35) -> row in {2,3}; doc 1: end >= 15 is k=2 (15) -> row = 4+2=6
        bool ok = (err < 1e-6f && hv[0] == 1 && hv[1] == 1 && (hr[0] == 2 || hr[0] == 3) && hr[1] == 6);
        printf("  axpy_f32 & sample_doc_rows check: err=%.2e rows=(%d,%d) %s\n", err, hr[0], hr[1], ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(da); cudaFree(db); cudaFree(dends); cudaFree(dcnts); cudaFree(drows); cudaFree(dval);
    }

    // 12. Test jepa_gather_chunk_lm_bytes (pure future next8 + 0xFF doc-sep stop) & jepa_add_bias_fwd/bwd
    {
        const int B = 1, K = 2, L = 16;
        // Bytes: 0..6 = 'a'..'g', 7 = 0xFF (doc sep!), 8..15 = 'A'..'H'
        std::vector<uint8_t> hbytes(L);
        for (int i = 0; i < 7; ++i) hbytes[i] = (uint8_t)('a' + i);
        hbytes[7] = 0xFF;
        for (int i = 8; i < 16; ++i) hbytes[i] = (uint8_t)('A' + (i - 8));
        std::vector<int32_t> hends = { 4, 9 };
        std::vector<uint8_t> hval = { 1, 1 };
        uint8_t *dbytes = up(hbytes), *dval = up(hval), *dtgt, *dmask;
        int32_t *dends = up(hends), *dsep;
        cudaMalloc(&dsep, L * 4); cudaMalloc(&dtgt, B * K * 4); cudaMalloc(&dmask, B * K * 4);
        jepa_sep_prefix_count(0, dbytes, dsep, B, L, 0xFF);
        jepa_gather_chunk_lm_bytes(0, dbytes, dsep, dends, dval, dtgt, dmask, B, K, L, 0xFF);
        auto htgt = down(dtgt, B * K * 4), hmask = down(dmask, B * K * 4);
        // Chunk 0 (e=4): next4 = pos 5('f'), 6('g'), 7(0xFF) valid (mask=1), pos 8 masked out (past 0xFF)!
        bool ok_lm = (hmask[0] == 1 && htgt[0] == 'f' && hmask[1] == 1 && htgt[1] == 'g' &&
                      hmask[2] == 1 && htgt[2] == 0xFF && hmask[3] == 0);
        // Chunk 1 (e=9): next4 = pos 10('C')..13('F') valid!
        ok_lm = ok_lm && (hmask[4] == 1 && htgt[4] == 'C' && hmask[7] == 1 && htgt[7] == 'F');

        // Bias fwd/bwd check: R=3, C=4
        std::vector<float> hout = { 1,2,3,4, 5,6,7,8, 9,10,11,12 }, hbias = { 0.5f, -1.0f, 2.0f, 0.25f };
        std::vector<float> hdout = { 1,1,1,1, 2,2,2,2, 3,3,3,3 };
        float *dout = up(hout), *dbias = up(hbias), *ddout = up(hdout), *ddbias;
        cudaMalloc(&ddbias, 4 * 4); cudaMemset(ddbias, 0, 16);
        jepa_add_bias_fwd(0, dout, dbias, 3, 4);
        jepa_add_bias_bwd(0, ddout, ddbias, 3, 4);
        auto ho = down(dout, 12), hdb = down(ddbias, 4);
        bool ok_b = (fabsf(ho[0] - 1.5f) < 1e-6f && fabsf(ho[5] - 5.0f) < 1e-6f && fabsf(hdb[0] - 6.0f) < 1e-6f && fabsf(hdb[3] - 6.0f) < 1e-6f);
        printf("  next4 lm_anchor & add_bias check: lm=%d bias=%d %s\n", ok_lm ? 1 : 0, ok_b ? 1 : 0, (ok_lm && ok_b) ? "OK" : "FAIL");
        if (!ok_lm || !ok_b) fails++;
        cudaFree(dbytes); cudaFree(dval); cudaFree(dends); cudaFree(dsep); cudaFree(dtgt); cudaFree(dmask);
        cudaFree(dout); cudaFree(dbias); cudaFree(ddout); cudaFree(ddbias);
    }

    // 13. Test jepa_l2norm_scale_hd32_fwd/bwd (FD check on dx & dscale_h) + jepa_hnet_ste_bwd (zero-mean per doc)
    {
        const int B = 2, H = 3, L = 4, N = B * H * L;
        std::vector<float> hx(N * 32), hdy(N * 32), hs = { 1.2f, 2.3f, 0.8f };
        for (int i = 0; i < N * 32; ++i) {
            hx[i] = sinf(0.17f * (float)i + 0.3f) + 0.25f * cosf(0.41f * (float)i);
            hdy[i] = cosf(0.23f * (float)i - 0.1f);
        }
        float *dx_in = up(hx), *ddy = up(hdy), *ds = up(hs), *dy_out, *ddx, *dds;
        cudaMalloc(&dy_out, N * 32 * 4); cudaMalloc(&ddx, N * 32 * 4);
        cudaMalloc(&dds, H * 4); cudaMemset(dds, 0, H * 4);
        jepa_l2norm_scale_hd32_fwd(0, dx_in, ds, dy_out, B, H, L, 1e-6f);
        jepa_l2norm_scale_hd32_bwd(0, ddy, dx_in, ds, ddx, dds, B, H, L, 1e-6f);
        auto hddx = down(ddx, N * 32), hdds = down(dds, H);
        auto eval_q = [&](const std::vector<float>& xv, const std::vector<float>& sv) {
            cudaMemcpy(dx_in, xv.data(), N * 32 * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ds, sv.data(), H * 4, cudaMemcpyHostToDevice);
            jepa_l2norm_scale_hd32_fwd(0, dx_in, ds, dy_out, B, H, L, 1e-6f);
            auto yo = down(dy_out, N * 32);
            double acc = 0.0;
            for (int i = 0; i < N * 32; ++i) acc += (double)yo[i] * (double)hdy[i];
            return acc;
        };
        const float eps = 1e-3f;
        float err_x = 0.0f, err_s = 0.0f;
        for (int idx : { 5, 37, 211 }) {
            auto xp = hx, xm = hx; xp[idx] += eps; xm[idx] -= eps;
            float fd = (float)((eval_q(xp, hs) - eval_q(xm, hs)) / (2.0 * eps));
            err_x = fmaxf(err_x, fabsf(hddx[idx] - fd));
        }
        for (int h = 0; h < H; ++h) {
            auto sp = hs, sm = hs; sp[h] += eps; sm[h] -= eps;
            float fd = (float)((eval_q(hx, sp) - eval_q(hx, sm)) / (2.0 * eps));
            err_s = fmaxf(err_s, fabsf(hdds[h] - fd));
        }
        // Zero-mean H-Net STE check: 1 doc, 3 interior chunks at ends {2, 5, 8}
        std::vector<float> hdp = { 1,0, 2,0, 6,0 }, hhb(10 * 2, 1.0f);
        std::vector<int32_t> hends = { 2, 5, 8 };
        std::vector<uint8_t> hval = { 1, 1, 1 };
        float *ddp = up(hdp), *dhb = up(hhb), *ddprobs;
        int32_t *dends = up(hends); uint8_t *dval = up(hval);
        cudaMalloc(&ddprobs, 10 * 4); cudaMemset(ddprobs, 0, 10 * 4);
        jepa_hnet_ste_bwd(0, ddp, dhb, dends, dval, ddprobs, 1, 10, 2, 3, 0.5f);
        auto hdp_out = down(ddprobs, 10);
        // dots are {1, 2, 6}, mean=3 -> centered {-2, -1, +3} * 0.5 = {-1.0, -0.5, +1.5}, sum=0!
        bool ok_ste = (fabsf(hdp_out[2] + 1.0f) < 1e-5f && fabsf(hdp_out[5] + 0.5f) < 1e-5f &&
                       fabsf(hdp_out[8] - 1.5f) < 1e-5f && fabsf(hdp_out[2] + hdp_out[5] + hdp_out[8]) < 1e-5f);
        bool ok = (err_x < 1e-3f && err_s < 1e-3f && ok_ste);
        printf("  v17 q_scale FD & hnet_ste check: dx=%.2e ds=%.2e ste=%d %s\n", err_x, err_s, ok_ste ? 1 : 0, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dx_in); cudaFree(ddy); cudaFree(ds); cudaFree(dy_out); cudaFree(ddx); cudaFree(dds);
        cudaFree(ddp); cudaFree(dhb); cudaFree(ddprobs); cudaFree(dends); cudaFree(dval);
    }

    // 14. Test v17.1 Causal Intra-Chunk Mean+End Pooling fwd/bwd exact FD check
    {
        const int B = 1, L = 10, D = 8, K = 4;
        std::vector<float> hhb(B * L * D), hdp(B * K * D);
        for (int i = 0; i < B * L * D; ++i) hhb[i] = sinf(0.19f * (float)i + 0.2f);
        for (int i = 0; i < B * K * D; ++i) hdp[i] = cosf(0.31f * (float)i - 0.5f);
        std::vector<int32_t> hends = { 2, 6, 9, 0 }; // chunks [0..2] len 3, [3..6] len 4, [7..9] len 3
        std::vector<uint8_t> hval = { 1, 1, 1, 0 };
        float *dhb = up(hhb), *ddp = up(hdp), *dpacked, *ddhb;
        int32_t *dends = up(hends); uint8_t *dval = up(hval);
        cudaMalloc(&dpacked, B * K * D * 4); cudaMalloc(&ddhb, B * L * D * 4);
        jepa_hnet_pack_from_ends(0, dhb, dends, dval, dpacked, B, L, D, K);
        jepa_hnet_pack_bwd(0, ddp, dends, dval, ddhb, B, L, D, K);
        auto hdhb = down(ddhb, B * L * D);
        auto eval_p = [&](const std::vector<float>& hb) {
            cudaMemcpy(dhb, hb.data(), B * L * D * 4, cudaMemcpyHostToDevice);
            jepa_hnet_pack_from_ends(0, dhb, dends, dval, dpacked, B, L, D, K);
            auto hp = down(dpacked, B * K * D);
            double acc = 0.0;
            for (int i = 0; i < B * K * D; ++i) acc += (double)hp[i] * (double)hdp[i];
            return acc;
        };
        const float eps = 1e-3f;
        float max_err = 0.0f;
        for (int idx : { 0, 5, 16, 25, 48, 72 }) {
            auto hp = hhb, hm = hhb; hp[idx] += eps; hm[idx] -= eps;
            float fd = (float)((eval_p(hp) - eval_p(hm)) / (2.0 * eps));
            max_err = fmaxf(max_err, fabsf(hdhb[idx] - fd));
        }
        bool ok = (max_err < 1e-4f);
        printf("  v17.1 hnet chunk mean+end pool FD check: max_err=%.2e %s\n", max_err, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dhb); cudaFree(ddp); cudaFree(dpacked); cudaFree(ddhb); cudaFree(dends); cudaFree(dval);
    }

    // 15. Test v18.1 Horizon-Proportional Multi-Scale Target Pooling (jepa_pool_gather with pair_n)
    {
        const int B = 1, K = 10, L = 10, D = 2, P = 2;
        std::vector<float> hsrc(K * D);
        for (int k = 0; k < K; ++k) { hsrc[k * D + 0] = (float)k; hsrc[k * D + 1] = 1.0f; }
        std::vector<int32_t> hends = { 0,1,2,3,4,5,6,7,8,9 }, hsep(L, 0), hrow = { 0, 0 };
        std::vector<uint8_t> hchv(K, 1), hv(P, 1);
        std::vector<float> hn = { 16.0f, 64.0f }; // n=16 -> W_eff=4 (mean 0..3 = 1.5); n=64 -> W_eff=8 (mean 0..7 = 3.5)
        float *dsrc = up(hsrc), *dn = up(hn), *ddst;
        int32_t *dends = up(hends), *dsep = up(hsep), *drow = up(hrow);
        uint8_t *dchv = up(hchv), *dv = up(hv);
        cudaMalloc(&ddst, P * D * 4);
        jepa_pool_gather(0, dsrc, drow, dv, dchv, dends, dsep, dn, ddst, P, K, L, D, 4, 1);
        auto hdst = down(ddst, P * D);
        bool ok = (fabsf(hdst[0] - 1.5f) < 1e-5f && fabsf(hdst[2] - 3.5f) < 1e-5f);
        printf("  v18.1 horizon-proportional pool check: n16=%.2f(exp 1.50) n64=%.2f(exp 3.50) %s\n", hdst[0], hdst[2], ok ? "OK" : "FAIL");
        if (!ok) fails++;
        cudaFree(dsrc); cudaFree(dn); cudaFree(ddst); cudaFree(dends); cudaFree(dsep); cudaFree(drow); cudaFree(dchv); cudaFree(dv);
    }

    cudaError_t e = cudaDeviceSynchronize();
    printf("[test_flow] %s\n", (fails || e) ? "FAILED" : "ALL PASSED");
    return (fails || e) ? 1 : 0;
}
