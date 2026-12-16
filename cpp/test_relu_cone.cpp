// SPDX-License-Identifier: MIT
// 100,000-vector cross-ISA differential parity test (Scalar vs AVX2 vs AVX-512).
// Verifies <= 1e-6 float32 parity and 0 exact support mismatches across normal,
// non-multiple dimensions, antipodal, collinear, and near-zero extremes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

#include "relu_cone/isa_dispatch.hpp"

namespace {

bool cpu_has_avx2() {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

bool cpu_has_avx512f() {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    // Check XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM OS state support
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 16)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

// Deterministic SplitMix64 PRNG for zero-dependency reproducible vectors
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_sym() {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(2.0 * u - 1.0);
    }
};

void normalize_rows(std::vector<float>& M, int n, int d) {
    for (int i = 0; i < n; ++i) {
        float* row = M.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
        double sq = 0.0;
        for (int k = 0; k < d; ++k) sq += static_cast<double>(row[k]) * static_cast<double>(row[k]);
        const float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
        for (int k = 0; k < d; ++k) row[k] *= inv;
    }
}

bool test_jumprelu_and_topk_100k_parity(bool run_avx2, bool run_avx512) {
    // 100,000 input vectors across odd non-multiple dimension d = 37, n_lat = 64, k = 8
    // Includes antipodal, collinear, near-zero, and negative extreme rows!
    constexpr int kNVec = 100000;
    constexpr int kNLat = 64;
    constexpr int kDim = 37;
    constexpr int kTopK = 8;

    Rng rng(20261215ULL);
    std::vector<float> W(static_cast<size_t>(kNLat) * kDim);
    for (float& v : W) v = rng.next_sym();
    normalize_rows(W, kNLat, kDim);
    // Inject exact antipodal pair (row 1 = -row 0) and near-collinear pair (row 2 ~= row 0)
    for (int k = 0; k < kDim; ++k) {
        W[1 * kDim + k] = -W[0 * kDim + k];
        W[2 * kDim + k] = W[0 * kDim + k] + 1e-3f * ((k % 2 == 0) ? 1.0f : -1.0f);
    }
    normalize_rows(W, kNLat, kDim);

    std::vector<float> b(kNLat);
    std::vector<float> theta(kNLat);
    for (int j = 0; j < kNLat; ++j) {
        b[j] = 0.02f * rng.next_sym();
        // Keep thresholds safely clear of exact floating-point rounding boundaries while
        // still exercising both active and inactive regimes heavily
        theta[j] = 0.15f + 0.05f * std::fabs(rng.next_sym());
    }

    std::vector<float> X(static_cast<size_t>(kNVec) * kDim);
    for (int i = 0; i < kNVec; ++i) {
        float* xi = X.data() + static_cast<size_t>(i) * kDim;
        if (i == 0) {
            // Exact copy of W[0] (collinear extreme)
            for (int k = 0; k < kDim; ++k) xi[k] = W[0 * kDim + k];
        } else if (i == 1) {
            // Exact antipodal -W[0]
            for (int k = 0; k < kDim; ++k) xi[k] = -W[0 * kDim + k];
        } else if (i == 2) {
            // Exact zero vector
            for (int k = 0; k < kDim; ++k) xi[k] = 0.0f;
        } else if (i == 3) {
            // Near-zero vector (1e-6 scale)
            for (int k = 0; k < kDim; ++k) xi[k] = 1e-6f * rng.next_sym();
        } else {
            for (int k = 0; k < kDim; ++k) xi[k] = rng.next_sym();
        }
    }
    // Unit-normalize random rows 4..kNVec-1
    for (int i = 4; i < kNVec; ++i) {
        float* row = X.data() + static_cast<size_t>(i) * kDim;
        double sq = 0.0;
        for (int k = 0; k < kDim; ++k) sq += static_cast<double>(row[k]) * static_cast<double>(row[k]);
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (int k = 0; k < kDim; ++k) row[k] *= inv;
    }

    // Batch in chunks of 4,000 so peak RAM stays tiny while testing all 100,000 vectors!
    constexpr int kChunk = 4000;
    std::vector<float> z_sc(static_cast<size_t>(kChunk) * kNLat);
    std::vector<float> z_a2(static_cast<size_t>(kChunk) * kNLat);
    std::vector<float> z_a5(static_cast<size_t>(kChunk) * kNLat);
    std::vector<uint8_t> m_sc(static_cast<size_t>(kChunk) * kNLat);
    std::vector<uint8_t> m_a2(static_cast<size_t>(kChunk) * kNLat);
    std::vector<uint8_t> m_a5(static_cast<size_t>(kChunk) * kNLat);

    std::vector<float> tv_sc(static_cast<size_t>(kChunk) * kTopK);
    std::vector<float> tv_a2(static_cast<size_t>(kChunk) * kTopK);
    std::vector<float> tv_a5(static_cast<size_t>(kChunk) * kTopK);
    std::vector<int32_t> ti_sc(static_cast<size_t>(kChunk) * kTopK);
    std::vector<int32_t> ti_a2(static_cast<size_t>(kChunk) * kTopK);
    std::vector<int32_t> ti_a5(static_cast<size_t>(kChunk) * kTopK);

    float max_err_a2 = 0.0f;
    float max_err_a5 = 0.0f;
    int64_t mask_mismatch_a2 = 0;
    int64_t mask_mismatch_a5 = 0;
    int64_t topk_mismatch_a2 = 0;
    int64_t topk_mismatch_a5 = 0;

    for (int offset = 0; offset < kNVec; offset += kChunk) {
        const int cur = std::min(kChunk, kNVec - offset);
        const float* x_ptr = X.data() + static_cast<size_t>(offset) * kDim;

        relu_cone::jumprelu_encode_scalar(x_ptr, W.data(), b.data(), theta.data(), z_sc.data(), m_sc.data(), cur, kNLat, kDim);
        if (run_avx2) {
            relu_cone::jumprelu_encode_avx2(x_ptr, W.data(), b.data(), theta.data(), z_a2.data(), m_a2.data(), cur, kNLat, kDim);
        }
        if (run_avx512) {
            relu_cone::jumprelu_encode_avx512(x_ptr, W.data(), b.data(), theta.data(), z_a5.data(), m_a5.data(), cur, kNLat, kDim);
        }

        const size_t n_elems = static_cast<size_t>(cur) * kNLat;
        for (size_t idx = 0; idx < n_elems; ++idx) {
            if (run_avx2) {
                const float e2 = std::fabs(z_sc[idx] - z_a2[idx]);
                if (e2 > max_err_a2) max_err_a2 = e2;
                if (m_sc[idx] != m_a2[idx]) ++mask_mismatch_a2;
            }
            if (run_avx512) {
                const float e5 = std::fabs(z_sc[idx] - z_a5[idx]);
                if (e5 > max_err_a5) max_err_a5 = e5;
                if (m_sc[idx] != m_a5[idx]) ++mask_mismatch_a5;
            }
        }

        relu_cone::topk_encode_scalar(x_ptr, W.data(), b.data(), tv_sc.data(), ti_sc.data(), cur, kNLat, kDim, kTopK);
        if (run_avx2) {
            relu_cone::topk_encode_avx2(x_ptr, W.data(), b.data(), tv_a2.data(), ti_a2.data(), cur, kNLat, kDim, kTopK);
        }
        if (run_avx512) {
            relu_cone::topk_encode_avx512(x_ptr, W.data(), b.data(), tv_a5.data(), ti_a5.data(), cur, kNLat, kDim, kTopK);
        }

        const size_t tk_elems = static_cast<size_t>(cur) * kTopK;
        for (size_t idx = 0; idx < tk_elems; ++idx) {
            if (run_avx2) {
                if (ti_sc[idx] != ti_a2[idx]) ++topk_mismatch_a2;
                const float e2 = std::fabs(tv_sc[idx] - tv_a2[idx]);
                if (e2 > max_err_a2) max_err_a2 = e2;
            }
            if (run_avx512) {
                if (ti_sc[idx] != ti_a5[idx]) ++topk_mismatch_a5;
                const float e5 = std::fabs(tv_sc[idx] - tv_a5[idx]);
                if (e5 > max_err_a5) max_err_a5 = e5;
            }
        }
    }

    std::printf(
        "100K_ENCODE_PARITY: n_vec=%d d=%d n_lat=%d | max_err_avx2=%.3e max_err_avx512=%.3e "
        "| mask_mis_a2=%lld mask_mis_a5=%lld | topk_mis_a2=%lld topk_mis_a5=%lld\n",
        kNVec, kDim, kNLat, max_err_a2, max_err_a5,
        static_cast<long long>(mask_mismatch_a2),
        static_cast<long long>(mask_mismatch_a5),
        static_cast<long long>(topk_mismatch_a2),
        static_cast<long long>(topk_mismatch_a5)
    );

    return (max_err_a2 <= 1e-6f) && (max_err_a5 <= 1e-6f) &&
           (mask_mismatch_a2 == 0) && (mask_mismatch_a5 == 0) &&
           (topk_mismatch_a2 == 0) && (topk_mismatch_a5 == 0);
}

bool test_grad_and_gram_parity(bool run_avx2, bool run_avx512) {
    // Test multiple dimensions including non-multiples of 16 (d = 32, 63, 120)
    const int dims[] = {32, 63, 120};
    for (int d : dims) {
        const int n = 128;
        Rng rng(9000ULL + static_cast<uint64_t>(d));
        std::vector<float> U(static_cast<size_t>(n) * d);
        for (float& v : U) v = rng.next_sym();
        normalize_rows(U, n, d);

        // Inject antipodal pair
        for (int k = 0; k < d; ++k) U[1 * d + k] = -U[0 * d + k];

        relu_cone::PackParams p{};
        p.beta = 20.0f;
        p.a_band = -0.92f;
        p.b_band = -0.30f;
        p.s_minus_max = 0.35f;
        p.lam_gap = 12.0f;
        p.lam_neg = 8.0f;
        p.symmetric = false;

        std::vector<float> g_sc(U.size()), g_a2(U.size()), g_a5(U.size());
        relu_cone::asym_cone_grad_scalar(U.data(), g_sc.data(), n, d, p);
        if (run_avx2) relu_cone::asym_cone_grad_avx2(U.data(), g_a2.data(), n, d, p);
        if (run_avx512) relu_cone::asym_cone_grad_avx512(U.data(), g_a5.data(), n, d, p);

        float max_e2 = 0.0f, max_e5 = 0.0f;
        for (size_t idx = 0; idx < U.size(); ++idx) {
            if (run_avx2) max_e2 = std::max(max_e2, std::fabs(g_sc[idx] - g_a2[idx]));
            if (run_avx512) max_e5 = std::max(max_e5, std::fabs(g_sc[idx] - g_a5[idx]));
        }

        auto ga_sc = relu_cone::gram_audit_scalar(U.data(), n, d, p.a_band, p.b_band, true);
        double sp_diff = 0.0;
        bool band_ok = true;
        if (run_avx2) {
            auto ga_a2 = relu_cone::gram_audit_avx2(U.data(), n, d, p.a_band, p.b_band, true);
            sp_diff = std::max(sp_diff, std::fabs(ga_sc.max_s_plus - ga_a2.max_s_plus));
            band_ok = band_ok && (ga_sc.band_violations == ga_a2.band_violations);
        }
        if (run_avx512) {
            auto ga_a5 = relu_cone::gram_audit_avx512(U.data(), n, d, p.a_band, p.b_band, true);
            sp_diff = std::max(sp_diff, std::fabs(ga_sc.max_s_plus - ga_a5.max_s_plus));
            band_ok = band_ok && (ga_sc.band_violations == ga_a5.band_violations);
        }
        std::printf(
            "GRAD_GRAM_PARITY (n=%d, d=%d): grad_err_a2=%.3e grad_err_a5=%.3e "
            "s_plus_diff=%.3e band_viol=%lld\n",
            n, d, max_e2, max_e5, sp_diff, static_cast<long long>(ga_sc.band_violations)
        );
        if (max_e2 > 1e-6f || max_e5 > 1e-6f || sp_diff > 1e-6 || !band_ok) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const bool run_avx2 = cpu_has_avx2();
    const bool run_avx512 = cpu_has_avx512f();
    std::printf("CPUID ISA support: avx2=%d avx512f=%d\n", run_avx2 ? 1 : 0, run_avx512 ? 1 : 0);
    const bool ok1 = test_jumprelu_and_topk_100k_parity(run_avx2, run_avx512);
    const bool ok2 = test_grad_and_gram_parity(run_avx2, run_avx512);
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "FAIL: cross-ISA parity check failed!\n");
        return 1;
    }
    std::printf(
        "PASS: 100,000-vector cross-ISA parity verified (avx2=%d, avx512=%d, 0 mismatches, <= 1e-6).\n",
        run_avx2 ? 1 : 0, run_avx512 ? 1 : 0
    );
    return 0;
}
