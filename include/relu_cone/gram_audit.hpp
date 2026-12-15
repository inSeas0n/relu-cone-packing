// SPDX-License-Identifier: MIT
// Header-only C++20 ISA-agnostic dot product & streaming Gram coherence auditor.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace relu_cone {

enum class IsaKind : int {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
};

struct GramAuditResult {
    int n = 0;
    int d = 0;
    double max_s_plus = -1.0;
    double max_s_minus = -1.0;
    double p999_s_plus = -1.0;
    double neg_pair_frac = 0.0;
    int64_t dup_pairs_gt_08 = 0;
    int64_t band_violations = 0;
    double max_norm_err = 0.0;
};

namespace detail {

inline float dot_f32_scalar(const float* a, const float* b, int d) noexcept {
    float acc = 0.0f;
    for (int k = 0; k < d; ++k) {
        acc += a[k] * b[k];
    }
    return acc;
}

inline void axpy_f32_scalar(float* dst, const float* src, float alpha, int d) noexcept {
    for (int k = 0; k < d; ++k) {
        dst[k] += alpha * src[k];
    }
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline float dot_f32_avx2(const float* a, const float* b, int d) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= d; k += 16) {
        __m256 a0 = _mm256_loadu_ps(a + k);
        __m256 b0 = _mm256_loadu_ps(b + k);
        __m256 a1 = _mm256_loadu_ps(a + k + 8);
        __m256 b1 = _mm256_loadu_ps(b + k + 8);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
    }
    for (; k + 8 <= d; k += 8) {
        __m256 a0 = _mm256_loadu_ps(a + k);
        __m256 b0 = _mm256_loadu_ps(b + k);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
    }
    float total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; k < d; ++k) {
        total += a[k] * b[k];
    }
    return total;
}

inline void axpy_f32_avx2(float* dst, const float* src, float alpha, int d) noexcept {
    __m256 va = _mm256_set1_ps(alpha);
    int k = 0;
    for (; k + 8 <= d; k += 8) {
        __m256 vd = _mm256_loadu_ps(dst + k);
        __m256 vs = _mm256_loadu_ps(src + k);
        _mm256_storeu_ps(dst + k, _mm256_add_ps(vd, _mm256_mul_ps(va, vs)));
    }
    for (; k < d; ++k) {
        dst[k] += alpha * src[k];
    }
}
#endif

#if defined(__AVX512F__)
inline float dot_f32_avx512(const float* a, const float* b, int d) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= d; k += 32) {
        __m512 a0 = _mm512_loadu_ps(a + k);
        __m512 b0 = _mm512_loadu_ps(b + k);
        __m512 a1 = _mm512_loadu_ps(a + k + 16);
        __m512 b1 = _mm512_loadu_ps(b + k + 16);
        acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(a0, b0));
        acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(a1, b1));
    }
    for (; k + 16 <= d; k += 16) {
        __m512 a0 = _mm512_loadu_ps(a + k);
        __m512 b0 = _mm512_loadu_ps(b + k);
        acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(a0, b0));
    }
    __m512 sum = _mm512_add_ps(acc0, acc1);
    const int rem = d - k;
    if (rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        __m512 ar = _mm512_maskz_loadu_ps(mask, a + k);
        __m512 br = _mm512_maskz_loadu_ps(mask, b + k);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(ar, br));
    }
    return _mm512_reduce_add_ps(sum);
}

inline void axpy_f32_avx512(float* dst, const float* src, float alpha, int d) noexcept {
    __m512 va = _mm512_set1_ps(alpha);
    int k = 0;
    for (; k + 16 <= d; k += 16) {
        __m512 vd = _mm512_loadu_ps(dst + k);
        __m512 vs = _mm512_loadu_ps(src + k);
        _mm512_storeu_ps(dst + k, _mm512_add_ps(vd, _mm512_mul_ps(va, vs)));
    }
    const int rem = d - k;
    if (rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        __m512 vd = _mm512_maskz_loadu_ps(mask, dst + k);
        __m512 vs = _mm512_maskz_loadu_ps(mask, src + k);
        _mm512_mask_storeu_ps(dst + k, mask, _mm512_add_ps(vd, _mm512_mul_ps(va, vs)));
    }
}
#endif

template <IsaKind ISA>
inline float dot_f32_dispatch(const float* a, const float* b, int d) noexcept {
#if defined(__AVX512F__)
    if constexpr (ISA == IsaKind::Avx512) {
        return dot_f32_avx512(a, b, d);
    }
#endif
#if defined(__AVX2__)
    if constexpr (ISA == IsaKind::Avx2) {
        return dot_f32_avx2(a, b, d);
    }
#endif
    return dot_f32_scalar(a, b, d);
}

template <IsaKind ISA>
inline void axpy_f32_dispatch(float* dst, const float* src, float alpha, int d) noexcept {
#if defined(__AVX512F__)
    if constexpr (ISA == IsaKind::Avx512) {
        axpy_f32_avx512(dst, src, alpha, d);
        return;
    }
#endif
#if defined(__AVX2__)
    if constexpr (ISA == IsaKind::Avx2) {
        axpy_f32_avx2(dst, src, alpha, d);
        return;
    }
#endif
    axpy_f32_scalar(dst, src, alpha, d);
}

}  // namespace detail

/// Streaming tiled exact Gram coherence auditor in O(1) extra memory (no N x N matrix).
template <IsaKind ISA>
inline GramAuditResult gram_audit_impl(
    const float* U,
    int n,
    int d,
    float a_band = -0.92f,
    float b_band = -0.30f,
    bool check_band = true
) {
    GramAuditResult out{};
    out.n = n;
    out.d = d;
    if (n < 2 || d <= 0) {
        return out;
    }

    std::vector<float> inv_norm(static_cast<size_t>(n), 1.0f);
    double max_nerr = 0.0;
    for (int i = 0; i < n; ++i) {
        const float* ui = U + static_cast<size_t>(i) * static_cast<size_t>(d);
        const float nsq = detail::dot_f32_dispatch<ISA>(ui, ui, d);
        const float nm = std::sqrt(std::max(nsq, 1e-24f));
        max_nerr = std::max(max_nerr, std::fabs(static_cast<double>(nm) - 1.0));
        inv_norm[static_cast<size_t>(i)] = 1.0f / nm;
    }
    out.max_norm_err = max_nerr;

    constexpr int kHistBins = 20001;
    std::vector<int64_t> hist(kHistBins, 0);
    double max_pos = -1.0;
    double max_neg = -1.0;
    int64_t neg_cnt = 0;
    int64_t dup_cnt = 0;
    int64_t viol_cnt = 0;
    const int64_t total_pairs = static_cast<int64_t>(n) * static_cast<int64_t>(n - 1) / 2;

    constexpr int kTile = 64;
    for (int i0 = 0; i0 < n; i0 += kTile) {
        const int i1 = std::min(n, i0 + kTile);
        for (int j0 = i0; j0 < n; j0 += kTile) {
            const int j1 = std::min(n, j0 + kTile);
            for (int i = i0; i < i1; ++i) {
                const float* ui = U + static_cast<size_t>(i) * static_cast<size_t>(d);
                const float invi = inv_norm[static_cast<size_t>(i)];
                const int j_start = (i0 == j0) ? (i + 1) : j0;
                for (int j = j_start; j < j1; ++j) {
                    const float* uj = U + static_cast<size_t>(j) * static_cast<size_t>(d);
                    const float c = detail::dot_f32_dispatch<ISA>(ui, uj, d) *
                                    invi * inv_norm[static_cast<size_t>(j)];
                    const double cd = static_cast<double>(c);
                    if (cd > max_pos) max_pos = cd;
                    if (-cd > max_neg) max_neg = -cd;
                    if (c < 0.0f) ++neg_cnt;
                    if (c > 0.8f) ++dup_cnt;
                    if (check_band && c > a_band && c < b_band) ++viol_cnt;
                    const float clipped = std::max(-1.0f, std::min(1.0f, c));
                    const int bin = static_cast<int>(
                        std::lround((static_cast<double>(clipped) + 1.0) * 0.5 * (kHistBins - 1))
                    );
                    ++hist[static_cast<size_t>(std::max(0, std::min(kHistBins - 1, bin)))];
                }
            }
        }
    }

    const int64_t target999 = static_cast<int64_t>(std::ceil(0.999 * static_cast<double>(total_pairs)));
    int64_t cum = 0;
    int bin999 = kHistBins - 1;
    for (int b = 0; b < kHistBins; ++b) {
        cum += hist[static_cast<size_t>(b)];
        if (cum >= target999) {
            bin999 = b;
            break;
        }
    }

    out.max_s_plus = max_pos;
    out.max_s_minus = max_neg;
    out.p999_s_plus = -1.0 + 2.0 * static_cast<double>(bin999) / static_cast<double>(kHistBins - 1);
    out.neg_pair_frac = static_cast<double>(neg_cnt) / static_cast<double>(total_pairs);
    out.dup_pairs_gt_08 = dup_cnt;
    out.band_violations = viol_cnt;
    return out;
}

}  // namespace relu_cone

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
