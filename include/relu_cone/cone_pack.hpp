// SPDX-License-Identifier: MIT
// Header-only C++20 Riemannian asymmetric & (a,b)-avoiding spherical-code optimizer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "relu_cone/gram_audit.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace relu_cone {

struct PackParams {
    float beta = 16.0f;
    float a_band = -0.92f;
    float b_band = -0.30f;
    float s_minus_max = 0.35f;
    float lam_gap = 0.0f;
    float lam_neg = 0.0f;
    bool symmetric = false;
};

/// Compute exact tangent-space gradient of the ReLU-Cone energy for all N unit vectors in R^d
/// without allocating an N x N matrix (streaming O(N*d) memory).
/// Uses per-row log-sum-exp normalization so gradients match across Scalar / AVX2 / AVX-512 / CUDA.
template <IsaKind ISA>
inline void asym_cone_grad_impl(
    const float* U,
    float* grad_tan,
    int n,
    int d,
    const PackParams& p
) {
    if (n <= 1 || d <= 0) {
        return;
    }
    const float mid_ab = 0.5f * (p.a_band + p.b_band);
    const float half_ab = 0.5f * (p.b_band - p.a_band);
    const float inv_n = 1.0f / static_cast<float>(n);

    for (int i = 0; i < n; ++i) {
        const float* ui = U + static_cast<size_t>(i) * static_cast<size_t>(d);
        float* gi = grad_tan + static_cast<size_t>(i) * static_cast<size_t>(d);
        for (int k = 0; k < d; ++k) {
            gi[k] = 0.0f;
        }

        // Pass 1: find row max for overflow-free expf(beta * (dot - row_max))
        float row_max = -1e30f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const float* uj = U + static_cast<size_t>(j) * static_cast<size_t>(d);
            const float dot = detail::dot_f32_dispatch<ISA>(ui, uj, d);
            const float key = p.symmetric ? std::fabs(dot) : dot;
            if (key > row_max) row_max = key;
        }

        // Pass 2: compute row partition Z and accumulate softmax + band/neg gradients
        float z_sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const float* uj = U + static_cast<size_t>(j) * static_cast<size_t>(d);
            const float dot = detail::dot_f32_dispatch<ISA>(ui, uj, d);
            if (p.symmetric) {
                z_sum += std::exp(p.beta * (dot - row_max)) + std::exp(p.beta * (-dot - row_max));
            } else {
                z_sum += std::exp(p.beta * (dot - row_max));
            }
        }
        const float inv_z = 1.0f / (z_sum + 1e-30f);

        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const float* uj = U + static_cast<size_t>(j) * static_cast<size_t>(d);
            const float dot = detail::dot_f32_dispatch<ISA>(ui, uj, d);
            float w = 0.0f;
            if (p.symmetric) {
                const float wp = std::exp(p.beta * (dot - row_max));
                const float wn = std::exp(p.beta * (-dot - row_max));
                w = (wp - wn) * inv_z;
            } else {
                w = std::exp(p.beta * (dot - row_max)) * inv_z;
                if (p.lam_neg > 0.0f) {
                    const float viol_neg = (-dot) - p.s_minus_max;
                    if (viol_neg > 0.0f) {
                        w -= 2.0f * p.lam_neg * inv_n * viol_neg;
                    }
                }
                if (p.lam_gap > 0.0f) {
                    const float diff = dot - mid_ab;
                    const float viol_gap = half_ab - std::fabs(diff);
                    if (viol_gap > 0.0f) {
                        const float dir = (diff >= 0.0f) ? 1.0f : -1.0f;
                        w -= 2.0f * p.lam_gap * inv_n * viol_gap * dir;
                    }
                }
            }
            detail::axpy_f32_dispatch<ISA>(gi, uj, w, d);
        }

        // Tangent-space projection: g_i <- g_i - <g_i, u_i> * u_i
        const float proj = detail::dot_f32_dispatch<ISA>(gi, ui, d);
        detail::axpy_f32_dispatch<ISA>(gi, ui, -proj, d);
    }
}

/// Multi-step Riemannian spherical-code optimizer on (S^{d-1})^N in-place on U (N x d float32).
template <IsaKind ISA>
inline void pack_riemannian_impl(
    float* U,
    int n,
    int d,
    int steps,
    float lr,
    float beta_start,
    float beta_end,
    const PackParams& base_params
) {
    if (n <= 1 || d <= 0 || steps <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(d);
    std::vector<float> grad(total, 0.0f);
    std::vector<float> vel(total, 0.0f);
    constexpr float kMomentum = 0.80f;

    // Normalize initial rows
    for (int i = 0; i < n; ++i) {
        float* ui = U + static_cast<size_t>(i) * static_cast<size_t>(d);
        const float inv = 1.0f / std::sqrt(std::max(detail::dot_f32_dispatch<ISA>(ui, ui, d), 1e-24f));
        for (int k = 0; k < d; ++k) ui[k] *= inv;
    }

    for (int step = 0; step < steps; ++step) {
        const float frac = static_cast<float>(step) / static_cast<float>(std::max(1, steps - 1));
        PackParams p = base_params;
        p.beta = beta_start * std::pow(beta_end / std::max(beta_start, 1e-6f), frac);
        const float step_lr = lr * (0.5f * (1.0f + std::cos(3.14159265358979323846f * frac)) * 0.85f + 0.15f);

        asym_cone_grad_impl<ISA>(U, grad.data(), n, d, p);

        for (int i = 0; i < n; ++i) {
            float* ui = U + static_cast<size_t>(i) * static_cast<size_t>(d);
            float* gi = grad.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
            float* vi = vel.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
            const float gnorm = std::sqrt(std::max(detail::dot_f32_dispatch<ISA>(gi, gi, d), 1e-24f));
            const float scale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;
            for (int k = 0; k < d; ++k) {
                vi[k] = kMomentum * vi[k] - step_lr * (gi[k] * scale);
                ui[k] += vi[k];
            }
            // Exact unit-sphere retraction
            const float inv = 1.0f / std::sqrt(std::max(detail::dot_f32_dispatch<ISA>(ui, ui, d), 1e-24f));
            for (int k = 0; k < d; ++k) {
                ui[k] *= inv;
            }
        }
    }
}

}  // namespace relu_cone

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
