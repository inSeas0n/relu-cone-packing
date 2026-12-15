// SPDX-License-Identifier: MIT
// Header-only C++20 fused JumpReLU & TopK sparse encoders (Scalar / AVX2 / AVX-512).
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

/// Fused JumpReLU encoder:
/// For each input vector x_i (i < n_vec) and latent atom w_j (j < n_lat):
///   pre = <x_i, w_j> + b_enc[j]
///   active = (pre > theta[j]) && (pre > 0.0f)
///   out_z[i, j] = active ? pre : 0.0f
///   out_mask[i, j] = active ? 1 : 0
template <IsaKind ISA>
inline void jumprelu_encode_impl(
    const float* X,
    const float* W_enc,
    const float* b_enc,
    const float* theta,
    float* out_z,
    uint8_t* out_mask,
    int n_vec,
    int n_lat,
    int d
) {
    for (int i = 0; i < n_vec; ++i) {
        const float* xi = X + static_cast<size_t>(i) * static_cast<size_t>(d);
        float* zi = out_z + static_cast<size_t>(i) * static_cast<size_t>(n_lat);
        uint8_t* mi = out_mask + static_cast<size_t>(i) * static_cast<size_t>(n_lat);
        for (int j = 0; j < n_lat; ++j) {
            const float* wj = W_enc + static_cast<size_t>(j) * static_cast<size_t>(d);
            const float pre = detail::dot_f32_dispatch<ISA>(xi, wj, d) + b_enc[j];
            const bool act = (pre > theta[j]) && (pre > 0.0f);
            zi[j] = act ? pre : 0.0f;
            mi[j] = act ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
        }
    }
}

/// Fused TopK ReLU encoder with deterministic tie-breaking (higher score, then smaller index):
/// Writes top-k strictly positive scores and indices per vector (unused slots get val=0, idx=-1).
template <IsaKind ISA>
inline void topk_encode_impl(
    const float* X,
    const float* W_enc,
    const float* b_enc,
    float* out_vals,
    int32_t* out_idx,
    int n_vec,
    int n_lat,
    int d,
    int k_active
) {
    const int k = std::max(0, std::min(k_active, n_lat));
    std::vector<float> top_v(static_cast<size_t>(k), 0.0f);
    std::vector<int32_t> top_i(static_cast<size_t>(k), -1);

    for (int i = 0; i < n_vec; ++i) {
        const float* xi = X + static_cast<size_t>(i) * static_cast<size_t>(d);
        std::fill(top_v.begin(), top_v.end(), 0.0f);
        std::fill(top_i.begin(), top_i.end(), -1);

        int filled = 0;
        for (int j = 0; j < n_lat; ++j) {
            const float* wj = W_enc + static_cast<size_t>(j) * static_cast<size_t>(d);
            const float pre = detail::dot_f32_dispatch<ISA>(xi, wj, d) + b_enc[j];
            if (!(pre > 0.0f)) {
                continue;
            }
            if (filled < k) {
                int pos = filled++;
                top_v[static_cast<size_t>(pos)] = pre;
                top_i[static_cast<size_t>(pos)] = j;
                while (pos > 0) {
                    const float pv = top_v[static_cast<size_t>(pos - 1)];
                    const int32_t pi = top_i[static_cast<size_t>(pos - 1)];
                    if (pre > pv || (pre == pv && j < pi)) {
                        top_v[static_cast<size_t>(pos)] = pv;
                        top_i[static_cast<size_t>(pos)] = pi;
                        top_v[static_cast<size_t>(pos - 1)] = pre;
                        top_i[static_cast<size_t>(pos - 1)] = j;
                        --pos;
                    } else {
                        break;
                    }
                }
            } else if (k > 0) {
                const float last_v = top_v[static_cast<size_t>(k - 1)];
                const int32_t last_i = top_i[static_cast<size_t>(k - 1)];
                if (pre > last_v || (pre == last_v && j < last_i)) {
                    int pos = k - 1;
                    top_v[static_cast<size_t>(pos)] = pre;
                    top_i[static_cast<size_t>(pos)] = j;
                    while (pos > 0) {
                        const float pv = top_v[static_cast<size_t>(pos - 1)];
                        const int32_t pi = top_i[static_cast<size_t>(pos - 1)];
                        if (pre > pv || (pre == pv && j < pi)) {
                            top_v[static_cast<size_t>(pos)] = pv;
                            top_i[static_cast<size_t>(pos)] = pi;
                            top_v[static_cast<size_t>(pos - 1)] = pre;
                            top_i[static_cast<size_t>(pos - 1)] = j;
                            --pos;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        float* ov = out_vals + static_cast<size_t>(i) * static_cast<size_t>(k);
        int32_t* oi = out_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (int t = 0; t < k; ++t) {
            ov[t] = top_v[static_cast<size_t>(t)];
            oi[t] = top_i[static_cast<size_t>(t)];
        }
    }
}

}  // namespace relu_cone

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
