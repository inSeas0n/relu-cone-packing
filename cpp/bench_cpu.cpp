// SPDX-License-Identifier: MIT
// Bare-metal Ryzen 7 9800X3D CPU microbenchmark: Scalar vs AVX2 vs AVX-512
// across Gram repulsion gradient and fused JumpReLU / TopK encoding.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "relu_cone/isa_dispatch.hpp"

namespace {

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t s) : state(s) {}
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

template <typename Fn>
double median_ms(Fn&& fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times[static_cast<size_t>(r)] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main() {
    Rng rng(7777ULL);

    // Benchmark 1: Tiled Asymmetric Gram Repulsion Gradient (N = 1024, d = 128)
    constexpr int kN = 1024;
    constexpr int kD = 128;
    std::vector<float> U(static_cast<size_t>(kN) * kD);
    for (float& v : U) v = rng.next_sym();
    for (int i = 0; i < kN; ++i) {
        float* row = U.data() + static_cast<size_t>(i) * kD;
        double sq = 0.0;
        for (int k = 0; k < kD; ++k) sq += static_cast<double>(row[k]) * row[k];
        float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (int k = 0; k < kD; ++k) row[k] *= inv;
    }
    std::vector<float> G(U.size());
    relu_cone::PackParams p{};
    p.beta = 20.0f;
    p.lam_gap = 10.0f;
    p.lam_neg = 5.0f;

    const double g_sc = median_ms([&] { relu_cone::asym_cone_grad_scalar(U.data(), G.data(), kN, kD, p); }, 1, 5);
    const double g_a2 = median_ms([&] { relu_cone::asym_cone_grad_avx2(U.data(), G.data(), kN, kD, p); }, 1, 5);
    const double g_a5 = median_ms([&] { relu_cone::asym_cone_grad_avx512(U.data(), G.data(), kN, kD, p); }, 1, 5);

    // Benchmark 2: Fused JumpReLU Sparse Encode (n_vec = 2048, n_lat = 2048, d = 128)
    constexpr int kNV = 2048;
    constexpr int kNL = 2048;
    std::vector<float> X(static_cast<size_t>(kNV) * kD);
    std::vector<float> W(static_cast<size_t>(kNL) * kD);
    std::vector<float> b(kNL, 0.0f);
    std::vector<float> theta(kNL, 0.25f);
    for (float& v : X) v = rng.next_sym();
    for (float& v : W) v = rng.next_sym();
    std::vector<float> Z(static_cast<size_t>(kNV) * kNL);
    std::vector<uint8_t> M(static_cast<size_t>(kNV) * kNL);

    const double e_sc = median_ms([&] { relu_cone::jumprelu_encode_scalar(X.data(), W.data(), b.data(), theta.data(), Z.data(), M.data(), kNV, kNL, kD); }, 1, 5);
    const double e_a2 = median_ms([&] { relu_cone::jumprelu_encode_avx2(X.data(), W.data(), b.data(), theta.data(), Z.data(), M.data(), kNV, kNL, kD); }, 1, 5);
    const double e_a5 = median_ms([&] { relu_cone::jumprelu_encode_avx512(X.data(), W.data(), b.data(), theta.data(), Z.data(), M.data(), kNV, kNL, kD); }, 1, 5);

    std::printf(
        "{\n"
        "  \"asym_cone_grad_N1024_d128\": {\n"
        "    \"scalar_ms\": %.3f,\n"
        "    \"avx2_ms\": %.3f,\n"
        "    \"avx512_ms\": %.3f,\n"
        "    \"avx2_speedup\": %.3f,\n"
        "    \"avx512_speedup\": %.3f\n"
        "  },\n"
        "  \"jumprelu_encode_B2048_N2048_d128\": {\n"
        "    \"scalar_ms\": %.3f,\n"
        "    \"avx2_ms\": %.3f,\n"
        "    \"avx512_ms\": %.3f,\n"
        "    \"avx2_speedup\": %.3f,\n"
        "    \"avx512_speedup\": %.3f\n"
        "  }\n"
        "}\n",
        g_sc, g_a2, g_a5, g_sc / g_a2, g_sc / g_a5,
        e_sc, e_a2, e_a5, e_sc / e_a2, e_sc / e_a5
    );
    return 0;
}
