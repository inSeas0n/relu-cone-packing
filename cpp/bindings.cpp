// SPDX-License-Identifier: MIT
// nanobind Python bindings for ReLU-Cone C++20 Scalar / AVX2 / AVX-512 engine.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "relu_cone/isa_dispatch.hpp"

namespace nb = nanobind;
using F32Mat = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F32Vec = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

namespace {

relu_cone::IsaKind parse_isa(const std::string& isa) {
    if (isa == "scalar") return relu_cone::IsaKind::Scalar;
    if (isa == "avx2") return relu_cone::IsaKind::Avx2;
    if (isa == "avx512") return relu_cone::IsaKind::Avx512;
    throw std::invalid_argument("Unknown ISA (expected 'scalar', 'avx2', or 'avx512'): " + isa);
}

nb::dict py_gram_audit(F32Mat U, float a_band, float b_band, bool check_band, const std::string& isa) {
    const int n = static_cast<int>(U.shape(0));
    const int d = static_cast<int>(U.shape(1));
    const auto kind = parse_isa(isa);
    relu_cone::GramAuditResult res{};
    if (kind == relu_cone::IsaKind::Scalar) {
        res = relu_cone::gram_audit_scalar(U.data(), n, d, a_band, b_band, check_band);
    } else if (kind == relu_cone::IsaKind::Avx2) {
        res = relu_cone::gram_audit_avx2(U.data(), n, d, a_band, b_band, check_band);
    } else {
        res = relu_cone::gram_audit_avx512(U.data(), n, d, a_band, b_band, check_band);
    }
    nb::dict out;
    out["n"] = res.n;
    out["d"] = res.d;
    out["max_s_plus"] = res.max_s_plus;
    out["max_s_minus"] = res.max_s_minus;
    out["p999_s_plus"] = res.p999_s_plus;
    out["neg_pair_frac"] = res.neg_pair_frac;
    out["dup_pairs_gt_08"] = res.dup_pairs_gt_08;
    out["band_violations"] = res.band_violations;
    out["max_norm_err"] = res.max_norm_err;
    return out;
}

nb::ndarray<nb::numpy, float, nb::ndim<2>> py_asym_cone_grad(
    F32Mat U,
    float beta,
    float a_band,
    float b_band,
    float s_minus_max,
    float lam_gap,
    float lam_neg,
    bool symmetric,
    const std::string& isa
) {
    const int n = static_cast<int>(U.shape(0));
    const int d = static_cast<int>(U.shape(1));
    const auto kind = parse_isa(isa);
    relu_cone::PackParams p{beta, a_band, b_band, s_minus_max, lam_gap, lam_neg, symmetric};

    auto* buf = new float[static_cast<size_t>(n) * static_cast<size_t>(d)];
    nb::capsule owner(buf, [](void* ptr) noexcept { delete[] static_cast<float*>(ptr); });
    if (kind == relu_cone::IsaKind::Scalar) {
        relu_cone::asym_cone_grad_scalar(U.data(), buf, n, d, p);
    } else if (kind == relu_cone::IsaKind::Avx2) {
        relu_cone::asym_cone_grad_avx2(U.data(), buf, n, d, p);
    } else {
        relu_cone::asym_cone_grad_avx512(U.data(), buf, n, d, p);
    }
    size_t shape[2] = {static_cast<size_t>(n), static_cast<size_t>(d)};
    return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, 2, shape, owner);
}

nb::ndarray<nb::numpy, float, nb::ndim<2>> py_pack_riemannian(
    F32Mat U_init,
    int steps,
    float lr,
    float beta_start,
    float beta_end,
    float a_band,
    float b_band,
    float s_minus_max,
    float lam_gap,
    float lam_neg,
    bool symmetric,
    const std::string& isa
) {
    const int n = static_cast<int>(U_init.shape(0));
    const int d = static_cast<int>(U_init.shape(1));
    const auto kind = parse_isa(isa);
    relu_cone::PackParams p{beta_start, a_band, b_band, s_minus_max, lam_gap, lam_neg, symmetric};

    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(d);
    auto* buf = new float[total];
    std::memcpy(buf, U_init.data(), total * sizeof(float));
    nb::capsule owner(buf, [](void* ptr) noexcept { delete[] static_cast<float*>(ptr); });
    if (kind == relu_cone::IsaKind::Scalar) {
        relu_cone::pack_riemannian_scalar(buf, n, d, steps, lr, beta_start, beta_end, p);
    } else if (kind == relu_cone::IsaKind::Avx2) {
        relu_cone::pack_riemannian_avx2(buf, n, d, steps, lr, beta_start, beta_end, p);
    } else {
        relu_cone::pack_riemannian_avx512(buf, n, d, steps, lr, beta_start, beta_end, p);
    }
    size_t shape[2] = {static_cast<size_t>(n), static_cast<size_t>(d)};
    return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, 2, shape, owner);
}

nb::tuple py_jumprelu_encode(
    F32Mat X,
    F32Mat W_enc,
    F32Vec b_enc,
    F32Vec theta,
    const std::string& isa
) {
    const int n_vec = static_cast<int>(X.shape(0));
    const int d = static_cast<int>(X.shape(1));
    const int n_lat = static_cast<int>(W_enc.shape(0));
    if (static_cast<int>(W_enc.shape(1)) != d ||
        static_cast<int>(b_enc.shape(0)) != n_lat ||
        static_cast<int>(theta.shape(0)) != n_lat) {
        throw std::invalid_argument("Shape mismatch in jumprelu_encode");
    }
    const auto kind = parse_isa(isa);
    const size_t total = static_cast<size_t>(n_vec) * static_cast<size_t>(n_lat);
    auto* z_buf = new float[total];
    auto* m_buf = new uint8_t[total];
    nb::capsule z_own(z_buf, [](void* ptr) noexcept { delete[] static_cast<float*>(ptr); });
    nb::capsule m_own(m_buf, [](void* ptr) noexcept { delete[] static_cast<uint8_t*>(ptr); });

    if (kind == relu_cone::IsaKind::Scalar) {
        relu_cone::jumprelu_encode_scalar(X.data(), W_enc.data(), b_enc.data(), theta.data(), z_buf, m_buf, n_vec, n_lat, d);
    } else if (kind == relu_cone::IsaKind::Avx2) {
        relu_cone::jumprelu_encode_avx2(X.data(), W_enc.data(), b_enc.data(), theta.data(), z_buf, m_buf, n_vec, n_lat, d);
    } else {
        relu_cone::jumprelu_encode_avx512(X.data(), W_enc.data(), b_enc.data(), theta.data(), z_buf, m_buf, n_vec, n_lat, d);
    }
    size_t shape[2] = {static_cast<size_t>(n_vec), static_cast<size_t>(n_lat)};
    auto z_arr = nb::ndarray<nb::numpy, float, nb::ndim<2>>(z_buf, 2, shape, z_own);
    auto m_arr = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(m_buf, 2, shape, m_own);
    return nb::make_tuple(z_arr, m_arr);
}

nb::tuple py_topk_encode(
    F32Mat X,
    F32Mat W_enc,
    F32Vec b_enc,
    int k_active,
    const std::string& isa
) {
    const int n_vec = static_cast<int>(X.shape(0));
    const int d = static_cast<int>(X.shape(1));
    const int n_lat = static_cast<int>(W_enc.shape(0));
    if (static_cast<int>(W_enc.shape(1)) != d || static_cast<int>(b_enc.shape(0)) != n_lat) {
        throw std::invalid_argument("Shape mismatch in topk_encode");
    }
    const auto kind = parse_isa(isa);
    const size_t total = static_cast<size_t>(n_vec) * static_cast<size_t>(k_active);
    auto* v_buf = new float[total];
    auto* i_buf = new int32_t[total];
    nb::capsule v_own(v_buf, [](void* ptr) noexcept { delete[] static_cast<float*>(ptr); });
    nb::capsule i_own(i_buf, [](void* ptr) noexcept { delete[] static_cast<int32_t*>(ptr); });

    if (kind == relu_cone::IsaKind::Scalar) {
        relu_cone::topk_encode_scalar(X.data(), W_enc.data(), b_enc.data(), v_buf, i_buf, n_vec, n_lat, d, k_active);
    } else if (kind == relu_cone::IsaKind::Avx2) {
        relu_cone::topk_encode_avx2(X.data(), W_enc.data(), b_enc.data(), v_buf, i_buf, n_vec, n_lat, d, k_active);
    } else {
        relu_cone::topk_encode_avx512(X.data(), W_enc.data(), b_enc.data(), v_buf, i_buf, n_vec, n_lat, d, k_active);
    }
    size_t shape[2] = {static_cast<size_t>(n_vec), static_cast<size_t>(k_active)};
    auto v_arr = nb::ndarray<nb::numpy, float, nb::ndim<2>>(v_buf, 2, shape, v_own);
    auto i_arr = nb::ndarray<nb::numpy, int32_t, nb::ndim<2>>(i_buf, 2, shape, i_own);
    return nb::make_tuple(v_arr, i_arr);
}

}  // namespace

NB_MODULE(_relu_cone_ext, m) {
    m.doc() = "ReLU-Cone C++20 Scalar / AVX2 / AVX-512 native engine";
    m.def("gram_audit", &py_gram_audit,
          nb::arg("U"), nb::arg("a_band") = -0.92f, nb::arg("b_band") = -0.30f,
          nb::arg("check_band") = true, nb::arg("isa") = "avx512");
    m.def("asym_cone_grad", &py_asym_cone_grad,
          nb::arg("U"), nb::arg("beta") = 16.0f, nb::arg("a_band") = -0.92f,
          nb::arg("b_band") = -0.30f, nb::arg("s_minus_max") = 0.35f,
          nb::arg("lam_gap") = 0.0f, nb::arg("lam_neg") = 0.0f,
          nb::arg("symmetric") = false, nb::arg("isa") = "avx512");
    m.def("pack_riemannian", &py_pack_riemannian,
          nb::arg("U_init"), nb::arg("steps") = 200, nb::arg("lr") = 0.25f,
          nb::arg("beta_start") = 8.0f, nb::arg("beta_end") = 32.0f,
          nb::arg("a_band") = -0.92f, nb::arg("b_band") = -0.30f,
          nb::arg("s_minus_max") = 0.35f, nb::arg("lam_gap") = 0.0f,
          nb::arg("lam_neg") = 0.0f, nb::arg("symmetric") = false,
          nb::arg("isa") = "avx512");
    m.def("jumprelu_encode", &py_jumprelu_encode,
          nb::arg("X"), nb::arg("W_enc"), nb::arg("b_enc"), nb::arg("theta"),
          nb::arg("isa") = "avx512");
    m.def("topk_encode", &py_topk_encode,
          nb::arg("X"), nb::arg("W_enc"), nb::arg("b_enc"), nb::arg("k_active"),
          nb::arg("isa") = "avx512");
}
