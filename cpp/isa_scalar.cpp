// SPDX-License-Identifier: MIT
// Pure scalar compilation unit (compiled without /arch:AVX2 or /arch:AVX512).
#include "relu_cone/isa_dispatch.hpp"

namespace relu_cone {

GramAuditResult gram_audit_scalar(const float* U, int n, int d, float a_band, float b_band, bool check_band) {
    return gram_audit_impl<IsaKind::Scalar>(U, n, d, a_band, b_band, check_band);
}

void asym_cone_grad_scalar(const float* U, float* grad_tan, int n, int d, const PackParams& p) {
    asym_cone_grad_impl<IsaKind::Scalar>(U, grad_tan, n, d, p);
}

void pack_riemannian_scalar(float* U, int n, int d, int steps, float lr, float beta_start, float beta_end, const PackParams& p) {
    pack_riemannian_impl<IsaKind::Scalar>(U, n, d, steps, lr, beta_start, beta_end, p);
}

void jumprelu_encode_scalar(const float* X, const float* W, const float* b, const float* theta, float* z, uint8_t* mask, int n_vec, int n_lat, int d) {
    jumprelu_encode_impl<IsaKind::Scalar>(X, W, b, theta, z, mask, n_vec, n_lat, d);
}

void topk_encode_scalar(const float* X, const float* W, const float* b, float* vals, int32_t* idx, int n_vec, int n_lat, int d, int k) {
    topk_encode_impl<IsaKind::Scalar>(X, W, b, vals, idx, n_vec, n_lat, d, k);
}

}  // namespace relu_cone
