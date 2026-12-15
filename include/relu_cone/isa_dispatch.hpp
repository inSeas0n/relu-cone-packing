// SPDX-License-Identifier: MIT
// Cross-ISA entrypoints compiled in isolated translation units (Scalar / AVX2 / AVX-512).
#pragma once

#include <cstdint>

#include "relu_cone/cone_pack.hpp"
#include "relu_cone/gram_audit.hpp"
#include "relu_cone/sparse_encode.hpp"

namespace relu_cone {

GramAuditResult gram_audit_scalar(const float* U, int n, int d, float a_band, float b_band, bool check_band);
GramAuditResult gram_audit_avx2(const float* U, int n, int d, float a_band, float b_band, bool check_band);
GramAuditResult gram_audit_avx512(const float* U, int n, int d, float a_band, float b_band, bool check_band);

void asym_cone_grad_scalar(const float* U, float* grad_tan, int n, int d, const PackParams& p);
void asym_cone_grad_avx2(const float* U, float* grad_tan, int n, int d, const PackParams& p);
void asym_cone_grad_avx512(const float* U, float* grad_tan, int n, int d, const PackParams& p);

void pack_riemannian_scalar(float* U, int n, int d, int steps, float lr, float beta_start, float beta_end, const PackParams& p);
void pack_riemannian_avx2(float* U, int n, int d, int steps, float lr, float beta_start, float beta_end, const PackParams& p);
void pack_riemannian_avx512(float* U, int n, int d, int steps, float lr, float beta_start, float beta_end, const PackParams& p);

void jumprelu_encode_scalar(const float* X, const float* W, const float* b, const float* theta, float* z, uint8_t* mask, int n_vec, int n_lat, int d);
void jumprelu_encode_avx2(const float* X, const float* W, const float* b, const float* theta, float* z, uint8_t* mask, int n_vec, int n_lat, int d);
void jumprelu_encode_avx512(const float* X, const float* W, const float* b, const float* theta, float* z, uint8_t* mask, int n_vec, int n_lat, int d);

void topk_encode_scalar(const float* X, const float* W, const float* b, float* vals, int32_t* idx, int n_vec, int n_lat, int d, int k);
void topk_encode_avx2(const float* X, const float* W, const float* b, float* vals, int32_t* idx, int n_vec, int n_lat, int d, int k);
void topk_encode_avx512(const float* X, const float* W, const float* b, float* vals, int32_t* idx, int n_vec, int n_lat, int d, int k);

}  // namespace relu_cone
