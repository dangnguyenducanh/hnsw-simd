// Scalar reference kernels. Plain loops, summed strictly left to right.
// no-tree-vectorize: at -O3 GCC would turn the int32 reduction into SSE/AVX code, and then "C++ scalar"
// in the benchmarks would not be scalar. (Float sums are never auto-vectorized without -ffast-math,
// because that would reorder additions; integer sums are exact in any order, so GCC does it.)
#pragma once
#include <cstdint>

namespace hnsw_scalar {

#define HNSW_SCALAR __attribute__((optimize("no-tree-vectorize")))

HNSW_SCALAR inline float dot_f32(const float* a, const float* b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

HNSW_SCALAR inline float dot_i8f32(const int8_t* c, const float* q, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) s += static_cast<float>(c[i]) * q[i];
  return s;
}

HNSW_SCALAR inline int32_t dot_i8i8(const int8_t* a, const int8_t* b, int d) {
  int32_t s = 0;  // |s| <= d * 127^2, so int32 is exact up to d = 133,000
  for (int i = 0; i < d; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
}

}  // namespace hnsw_scalar
