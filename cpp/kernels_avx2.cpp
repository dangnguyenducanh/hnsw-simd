// Compiled with -mavx2 -mfma (see CMakeLists.txt). Nothing here may run unless cpu_features() says so.
#include "kernels.h"
#include "kernels_avx2.h"

namespace hnsw {
const Kernels& avx2_kernels() {
  static const Kernels k{"avx2", hnsw_avx2::dot_f32, hnsw_avx2::dot_i8f32, hnsw_avx2::dot_i8i8};
  return k;
}

float avx2_dot_f32_1acc(const float* a, const float* b, int d) { return hnsw_avx2::dot_f32_1acc(a, b, d); }
}  // namespace hnsw

