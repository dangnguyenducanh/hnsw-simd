// Baseline-ISA translation unit (-O3 -march=x86-64-v2, no AVX). check_isa.sh disassembles this object
// and fails on any ymm/zmm register.
#include "kernels.h"
#include "kernels_scalar.h"

namespace hnsw {
const Kernels& scalar_kernels() {
  static const Kernels k{"scalar", hnsw_scalar::dot_f32, hnsw_scalar::dot_i8f32, hnsw_scalar::dot_i8i8};
  return k;
}
}  // namespace hnsw
