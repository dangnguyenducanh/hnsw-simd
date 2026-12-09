// SimSIMD wrappers, in their own TU because SimSIMD's Sierra path needs -mavxvnni -mavxvnniint8 and we
// do not want those flags (or its inline functions) anywhere near the benchmark loop. Each wrapper adds
// one non-inlined call, the same as calling our kernels through the Kernels table.
#define SIMSIMD_DYNAMIC_DISPATCH 0
#include <simsimd/simsimd.h>

#include <cstdint>

#include "bench_simsimd.h"

float simsimd_f32_haswell(const float* a, const float* b, int d) {
  simsimd_distance_t r;
  simsimd_dot_f32_haswell(a, b, static_cast<simsimd_size_t>(d), &r);
  return static_cast<float>(r);
}
int32_t simsimd_i8_haswell(const int8_t* a, const int8_t* b, int d) {
  simsimd_distance_t r;
  simsimd_dot_i8_haswell(a, b, static_cast<simsimd_size_t>(d), &r);
  return static_cast<int32_t>(r);
}
#if SIMSIMD_TARGET_SIERRA
int32_t simsimd_i8_sierra(const int8_t* a, const int8_t* b, int d) {
  simsimd_distance_t r;
  simsimd_dot_i8_sierra(a, b, static_cast<simsimd_size_t>(d), &r);
  return static_cast<int32_t>(r);
}
extern const bool kHaveSierra = true;
#else
int32_t simsimd_i8_sierra(const int8_t*, const int8_t*, int) { return 0; }
extern const bool kHaveSierra = false;
#endif
