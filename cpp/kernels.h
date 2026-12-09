// Distance kernels: the three dot products the HNSW query needs, in two ISA flavours.
//
//   dot_f32   : sum a_i * b_i                  (float32 index)
//   dot_i8f32 : sum float(c_i) * q_i           (int8 index, float query; caller multiplies by the row scale)
//   dot_i8i8  : sum c_i * e_i  (int32, exact)  (int8 index, quantized query; optional experiment O2)
//
// Similarity is a plain dot product because every stored vector and query is L2-normalized once
// (search.py), so cosine == dot product and no division is needed in the hot loop.
//
// ISA safety: the scalar kernels (kernels_scalar.h) and the AVX2 kernels (kernels_avx2.h) live in
// different namespaces and different translation units. Only kernels_avx2.cpp / search_avx2.cpp are
// compiled with -mavx2 -mfma, so the linker can never replace a scalar inline function by an AVX2 copy
// of the same symbol (the classic ODR trap with `inline` functions and per-file flags).
#pragma once
#include <cstdint>

namespace hnsw {

// One row of function pointers per ISA. Used for dispatch from Python and for tests/benchmarks.
// (The search loop in step 2 does not go through pointers: it is a template on the namespace, so the
// kernel is inlined. A pointer call per distance would cost more than the 8-wide FMA it saves.)
struct Kernels {
  const char* name;
  float (*dot_f32)(const float*, const float*, int);
  float (*dot_i8f32)(const int8_t*, const float*, int);
  int32_t (*dot_i8i8)(const int8_t*, const int8_t*, int);
};

struct CpuFeatures {
  bool avx2, fma, avx512f, avxvnniint8;
};

CpuFeatures cpu_features();            // CPUID based; avx2/fma also check the OS saves ymm state
const Kernels& scalar_kernels();       // kernels_scalar.cpp
const Kernels& avx2_kernels();         // kernels_avx2.cpp (call only if cpu_features().avx2 && .fma)
const Kernels& best_kernels();         // avx2 if the CPU has avx2 + fma, else scalar

}  // namespace hnsw

// Benchmark/test-only variants, not part of the dispatch table.
namespace hnsw {
float avx2_dot_f32_1acc(const float* a, const float* b, int d);  // one accumulator: shows the FMA latency chain
// AVX-VNNI-INT8 (_mm256_dpbssd_epi32: signed x signed bytes, 4 products per int32 lane, no saturation).
// Call only if cpu_features().avxvnniint8. Optional: kernels_vnni.cpp is compiled with -mavxvnniint8.
int32_t vnni_dot_i8i8(const int8_t* a, const int8_t* b, int d);
}  // namespace hnsw
