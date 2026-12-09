// Compiled with -mavx2 -mavxvnniint8. _mm256_dpbssd_epi32(src, a, b): for each int32 lane,
// src += a[4j]*b[4j] + ... + a[4j+3]*b[4j+3] with a and b both SIGNED bytes. That replaces the
// sign/maddubs/madd trick of kernels_avx2.h with one instruction, and it also accepts -128.
#include <immintrin.h>

#include "kernels.h"
#include "kernels_avx2.h"  // hsum_epi32

namespace hnsw {
int32_t vnni_dot_i8i8(const int8_t* a, const int8_t* b, int d) {
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  int i = 0;
  for (; i + 64 <= d; i += 64) {
    s0 = _mm256_dpbssd_epi32(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    s1 = _mm256_dpbssd_epi32(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32)));
  }
  for (; i + 32 <= d; i += 32)
    s0 = _mm256_dpbssd_epi32(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
  int32_t s = hnsw_avx2::hsum_epi32(_mm256_add_epi32(s0, s1));
  for (; i < d; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
}
}  // namespace hnsw
