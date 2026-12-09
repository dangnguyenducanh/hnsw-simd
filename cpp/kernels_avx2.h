// AVX2 + FMA kernels. Include only from translation units compiled with -mavx2 -mfma
// (kernels_avx2.cpp, and search_avx2.cpp in step 2). Every function handles any d:
// 32 elements per iteration, then 8 at a time, then a scalar tail (no out-of-bounds reads).
#pragma once
#include <immintrin.h>

#include <cstdint>

namespace hnsw_avx2 {

// Sum of the 8 float lanes: 256 -> 128 (add halves) -> 64 -> 32 bits.
inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline int32_t hsum_epi32(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

// Four independent accumulators: an FMA has ~4 cycles latency and the core can issue 2 per cycle, so
// one accumulator leaves the FMA units idle ~7 of 8 cycles; four hide most of it (bench_kernels shows it).
inline float dot_f32(const float* a, const float* b, int d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  int i = 0;
  for (; i + 32 <= d; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float s = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < d; ++i) s += a[i] * b[i];
  return s;
}

inline float dot_f32_1acc(const float* a, const float* b, int d) {
  __m256 s0 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float s = hsum(s0);
  for (; i < d; ++i) s += a[i] * b[i];
  return s;
}

// 8 int8 codes -> 8 int32 (sign extend) -> 8 floats, then FMA with the query. The row scale is applied
// once by the caller, not per element.
inline __m256 load_codes_ps(const int8_t* c) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c))));
}

inline float dot_i8f32(const int8_t* c, const float* q, int d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  int i = 0;
  for (; i + 32 <= d; i += 32) {
    s0 = _mm256_fmadd_ps(load_codes_ps(c + i), _mm256_loadu_ps(q + i), s0);
    s1 = _mm256_fmadd_ps(load_codes_ps(c + i + 8), _mm256_loadu_ps(q + i + 8), s1);
    s2 = _mm256_fmadd_ps(load_codes_ps(c + i + 16), _mm256_loadu_ps(q + i + 16), s2);
    s3 = _mm256_fmadd_ps(load_codes_ps(c + i + 24), _mm256_loadu_ps(q + i + 24), s3);
  }
  for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(load_codes_ps(c + i), _mm256_loadu_ps(q + i), s0);
  float s = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < d; ++i) s += static_cast<float>(c[i]) * q[i];
  return s;
}

// i8 x i8 with _mm256_maddubs_epi16(u8, s8): it multiplies UNSIGNED by signed bytes, so use
// |a| as the unsigned operand and sign(b, a) = b * sign(a) as the signed one: |a| * (b * sign(a)) = a * b.
// Each int16 lane holds a pair sum <= 2 * 127 * 127 = 32,258 < 32,767, so it never saturates because the
// quantizer emits codes in [-127, 127] (never -128; |-128| would not fit in the s8 operand's sign trick).
// _mm256_madd_epi16(p, 1) then widens the pairs to int32. SimSIMD widens to int16 first instead, because
// it must also accept -128.
inline int32_t dot_i8i8(const int8_t* a, const int8_t* b, int d) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  int i = 0;
  for (; i + 64 <= d; i += 64) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0)), ones));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a1, a1), _mm256_sign_epi8(b1, a1)), ones));
  }
  for (; i + 32 <= d; i += 32) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0)), ones));
  }
  int32_t s = hsum_epi32(_mm256_add_epi32(s0, s1));
  for (; i < d; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
}

}  // namespace hnsw_avx2
