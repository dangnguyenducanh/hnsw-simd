#pragma once
#include <cstdint>
float simsimd_f32_haswell(const float* a, const float* b, int d);
int32_t simsimd_i8_haswell(const int8_t* a, const int8_t* b, int d);
int32_t simsimd_i8_sierra(const int8_t* a, const int8_t* b, int d);  // saturating _mm256_dpbssds_epi32
extern const bool kHaveSierra;
