// CPU feature detection and the runtime choice of kernel family.
#include <cpuid.h>

#include "kernels.h"

namespace hnsw {

CpuFeatures cpu_features() {
  __builtin_cpu_init();
  CpuFeatures f{};
  // __builtin_cpu_supports also checks that the OS saves the ymm/zmm state (XGETBV), which a bare
  // CPUID bit does not guarantee.
  f.avx2 = __builtin_cpu_supports("avx2");
  f.fma = __builtin_cpu_supports("fma");
  f.avx512f = __builtin_cpu_supports("avx512f");
  // AVX-VNNI-INT8 is CPUID leaf 7, sub-leaf 1, EDX bit 4. Linux 6.8 does not list it in /proc/cpuinfo.
  unsigned a, b, c, d;
  f.avxvnniint8 = f.avx2 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((d >> 4) & 1);
  return f;
}

const Kernels& best_kernels() {
  CpuFeatures f = cpu_features();
  return (f.avx2 && f.fma) ? avx2_kernels() : scalar_kernels();
}

}  // namespace hnsw
