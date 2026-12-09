// Google Benchmark of the distance kernels. Per call, for d in {100, 128, 384, 768}:
//   hot       two rows that stay in L1: the arithmetic limit (throughput; successive calls overlap)
//   cold      a random row of a 256 MB array per call, the query stays hot: what a graph hop pays when
//             the index does not fit in cache. Independent addresses, so the core may overlap several misses.
//   cold_dep  like cold, but the next row index depends on the previous result: no overlap possible, so
//             this is the DRAM *latency* of one distance. (A real beam search is in between: the neighbors
//             of one node are independent, the next node depends on the heap.)
// Every kernel is called through a function pointer (no inlining, no hoisting out of the loop), so each
// row pays the same ~1-2 ns call cost, ours and SimSIMD's alike.
#include <benchmark/benchmark.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "bench_simsimd.h"
#include "kernels.h"

namespace {

constexpr size_t kColdBytes = size_t(256) << 20;

uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

template <class T>
std::vector<T> fill(size_t n, uint64_t seed) {  // touch every page: an untouched mmap page reads as zeros from one shared frame
  std::vector<T> v(n);
  uint64_t s = seed;
  for (auto& x : v) {
    uint64_t r = xorshift(s);
    if constexpr (std::is_floating_point_v<T>) x = static_cast<T>(int(r % 2001) - 1000) / 1000.0f;
    else x = static_cast<T>(int(r % 255) - 127);  // codes in [-127, 127]
  }
  return v;
}

template <class R> uint32_t bits_of(R r) {
  if constexpr (std::is_floating_point_v<R>) return std::bit_cast<uint32_t>(r);
  else return static_cast<uint32_t>(r);
}

enum class Mode { Hot, Cold, ColdDep };

// A: stored row type, B: query type, R: result type.
template <class A, class B, class R>
void run(benchmark::State& st, R (*f)(const A*, const B*, int), Mode mode) {
  const int d = static_cast<int>(st.range(0));
  auto q = fill<B>(d, 7);
  if (mode == Mode::Hot) {
    auto row = fill<A>(d, 9);
    for (auto _ : st) {
      const A* p = row.data();
      benchmark::DoNotOptimize(p);  // forces a reload of the pointer each iteration
      benchmark::DoNotOptimize(f(p, q.data(), d));
    }
  } else {
    const size_t rows = kColdBytes / (size_t(d) * sizeof(A));
    static std::vector<A> big;  // one 256 MB array per element type, reused across benchmarks
    if (big.size() != rows * d) big = fill<A>(rows * d, 11);
    uint64_t s = 88172645463325252ULL;
    uint32_t prev = 0;
    for (auto _ : st) {
      uint64_t r = xorshift(s);
      if (mode == Mode::ColdDep) r += prev * 0x9E3779B97F4A7C15ULL;  // depend on the previous result
      const size_t row = static_cast<size_t>(((r >> 32) * rows) >> 32);
      R v = f(big.data() + row * d, q.data(), d);
      prev = bits_of(v);
      benchmark::DoNotOptimize(prev);
    }
  }
  st.SetBytesProcessed(int64_t(st.iterations()) * d * int64_t(sizeof(A)));  // bytes of the stored row
  st.counters["ns_per_call"] = benchmark::Counter(double(st.iterations()), benchmark::Counter::kIsRate | benchmark::Counter::kInvert, benchmark::Counter::kIs1000);
}

template <class A, class B, class R>
void add(const std::string& group, const std::string& impl, R (*f)(const A*, const B*, int)) {
  for (auto [mode, name] : {std::pair{Mode::Hot, "hot"}, {Mode::Cold, "cold"}, {Mode::ColdDep, "cold_dep"}})
    benchmark::RegisterBenchmark((group + "/" + impl + "/" + name).c_str(),
                                 [f, mode = mode](benchmark::State& st) { run(st, f, mode); })
        ->Arg(100)->Arg(128)->Arg(384)->Arg(768)->MinTime(0.15);
}

}  // namespace

int main(int argc, char** argv) {
  const auto cpu = hnsw::cpu_features();
  add<float, float, float>("f32", "scalar", hnsw::scalar_kernels().dot_f32);
  add<int8_t, float, float>("i8f32", "scalar", hnsw::scalar_kernels().dot_i8f32);
  add<int8_t, int8_t, int32_t>("i8i8", "scalar", hnsw::scalar_kernels().dot_i8i8);
  if (cpu.avx2 && cpu.fma) {
    add<float, float, float>("f32", "avx2_4acc", hnsw::avx2_kernels().dot_f32);
    add<float, float, float>("f32", "avx2_1acc", hnsw::avx2_dot_f32_1acc);
    add<float, float, float>("f32", "simsimd_haswell", simsimd_f32_haswell);
    add<int8_t, float, float>("i8f32", "avx2", hnsw::avx2_kernels().dot_i8f32);
    add<int8_t, int8_t, int32_t>("i8i8", "avx2_maddubs", hnsw::avx2_kernels().dot_i8i8);
    add<int8_t, int8_t, int32_t>("i8i8", "simsimd_haswell", simsimd_i8_haswell);
  }
  if (cpu.avxvnniint8) {
    add<int8_t, int8_t, int32_t>("i8i8", "avx2_vnni", hnsw::vnni_dot_i8i8);
    if (kHaveSierra) add<int8_t, int8_t, int32_t>("i8i8", "simsimd_sierra", simsimd_i8_sierra);
  }
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  return 0;
}
