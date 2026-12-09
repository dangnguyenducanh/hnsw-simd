// GoogleTest: every kernel against a reference, over awkward dimensions (tails, d < 8, d = 1).
// Buffers are exactly d long (std::vector), so AddressSanitizer flags any read past the end.
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

const std::vector<int> kDims = [] {
  std::vector<int> d;
  for (int i = 1; i <= 70; ++i) d.push_back(i);
  for (int i : {100, 127, 128, 383, 384, 768, 1000}) d.push_back(i);
  return d;
}();

std::vector<float> rand_f32(int d, std::mt19937& g, bool positive = false) {
  std::uniform_real_distribution<float> u(positive ? 0.0f : -1.0f, 1.0f);
  std::vector<float> v(d);
  for (auto& x : v) x = u(g);
  return v;
}

std::vector<int8_t> rand_i8(int d, std::mt19937& g) {
  std::uniform_int_distribution<int> u(-127, 127);  // the quantizer never emits -128
  std::vector<int8_t> v(d);
  for (auto& x : v) x = static_cast<int8_t>(u(g));
  return v;
}

// Reference in double, plus the sum of |a_i b_i| that scales the allowed float32 rounding error.
// (A plain relative error is meaningless when positive and negative terms cancel to ~0.)
struct Ref {
  double dot, abs_sum;
};
Ref ref_f32(const float* a, const float* b, int d) {
  Ref r{0, 0};
  for (int i = 0; i < d; ++i) {
    r.dot += double(a[i]) * b[i];
    r.abs_sum += std::fabs(double(a[i]) * b[i]);
  }
  return r;
}

std::vector<const hnsw::Kernels*> kernel_list() {
  std::vector<const hnsw::Kernels*> k{&hnsw::scalar_kernels()};
  const auto f = hnsw::cpu_features();
  if (f.avx2 && f.fma) k.push_back(&hnsw::avx2_kernels());
  return k;
}

TEST(Kernels, F32MatchesDoubleReference) {
  std::mt19937 g(1);
  for (auto* k : kernel_list())
    for (int d : kDims)
      for (int rep = 0; rep < 5; ++rep) {
        auto a = rand_f32(d, g), b = rand_f32(d, g);
        Ref r = ref_f32(a.data(), b.data(), d);
        // 1e-5 of sum|a_i b_i| is ~170 float eps: far above summation-order noise, far below a wrong lane.
        ASSERT_NEAR(k->dot_f32(a.data(), b.data(), d), r.dot, 1e-5 * r.abs_sum) << k->name << " d=" << d;
      }
}

TEST(Kernels, F32RelativeErrorOnPositiveData) {  // no cancellation: the plain relative error is meaningful
  std::mt19937 g(2);
  for (auto* k : kernel_list())
    for (int d : kDims) {
      auto a = rand_f32(d, g, true), b = rand_f32(d, g, true);
      Ref r = ref_f32(a.data(), b.data(), d);
      ASSERT_NEAR(k->dot_f32(a.data(), b.data(), d) / r.dot, 1.0, 1e-5) << k->name << " d=" << d;
    }
}

TEST(Kernels, I8F32MatchesDoubleReference) {
  std::mt19937 g(3);
  for (auto* k : kernel_list())
    for (int d : kDims) {
      auto c = rand_i8(d, g);
      auto q = rand_f32(d, g);
      Ref r{0, 0};
      for (int i = 0; i < d; ++i) {
        r.dot += double(c[i]) * q[i];
        r.abs_sum += std::fabs(double(c[i]) * q[i]);
      }
      ASSERT_NEAR(k->dot_i8f32(c.data(), q.data(), d), r.dot, 1e-5 * r.abs_sum) << k->name << " d=" << d;
    }
}

int64_t ref_i8(const int8_t* a, const int8_t* b, int d) {
  int64_t s = 0;
  for (int i = 0; i < d; ++i) s += int64_t(a[i]) * b[i];
  return s;
}

TEST(Kernels, I8I8ExactlyEqual) {  // integer sums are exact, so any difference is a bug
  std::mt19937 g(4);
  for (auto* k : kernel_list())
    for (int d : kDims)
      for (int rep = 0; rep < 5; ++rep) {
        auto a = rand_i8(d, g), b = rand_i8(d, g);
        ASSERT_EQ(k->dot_i8i8(a.data(), b.data(), d), ref_i8(a.data(), b.data(), d)) << k->name << " d=" << d;
      }
}

// Worst cases for the maddubs trick: every pair is at +-127 (pair sum 32,258 = the int16 headroom limit),
// all positive, all negative, and mixed signs.
TEST(Kernels, I8I8ExtremeCodes) {
  for (auto* k : kernel_list())
    for (int d : kDims)
      for (int sa : {1, -1})
        for (int sb : {1, -1}) {
          std::vector<int8_t> a(d, static_cast<int8_t>(127 * sa)), b(d, static_cast<int8_t>(127 * sb));
          ASSERT_EQ(k->dot_i8i8(a.data(), b.data(), d), ref_i8(a.data(), b.data(), d)) << k->name << " d=" << d;
          for (int i = 0; i < d; ++i) b[i] = static_cast<int8_t>((i % 2 ? 127 : -127));
          ASSERT_EQ(k->dot_i8i8(a.data(), b.data(), d), ref_i8(a.data(), b.data(), d)) << k->name << " d=" << d;
        }
}

TEST(Kernels, Avx2OneAccumulatorAgrees) {
  if (!hnsw::cpu_features().avx2) GTEST_SKIP() << "no AVX2";
  std::mt19937 g(5);
  for (int d : kDims) {
    auto a = rand_f32(d, g), b = rand_f32(d, g);
    Ref r = ref_f32(a.data(), b.data(), d);
    ASSERT_NEAR(hnsw::avx2_dot_f32_1acc(a.data(), b.data(), d), r.dot, 1e-5 * r.abs_sum) << "d=" << d;
  }
}

TEST(Kernels, VnniI8I8ExactlyEqual) {
  if (!hnsw::cpu_features().avxvnniint8) GTEST_SKIP() << "no AVX-VNNI-INT8";
  std::mt19937 g(6);
  for (int d : kDims) {
    auto a = rand_i8(d, g), b = rand_i8(d, g);
    ASSERT_EQ(hnsw::vnni_dot_i8i8(a.data(), b.data(), d), ref_i8(a.data(), b.data(), d)) << "d=" << d;
    std::vector<int8_t> m(d, -127), p(d, 127);  // dpbssd has no saturation: -127 * 127 * d must be exact
    ASSERT_EQ(hnsw::vnni_dot_i8i8(m.data(), p.data(), d), ref_i8(m.data(), p.data(), d)) << "d=" << d;
  }
}

TEST(Dispatch, BestKernelsFollowsCpu) {
  const auto f = hnsw::cpu_features();
  EXPECT_STREQ(hnsw::best_kernels().name, (f.avx2 && f.fma) ? "avx2" : "scalar");
}

}  // namespace
