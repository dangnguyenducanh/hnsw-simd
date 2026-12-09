// pybind11 module _hnswcpp. Step 1: CPU detection, kernel selection, and the three dot kernels
// (exposed so Python tests can see which ISA is really running). The Graph search arrives in step 2.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels.h"

namespace py = pybind11;

namespace {

const hnsw::Kernels* g_kernels = nullptr;

void set_kernel(const std::string& name) {
  const hnsw::CpuFeatures f = hnsw::cpu_features();
  if (name == "auto") {
    g_kernels = &hnsw::best_kernels();
  } else if (name == "scalar") {
    g_kernels = &hnsw::scalar_kernels();
  } else if (name == "avx2") {
    // Never hand out AVX2 code on a CPU without it: the first instruction would be SIGILL.
    if (!(f.avx2 && f.fma)) throw std::runtime_error("this CPU has no AVX2+FMA");
    g_kernels = &hnsw::avx2_kernels();
  } else {
    throw std::invalid_argument("kernel must be 'auto', 'scalar' or 'avx2', got '" + name + "'");
  }
}

template <class T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

void same_len(size_t a, size_t b) {
  if (a != b) throw std::invalid_argument("vectors must have the same length");
}

}  // namespace

PYBIND11_MODULE(_hnswcpp, m) {
  m.doc() = "C++ hot path of the HNSW engine (distance kernels; search is added in step 2)";
  const char* env = std::getenv("HNSW_KERNEL");  // lets a benchmark pick a kernel without code changes
  set_kernel(env ? env : "auto");

  m.def("cpu_info", [] {
    const hnsw::CpuFeatures f = hnsw::cpu_features();
    py::dict d;
    d["avx2"] = f.avx2;
    d["fma"] = f.fma;
    d["avx512f"] = f.avx512f;
    d["avxvnniint8"] = f.avxvnniint8;
    d["kernel"] = g_kernels->name;
    return d;
  });
  m.def("set_kernel", &set_kernel, py::arg("name"));

  m.def("dot_f32", [](Arr<float> a, Arr<float> b) {
    same_len(a.size(), b.size());
    return g_kernels->dot_f32(a.data(), b.data(), static_cast<int>(a.size()));
  });
  m.def("dot_i8f32", [](Arr<int8_t> c, Arr<float> q) {  // sum c_i * q_i, without the row scale
    same_len(c.size(), q.size());
    return g_kernels->dot_i8f32(c.data(), q.data(), static_cast<int>(c.size()));
  });
  m.def("dot_i8i8", [](Arr<int8_t> a, Arr<int8_t> b) {
    same_len(a.size(), b.size());
    return g_kernels->dot_i8i8(a.data(), b.data(), static_cast<int>(a.size()));
  });
}
