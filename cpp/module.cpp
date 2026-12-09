// pybind11 module _hnswcpp: CPU detection, kernel selection, the three dot kernels (exposed so Python tests
// can see which ISA is really running), and `Graph`, the query path of an HNSWIndex (descent + layer-0 search,
// single query or a batch over threads).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "kernels.h"
#include "search_common.h"

#ifndef HNSW_MODULE_NAME
#define HNSW_MODULE_NAME _hnswcpp  // a second build (-march=native) gets another name so both can be loaded
#endif

namespace py = pybind11;

// --- Scratch (declared in search_common.h; defined here, in the baseline-flags translation unit) ---------
namespace hnsw {
Scratch::~Scratch() {
  std::free(cand);
  std::free(found);
  std::free(todo);
  std::free(vis16);
  std::free(vis64);
}

void scratch_init(Scratch& S, const GraphView& g) {
  // malloc, not calloc, for cand: pages are touched only as the heap actually grows. vis16 must start at 0.
  S.cand = static_cast<Item*>(std::malloc(sizeof(Item) * (static_cast<size_t>(g.n) + 1)));
  S.todo = static_cast<int32_t*>(std::malloc(sizeof(int32_t) * static_cast<size_t>(g.M0)));
  S.vis16 = static_cast<uint16_t*>(std::calloc(static_cast<size_t>(g.n), sizeof(uint16_t)));
  if (!S.cand || !S.todo || !S.vis16) throw std::bad_alloc();
}

void scratch_reserve_found(Scratch& S, int cap) {
  if (cap <= S.found_cap) return;
  void* p = std::realloc(S.found, sizeof(Item) * static_cast<size_t>(cap));
  if (!p) throw std::bad_alloc();
  if (S.found_cap > 0) ++S.growths;  // the first allocation is setup, not growth
  S.found = static_cast<Item*>(p);
  S.found_cap = cap;
}

void scratch_need_vis64(Scratch& S, const GraphView& g) {
  S.vis64 = static_cast<int64_t*>(std::calloc(static_cast<size_t>(g.n), sizeof(int64_t)));
  if (!S.vis64) throw std::bad_alloc();
}
}  // namespace hnsw

namespace {

const hnsw::Kernels* g_kernels = nullptr;

bool avx2_usable() {
  const hnsw::CpuFeatures f = hnsw::cpu_features();
  return f.avx2 && f.fma;
}

void set_kernel(const std::string& name) {
  if (name == "auto") {
    g_kernels = &hnsw::best_kernels();
  } else if (name == "scalar") {
    g_kernels = &hnsw::scalar_kernels();
  } else if (name == "avx2") {
    // Never hand out AVX2 code on a CPU without it: the first instruction would be SIGILL.
    if (!avx2_usable()) throw std::runtime_error("this CPU has no AVX2+FMA");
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

// Which prefetch mode "best" means, per [kernel namespace: scalar, avx2][int8 index?]. Chosen from the
// prefetch grid of perf_ladder.py (PERF_LOG.md, R5): mode 4 won in all four cells (f32/int8 x scalar/avx2) at
// ef = 32 and 128. Changing it changes every benchmark that uses "best".
constexpr int kBestRung[2][2] = {{hnsw::R_PF4, hnsw::R_PF4}, {hnsw::R_PF4, hnsw::R_PF4}};

// "naive" | "heaps" | "visited16" | "simd" | "prefetch1".."prefetch6" | "best", optionally "scalar:" or "avx2:"
// in front to pick the kernel namespace (the default is the one the rung is named for; "best" follows
// set_kernel). Unknown names and rungs that do not exist in that namespace are errors, not fallbacks.
hnsw::QueryFn resolve(std::string name, bool i8) {
  int isa = -1;
  if (auto c = name.find(':'); c != std::string::npos) {
    const std::string p = name.substr(0, c);
    if (p != "scalar" && p != "avx2") throw std::invalid_argument("unknown kernel prefix '" + p + "'");
    isa = (p == "avx2");
    name = name.substr(c + 1);
  }
  int rung = -1, def_isa = 1;
  if (name == "naive") rung = hnsw::R_NAIVE, def_isa = 0;
  else if (name == "heaps") rung = hnsw::R_HEAPS, def_isa = 0;
  else if (name == "visited16") rung = hnsw::R_PF0, def_isa = 0;
  else if (name == "simd") rung = hnsw::R_PF0;
  else if (name.size() == 9 && name.compare(0, 8, "prefetch") == 0 && name[8] >= '1' && name[8] <= '6')
    rung = hnsw::R_PF0 + (name[8] - '0');
  else if (name == "prefetch4_vis64") rung = hnsw::R_PF4_V64;
  else if (name == "best") def_isa = std::strcmp(g_kernels->name, "avx2") == 0;
  else throw std::invalid_argument("unknown rung '" + name + "'");
  if (isa < 0) isa = def_isa;
  if (name == "best") rung = kBestRung[isa][i8];
  if (isa && !avx2_usable()) throw std::runtime_error("this CPU has no AVX2+FMA");
  hnsw::QueryFn fn = isa ? hnsw::avx2_query_fn(rung, i8) : hnsw::scalar_query_fn(rung, i8);
  if (!fn) throw std::invalid_argument("rung '" + name + "' does not exist for this kernel namespace");
  return fn;
}

template <class T>
const T* checked(const py::array& a, const char* what, int ndim) {
  if (!a.dtype().is(py::dtype::of<T>())) throw std::invalid_argument(std::string(what) + ": wrong dtype");
  if (a.ndim() != ndim) throw std::invalid_argument(std::string(what) + ": wrong number of dimensions");
  if (!(a.flags() & py::array::c_style)) throw std::invalid_argument(std::string(what) + ": must be C-contiguous");
  return static_cast<const T*>(a.data());
}

// The query side of one HNSWIndex. It reads the index's NumPy arrays in place (nothing is copied), so the
// arrays are kept alive here and the Python side builds a new Graph whenever it replaces one of them.
class Graph {
 public:
  Graph(py::array vecs, py::array scale, py::array l0, py::array c0, py::array up, py::array cu, py::array slot,
        py::array levels, int entry)
      : refs_{vecs, scale, l0, c0, up, cu, slot, levels} {
    g_.i8 = vecs.dtype().is(py::dtype::of<int8_t>());
    if (!g_.i8 && !vecs.dtype().is(py::dtype::of<float>())) throw std::invalid_argument("vecs must be float32 or int8");
    g_.vecs = g_.i8 ? static_cast<const void*>(checked<int8_t>(vecs, "vecs", 2)) : checked<float>(vecs, "vecs", 2);
    g_.n = vecs.shape(0);
    g_.dim = static_cast<int>(vecs.shape(1));
    g_.l0 = checked<int32_t>(l0, "l0", 2);
    g_.M0 = static_cast<int>(l0.shape(1));
    g_.c0 = checked<int32_t>(c0, "c0", 1);
    g_.up = checked<int32_t>(up, "up", 3);
    g_.depth = static_cast<int>(up.shape(1));
    g_.M = static_cast<int>(up.shape(2));
    g_.cu = checked<int32_t>(cu, "cu", 2);
    g_.slot = checked<int32_t>(slot, "slot", 1);
    g_.levels = checked<int32_t>(levels, "levels", 1);
    g_.scale = checked<float>(scale, "scale", 1);
    const int64_t n = g_.n;
    if (g_.dim < 1 || g_.M0 < 1 || g_.M < 1 || g_.depth < 1) throw std::invalid_argument("empty dimension");
    if (l0.shape(0) != n || c0.shape(0) != n || slot.shape(0) != n || levels.shape(0) != n ||
        cu.shape(0) != up.shape(0) || cu.shape(1) != up.shape(1) || (g_.i8 && scale.shape(0) != n))
      throw std::invalid_argument("array shapes do not agree");
    if (entry < 0 || entry >= n) throw std::invalid_argument("entry out of range");
    g_.entry = entry;
  }

  py::tuple search(Arr<float> q, int k, int ef, const std::string& rung) {
    if (k < 1 || ef < 1) throw std::invalid_argument("k and ef must be >= 1");
    if (q.ndim() != 1 || q.shape(0) != g_.dim) throw std::invalid_argument("query must have shape (dim,)");
    const hnsw::QueryFn fn = resolve(rung, g_.i8);
    const int kk = static_cast<int>(std::min<int64_t>(k, g_.n));  // at most n distinct results exist
    py::array_t<int32_t> ids(kk);
    py::array_t<float> sc(kk);
    int n;
    {
      std::lock_guard<std::mutex> lock(mu_);  // scratch 0 belongs to one query at a time
      n = fn(g_, scratch(0), q.data(), kk, std::max(ef, k), ids.mutable_data(), sc.mutable_data());
    }
    if (n < kk) return py::make_tuple(ids[py::slice(0, n, 1)], sc[py::slice(0, n, 1)]);
    return py::make_tuple(ids, sc);
  }

  // nq queries on `threads` threads, GIL released. Threads take chunks of 16 queries from a shared counter;
  // each owns a Scratch (visited tags and heaps), so they share nothing but the read-only graph.
  py::tuple search_batch(Arr<float> Q, int k, int ef, int threads, const std::string& rung) {
    if (k < 1 || ef < 1 || threads < 1 || threads > 256) throw std::invalid_argument("need k, ef >= 1 and 1 <= threads <= 256");
    if (Q.ndim() != 2 || Q.shape(1) != g_.dim) throw std::invalid_argument("queries must have shape (n, dim)");
    const hnsw::QueryFn fn = resolve(rung, g_.i8);
    const int64_t nq = Q.shape(0);
    py::array_t<int32_t> ids({nq, static_cast<int64_t>(k)});
    py::array_t<float> sc({nq, static_cast<int64_t>(k)});
    int32_t* idp = ids.mutable_data();
    float* scp = sc.mutable_data();
    std::fill(idp, idp + nq * k, -1);
    std::fill(scp, scp + nq * k, -std::numeric_limits<float>::infinity());
    const float* Qp = Q.data();
    const int T = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(threads, nq)));
    const int kk = static_cast<int>(std::min<int64_t>(k, g_.n));
    const int ef_eff = std::max(ef, k);
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mu_);  // released before the GIL is taken back (declared after it)
      for (int t = 0; t < T; ++t) scratch(t);
      std::atomic<int64_t> next{0};
      auto work = [&](int t) {
        Scratch& S = *scratch_[t];
        for (;;) {
          const int64_t lo = next.fetch_add(16);
          if (lo >= nq) break;
          for (int64_t i = lo; i < std::min<int64_t>(lo + 16, nq); ++i)
            fn(g_, S, Qp + i * g_.dim, kk, ef_eff, idp + i * k, scp + i * k);
        }
      };
      std::vector<std::thread> pool;
      for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
      work(0);
      for (auto& th : pool) th.join();
    }
    return py::make_tuple(ids, sc);
  }

  py::dict stats() {
    std::lock_guard<std::mutex> lock(mu_);
    long growths = 0, queries = 0;
    for (auto& s : scratch_) growths += s->growths, queries += s->queries;
    py::dict d;
    d["buffer_growths"] = growths;
    d["queries"] = queries;
    d["scratches"] = scratch_.size();
    return d;
  }

 private:
  using Scratch = hnsw::Scratch;
  Scratch& scratch(size_t t) {
    while (scratch_.size() <= t) {
      auto s = std::make_unique<Scratch>();
      hnsw::scratch_init(*s, g_);
      scratch_.push_back(std::move(s));
    }
    return *scratch_[t];
  }

  std::vector<py::array> refs_;  // keeps the index arrays alive while g_ points into them
  hnsw::GraphView g_{};
  std::vector<std::unique_ptr<Scratch>> scratch_;
  std::mutex mu_;
};

}  // namespace

PYBIND11_MODULE(HNSW_MODULE_NAME, m) {
  m.doc() = "C++ hot path of the HNSW engine: distance kernels and the query path (Graph)";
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

  py::class_<Graph>(m, "Graph")
      .def(py::init<py::array, py::array, py::array, py::array, py::array, py::array, py::array, py::array, int>(),
           py::arg("vecs"), py::arg("scale"), py::arg("l0"), py::arg("c0"), py::arg("up"), py::arg("cu"),
           py::arg("slot"), py::arg("levels"), py::arg("entry"))
      .def("search", &Graph::search, py::arg("q"), py::arg("k"), py::arg("ef"), py::arg("rung") = "best")
      .def("search_batch", &Graph::search_batch, py::arg("Q"), py::arg("k"), py::arg("ef"), py::arg("threads") = 1,
           py::arg("rung") = "best")
      .def("stats", &Graph::stats);
}
