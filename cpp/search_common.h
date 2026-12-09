// Plain data shared by module.cpp and the two ISA translation units (search_scalar.cpp, search_avx2.cpp).
// Only structs and declarations live here: no inline function bodies, so nothing in this header can be
// compiled twice with different flags and then merged by the linker (the ODR trap described in kernels.h).
#pragma once
#include <cstdint>

namespace hnsw {

// A (score, id) pair. Both heaps order by the pair, like Numba's heapq on (score, id) tuples.
struct Item {
  float s;
  int32_t id;
};

// Read-only view of the NumPy arrays of one HNSWIndex (zero copy; the Python side keeps them alive).
struct GraphView {
  const void* vecs;      // float32 [n, dim] or int8 [n, dim]
  const float* scale;    // int8 index: one scale per row, else unused
  const int32_t* l0;     // layer-0 links [n, M0] and their counts [n]
  const int32_t* c0;
  const int32_t* up;     // upper layers [rows, depth, M] and counts [rows, depth]
  const int32_t* cu;
  const int32_t* slot;   // row of `up` for each node, -1 if the node is only on layer 0
  const int32_t* levels; // top layer of each node
  int32_t entry;
  int64_t n;             // rows allocated (capacity), not rows in use: ids are < n
  int dim, M0, M, depth;
  bool i8;
};

// Per-thread working memory, allocated once and reused by every query (no allocation in the search).
struct Scratch {
  Item* cand = nullptr;        // candidate heap. Every node is pushed at most once (it is marked visited
                               // first), so n + 1 slots can never overflow: no growth path needed.
  Item* found = nullptr;       // result heap, ef + 1 slots; grows only if a later query uses a bigger ef
  int found_cap = 0;
  int32_t* todo = nullptr;     // unvisited neighbors of the node being expanded (prefetch mode 3 and 4)
  uint16_t* vis16 = nullptr;   // visited tags, 2 bytes per node
  uint16_t tag16 = 0;
  int64_t* vis64 = nullptr;    // 8 bytes per node, like Numba's array: only the "naive" and "heaps" rungs
  int64_t tag64 = 0;
  long growths = 0;            // buffer reallocations after construction (stats(): must stay flat)
  long queries = 0;
  ~Scratch();                  // module.cpp
};
void scratch_init(Scratch&, const GraphView&);       // module.cpp (baseline flags)
void scratch_reserve_found(Scratch&, int cap);       // module.cpp: grows `found`, counts it
void scratch_need_vis64(Scratch&, const GraphView&); // module.cpp

// The ladder of optimizations (SPEC 5, M3): each is one template instantiation, timed in one process.
//   naive   std::priority_queue per query, int64 visited tags, no prefetch      (scalar namespace only)
//   heaps   + fixed, reused heaps (still int64 tags)                            (scalar namespace only)
//   pf0     + uint16 visited tags            (scalar: "visited16", avx2: "simd")
//   pf1..6  + prefetch: 1 = next neighbor's first line (hnswlib), 2 = next neighbor's whole vector,
//           3 = every unvisited neighbor up front, 4 = 3 + the next candidate's link list,
//           5, 6 = 3 and 4 with the row prefetched into L2 (_MM_HINT_T1) instead of L1
//   pf4_v64 ablation: mode 4 with int64 visited tags again (what uint16 tags are worth on the final code)
enum Rung { R_NAIVE = 0, R_HEAPS = 1, R_PF0 = 2, R_PF1 = 3, R_PF2 = 4, R_PF3 = 5, R_PF4 = 6, R_PF5 = 7, R_PF6 = 8, R_PF4_V64 = 9, R_COUNT = 10 };

// One query: descent + layer-0 search. Writes up to k results, best first, returns how many.
using QueryFn = int (*)(const GraphView&, Scratch&, const float* q, int k, int ef, int32_t* ids, float* scores);
QueryFn scalar_query_fn(int rung, bool i8);  // search_scalar.cpp, nullptr if the rung does not exist there
QueryFn avx2_query_fn(int rung, bool i8);    // search_avx2.cpp

}  // namespace hnsw
