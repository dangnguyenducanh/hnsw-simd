// The query: greedy descent on the upper layers + beam search on layer 0, a line-for-line port of
// `_descend` and `_search_layer` in hnsw.py (Malkov & Yashunin, Alg. 5 and Alg. 2).
//
// This is NOT an ordinary header. search_scalar.cpp and search_avx2.cpp each define HNSW_NS to their
// own kernel namespace (hnsw_scalar / hnsw_avx2) and include it, after including that namespace's kernels.
// Everything below therefore lands in the ISA's own namespace: `dot_f32` is that ISA's kernel and every
// helper (heap, prefetch, visited tags) has a different symbol name in each object file. The linker can
// never replace the scalar copy of a helper with an AVX2-compiled one.
//
// Tie rules that decide strict equality with Numba (SPEC 3.2): both heaps order by the pair (score, id);
// a node enters the result set only if its score is strictly greater than the worst kept score; the search
// stops when the best candidate scores strictly below the worst kept result. The final list is ordered by
// (score, id) descending, which is what popping Numba's min-heap from the back gives.
#ifndef HNSW_NS
#error "define HNSW_NS (the kernel namespace) before including search_impl.h"
#endif
#include <xmmintrin.h>  // _mm_prefetch: SSE, part of the x86-64 baseline

#include <cstdint>
#include <cstring>
#include <type_traits>
#ifdef HNSW_WITH_NAIVE
#include <queue>
#include <vector>
#endif

#include "search_common.h"

namespace HNSW_NS {

using hnsw::GraphView;
using hnsw::Item;
using hnsw::QueryFn;
using hnsw::Scratch;

// --- heaps ---------------------------------------------------------------------------------------------
struct CandBefore {  // candidate set: best score first, ties: smaller id first (Numba pops (-score, id) min)
  bool operator()(const Item& a, const Item& b) const { return a.s > b.s || (a.s == b.s && a.id < b.id); }
};
struct FoundBefore {  // result set: worst on top, ties: smaller id first (Numba pops (score, id) min)
  bool operator()(const Item& a, const Item& b) const { return a.s < b.s || (a.s == b.s && a.id < b.id); }
};

// Binary heap over caller-owned storage. No capacity check on purpose: Scratch sizes the buffers so that
// they cannot overflow (see search_common.h), and ASan would catch a mistake.
template <class Before>
struct Heap {
  Item* a;
  int n;
  void push(Item x) {
    int i = n++;
    while (i > 0) {
      int p = (i - 1) >> 1;
      if (!Before()(x, a[p])) break;
      a[i] = a[p];
      i = p;
    }
    a[i] = x;
  }
  Item pop() {
    Item top = a[0];
    Item x = a[--n];
    if (n > 0) {
      int i = 0;
      for (;;) {
        int c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && Before()(a[c + 1], a[c])) ++c;
        if (!Before()(a[c], x)) break;
        a[i] = a[c];
        i = c;
      }
      a[i] = x;
    }
    return top;
  }
};

// --- scoring and prefetch ------------------------------------------------------------------------------
template <class T>
inline const T* row(const GraphView& g, int32_t x) {
  return static_cast<const T*>(g.vecs) + static_cast<int64_t>(x) * g.dim;
}

// Similarity of stored row x to the query. int8: sum(code * q) in float, then the row scale once, which is
// what Numba's `_score` computes (s * scale[x]).
template <class T>
inline float score(const GraphView& g, int32_t x, const float* q) {
  if constexpr (std::is_same_v<T, float>) {
    return dot_f32(row<T>(g, x), q, g.dim);
  } else {
    return dot_i8f32(row<T>(g, x), q, g.dim) * g.scale[x];
  }
}

// HINT = _MM_HINT_T0 (3): load into L1. _MM_HINT_T1 (2): load into L2 only. A prefetch into L1 holds one of the
// core's ~16 line-fill buffers until the data arrives, which caps how many lines can be in flight; one into L2
// is tracked by the larger L2 queue (modes 5 and 6 test whether that matters).
template <int HINT = _MM_HINT_T0>
inline void pf_line(const void* p) { _mm_prefetch(static_cast<const char*>(p), static_cast<_mm_hint>(HINT)); }

// Every 64-byte line the byte range touches (a row need not start on a line boundary).
template <int HINT = _MM_HINT_T0>
inline void pf_range(const void* p, size_t bytes) {
  uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63};
  const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + bytes - 1) & ~uintptr_t{63};
  for (; a <= e; a += 64) pf_line<HINT>(reinterpret_cast<const void*>(a));
}

// --- descent on layers L..1 ----------------------------------------------------------------------------
// Greedy hill climb: score every neighbor of the current node, move while one scores strictly higher.
// Like Numba's `for nb in _links(g, ep, level)`, the neighbor list is read once per round, before ep moves.
// With prefetch on, all neighbors' rows are requested first (they are all going to be scored).
template <class T, int PF>
inline int32_t descend(const GraphView& g, const float* q) {
  int32_t ep = g.entry;
  float best = score<T>(g, ep, q);
  for (int level = g.levels[ep]; level > 0; --level) {
    for (bool moved = true; moved;) {
      moved = false;
      const int64_t s = g.slot[ep];
      const int32_t* nb = g.up + (s * g.depth + (level - 1)) * g.M;
      const int cnt = g.cu[s * g.depth + (level - 1)];
      if constexpr (PF > 0) {
        for (int i = 0; i < cnt; ++i) pf_range(row<T>(g, nb[i]), g.dim * sizeof(T));
      }
      for (int i = 0; i < cnt; ++i) {
        const float v = score<T>(g, nb[i], q);
        if (v > best) {
          ep = nb[i];
          best = v;
          moved = true;
        }
      }
    }
  }
  return ep;
}

// --- layer-0 beam search -------------------------------------------------------------------------------
template <class Tag>
inline Tag next_tag(const GraphView& g, Scratch& S, Tag*& vis) {
  if constexpr (sizeof(Tag) == 2) {
    // Generation counter: "seen in this query" is vis[x] == tag, so nothing is cleared per query. The array
    // is cleared only when the 16-bit counter wraps (every 65,535 queries).
    if (++S.tag16 == 0) {
      std::memset(S.vis16, 0, static_cast<size_t>(g.n) * sizeof(uint16_t));
      S.tag16 = 1;
    }
    vis = S.vis16;
    return S.tag16;
  } else {
    if (!S.vis64) hnsw::scratch_need_vis64(S, g);
    vis = S.vis64;
    return ++S.tag64;
  }
}

template <class T, class Tag, int PF>
int query_fast(const GraphView& g, Scratch& S, const float* q, int k, int ef, int32_t* ids, float* scores) {
  ++S.queries;
  if (ef < k) ef = k;  // _query: max(ef, k)
  hnsw::scratch_reserve_found(S, ef + 1);
  const size_t row_bytes = static_cast<size_t>(g.dim) * sizeof(T);
  const int32_t ep = descend<T, PF>(g, q);

  Heap<CandBefore> cand{S.cand, 0};
  Heap<FoundBefore> found{S.found, 0};
  Tag* vis;
  const Tag tag = next_tag<Tag>(g, S, vis);

  vis[ep] = tag;
  const float s0 = score<T>(g, ep, q);
  cand.push({s0, ep});
  found.push({s0, ep});

  // Score node x (already marked visited) and admit it: Alg. 2 lines 11-17.
  auto consider = [&](int32_t x) {
    const float s = score<T>(g, x, q);
    if (found.n < ef || s > found.a[0].s) {
      cand.push({s, x});
      found.push({s, x});
      if (found.n > ef) found.pop();
    }
  };

  while (cand.n > 0) {
    const Item c = cand.pop();
    if (found.n >= ef && c.s < found.a[0].s) break;  // Alg. 2 lines 6-8
    const int32_t* nb = g.l0 + static_cast<int64_t>(c.id) * g.M0;
    const int cnt = g.c0[c.id];
    if constexpr (PF == 4 || PF == 6) {
      // The next node to expand is almost always the new top of the candidate heap: start loading its link
      // list (and count) now, while this node's neighbors are being scored.
      if (cand.n > 0) {
        pf_range(g.l0 + static_cast<int64_t>(cand.a[0].id) * g.M0, sizeof(int32_t) * g.M0);
        pf_line(g.c0 + cand.a[0].id);
      }
    }
    if constexpr (PF >= 3) {
      // Mark every unvisited neighbor and request its whole row, then score them: up to M0 loads in flight
      // instead of one at a time. The visited array (2 bytes per node) is small enough to stay in L2.
      constexpr int HINT = PF >= 5 ? _MM_HINT_T1 : _MM_HINT_T0;
      int m = 0;
      for (int i = 0; i < cnt; ++i) {
        const int32_t x = nb[i];
        if (vis[x] == tag) continue;
        vis[x] = tag;
        S.todo[m++] = x;
        pf_range<HINT>(row<T>(g, x), row_bytes);
      }
      for (int j = 0; j < m; ++j) consider(S.todo[j]);
    } else {
      for (int i = 0; i < cnt; ++i) {
        if constexpr (PF == 1) {  // hnswlib: next neighbor's first line and its visited tag
          if (i + 1 < cnt) {
            pf_line(row<T>(g, nb[i + 1]));
            pf_line(vis + nb[i + 1]);
          }
        } else if constexpr (PF == 2) {  // the same, but the whole row
          if (i + 1 < cnt) {
            pf_range(row<T>(g, nb[i + 1]), row_bytes);
            pf_line(vis + nb[i + 1]);
          }
        }
        const int32_t x = nb[i];
        if (vis[x] == tag) continue;
        vis[x] = tag;
        consider(x);
      }
    }
  }

  // Pop worst first: the j-th pop is rank nf-1-j from the top. Only ranks < k are written.
  const int nf = found.n;
  for (int j = 0; j < nf; ++j) {
    const Item it = found.pop();
    const int r = nf - 1 - j;
    if (r < k) {
      ids[r] = it.id;
      scores[r] = it.s;
    }
  }
  return nf < k ? nf : k;
}

#ifdef HNSW_WITH_NAIVE
// Rung R1, the straightforward port: std::priority_queue and std::vector allocated for every query, 8-byte
// visited tags, no prefetch. Scalar namespace only. Kept as the baseline of the ladder.
template <class T>
int query_naive(const GraphView& g, Scratch& S, const float* q, int k, int ef, int32_t* ids, float* scores) {
  ++S.queries;
  if (ef < k) ef = k;
  const int32_t ep = descend<T, 0>(g, q);
  if (!S.vis64) hnsw::scratch_need_vis64(S, g);
  const int64_t tag = ++S.tag64;
  int64_t* vis = S.vis64;
  struct CandLow { bool operator()(const Item& a, const Item& b) const { return CandBefore()(b, a); } };
  struct FoundLow { bool operator()(const Item& a, const Item& b) const { return FoundBefore()(b, a); } };
  std::priority_queue<Item, std::vector<Item>, CandLow> cand;
  std::priority_queue<Item, std::vector<Item>, FoundLow> found;
  vis[ep] = tag;
  const float s0 = score<T>(g, ep, q);
  cand.push({s0, ep});
  found.push({s0, ep});
  while (!cand.empty()) {
    const Item c = cand.top();
    cand.pop();
    if (static_cast<int>(found.size()) >= ef && c.s < found.top().s) break;
    const int32_t* nb = g.l0 + static_cast<int64_t>(c.id) * g.M0;
    for (int i = 0, cnt = g.c0[c.id]; i < cnt; ++i) {
      const int32_t x = nb[i];
      if (vis[x] == tag) continue;
      vis[x] = tag;
      const float s = score<T>(g, x, q);
      if (static_cast<int>(found.size()) < ef || s > found.top().s) {
        cand.push({s, x});
        found.push({s, x});
        if (static_cast<int>(found.size()) > ef) found.pop();
      }
    }
  }
  std::vector<Item> out(found.size());
  for (size_t j = out.size(); j-- > 0;) {  // pop worst first, fill from the back
    out[j] = found.top();
    found.pop();
  }
  const int n = static_cast<int>(out.size()) < k ? static_cast<int>(out.size()) : k;
  for (int r = 0; r < n; ++r) {
    ids[r] = out[r].id;
    scores[r] = out[r].s;
  }
  return n;
}
#endif

template <class T>
QueryFn pick(int rung) {
  switch (rung) {
#ifdef HNSW_WITH_NAIVE
    case hnsw::R_NAIVE: return &query_naive<T>;
    case hnsw::R_HEAPS: return &query_fast<T, int64_t, 0>;
#endif
    case hnsw::R_PF0: return &query_fast<T, uint16_t, 0>;
    case hnsw::R_PF1: return &query_fast<T, uint16_t, 1>;
    case hnsw::R_PF2: return &query_fast<T, uint16_t, 2>;
    case hnsw::R_PF3: return &query_fast<T, uint16_t, 3>;
    case hnsw::R_PF4: return &query_fast<T, uint16_t, 4>;
    case hnsw::R_PF4_V64: return &query_fast<T, int64_t, 4>;
    case hnsw::R_PF5: return &query_fast<T, uint16_t, 5>;
    case hnsw::R_PF6: return &query_fast<T, uint16_t, 6>;
    default: return nullptr;
  }
}

inline QueryFn lookup(int rung, bool i8) { return i8 ? pick<int8_t>(rung) : pick<float>(rung); }

}  // namespace HNSW_NS
