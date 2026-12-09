# SPEC: hnsw-simd

The contract every build agent follows. If the code and this file disagree, fix one of them and log
the change under "Decisions" in PROGRESS.md. TEAM_RULES.md (`../_briefs/TEAM_RULES.md`) overrides
anything here on resources, git and honesty.

## 1. Goal and the interview story

Port the **search hot path** of the owner's from-scratch HNSW engine
([vector_search-from-scratch](https://github.com/dangnguyenducanh/vector_search-from-scratch),
Python + NumPy + Numba) to C++ behind pybind11, with hand-written AVX2 float32 and int8 distance
kernels, a flat visited set, fixed-capacity heaps and software prefetch. Then measure, on a
noisy shared host, how much each change buys against the Numba version, hnswlib and FAISS.

The question it answers: *where does the time go in a graph ANN query, and what does it take to make
it faster than an already-compiled (LLVM) loop?* A first C++ port (ctypes, branch
`experiment/cpp-backend` of the old repo) gave the same recall but was **0.68–0.87× the Numba speed**,
because the query is bound by random DRAM reads, not arithmetic. This project attacks the real
levers: fewer bytes per hop (int8 codes), memory-level parallelism (prefetch), smaller hot
structures (uint16 visited tags), no allocation per query, and no per-call Python overhead (batch API).

Why a quant firm cares: it is the same work as a low-latency hot path. Profile first, model the
memory system, change one thing at a time, measure with interleaved runs and report spread, and keep
a correctness oracle (the Numba path) that the fast path must match bit for bit where arithmetic allows.

Target CV bullet (placeholders filled only from `results/summary.md`, see §6):

> Ported the search hot path of my from-scratch HNSW engine to C++ (pybind11) with AVX2 float32/int8
> distance kernels and neighbor prefetching: [X]× the Numba version's queries/s at recall@10 = 0.95 on
> [dataset], within [Y]% of hnswlib at equal recall.

## 2. Data

All raw data lives under `data/` (gitignored). Nothing is redistributed. The two required files
already exist on this host (read-only, owned by the old repo); link them, do not copy them.

| name | source | size | schema | use |
|---|---|---|---|---|
| AG News 120k MiniLM | `~/dangnguyenducanh/vtss/vector_search-from-scratch/data/agnews_minilm.npz` (made by the old repo's `real_benchmark.embeddings()`) | 185,088,508 B | `docs` float32 [120000, 384], `queries` float32 [500, 384]; rows already L2-normalized (norm 1.0 checked) | headline dataset (CV bullet), M1 profile, M3 ladder |
| GloVe-100 angular | `~/dangnguyenducanh/vtss/vector_search-from-scratch/data/glove-100-angular.hdf5` = `http://ann-benchmarks.com/glove-100-angular.hdf5` | 485,413,888 B (equals the server's Content-Length, checked 2026-12-09) | `train` float32 [1183514, 100] (not normalized, norms 4–8), `test` float32 [10000, 100], `neighbors` int32 [10000, 100], `distances` float32 [10000, 100]; attr `distance=angular` | ann-benchmarks dataset, 10× the size of AG News |
| SIFT-1M (stretch S1 only) | `http://ann-benchmarks.com/sift-128-euclidean.hdf5` | 525,128,288 B (HEAD 200, 2026-12-09) | `train` [1000000, 128], `test` [10000, 128], `neighbors`, `distances`; euclidean | only if stretch S1 runs (§5, §9) |

**Caching layout.**
```
data/agnews_minilm.npz        -> symlink to the old repo's file (read-only)
data/glove-100-angular.hdf5   -> symlink to the old repo's file (read-only)
data/sift-128-euclidean.hdf5  (downloaded only for stretch S1; delete after the run if disk is short)
```
No index files are cached on disk (disk budget 2 GB; every benchmark builds its indexes and reports the build time).

**Ground truth.**
- AG News: exact top-10 by float64 matmul over the normalized docs (same as the old repo's
  `recall_benchmark.exact_topk`), computed once per run (~1 s).
- GloVe: the file's `neighbors[:, :10]` (ann-benchmarks brute force on angular distance). The engine
  L2-normalizes every vector, so cosine ranking = angular ranking.
- Queries: AG News all 500; GloVe the first 2,000 of 10,000 test queries (timing budget; recall
  standard error at 0.9 is about 0.002 with 20,000 neighbor slots).

**Licences and limits.**
- AG News: built from AG's corpus by Zhang, Zhao, LeCun (2015), HF `fancyzhx/ag_news`; for
  non-commercial research use. Embeddings from `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).
  Not redistributed.
- GloVe Twitter 27B 100-d (Pennington, Socher, Manning 2014, Stanford NLP), packaged by ann-benchmarks
  (MIT code). Not redistributed; README links the download URL.
- SIFT-1M: INRIA TEXMEX corpus (Jégou et al. 2011), research use. Not redistributed.

**Known biases.**
- AG News: 4 topics of 2004 English news; queries are test-set articles from the same distribution;
  about 3% are near-duplicate wire re-posts of training articles (old README), so some queries are easy
  and some scores tie exactly (identical vectors).
- GloVe: Twitter vocabulary with hub words; a hard set for graphs. At `M=16, ef_construction=100` the
  old engine and hnswlib reach only ~0.91 recall@10 at ef=512 (uncommitted measurement in the old repo's
  working tree, 2026-12-09), so recall 0.95 is not the GloVe target (§6).
- Recall is id-based (|found ∩ true top-10| / 10). ann-benchmarks counts a hit when its distance is
  within 1e-3 of the 10th true distance (`ann_benchmarks/plotting/metrics.py`, `knn_threshold`), so our
  recall is slightly stricter on ties. Say so in the README.

**Fallbacks.**
- Symlink target gone: GloVe → download from ann-benchmarks into `data/` (485 MB, reachable).
  AG News → `pip install sentence-transformers datasets` into the quant env and regenerate with the
  old repo's `embeddings()` recipe (CPU, ~15 min); log it.
- ann-benchmarks.com down: SIFT stretch is skipped and the README says so.

## 3. Method

### 3.1 What stays and what is ported

| part | where it runs | why |
|---|---|---|
| store, normalize, int8 quantize (`search.py`) | Python/NumPy, unchanged | not the hot path |
| build, delete repair, connectivity pass (`hnsw.py`) | Numba, unchanged | the bullet is about search; keeping the build identical means both backends search the **same graph** |
| filtered search (`search(filter=...)`) | Numba, unchanged | filter planner and allow-mask walk are out of scope; the C++ path serves unfiltered top-k |
| unfiltered top-k query: greedy descent on upper layers + beam search on layer 0 | **C++** (new), Numba kept as the oracle | the hot path |
| batch queries over threads (`search_batch`, new) | C++ `std::thread`; Numba `prange` twin | multi-thread benchmark needs a fair Numba baseline |

Baseline files are taken from the old repo's committed HEAD `50bb1b1` with
`git -C ~/dangnguyenducanh/vtss/vector_search-from-scratch show HEAD:<file>` (another session edits its
working tree). Record the sha256 of each imported file in PROGRESS.md.

### 3.2 Formulas (with sources)

Similarity. Every stored vector and query is L2-normalized once, so cosine = dot product
(old `search.py`, `normalize`):  s(x, q) = x̂ · q̂, higher is closer.

int8 codes (old `search.py`, `_Store._append`): per stored vector,
 σ_x = max_i |x̂_i| / 127,  c_x = rint(x̂ / σ_x) ∈ [−127, 127]^d,  x̂ ≈ σ_x c_x.
- **i8×f32 score** (what the Numba int8 path computes, old `hnsw.py` `_score`):
  s(x, q) = σ_x · Σ_i float(c_{x,i}) · q_i. The C++ int8 search uses exactly this, so it can be tested
  against Numba.
- **i8×i8 score** (query quantized the same way, σ_q = max|q̂|/127, c_q = rint(q̂/σ_q)):
  s(x, q) ≈ σ_x σ_q Σ_i c_{x,i} c_{q,i}, accumulated exactly in int32 (|Σ| ≤ d·127² = 6,193,152 at d=384).
  Benchmarked in M2; in search only as optional experiment O2.
- AVX2 i8×i8 via `_mm256_maddubs_epi16(abs(a), sign(b, a))` is exact here: both codes are in
  [−127, 127] (the quantizer never emits −128), so each int16 pair sum is ≤ 2·127² = 32,258 < 32,767 and
  never saturates. SimSIMD's `simsimd_dot_i8_haswell` (`include/simsimd/dot.h`, v6.5.16) widens to int16
  and uses `_mm256_madd_epi16` instead, because for general int8 input `sign(−128)` breaks the maddubs
  trick. Both facts go in the README.

HNSW (Malkov & Yashunin, arXiv:1603.09320). The C++ path implements only the query side:
- Level of a node: l = ⌊−ln(U) · m_L⌋, U ~ Uniform(0,1), m_L = 1/ln M (Alg. 1 line 4; §4.1 "a simple
  choice for the optimal mL is 1/ln(M)"). So P(l ≥ j) = M^−j and E[l + 1] = m_L + 1 (eq. 1, §4.2.2).
  Used by the build (unchanged); stated so the owner can explain the graph shape.
- K-NN-SEARCH (Alg. 5): from the entry point, greedy descent with ef = 1 on layers L…1 (lines 4–6), then
  SEARCH-LAYER with ef on layer 0 (line 7), return the best K. The old engine's `_descend` is the greedy
  hill-climb (move while a neighbor scores strictly higher); `_query` calls layer-0 search with
  max(ef, k). The C++ port copies both exactly.
- SEARCH-LAYER (Alg. 2): candidate set C (best first) and result set W (worst on top, size ≤ ef). Pop the
  best c from C; stop when |W| ≥ ef and s(c) < s(worst of W) (Alg. 2 lines 6–8, in similarity terms);
  else for each unvisited neighbor e: mark visited; if |W| < ef or s(e) > s(worst of W), push e to C and W
  and drop W's worst if |W| > ef (lines 10–17).
- Tie order must match the Numba oracle: Numba's `heapq` compares `(score, id)` tuples, so both heaps are
  ordered lexicographically by (score, id); the W-admission test compares the score only, with strict `>`;
  the stop test uses strict `<`. These three details decide the strict equality test (§5, M3).
- Neighbor selection heuristic (Alg. 4), M_max0 = 2M (§4.1: "2·M is a good choice for Mmax0"): build
  only, unchanged.
- Graph memory per node ≈ (M_max0 + m_L·M_max) · 4 B (§4.2.3) = (32 + 16/ln 16) · 4 ≈ 151 B at M=16.

Cost model for a query (M1 tests it; it drives every later decision):
 t_query ≈ t_py + Σ_hops t_hop,  t_hop ≈ deg · (t_visited + t_vec + t_dot) + t_heap,
 bytes/query ≈ n_dist · (d · b + 8) + n_hops · 4 · M_max0,
with b = 4 (f32) or 1 (int8) bytes per dimension and 8 B per int64 visited tag. At AG News
(120k × 384 f32 = 184 MB, int8 = 46 MB, L3 = 36 MB) almost every distance is a DRAM miss: ~1,000–1,500
distances at ~100 ns each is ~100–150 µs, the same order as the measured 143 µs at ef=64. Hypothesis to
test in M1: latency-bound random reads dominate; arithmetic is a minor share.

Metrics:
- recall@10 = (1/|Q|) Σ_q |R_q ∩ G_q| / 10.
- QPS = |Q| / T_pass (per-query mode: a Python loop of single `search()` calls; batch mode: one
  `search_batch` / `knn_query` / `search` call). ann-benchmarks uses 1 / best mean query time; we report
  the **median over interleaved reps** (more conservative on a noisy host) and also min–max.
- QPS@r* = max over ef with recall@10(ef) ≥ r* of QPS(ef). Conservative (no interpolation); the ef grid is
  fine near the thresholds.

### 3.3 Design choices (one line each)

- **Same graph for Numba and every C++ variant** (C++ reads the NumPy arrays in place, zero copy): any
  speed difference is the search code, not a different graph.
- **pybind11 `Graph` view object**, built once and cached on the index; holds references to the arrays;
  rebuilt after `add`, `delete`, `load` (arrays can be reallocated by `np.pad`). Per call only `q`, `k`,
  `ef` cross the boundary.
- **Dispatch once per query, not per distance**: the search loop is a template on the kernel; a `switch`
  on the selected kernel picks the instantiation. A function pointer per distance would block inlining.
- **Runtime ISA dispatch that is real**: the module builds with a portable baseline
  (`-O3 -march=x86-64-v2`); AVX2/FMA code lives in its own translation unit (`cpp/search_avx2.cpp`,
  `-mavx2 -mfma`) inside its own namespace, so the linker cannot hand AVX2 copies of shared inline
  functions to the scalar path. `__builtin_cpu_supports("avx2") && ("fma")` picks it at import.
  A test disassembles the scalar namespace and fails on any `%ymm`/`%zmm` register.
  CMake option `HNSW_NATIVE=ON` compiles everything with `-march=native` (the owner's prompt); PERF_LOG
  compares both.
- **No AVX-512 kernels**: this CPU (Core Ultra 9 285K) has none (CPUID leaf 7 EBX bit 16 = 0), so they
  could not be tested. `cpu_info()` reports it; dispatch falls to AVX2.
- **Optional AVX-VNNI-INT8** (`_mm256_dpbssd_epi32`, signed×signed): CPUID leaf 7.1 EDX bit 4 = 1 here
  (the 6.8 kernel does not list the flag in /proc/cpuinfo). Only for the i8×i8 kernel, only if M2 time allows.
- **No `-ffast-math`**: summation order is written out in each kernel. The scalar kernels carry
  `__attribute__((optimize("no-tree-vectorize")))` so "C++ scalar" really is scalar (GCC would
  auto-vectorize the int32 reduction at -O3).
- **AVX2 f32 kernel: 4 independent 8-wide FMA accumulators** (32 floats per iteration) to hide FMA latency;
  M2 benchmarks 1 vs 4 accumulators to show why. Tail: 8-wide chunks, then scalar.
- **i8×f32 AVX2 kernel**: 8 codes → `_mm256_cvtepi8_epi32` → `_mm256_cvtepi32_ps` → FMA with q; scale once at the end.
- **Visited set: uint16 generation tags** per thread (as hnswlib's `VisitedList`): bump the tag per query,
  `memset` only on wrap (every 65,535 queries). 2 B per node instead of Numba's 8 B: 240 KB at 120k fits L2.
- **W heap: fixed capacity ef+1 array** of (float score, int32 id). **C heap: a reused buffer** that keeps
  its high-water capacity; after warm-up no query allocates. C is not capped at ef because exact Numba tie
  semantics can expand an evicted element whose score ties W's worst; a cap would break the strict test.
  A `stats()` counter of buffer growths proves "no allocation in steady state".
- **Prefetch**: `_mm_prefetch(..., _MM_HINT_T0)`. Modes measured in M3: (P1) hnswlib style, next neighbor's
  first line + its visited tag (`hnswalg.h`, `searchBaseLayerST`); (P2) next neighbor's whole vector;
  (P3) all unvisited neighbors of the expanded node up front, then score them. Keep the fastest.
- **Batch API** releases the GIL; threads pull chunks of 16 queries from an atomic counter; each thread
  owns its visited tags and heaps.

### 3.4 Baselines

| baseline | settings | note |
|---|---|---|
| Numba f32 (old engine, unchanged) | M=16, ef_construction=100, seed 0 | the oracle and the "Numba version" in the bullet |
| Numba int8 | same, `int8=True` | twin of C++ int8 |
| hnswlib 0.8.0 | `space="ip"`, M=16, ef_construction=100, random_seed=0, `set_ef(max(ef, k))` | compiled on this host from the sdist (wheel tag `linux_x86_64`); its setup.py adds `-march=native` unless `HNSWLIB_NO_NATIVE` is set: verify and record |
| FAISS 1.16.1 `IndexHNSWFlat` | `METRIC_INNER_PRODUCT`, M=16 (layer 0 gets 2M), efConstruction=100, `efSearch=ef` | pip wheel; record `faiss.get_compile_options()` |
| NumPy exact | one matmul + argpartition | context only (old README) |
| SimSIMD 6.5.16 (repo now named NumKong) | `simsimd_dot_f32_haswell`, `simsimd_dot_i8_haswell`, `simsimd_dot_i8_sierra` | kernel micro-benchmark only |

All engines get the same normalized float32 vectors (hnswlib and FAISS get `idx.vecs[:n]` of our float
index, so no second normalized copy).

## 4. Repo layout

Flat, reference-style names like the old repo. Keep the C++ small (target ≤ ~600 lines excluding tests
and benchmarks): the owner must explain every line.

```
hnsw-simd/
├── SPEC.md               # this contract
├── PROGRESS.md           # append-only log per milestone + Decisions
├── PERF_LOG.md           # one row per performance change: before/after, spread, load, verdict
├── README.md             # written last (M5)
├── requirements.txt      # Python deps + C++ toolchain notes
├── CMakeLists.txt        # pybind11 module _hnswcpp, test_kernels, bench_kernels; options HNSW_NATIVE, HNSW_SANITIZE
├── search.py             # old engine's vector store + exact FlatIndex, byte-identical to 50bb1b1
├── hnsw.py               # old engine + backend switch + search_batch (diff vs 50bb1b1 kept small and listed)
├── cpp/
│   ├── kernels.h         # dot kernels: scalar and AVX2 for f32, i8×f32, i8×i8 (+ optional VNNI-INT8); cpu detection
│   ├── search_impl.h     # descend + layer-0 beam search, templated on kernel / visited / heap / prefetch
│   ├── search_scalar.cpp # scalar instantiations (baseline flags, namespace hnsw_scalar)
│   ├── search_avx2.cpp   # AVX2 instantiations (-mavx2 -mfma, namespace hnsw_avx2)
│   ├── module.cpp        # pybind11: cpu_info, set_kernel, Graph(search, search_batch, stats)
│   ├── test_kernels.cpp  # GoogleTest: every kernel vs scalar reference
│   └── bench_kernels.cpp # Google Benchmark: our kernels vs SimSIMD, hot and cold rows
├── profile_search.py     # M1: time split + operation counters + memory model -> results/m1_profile.json
├── kernel_benchmark.py   # M2: runs bench_kernels, adds NumPy and Numba timings -> results/kernels.csv
├── perf_ladder.py        # M3: interleaved timing of each optimization rung -> results/ladder_agnews.csv
├── ann_benchmark.py      # M4: all engines on agnews|glove, per-query or batch, 1 or 4 threads -> results/<ds>_<mode>_t<n>.csv
├── summarize.py          # M4/M5: QPS@recall, X and Y, tables -> results/summary.md, recall-vs-QPS plots
├── test_engine.py        # old engine's tests, byte-identical; run with HNSW_BACKEND=numba and =cpp
├── test_cpp.py           # C++ vs Numba equality, batch, dispatch, ISA check, no-allocation check
├── results/              # committed CSV/JSON/MD/PNG (each < 1 MB)
├── data/                 # gitignored: symlinks (and SIFT if S1 runs)
└── logs/                 # gitignored: long-job logs
```

Python API contract (the old signatures do not change):
- `HNSWIndex(dim, M=16, ef_construction=100, seed=0, int8=False, backend=None)`. New optional `backend`:
  `None` → env `HNSW_BACKEND` → `"cpp"` if `_hnswcpp` imports, else `"numba"`. Not saved in files.
- `add`, `search(query, k=10, ef=50, filter=None)`, `delete`, `save`, `load`: same signatures, same return
  types. With `backend="cpp"`, unfiltered `search` runs in C++; filtered search stays on Numba.
- New: `search_batch(queries, k=10, ef=50, threads=1)` → `(ids int32 [nq, k], scores float32 [nq, k])`,
  padded with −1 / −inf when fewer than k results.
- Kernel choice for benchmarks: `_hnswcpp.set_kernel("auto" | "scalar" | "avx2")`, env `HNSW_KERNEL`.
  Raises if the CPU lacks the ISA.

`_hnswcpp` contract:
```
cpu_info() -> {"avx2": bool, "fma": bool, "avx512f": bool, "avxvnniint8": bool, "kernel": str}
set_kernel(name: str) -> None
Graph(vecs, scale, l0, c0, up, cu, slot, levels, entry: int)      # zero-copy views, keeps references
Graph.search(q: float32[dim], k: int, ef: int, rung: str = "best") -> (int32[k'], float32[k'])
Graph.search_batch(Q: float32[nq, dim], k: int, ef: int, threads: int) -> (int32[nq, k], float32[nq, k])
Graph.stats() -> {"buffer_growths": int, ...}
```
`rung` names the M3 ladder instantiations (`naive`, `heaps`, `visited16`, `simd`, `prefetch1|2|3`,
`best`); only `perf_ladder.py` and tests pass it. The kernel family follows `vecs.dtype` (float32 or int8).

## 5. Milestones (owner's prompt) with acceptance checks

Reference values to reproduce (old repo, committed README at 50bb1b1, AG News 120k, M=16, efC=100,
1 core, load ~8):

| ef | Numba recall · µs | hnswlib 0.8.0 | FAISS HNSWFlat | Numba int8 recall · ms |
|---:|---|---|---|---|
| 16 | 0.913 · 59 | 0.914 · 63 | 0.922 · 44 | 0.911 · 0.07 |
| 32 | 0.959 · 87 | 0.957 · 96 | 0.962 · 68 | 0.959 · 0.07 |
| 64 | 0.982 · 143 | 0.982 · 163 | 0.983 · 118 | 0.976 · 0.10 |
| 128 | 0.994 · 255 | 0.995 · 282 | 0.991 · 212 | 0.989 · 0.18 |

Old ctypes C++ attempt (`experiment/cpp-backend:CPP_BACKEND.md`, load 40–49): Numba 119/192/340/675 µs vs
C++ 175/273/461/774 µs at ef 16/32/64/128 (0.68–0.87×); Python wrapper ~5–10 µs per query.
GloVe sanity range (uncommitted, old repo working tree, load 45–65): Numba recall 0.814 at ef=128 and
0.910 at ef=512; hnswlib 0.815 / 0.910. Recall is deterministic, so recall must reproduce; µs will not
(load differs), so only ratios from interleaved runs are compared.

**M1. Profile the hot loops of the Numba engine.**
- Summary in PROGRESS.md of the hot loops (`_search_layer`, `_descend`, `_score`/`_dot`, heaps, visited),
  with line references into `hnsw.py`.
- `profile_search.py` (core 3) on AG News 120k f32 and int8, ef ∈ {16, 32, 64, 128}: per query, time of
  `search()` end to end, of the bare `_query` kernel, and of `_descend` alone, so wrapper = total − kernel and
  layer 0 = kernel − descend; counters from an instrumented copy of `_search_layer` (distance evaluations,
  expansions, heap pushes, visited); bytes/query and achieved GB/s from §3.2; the arithmetic share measured
  by timing the same number of `_dot` calls on cache-resident rows; memory-stall share = 1 − that.
  Profiler named in PERF_LOG: manual `perf_counter` timers + counters (`perf` is blocked; callgrind cannot
  symbolize Numba JIT code).
- Accept: `results/m1_profile.json` written; recall at ef 16/32/64/128 within ±0.005 of the reference
  table; wrapper + descend + layer 0 within 5% of total; the stall-share hypothesis stated as confirmed or
  refuted with the numbers.

**M2. Distance kernels in C++.**
- Kernels: scalar f32, AVX2 f32 (1 and 4 accumulators), scalar and AVX2 i8×f32 (per-vector scale), scalar
  and AVX2 i8×i8 (maddubs), optional VNNI-INT8 i8×i8. Runtime dispatch and `cpu_info()`.
- Google Benchmark at d ∈ {100, 128, 384, 768}: **hot** (same two rows, L1-resident) and **cold** (random
  row of a 256 MB array per call, pseudo-random index); plus SimSIMD haswell f32 / i8 and sierra i8.
  `kernel_benchmark.py` adds NumPy (`np.dot` per Python call, and `X @ q` amortized per row) and Numba
  (`_dot` inside an `@njit` loop, amortized) rows. Output `results/kernels.csv` (ns/call, GB/s) and a
  PERF_LOG table.
- Accept: `ctest` passes (f32 and i8×f32 within relative 1e-5 of the scalar reference, i8×i8 exactly equal,
  d = 1…70, 100, 127, 128, 383, 384, 768, 1000, codes at ±127); AVX2 f32 ≥ 4× scalar f32 at d=384 hot;
  our AVX2 f32 and i8×i8 within ±25% of SimSIMD haswell at d=384 hot, or the gap explained; the cold rows
  show whether d=384 distances are memory-bound (cold/hot ratio reported); ISA check passes.

**M3. Port layer-0 beam search to C++.**
- `cpp/search_impl.h` ports `_descend` + `_search_layer` line for line (tie semantics of §3.2), with the
  flat uint16 visited set, fixed-capacity W heap, reused C buffer and `_mm_prefetch` of the next neighbors.
  `hnsw.py` gets the backend switch and `search_batch` (Numba `prange` twin with per-thread visited rows).
- Optimization ladder, each rung a template instantiation timed **interleaved in one process**
  (`perf_ladder.py`, core 3, AG News 120k, 500 queries, ef = 32 and 128, 9 reps, rotate order per rep):
  R0 Numba; R1 naive port (scalar, int64 tags, `std::priority_queue` allocated per query, no prefetch);
  R2 + fixed/reused heaps; R3 + uint16 visited; R4 + AVX2 f32; R5 + prefetch (P1/P2/P3 grid, keep best);
  R6 int8 index: Numba int8 vs C++ AVX2 i8×f32 + prefetch; R7 `search_batch` 1 thread vs per-query calls;
  R8 4 threads (cores 4–7). Build flags `HNSW_NATIVE=ON` vs OFF as one more PERF_LOG row.
- Optional (only after R0–R8 are logged and tests pass; keep only if faster by more than the rep spread):
  O1 fused layer-0 block (links + vector contiguous per node, hnswlib layout; memory cost reported);
  O2 i8×i8 search (query quantized) with the maddubs or VNNI kernel. Results go to PERF_LOG either way.
- Accept:
  - Strict equality (`test_cpp.py`): data whose every dot product is exact in float32 in any order
    (dim 32, 4 non-zero entries of ±1 per vector, so normalized entries are ±0.5 and scores are multiples
    of 0.25; same for queries; int8 codes are then ±127 and σ_x·Σ is one identical rounding). For f32 and
    int8 indexes, kernels scalar and avx2, ef ∈ {1, 10, 50, 200}, k = 10, 300 queries: C++ ids, order and
    float32 scores identical to Numba. Heavy ties make this a test of the heap and stop-rule semantics.
  - Real data: AG News 120k, every C++ kernel, ef ∈ {16, 32, 64, 128}: ≥ 99% of the 500 queries return the
    same ordered top-10 as Numba, recall@10 equal within ±0.002 → `results/parity_agnews.csv`.
  - `HNSW_BACKEND=numba` and `=cpp` both pass `test_engine.py`; `search_batch(threads=1)` =
    `search_batch(threads=4)` = per-query `search`; search after `add`/`delete`/`load` sees the new graph;
    `stats()["buffer_growths"]` unchanged over 400 queries after 100 warm-up queries; scalar-namespace ISA
    check; `HNSW_SANITIZE=ON` (ASan + UBSan, `LD_PRELOAD` of `libasan.so`) runs `test_cpp.py` clean.
  - PERF_LOG has R0–R8 rows (median [min–max] QPS, reps, load average at start/end, verdict kept/reverted,
    one line on why it should help and whether it did).

**M4. Benchmark: recall@10 vs QPS curves.**
- `ann_benchmark.py --dataset {agnews,glove} --mode {query,batch} --threads {1,4}`; engines/variants:
  Numba f32, Numba int8, C++ scalar f32, C++ AVX2 f32, C++ scalar int8, C++ AVX2 int8, hnswlib, FAISS HNSW.
  C++ variants use the final rung (`best`) and differ only in kernel. Same M=16, ef_construction=100.
- Runs: agnews query t1 (headline), agnews batch t1, agnews batch t4, glove query t1, glove batch t4.
  Single-thread runs under `taskset -c 3`, 4-thread runs under `taskset -c 4-7` (builds run on the same
  cores). Per cell: one untimed warm-up pass, then reps with engine order rotated each rep (AG News 9 reps,
  GloVe 5), median and min–max, `os.getloadavg()` at start and end, peak RSS (`resource.getrusage`), and
  `/usr/bin/time -v` around the whole run.
- ef grids: AG News {10, 12, 16, 20, 22, 24, 26, 28, 30, 32, 36, 40, 48, 64, 96, 128, 192, 256};
  GloVe {16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 1024}.
  `--quick` (smoke test for the README reproduce check): ef {16, 32, 64}, 2 reps, first 10k docs.
- CSV columns: dataset, variant, mode, threads, M, ef_construction, ef, recall_at_10, qps_median, qps_min,
  qps_max, reps, n_queries, build_s, peak_rss_mb, load_start, load_end, git_sha, timestamp.
- Accept: the five CSVs exist with every variant × ef; Numba, hnswlib and FAISS recall on AG News within
  ±0.01 of the reference table at ef 16/32/64/128; GloVe Numba recall within ±0.01 of 0.814 / 0.910 at
  ef 128 / 512; every C++ variant's recall equals its Numba twin within ±0.002 at every ef; peak RSS
  ≤ 3 GB per process; `summarize.py` writes `results/summary.md` and the plots.

**M5. README.**
- Opens with the results table (§7) from `results/summary.md`; the key plot; what each optimization gave
  (from PERF_LOG); method with the math of §3.2; "What didn't work" (including the old ctypes attempt's
  numbers and any rung that did not pay); reproduce steps with generic commands; data notes, licences and
  limits; credits the original repo; says plainly where C++ loses (e.g. scalar, or against FAISS).
- Accept: every number in the README comes from a file in `results/` and names the command that made it;
  the CV bullet's [X], [dataset], [Y] are filled from `results/summary.md` or left empty.

## 6. Measurement plan for the CV bullet

| placeholder | metric | where it comes from | protocol |
|---|---|---|---|
| [dataset] | — | decision | **AG News 120k (384-d MiniLM sentence embeddings)**: the only dataset where M=16/efC=100 reaches 0.95 (GloVe tops at ~0.91). If the README also wants GloVe, it is quoted at recall 0.90, never mixed into the 0.95 claim. |
| [X] | QPS@0.95(best C++ variant) / QPS@0.95(Numba f32) | `results/agnews_query_t1.csv` → `summarize.py` | 1 thread (core 3), one query per `search()` call through the unchanged Python API, 500 queries, 9 interleaved reps. Ratio computed **per rep** (same rep, same minute) and reported as the median with min–max; the ef of each side is the smallest grid ef with recall ≥ 0.95. "Best C++ variant" is named (f32 or int8). The like-for-like ratios C++ AVX2 f32 / Numba f32 and C++ AVX2 int8 / Numba int8 are reported next to it. |
| [Y] | 100 · (QPS@0.95(hnswlib) − QPS@0.95(best C++)) / QPS@0.95(hnswlib) | same file and run | Same protocol. If C++ is faster, Y is negative and the bullet reads "[|Y|]% faster than hnswlib". The batch-mode (`agnews_batch_t1`) value is shown next to it, since hnswlib's per-call Python overhead differs from ours. |

Secondary numbers for the README (not in the bullet): the same X and Y in batch mode at 1 and 4 threads,
QPS@0.90 on GloVe, the memory-stall share from M1, and the per-rung gains from PERF_LOG.

## 7. Experiments matrix, results table, key plot

| axis | values |
|---|---|
| dataset | AG News 120k × 384 (500 q); GloVe 1,183,514 × 100 (2,000 q); stretch S1 SIFT-1M × 128 (L2) |
| variant | Numba f32, Numba int8, C++ scalar f32, C++ AVX2 f32, C++ scalar int8, C++ AVX2 int8, hnswlib, FAISS HNSWFlat |
| mode × threads | per-query × 1 (headline); batch × 1; batch × 4 |
| ef | grids in M4 |
| graph | M=16, ef_construction=100, seed 0 for every engine; stretch S2: GloVe M=32, ef_construction=200 |

README results table (one row per variant, from `results/summary.md`):

| variant | build s (1 core) | AG News ef @0.95 | recall@10 | QPS @0.95, 1 thread [min–max] | × Numba f32 | vs hnswlib | QPS @0.95, 4 threads batch | GloVe QPS @0.90, 1 thread | × Numba f32 |
|---|---|---|---|---|---|---|---|---|---|

Second table: PERF_LOG ladder (rung, what changed, QPS at ef=32 median [min–max], × previous rung, kept?).
Third table: kernels at d = 128 / 384 / 768, hot and cold ns/call, ours vs SimSIMD vs Numba vs NumPy.

**Key plot**: `results/agnews_recall_qps.png`: recall@10 (x, 0.85–1.0) vs QPS (log y), AG News, 1 thread,
per-query mode, all 8 variants, dashed vertical line at 0.95, load average in the caption.
Secondary: `results/glove_recall_qps.png` (line at 0.90).

## 8. Resource plan and expected runtimes

| resource | plan |
|---|---|
| cores | single-thread timing `taskset -c 3`; multi-thread `taskset -c 4-7`; compiles `cmake --build build -j4`. Set `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS` to the thread count of the run and `numba.set_num_threads` / `faiss.omp_set_num_threads` / hnswlib `num_threads` to match. |
| RAM | ≤ 3 GB peak RSS per process, measured. GloVe run estimate: ours f32 ~630 MB + ours int8 ~270 MB + hnswlib ~640 MB + FAISS ~665 MB + raw train 473 MB until freed ≈ 2.3–2.7 GB. Order: load raw → normalize in place → build ours (copies) → `del` raw → hnswlib/FAISS from `idx.vecs[:n]`. If a run exceeds 3 GB: split engines into two processes (`--engines`), with C++ AVX2 f32 run in both as the anchor, and log the decision. |
| disk | ≤ 2 GB: symlinks (0 B), build dir ~100 MB, results < 10 MB, SIFT 525 MB only for S1. No index files on disk. |
| GPU | none. Every command runs with `CUDA_VISIBLE_DEVICES=""`. |
| long jobs | anything > 5 min: `setsid nohup ... > logs/<name>.log 2>&1 &`, poll the log; never block a tool call > 10 min. |

Expected wall times on this host (load 50–85 when this spec was written; old numbers ×1.5–2):
CMake configure + build ~2 min; tests ~1–2 min (Numba JIT ~30 s first time); M1 ~5 min; M2 ~5 min;
M3 ladder ~10 min; AG News query t1 ~10 min, batch t1 ~5 min, batch t4 ~5 min; GloVe query t1 ~45–60 min
(single-core builds ~25 min of it: Numba 336 s, hnswlib 314 s, FAISS 476 s in the old repo's run);
GloVe batch t4 ~20 min; stretch S1/S2 ~1 h each.

## 9. Risks, mitigations, out of scope

| risk | mitigation |
|---|---|
| C++ is again not faster than Numba (memory-bound) | M1 quantifies the stall share first; levers target bytes and memory-level parallelism (int8, prefetch, uint16 tags, batch); every rung is measured; a loss is reported as a loss. |
| Host noise (load 50–85, other users on core 3) | pinning, warm-up, interleaved rotated order, ≥ 5 reps, median + min–max, per-rep ratios, load recorded next to every number; README states it. |
| Float summation order makes C++ and Numba differ | strict test on exact-arithmetic data + statistical parity on real data (§5 M3). |
| Dangling pointers after `add`/`delete`/`load` reallocate arrays | Graph view rebuilt after each; it holds references; test covers search after each operation; ASan run. |
| AVX2 copies of shared inline code leaking into the scalar path (ODR) | separate TUs + namespaces + objdump ISA test. |
| GloVe peak RSS > 3 GB | build order + free raw; split-process fallback (§8). |
| GloVe 0.95 unreachable at M=16/efC=100 | GloVe quoted at 0.90; stretch S2 tries M=32/efC=200. |
| SimSIMD fetch fails (repo renamed to NumKong) | FetchContent URL pinned with SHA256 (§10); fallback pip wheel `simsimd==6.5.16` (cp311 manylinux exists) timed from Python, labeled. |
| hnswlib per-call overhead differs from ours | batch-mode numbers next to the per-query ones. |
| Baseline working tree changes under us | import only from commit 50bb1b1 with `git show`; hashes in PROGRESS.md. |
| Numba / libgomp thread-pool clashes in the 4-thread run | run each thread mode in its own process; set `NUMBA_THREADING_LAYER=workqueue` if a clash shows. |

Stretch (only after M1–M4 are done, in this order; otherwise the README says "not run" and why):
- **S1 SIFT-1M (L2)**: needs `metric="l2"` in both backends. Plan: precompute ‖x‖² per row and score
  −‖x − q‖² = 2 x·q − ‖x‖² − ‖q‖² so every kernel stays a dot product; touches the build path of
  `hnsw.py`, so it must keep the cosine path byte-identical in behavior (all tests). Download 525 MB to `data/`.
- **S2 GloVe M=32, ef_construction=200**: try to reach recall 0.95 on GloVe; memory forces the
  split-process mode.

Out of scope: C++ graph build, delete repair or filtered search; product quantization; AVX-512 kernels
(untestable here); fp16/bf16; GPU; graph reordering (BFS relabel); a pip-installable package (CMake builds
the module next to `hnsw.py`).

## 10. Build notes (C++)

- Compiler: `~/miniconda3/envs/quant/bin/x86_64-conda-linux-gnu-g++` 13.4 (C++20), CMake 4.5 + Ninja from the
  quant env. Configure:
  `CXX=<that g++> cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -Dpybind11_DIR=$(python -m pybind11 --cmakedir)`.
  README uses generic commands only.
- pybind11 3.1.0 (from the env). GoogleTest 1.18.0 and Google Benchmark 1.10.0 are in the env
  (`find_package(GTest)`, `find_package(benchmark)`); FetchContent fallback if not found.
- SimSIMD headers: FetchContent
  `URL https://github.com/ashvardanian/NumKong/archive/refs/tags/v6.5.16.tar.gz`
  `URL_HASH SHA256=3aafa5a5e51b0959b2296ff575fa34bb42f4dac9578c6a52dd613f98fc4846fb`
  (Apache-2.0; header-only; include `simsimd/simsimd.h` with `SIMSIMD_DYNAMIC_DISPATCH=0` and call the
  `_haswell` / `_sierra` functions directly). Only `bench_kernels` links it.
- `_hnswcpp` is written to the repo root (`LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}`) so `import _hnswcpp`
  works next to `hnsw.py`; `*.so` is gitignored.
- Flags: `-O3 -march=x86-64-v2` (+ `-mavx2 -mfma` on `search_avx2.cpp` and the AVX2 kernel TU),
  no `-ffast-math`; `HNSW_NATIVE=ON` → `-march=native` everywhere; `HNSW_SANITIZE=ON` →
  `-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g`.
- Tools for checks: `x86_64-conda-linux-gnu-objdump` (ISA test), valgrind 3.28 (optional), `/usr/bin/time -v`.
  `perf` is blocked (perf_event_paranoid=4).

## 11. Build steps

Four sequential steps of similar size. Each ends with all tests green, PROGRESS.md and PERF_LOG.md
updated, and a Conventional Commit (no Co-Authored-By trailer, no "Generated with" line, no push).

### Step 1 — Baseline import, profile, SIMD kernels (M1, M2)
- Milestones: M1, M2.
- Goal: the repo holds the untouched Numba engine with its tests green, data symlinks, a CMake +
  pybind11 build of `_hnswcpp` (kernels + `cpu_info`/`set_kernel` only), a measured profile of where
  search time goes, and tested, benchmarked scalar/AVX2 distance kernels with real runtime dispatch.
- Acceptance:
  - `search.py`, `hnsw.py`, `test_engine.py` imported from 50bb1b1 (sha256 in PROGRESS.md, `hnsw.py` not
    yet modified); `python -m pytest -q test_engine.py` passes.
  - `cmake -B build -G Ninja ... && cmake --build build -j4` builds `_hnswcpp`, `test_kernels`,
    `bench_kernels`; `ctest --test-dir build` passes; `cpu_info()` reports avx2 = True, avx512f = False;
    the objdump ISA check finds no `%ymm`/`%zmm` in the scalar namespace.
  - `results/m1_profile.json` + M1 table in PROGRESS.md (time split, counters, bytes/query, stall share at
    ef 16/32/64/128, f32 and int8); recall within ±0.005 of the reference table.
  - `results/kernels.csv` with hot and cold rows at d = 100/128/384/768 for our kernels, SimSIMD, Numba
    and NumPy; AVX2 f32 ≥ 4× scalar f32 at d=384 hot; AVX2 f32 and i8×i8 within ±25% of SimSIMD haswell
    or the gap explained in PERF_LOG.
  - PERF_LOG.md started (protocol, profiler used, M2 table). Commits e.g. `feat: import numba engine`,
    `feat: avx2 distance kernels with runtime dispatch`, `perf: profile numba search`.

### Step 2 — C++ layer-0 search, equality with Numba, optimization ladder (M3)
- Milestones: M3 (+ optional O1/O2 if time allows).
- Goal: `HNSWIndex(backend="cpp")` answers unfiltered `search()` and the new `search_batch()` from C++
  on the same graph arrays, returns the same neighbors as Numba, and every optimization has a measured
  PERF_LOG row.
- Acceptance:
  - Strict equality tests pass (exact-arithmetic data; f32 and int8 indexes; scalar and avx2 kernels;
    ef ∈ {1, 10, 50, 200}): identical ids, order and float32 scores.
  - `results/parity_agnews.csv`: for each C++ kernel and ef ∈ {16, 32, 64, 128}, ≥ 99% of 500 queries give
    the same ordered top-10 as Numba and recall within ±0.002.
  - `test_engine.py` passes with `HNSW_BACKEND=numba` and `=cpp`; batch (1 and 4 threads) equals
    per-query search; search after add/delete/load sees the new graph; no buffer growth after warm-up;
    ASan + UBSan run of `test_cpp.py` clean; ISA check still passes.
  - `results/ladder_agnews.csv` and PERF_LOG rows R0–R8 (+ `HNSW_NATIVE` row, + O1/O2 if tried), each with
    median [min–max] QPS over 9 interleaved reps, load average and a kept/reverted verdict.
  - Diff of `hnsw.py` vs 50bb1b1 listed in PROGRESS.md; old method signatures and return types unchanged.

### Step 3 — Benchmarks on AG News and GloVe, 1 and 4 threads (M4)
- Milestones: M4 (+ stretch S1, S2 only if everything else is done).
- Goal: recall@10 vs QPS curves for all eight variants on both datasets, single thread and 4 threads,
  produced by committed scripts with spread, load and memory recorded, and the CV-bullet numbers derived.
- Acceptance:
  - `results/agnews_query_t1.csv`, `agnews_batch_t1.csv`, `agnews_batch_t4.csv`, `glove_query_t1.csv`,
    `glove_batch_t4.csv`: every variant × ef of the grids, interleaved reps (AG News 9, GloVe 5), load
    average and peak RSS columns; `/usr/bin/time -v` output in `logs/`.
  - Reference reproduction: AG News Numba / hnswlib / FAISS recall within ±0.01 of the reference table;
    GloVe Numba recall within ±0.01 of 0.814 / 0.910 at ef 128 / 512; each C++ variant within ±0.002 of its
    Numba twin at every ef.
  - Peak RSS ≤ 3 GB per process (or the split-process fallback used and logged).
  - `summarize.py` writes `results/summary.md` (QPS@0.95 AG News, QPS@0.90 GloVe, X and Y with per-rep
    min–max, ef used) and `results/agnews_recall_qps.png`, `results/glove_recall_qps.png` (< 1 MB each).
  - Stretch S1/S2 either have their CSVs or a "not run: reason" line in PROGRESS.md.

### Step 4 — README, CV bullet, polish (M5)
- Milestones: M5 and final polish.
- Goal: a public-ready repo the owner can defend line by line: README with measured results, the key plot,
  per-optimization gains, honest losses, reproduce steps; code comments that explain why.
- Acceptance:
  - README opens with the §7 results table from `results/summary.md`; has the key plot, the PERF_LOG ladder
    table, the kernel table, method with the §3.2 math, "What didn't work" (old ctypes attempt numbers and
    any rung that did not pay), reproduce steps with generic commands, data notes/licences/limits,
    references (HNSW paper, hnswlib, FAISS, ann-benchmarks, SimSIMD, pybind11) and credit to the original repo;
    it states plainly where C++ loses.
  - Every README number traces to a file in `results/` and the command that made it; the CV bullet's [X],
    [dataset], [Y] filled only from `results/summary.md`, otherwise left empty.
  - Fresh-clone check in a temp dir: clone → cmake build → `pytest` (both backends) green →
    `python ann_benchmark.py --dataset agnews --quick` runs.
  - No data, no file > 5 MB, plots < 1 MB, `.gitignore` covers build/data/logs/*.so; final commit
    `docs: readme with results`.
