# PROGRESS

Append-only log. One section per milestone: what was built, exact commands, measured numbers
(with load average), problems. Decisions go in the list at the bottom, numbered, never rewritten
(a reversed decision gets a new entry that points to the old one).

## Log

### Step 1 (build agent 1 of 4): baseline import, M1 profile, M2 kernels — 2026-12-09

Resumed from an earlier stopped run: the repo had the three baseline files untracked and empty `data/` symlinks
(correct), `logs/`, `results/`; no background jobs were running (`ps` clean). Kept them, verified, committed.

**Baseline import** (`git show 50bb1b1:<file>` of the old repo, read-only). sha256, equal to the committed blobs:
- `search.py`  `930d9ae115afbdef3bba74353906159867c3a6b9451e1d6a37634be513f83413` byte-identical
- `hnsw.py`    `77ed65299f7181b175532f8b7eb316e66a7f16051e61fa2f69e3dc2e81f22aa5` byte-identical (not modified yet)
- `test_engine.py` imported `761da42b04f627dcf20a3123ef3388540058fee90277ae6fe31b580aad72545e`; **now modified**
  (`425cac2a3597a6c9e2374165610be7b10b3c99a84317d5473be883ff35ef78bf`, see Problem 1 and Decision 24).
- Command: `PYTHONNOUSERSITE=1 python -m pytest -q test_engine.py` -> 15 passed (after the fix below).

**Build.** `CXX=<env g++ 13.4> cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
-Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python && cmake --build build -j4`
-> `_hnswcpp*.so` (next to `hnsw.py`), `build/test_kernels`, `build/bench_kernels`. `ctest --test-dir build`: 3/3
pass (kernels, isa_scalar_has_no_ymm: 0 ymm/zmm instructions in the scalar object, isa_avx2_has_ymm: 105, the positive
control). `pytest test_cpp.py test_engine.py`: 35 passed. `cpu_info()` -> avx2 True, fma True, avx512f False,
avxvnniint8 True, kernel "avx2" (`HNSW_KERNEL=scalar` gives "scalar").

**C++ written (about 330 lines excluding tests/benchmarks):** `cpp/kernels.h` (interface, ISA rules),
`kernels_scalar.h` (no-tree-vectorize scalar), `kernels_avx2.h` (4-accumulator f32, i8 x f32, i8 x i8 maddubs; why each
choice is in the comments), `kernels_vnni.cpp`, `cpu.cpp` (CPUID, `__builtin_cpu_supports`), `module.cpp` (pybind11:
`cpu_info`, `set_kernel`, `dot_*`), `test_kernels.cpp`, `bench_kernels.cpp`, `bench_simsimd.cpp`, `check_isa.sh`.
Tests are able to fail: three hand mutations (dropped AVX2 f32 tail, removed `sign(b,a)`, wrong 8-wide stride) each made
`test_kernels` fail and were reverted.

**M1** (`profile_search.py`, `results/m1_profile.json`, table and findings in PERF_LOG.md). Hot loops of the Numba engine
(line numbers in `hnsw.py`): `search()` L518-533 (normalize, `_query`, `list(zip(...))`) -> `_query` L273-277 -> `_descend`
L136-147 (greedy hill-climb on layers L..1, one `_score` per neighbor) and `_search_layer` L92-132 (beam search: two
`heapq` heaps of `(float32, int32)` tuples in Numba typed lists, `visited[nb] == tag` on an **int64** array L465, one
`_links` slice and one `_score` per neighbor) -> `_score` L65-69 -> `_dot` L57-62 (float32 loop, fastmath reassoc,
LLVM vectorizes it). Where 66.5 us goes at ef=16 (f32, load 28): Python wrapper 8.2, descend 5.1, layer 0 53.9. Layer 0
makes 386 distance evaluations over 18 expansions, reading 0.60 MB. At ef=64: wrapper 6.2, descend 5.0, layer 0 155.5 us
(924 distances, 1.44 MB, 9.2 GB/s). **Stall-share hypothesis: confirmed.** Arithmetic (the same count of `_score` calls
on cache-resident rows) is 13-20% of layer-0 time; the same queries replayed with warm caches take 21-34% of the cold
time; one cold distance costs 175-191 ns (f32) / 114-140 ns (int8) in the search vs 137-147 / 134 ns in the
random-cold-row microbenchmark of M2. Recall at ef 16/32/64/128: f32 0.913/0.959/0.982/0.994, int8 0.911/0.959/0.976/0.989,
equal to the reference table. Split cross-check (standalone descend + layer-0 loops vs fused kernel): 0.93-0.98.

| index | ef | recall | total us | wrapper | descend | layer 0 | arithmetic share | warm / cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 16 | 0.913 | 66.5 | 8.2 | 5.1 | 53.9 | 0.18 | 0.22 |
| f32 | 32 | 0.959 | 106.1 | 6.0 | 5.3 | 94.3 | 0.15 | 0.21 |
| f32 | 64 | 0.982 | 167.6 | 6.2 | 5.0 | 155.5 | 0.14 | 0.26 |
| f32 | 128 | 0.994 | 259.0 | 5.5 | 4.7 | 252.0 | 0.14 | 0.34 |
| int8 | 16 | 0.911 | 44.9 | 7.6 | 3.2 | 34.0 | 0.20 | 0.29 |
| int8 | 32 | 0.959 | 70.9 | 7.3 | 3.4 | 58.4 | 0.17 | 0.28 |
| int8 | 64 | 0.976 | 110.6 | 7.0 | 3.3 | 99.8 | 0.16 | 0.28 |
| int8 | 128 | 0.989 | 195.5 | 0.2 | 3.5 | 201.5 | 0.13 | 0.29 |

(int8 ef=128 wrapper 0.2 us and total < kernel are host noise: spread of one stage over reps is 1.5-2x.) The full table with
counters, MB/query and GB/s is in PERF_LOG.md. Load average 26-31 during the final run, 25 interleaved reps, core 3.

**M2** (`kernel_benchmark.py`, `results/kernels.csv`, `results/kernels.md`; table and findings in PERF_LOG.md). At d=384
hot / cold ns per call: scalar f32 121.6 / 342; AVX2 f32 (4 acc) 9.7 / 147; AVX2 f32 (1 acc) 16.0 / 137; SimSIMD haswell f32
16.8 / 136; Numba `_dot` 11.0 / 114; `np.dot` per call 231; i8 x f32 scalar 156 / 321, AVX2 9.7 / 134; i8 x i8 scalar 90 / 320,
AVX2 maddubs 4.7 / 75, VNNI-INT8 2.9 / 53, SimSIMD haswell 7.5 / 91, SimSIMD sierra 4.8 / 62. Acceptance: AVX2 f32 is
**12.5x** scalar (>= 4x required). Not within +-25% of SimSIMD: we are 42% (f32) and 37% (i8 x i8) faster, and both gaps
are explained and checked (SimSIMD f32 has one accumulator; our 1-accumulator row is within 5% of it; SimSIMD i8 widens to
int16 because it must accept -128). Finding that matters for step 2: **Numba's compiled `_dot` is as fast as the
hand-written AVX2 kernel** (11.0 vs 9.7 ns hot), and cold rows cost 14-16x the hot ones at d=384, so the dot product is not where
C++ can win. Load 25-35, core 3, 7 reps per row.

**Problems / what to know**
1. `test_engine.py::test_filtered_search` **fails on the untouched baseline** on this host (numpy 2.4.6 / OpenBLAS 0.3.31):
   the planner scores a gathered subset and `FlatIndex` scores all rows, the two matmuls sum in different order, scores
   differ in the last float32 bit (0.44785618782 vs 0.44785615801), ids are identical. Deterministic (also with 1 or 4 BLAS
   threads). Fixed in the test only (ids equal and scores `allclose` rtol 1e-6), no engine change.
2. `pip`-less toolchain issues, solved in `CMakeLists.txt`: pybind11 found the base conda Python 3.13 until
   `-DPYTHON_EXECUTABLE` was given; conda-forge GoogleTest is built with a newer libstdc++ than g++ 13.4 ships, so the env's
   `libstdc++.so.6` is linked by full path; SimSIMD needs `-mf16c`, and its Sierra path needs `-D__AVX2_VNNI__=1` (GCC only
   defines `__AVXVNNI__`), both set on its own translation unit.
3. The first M1 run gave `warm = 212 us` (formula error: the repeated-stream time was divided twice); fixed and rerun.
4. M1 was run while other jobs were using the host (load 26-80): absolute microseconds move +-15-25% between runs; see PERF_LOG.

**Files:** `CMakeLists.txt`, `cpp/*`, `test_cpp.py`, `profile_search.py`, `kernel_benchmark.py`, `PERF_LOG.md`,
`results/m1_profile.json`, `results/kernels.csv`, `results/kernels.md`.

### Step 2 (build agent 2 of 4): C++ layer-0 search, equality with Numba, optimization ladder (M3) — 2026-12-10

**Built (C++ about 950 lines incl. comments, kernels from step 1 included; the spec's 600 was a target for the search alone, which is
`search_impl.h` 318 + `search_common.h` 65 + `module.cpp` 287):**
- `cpp/search_impl.h` — descent + layer-0 beam search, line for line from `_descend` / `_search_layer`. Not a normal header: each ISA
  translation unit defines `HNSW_NS` (`hnsw_scalar` / `hnsw_avx2`) and includes it, so every helper (heap, prefetch, tag logic) is in the
  ISA's own namespace and the linker cannot swap a scalar helper for an AVX2-compiled copy. Both heaps order by `(score, id)`; admission is
  strict `>`; the stop test is strict `<`; the result list is `(score, id)` descending: exactly Numba's `heapq` tuple semantics.
- `cpp/search_scalar.cpp`, `cpp/search_avx2.cpp` — the two instantiations. Rungs: `naive` (std::priority_queue per query, int64 tags),
  `heaps`, `visited16`/`simd` (uint16 tags), `prefetch1..6`, plus the ablation `prefetch4_vis64`; `best` = mode 4 (Decision 31).
- `cpp/module.cpp` — `Graph(vecs, scale, l0, c0, up, cu, slot, levels, entry)` (zero-copy views, validates dtype/contiguity/shapes/entry,
  keeps the arrays alive), `search(q, k, ef, rung="best")`, `search_batch(Q, k, ef, threads, rung="best")` (GIL released; threads take 16
  queries at a time from an atomic counter; one `Scratch` per thread), `stats()`. Rung strings take an optional `scalar:` / `avx2:` prefix;
  an unknown name or a rung missing in that namespace raises. `CMakeLists.txt`: object libraries `s_scalar`, `s_avx2`, two more ISA tests
  (`isa_scalar_search_has_no_ymm` 0 instructions, `isa_avx2_search_has_ymm` positive control), `HNSW_MODULE_NAME` / `HNSW_MODULE_DIR` so a
  `-march=native` build is a second module `_hnswcpp_native`.
- `hnsw.py` — backend switch and `search_batch`, Numba `prange` twin `_query_batch`, `_cpp_graph()` (Decision 33). **Diff vs 50bb1b1**
  (`git diff 849c9b6 HEAD -- hnsw.py`: 68 insertions, 2 deletions): (1) the import line `from search import _Store, topk` became `... _Store,
  normalize, topk` plus `try: import _hnswcpp except ImportError`; (2) `__init__(..., int8=False)` became `(..., int8=False, backend=None)` and sets
  `self.backend`, `self._graph`; (3) in `search`, an unfiltered query on the cpp backend is answered by `Graph.search`; (4) new methods
  `search_batch` and `_cpp_graph`; (5) new `@njit(parallel=True) _query_batch`. Nothing else changed: `add`, `delete`, `save`, `load`, `search`
  keep signatures and return types, filtered search and everything that builds or repairs the graph is untouched Numba. sha256 now: `search.py`
  `930d9ae1...` (unchanged), `hnsw.py` `285e41f5...`, `test_engine.py` `425cac2a...` (unchanged since step 1).
- `conftest.py` (`HNSW_CPP_DIR` puts another build of the module first on `sys.path`, used by the ASan run).

**Tests** (`test_cpp.py` 77 tests, all passing; `test_engine.py` 15):
- Strict equality on exact-arithmetic data (dim 32, four +-1 entries, 1,500 vectors + 40 exact duplicates, M=8, 300 queries, k=10, f32 and int8,
  kernels scalar and avx2, ef in 1/10/50/200): identical ids, order and float32 scores. Every rung (`naive` ... `prefetch6`, `prefetch4_vis64`, `best`) also.
  Can fail: five hand mutations of `search_impl.h` (candidate tie-break `<` to `>`, admission `>` to `>=`, stop rule `<` to `<=`, result tie-break, result order)
  each made the strict test fail and were reverted.
- Random data: same ids in the same order, scores within 1e-5 relative; `search_batch` with 1 and 4 threads equals per-query `search` and itself on both backends
  (and 1 thread == 4 threads bit for bit); padding with -1 / -inf when fewer than k results; empty index; search after `add` (arrays replaced by `np.pad`: the
  new vector is found at score 1), after `delete` (deleted ids never returned), after `save`/`load`; filtered search still works; backend selection from
  env/argument; `Graph` rejects wrong dtype, non-contiguous arrays, bad entry, disagreeing shapes, wrong query dimension, k < 1; no buffer growth over 400 queries after
  100 warm-up queries (and a larger ef is counted as exactly one growth); the uint16 visited tags wrap after 65,535 queries without changing an answer (69,000 queries).
- `HNSW_BACKEND=numba` and `=cpp`: `pytest test_engine.py test_cpp.py` -> 92 passed each. `ctest --test-dir build`: 5/5 (kernels, 4 ISA checks).
- **ASan + UBSan**: `cmake -B build-asan -DHNSW_SANITIZE=ON -DHNSW_MODULE_DIR=$PWD/build-asan/mod ...`, then `HNSW_CPP_DIR=build-asan/mod
  LD_PRELOAD="libasan.so libubsan.so" ASAN_OPTIONS=detect_leaks=0:handle_segv=0 NUMBA_NUM_THREADS=2 python -c "import numpy, numba, sys; import pytest;
  sys.exit(pytest.main(['-q','test_cpp.py']))"` -> **77 passed, no sanitizer report** (`logs/asan_test_cpp.log`, exit 0). Positive control: a deliberately corrupt link in `l0`
  makes the ASan build die with a SEGV report inside `query_fast` (the same call is silent in the normal build). Two quirks (Problem 3): `import pytest` as the
  first import under the preload crashes, and ASan's SEGV handler must be off (`handle_segv=0`) for Python to start the tests.
- **Parity on AG News 120k** (`parity_agnews.py`, `results/parity_agnews.csv`, 152 rows: f32 and int8 index x ef 16/32/64/128 x every rung of both kernels, 500 queries):
  **100% of queries return the identical ordered top-10 as Numba in every row** (acceptance: >= 99%), recall equal (difference 0.0000, acceptance +-0.002), largest score
  difference where ids agree 8.9e-7. Recall (Numba = C++): f32 0.9134 / 0.9594 / 0.9818 / 0.9942, int8 0.9110 / 0.9590 / 0.9758 / 0.9894 at ef 16/32/64/128 (the 500 queries of the file; the
  M1 table's 0.913 / 0.959 / 0.982 / 0.994 are the same numbers rounded). Command: `NUMBA_NUM_THREADS=4 taskset -c 8-11 python parity_agnews.py` (about 4 min, builds 45 s f32).

**Ladder** (`perf_ladder.py` -> `results/ladder_agnews.csv`, `results/ladder_agnews.md`; full tables and verdicts in PERF_LOG.md): single-thread phase on core 3 at load 35-42, 9
interleaved reps, 500 queries; 4-thread phase on cores 4-7 at load 41-55, 4,000 queries per call.
f32, ef=32 / ef=128, QPS median: Numba 10,555 / 3,299 (R0); naive C++ 4,719 / 1,629 (x0.45 / 0.51 of Numba); + heaps 4,701 / 1,523 (no change); + uint16 tags 4,522 / 1,570 (no change);
+ AVX2 12,404 / 3,843 (x2.58 / 2.56 over scalar); + prefetch mode 4 **18,803 / 5,662 = 1.78x / 1.72x Numba**. int8: Numba 12,663 / 4,046 -> C++ 33,788 / 11,249 = **2.67x / 2.78x**.
API level (`idx.search()` per query, unchanged API): Numba 9,546 / 3,173 vs C++ 15,607 / 5,416 = 1.67x / 1.81x per rep. C++ scalar + best prefetch is **slower than Numba**
(7,922 / 2,870 = 0.75x / 0.87x f32; int8 0.58x / 0.70x). `HNSW_NATIVE` build: no change (0.96x / 1.04x). `search_batch` 1 thread = bare per-query loop speed.
4 threads: 1.96x / 2.24x (C++ f32), 2.53x / 2.61x (C++ int8), 2.09x / 2.29x (Numba f32) over 1 thread. Prefetch modes 5 and 6 (L2-only) reverted; O1 and O2 not attempted (reasons in PERF_LOG).

**Problems / what to know**
1. Host noise (load 35-55 throughout): two identical machine-code variants in one interleaved loop (`R5.4` and `R5 best`) differ by 1-5% in the median and +-25% in the per-rep
   ratio; nothing below ~10% should be read as a result. Medians, min-max and the load are in every CSV row.
2. The `ladder` git_sha in the CSV is `1c942b9` (the commit before the `prefetch4_vis64` ablation rung and the t4 tiling were added; the rows of the final run were produced by the
   code in the commit that follows it, see `git log`).
3. ASan under `LD_PRELOAD` (see above): needs `import numba` before `import pytest`, and `handle_segv=0`, otherwise the interpreter segfaults at start-up before any test runs. The
   sanitizer's own checks (heap overflow, UB) are still active.
4. Four threads reach only 2-2.6x on this host (shared P-cores, one memory system); see PERF_LOG R8.
5. The C heap needs n + 1 slots, which is 8 B x 120k = 960 KB of virtual memory per thread; pages are touched only as the heap grows (malloc, not calloc).
6. Not done (optional): O1 fused layout, O2 i8 x i8 search, wrapper-overhead reduction. See PERF_LOG "Not done in step 2".

**Files:** `cpp/search_common.h`, `cpp/search_impl.h`, `cpp/search_scalar.cpp`, `cpp/search_avx2.cpp`, `cpp/module.cpp`, `CMakeLists.txt`, `hnsw.py`, `test_cpp.py`, `conftest.py`,
`parity_agnews.py`, `perf_ladder.py`, `ladder_table.py`, `results/parity_agnews.csv`, `results/ladder_agnews.csv`, `results/ladder_agnews.md`, `PERF_LOG.md`.

## Decisions

Made while writing SPEC.md (2026-12-09), in place of asking the owner:

1. **Separate repo, baseline imported from a fixed commit.** `search.py`, `hnsw.py`, `test_engine.py` come
   from `vector_search-from-scratch` commit `50bb1b1` via `git show` (another session edits that working tree).
2. **Port scope = the query hot path only.** Greedy descent + layer-0 beam search move to C++; build, delete
   repair, connectivity pass and filtered search stay in Numba. Both backends search the same graph arrays, so
   any speed difference is the search code, and the C++ path can be checked against Numba query by query.
3. **Data path fix.** The brief names `~/dangnguyenducanh/vtss/data/`, which does not exist. The files are in
   `~/dangnguyenducanh/vtss/vector_search-from-scratch/data/` (agnews_minilm.npz 185,088,508 B;
   glove-100-angular.hdf5 485,413,888 B = server Content-Length). Symlinked into `data/`, never written.
4. **Second dataset = GloVe-100-angular, SIFT-1M is stretch S1.** The engine is cosine-only (it normalizes on
   insert). GloVe is angular, already on disk, and needs no engine change. SIFT is euclidean; it needs an
   L2 metric in the build path of both backends, so it runs only after M1–M4 (reachable: HEAD 200, 525 MB).
5. **Headline dataset = AG News 120k at recall 0.95; GloVe quoted at recall 0.90.** At M=16 /
   ef_construction=100 GloVe reaches only ~0.91 at ef=512 (old repo's uncommitted run). Stretch S2 tries
   M=32 / ef_construction=200 on GloVe.
6. **Same M=16, ef_construction=100, seed 0 for every engine**: the old repo's defaults, with reference
   numbers to reproduce.
7. **QPS@r = max QPS over the ef grid with recall ≥ r**, no interpolation; fine ef grid near 0.95 / 0.90.
8. **Headline protocol = 1 thread, one query per Python call** (ann-benchmarks default and the old repo's
   protocol). Batch at 1 and 4 threads are secondary tables. Ratios are computed per interleaved rep.
9. **Median over reps, not best-of** (ann-benchmarks uses best): more conservative on a host at load 50–85.
10. **Portable build + real runtime dispatch.** Baseline `-O3 -march=x86-64-v2`; AVX2/FMA code in its own TU and
    namespace, chosen by `__builtin_cpu_supports`; an objdump test proves the scalar path has no ymm code.
    `-march=native` (the owner's prompt) is a CMake option compared in PERF_LOG.
11. **No AVX-512 kernels**: the CPU has none (CPUID), so they would be untested code. AVX-VNNI-INT8 is present
    (CPUID leaf 7.1 EDX bit 4) and is an optional i8×i8 kernel.
12. **C++ int8 search uses i8 codes × f32 query** (the Numba int8 math), so it can be tested against Numba.
    The i8×i8 kernel (query quantized) is benchmarked in M2 and only optional (O2) in search.
13. **Equality has two tiers**: bitwise on synthetic data where every dot product is exact in float32 in any
    order (tests heaps, ties, stop rule); on AG News ≥ 99% identical ordered top-10 and recall within ±0.002
    (summation order differs between AVX2 and Numba's LLVM loop).
14. **W heap fixed capacity ef+1; C heap a reused buffer**, not capped, to keep Numba's exact tie semantics;
    a growth counter proves no allocation after warm-up.
15. **Visited set = uint16 generation tags** per thread (hnswlib's scheme), memset only on wrap.
16. **API additions only**: optional `backend=` kwarg (default: C++ when the module is built) and
    `search_batch()`; add/search/delete/save/load keep their signatures and return types.
17. **Optimization ladder rungs are template instantiations timed interleaved in one process**, not separate
    builds timed minutes apart, because the host is noisy.
18. **Queries**: AG News all 500; GloVe the first 2,000 of 10,000 (timing budget).
19. **SimSIMD comparison through its C header** (GitHub repo renamed NumKong; tag v6.5.16 pinned by SHA256);
    the pip package is not installed. Fallback: `simsimd==6.5.16` wheel from Python.
20. **Peak RSS via `resource.getrusage` + `/usr/bin/time -v`** (psutil is not installed; no new dependency).
21. **No index files on disk** (2 GB disk budget); benchmarks rebuild and report build time.
22. **Profiling without perf**: manual `perf_counter` timers + operation counters for Numba (callgrind cannot
    symbolize JIT code).
23. **Only three baseline files are imported** (`search.py`, `hnsw.py`, `test_engine.py`); `cli.py`,
    `real_benchmark.py`, `recall_benchmark.py` are not needed. The new `ann_benchmark.py` carries its own loaders.

Made during step 1 (2026-12-09):

24. **`test_engine.py` is no longer byte-identical.** One test compared float scores of two different matmuls with `==`
    and fails on this numpy/OpenBLAS (last-bit differences). Two assertions use `_same()` (ids equal, scores
    `allclose(rtol=1e-6, atol=1e-7)`). Engine files `hnsw.py` and `search.py` stay byte-identical to 50bb1b1.
25. **Kernel headers are inline, per ISA, in separate namespaces** (`kernels_scalar.h`, `kernels_avx2.h`); the `Kernels` table
    of function pointers is only for Python dispatch, tests and benchmarks. Step 2's search loop will be a template on
    the namespace so the dot product inlines. `kernels_vnni.cpp` is a separate TU (`-mavxvnniint8`), not in the table.
26. **M1 layer 0 = kernel - descend (the spec's definition)**; the standalone layer-0 loop is kept only as a cross-check.
    Wrapper, descend and layer 0 therefore sum to the total by construction, and the independent check is reported
    (0.93-0.98).
27. **Benchmarks report CPU time of the pinned thread** (Google Benchmark `cpu_time`, `thread_time`), medians over 7 reps:
    wall time on a host at load 25-90 contains time spent descheduled.
28. **SimSIMD compared with the Sierra path too** (`simsimd_dot_i8_sierra`), by defining `__AVX2_VNNI__` for its translation
    unit; its Sierra kernel uses the saturating `dpbssds`, which is stated next to the row.

Made during step 2 (2026-12-10):

29. **The candidate heap has n + 1 slots and no growth path** (SPEC 3.3 said "high-water capacity"). A node is pushed at most once because it is marked visited first, so n + 1 can never
    overflow; the allocation is `malloc`, so untouched pages cost nothing. The result heap is ef + 1 and grows only if a later query uses a bigger ef (counted in `stats()`).
30. **`search_impl.h` is included inside a per-ISA namespace through a macro** (`HNSW_NS`), instead of being templated on a kernel type, so that the non-template helpers (heap, prefetch,
    tags) also get distinct symbols per ISA; the naive rungs (std::priority_queue) exist only in the scalar translation unit (`HNSW_WITH_NAIVE`).
31. **`best` = prefetch mode 4 for both kernels and both index types.** It won or tied in all eight cells (f32/int8 x scalar/avx2 x ef 32/128) of two grid runs. Table in `module.cpp`
    (`kBestRung`); changing it changes every benchmark that uses `best`. Modes 5 and 6 (L2 hint) lost and stay only as ladder rows.
32. **The ladder times bare kernel calls** (`_query` vs `Graph.search`) from a Python loop, plus separate "API" rows (`idx.search`) and batch rows. The wrapper (normalize, `list(zip())`) is
    identical Python for both backends and would dilute the C++ gain; it is reported, not hidden (PERF_LOG).
33. **The C++ view is rebuilt when an identity key changes**: `(entry, id of vecs, scale, l0, c0, up, cu, slot, levels)`. `add()` replaces arrays with `np.pad` and may move the entry; in-place
    edits (new links) are seen through the zero-copy view. A stale view is impossible because the `Graph` holds references to the arrays it points into.
34. **One mutex per `Graph`**: `search` and `search_batch` share scratch 0, so concurrent Python threads serialize instead of racing; the mutex is released before the GIL is taken back (no deadlock).
35. **`perf_ladder.py` t4 phase tiles the 500 queries 8x** (4,000 per call) so a call lasts 15-60 ms; with 500 queries the thread start and the last chunk dominated.
36. **O1 and O2 not attempted, wrapper not optimized**: bound estimates in PERF_LOG ("Not done in step 2"); the final int8 query is ~50 ns per distance of which at most ~10% is arithmetic.
37. **`HNSW_NATIVE` is a second module name** (`HNSW_MODULE_NAME=_hnswcpp_native`, own build dir) so both builds are timed in the same interleaved loop; result: no gain, the portable build stays the default.
38. **Parity file includes every rung of both kernels**, not only `best` (SPEC asked for each kernel): 152 rows, all 100% identical.

