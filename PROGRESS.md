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

