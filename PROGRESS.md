# PROGRESS

Append-only log. One section per milestone: what was built, exact commands, measured numbers
(with load average), problems. Decisions go in the list at the bottom, numbered, never rewritten
(a reversed decision gets a new entry that points to the old one).

## Log

(nothing built yet; see SPEC.md §11 for the build steps)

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
