# hnsw-simd

A C++ search path with AVX2 kernels for an HNSW vector index written from scratch in Python and Numba. The C++ runs behind pybind11. It reads the same graph arrays as the Numba code, so any speed difference comes from the search code and nothing else.

## 1. Project Introduction

I built a C++ search path with AVX2 kernels for an HNSW vector index that I had written from scratch in Python and Numba. The C++ runs behind pybind11 and reads the same graph arrays as the Numba code, so any speed difference comes from the search code and nothing else.

The problem: a query on this index is one cache miss after another with almost no overlap, and the arithmetic is only 15% of layer 0 at 120,000 x 384 (see [where the time goes](#where-the-time-goes)). So the question was how much a lower-level search path with SIMD kernels, prefetching and no per-call overhead can recover. I built it to find that out, measuring against my Numba version, hnswlib and FAISS.

Headline result: on AG News at recall@10 near 0.95, one thread, one query per call, C++ with AVX2 float32 is **1.67x** the QPS of the Numba version and **1.71x** that of hnswlib; with int8 vectors it is **3.18x** and **3.27x**. Ranges, protocols and the places where C++ loses are in section 2.

The Python engine is [vector_search-from-scratch](https://github.com/dangnguyenducanh/vector_search-from-scratch) (my earlier repo). `search.py` and `hnsw.py` here start as copies of its commit `50bb1b1`; `hnsw.py` gained a backend switch and `search_batch` (68 lines added, 2 removed, listed in `PROGRESS.md`). Build, delete repair and filtered search are still the original Numba code.

## 2. Project Overview, Features and Results

### Features

- The query side of the index (greedy descent and layer-0 beam search) in C++ behind pybind11, as a zero-copy `Graph` view of the same arrays the Numba code uses. `HNSW_BACKEND=numba` forces the Numba search.
- AVX2 float32 and int8 x float32 distance kernels, scalar kernels for comparison and fallback, runtime CPU detection (`HNSW_KERNEL=scalar` forces the scalar kernels). The int8 x int8 kernels are benchmarked only.
- Neighbor prefetching (six modes tried, mode 4 is the default) and fixed-size reused heaps with uint16 visited tags.
- `search_batch`: a multi-threaded batch query that releases the GIL.
- The original `HNSWIndex` API is unchanged; build, delete repair and filtered search stay the original Numba code.
- Benchmark, profiling and parity scripts for every number below.

### Architecture

```mermaid
flowchart LR
    A["HNSWIndex (hnsw.py)"] -->|"build, add, delete, filtered search"| B["Numba code"]
    A -->|"search, search_batch"| C{"backend"}
    C -->|numba| D["Numba search"]
    C -->|cpp| E["pybind11 Graph view"]
    E --> F["search_impl.h: descent and layer-0 beam search"]
    F --> G["AVX2 kernels"]
    F --> H["scalar kernels"]
    B --> I[("graph arrays and vectors")]
    D --> I
    E --> I
```

Layout:

- `hnsw.py`, `search.py`: the Numba engine and vector store (originals plus the backend switch, `search_batch`).
- `cpp/`: `kernels*.h|cpp` (scalar and AVX2 distance kernels, CPU detection), `search_impl.h` (descent and layer-0 beam search, compiled once per instruction set), `module.cpp` (pybind11 `Graph`), `test_kernels.cpp`, `bench_kernels.cpp`.
- `test_engine.py`, `test_cpp.py`: tests. `CMakeLists.txt`: the build and `ctest` checks.
- `profile_search.py`, `kernel_benchmark.py`, `perf_ladder.py`, `ann_benchmark.py`, `summarize.py`, `parity_agnews.py`, `hnswlib_prefetch_check.py`, `get_data.py`, `run_m4.sh`: experiments.
- `results/`: every CSV, JSON and plot quoted here. `SPEC.md`: the contract. `PROGRESS.md`: the log and all decisions. `PERF_LOG.md`: one row per performance fact, with load and spread.

### Method

**Similarity.** Every stored vector and query is L2-normalized once, so cosine similarity is a dot product: `s(x, q) = x . q`, higher is closer (`search.py`, `normalize`).

**int8 codes.** Per stored vector, `sigma_x = max_i |x_i| / 127` and `c_x = rint(x / sigma_x)`, a code vector in [-127, 127]^d with `x ~ sigma_x * c_x`. The int8 score is `s(x, q) = sigma_x * sum_i c_{x,i} * q_i`, with the float32 query. An int8 x int8 variant would quantize the query the same way and accumulate exactly in int32 (at most 384 x 127^2 = 6,193,152).

**HNSW** (Malkov and Yashunin, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)). Only the query side is in C++.
- A node's top layer is `floor(-ln(U) * m_L)` with `U` uniform on (0, 1) and `m_L = 1/ln M` (Alg. 1, line 4), so `P(level >= j) = M^-j`. Layer 0 keeps `2M` links per node, the upper layers `M`. Graph memory is about `(2M + m_L * M) * 4` bytes per node (section 4.2.3), 151 bytes at `M=16`. This is build-side and unchanged; it explains the graph shape.
- K-NN-SEARCH (Alg. 5): from the entry point, greedy descent with `ef = 1` on layers `L` down to 1, then SEARCH-LAYER with `ef` on layer 0, return the best `K`. `_descend` moves while a neighbor scores strictly higher.
- SEARCH-LAYER (Alg. 2) in similarity terms. A candidate heap `C` (best first) and a result heap `W` (worst on top, size at most `ef`). Pop the best candidate `c`. Stop if `|W| >= ef` and `s(c) < s(worst of W)`. Otherwise, for each unvisited neighbor `e` of `c`: mark it visited; if `|W| < ef` or `s(e) > s(worst of W)`, push `e` into `C` and `W`, and drop the worst of `W` if it grew past `ef`.
- **Tie order must match Numba**, because the test demands identical ids. Numba's `heapq` orders `(score, id)` tuples, so both heaps order by score and then id; admission uses strict `>`; the stop test uses strict `<`. Five hand mutations of these three rules each made the equality test fail (then were reverted).

**Cost model.** `t_query = t_python + sum over hops of t_hop`, `t_hop ~ degree * (t_visited + t_vector + t_dot) + t_heap`, and `bytes per query ~ n_dist * (d * b + 8) + n_hops * 4 * 2M`, where `b` is 4 (float32) or 1 (int8). At 120k x 384 the vectors are 184 MB (int8: 46 MB) and the L3 is 36 MB, so almost every distance is a DRAM miss: 583 distances at about 150-190 ns is the 94 us measured. The profile tested this model; the arithmetic share came out at 15%.

**C++ design, one line each.**
- Same graph arrays for both backends (zero-copy `Graph` view through pybind11, rebuilt after `add`/`delete`/`load`).
- Dispatch once per query, not per distance; the AVX2 and scalar code live in separate translation units and namespaces, and a `ctest` test disassembles the scalar object and fails on any `ymm`/`zmm` register. A portable `-march=x86-64-v2` build plus runtime `__builtin_cpu_supports("avx2")`; the `-O3 -march=native` build is a CMake option (`-DHNSW_NATIVE=ON`) and was measured as no faster (0.96x / 1.04x).
- No `-ffast-math`: the summation order of each kernel is written out.
- Visited set: uint16 generation tags per thread, `memset` only when the tag wraps (every 65,535 queries). Result heap: a fixed array of `ef + 1`. Candidate heap: `n + 1` slots, a node enters at most once because it is marked visited first.
- `search_batch` releases the GIL; threads take 16 queries at a time from an atomic counter; each thread owns its scratch space.
- No AVX-512 kernels: the CPU has none, so they could not be tested.

**Metrics.** `recall@10 = (1/|Q|) sum_q |R_q & G_q| / 10` against exact top-10 (float64 matmul for AG News; the file's `neighbors` for GloVe). QPS = queries per timed pass / seconds; `QPS@r` = QPS at the smallest grid `ef` with recall >= r, no interpolation. Median over interleaved repetitions, not best-of (ann-benchmarks takes the best), which is more conservative on a busy host.

### Results

AG News, 120,000 documents of 384 dimensions (MiniLM sentence embeddings), 500 queries, `M=16`, `ef_construction=100`, recall@10 against exact search. **One thread, one query per Python call**, through the public `HNSWIndex.search()` for Numba and C++, `knn_query` for hnswlib, `search` for FAISS. Each number is the median of 9 interleaved repetitions with min-max in brackets, on a shared machine at load average 20-23. Ratios are computed per repetition (the engines of one repetition run within a second of each other) and then the median is shown. QPS is read at the smallest `ef` on the grid whose recall@10 is at least 0.95 (`ef` 28 for everything except FAISS, which reaches 0.95 at `ef` 24).

| variant | build s (1 core) | AG News ef @0.95 | recall@10 | QPS @0.95, 1 thread, per-query [min-max] | x Numba f32 | x hnswlib | QPS @0.95, 4 threads, batch [min-max] | x Numba f32 (4 thr) | GloVe QPS @0.90, 1 thread [min-max] | x Numba f32 |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| Numba f32 | 33 | 28 | 0.951 | 11,723 [10,510-12,086] | 1.00x [1.00-1.00] | 1.04x [0.97-1.12] | 40,010 [31,435-43,371] | 1.00x [1.00-1.00] | 1,227 [1,082-1,297] | 1.00x [1.00-1.00] |
| Numba int8 | 17 | 28 | 0.952 | 16,974 [15,439-18,073] | 1.45x [1.35-1.56] | 1.51x [1.40-1.62] | 57,732 [36,277-74,464] | 1.44x [1.04-1.72] | 989 [945-1,023] | 0.83x [0.75-0.93] |
| C++ scalar f32 | 33 | 28 | 0.951 | 8,726 [8,563-8,894] | 0.75x [0.72-0.83] | 0.78x [0.75-0.83] | 32,184 [25,030-35,055] | 0.81x [0.68-0.86] | 1,799 [1,688-1,845] | 1.42x [1.38-1.70] |
| C++ AVX2 f32 | 33 | 28 | 0.951 | 18,815 [18,081-19,647] | 1.67x [1.54-1.76] | 1.71x [1.60-1.76] | 55,155 [39,980-64,338] | 1.40x [1.00-1.69] | 2,583 [2,346-2,612] | 2.07x [1.97-2.41] |
| C++ scalar int8 | 17 | 28 | 0.952 | 9,085 [8,880-9,334] | 0.78x [0.76-0.85] | 0.81x [0.79-0.86] | 35,730 [27,920-38,215] | 0.91x [0.69-1.02] | 710 [644-752] | 0.61x [0.50-0.67] |
| C++ AVX2 int8 | 17 | 28 | 0.952 | 36,277 [30,844-38,532] | 3.18x [2.63-3.42] | 3.27x [2.95-3.42] | 148,293 [103,750-177,046] | 3.77x [2.55-4.98] | 1,834 [1,772-2,089] | 1.44x [1.39-1.93] |
| hnswlib 0.8.0 | 29 | 28 | 0.950 | 11,259 [10,472-11,523] | 0.96x [0.89-1.03] | 1.00x [1.00-1.00] | 33,235 [26,554-38,819] | 0.85x [0.65-1.20] | 1,424 [1,352-1,439] | 1.17x [1.11-1.30] |
| FAISS 1.16.1 HNSWFlat | 24 | 24 | 0.950 | 16,766 [13,642-17,760] | 1.41x [1.13-1.60] | 1.46x [1.19-1.70] | 63,120 [38,938-67,610] | 1.62x [0.95-2.10] | 1,159 [1,122-1,184] | 0.96x [0.87-1.07] |

Source: this table is the first table of `results/summary.md`, written by `python summarize.py` from the five `results/*_t1.csv` / `*_t4.csv` files. Those come from `bash run_m4.sh A` and `B` (exact commands under [Reproduce](#reproduce-the-results)). The build time is one core and is shared by the six variants of ours, which search the same two Numba-built graphs (f32 and int8).

**The short version**
- C++ with AVX2 float32 is **1.67x** the QPS of the Numba version [1.54-1.76] and **1.71x** that of hnswlib [1.60-1.76] at the same recall (0.951 against 0.950), on AG News at recall 0.95.
- C++ with AVX2 int8 vectors is **3.18x** Numba float32 [2.63-3.42] and **3.27x** hnswlib [2.95-3.42] at recall 0.952. This compares a quantized index with float32 engines, so read the float32 line first. Against its own Numba int8 twin, AVX2 int8 is 2.17x [1.82-2.35].
- Against FAISS HNSWFlat, C++ AVX2 float32 is about 1.12x by ratio of medians (18,815 against 16,766 QPS), and FAISS reaches 0.95 at a smaller `ef`. That is inside the noise of one run. At 4 threads FAISS is ahead (see below).
- Every C++ variant returns the same recall as its Numba twin at every `ef` of every run: the largest difference over 328 cells is 0.0000 (`results/summary.md`, last section).

#### Where C++ loses

Stated plainly.
- **Without SIMD, C++ loses to Numba.** The scalar float32 C++ search is 0.75x of Numba float32 [0.72-0.83]; scalar int8 is 0.78x of Numba float32 and 0.53x of its own Numba int8 twin. LLVM vectorizes Numba's dot product; the scalar C++ kernel is built not to be vectorized (`no-tree-vectorize`, checked by a disassembly test). The SIMD kernel is what moves C++ past Numba.
- **A hand-written AVX2 dot product is not faster than Numba's compiled one**: 9.7 ns against 11.0 ns on a 384-float row in L1 (the same within noise), and Numba's was a little faster on cold rows (114 against 147 ns). The gain is not in the arithmetic. It comes from the memory access pattern of the search ([where the time goes](#where-the-time-goes)).
- **FAISS wins at 4 threads in float32.** Batch mode, 4 threads, recall 0.95: FAISS 63,120 QPS [38,938-67,610] against C++ AVX2 float32 55,155 [39,980-64,338]. The ranges overlap heavily on this host, but the medians favour FAISS. C++ AVX2 int8 (148,293 QPS) is well ahead of both.
- **int8 helps less on GloVe, and scalar int8 loses there too.** On GloVe-100 (100 dimensions, so an int8 row is only 100 bytes) the int8 index needs `ef` 576 for recall 0.90 where float32 needs 448. C++ AVX2 int8 is 1.44x Numba float32 there, scalar int8 is 0.61x, and Numba's own int8 path is 0.83x of its float32 path.
- **Four threads do not give four times.** C++ AVX2 float32: 55,155 QPS in 4-thread batch against 18,815 per query on one thread (2.9x; batch against per-query); batch against batch it is 2.67x (55,155 against 20,644 QPS) for float32 and 3.43x (148,293 against 43,193) for int8, medians from `agnews_batch_t4.csv` and `agnews_batch_t1.csv`. The cores are shared with other jobs and every thread reads random lines from the same 184 MB.
- **`search_batch` on one thread is no faster than a tight loop of `Graph.search` calls.** It is faster than `idx.search()` per query (about 11 us of a 64 us query is Python-side normalize and `list(zip(...))`), but pybind11 call overhead was never the problem.
- Not tried: a fused node layout, int8 x int8 search, SIFT-1M, GloVe at `M=32` (reasons under [What didn't work](#what-didnt-work)).

#### Key plot

![recall@10 against QPS, AG News, 1 thread, all eight variants](results/agnews_recall_qps.png)

`results/agnews_recall_qps.png`, made by `python summarize.py` from `results/agnews_query_t1.csv`. Each point is one `ef` of the grid (10 to 256), median over 9 repetitions, log scale, dashed line at recall 0.95. The same plot for GloVe-100 is `results/glove_recall_qps.png`.

#### Other protocols and GloVe-100

All from `results/summary.md`; same `M`, `ef_construction`, one build thread, every variant on the same vectors.

| protocol | C++ AVX2 float32 | C++ AVX2 int8 | file |
|---|---|---|---|
| AG News, 1 thread, batch call, x Numba f32 at recall 0.95 | 1.69x [1.61-2.16] | 3.65x [3.48-4.66] | `agnews_batch_t1.csv` |
| AG News, 4 threads, batch call, x Numba f32 (4 threads) | 1.40x [1.00-1.69] | 3.77x [2.55-4.98] | `agnews_batch_t4.csv` |
| GloVe-100, 1 thread, per query, recall 0.90 (ef 448 / 576), x Numba f32 | 2.07x [1.97-2.41] (2,583 QPS) | 1.44x [1.39-1.93] (1,834 QPS) | `glove_query_t1.csv` |
| GloVe-100, 4 threads, batch, recall 0.90, x Numba f32 | 1.92x [1.88-2.08] | 1.59x [1.29-1.74] | `glove_batch_t4.csv` |

GloVe-100 (1,183,514 vectors, 100 dimensions) tops out near recall 0.91 at `M=16`, `ef_construction=100`, so it is quoted at 0.90, never mixed into the 0.95 claim. 5 repetitions, 2,000 queries, load average 15-33. Against hnswlib at recall 0.90, 1 thread: C++ AVX2 float32 is 1.81x [1.73-1.85].

AG News is the only dataset where this graph reaches recall 0.95 (GloVe-100 tops out near 0.91), so the 0.95 claim is AG News only. Both precisions are reported on purpose: the int8 number comes from a lossy index (recall 0.952, almost the same as float32 at the same `ef`) and is compared with float32 baselines. All ratios are median-of-per-repetition-ratios from `agnews_query_t1.csv` at load 20-23 (1.67x [1.54-1.76], 3.18x [2.63-3.42], 1.71x [1.60-1.76], 3.27x [2.95-3.42]).

#### Where each number in this README comes from

| numbers | file | made by |
|---|---|---|
| results table, other protocols, GloVe, twin and reference checks | `results/summary.md`, the five `results/*_t*.csv` | `bash run_m4.sh A` / `B`, then `python summarize.py` |
| ladder table (rungs) | `results/ladder_agnews.csv`, `.md`; PERF_LOG.md | `python perf_ladder.py --phase single` / `--phase t4`, `python ladder_table.py` |
| kernel table | `results/kernels.csv`, `.md` | `python kernel_benchmark.py` |
| time split, stall share, bytes per query | `results/m1_profile.json` | `python profile_search.py` |
| C++ equals Numba on 500 real queries | `results/parity_agnews.csv` | `python parity_agnews.py` |
| hnswlib prefetch check | `results/hnswlib_prefetch_check.csv` | `python hnswlib_prefetch_check.py` |
| first, noisy AG News pass (kept as evidence) | `results/run1_load47-80/` | same commands at load 47-80 |

### What each optimization gave

The ladder: every rung is a template instantiation of the same C++ search (`cpp/search_impl.h`), timed interleaved in one process, so a rung is compared with the one before it within a second, not minutes apart. AG News, float32 index, `ef` 32 and 128, 500 queries, 1 thread, 9 repetitions, load 35-42 (a busier moment than the table above, so absolute QPS differs). "x prev" is the median of per-repetition ratios. Anything under about 10% is noise: two copies of the same machine code (`R5.4` and `R5 best`) differed by 1-5% in the median and +-25% in the per-repetition ratio.

| rung | what changed | QPS ef=32 median [min-max] | x prev (per rep) | QPS ef=128 median [min-max] | x prev (per rep) | Kept |
|---|---|---|---|---|---|---|
| R0 | Numba _query from a Python loop | 10,555 [8,712-11,013] |  | 3,299 [2,630-3,464] |  | reference |
| R1 | C++ port: scalar, std::priority_queue per query, int64 tags | 4,719 [3,659-4,952] | 0.45 [0.41-0.49] | 1,629 [1,474-1,724] | 0.51 [0.43-0.61] | no, baseline |
| R2 | + fixed reused heaps | 4,701 [3,131-4,987] | 1.00 [0.86-1.03] | 1,523 [1,255-1,711] | 0.93 [0.78-1.05] | yes, no speed change |
| R3 | + uint16 visited tags | 4,522 [3,159-5,170] | 1.01 [0.89-1.19] | 1,570 [1,089-1,733] | 1.03 [0.74-1.20] | yes, no speed change |
| R4 | + AVX2 kernel | 12,404 [10,585-13,035] | 2.58 [2.42-3.35] | 3,843 [3,343-4,164] | 2.56 [2.14-3.51] | yes |
| R5.1 | + prefetch mode 1 (AVX2 kernel) | 12,138 [9,569-13,461] | 1.04 [0.82-1.16] | 3,778 [2,187-4,133] | 0.99 [0.53-1.13] | no |
| R5.2 | + prefetch mode 2 (AVX2 kernel) | 13,516 [10,529-15,011] | 1.10 [0.90-1.30] | 4,389 [3,256-4,678] | 1.14 [0.79-1.40] | no |
| R5.3 | + prefetch mode 3 (AVX2 kernel) | 17,659 [9,250-19,141] | 1.46 [0.87-1.78] | 5,073 [4,199-5,599] | 1.34 [1.02-1.56] | no, superseded by 4 |
| R5.4 | + prefetch mode 4 (AVX2 kernel) | 18,701 [12,621-20,204] | 1.52 [0.99-1.88] | 5,971 [4,673-6,632] | 1.63 [1.14-1.80] | yes, the default |
| R5.5 | + prefetch mode 5 (AVX2 kernel) | 12,587 [11,243-14,423] | 1.01 [0.92-1.24] | 4,428 [3,889-4,662] | 1.10 [1.03-1.32] | no, reverted |
| R5.6 | + prefetch mode 6 (AVX2 kernel) | 12,491 [11,795-14,409] | 1.03 [0.97-1.24] | 4,656 [3,813-4,945] | 1.20 [0.99-1.41] | no, reverted |
| ablation | ablation: prefetch mode 4 with int64 visited tags again | 18,476 [13,342-19,786] | 0.99 [0.71-1.11] | 5,525 [4,153-6,464] | 0.93 [0.69-1.28] | - |
| R5 best (= 5.4) | AVX2 kernel, the prefetch mode chosen as 'best' | 18,803 [12,694-20,151] | 1.57 [1.02-1.81] | 5,662 [4,181-6,761] | 1.41 [1.20-1.89] | yes |
| scalar + best | scalar kernel, 'best' prefetch mode | 7,922 [6,673-8,485] | 1.68 [1.48-2.50] | 2,870 [2,415-3,002] | 1.73 [1.54-2.76] | the "C++ scalar" variant |
| API numba | idx.search() per query, backend=numba | 9,546 [8,382-10,640] |  | 3,173 [2,312-3,452] |  | - |
| API cpp | idx.search() per query, backend=cpp | 15,607 [13,755-17,803] | 1.67 [1.38-1.86] | 5,416 [3,004-6,449] | 1.81 [1.19-1.94] | - |
| R7 numba | Numba prange twin, 1 thread, one call | 9,815 [8,263-11,140] | 0.95 [0.86-1.06] | 3,325 [2,291-3,486] | 0.99 [0.67-1.16] | - |
| R7 cpp | search_batch, 1 thread, one call | 18,068 [10,640-20,121] | 0.97 [0.57-1.42] | 5,677 [3,187-6,388] | 1.04 [0.56-1.24] | yes (`search_batch`), no gain on 1 thread |
| native | same code built with -march=native | 17,802 [14,994-19,326] | 0.96 [0.78-1.51] | 5,699 [3,903-6,798] | 1.04 [0.69-1.22] | no, not adopted |

"x prev" is against the rung in the CSV column `prev`: R4 for every prefetch rung, R3 for "scalar + best", R4 for "R5 best", "API numba" for "API cpp", R5.4 for the ablation, R0 for "R7 numba", and "R5 best" for "R7 cpp" and "native".

Command: `NUMBA_NUM_THREADS=1 taskset -c 3 python perf_ladder.py --phase single`, output `results/ladder_agnews.csv`; full tables with the int8 index and the four-thread phase are in `PERF_LOG.md`. The "Kept" column is the verdict recorded there.

What each change was for, and what it did:
- **R1, naive port (0.45x / 0.51x of Numba).** Scalar kernel, a `std::priority_queue` per query, int64 visited tags. This repeats the result of the first, ctypes C++ port.
- **R2 fixed heaps, R3 uint16 visited tags: no change.** The profile had already said so: heap and visited-set work is about 6% of a query while the loads stall. They stay because they make "no allocation after warm-up" true (a test counts buffer growths) and cost nothing. Ablation: with int64 tags again, the final code is 0.99x / 0.93x (float32) and 0.92x / 0.92x (int8), so the uint16 tags are worth up to about 8% once the memory wait is hidden.
- **R4 AVX2 kernel: 2.58x / 2.56x over R3, the biggest single step**, but only 1.18x / 1.16x over Numba, because Numba's loop was already vectorized.
- **R5 prefetch, six modes.** Mode 1 is hnswlib's scheme (next neighbor's first cache line and its visited tag): no change. Mode 2 (the whole next row): 1.10x / 1.14x. Mode 3 (mark every unvisited neighbor, request all their rows at once, then score): 1.46x / 1.34x, because the loads of one expansion overlap. **Mode 4** (mode 3 plus loading the next candidate's link list while scoring this one): **1.52x / 1.63x. Kept.** Modes 5 and 6 (the same into L2 only): 1.01-1.20x, reverted.
- **int8 vectors** make a row 4x smaller (384 bytes, 6 cache lines). With mode 3 the rows of a whole expansion are in flight together, so prefetch matters more for int8 (2.23x / 2.06x for mode 3 over plain AVX2) than for float32.
- Net result of the ladder at `ef` 32 / 128, float32: **18,803 / 5,662 QPS = 1.78x / 1.72x Numba** (ratio of medians); int8: **33,788 / 11,249 = 2.67x / 2.78x** the Numba int8 loop.

### Where the time goes

Measured before writing any C++ (`python profile_search.py`, `results/m1_profile.json`; there is no `perf` on this host, so the profiler is manual timers plus operation counters from an instrumented copy of the Numba search, which is asserted to return the same ids). float32, `ef` 32: one `search()` call takes 106 us; 94 us of that is layer-0 beam search for 583 distance evaluations, which is 191 ns per distance. The arithmetic for those evaluations, run on rows that are already in cache, is 14 us (**15% of layer 0**). Replaying the same queries with their vectors in cache is 3-5x faster. The kernel micro-benchmark below shows why: one cold 384-float row costs 147 ns, one warm row 9.7 ns. A query is one cache miss after another with almost no overlap. So the levers are fewer bytes per hop (int8), more loads in flight (prefetch), small hot structures (uint16 tags) and no per-call overhead, not a faster dot product.

### Distance kernels

ns per call (CPU time of the pinned thread, median of 7), from `python kernel_benchmark.py` -> `results/kernels.csv`. "hot" = two rows in L1, calls overlap; "cold" = a random row of a 256 MB array. Every C++ kernel is called through a function pointer (about 1-2 ns), the same for ours and SimSIMD's.

| kernel | implementation | d=128 hot | d=128 cold | d=384 hot | d=384 cold | d=768 hot | d=768 cold |
|---|---|---|---|---|---|---|---|
| f32 | avx2_1acc | 5.1 | 60.3 | 16.0 | 137.3 | 42.7 | 243.5 |
| f32 | avx2_4acc | 4.3 | 59.4 | 9.7 | 147.2 | 18.9 | 259.0 |
| f32 | numba_dot | 3.7 | 48.3 | 11.0 | 114.4 | 18.3 | 206.1 |
| f32 | numpy_dot_call | 222.7 |  | 230.6 |  | 231.9 |  |
| f32 | numpy_matvec_amortized | 5.5 | 22.8 | 16.0 | 75.3 | 23.9 | 128.4 |
| f32 | scalar | 32.5 | 188.2 | 121.6 | 342.1 | 266.8 | 559.4 |
| f32 | simsimd_haswell | 5.5 | 62.4 | 16.8 | 135.7 | 42.7 | 247.2 |
| i8f32 | avx2 | 3.9 | 57.6 | 9.7 | 134.0 | 20.4 | 193.6 |
| i8f32 | numba_dot | 3.6 | 52.1 | 9.8 | 112.4 | 21.1 | 178.3 |
| i8f32 | scalar | 43.1 | 201.9 | 156.2 | 321.2 | 322.7 | 538.1 |
| i8i8 | avx2_maddubs | 1.9 | 35.8 | 4.7 | 75.4 | 9.3 | 123.4 |
| i8i8 | avx2_vnni | 1.5 | 30.3 | 2.9 | 52.8 | 5.1 | 79.5 |
| i8i8 | scalar | 33.0 | 197.8 | 89.9 | 320.1 | 176.8 | 463.7 |
| i8i8 | simsimd_haswell | 2.9 | 45.8 | 7.5 | 90.9 | 14.4 | 169.6 |
| i8i8 | simsimd_sierra | 2.5 | 38.1 | 4.8 | 61.9 | 9.3 | 107.1 |

- AVX2 float32 is **12.5x** the scalar kernel at d=384 hot (9.7 against 121.6 ns).
- **Four accumulators matter.** One accumulator: 16.0 ns; four: 9.7 ns at d=384 (1.65x); at d=768 42.7 against 18.9 ns. An FMA has about 4 cycles of latency, so one dependency chain cannot feed both FMA ports.
- **SimSIMD** (v6.5.16, its C header): our float32 kernel takes 42% less time hot (9.7 against 16.8 ns), and the gap is the accumulator count (SimSIMD uses one; our 1-accumulator row, 16.0 ns, is within 5% of its 16.8 ns). For int8 x int8, ours (`abs`/`sign` + `maddubs`, 4.7 ns) is faster than SimSIMD's Haswell kernel (7.5 ns) because SimSIMD widens to int16 first, which it needs to accept the code -128. Our quantizer never emits -128 (codes are in [-127, 127]), so each int16 pair sum is at most 2 x 127^2 = 32,258 and never saturates. This trick is exact only under that guarantee. The AVX-VNNI kernel is 2.9 ns, against 4.8 ns for SimSIMD's Sierra path (which uses the saturating `dpbssds`).
- The search itself uses the int8 x float32 kernel (float query, per-row scale), the same arithmetic as the Numba int8 path, so the two can be compared exactly. The int8 x int8 kernels are benchmarked only.
- NumPy: one `np.dot` on two 384-vectors from Python costs about 231 ns, 24 times our kernel. `X @ q` amortized over rows is 16 ns/row in cache and 75 ns/row streaming.

### Correctness

- **Strict equality** on exact-arithmetic data (every dot product is exact in float32 in any order): identical ids, order and scores for float32 and int8 indexes, scalar and AVX2 kernels, `ef` in 1, 10, 50, 200, and for every ladder rung.
- **On real data** (`results/parity_agnews.csv`, 152 configurations, 500 queries each): the ordered top-10 is identical to Numba's for 100% of queries in every row; largest score difference where ids agree 8.9e-7.
- `test_engine.py` (the original 15 tests) and `test_cpp.py` (77) pass with `HNSW_BACKEND=numba` and `=cpp`. Batch with 1 and 4 threads equals per-query search; search after `add`, `delete` and `load` sees the new graph; no buffer growth after warm-up; the uint16 tags wrap without changing an answer.
- An ASan + UBSan build of the C++ module runs `test_cpp.py` clean (77 passed). A deliberately corrupted link makes it fail, so the sanitizer is live.
- `ctest` runs the kernel tests (every kernel against a double-precision reference for d = 1..70, 100, 127, 128, 383, 384, 768, 1000) and four disassembly checks.
- One edit to the original tests: `test_engine.py` compared float scores of two different matmuls with `==`, which fails on this NumPy/OpenBLAS in the last bit. Two assertions use `allclose(rtol=1e-6)`.

### Benchmarks and measurements

- **One machine, a shared one**: Intel Core Ultra 9 285K (AVX2 and AVX-VNNI, no AVX-512), other users' jobs at load average 15-33 during the final runs. Timing is pinned to cores, interleaved, repeated and reported with min-max, but absolute QPS will differ on another machine and the C++/Numba ratios should be re-measured there.
- The baselines are the pip builds in this environment: hnswlib 0.8.0 (compiled here from the sdist) and FAISS 1.16.1 `IndexHNSWFlat`, with the same `M`, `ef_construction` and seed as ours. They are used as yardsticks only; the engine never imports them.
- The `git_sha` column of the result CSVs reads `f381904+dirty` (`15e85d4+dirty` for the prefetch check): the working tree held only edits to `summarize.py`, `run_m4.sh` and the new check script, no engine or benchmark change.
- GloVe peak memory (2.98 GB) is close to a 3 GB budget because four engines share one process; `--engines` splits them.

#### Sanity checks on "too good"

C++ beating hnswlib by 1.7x deserved a hunt for a slow baseline.
- The three baselines reproduce the numbers committed in the original repo's README: microseconds per query at `ef` 16 / 32 / 64 / 128, ours over reference, Numba 1.00 / 1.10 / 1.08 / 1.03, hnswlib 0.98 / 1.06 / 1.03 / 1.05, FAISS 0.99 / 1.07 / 1.02 / 1.06 (that run was at load 8, this one at 20-23). Recall at the same `ef` matches the reference within 0.0004.
- The installed hnswlib was compiled for this CPU: its `.so` contains 224 `ymm` instructions and 59 `vfmadd`.
- hnswlib is single-threaded (`set_num_threads(1)`), with the same `M`, `ef_construction`, seed and inner-product space on normalized vectors, and the same recall at the same `ef` (0.950 at `ef` 28).
- Per-call Python overhead does not explain it: in batch mode (one call, no per-query Python) hnswlib is still 0.90x Numba float32, and C++ AVX2 float32 is 1.69x.
- Peak memory: 1.72 GB (AG News) and 2.98 GB (GloVe, four engines in one process) by `/usr/bin/time -v` (those logs are in `logs/`, which is not committed); the committed `results/summary.md` has the in-process `getrusage` values, 1,676 MB and 2,913 MB.

### What didn't work

Real attempts and their numbers.
- **The first C++ port (ctypes, branch `experiment/cpp-backend` of the original repo): 0.68-0.87x of Numba.** 175 / 273 / 461 / 774 us against Numba's 119 / 192 / 340 / 675 us at `ef` 16 / 32 / 64 / 128, same recall. The query is bound by random DRAM reads, not arithmetic, and a straight port changes neither the reads nor the bytes. This repo's R1 (naive port) lands in the same place: 0.45x / 0.51x.
- **Fixed heaps and uint16 tags changed nothing on their own** (1.00x / 0.93x and 1.01x / 1.03x). They matter only after the memory wait is gone.
- **hnswlib-style prefetch (mode 1): 1.04x / 0.99x.** One distance is about 10 ns of arithmetic, much less than the 80+ ns load latency, so prefetching one row ahead arrives too late.
- **L2-only prefetch (modes 5 and 6): 1.01-1.20x, slower than mode 4.** Reverted. If line-fill buffers were the only limit, L2-only would have helped; not measured further (no `perf`).
- **`-march=native` for the whole module: 0.96x / 1.04x.** Not adopted.
- **Transparent huge pages** for the vector array (a TLB-miss suspect): the array already sits on huge pages (178,176 of 180,000 kB), and a forced copy ran at 1.04x / 1.19x with ranges [0.80-2.10 / 0.96-1.46], which is noise. One-off check, script not kept.
- **Batch call on one thread: no gain over a bare loop** (0.97x / 1.04x). pybind11 overhead was not the cost.
- **My explanation of the gap to hnswlib was only half right.** I first guessed hnswlib is slower because it prefetches one cache line per neighbor and takes a per-node mutex. `hnswlib_prefetch_check.py` times the same C++ AVX2 float32 code with no prefetch, with hnswlib's prefetch scheme and with mode 4, interleaved with hnswlib, at `ef` 28 (`results/hnswlib_prefetch_check.csv`, bare calls, load 19):

| engine | recall@10 | QPS median [min-max] | x hnswlib (per rep) |
|---|---|---|---|
| hnswlib 0.8.0 | 0.9504 | 10,670 [9,759-10,968] | 1.00x |
| C++ AVX2 f32, no prefetch | 0.9506 | 13,917 [11,935-14,527] | 1.33x [1.12-1.36] |
| C++ AVX2 f32, hnswlib-style prefetch (mode 1) | 0.9506 | 15,231 [13,040-15,571] | 1.41x [1.34-1.45] |
| C++ AVX2 f32, mode 4 (ours) | 0.9506 | 20,522 [19,778-21,331] | 1.94x [1.88-2.07] |

Our code is already 1.33x hnswlib with no prefetch at all, so prefetch explains only the step from 1.41x to 1.94x. The first 1.33x is something else in hnswlib's search loop that I have not isolated (its per-node locking, its visited-list pool, its generic heap and distance-function indirection are candidates; I did not read or instrument hnswlib's source for this). The 1.94x here is higher than the 1.71x in the results table because these are bare calls without the Python wrapper of `HNSWIndex.search()`.
- **Not done.** O1 (links and vector in one contiguous node record) and O2 (int8 x int8 search with a quantized query): at the final configuration an int8 query costs about 50 ns per distance of which at most 5-10 ns is arithmetic, so O2 could win at most about 10%, below the noise floor, and it breaks the exact comparison with Numba. **SIFT-1M** (needs an L2 metric in the build path of both backends) and **GloVe at `M=32`, `ef_construction=200`** (needs another 25-minute single-core build per index kind and a second 3 GB-capped run) were stretch goals and were not run.
- **The first AG News pass was unusable for ratios.** It ran at load 39-80 and the per-repetition spread was 2-4x (Numba float32 at 4 threads was only 1.14x its 1-thread rate). I reran the three AG News files at load about 20. The point estimates agreed (3.25x against 3.18x; 1.71x against 1.67x); only the spreads tightened. The first pass is kept in `results/run1_load47-80/`.

## 3. Tech Stack, APIs, and Other Resources

- **Languages and build**: Python 3.11, C++20 (g++ 13 or newer) with AVX2 intrinsics, CMake 3.24+ and Ninja, pybind11.
- **Python libraries**: numpy, numba (the baseline engine), pybind11, h5py, matplotlib, pytest; `sentence-transformers` and `datasets` only for `get_data.py`.
- **Test and benchmark tools**: ctest with GoogleTest and Google Benchmark (used if installed, otherwise CMake downloads them), an ASan + UBSan build, SimSIMD (v6.5.16, now named NumKong) for the kernel comparison.
- **Baselines**: hnswlib 0.8.0 and FAISS 1.16.1 (`faiss-cpu`), benchmarks only.
- **External services**: none at run time. `get_data.py` downloads AG News and MiniLM through the Hugging Face libraries, and the GloVe file from ann-benchmarks.

### Datasets

- **AG News**: 120,000 training texts and the first 500 test texts of `fancyzhx/ag_news` (Zhang, Zhao, LeCun, 2015; non-commercial research use), embedded with `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), L2-normalized. `get_data.py` rebuilds the file; its first 2,000 documents and the 500 queries match the file used here to 3e-7 (checked). Not redistributed.
- **GloVe-100** (Pennington, Socher, Manning, 2014; Twitter 27B, 100-d), packaged by ann-benchmarks (`glove-100-angular.hdf5`, 485,413,888 bytes). Not redistributed. First 2,000 of its 10,000 test queries are used; ground truth is the file's `neighbors`.

### Papers, specs and prior work

- Y. Malkov, D. Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320).
- [vector_search-from-scratch](https://github.com/dangnguyenducanh/vector_search-from-scratch): the original Python and Numba engine this repo ports.
- [hnswlib](https://github.com/nmslib/hnswlib) and [FAISS](https://github.com/facebookresearch/faiss): the baselines. [ann-benchmarks](https://github.com/erikbern/ann-benchmarks): datasets and the recall-against-QPS method.
- [SimSIMD](https://github.com/ashvardanian/SimSIMD) (v6.5.16, now named NumKong): distance kernels compared in the kernel benchmark. [pybind11](https://github.com/pybind/pybind11): the Python binding.
- AG News: X. Zhang, J. Zhao, Y. LeCun, *Character-level convolutional networks for text classification*, 2015. GloVe: J. Pennington, R. Socher, C. Manning, *GloVe: Global vectors for word representation*, 2014. MiniLM: Wang et al., *MiniLM*, 2020 (`all-MiniLM-L6-v2`).

## 4. Getting Started: Setup and Running Instructions

### Prerequisites

Linux x86-64 with AVX2 (the scalar fallback also needs x86: the build uses `-march=x86-64-v2`), Python 3.11, g++ 13 or newer (C++20), CMake 3.24+, Ninja. GoogleTest and Google Benchmark are used if installed, otherwise CMake downloads them (that download path was not exercised on the build host, where both are installed).

### Install, build and run the tests

```bash
git clone https://github.com/dangnguyenducanh/hnsw-simd.git && cd hnsw-simd
pip install -r requirements.txt            # numpy, numba, pybind11, h5py, matplotlib, pytest, hnswlib, faiss-cpu
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j4                    # writes _hnswcpp*.so next to hnsw.py, plus test_kernels and bench_kernels
ctest --test-dir build                     # kernel tests + four disassembly (ISA) checks
HNSW_BACKEND=numba python -m pytest -q test_engine.py test_cpp.py     # 92 passed
HNSW_BACKEND=cpp   python -m pytest -q test_engine.py test_cpp.py     # 92 passed
```

### Get the data and run a smoke test

```bash
python get_data.py agnews                  # AG News -> MiniLM embeddings, about 15 minutes on CPU
python get_data.py glove                   # 485 MB from ann-benchmarks
python ann_benchmark.py --dataset agnews --quick       # smoke test: 10k docs, 3 ef values, 2 reps, writes logs/
```

### Reproduce the results

The full benchmark runs of this README (the cores are the ones of the build host: single-thread timing on one core, 4-thread timing on four others; adapt the `taskset` ranges to your machine, and keep the machine otherwise idle if you can):

```bash
taskset -c 3   python ann_benchmark.py --dataset agnews --mode query --threads 1   # results/agnews_query_t1.csv, the headline run
taskset -c 3   python ann_benchmark.py --dataset agnews --mode batch --threads 1   # results/agnews_batch_t1.csv
taskset -c 4-7 python ann_benchmark.py --dataset agnews --mode batch --threads 4   # results/agnews_batch_t4.csv
taskset -c 3   python ann_benchmark.py --dataset glove  --mode query --threads 1   # results/glove_query_t1.csv   (about 3 GB of RAM)
taskset -c 4-7 python ann_benchmark.py --dataset glove  --mode batch --threads 4   # results/glove_batch_t4.csv
python summarize.py                                                                 # results/summary.md and the two PNG plots
```

`run_m4.sh` is the exact script used. Other experiments: `python profile_search.py` (time split), `python kernel_benchmark.py` (kernel table; runs `build/bench_kernels`), `python perf_ladder.py --phase single` and `--phase t4` then `python ladder_table.py` (ladder), `python parity_agnews.py` (C++ equals Numba on 500 real queries), `python hnswlib_prefetch_check.py`. The AVX2 module is picked at import by CPU detection; `HNSW_KERNEL=scalar` forces the scalar kernels, `HNSW_BACKEND=numba` forces the Numba search. The table under [Where each number in this README comes from](#where-each-number-in-this-readme-comes-from) lists the command for each result.

### Python API

The original signatures are unchanged:

```python
from hnsw import HNSWIndex
idx = HNSWIndex(dim=384, M=16, ef_construction=100, int8=False)   # backend: "cpp" if the module is built, else "numba"
idx.add(vectors); idx.search(query, k=10, ef=50)                    # [(id, cosine), ...]
ids, scores = idx.search_batch(queries, k=10, ef=50, threads=4)     # new: int32 [nq, k], float32 [nq, k]
```

## 5. How to Contribute and Report Issues

Open issues and pull requests at https://github.com/dangnguyenducanh/hnsw-simd. For a bug report, include the commit, your CPU (AVX2 or not), the compiler version and the failing command with its output.

Before a pull request, run the same checks as the build above:

```bash
ctest --test-dir build
HNSW_BACKEND=numba python -m pytest -q test_engine.py test_cpp.py
HNSW_BACKEND=cpp   python -m pytest -q test_engine.py test_cpp.py
```

All three must pass (92 tests in the two pytest runs). If you change the C++ code, also configure a second build directory with `-DHNSW_SANITIZE=ON` (ASan + UBSan) and run `test_cpp.py` against it. If you change a kernel or the search, `python parity_agnews.py` checks that C++ still returns the same ids as Numba on real queries. The repo uses no linter or formatter. A performance claim in a pull request should come with the command, the load average and the min-max over interleaved repetitions, as in `PERF_LOG.md`.

## 6. Conclusion and License

This project shows that the gain of C++ over Numba on this index does not come from a faster dot product but from the memory access pattern of the search: smaller rows (int8), loads in flight (prefetch) and small hot structures. Without SIMD the C++ search loses to Numba, and FAISS is ahead in float32 at 4 threads (see [Where C++ loses](#where-c-loses)).

### Limits

- The engine is cosine only (it normalizes on insert). That is why SIFT-1M (Euclidean) is not run.
- Only **unfiltered top-k search** is C++. Index build, delete repair and filtered search are the original Numba code.
- AVX-512 is untested, and no AVX-512 code exists, by design.
- The int8 numbers use a quantized index; recall is almost the same as float32 at the same `ef` on AG News (0.952 against 0.951) but not identical.

### Next steps

- A fused node layout (links and vector in one contiguous record), int8 x int8 search with a quantized query, SIFT-1M (needs an L2 metric in the build path of both backends) and GloVe at `M=32`, `ef_construction=200` were not tried or run; the reasons are under [What didn't work](#what-didnt-work).

### License

The code is released under the MIT License, see [LICENSE](LICENSE). Third-party data and code keep their own licences: AG News (non-commercial research use), GloVe, `all-MiniLM-L6-v2` (Apache-2.0), hnswlib, FAISS, SimSIMD and pybind11. None of the datasets is redistributed.
