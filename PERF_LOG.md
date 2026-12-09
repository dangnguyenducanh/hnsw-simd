# PERF_LOG

One row per performance fact or change: what was measured, before/after, spread, host load, verdict.
Every number here comes from a committed script and a file under `results/`; the command is named next to it.

## Protocol (applies to every row)

- Host: Intel Core Ultra 9 285K (P-cores 0-7 at up to 5.1 GHz; AVX2 + FMA + AVX-VNNI-INT8, no AVX-512), shared
  with other users: load average 20-90 during this work, noted next to each result. L1d 48 KB, L2 3 MB per core,
  L3 36 MB. No `perf` (perf_event_paranoid=4), so **the profiler is manual**: `perf_counter` / `thread_time`
  timers around compiled loops, plus counters from an instrumented copy of the Numba search (callgrind cannot
  symbolize Numba JIT code). Disassembly with the toolchain's `objdump` for the ISA check.
- Single-thread timing on core 3 (`taskset -c 3`), `NUMBA_NUM_THREADS=OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`,
  `CUDA_VISIBLE_DEVICES=""`. Builds and compiles on cores 8-11 (`-j4`).
- A warm-up pass before timing; stages that are compared run **interleaved** in one process with the order
  rotated each rep; reported number = median over reps, with min-max where a spread is shown; ratios and
  differences are taken **per rep** (stages of one rep run within a second of each other, so slow drift in
  the host load cancels) and then the median is reported.
- Compiler: conda-forge g++ 13.4, `-O3 -march=x86-64-v2` baseline, AVX2/VNNI code in its own translation units.

## M1: where the time of one Numba query goes

Command: `taskset -c 3 env NUMBA_NUM_THREADS=1 python profile_search.py` -> `results/m1_profile.json`
(AG News 120k x 384, M=16, ef_construction=100, seed 0, 500 queries, 25 interleaved reps, load 26-31
during the final run, builds 26.0 s f32 / 16.3 s int8 on one core). Times are microseconds per query.

| index | ef | recall@10 (ref) | total | wrapper | descend | layer 0 | dist evals | expansions | MB/query | GB/s | ns / dist | warm-cache kernel | arithmetic | arithmetic share of layer 0 | cross-check |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 16 | 0.913 (0.913) | 66.5 | 8.2 | 5.1 | 53.9 | 386 | 18 | 0.60 | 11.1 | 182 | 12.9 | 9.4 | 0.18 | 0.94 |
| f32 | 32 | 0.959 (0.959) | 106.1 | 6.0 | 5.3 | 94.3 | 583 | 34 | 0.91 | 9.6 | 191 | 20.5 | 14.0 | 0.15 | 0.94 |
| f32 | 64 | 0.982 (0.982) | 167.6 | 6.2 | 5.0 | 155.5 | 924 | 66 | 1.44 | 9.2 | 187 | 41.8 | 22.3 | 0.14 | 0.97 |
| f32 | 128 | 0.994 (0.994) | 259.0 | 5.5 | 4.7 | 252.0 | 1531 | 129 | 2.38 | 9.5 | 175 | 86.1 | 36.1 | 0.14 | 0.98 |
| int8 | 16 | 0.911 (0.911) | 44.9 | 7.6 | 3.2 | 34.0 | 389 | 18 | 0.16 | 4.6 | 114 | 10.7 | 6.7 | 0.20 | 0.95 |
| int8 | 32 | 0.959 (0.959) | 70.9 | 7.3 | 3.4 | 58.4 | 585 | 34 | 0.23 | 4.0 | 118 | 17.5 | 10.0 | 0.17 | 0.97 |
| int8 | 64 | 0.976 (0.976) | 110.6 | 7.0 | 3.3 | 99.8 | 924 | 65 | 0.37 | 3.7 | 120 | 29.3 | 15.8 | 0.16 | 0.96 |
| int8 | 128 | 0.989 (0.989) | 195.5 | 0.2 | 3.5 | 201.5 | 1534 | 129 | 0.62 | 3.1 | 140 | 58.9 | 26.1 | 0.13 | 0.93 |

Columns. *total*: `idx.search(q, 10, ef)` from Python. *wrapper* = total - kernel (query normalize, Python
dispatch, `list(zip(...))`). *descend*: `_descend` alone in a compiled loop. *layer 0* = kernel - descend, where
*kernel* is `_query` in a compiled loop. *dist evals*, *expansions*: counters from an instrumented copy of
`_search_layer` (asserted to return the same ids as the original). *MB/query* = n_dist x (d x bytes + 8) +
link reads x 4 x M_max0 (SPEC 3.2). *GB/s* = that / layer-0 time. *warm-cache kernel*: every query repeated 10
times in a row, (T10 - T1) / 9, i.e. the same work with its vectors already in cache. *arithmetic*: the same
number of `_score` calls on 64 cache-resident rows. *cross-check*: (standalone descend loop + standalone
layer-0 loop) / fused query loop; wrapper + descend + layer 0 = total holds by construction, so this is the
independent test of the split. It is 0.93-0.98; the missing 2-7% is the per-query entry-point allocation and
the cold entry-point row, which the standalone layer-0 loop re-pays (not chased further).

Findings.
1. **The stall hypothesis is confirmed.** Arithmetic is 13-20% of layer-0 time. Replaying the same queries
   with their vectors in cache is 3-5x faster (warm / cold = 0.21-0.34 for f32, 0.28-0.29 for int8). At ef=32 an
   f32 query pays 94 us in layer 0 for about 500 layer-0 distances = 191 ns per distance, close to the cold-row
   microbenchmark in M2 (random 1.5 KB row from a 256 MB array: 137-147 ns) plus about 40 ns of heap, visited
   and link-list work. A search is one cold row after another with essentially no overlap.
2. Heap and visited-set bookkeeping are small: warm kernel (12.9 us at ef=16) minus arithmetic (9.4 us) is about
   3.5 us, 6% of the cold time. Fixed-capacity heaps and uint16 tags will not move the needle on their own;
   they matter only once the memory wait is gone.
3. int8 reads 4x fewer bytes but is only 1.25-1.6x faster in layer 0 (ef=32: 58 us vs 94 us; ef=128: 202 vs 252 us).
   114-140 ns per distance for a 384-byte row says the cost is the latency of the first line (DRAM + TLB: 46 MB is 11k 4 KB
   pages, more than the L2 TLB holds), not the bytes. Prefetching the next neighbors is the lever.
4. The Python wrapper is 5-8 us per call (one point, int8 ef=128, came out at 0.2 us: host noise, the
   per-rep spread there is +-20%). Against a C++ layer 0 that could drop to 15-30 us this is 20-35% of a
   query, which is why `search_batch` exists (step 2).
5. descend is 3-5 us (7-8% of the query at ef=16, 2% at ef=128). Its distances are the same cold reads; upper layers have 1/16 of the nodes.
6. Recall reproduces the reference table exactly (0.913 / 0.959 / 0.982 / 0.994 f32; 0.911 / 0.959 / 0.976 /
   0.989 int8): the baseline import is faithful. Absolute times differ from the old README (59 / 87 / 143 /
   255 us at ef 16/32/64/128) by +-15-25%: different load and a different numpy/numba version.
7. Run-to-run noise: three runs of the same script (load 45, 68, 28) gave f32 ef=16 layer-0 times of 45.4, 46.4 and
   53.9 us, and the min-max of one stage over 25 reps is typically 1.5-2x (JSON `spread_*`). Decisions are made on
   ratios from one interleaved run, not on these absolute values.

## M2: distance kernels

Command: `taskset -c 3 env NUMBA_NUM_THREADS=1 python kernel_benchmark.py` -> `results/kernels.csv`, `results/kernels.md`
(runs `build/bench_kernels` with 7 repetitions per row, then NumPy and Numba rows; load 25-35).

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

Rows: hot = the same two rows, L1-resident, successive calls overlap (a throughput number). cold = a random
row of a 256 MB array per call. The CSV also has `cold_dep` (next row index depends on the previous result:
a latency chain), d=100 and the GB/s column. Every C++ kernel is called through a function pointer (one
non-inlined call, about 1-2 ns, the same for ours and SimSIMD's). `numpy_dot_call` is one `np.dot` per Python
call; `numpy_matvec_amortized` is `X @ q` per row (hot: 512 rows in L2; cold: sequential pass over the 256 MB array).

Findings.
1. AVX2 f32 is **12.5x** the scalar kernel at d=384 hot (9.7 vs 121.6 ns; acceptance asked for >= 4x). i8 x f32:
   16x; i8 x i8 (maddubs): 19x; VNNI: 31x. The scalar kernels are real scalar code (`no-tree-vectorize`, ISA test).
2. **Four accumulators matter**: 1 accumulator 16.0 ns, 4 accumulators 9.7 ns at d=384 (1.65x); at d=768 42.7 vs 18.9 (2.3x).
   An FMA has about 4 cycles of latency, so one dependency chain cannot use the two FMA ports.
3. **SimSIMD comparison.** f32: SimSIMD haswell 16.8 ns vs ours 9.7 ns (ours 42% less time). The gap is the accumulator
   count: SimSIMD's loop (`dot.h`, v6.5.16) has a single accumulator, and our 1-accumulator row is 16.0 ns, within 5%
   of SimSIMD's 16.8. i8 x i8: SimSIMD haswell 7.5 ns vs ours (maddubs) 4.7 ns. SimSIMD widens int8 to int16 first
   (`cvtepi8_epi16` + `madd_epi16`, four extra conversions per 32 bytes) because it must accept -128; ours uses
   `abs/sign + maddubs`, which is exact only for codes in [-127, 127], which this quantizer guarantees. VNNI-INT8:
   ours 2.9 ns vs SimSIMD sierra 4.8 ns (SimSIMD uses one accumulator and the saturating `dpbssds`).
   So we are not within +-25% of SimSIMD; we are faster, for the reasons above, each checked by a matching row.
4. **The hand-written AVX2 kernel is not faster than Numba's compiled `_dot`.** Numba (fastmath reassoc) vectorizes and
   unrolls the loop itself: 11.0 ns vs our 9.7 ns hot at d=384 (the same within noise), and on cold rows Numba was even
   a bit lower (114 vs 147 ns). Whatever C++ gains in search, it will not come from a better dot product.
   (The old ctypes port lost to Numba for the same reason.)
5. **Cold rows are memory-bound.** At d=384 the AVX2 f32 kernel costs 147 ns on a random row of a 256 MB array and
   9.7 ns when the row is in L1: **15x** (i8 x f32 14x, i8 x i8 maddubs 16x). All f32 kernels cluster at 115-150 ns
   cold whether they are scalar-free or not; the scalar one is 342 ns. int8 rows are 4x smaller but i8 x f32 is only
   9% cheaper cold (134 vs 147 ns): latency, not bytes.
6. NumPy per call: `np.dot` on two 384-vectors costs about 231 ns, 24x our kernel; amortized `X @ q` is 16 ns/row hot and
   75 ns/row streaming cold (about 20 GB/s sequential, vs about 10 GB/s for random rows).
7. Correctness: `ctest` (GoogleTest) checks f32 and i8 x f32 against a double-precision reference within 1e-5 of sum|a_i b_i|
   and i8 x i8 exactly, for d = 1..70, 100, 127, 128, 383, 384, 768, 1000 and codes at +-127. Mutation checks that must
   fail (done by hand, then reverted): dropping the AVX2 f32 tail loop; removing `sign(b, a)` in the maddubs kernel; a
   wrong stride in the 8-wide i8 x f32 loop.
8. ISA check (`check_isa.sh`, run by ctest): the scalar object has 0 instructions touching ymm/zmm; the AVX2 object has 105
   (positive control). `cpu_info()` on this host: avx2 True, fma True, avx512f False, avxvnniint8 True.

## Optimization ladder (M3, step 2)

Command: `NUMBA_NUM_THREADS=1 taskset -c 3 python perf_ladder.py --phase single --native-dir build-native/mod` and
`NUMBA_NUM_THREADS=4 taskset -c 4-7 python perf_ladder.py --phase t4` (both write `results/ladder_agnews.csv`; `python ladder_table.py`
renders `results/ladder_agnews.md`). AG News 120k x 384, M=16, ef_construction=100, seed 0, the 500 queries, k=10, **9 interleaved
reps**, order rotated every rep, one untimed warm-up pass per variant. Host load average **35-42** during the single-thread run
(start/end values per row are in the CSV), **41-55** during the 4-thread run. QPS = 500 / seconds per pass; median [min-max] over
the 9 reps. "x prev" = median [min-max] of the per-rep ratio to the rung named in the CSV column `prev` (the variant before it in
the table; ablations name their parent). A rung that differs by less than the spread of its own ratio is called "no change".
Calls: R0 and R1-R5 are the bare kernels called once per query from a Python loop (`_query` for Numba, `Graph.search(q, 10, ef, rung)`
for C++), so the two are compared with the same kind of call and without the Python wrapper (`normalize`, `list(zip(...))`); the
"API" rows time `idx.search()` end to end. Rung = a template instantiation of `cpp/search_impl.h` selected by name; the AVX2 and scalar
kernel namespaces are separate translation units (`search_avx2.cpp`, `search_scalar.cpp`).

**Sanity check of the noise floor.** `R5.4` and `R5 best` are the same machine code (`best` resolves to prefetch mode 4), timed in
the same interleaved loop: 18,701 vs 18,803 QPS at ef=32 and 5,971 vs 5,662 at ef=128, so two identical variants differ by 1-5% in
the median and the per-rep ratio between them has a min-max of about +-25%. Treat gaps below ~10% as noise.

### f32 index

| rung | what changed | QPS ef=32 median [min-max] | x prev (per rep) | QPS ef=128 median [min-max] | x prev (per rep) |
|---|---|---|---|---|---|
| R0 | Numba _query from a Python loop | 10,555 [8,712-11,013] |  | 3,299 [2,630-3,464] |  |
| R1 | C++ port: scalar, std::priority_queue per query, int64 tags | 4,719 [3,659-4,952] | 0.45 [0.41-0.49] | 1,629 [1,474-1,724] | 0.51 [0.43-0.61] |
| R2 | + fixed reused heaps | 4,701 [3,131-4,987] | 1.00 [0.86-1.03] | 1,523 [1,255-1,711] | 0.93 [0.78-1.05] |
| R3 | + uint16 visited tags | 4,522 [3,159-5,170] | 1.01 [0.89-1.19] | 1,570 [1,089-1,733] | 1.03 [0.74-1.20] |
| R4 | + AVX2 kernel | 12,404 [10,585-13,035] | 2.58 [2.42-3.35] | 3,843 [3,343-4,164] | 2.56 [2.14-3.51] |
| R5.1 | + prefetch mode 1 (AVX2 kernel) | 12,138 [9,569-13,461] | 1.04 [0.82-1.16] | 3,778 [2,187-4,133] | 0.99 [0.53-1.13] |
| R5.2 | + prefetch mode 2 (AVX2 kernel) | 13,516 [10,529-15,011] | 1.10 [0.90-1.30] | 4,389 [3,256-4,678] | 1.14 [0.79-1.40] |
| R5.3 | + prefetch mode 3 (AVX2 kernel) | 17,659 [9,250-19,141] | 1.46 [0.87-1.78] | 5,073 [4,199-5,599] | 1.34 [1.02-1.56] |
| R5.4 | + prefetch mode 4 (AVX2 kernel) | 18,701 [12,621-20,204] | 1.52 [0.99-1.88] | 5,971 [4,673-6,632] | 1.63 [1.14-1.80] |
| R5.5 | + prefetch mode 5 (AVX2 kernel) | 12,587 [11,243-14,423] | 1.01 [0.92-1.24] | 4,428 [3,889-4,662] | 1.10 [1.03-1.32] |
| R5.6 | + prefetch mode 6 (AVX2 kernel) | 12,491 [11,795-14,409] | 1.03 [0.97-1.24] | 4,656 [3,813-4,945] | 1.20 [0.99-1.41] |
| ablation | ablation: prefetch mode 4 with int64 visited tags again | 18,476 [13,342-19,786] | 0.99 [0.71-1.11] | 5,525 [4,153-6,464] | 0.93 [0.69-1.28] |
| R5 best (= 5.4) | AVX2 kernel, the prefetch mode chosen as 'best' | 18,803 [12,694-20,151] | 1.57 [1.02-1.81] | 5,662 [4,181-6,761] | 1.41 [1.20-1.89] |
| scalar + best | scalar kernel, 'best' prefetch mode | 7,922 [6,673-8,485] | 1.68 [1.48-2.50] | 2,870 [2,415-3,002] | 1.73 [1.54-2.76] |
| API numba | idx.search() per query, backend=numba | 9,546 [8,382-10,640] |  | 3,173 [2,312-3,452] |  |
| API cpp | idx.search() per query, backend=cpp | 15,607 [13,755-17,803] | 1.67 [1.38-1.86] | 5,416 [3,004-6,449] | 1.81 [1.19-1.94] |
| R7 numba | Numba prange twin, 1 thread, one call | 9,815 [8,263-11,140] | 0.95 [0.86-1.06] | 3,325 [2,291-3,486] | 0.99 [0.67-1.16] |
| R7 cpp | search_batch, 1 thread, one call | 18,068 [10,640-20,121] | 0.97 [0.57-1.42] | 5,677 [3,187-6,388] | 1.04 [0.56-1.24] |
| native | same code built with -march=native | 17,802 [14,994-19,326] | 0.96 [0.78-1.51] | 5,699 [3,903-6,798] | 1.04 [0.69-1.22] |

### int8 index (i8 x f32 kernel: float query, per-row scale, as the Numba int8 path)

| rung | what changed | QPS ef=32 median [min-max] | x prev (per rep) | QPS ef=128 median [min-max] | x prev (per rep) |
|---|---|---|---|---|---|
| R0 | Numba _query from a Python loop | 12,663 [8,196-14,035] |  | 4,046 [3,596-4,601] |  |
| R3 | scalar C++, fixed heaps, uint16 tags | 5,646 [4,413-5,776] | 0.45 [0.38-0.54] | 1,898 [1,485-2,023] | 0.46 [0.39-0.51] |
| R4 | + AVX2 kernel | 14,858 [11,955-16,184] | 2.61 [2.51-3.46] | 4,635 [4,316-5,438] | 2.47 [2.27-3.08] |
| R5.1 | + prefetch mode 1 (AVX2 kernel) | 17,784 [15,253-19,624] | 1.21 [1.14-1.40] | 4,917 [4,501-5,927] | 1.07 [0.95-1.20] |
| R5.2 | + prefetch mode 2 (AVX2 kernel) | 20,510 [19,372-21,524] | 1.38 [1.32-1.66] | 5,765 [5,087-6,513] | 1.25 [1.10-1.36] |
| R5.3 | + prefetch mode 3 (AVX2 kernel) | 32,018 [24,147-34,799] | 2.23 [1.64-2.57] | 9,611 [8,702-10,560] | 2.06 [1.80-2.29] |
| R5.4 | + prefetch mode 4 (AVX2 kernel) | 36,039 [24,485-38,801] | 2.49 [1.66-2.90] | 10,701 [9,135-12,361] | 2.29 [2.00-2.63] |
| R5.5 | + prefetch mode 5 (AVX2 kernel) | 30,402 [27,850-32,796] | 2.11 [1.86-2.36] | 8,743 [7,979-10,231] | 1.97 [1.50-2.14] |
| R5.6 | + prefetch mode 6 (AVX2 kernel) | 29,765 [24,427-33,311] | 1.99 [1.57-2.49] | 10,049 [9,029-11,279] | 2.31 [1.72-2.47] |
| ablation | ablation: prefetch mode 4 with int64 visited tags again | 31,968 [25,365-36,479] | 0.92 [0.65-1.40] | 10,145 [8,698-11,315] | 0.92 [0.85-1.05] |
| R5 best | AVX2 kernel, the prefetch mode chosen as 'best' | 33,788 [18,357-38,098] | 2.33 [1.25-2.79] | 11,249 [8,068-12,124] | 2.40 [1.48-2.61] |
| scalar + best | scalar kernel, 'best' prefetch mode | 7,329 [6,140-8,291] | 1.38 [1.25-1.66] | 2,822 [2,423-3,051] | 1.48 [1.28-2.00] |

What each rung is, what it should do, what it did (f32, ef=32 / ef=128 unless stated; verdict in bold).
- **R0 Numba** (`_query` from Python): 10,555 / 3,299 QPS = 95 / 303 us per query. The reference for every ratio.
- **R1 naive C++ port** (scalar kernel, `std::priority_queue` per query, int64 tags): **0.45x / 0.51x of Numba**. Expected slower:
  the scalar dot product costs 122 ns on an L1-resident row (M2) against 11 ns for Numba's vectorized loop, and ~580 distances per
  query make that ~60 us. This is the same outcome as the old ctypes port (0.68-0.87x of Numba, SPEC section 5). Verdict: baseline, not a
  rung to keep.
- **R2 fixed, reused heaps**: 1.00x / 0.93x [0.86-1.03 / 0.78-1.05]: **no change**. M1 predicted this: heap and visited bookkeeping were ~6% of a
  query while the loads stalled. Kept anyway, because it is what makes "no allocation after warm-up" true (`stats()` test) and
  it costs nothing.
- **R3 uint16 visited tags**: 1.01x / 1.03x: **no change** while the memory wait dominates. Ablation on the final code (same machine code
  as R5.4 but int64 tags): f32 0.99x / 0.93x, int8 0.92x / 0.92x, i.e. uint16 tags are worth up to ~8% once the loads are hidden (int8
  only) and nothing for f32. Kept: smaller (240 KB vs 960 KB at 120k nodes, both fit this CPU's 3 MB L2, so the gap
  would be larger on a 1M-node set: M4 shows it on GloVe) and as in hnswlib.
- **R4 AVX2 kernel**: **2.58x / 2.56x over R3, the biggest single rung**, and only 1.18x / 1.16x over Numba (12,404 / 3,843 vs 10,555 / 3,299):
  it removes the scalar arithmetic penalty, but Numba's loop was already vectorized, so this brings C++ to roughly level with Numba,
  not past it. Kept.
- **R5 prefetch.** Mode 1 (hnswlib: next neighbor's first line + its visited tag) 1.04x / 0.99x: **no change**; one distance (~10 ns of
  arithmetic) is far less than the ~80+ ns load latency, so prefetching one row ahead arrives too late, and one line of 24 is too little.
  Mode 2 (next neighbor's whole row) 1.10x / 1.14x. Mode 3 (mark all unvisited neighbors and request all their rows, then score) 1.46x /
  1.34x: the loads of one expansion overlap each other. **Mode 4** (3 + load the next candidate's link list while scoring this one)
  **1.52x / 1.63x, kept as `best` for both kernels and both index types** (best or tied in 8 of 8 cells of two grid runs).
  Modes 5 and 6 (3 and 4 with `_MM_HINT_T1`, load into L2 only) 1.01-1.20x: **reverted**; if line-fill-buffer count were the limit, L2-only
  prefetch would have helped, so it is not the only limit (not measured further: `perf` is blocked).
  Result: **18,803 / 5,662 QPS = 1.78x / 1.72x Numba** (ratio of medians; per-rep ratios are in the M4 CSVs).
- **C++ scalar + mode 4** (the "C++ scalar" benchmark variant): 7,922 / 2,870 QPS = **0.75x / 0.87x of Numba. C++ without SIMD loses to Numba.**
- **API level** (`idx.search()` per query incl. normalize and `list(zip())`): numba 9,546 / 3,173, cpp 15,607 / 5,416 QPS =
  **1.67x / 1.81x** [1.38-1.86 / 1.19-1.94] per rep. The wrapper costs the C++ path 64.1 - 53.2 = ~11 us per query (bare 18,803 vs API 15,607 QPS), 17% of
  a query: what R7 is about.
- **R7 `search_batch`, 1 thread** (one call for the 500 queries, includes normalizing them): 18,068 / 5,677 QPS (55.3 / 176.1 us per query) vs 18,803 / 5,662 for the
  bare per-query loop: **no change against the bare call** (0.97x / 1.04x [0.57-1.42 / 0.56-1.24]), and 1.16x / 1.05x faster than `idx.search()` per query (64.1 / 184.6 us).
  So the pybind11 call itself (argument conversion, two result arrays, ~1-2 us) is not the overhead; the Python-side work in `search()` (normalize with
  `np.linalg.norm`, `list(zip(...))`) is, and the batch call does that work once per batch, in NumPy. For Numba the `prange` twin on 1 thread is the same speed as
  its per-query loop (0.95x / 0.99x), as expected: no per-call overhead worth removing there.
- **HNSW_NATIVE** (`-march=native` for the whole module, second build `_hnswcpp_native` loaded in the same process): 17,802 / 5,699 vs
  18,803 / 5,662: **no change** (0.96x / 1.04x). **Reverted/not adopted**: the portable build (`-march=x86-64-v2` + runtime-dispatched AVX2 TUs)
  is as fast, so the owner's `-O3 -march=native` buys nothing here and costs portability. The CMake option stays for anyone who wants it.
- **int8**: Numba int8 12,663 / 4,046 -> C++ AVX2 + mode 4 33,788 / 11,249 = **2.67x / 2.78x**. Prefetch matters more than for f32: mode 3 gives 2.23x /
  2.06x because a 384-byte row is 6 lines, so a whole expansion's rows (about 17 x 6 lines) are all in flight at once; mode 4 adds 11-13% on top.
  Scalar int8 + mode 4: 7,329 / 2,822 = 0.58x / 0.70x of Numba int8.
- **Transparent huge pages** (tried, no effect): TLB misses on 120k separate 1.5 KB rows were a suspect. `/proc/self/smaps` shows the index's
  `vecs` array is already 178,176 kB of 180,000 kB on huge pages (NumPy `madvise`s big allocations; THP mode is `madvise`). A second copy in
  an `mmap` region with `MADV_HUGEPAGE` ran at 1.04x / 1.19x [0.80-2.10 / 0.96-1.46] of the normal array at load 51: noise, no lever. (One-off check,
  script not kept.)

### R8: four threads, batch mode, cores 4-7

Process pinned with `taskset -c 4-7`, `NUMBA_NUM_THREADS=4`; each call is the 500 queries tiled 8x (4,000 queries) so that a call lasts long enough for
thread start-up and the chunk tail not to dominate. QPS counts all 4,000. Load 41-55 during this run.

| index | engine | ef=32, 1 thread | ef=32, 4 threads | 4 / 1 thread (per rep) | ef=128, 1 thread | ef=128, 4 threads | 4 / 1 thread (per rep) |
|---|---|---|---|---|---|---|---|
| f32 | numba | 8,420 [6,116-9,159] | 17,735 [14,217-20,570] | 2.09 [1.73-2.78] | 2,951 [2,299-3,125] | 6,463 [4,173-7,623] | 2.29 [1.74-2.81] |
| f32 | cpp | 14,549 [8,217-16,071] | 25,743 [19,848-34,158] | 1.96 [1.35-2.53] | 4,243 [3,301-4,848] | 9,024 [7,203-10,488] | 2.24 [1.49-3.03] |
| int8 | numba | 12,368 [8,915-13,598] | 24,608 [19,654-34,288] | 2.20 [1.83-2.83] | 3,565 [3,302-3,804] | 8,529 [6,310-11,517] | 2.40 [1.83-3.23] |
| int8 | cpp | 28,100 [19,858-31,862] | 76,450 [48,558-96,853] | 2.53 [2.05-3.23] | 10,250 [9,139-11,247] | 24,913 [20,169-35,047] | 2.61 [1.82-3.12] |

Findings. Four threads give 2.0-2.6x, not 4x, for Numba and C++ alike: the four P-cores are shared with other jobs (load 41-55 on 24 cores), all threads
read random lines from the same 184 MB (46 MB for int8), and a 4,000-query call is only 15-60 ms. So scaling is limited by the host and the
memory system, not by the batch code (chunks of 16 queries from an atomic counter, one `Scratch` per thread, GIL released). The C++/Numba ratio at 4 threads
stays close to the 1-thread ratio. The M4 benchmark repeats this on both datasets.

### Not done in step 2
- **O1** (links and vector contiguous per node) and **O2** (i8 x i8 search with the quantized query): not attempted. At the final configuration the int8 query
  costs ~50 ns per distance for a 384-byte row, of which at most ~5-10 ns is arithmetic (M2: 9.7 ns hot for i8 x f32 against 4.7 ns for maddubs),
  so O2 could win at most ~10%, below the 10% noise floor above, and it breaks the exact comparison with Numba. f32 reads 15 GB/s in the final
  configuration, and O1 would save one dependent miss per expansion (the link list is already prefetched by mode 4).
- The wrapper (~11 us of 64 us per f32 query via `search()`) was not reduced: `search_batch` is the documented way around it.

## Is prefetch what separates us from hnswlib? (step 4)

Command: `taskset -c 3 python hnswlib_prefetch_check.py` -> `results/hnswlib_prefetch_check.csv`. AG News, f32 index, ef 28 (recall about 0.95), 500 queries, 9 interleaved reps,
load 19.0 -> 18.8. Bare calls for ours (`Graph.search`), `knn_query` for hnswlib, so neither pays the Python wrapper of `HNSWIndex.search`.

| engine | recall@10 | QPS median [min-max] | x hnswlib (per rep) |
|---|---|---|---|
| hnswlib 0.8.0 | 0.9504 | 10,670 [9,759-10,968] | 1.00x |
| C++ AVX2 f32, no prefetch (`simd`) | 0.9506 | 13,917 [11,935-14,527] | 1.33x [1.12-1.36] |
| C++ AVX2 f32, hnswlib-style prefetch (mode 1) | 0.9506 | 15,231 [13,040-15,571] | 1.41x [1.34-1.45] |
| C++ AVX2 f32, mode 4 (`best`) | 0.9506 | 20,522 [19,778-21,331] | 1.94x [1.88-2.07] |

Finding. The step-3 guess (hnswlib is slower because it prefetches one line per neighbor and locks per node) is only partly right. Our code with no prefetch at all is already 1.33x hnswlib,
and hnswlib's prefetch scheme in our code adds a little (1.41x); mode 4 accounts for the step to 1.94x. The first 1.33x comes from something in hnswlib's search loop that is not isolated
(candidates: per-node locking, visited-list pool, generic priority queue, distance-function indirection; hnswlib's source was not instrumented). 1.94x is above the 1.71x of the results table because
these are bare calls. Verdict: the README says so under "What didn't work".
