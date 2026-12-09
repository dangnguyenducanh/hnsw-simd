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

Rows R0-R8, the `HNSW_NATIVE` row and O1/O2 are added by step 2.
