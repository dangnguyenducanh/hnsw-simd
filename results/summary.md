# Summary (written by summarize.py; every number is computed from results/*.csv)

Protocol: one thread per-query = a Python loop of single calls through the public API (`idx.search`, hnswlib `knn_query`, FAISS `search`), single core, 500 AG News queries (GloVe: first 2,000 test queries), engine order rotated every rep. QPS@r is read at the smallest ef of the grid with recall@10 >= r. Ratios are medians of per-rep ratios with [min-max]; see summarize.py for how reps are paired.

## Results table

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

### agnews_query_t1: agnews, query mode, 1 thread(s), recall@10 >= 0.95

9 reps per cell, 500 queries per timed call, load average 20-23 (median 22), git f381904+dirty, peak RSS 1675 MB.

| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |
|---|---:|---:|---|---|---|---:|
| Numba f32 | 28 | 0.951 | 11,723 [10,510-12,086] | 1.00x [1.00-1.00] | 1.04x [0.97-1.12] | 33 |
| Numba int8 | 28 | 0.952 | 16,974 [15,439-18,073] | 1.45x [1.35-1.56] | 1.51x [1.40-1.62] | 17 |
| C++ scalar f32 | 28 | 0.951 | 8,726 [8,563-8,894] | 0.75x [0.72-0.83] | 0.78x [0.75-0.83] | 33 |
| C++ AVX2 f32 | 28 | 0.951 | 18,815 [18,081-19,647] | 1.67x [1.54-1.76] | 1.71x [1.60-1.76] | 33 |
| C++ scalar int8 | 28 | 0.952 | 9,085 [8,880-9,334] | 0.78x [0.76-0.85] | 0.81x [0.79-0.86] | 17 |
| C++ AVX2 int8 | 28 | 0.952 | 36,277 [30,844-38,532] | 3.18x [2.63-3.42] | 3.27x [2.95-3.42] | 17 |
| hnswlib 0.8.0 | 28 | 0.950 | 11,259 [10,472-11,523] | 0.96x [0.89-1.03] | 1.00x [1.00-1.00] | 29 |
| FAISS 1.16.1 HNSWFlat | 24 | 0.950 | 16,766 [13,642-17,760] | 1.41x [1.13-1.60] | 1.46x [1.19-1.70] | 24 |

Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):

| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |
|---|---|---:|---|---|
| C++ scalar f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 0.75x [0.72-0.83] |
| C++ AVX2 f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 1.67x [1.54-1.76] |
| C++ scalar int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 0.53x [0.51-0.58] |
| C++ AVX2 int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 2.17x [1.82-2.35] |

**Headline (agnews_query_t1).** Best C++ variant: C++ AVX2 int8 (ef 28, recall 0.952). X = 3.18x Numba f32 [2.63-3.42] per rep (ratio of medians 3.09x; Numba f32 at ef 28). Y = -227% vs hnswlib [-242 to -195] per rep (ratio of medians -222%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

**Headline (agnews_query_t1).** Same precision (f32) as hnswlib: C++ AVX2 f32 (ef 28, recall 0.951). X = 1.67x Numba f32 [1.54-1.76] per rep (ratio of medians 1.61x; Numba f32 at ef 28). Y = -71% vs hnswlib [-76 to -60] per rep (ratio of medians -67%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

### agnews_batch_t1: agnews, batch mode, 1 thread(s), recall@10 >= 0.95

9 reps per cell, 500 queries per timed call, load average 17-20 (median 18), git f381904+dirty, peak RSS 1676 MB.

| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |
|---|---:|---:|---|---|---|---:|
| Numba f32 | 28 | 0.951 | 10,742 [9,697-12,860] | 1.00x [1.00-1.00] | 1.11x [0.97-1.16] | 24 |
| Numba int8 | 28 | 0.952 | 16,700 [15,484-19,026] | 1.54x [1.32-1.73] | 1.68x [1.50-1.74] | 16 |
| C++ scalar f32 | 28 | 0.951 | 8,980 [8,203-9,236] | 0.78x [0.69-0.93] | 0.83x [0.78-0.91] | 24 |
| C++ AVX2 f32 | 28 | 0.951 | 20,644 [17,703-21,576] | 1.69x [1.61-2.16] | 1.90x [1.66-2.19] | 24 |
| C++ scalar int8 | 28 | 0.952 | 9,344 [8,279-9,767] | 0.84x [0.70-0.98] | 0.87x [0.80-0.98] | 16 |
| C++ AVX2 int8 | 28 | 0.952 | 43,193 [37,429-46,934] | 3.65x [3.48-4.66] | 4.16x [3.50-4.57] | 16 |
| hnswlib 0.8.0 | 28 | 0.950 | 10,642 [9,447-11,220] | 0.90x [0.86-1.03] | 1.00x [1.00-1.00] | 26 |
| FAISS 1.16.1 HNSWFlat | 24 | 0.950 | 18,497 [17,089-18,753] | 1.63x [1.44-1.85] | 1.71x [1.64-1.96] | 21 |

Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):

| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |
|---|---|---:|---|---|
| C++ scalar f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 0.78x [0.69-0.93] |
| C++ AVX2 f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 1.69x [1.61-2.16] |
| C++ scalar int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 0.54x [0.51-0.62] |
| C++ AVX2 int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 2.51x [2.24-2.92] |

**Headline (agnews_batch_t1).** Best C++ variant: C++ AVX2 int8 (ef 28, recall 0.952). X = 3.65x Numba f32 [3.48-4.66] per rep (ratio of medians 4.02x; Numba f32 at ef 28). Y = -316% vs hnswlib [-357 to -250] per rep (ratio of medians -306%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

**Headline (agnews_batch_t1).** Same precision (f32) as hnswlib: C++ AVX2 f32 (ef 28, recall 0.951). X = 1.69x Numba f32 [1.61-2.16] per rep (ratio of medians 1.92x; Numba f32 at ef 28). Y = -90% vs hnswlib [-119 to -66] per rep (ratio of medians -94%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

### agnews_batch_t4: agnews, batch mode, 4 thread(s), recall@10 >= 0.95

9 reps per cell, 4000 queries per timed call, load average 20-33 (median 22), git f381904+dirty, peak RSS 1678 MB.

| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |
|---|---:|---:|---|---|---|---:|
| Numba f32 | 28 | 0.951 | 40,010 [31,435-43,371] | 1.00x [1.00-1.00] | 1.17x [0.83-1.54] | 33 |
| Numba int8 | 28 | 0.952 | 57,732 [36,277-74,464] | 1.44x [1.04-1.72] | 1.87x [0.96-2.34] | 19 |
| C++ scalar f32 | 28 | 0.951 | 32,184 [25,030-35,055] | 0.81x [0.68-0.86] | 0.96x [0.66-1.22] | 33 |
| C++ AVX2 f32 | 28 | 0.951 | 55,155 [39,980-64,338] | 1.40x [1.00-1.69] | 1.74x [1.03-2.16] | 33 |
| C++ scalar int8 | 28 | 0.952 | 35,730 [27,920-38,215] | 0.91x [0.69-1.02] | 1.05x [0.76-1.43] | 19 |
| C++ AVX2 int8 | 28 | 0.952 | 148,293 [103,750-177,046] | 3.77x [2.55-4.98] | 4.32x [3.22-5.58] | 19 |
| hnswlib 0.8.0 | 28 | 0.950 | 33,235 [26,554-38,819] | 0.85x [0.65-1.20] | 1.00x [1.00-1.00] | 29 |
| FAISS 1.16.1 HNSWFlat | 24 | 0.950 | 63,120 [38,938-67,610] | 1.62x [0.95-2.10] | 1.75x [1.44-2.36] | 24 |

Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):

| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |
|---|---|---:|---|---|
| C++ scalar f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 0.81x [0.68-0.86] |
| C++ AVX2 f32 | Numba f32 | 28 | 0.9506 / 0.9506 | 1.40x [1.00-1.69] |
| C++ scalar int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 0.60x [0.45-0.88] |
| C++ AVX2 int8 | Numba int8 | 28 | 0.9522 / 0.9522 | 2.58x [1.79-4.32] |

**Headline (agnews_batch_t4).** Best C++ variant: C++ AVX2 int8 (ef 28, recall 0.952). X = 3.77x Numba f32 [2.55-4.98] per rep (ratio of medians 3.71x; Numba f32 at ef 28). Y = -332% vs hnswlib [-458 to -222] per rep (ratio of medians -346%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

**Headline (agnews_batch_t4).** Same precision (f32) as hnswlib: C++ AVX2 f32 (ef 28, recall 0.951). X = 1.40x Numba f32 [1.00-1.69] per rep (ratio of medians 1.38x; Numba f32 at ef 28). Y = -74% vs hnswlib [-116 to -3] per rep (ratio of medians -66%; hnswlib at ef 28; positive = C++ slower, negative = C++ faster).

### glove_query_t1: glove, query mode, 1 thread(s), recall@10 >= 0.9

5 reps per cell, 2000 queries per timed call, load average 15-33 (median 21), git f381904+dirty, peak RSS 2913 MB.

| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |
|---|---:|---:|---|---|---|---:|
| Numba f32 | 448 | 0.902 | 1,227 [1,082-1,297] | 1.00x [1.00-1.00] | 0.86x [0.77-0.90] | 483 |
| Numba int8 | 576 | 0.907 | 989 [945-1,023] | 0.83x [0.75-0.93] | 0.70x [0.68-0.72] | 339 |
| C++ scalar f32 | 448 | 0.902 | 1,799 [1,688-1,845] | 1.42x [1.38-1.70] | 1.26x [1.18-1.30] | 483 |
| C++ AVX2 f32 | 448 | 0.902 | 2,583 [2,346-2,612] | 2.07x [1.97-2.41] | 1.81x [1.73-1.85] | 483 |
| C++ scalar int8 | 576 | 0.907 | 710 [644-752] | 0.61x [0.50-0.67] | 0.52x [0.45-0.53] | 339 |
| C++ AVX2 int8 | 576 | 0.907 | 1,834 [1,772-2,089] | 1.44x [1.39-1.93] | 1.29x [1.24-1.51] | 339 |
| hnswlib 0.8.0 | 448 | 0.901 | 1,424 [1,352-1,439] | 1.17x [1.11-1.30] | 1.00x [1.00-1.00] | 365 |
| FAISS 1.16.1 HNSWFlat | 512 | 0.904 | 1,159 [1,122-1,184] | 0.96x [0.87-1.07] | 0.82x [0.79-0.88] | 279 |

Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):

| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |
|---|---|---:|---|---|
| C++ scalar f32 | Numba f32 | 448 | 0.9024 / 0.9024 | 1.42x [1.38-1.70] |
| C++ AVX2 f32 | Numba f32 | 448 | 0.9024 / 0.9024 | 2.07x [1.97-2.41] |
| C++ scalar int8 | Numba int8 | 576 | 0.9069 / 0.9069 | 0.72x [0.65-0.75] |
| C++ AVX2 int8 | Numba int8 | 576 | 0.9069 / 0.9069 | 1.85x [1.73-2.17] |

**Headline (glove_query_t1).** Best C++ variant: C++ AVX2 f32 (ef 448, recall 0.902). X = 2.07x Numba f32 [1.97-2.41] per rep (ratio of medians 2.10x; Numba f32 at ef 448). Y = -81% vs hnswlib [-85 to -73] per rep (ratio of medians -81%; hnswlib at ef 448; positive = C++ slower, negative = C++ faster).

### glove_batch_t4: glove, batch mode, 4 thread(s), recall@10 >= 0.9

5 reps per cell, 4000 queries per timed call, load average 16-25 (median 19), git f381904+dirty, peak RSS 2912 MB.

| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |
|---|---:|---:|---|---|---|---:|
| Numba f32 | 448 | 0.902 | 4,402 [4,092-4,632] | 1.00x [1.00-1.00] | 0.89x [0.80-1.13] | 357 |
| Numba int8 | 576 | 0.907 | 4,163 [4,096-4,229] | 0.94x [0.90-1.01] | 0.83x [0.81-1.06] | 324 |
| C++ scalar f32 | 448 | 0.902 | 6,451 [6,376-6,715] | 1.53x [1.39-1.57] | 1.36x [1.26-1.60] | 357 |
| C++ AVX2 f32 | 448 | 0.902 | 8,599 [8,288-8,799] | 1.92x [1.88-2.08] | 1.71x [1.67-2.15] | 357 |
| C++ scalar int8 | 576 | 0.907 | 3,396 [2,750-3,594] | 0.76x [0.67-0.83] | 0.68x [0.54-0.86] | 324 |
| C++ AVX2 int8 | 576 | 0.907 | 7,138 [5,576-7,655] | 1.59x [1.29-1.74] | 1.40x [1.15-1.92] | 324 |
| hnswlib 0.8.0 | 448 | 0.901 | 4,934 [3,994-5,112] | 1.12x [0.89-1.25] | 1.00x [1.00-1.00] | 341 |
| FAISS 1.16.1 HNSWFlat | 512 | 0.904 | 4,495 [3,932-4,604] | 1.04x [0.85-1.08] | 0.93x [0.77-1.15] | 234 |

Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):

| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |
|---|---|---:|---|---|
| C++ scalar f32 | Numba f32 | 448 | 0.9024 / 0.9024 | 1.53x [1.39-1.57] |
| C++ AVX2 f32 | Numba f32 | 448 | 0.9024 / 0.9024 | 1.92x [1.88-2.08] |
| C++ scalar int8 | Numba int8 | 576 | 0.9069 / 0.9069 | 0.82x [0.66-0.86] |
| C++ AVX2 int8 | Numba int8 | 576 | 0.9069 / 0.9069 | 1.73x [1.34-1.81] |

**Headline (glove_batch_t4).** Best C++ variant: C++ AVX2 f32 (ef 448, recall 0.902). X = 1.92x Numba f32 [1.88-2.08] per rep (ratio of medians 1.95x; Numba f32 at ef 448). Y = -71% vs hnswlib [-115 to -67] per rep (ratio of medians -74%; hnswlib at ef 448; positive = C++ slower, negative = C++ faster).

## Reference reproduction and twin checks

AG News recall@10 at ef 16/32/64/128, this run vs the SPEC reference table (tolerance +-0.01):

| engine | this run | reference | max abs diff |
|---|---|---|---:|
| Numba f32 | 0.913 / 0.959 / 0.982 / 0.994 | 0.913 / 0.959 / 0.982 / 0.994 | 0.0004 |
| hnswlib 0.8.0 | 0.914 / 0.957 / 0.982 / 0.995 | 0.914 / 0.957 / 0.982 / 0.995 | 0.0004 |
| FAISS 1.16.1 HNSWFlat | 0.922 / 0.962 / 0.983 / 0.991 | 0.922 / 0.962 / 0.983 / 0.991 | 0.0004 |
| Numba int8 | 0.911 / 0.959 / 0.976 / 0.989 | 0.911 / 0.959 / 0.976 / 0.989 | 0.0004 |

Baseline speed against the old repo's README (us per query, 1 thread; this run vs reference at load ~8). A ratio near 1.0 means the three baselines are not artificially slow here, so the C++ gains are not a product of slow baselines:

| engine | this run (load 20-23) | reference | this / reference |
|---|---|---|---|
| Numba f32 | 59 / 96 / 155 / 263 | 59 / 87 / 143 / 255 | 1.00 / 1.10 / 1.08 / 1.03 |
| hnswlib 0.8.0 | 62 / 102 / 167 / 297 | 63 / 96 / 163 / 282 | 0.98 / 1.06 / 1.03 / 1.05 |
| FAISS 1.16.1 HNSWFlat | 43 / 73 / 120 / 225 | 44 / 68 / 118 / 212 | 0.99 / 1.07 / 1.02 / 1.06 |

GloVe-100 Numba f32 recall@10 (reference 0.814 at ef 128, 0.910 at ef 512; tolerance +-0.01):

| ef | this run | reference | diff |
|---:|---:|---:|---:|
| 128 | 0.811 | 0.814 | -0.0032 |
| 512 | 0.909 | 0.910 | -0.0009 |

Every C++ variant against its Numba twin, all ef of each file (acceptance: |diff| <= 0.002):

| file | cells compared | max abs recall diff | mean abs diff |
|---|---:|---:|---:|
| agnews_query_t1 | 72 | 0.0000 | 0.00000 |
| agnews_batch_t1 | 72 | 0.0000 | 0.00000 |
| agnews_batch_t4 | 72 | 0.0000 | 0.00000 |
| glove_query_t1 | 56 | 0.0000 | 0.00000 |
| glove_batch_t4 | 56 | 0.0000 | 0.00000 |

Notes: `build s` is one core for every engine; the six of ours share two Numba builds (f32, int8). `peak RSS` is the process's maximum resident set (resource.getrusage), the `/usr/bin/time -v` output is in logs/.
