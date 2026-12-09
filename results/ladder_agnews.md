Single-thread phase: core 3, load average 35-42 over the run, reps = 9, 500 queries per pass, git 1c942b9.

### f32 index, AG News 120k, per-query calls from Python (QPS = queries per second)

| variant | what | ef=32 QPS median [min-max] | x prev | ef=128 QPS median [min-max] | x prev | prev |
|---|---|---|---|---|---|---|
| f32:R0_numba | Numba _query from a Python loop | 10,555 [8,712-11,013] |  | 3,299 [2,630-3,464] |  |  |
| f32:R1_naive | C++ port: scalar, std::priority_queue per query, int64 tags | 4,719 [3,659-4,952] | 0.45 [0.41-0.49] | 1,629 [1,474-1,724] | 0.51 [0.43-0.61] | f32:R0_numba |
| f32:R2_heaps | + fixed reused heaps | 4,701 [3,131-4,987] | 1.00 [0.86-1.03] | 1,523 [1,255-1,711] | 0.93 [0.78-1.05] | f32:R1_naive |
| f32:R3_visited16 | + uint16 visited tags | 4,522 [3,159-5,170] | 1.01 [0.89-1.19] | 1,570 [1,089-1,733] | 1.03 [0.74-1.20] | f32:R2_heaps |
| f32:R4_simd | + AVX2 kernel | 12,404 [10,585-13,035] | 2.58 [2.42-3.35] | 3,843 [3,343-4,164] | 2.56 [2.14-3.51] | f32:R3_visited16 |
| f32:R5_prefetch1 | + prefetch mode 1 (AVX2 kernel) | 12,138 [9,569-13,461] | 1.04 [0.82-1.16] | 3,778 [2,187-4,133] | 0.99 [0.53-1.13] | f32:R4_simd |
| f32:R5_prefetch2 | + prefetch mode 2 (AVX2 kernel) | 13,516 [10,529-15,011] | 1.10 [0.90-1.30] | 4,389 [3,256-4,678] | 1.14 [0.79-1.40] | f32:R4_simd |
| f32:R5_prefetch3 | + prefetch mode 3 (AVX2 kernel) | 17,659 [9,250-19,141] | 1.46 [0.87-1.78] | 5,073 [4,199-5,599] | 1.34 [1.02-1.56] | f32:R4_simd |
| f32:R5_prefetch4 | + prefetch mode 4 (AVX2 kernel) | 18,701 [12,621-20,204] | 1.52 [0.99-1.88] | 5,971 [4,673-6,632] | 1.63 [1.14-1.80] | f32:R4_simd |
| f32:R5_prefetch5 | + prefetch mode 5 (AVX2 kernel) | 12,587 [11,243-14,423] | 1.01 [0.92-1.24] | 4,428 [3,889-4,662] | 1.10 [1.03-1.32] | f32:R4_simd |
| f32:R5_prefetch6 | + prefetch mode 6 (AVX2 kernel) | 12,491 [11,795-14,409] | 1.03 [0.97-1.24] | 4,656 [3,813-4,945] | 1.20 [0.99-1.41] | f32:R4_simd |
| f32:A_pf4_int64_tags | ablation: prefetch mode 4 with int64 visited tags again | 18,476 [13,342-19,786] | 0.99 [0.71-1.11] | 5,525 [4,153-6,464] | 0.93 [0.69-1.28] | f32:R5_prefetch4 |
| f32:R5_best_avx2 | AVX2 kernel, the prefetch mode chosen as 'best' | 18,803 [12,694-20,151] | 1.57 [1.02-1.81] | 5,662 [4,181-6,761] | 1.41 [1.20-1.89] | f32:R4_simd |
| f32:S_prefetch1 | scalar kernel + prefetch mode 1 | 5,062 [4,622-5,497] | 1.15 [0.96-1.51] | 1,678 [1,350-1,882] | 1.12 [0.78-1.54] | f32:R3_visited16 |
| f32:S_prefetch2 | scalar kernel + prefetch mode 2 | 6,836 [4,424-7,401] | 1.49 [0.92-2.16] | 2,362 [1,906-2,555] | 1.52 [1.29-2.21] | f32:R3_visited16 |
| f32:S_prefetch3 | scalar kernel + prefetch mode 3 | 7,919 [6,764-8,205] | 1.70 [1.50-2.41] | 2,727 [2,200-2,844] | 1.68 [1.27-2.54] | f32:R3_visited16 |
| f32:S_prefetch4 | scalar kernel + prefetch mode 4 | 8,131 [6,282-8,526] | 1.75 [1.48-2.35] | 2,752 [2,379-2,927] | 1.79 [1.56-2.51] | f32:R3_visited16 |
| f32:S_prefetch5 | scalar kernel + prefetch mode 5 | 5,022 [4,456-6,239] | 1.08 [0.97-1.53] | 1,691 [1,329-2,031] | 1.21 [0.94-1.52] | f32:R3_visited16 |
| f32:S_prefetch6 | scalar kernel + prefetch mode 6 | 5,285 [4,463-6,203] | 1.11 [1.00-1.46] | 1,853 [1,596-2,058] | 1.22 [0.99-1.76] | f32:R3_visited16 |
| f32:S_best_scalar | scalar kernel, 'best' prefetch mode | 7,922 [6,673-8,485] | 1.68 [1.48-2.50] | 2,870 [2,415-3,002] | 1.73 [1.54-2.76] | f32:R3_visited16 |
| f32:api_numba | idx.search() per query, backend=numba | 9,546 [8,382-10,640] |  | 3,173 [2,312-3,452] |  |  |
| f32:api_cpp | idx.search() per query, backend=cpp | 15,607 [13,755-17,803] | 1.67 [1.38-1.86] | 5,416 [3,004-6,449] | 1.81 [1.19-1.94] | f32:api_numba |
| f32:R7_batch_numba | Numba prange twin, 1 thread, one call | 9,815 [8,263-11,140] | 0.95 [0.86-1.06] | 3,325 [2,291-3,486] | 0.99 [0.67-1.16] | f32:R0_numba |
| f32:R7_batch_cpp | search_batch, 1 thread, one call | 18,068 [10,640-20,121] | 0.97 [0.57-1.42] | 5,677 [3,187-6,388] | 1.04 [0.56-1.24] | f32:R5_best_avx2 |
| f32:HNSW_NATIVE | same code built with -march=native | 17,802 [14,994-19,326] | 0.96 [0.78-1.51] | 5,699 [3,903-6,798] | 1.04 [0.69-1.22] | f32:R5_best_avx2 |

### int8 index

| variant | what | ef=32 QPS median [min-max] | x prev | ef=128 QPS median [min-max] | x prev | prev |
|---|---|---|---|---|---|---|
| int8:R0_numba | Numba _query from a Python loop | 12,663 [8,196-14,035] |  | 4,046 [3,596-4,601] |  |  |
| int8:R3_visited16 | scalar C++, fixed heaps, uint16 tags | 5,646 [4,413-5,776] | 0.45 [0.38-0.54] | 1,898 [1,485-2,023] | 0.46 [0.39-0.51] | int8:R0_numba |
| int8:R4_simd | + AVX2 kernel | 14,858 [11,955-16,184] | 2.61 [2.51-3.46] | 4,635 [4,316-5,438] | 2.47 [2.27-3.08] | int8:R3_visited16 |
| int8:R5_prefetch1 | + prefetch mode 1 (AVX2 kernel) | 17,784 [15,253-19,624] | 1.21 [1.14-1.40] | 4,917 [4,501-5,927] | 1.07 [0.95-1.20] | int8:R4_simd |
| int8:R5_prefetch2 | + prefetch mode 2 (AVX2 kernel) | 20,510 [19,372-21,524] | 1.38 [1.32-1.66] | 5,765 [5,087-6,513] | 1.25 [1.10-1.36] | int8:R4_simd |
| int8:R5_prefetch3 | + prefetch mode 3 (AVX2 kernel) | 32,018 [24,147-34,799] | 2.23 [1.64-2.57] | 9,611 [8,702-10,560] | 2.06 [1.80-2.29] | int8:R4_simd |
| int8:R5_prefetch4 | + prefetch mode 4 (AVX2 kernel) | 36,039 [24,485-38,801] | 2.49 [1.66-2.90] | 10,701 [9,135-12,361] | 2.29 [2.00-2.63] | int8:R4_simd |
| int8:R5_prefetch5 | + prefetch mode 5 (AVX2 kernel) | 30,402 [27,850-32,796] | 2.11 [1.86-2.36] | 8,743 [7,979-10,231] | 1.97 [1.50-2.14] | int8:R4_simd |
| int8:R5_prefetch6 | + prefetch mode 6 (AVX2 kernel) | 29,765 [24,427-33,311] | 1.99 [1.57-2.49] | 10,049 [9,029-11,279] | 2.31 [1.72-2.47] | int8:R4_simd |
| int8:A_pf4_int64_tags | ablation: prefetch mode 4 with int64 visited tags again | 31,968 [25,365-36,479] | 0.92 [0.65-1.40] | 10,145 [8,698-11,315] | 0.92 [0.85-1.05] | int8:R5_prefetch4 |
| int8:R5_best_avx2 | AVX2 kernel, the prefetch mode chosen as 'best' | 33,788 [18,357-38,098] | 2.33 [1.25-2.79] | 11,249 [8,068-12,124] | 2.40 [1.48-2.61] | int8:R4_simd |
| int8:S_prefetch1 | scalar kernel + prefetch mode 1 | 6,553 [4,685-6,749] | 1.15 [0.99-1.49] | 2,036 [1,500-2,400] | 1.12 [0.89-1.27] | int8:R3_visited16 |
| int8:S_prefetch2 | scalar kernel + prefetch mode 2 | 7,381 [6,065-7,912] | 1.34 [1.22-1.73] | 2,545 [1,968-2,678] | 1.33 [1.14-1.45] | int8:R3_visited16 |
| int8:S_prefetch3 | scalar kernel + prefetch mode 3 | 7,703 [5,997-7,933] | 1.36 [1.27-1.72] | 2,672 [1,668-2,900] | 1.40 [1.01-1.52] | int8:R3_visited16 |
| int8:S_prefetch4 | scalar kernel + prefetch mode 4 | 7,993 [6,967-8,207] | 1.42 [1.38-1.67] | 2,824 [1,903-3,053] | 1.48 [1.07-1.65] | int8:R3_visited16 |
| int8:S_prefetch5 | scalar kernel + prefetch mode 5 | 7,981 [6,971-8,104] | 1.42 [1.29-1.62] | 2,771 [1,851-2,955] | 1.49 [1.01-1.70] | int8:R3_visited16 |
| int8:S_prefetch6 | scalar kernel + prefetch mode 6 | 7,965 [7,287-8,355] | 1.45 [1.29-1.68] | 2,918 [2,204-3,054] | 1.56 [1.12-1.96] | int8:R3_visited16 |
| int8:S_best_scalar | scalar kernel, 'best' prefetch mode | 7,329 [6,140-8,291] | 1.38 [1.25-1.66] | 2,822 [2,423-3,051] | 1.48 [1.28-2.00] | int8:R3_visited16 |

### R8: batch mode on cores 4-7 (process pinned to 4 cores)

| variant | what | ef=32 QPS median [min-max] | x prev | ef=128 QPS median [min-max] | x prev | prev |
|---|---|---|---|---|---|---|
| f32:R8_batch_numba_t1 | search_batch, numba, 1 thread(s), cores 4-7 | 8,420 [6,116-9,159] |  | 2,951 [2,299-3,125] |  |  |
| f32:R8_batch_numba_t4 | search_batch, numba, 4 thread(s), cores 4-7 | 17,735 [14,217-20,570] | 2.09 [1.73-2.78] | 6,463 [4,173-7,623] | 2.29 [1.74-2.81] | f32:R8_batch_numba_t1 |
| f32:R8_batch_cpp_t1 | search_batch, cpp, 1 thread(s), cores 4-7 | 14,549 [8,217-16,071] |  | 4,243 [3,301-4,848] |  |  |
| f32:R8_batch_cpp_t4 | search_batch, cpp, 4 thread(s), cores 4-7 | 25,743 [19,848-34,158] | 1.96 [1.35-2.53] | 9,024 [7,203-10,488] | 2.24 [1.49-3.03] | f32:R8_batch_cpp_t1 |
| int8:R8_batch_numba_t1 | search_batch, numba, 1 thread(s), cores 4-7 | 12,368 [8,915-13,598] |  | 3,565 [3,302-3,804] |  |  |
| int8:R8_batch_numba_t4 | search_batch, numba, 4 thread(s), cores 4-7 | 24,608 [19,654-34,288] | 2.20 [1.83-2.83] | 8,529 [6,310-11,517] | 2.40 [1.83-3.23] | int8:R8_batch_numba_t1 |
| int8:R8_batch_cpp_t1 | search_batch, cpp, 1 thread(s), cores 4-7 | 28,100 [19,858-31,862] |  | 10,250 [9,139-11,247] |  |  |
| int8:R8_batch_cpp_t4 | search_batch, cpp, 4 thread(s), cores 4-7 | 76,450 [48,558-96,853] | 2.53 [2.05-3.23] | 24,913 [20,169-35,047] | 2.61 [1.82-3.12] | int8:R8_batch_cpp_t1 |
