ns per call, CPU time of the pinned thread, median of 7 reps. hot = L1-resident rows; cold = random row of a 256 MB array (numpy: sequential X @ q over the same array, per row).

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
