"""Does hnswlib's prefetch style explain the gap to our C++ search? One interleaved run, AG News, ef 28, 1 thread.

  taskset -c 3 python hnswlib_prefetch_check.py   -> results/hnswlib_prefetch_check.csv

Same C++ AVX2 f32 search, same graph, three prefetch rungs (PERF_LOG R5): `simd` = none, `prefetch1` = hnswlib's
scheme (next neighbor's first cache line + its visited tag), `best` = ours (mode 4). hnswlib itself is timed in the
same loop. If hnswlib-style prefetch lands near hnswlib and `best` far above it, the prefetch scheme is the lever.
This does not read hnswlib's source; it only tests the hypothesis with our own code. Bare per-query calls for ours
(`Graph.search`), `knn_query` for hnswlib, so neither pays the Python wrapper of `HNSWIndex.search`.
"""
import csv
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

import hnswlib
import numpy as np

from ann_benchmark import M, EFC, K, git_sha
from perf_ladder import build, run_interleaved
from profile_search import exact_topk, load_agnews

EF, REPS = 28, 9


def main():
    docs, queries = load_agnews()
    truth = exact_topk(docs, queries, K)
    idx, build_s = build(docs, int8=False)
    graph = idx._cpp_graph()
    Qn = np.stack([idx._query(q) for q in queries])  # normalized float32 queries, as Graph.search expects
    h = hnswlib.Index(space="ip", dim=docs.shape[1])
    h.init_index(max_elements=len(docs), M=M, ef_construction=EFC, random_seed=0)
    h.set_num_threads(1)
    h.add_items(docs)
    h.set_ef(EF)

    def cpp(rung):
        def f():
            for q in Qn:
                graph.search(q, K, EF, rung)
        return f

    def lib():
        for q in Qn:
            h.knn_query(q, K)

    variants = [("hnswlib", lib), ("cpp avx2, no prefetch", cpp("avx2:simd")),
                ("cpp avx2, hnswlib-style prefetch (mode 1)", cpp("avx2:prefetch1")), ("cpp avx2, best (mode 4)", cpp("avx2:best"))]
    times, l0, l1 = run_interleaved(variants, REPS)
    rec = {"hnswlib": sum(len(set(h.knn_query(q, K)[0][0]) & set(t)) for q, t in zip(Qn, truth)) / (K * len(truth))}
    for n, rung in (("cpp avx2, no prefetch", "avx2:simd"), ("cpp avx2, hnswlib-style prefetch (mode 1)", "avx2:prefetch1"),
                    ("cpp avx2, best (mode 4)", "avx2:best")):
        rec[n] = sum(len(set(graph.search(q, K, EF, rung)[0]) & set(t)) for q, t in zip(Qn, truth)) / (K * len(truth))
    out = []
    for n, t in times.items():
        qps = len(Qn) / t
        ratio = qps / (len(Qn) / times["hnswlib"])  # per rep
        out.append(dict(variant=n, ef=EF, recall_at_10=rec[n], qps_median=np.median(qps), qps_min=qps.min(), qps_max=qps.max(),
                        x_hnswlib_median=np.median(ratio), x_hnswlib_min=ratio.min(), x_hnswlib_max=ratio.max(), reps=REPS,
                        n_queries=len(Qn), load_start=l0, load_end=l1, git_sha=git_sha()))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "hnswlib_prefetch_check.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['variant']:46s} recall {r['recall_at_10']:.4f}  {r['qps_median']:8.0f} QPS [{r['qps_min']:.0f}-{r['qps_max']:.0f}]"
              f"  x hnswlib {r['x_hnswlib_median']:.2f} [{r['x_hnswlib_min']:.2f}-{r['x_hnswlib_max']:.2f}]")
    print(f"load {l0:.1f} -> {l1:.1f}, build {build_s:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
