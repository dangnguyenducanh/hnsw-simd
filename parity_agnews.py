"""M3 parity on real data: does every C++ rung return what Numba returns, on AG News 120k?

Run:  NUMBA_NUM_THREADS=4 taskset -c 8-11 python parity_agnews.py   ->  results/parity_agnews.csv

One f32 and one int8 index are built once (the graph does not depend on the thread count). For each ef the
Numba answers are computed, then every C++ rung is run on the same queries: fraction of queries whose ordered
top-10 ids are identical, recall@10 of both, and the largest score difference where the ids agree. Summation
order differs between Numba's vectorized loop, the scalar loop and the AVX2 kernel, so a few queries with
near-tied scores may reorder: SPEC asks for >= 99% identical and recall within 0.002.
"""
import csv
import os
import sys
import time

import numpy as np

import _hnswcpp
from hnsw import HNSWIndex
from profile_search import K, exact_topk, load_agnews, recall

EFS = (16, 32, 64, 128)
RUNGS = [("scalar", r) for r in ("naive", "heaps", "visited16", "prefetch1", "prefetch2", "prefetch3", "prefetch4", "prefetch5", "prefetch6", "best")] \
      + [("avx2", r) for r in ("simd", "prefetch4_vis64", "prefetch1", "prefetch2", "prefetch3", "prefetch4", "prefetch5", "prefetch6", "best")]


def main():
    quick = "--quick" in sys.argv
    docs, queries = load_agnews(10000 if quick else None)
    truth = exact_topk(docs, queries)
    rows = []
    for label in ("f32", "int8"):
        t0 = time.perf_counter()
        idx = HNSWIndex(docs.shape[1], M=16, ef_construction=100, seed=0, int8=(label == "int8"), backend="numba")
        idx.add(docs)
        print(f"built {label}: {time.perf_counter() - t0:.1f}s", flush=True)
        Qn = np.stack([idx._query(q) for q in queries])
        for ef in EFS:
            idx.backend = "numba"
            want = [idx.search(q, K, ef) for q in queries]
            want_ids = np.array([[i for i, _ in w] for w in want])
            want_sc = np.array([[s for _, s in w] for w in want])
            rec_numba = recall(want_ids, truth)
            g = idx._cpp_graph()
            for kernel, rung in RUNGS:
                _hnswcpp.set_kernel(kernel)  # "best" follows it; the other rungs carry their own namespace
                ids, sc = g.search_batch(Qn, K, ef, 1, f"{kernel}:{rung}")
                same = (ids == want_ids).all(axis=1)
                rec = recall(ids, truth)
                dsc = np.abs(sc - want_sc)[same].max() if same.any() else float("nan")
                rows.append(dict(dataset="agnews_minilm", n_docs=len(docs), index=label, kernel=kernel, rung=rung, ef=ef,
                                 n_queries=len(queries), same_top10=int(same.sum()), same_top10_frac=same.mean(),
                                 recall_numba=rec_numba, recall_cpp=rec, recall_diff=rec - rec_numba,
                                 max_abs_score_diff_where_same=float(dsc)))
                print(f"{label} ef={ef:3d} {kernel:6s} {rung:10s} same={same.mean():.3f} recall {rec_numba:.4f} vs {rec:.4f}", flush=True)
        _hnswcpp.set_kernel("auto")
    out = "results/parity_agnews_quick.csv" if quick else "results/parity_agnews.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = min(r["same_top10_frac"] for r in rows)
    worst_rec = max(abs(r["recall_diff"]) for r in rows)
    print(f"wrote {out}: min same_top10 {worst:.3f}, max |recall diff| {worst_rec:.4f}")
    assert worst >= 0.99 and worst_rec <= 0.002, "parity acceptance (>= 99% identical, recall within 0.002) failed"


if __name__ == "__main__":
    main()
