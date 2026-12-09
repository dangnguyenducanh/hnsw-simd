"""M4: recall@10 vs QPS for all eight variants on AG News 120k or GloVe-100 (SPEC 5, M4).

  taskset -c 3   python ann_benchmark.py --dataset agnews --mode query --threads 1   -> results/agnews_query_t1.csv
  taskset -c 3   python ann_benchmark.py --dataset agnews --mode batch --threads 1   -> results/agnews_batch_t1.csv
  taskset -c 4-7 python ann_benchmark.py --dataset agnews --mode batch --threads 4   -> results/agnews_batch_t4.csv
  taskset -c 3   python ann_benchmark.py --dataset glove  --mode query --threads 1   -> results/glove_query_t1.csv
  taskset -c 4-7 python ann_benchmark.py --dataset glove  --mode batch --threads 4   -> results/glove_batch_t4.csv
  python ann_benchmark.py --dataset agnews --quick                                   (smoke test, writes to logs/)
(write `--threads 4`, with a space: the thread count is read from argv before numpy is imported)

Variants (SPEC 3.4): Numba f32, Numba int8, C++ scalar f32, C++ AVX2 f32, C++ scalar int8, C++ AVX2 int8
(C++ = the `best` rung, they differ only in kernel), hnswlib, FAISS HNSWFlat. Same vectors, M=16,
ef_construction=100, seed 0. The six of ours share ONE graph per index type (a Numba build; the C++ path reads
the same arrays), so a C++ variant reports its Numba twin's build time. Builds are single-threaded for everyone.

Why it is built this way: the host is shared (load 25-60), so two engines timed minutes apart differ by more than
the effect being measured. For every ef the eight variants run interleaved: one untimed warm-up pass (also gives the
recall), then `reps` timed passes, the order rotated each rep. The CSV keeps every rep's QPS (`qps_reps`) so
summarize.py can take ratios inside a rep, not between medians.

mode=query: a Python loop of single calls, `idx.search(q, 10, ef)` (the unchanged API) / `knn_query(q, 10)` /
            `index.search(q[None], 10)`. One thread.
mode=batch: one call for all queries: `idx.search_batch(Q, 10, ef, threads)` / `knn_query(Q, 10, num_threads)` /
            `index.search(Q, 10)` with `omp_set_num_threads`. With threads > 1 the query set is tiled so a call
            lasts >= 4,000 queries (a 500-query call is ~15 ms at 4 threads: thread start and the last chunk
            would dominate); QPS counts every query of the call, recall is read from the first copy.
"""
import os
import sys


def _argv(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


_T = int(_argv("--threads", "1"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(_T)  # BLAS in normalize() and exact ground truth must not use more than the run's threads
os.environ["NUMBA_NUM_THREADS"] = str(_T)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import resource
import subprocess
import time

import faiss
import h5py
import hnswlib
import numba
import numpy as np

from hnsw import HNSWIndex
from profile_search import exact_topk
from search import normalize

try:
    import _hnswcpp
except ImportError:  # the C++ variants are skipped, the CSV says so by missing rows
    _hnswcpp = None

K, M, EFC = 10, 16, 100
GRID = {
    "agnews": [10, 12, 16, 20, 22, 24, 26, 28, 30, 32, 36, 40, 48, 64, 96, 128, 192, 256],
    "glove": [16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 1024],
}
REPS = {"agnews": 9, "glove": 5}
N_GLOVE_QUERIES = 2000  # SPEC 2: the first 2,000 of 10,000 test queries (timing budget)
COLUMNS = ["dataset", "variant", "mode", "threads", "M", "ef_construction", "ef", "recall_at_10", "qps_median", "qps_min",
           "qps_max", "reps", "n_queries", "build_s", "peak_rss_mb", "load_start", "load_end", "git_sha", "timestamp",
           "qps_reps"]  # qps_reps: every rep's QPS, ';'-separated, in rep order (not in SPEC: needed for per-rep ratios)
VARIANTS = ["numba_f32", "numba_int8", "cpp_scalar_f32", "cpp_avx2_f32", "cpp_scalar_int8", "cpp_avx2_int8", "hnswlib", "faiss"]


def git_sha():
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!results", ":!logs"], capture_output=True, text=True).stdout.strip()
    return sha + ("+dirty" if dirty else "")


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kB


# --- data ---------------------------------------------------------------------------------------------------------
def load_data(name, n_docs, n_queries):
    """-> (docs normalized float32, queries normalized float32, truth int [nq, K])."""
    here = os.path.dirname(os.path.abspath(__file__))
    if name == "agnews":
        z = np.load(os.path.join(here, "data", "agnews_minilm.npz"))
        docs, queries = normalize(z["docs"][:n_docs] if n_docs else z["docs"]), normalize(z["queries"][:n_queries])
        return docs, queries, exact_topk(docs, queries, K)  # float64 matmul, as the old repo's recall_benchmark
    with h5py.File(os.path.join(here, "data", "glove-100-angular.hdf5")) as f:
        train = f["train"][: n_docs or None]  # float32 [n, 100], norms 4-8
        queries = normalize(f["test"][:n_queries])
        truth = f["neighbors"][:n_queries, :K]
    for i in range(0, len(train), 100_000):  # normalize in place: a second 473 MB copy would break the 3 GB RSS cap
        c = train[i:i + 100_000]
        c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    if n_docs:  # the file's neighbors index the full train set; with a prefix the truth has to be recomputed
        truth = exact_topk(train, queries, K)
    return train, queries, truth


# --- engines ------------------------------------------------------------------------------------------------------
def build_ours(docs, int8):
    numba.set_num_threads(1)  # graph is the same for any count, but build_s is reported as one core
    t0 = time.perf_counter()
    idx = HNSWIndex(docs.shape[1], M=M, ef_construction=EFC, seed=0, int8=int8, backend="numba")
    idx.add(docs)
    return idx, time.perf_counter() - t0


def build_hnswlib(vecs):
    t0 = time.perf_counter()
    h = hnswlib.Index(space="ip", dim=vecs.shape[1])
    h.init_index(max_elements=len(vecs), M=M, ef_construction=EFC, random_seed=0)
    h.set_num_threads(1)
    h.add_items(vecs)
    return h, time.perf_counter() - t0


def build_faiss(vecs):
    faiss.omp_set_num_threads(1)
    t0 = time.perf_counter()
    f = faiss.IndexHNSWFlat(vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)  # layer 0 gets 2M, as in ours
    f.hnsw.efConstruction = EFC
    f.add(vecs)
    return f, time.perf_counter() - t0


def make_runner(variant, engine, mode, threads, ef):
    """-> fn(Q) running every query of Q once and returning the raw outputs (converted to ids outside the timer)."""
    fam = variant.split("_")[0]
    if fam in ("numba", "cpp"):
        kernel = variant.split("_")[1] if fam == "cpp" else None

        def prep():  # cheap, and the kernel is process-global, so set it right before every pass
            engine.backend = fam
            if kernel:
                _hnswcpp.set_kernel(kernel)
        if mode == "query":
            def run(Q):
                prep()
                s = engine.search
                return [s(q, K, ef) for q in Q]
        else:
            def run(Q):
                prep()
                return engine.search_batch(Q, K, ef, threads)
        return run
    if fam == "hnswlib":
        engine.set_ef(max(ef, K))  # hnswlib requires ef >= k
        if mode == "query":
            return lambda Q: [engine.knn_query(q, K) for q in Q]
        return lambda Q: engine.knn_query(Q, K, num_threads=threads)
    engine.hnsw.efSearch = ef
    if mode == "query":
        return lambda Q: [engine.search(q[None], K) for q in Q]

    def run(Q):
        faiss.omp_set_num_threads(threads)
        return engine.search(Q, K)
    return run


def to_ids(variant, out, mode, nq):
    """Raw output of a runner -> int array [nq, K] (first nq rows)."""
    fam = variant.split("_")[0]
    if mode == "query":
        if fam in ("numba", "cpp"):
            return np.array([[i for i, _ in r] for r in out[:nq]])
        if fam == "hnswlib":
            return np.array([r[0][0] for r in out[:nq]])
        return np.array([r[1][0] for r in out[:nq]])
    if fam in ("numba", "cpp"):
        return out[0][:nq]
    return out[0][:nq] if fam == "hnswlib" else out[1][:nq]


def recall(ids, truth):
    return sum(len(set(a) & set(b)) for a, b in zip(ids.tolist(), truth.tolist())) / (K * len(truth))


# --- main ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("agnews", "glove"), required=True)
    ap.add_argument("--mode", choices=("query", "batch"), default="query")
    ap.add_argument("--threads", type=int, choices=(1, 4), default=1)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--efs", help="comma list, default: the SPEC grid")
    ap.add_argument("--engines", help="comma list of variants (default all); split-process fallback for the RSS cap")
    ap.add_argument("--quick", action="store_true", help="smoke test: ef 16/32/64, 2 reps, first 10k docs, writes to logs/")
    ap.add_argument("--wait-for", help="after the builds, wait until this file exists before timing anything (lets a 4-thread run build "
                    "while a 1-thread run is being timed, without the two timings disturbing each other)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "query" and a.threads != 1:
        ap.error("per-query mode is single-threaded")
    assert _T == a.threads, "write --threads N with a space (the thread count is read from argv before imports)"

    names = a.engines.split(",") if a.engines else list(VARIANTS)
    if _hnswcpp is None:
        names = [n for n in names if not n.startswith("cpp_")]
    efs = [int(x) for x in a.efs.split(",")] if a.efs else ([16, 32, 64] if a.quick else GRID[a.dataset])
    reps = a.reps or (2 if a.quick else REPS[a.dataset])
    n_docs = 10_000 if a.quick else 0
    n_q = 500 if a.dataset == "agnews" else N_GLOVE_QUERIES
    if a.quick:
        n_q = min(n_q, 200)
    out = a.out or os.path.join("logs" if a.quick else "results", f"{'quick_' if a.quick else ''}{a.dataset}_{a.mode}_t{a.threads}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)  # logs/ is gitignored: a fresh clone does not have it
    sha = git_sha()
    print(f"cores {sorted(os.sched_getaffinity(0))}  threads {a.threads}  load {os.getloadavg()}  git {sha}", flush=True)

    docs, Q, truth = load_data(a.dataset, n_docs, n_q)
    print(f"{a.dataset}: {len(docs):,} docs x {docs.shape[1]}, {len(Q)} queries", flush=True)

    # Build order keeps peak RSS low: ours first (they copy the data), then free the raw array, then hnswlib and FAISS
    # take our normalized float rows. The six of ours are views of two indexes, so they share a build time.
    idx, engine, build_s = {}, {}, {}
    for kind, int8 in (("f32", False), ("int8", True)):
        users = [n for n in names if n.endswith(kind)]
        if users or (kind == "f32" and ("hnswlib" in names or "faiss" in names)):
            idx[kind], t = build_ours(docs, int8)
            print(f"build ours {kind} {t:.1f} s  rss {peak_rss_mb():.0f} MB", flush=True)
            for n in users:
                engine[n], build_s[n] = idx[kind], t
    del docs
    for n, builder in (("hnswlib", build_hnswlib), ("faiss", build_faiss)):
        if n in names:
            vecs = idx["f32"].vecs[: len(idx["f32"])]
            engine[n], build_s[n] = builder(vecs)
            print(f"build {n} {build_s[n]:.1f} s  rss {peak_rss_mb():.0f} MB", flush=True)
    if "hnswlib" in names:
        engine["hnswlib"].set_num_threads(a.threads)
    numba.set_num_threads(a.threads)

    tile = -(-4000 // len(Q)) if (a.mode == "batch" and a.threads > 1) else 1
    Qt = np.ascontiguousarray(np.tile(Q, (tile, 1)))
    nq_call = len(Qt)
    for n in names:  # compile / load the code paths once, so JIT time never lands in a timed pass
        make_runner(n, engine[n], a.mode, a.threads, efs[0])(Qt[:8])

    while a.wait_for and not os.path.exists(a.wait_for):
        time.sleep(10)
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, COLUMNS)
    if new:
        w.writeheader()
    for ef in efs:
        runners = {n: make_runner(n, engine[n], a.mode, a.threads, ef) for n in names}
        rec = {n: recall(to_ids(n, runners[n](Qt), a.mode, len(Q)), truth) for n in names}  # untimed warm-up pass
        times = {n: [] for n in names}
        load0 = os.getloadavg()[0]
        for r in range(reps):
            k = r % len(names)
            for n in names[k:] + names[:k]:  # rotate who goes first
                t = time.perf_counter()
                runners[n](Qt)
                times[n].append(time.perf_counter() - t)
        load1 = os.getloadavg()[0]
        for n in names:
            qps = nq_call / np.array(times[n])
            w.writerow(dict(dataset=a.dataset, variant=n, mode=a.mode, threads=a.threads, M=M, ef_construction=EFC, ef=ef,
                            recall_at_10=round(rec[n], 5), qps_median=round(float(np.median(qps)), 1),
                            qps_min=round(float(qps.min()), 1), qps_max=round(float(qps.max()), 1), reps=reps,
                            n_queries=nq_call, build_s=round(build_s[n], 2), peak_rss_mb=round(peak_rss_mb()),
                            load_start=round(load0, 1), load_end=round(load1, 1), git_sha=sha,
                            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), qps_reps=";".join(f"{x:.1f}" for x in qps)))
        f.flush()
        print(f"ef={ef:<5} load {load0:.0f}->{load1:.0f}  " + "  ".join(
            f"{n}:{rec[n]:.3f}/{np.median(nq_call / np.array(times[n])):.0f}" for n in names), flush=True)
    f.close()
    print(f"done: {out}  peak rss {peak_rss_mb():.0f} MB", flush=True)


if __name__ == "__main__":
    main()
