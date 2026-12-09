"""M2: distance-kernel timings -> results/kernels.csv and results/kernels.md.

Run:  taskset -c 3 python kernel_benchmark.py        (build first: cmake --build build)

Rows come from three places, all per call, all on one core:
  * build/bench_kernels (Google Benchmark): our scalar / AVX2 / VNNI kernels and SimSIMD, hot + cold + cold_dep
  * NumPy: np.dot per Python call (what a pure-NumPy loop would pay), and X @ q amortized per row
  * Numba: the engine's own `_dot` (hnsw.py) inside one @njit loop, hot and cold, amortized per call
Times are CPU time of the pinned thread (wall time on a loaded host includes being descheduled);
median of REPS repetitions, with min-max. Load average is recorded at the start and end of each source.
"""
import csv
import json
import os
import subprocess
import time

import numpy as np
from numba import njit

from hnsw import JIT, _dot

DIMS = (100, 128, 384, 768)
REPS = 7
COLD_BYTES = 256 << 20
ROOT = os.path.dirname(os.path.abspath(__file__))


def sha():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def gbench_rows():
    load0 = os.getloadavg()[0]
    out = subprocess.run([os.path.join(ROOT, "build", "bench_kernels"), "--benchmark_format=json",
                          f"--benchmark_repetitions={REPS}", "--benchmark_report_aggregates_only=true"],
                         capture_output=True, text=True, check=True).stdout
    load1 = os.getloadavg()[0]
    agg = {}
    for b in json.loads(out)["benchmarks"]:
        agg.setdefault(b["run_name"], {})[b["aggregate_name"]] = b
    rows = []
    for name, a in agg.items():
        kernel, impl, mode, rest = name.split("/", 3)
        d = int(rest.split("/")[0])
        elem = 4 if kernel == "f32" else 1  # bytes per element of the stored row
        rows.append(dict(kernel=kernel, impl=impl, mode=mode, d=d, source="gbench",
                         ns_median=a["median"]["cpu_time"], ns_min=None, ns_max=None, reps=REPS,
                         gb_per_s=d * elem / a["median"]["cpu_time"], load_start=load0, load_end=load1))
    return rows


@njit(**JIT)
def nb_hot(rows, q, n):
    s = np.float32(0.0)
    m = rows.shape[0]
    for i in range(n):
        s += _dot(rows[i & (m - 1)], q)  # m is a power of two; 8 rows stay in L1
    return s


@njit(**JIT)
def nb_cold(big, q, d, n):
    s = np.float32(0.0)
    r = np.uint64(88172645463325252)
    rows = big.shape[0] // d
    for i in range(n):
        r ^= r << np.uint64(13)
        r ^= r >> np.uint64(7)
        r ^= r << np.uint64(17)
        row = ((r >> np.uint64(32)) * np.uint64(rows)) >> np.uint64(32)
        s += _dot(big[np.int64(row) * d: np.int64(row) * d + d], q)
    return s


def timed_reps(fn, per_call_n):
    out = []
    for _ in range(REPS):
        t = time.thread_time()
        fn()
        out.append((time.thread_time() - t) / per_call_n * 1e9)
    return out


def row(kernel, impl, mode, d, ns, elem, source, load0):
    return dict(kernel=kernel, impl=impl, mode=mode, d=d, source=source, ns_median=float(np.median(ns)),
                ns_min=float(min(ns)), ns_max=float(max(ns)), reps=len(ns),
                gb_per_s=d * elem / float(np.median(ns)), load_start=load0, load_end=os.getloadavg()[0])


def numpy_numba_rows():
    rng = np.random.default_rng(0)
    rows = []
    for d in DIMS:
        for kernel, dt, elem in (("f32", np.float32, 4), ("i8f32", np.int8, 1)):
            q = rng.standard_normal(d).astype(np.float32)
            hot = (rng.integers(-127, 128, (8, d)).astype(np.int8) if dt is np.int8
                   else rng.standard_normal((8, d)).astype(np.float32))
            n_rows = COLD_BYTES // (d * elem)
            big = (rng.integers(-127, 128, n_rows * d, dtype=np.int8) if dt is np.int8
                   else rng.standard_normal(n_rows * d, dtype=np.float32))
            # Numba: the engine's _dot, one @njit loop, amortized per call
            n = 200_000
            nb_hot(hot, q, 10)
            nb_cold(big, q, d, 10)
            l0 = os.getloadavg()[0]
            rows.append(row(kernel, "numba_dot", "hot", d, timed_reps(lambda: nb_hot(hot, q, n), n), elem, "numba", l0))
            nc = 100_000
            l0 = os.getloadavg()[0]
            rows.append(row(kernel, "numba_dot", "cold", d, timed_reps(lambda: nb_cold(big, q, d, nc), nc), elem, "numba", l0))
            if dt is np.float32:
                # NumPy: np.dot per Python call on two small arrays (call overhead dominates), then X @ q.
                a, b = hot[0].copy(), q
                m = 20_000
                l0 = os.getloadavg()[0]
                rows.append(row(kernel, "numpy_dot_call", "hot", d, timed_reps(lambda: [np.dot(a, b) for _ in range(m)], m), elem, "numpy", l0))
                X = rng.standard_normal((512, d)).astype(np.float32)  # 512 rows: ~0.2-1.5 MB, L2-resident
                reps_x = 2000
                l0 = os.getloadavg()[0]
                rows.append(row(kernel, "numpy_matvec_amortized", "hot", d, timed_reps(lambda: [X @ q for _ in range(reps_x)], reps_x * 512), elem, "numpy", l0))
                Xc = big.reshape(n_rows, d)
                l0 = os.getloadavg()[0]
                rows.append(row(kernel, "numpy_matvec_amortized", "cold_stream", d, timed_reps(lambda: Xc @ q, n_rows), elem, "numpy", l0))
            del big
    return rows


def write_md(rows, path):
    """README table: d = 128 / 384 / 768, hot and cold, ns per call."""
    by = {(r["kernel"], r["impl"], r["mode"], r["d"]): r for r in rows}
    impls = []
    for r in rows:
        k = (r["kernel"], r["impl"])
        if k not in impls:
            impls.append(k)
    lines = ["| kernel | implementation | " + " | ".join(f"d={d} {m}" for d in (128, 384, 768) for m in ("hot", "cold")) + " |",
             "|---|---|" + "---|" * 6]
    for kernel, impl in impls:
        cells = []
        for d in (128, 384, 768):
            for m in ("hot", "cold"):
                r = by.get((kernel, impl, m, d)) or by.get((kernel, impl, "cold_stream" if m == "cold" else m, d))
                cells.append(f"{r['ns_median']:.1f}" if r else "")
        lines.append(f"| {kernel} | {impl} | " + " | ".join(cells) + " |")
    open(path, "w").write("ns per call, CPU time of the pinned thread, median of %d reps. hot = L1-resident rows; "
                           "cold = random row of a 256 MB array (numpy: sequential X @ q over the same array, per row).\n\n" % REPS
                           + "\n".join(lines) + "\n")


def main():
    rows = gbench_rows() + numpy_numba_rows()
    for r in rows:
        r["git_sha"], r["timestamp"] = sha(), time.strftime("%Y-%m-%dT%H:%M:%S")
        r["affinity"] = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    rows.sort(key=lambda r: (r["kernel"], r["impl"], r["mode"], r["d"]))
    with open(os.path.join(ROOT, "results", "kernels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_md(rows, os.path.join(ROOT, "results", "kernels.md"))
    print(open(os.path.join(ROOT, "results", "kernels.md")).read())


if __name__ == "__main__":
    main()
