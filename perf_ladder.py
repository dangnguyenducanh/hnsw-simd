"""M3 optimization ladder: every rung timed interleaved in ONE process (SPEC 5, M3).

Run:  NUMBA_NUM_THREADS=1 taskset -c 3   python perf_ladder.py --phase single   -> results/ladder_agnews.csv
      NUMBA_NUM_THREADS=4 taskset -c 4-7 python perf_ladder.py --phase t4       -> rows appended to the same CSV
      (optional) --native-dir DIR --native-name _hnswcpp_native: also time a -march=native build of the module.

Why interleaved: the host is shared (load 25-90), so two variants timed minutes apart differ by more than the
effect being measured. Here every rep runs every variant once, in an order rotated each rep, and the ratio of a
variant to the rung before it is taken inside one rep (the two ran within a fraction of a second of each other)
and then summarized over reps. Each timed pass is the same 500 AG News queries.

Rungs are template instantiations of the same C++ search, picked by the `rung` argument of Graph.search:
  R0 Numba `_query` called from a Python loop (what the old repo does)
  R1 naive C++ port: scalar kernel, std::priority_queue per query, int64 visited tags, no prefetch
  R2 + fixed reused heaps          R3 + uint16 visited tags         R4 + AVX2 kernel
  R5 + prefetch, six modes (1 hnswlib style, 2 next row, 3 all unvisited neighbors, 4 = 3 + next link list, 5 and 6 = 3 and 4 into L2)
  R6 int8 index          R7 search_batch vs one call per query          R8 four threads
The same prefetch grid is also run on the scalar kernel, because "C++ scalar" is one of the benchmark variants.
"""
import argparse
import csv
import importlib
import os
import subprocess
import sys
import time

import numpy as np

import hnsw
from hnsw import HNSWIndex, _query
from profile_search import K, load_agnews

NQ_NOTE = "500 AG News queries per pass"
D = 384


def build(docs, int8):
    t0 = time.perf_counter()
    idx = HNSWIndex(D, M=16, ef_construction=100, seed=0, int8=int8, backend="numba")
    idx.add(docs)
    return idx, time.perf_counter() - t0


def run_interleaved(variants, reps):
    """variants: list of (name, fn). Returns {name: np.array of seconds per pass}, load before, load after."""
    for _, fn in variants:  # untimed warm-up pass: JIT, page-in, first-touch of the scratch buffers
        fn()
    times = {n: [] for n, _ in variants}
    load0 = os.getloadavg()[0]
    for r in range(reps):
        k = r % len(variants)
        for name, fn in variants[k:] + variants[:k]:
            t = time.perf_counter()
            fn()
            times[name].append(time.perf_counter() - t)
    return {n: np.array(v) for n, v in times.items()}, load0, os.getloadavg()[0]


def make_rows(times, load0, load1, meta, nq, reps):
    """meta: name -> dict(rung, desc, index, mode, threads, prev). One CSV row per variant."""
    rows = []
    for name, t in times.items():
        m = meta[name]
        qps = nq / t
        row = dict(m, variant=name, reps=reps, n_queries=nq, qps_median=float(np.median(qps)), qps_min=float(qps.min()),
                   qps_max=float(qps.max()), us_per_query_median=float(np.median(t) / nq * 1e6),
                   load_start=load0, load_end=load1)
        prev = m.get("prev")
        if prev and prev in times:
            ratio = qps / (nq / times[prev])  # per rep: same rep, same second
            row.update(ratio_vs_prev_median=float(np.median(ratio)), ratio_vs_prev_min=float(ratio.min()),
                       ratio_vs_prev_max=float(ratio.max()))
        rows.append(row)
    return rows


def per_query_variants(idx, graph, Qn, ef, tag_box, label, scalar_grid=True):
    """Variants that call one search per query on a given index. Returns (variants, meta)."""
    V, g, levels, vis = idx._V(), idx._g(), idx.levels, idx._visited[0]
    allow0 = np.zeros(0, bool)
    ix = label

    def numba_loop():
        for q in Qn:
            tag_box[0] += 1
            _query(V, g, levels, vis, tag_box[0], idx.entry, q, K, ef, allow0)

    def cpp(rung):
        def f():
            s = graph.search
            for q in Qn:
                s(q, K, ef, rung)
        return f

    variants, meta = [], {}

    def add(name, fn, rung, desc, prev, mode="query", threads=1):
        variants.append((name, fn))
        meta[name] = dict(index=ix, ef=ef, rung=rung, desc=desc, mode=mode, threads=threads, prev=prev)

    add(f"{ix}:R0_numba", numba_loop, "R0", "Numba _query from a Python loop", None)
    prev = f"{ix}:R0_numba"
    if ix == "f32":  # the first three rungs exist for f32 only (int8 starts at visited16: R6 compares final rungs)
        for nm, rung, desc in (("R1_naive", "scalar:naive", "C++ port: scalar, std::priority_queue per query, int64 tags"),
                               ("R2_heaps", "scalar:heaps", "+ fixed reused heaps"),
                               ("R3_visited16", "scalar:visited16", "+ uint16 visited tags")):
            add(f"{ix}:{nm}", cpp(rung), nm[:2], desc, prev)
            prev = f"{ix}:{nm}"
    else:
        add(f"{ix}:R3_visited16", cpp("scalar:visited16"), "R3", "scalar C++, fixed heaps, uint16 tags", prev)
        prev = f"{ix}:R3_visited16"
    r3 = prev
    add(f"{ix}:R4_simd", cpp("avx2:simd"), "R4", "+ AVX2 kernel", r3)
    for p in (1, 2, 3, 4, 5, 6):
        add(f"{ix}:R5_prefetch{p}", cpp(f"avx2:prefetch{p}"), "R5", f"+ prefetch mode {p} (AVX2 kernel)", f"{ix}:R4_simd")
    add(f"{ix}:A_pf4_int64_tags", cpp("avx2:prefetch4_vis64"), "A", "ablation: prefetch mode 4 with int64 visited tags again", f"{ix}:R5_prefetch4")
    add(f"{ix}:R5_best_avx2", cpp("avx2:best"), "R5", "AVX2 kernel, the prefetch mode chosen as 'best'", f"{ix}:R4_simd")
    if scalar_grid:
        for p in (1, 2, 3, 4, 5, 6):
            add(f"{ix}:S_prefetch{p}", cpp(f"scalar:prefetch{p}"), "S", f"scalar kernel + prefetch mode {p}", r3)
        add(f"{ix}:S_best_scalar", cpp("scalar:best"), "S", "scalar kernel, 'best' prefetch mode", r3)
    return variants, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("single", "t4"), default="single")
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--efs", default="32,128")
    ap.add_argument("--tile", type=int, default=8, help="t4 phase: repeat the 500 queries this many times per call, so a call lasts long enough for 4 threads to matter")
    ap.add_argument("--n-docs", type=int, default=0, help="smoke test on the first n docs")
    ap.add_argument("--out", default="results/ladder_agnews.csv")
    ap.add_argument("--native-dir")
    ap.add_argument("--native-name", default="_hnswcpp_native")
    ap.add_argument("--only", default="", help="comma list of sections to run: f32,int8,batch,api,native")
    a = ap.parse_args()
    efs = [int(x) for x in a.efs.split(",")]
    only = set(a.only.split(",")) - {""}
    want = lambda s: not only or s in only  # noqa: E731

    import _hnswcpp
    _hnswcpp.set_kernel("auto")
    native = None
    if a.native_dir:
        sys.path.insert(0, a.native_dir)
        native = importlib.import_module(a.native_name)
        native.set_kernel("auto")
    docs, queries = load_agnews(a.n_docs or None)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"phase={a.phase} affinity={sorted(os.sched_getaffinity(0))} numba_threads={os.environ.get('NUMBA_NUM_THREADS')} "
          f"docs={len(docs)} load={os.getloadavg()[0]:.1f}", flush=True)
    idx32, b32 = build(docs, False)
    print(f"built f32 in {b32:.1f}s", flush=True)
    idx8, b8 = build(docs, True)
    print(f"built int8 in {b8:.1f}s", flush=True)
    Qn32 = np.stack([idx32._query(q) for q in queries])
    nq = len(queries)
    tag32, tag8 = [idx32._tag + 10_000], [idx8._tag + 10_000]
    g32, g8 = idx32._cpp_graph(), idx8._cpp_graph()
    rows = []

    def finish(times, l0, l1, meta, extra):
        for r in make_rows(times, l0, l1, meta, nq, a.reps):
            r.update(extra, phase=a.phase, dataset="agnews_minilm", n_docs=len(docs), M=16, ef_construction=100,
                     affinity=",".join(map(str, sorted(os.sched_getaffinity(0)))), git_sha=commit, timestamp=stamp,
                     build_s_f32=b32, build_s_int8=b8)
            rows.append(r)
            ratio = f" x{r['ratio_vs_prev_median']:.2f} [{r['ratio_vs_prev_min']:.2f}-{r['ratio_vs_prev_max']:.2f}]" \
                if "ratio_vs_prev_median" in r else ""
            print(f"  ef={r['ef']:3d} {r['variant']:28s} {r['qps_median']:9.0f} QPS [{r['qps_min']:.0f}-{r['qps_max']:.0f}]{ratio}", flush=True)

    if a.phase == "single":
        for ef in efs:
            if want("f32") or want("api") or want("batch") or want("native"):
                variants, meta = per_query_variants(idx32, g32, Qn32, ef, tag32, "f32")
                if not want("f32"):
                    variants, meta = variants[:1], {k: v for k, v in meta.items() if k.endswith("R0_numba")}
                if want("api"):  # the unchanged public API, one search() per query, both backends
                    def api(backend):
                        def f():
                            idx32.backend = backend
                            for q in queries:
                                idx32.search(q, K, ef)
                            idx32.backend = "numba"
                        return f
                    for nm, bk, prev in (("api_numba", "numba", None), ("api_cpp", "cpp", "f32:api_numba")):
                        variants.append((f"f32:{nm}", api(bk)))
                        meta[f"f32:{nm}"] = dict(index="f32", ef=ef, rung="API", desc=f"idx.search() per query, backend={bk}",
                                                 mode="api", threads=1, prev=prev)
                if want("batch"):
                    def batch(backend):
                        def f():
                            idx32.backend = backend
                            idx32.search_batch(queries, K, ef, threads=1)
                            idx32.backend = "numba"
                        return f
                    variants.append(("f32:R7_batch_numba", batch("numba")))
                    meta["f32:R7_batch_numba"] = dict(index="f32", ef=ef, rung="R7", desc="Numba prange twin, 1 thread, one call",
                                                      mode="batch", threads=1, prev="f32:R0_numba")
                    variants.append(("f32:R7_batch_cpp", batch("cpp")))
                    meta["f32:R7_batch_cpp"] = dict(index="f32", ef=ef, rung="R7", desc="search_batch, 1 thread, one call",
                                                    mode="batch", threads=1, prev="f32:R5_best_avx2")
                if native and want("native"):
                    gn = native.Graph(idx32.vecs, idx32.scale, idx32.l0, idx32.c0, idx32.up, idx32.cu, idx32.slot,
                                      idx32.levels, idx32.entry)

                    def nat():
                        s = gn.search
                        for q in Qn32:
                            s(q, K, ef, "avx2:best")
                    variants.append(("f32:HNSW_NATIVE", nat))
                    meta["f32:HNSW_NATIVE"] = dict(index="f32", ef=ef, rung="NATIVE", desc="same code built with -march=native",
                                                   mode="query", threads=1, prev="f32:R5_best_avx2")
                print(f"--- f32 ef={ef}, {len(variants)} variants, {a.reps} reps", flush=True)
                times, l0, l1 = run_interleaved(variants, a.reps)
                finish(times, l0, l1, meta, {})
            if want("int8"):
                variants, meta = per_query_variants(idx8, g8, np.stack([idx8._query(q) for q in queries]), ef, tag8, "int8")
                print(f"--- int8 ef={ef}, {len(variants)} variants, {a.reps} reps", flush=True)
                times, l0, l1 = run_interleaved(variants, a.reps)
                finish(times, l0, l1, meta, {})
    else:  # t4: R8, batch mode on four cores (the process itself is pinned to cores 4-7 by taskset)
        import numba
        queries = np.tile(queries, (a.tile, 1))
        nq = len(queries)
        for ef in efs:
            variants, meta = [], {}
            for label, idx in (("f32", idx32), ("int8", idx8)):
                for backend in ("numba", "cpp"):
                    for th in (1, 4):
                        def f(idx=idx, backend=backend, th=th):
                            idx.backend = backend
                            idx.search_batch(queries, K, ef, threads=th)
                            idx.backend = "numba"
                        nm = f"{label}:R8_batch_{backend}_t{th}"
                        variants.append((nm, f))
                        meta[nm] = dict(index=label, ef=ef, rung="R8", desc=f"search_batch, {backend}, {th} thread(s), cores 4-7",
                                        mode="batch", threads=th, prev=(f"{label}:R8_batch_{backend}_t1" if th == 4 else None))
            print(f"--- batch ef={ef}, {len(variants)} variants, {a.reps} reps (numba threads {numba.get_num_threads()})", flush=True)
            times, l0, l1 = run_interleaved(variants, a.reps)
            finish(times, l0, l1, meta, {})
    old = []
    if os.path.exists(a.out):
        with open(a.out) as f:
            old = [r for r in csv.DictReader(f) if r["phase"] != a.phase]
    fields = []
    for r in old + rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old + rows)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
