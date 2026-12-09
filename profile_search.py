"""M1: where does the time of one Numba HNSW query go?  (AG News 120k, f32 and int8)

Run:  taskset -c 3 NUMBA_NUM_THREADS=1 python profile_search.py   ->  results/m1_profile.json

Why manual timers: `perf` is blocked on this host (perf_event_paranoid=4) and callgrind cannot
symbolize Numba JIT code, so the profile is built from (a) perf_counter timers around compiled loops
that isolate one stage at a time and (b) operation counters from an instrumented copy of the beam search.

Stages timed, all per query, median of REPS interleaved passes over the 500 queries:
  total      idx.search(q, 10, ef)                  Python wrapper + dispatch + kernel
  query_py   _query(...) called from Python         kernel + Numba dispatch (tuple unboxing)
  query      _query inside one @njit loop           kernel only (greedy descent + layer-0 beam search)
  descend    _descend inside one @njit loop         upper layers only
  layer0     _search_layer inside one @njit loop    layer 0 only, entry point precomputed
  query_rep  every query repeated REP10 times in a row; the repeats find their ~2 MB of vectors in
             cache, so (T10 - T1) / (REP10 - 1) is the query time with a warm cache.
  dot        the same number of _score calls as one query makes, on 64 rows that stay in L2
"""
import heapq
import json
import os
import subprocess
import sys
import time

import numpy as np
from numba import njit

import hnsw
from hnsw import HNSWIndex, JIT, _descend, _links, _query, _score, _search_layer
from search import normalize

D = 384
K = 10
EFS = (16, 32, 64, 128)
REPS = 25  # a pass is 50-250 ms and the host load is 35-90, so many reps; ratios are taken per rep
REP10 = 10
RESIDENT_ROWS = 64  # 64 rows * 1.5 KB = 96 KB, fits in L2 for f32 and in L1/L2 for int8
REF = {  # old README at 50bb1b1: ef -> recall@10
    "f32": {16: 0.913, 32: 0.959, 64: 0.982, 128: 0.994},
    "int8": {16: 0.911, 32: 0.959, 64: 0.976, 128: 0.989},
}


# --- instrumented copies (same logic as hnsw.py, plus counters) -------------
# cnt = [dist evals, expansions, cand pushes, found pushes, visited marks, link-list reads]
@njit(**JIT)
def _search_layer_counted(V, g, q, eps, ef, level, visited, tag, cnt):
    cand = [(np.float32(0.0), np.int32(0))]
    found = [(np.float32(0.0), np.int32(0))]
    cand.pop()
    found.pop()
    for e in eps:
        visited[e] = tag
        cnt[4] += 1
        s = _score(V, e, q)
        cnt[0] += 1
        heapq.heappush(cand, (-s, e))
        heapq.heappush(found, (s, e))
        cnt[2] += 1
        cnt[3] += 1
        if len(found) > ef:
            heapq.heappop(found)
    while len(cand) > 0:
        neg, node = heapq.heappop(cand)
        if len(found) >= ef and -neg < found[0][0]:
            break
        cnt[1] += 1
        cnt[5] += 1
        for nb in _links(g, node, level):
            if visited[nb] == tag:
                continue
            visited[nb] = tag
            cnt[4] += 1
            s = _score(V, nb, q)
            cnt[0] += 1
            if len(found) < ef or s > found[0][0]:
                heapq.heappush(cand, (-s, nb))
                heapq.heappush(found, (s, nb))
                cnt[2] += 1
                cnt[3] += 1
                if len(found) > ef:
                    heapq.heappop(found)
    ids = np.empty(len(found), np.int32)
    scores = np.empty(len(found), np.float32)
    for i in range(len(found) - 1, -1, -1):
        s, e = heapq.heappop(found)
        scores[i] = s
        ids[i] = e
    return ids, scores


@njit(**JIT)
def _descend_counted(V, g, levels, q, entry, to_level, cnt):
    ep, best = entry, _score(V, entry, q)
    cnt[0] += 1
    for level in range(levels[entry], to_level, -1):
        moved = True
        while moved:
            moved = False
            cnt[5] += 1
            for nb in _links(g, ep, level):
                s = _score(V, nb, q)
                cnt[0] += 1
                if s > best:
                    ep, best, moved = nb, s, True
    return ep


@njit(**JIT)
def count_all(V, g, levels, visited, tag0, entry, Q, k, ef, out):
    """Per-query counters; out[i] = [descend evals, descend link reads, l0 counters...]."""
    tag = tag0
    cd = np.zeros(6, np.int64)
    c0 = np.zeros(6, np.int64)
    ids_sum = 0
    for i in range(Q.shape[0]):
        tag += 1
        cd[:] = 0
        c0[:] = 0
        ep = _descend_counted(V, g, levels, Q[i], entry, 0, cd)
        eps = np.empty(1, np.int32)
        eps[0] = ep
        ids, _ = _search_layer_counted(V, g, Q[i], eps, max(ef, k), 0, visited, tag, c0)
        out[i, 0:6] = cd
        out[i, 6:12] = c0
        ids_sum += ids[0]
    return tag, ids_sum


# --- compiled timing loops --------------------------------------------------
@njit(**JIT)
def loop_query(V, g, levels, visited, tag, entry, Q, k, ef, allow):
    s = 0
    for i in range(Q.shape[0]):
        tag += 1
        ids, _ = _query(V, g, levels, visited, tag, entry, Q[i], k, ef, allow)
        s += ids[0]
    return tag, s


@njit(**JIT)
def loop_descend(V, g, levels, entry, Q, eps_out):
    for i in range(Q.shape[0]):
        eps_out[i] = _descend(V, g, levels, Q[i], entry, 0)


@njit(**JIT)
def loop_layer0(V, g, visited, tag, Q, eps_all, ef, allow):
    s = 0
    eps = np.empty(1, np.int32)
    for i in range(Q.shape[0]):
        tag += 1
        eps[0] = eps_all[i]
        ids, _ = _search_layer(V, g, Q[i], eps, ef, 0, visited, tag, allow)
        s += ids[0]
    return tag, s


@njit(**JIT)
def loop_dot(V, rows, Q, n_calls):
    acc = np.float32(0.0)
    nr, nq = rows.shape[0], Q.shape[0]
    for i in range(n_calls):
        acc += _score(V, rows[i % nr], Q[i % nq])
    return acc


# --- helpers ----------------------------------------------------------------
def load_agnews(n_docs=None):
    z = np.load(os.path.join(os.path.dirname(__file__) or ".", "data", "agnews_minilm.npz"))
    docs, queries = z["docs"], z["queries"]
    if n_docs:
        docs = docs[:n_docs]
    return normalize(docs), normalize(queries)


def exact_topk(docs, queries, k=K):
    """Ground truth: float64 matmul over the normalized docs (as the old recall_benchmark.py)."""
    s = queries.astype(np.float64) @ docs.astype(np.float64).T
    top = np.argpartition(-s, k - 1, axis=1)[:, :k]
    return np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1), 1)


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return time.perf_counter() - t, r


def profile_one(idx, Q, truth, label):
    V, g, levels, vis = idx._V(), idx._g(), idx.levels, idx._visited[0]
    allow0 = np.zeros(0, bool)
    nq, d = Q.shape
    b = 1 if idx.int8 else 4
    rows = np.ascontiguousarray(np.arange(RESIDENT_ROWS, dtype=np.int64))
    Qrep = np.ascontiguousarray(np.repeat(Q, REP10, axis=0))
    out = {}
    for ef in EFS:
        # warm-up (JIT compile + page in) and recall from the public API
        found = [[i for i, _ in idx.search(q, K, ef)] for q in Q]
        rec = recall(found, truth)
        eps_all = np.empty(nq, np.int32)
        tag = idx._tag + 1000
        counters = np.zeros((nq, 12), np.int64)
        tag, ids_sum_counted = count_all(V, g, levels, vis, tag, idx.entry, Q, K, ef, counters)
        tag, ids_sum_orig = loop_query(V, g, levels, vis, tag, idx.entry, Q, K, ef, allow0)
        assert ids_sum_counted == ids_sum_orig, "instrumented copy diverged from _search_layer"
        ctr = counters.mean(axis=0)
        n_dist = float(ctr[0] + ctr[6])
        n_links = float(ctr[5] + ctr[11])
        loop_descend(V, g, levels, idx.entry, Q, eps_all)
        tag, _ = loop_layer0(V, g, vis, tag, Q, eps_all, max(ef, K), allow0)
        tag, _ = loop_query(V, g, levels, vis, tag, idx.entry, Q, K, ef, allow0)
        tag, _ = loop_query(V, g, levels, vis, tag, idx.entry, Qrep, K, ef, allow0)
        loop_dot(V, rows, Q, 10)

        def total():
            for q in Q:
                idx.search(q, K, ef)

        def query_py():
            nonlocal tag
            for q in Q:
                tag += 1
                _query(V, g, levels, vis, tag, idx.entry, q, K, ef, allow0)

        def query():
            nonlocal tag
            tag, _ = loop_query(V, g, levels, vis, tag, idx.entry, Q, K, ef, allow0)

        def descend():
            loop_descend(V, g, levels, idx.entry, Q, eps_all)

        def layer0():
            nonlocal tag
            tag, _ = loop_layer0(V, g, vis, tag, Q, eps_all, max(ef, K), allow0)

        def query_rep():
            nonlocal tag
            tag, _ = loop_query(V, g, levels, vis, tag, idx.entry, Qrep, K, ef, allow0)

        n_calls = int(round(n_dist)) * nq

        def dot():
            loop_dot(V, rows, Q, n_calls)

        stages = {"total": total, "query_py": query_py, "query": query, "descend": descend,
                  "layer0": layer0, "query_rep": query_rep, "dot": dot}
        names = list(stages)
        times = {n: [] for n in names}
        load0 = os.getloadavg()[0]
        for r in range(REPS):  # rotate the order each rep so no stage always runs first
            for n in names[r % len(names):] + names[:r % len(names)]:
                dt, _ = timed(stages[n])
                times[n].append(dt)
        load1 = os.getloadavg()[0]
        # per-query microseconds. Medians of each stage, and medians of per-rep differences: the stages of
        # one rep run within ~1 s of each other, so drift in the host load cancels in the difference.
        us = {n: float(np.median(v)) / nq * 1e6 for n, v in times.items()}
        T = {n: np.array(v) / nq * 1e6 for n, v in times.items()}
        wrapper_rep = T["total"] - T["query"]
        dispatch_rep = T["query_py"] - T["query"]
        chk_q_rep = (T["descend"] + T["layer0"]) / T["query"]
        # Layer 0 by the spec's definition: kernel - descend. The standalone layer-0 loop is only a cross-check.
        l0_rep = T["query"] - T["descend"]
        l0 = float(np.median(l0_rep))
        t_cold = us["query"]
        warm_rep = (T["query_rep"] - T["query"]) / (REP10 - 1)  # T10 = cold + 9 * warm, per original query
        t_hot = float(np.median(warm_rep))
        t_dot_call = us["dot"] / n_dist  # us per resident _score call
        arith = t_dot_call * n_dist
        bytes_q = n_dist * (d * b + 8) + n_links * 4 * idx.M0
        res = dict(
            recall_at_10=rec, recall_ref=REF[label][ef], n_queries=nq,
            us_total=us["total"], us_query_py=us["query_py"], us_query=us["query"],
            us_descend=us["descend"], us_layer0=l0, us_layer0_standalone_loop=us["layer0"],
            us_wrapper=float(np.median(wrapper_rep)), us_dispatch=float(np.median(dispatch_rep)),
            # wrapper + descend + layer0 = total holds by construction; this is the independent check:
            # (descend loop + standalone layer-0 loop) / fused query loop
            check_standalone_descend_plus_layer0_over_query=float(np.median(chk_q_rep)),
            us_query_warm=t_hot, warm_over_cold=t_hot / t_cold,
            us_arith=arith, ns_per_score_call_resident=t_dot_call * 1e3,
            arith_share_of_layer0=arith / l0, stall_share_of_layer0=1 - arith / l0,
            n_dist_per_query=n_dist, n_dist_descend=float(ctr[0]), n_dist_layer0=float(ctr[6]),
            n_expansions=float(ctr[7]), n_cand_pushes=float(ctr[8]), n_found_pushes=float(ctr[9]),
            n_visited_marks=float(ctr[10]), n_link_reads=n_links,
            bytes_per_query=bytes_q, gb_per_s_layer0=bytes_q / (l0 * 1e-6) / 1e9,
            ns_per_dist_layer0=l0 * 1e3 / max(ctr[6], 1),
            reps=REPS, spread_total_us=[min(times["total"]) / nq * 1e6, max(times["total"]) / nq * 1e6],
            spread_query_us=[min(times["query"]) / nq * 1e6, max(times["query"]) / nq * 1e6],
            load_start=load0, load_end=load1,
        )
        out[str(ef)] = res
        print(f"{label} ef={ef:3d} recall={rec:.3f} (ref {REF[label][ef]:.3f})  total={us['total']:.1f}us "
              f"query={us['query']:.1f} descend={us['descend']:.1f} layer0={l0:.1f} "
              f"warm={t_hot:.1f} arith={arith:.1f} stall={1 - arith / l0:.2f} "
              f"n_dist={n_dist:.0f} GB/s={res['gb_per_s_layer0']:.2f} load={load0:.0f}->{load1:.0f}", flush=True)
    idx._tag = tag
    return out


def main():
    quick = "--quick" in sys.argv
    docs, queries = load_agnews(10000 if quick else None)
    truth = exact_topk(docs, queries)
    result = dict(dataset="agnews_minilm", n_docs=len(docs), n_queries=len(queries), dim=D, M=16,
                  ef_construction=100, seed=0, reps=REPS, rep10=REP10,
                  profiler="manual perf_counter timers around compiled loops + counters from an instrumented copy of "
                           "_search_layer/_descend (perf blocked, callgrind cannot symbolize Numba JIT)",
                  numba_threads=int(os.environ.get("NUMBA_NUM_THREADS", "0")),
                  affinity=sorted(os.sched_getaffinity(0)),
                  git_sha=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    for label in ("f32", "int8"):
        t0 = time.perf_counter()
        idx = HNSWIndex(D, M=16, ef_construction=100, seed=0, int8=(label == "int8"))
        idx.add(docs)
        build_s = time.perf_counter() - t0
        print(f"built {label}: {build_s:.1f}s (load {os.getloadavg()[0]:.1f})", flush=True)
        r = profile_one(idx, queries, truth, label)
        result[label] = dict(build_s=build_s, ef=r)
        del idx
    out = "results/m1_profile_quick.json" if quick else "results/m1_profile.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
