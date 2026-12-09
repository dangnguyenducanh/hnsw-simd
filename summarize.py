"""M4/M5: turn results/*_{query,batch}_t*.csv into results/summary.md and the recall-vs-QPS plots.

  python summarize.py            (reads whatever CSVs exist; a missing file is reported as "not run")

Rules (SPEC 3.2, 6, Decisions 7 and 39):
- QPS@r is read at the SMALLEST ef of the grid whose recall@10 >= r (no interpolation), per variant. Recall differs
  between engines, so each engine uses its own ef.
- X = QPS@0.95 of the fastest C++ variant / QPS@0.95 of Numba f32; Y = 100 (hnswlib - C++) / hnswlib. Both are
  reported as the ratio of medians and as the median [min-max] of per-rep ratios. Per-rep ratios pair rep i of one
  ef cell with rep i of the other cell. Cells of the SAME ef ran interleaved inside one pass (same second); cells of
  different ef ran one after the other, a few seconds to a minute apart (the CSV has both loads). The same-ef
  ratios (C++ vs its Numba twin) are exact interleaved ratios and are listed separately.
Every number printed here is computed from the CSVs; nothing is typed by hand except the SPEC reference values.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = os.environ.get("RESULTS_DIR", "results")  # tests point this at a scratch dir
FILES = {  # key -> (file, dataset, recall threshold)
    "agnews_query_t1": 0.95, "agnews_batch_t1": 0.95, "agnews_batch_t4": 0.95,
    "glove_query_t1": 0.90, "glove_batch_t4": 0.90,
}
LABEL = {"numba_f32": "Numba f32", "numba_int8": "Numba int8", "cpp_scalar_f32": "C++ scalar f32",
         "cpp_avx2_f32": "C++ AVX2 f32", "cpp_scalar_int8": "C++ scalar int8", "cpp_avx2_int8": "C++ AVX2 int8",
         "hnswlib": "hnswlib 0.8.0", "faiss": "FAISS 1.16.1 HNSWFlat"}
ORDER = list(LABEL)
CPP = [v for v in ORDER if v.startswith("cpp_")]
COLOR = {"numba_f32": "#1f77b4", "numba_int8": "#8fb8de", "cpp_scalar_f32": "#fdbf6f", "cpp_avx2_f32": "#ff7f0e",
         "cpp_scalar_int8": "#f4a3a3", "cpp_avx2_int8": "#d62728", "hnswlib": "#2ca02c", "faiss": "#9467bd"}
TWIN = {"cpp_scalar_f32": "numba_f32", "cpp_avx2_f32": "numba_f32", "cpp_scalar_int8": "numba_int8", "cpp_avx2_int8": "numba_int8"}
# SPEC 5 reference table (old repo's README at 50bb1b1): recall@10 at ef 16/32/64/128
# us per query of the old repo's committed README (load ~8), ef 16/32/64/128: do the three baselines run as fast here as there?
REF_US = {"numba_f32": (59, 87, 143, 255), "hnswlib": (63, 96, 163, 282), "faiss": (44, 68, 118, 212)}
REF_AG = {"numba_f32": (0.913, 0.959, 0.982, 0.994), "hnswlib": (0.914, 0.957, 0.982, 0.995),
          "faiss": (0.922, 0.962, 0.983, 0.991), "numba_int8": (0.911, 0.959, 0.976, 0.989)}
REF_GLOVE = {128: 0.814, 512: 0.910}  # Numba f32 recall at ef 128 / 512 (old repo working tree, SPEC 2)


def load(key):
    path = os.path.join(R, key + ".csv")
    if not os.path.exists(path):
        return None
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            r["ef"], r["recall"] = int(r["ef"]), float(r["recall_at_10"])
            r["qps"] = np.array([float(x) for x in r["qps_reps"].split(";")])
            for c in ("build_s", "peak_rss_mb", "load_start", "load_end", "n_queries", "reps"):
                r[c] = float(r[c])
            rows.setdefault(r["variant"], {})[r["ef"]] = r
    return rows


def cell(rows, v, thr):
    """The row of variant v at the smallest ef with recall >= thr, or None."""
    if not rows or v not in rows:
        return None
    ok = [r for ef, r in sorted(rows[v].items()) if r["recall"] >= thr]
    return ok[0] if ok else None


def fmt_qps(r):
    return "n/a" if r is None else f"{np.median(r['qps']):,.0f} [{r['qps'].min():,.0f}-{r['qps'].max():,.0f}]"


def ratio(a, b):
    """(ratio of medians, median of per-rep ratios, min, max) of cell a over cell b; paired by rep index."""
    if a is None or b is None:
        return None
    n = min(len(a["qps"]), len(b["qps"]))
    pr = a["qps"][:n] / b["qps"][:n]
    return np.median(a["qps"]) / np.median(b["qps"]), float(np.median(pr)), float(pr.min()), float(pr.max())


def fmt_ratio(t, pct=False):
    if t is None:
        return "n/a"
    if pct:  # Y: 100 * (1 - ratio): positive = slower than hnswlib
        return f"{100 * (1 - t[1]):+.0f}% [{100 * (1 - t[3]):+.0f} to {100 * (1 - t[2]):+.0f}]"
    return f"{t[1]:.2f}x [{t[2]:.2f}-{t[3]:.2f}]"


def best_cpp(rows, thr):
    """The C++ variant with the highest median QPS at the threshold."""
    cands = [(np.median(c["qps"]), v) for v in CPP if (c := cell(rows, v, thr)) is not None]
    return max(cands)[1] if cands else None


def section(key, rows, thr):
    """Markdown for one CSV: QPS@thr per variant, ratios, and the headline X / Y."""
    ds, mode, th = key.split("_")
    out = [f"### {key}: {ds}, {mode} mode, {th[1:]} thread(s), recall@10 >= {thr}\n"]
    if rows is None:
        return out + ["not run (file missing)\n"]
    any_r = next(iter(next(iter(rows.values())).values()))
    loads = [r[c] for v in rows.values() for r in v.values() for c in ("load_start", "load_end")]
    out.append(f"{int(any_r['reps'])} reps per cell, {int(any_r['n_queries'])} queries per timed call, load average "
               f"{min(loads):.0f}-{max(loads):.0f} (median {np.median(loads):.0f}), git {any_r['git_sha']}, "
               f"peak RSS {max(r['peak_rss_mb'] for v in rows.values() for r in v.values()):.0f} MB.\n")
    nb, hl = cell(rows, "numba_f32", thr), cell(rows, "hnswlib", thr)
    out.append("| variant | ef | recall@10 | QPS median [min-max] | x Numba f32 (per rep) | x hnswlib (per rep) | build s |")
    out.append("|---|---:|---:|---|---|---|---:|")
    for v in ORDER:
        c = cell(rows, v, thr)
        if c is None:
            out.append(f"| {LABEL[v]} | - | - | not reached" + (" (variant missing)" if v not in rows else "") + " | | | |")
            continue
        out.append(f"| {LABEL[v]} | {c['ef']} | {c['recall']:.3f} | {fmt_qps(c)} | {fmt_ratio(ratio(c, nb))} | "
                   f"{fmt_ratio(ratio(c, hl))} | {c['build_s']:.0f} |")
    out.append("")
    # like-for-like at identical ef: the cells of a pair ran interleaved in the same pass
    out.append("Like for like (same ef, same pass: the C++ variant and its Numba twin return the same recall):\n")
    out.append("| C++ variant | twin | ef | recall (C++ / twin) | x twin (per rep) |")
    out.append("|---|---|---:|---|---|")
    for v in CPP:
        c, t = cell(rows, v, thr), None
        if c is not None:
            t = rows[TWIN[v]].get(c["ef"])
            out.append(f"| {LABEL[v]} | {LABEL[TWIN[v]]} | {c['ef']} | {c['recall']:.4f} / {t['recall']:.4f} | {fmt_ratio(ratio(c, t))} |")
    out.append("")
    b = best_cpp(rows, thr)
    # the best variant is int8 (quantized: it trades a little recall for 4x less memory traffic); the f32 row is the
    # like-for-like precision against hnswlib and Numba f32, so both are stated
    for v, what in ((b, "Best C++ variant"), ("cpp_avx2_f32", "Same precision (f32) as hnswlib")):
        if not (v and nb and hl and cell(rows, v, thr)) or (what.startswith("Same") and v == b):
            continue
        c = cell(rows, v, thr)
        x, y = ratio(c, nb), ratio(c, hl)
        out.append(f"**Headline ({key}).** {what}: {LABEL[v]} (ef {c['ef']}, recall {c['recall']:.3f}). "
                   f"X = {x[1]:.2f}x Numba f32 [{x[2]:.2f}-{x[3]:.2f}] per rep (ratio of medians {x[0]:.2f}x; Numba f32 at ef {nb['ef']}). "
                   f"Y = {100 * (1 - y[1]):+.0f}% vs hnswlib [{100 * (1 - y[3]):+.0f} to {100 * (1 - y[2]):+.0f}] per rep "
                   f"(ratio of medians {100 * (1 - y[0]):+.0f}%; hnswlib at ef {hl['ef']}; positive = C++ slower, negative = C++ faster).\n")
    return out


def checks(res):
    out = ["## Reference reproduction and twin checks\n"]
    ag = res.get("agnews_query_t1")
    if ag:
        out += ["AG News recall@10 at ef 16/32/64/128, this run vs the SPEC reference table (tolerance +-0.01):\n",
                "| engine | this run | reference | max abs diff |", "|---|---|---|---:|"]
        for v, ref in REF_AG.items():
            got = [ag[v][ef]["recall"] if ef in ag.get(v, {}) else float("nan") for ef in (16, 32, 64, 128)]
            d = max(abs(g - r) for g, r in zip(got, ref))
            out.append(f"| {LABEL[v]} | {' / '.join(f'{g:.3f}' for g in got)} | {' / '.join(f'{r:.3f}' for r in ref)} | {d:.4f} |")
        out.append("")
    if ag:
        out += ["Baseline speed against the old repo's README (us per query, 1 thread; this run vs reference at load ~8). A ratio near 1.0 means the three baselines "
                "are not artificially slow here, so the C++ gains are not a product of slow baselines:\n",
                "| engine | this run (load %s) | reference | this / reference |" % "%d-%d" % (min(r[c] for d in ag.values() for r in d.values() for c in ("load_start", "load_end")), max(r[c] for d in ag.values() for r in d.values() for c in ("load_start", "load_end"))), "|---|---|---|---|"]
        for v, ref in REF_US.items():
            got = [1e6 / np.median(ag[v][ef]["qps"]) if ef in ag.get(v, {}) else float("nan") for ef in (16, 32, 64, 128)]
            out.append(f"| {LABEL[v]} | {' / '.join(f'{g:.0f}' for g in got)} | {' / '.join(str(r) for r in ref)} | "
                       f"{' / '.join(f'{g / r:.2f}' for g, r in zip(got, ref))} |")
        out.append("")
    gl = res.get("glove_query_t1")
    if gl:
        out += ["GloVe-100 Numba f32 recall@10 (reference 0.814 at ef 128, 0.910 at ef 512; tolerance +-0.01):\n",
                "| ef | this run | reference | diff |", "|---:|---:|---:|---:|"]
        for ef, ref in REF_GLOVE.items():
            g = gl["numba_f32"][ef]["recall"] if ef in gl.get("numba_f32", {}) else float("nan")
            out.append(f"| {ef} | {g:.3f} | {ref:.3f} | {g - ref:+.4f} |")
        out.append("")
    out += ["Every C++ variant against its Numba twin, all ef of each file (acceptance: |diff| <= 0.002):\n",
            "| file | cells compared | max abs recall diff | mean abs diff |", "|---|---:|---:|---:|"]
    for key, rows in res.items():
        if not rows:
            continue
        d = [abs(rows[v][ef]["recall"] - rows[TWIN[v]][ef]["recall"]) for v in CPP if v in rows and TWIN[v] in rows
             for ef in rows[v] if ef in rows[TWIN[v]]]
        out.append(f"| {key} | {len(d)} | {max(d):.4f} | {np.mean(d):.5f} |" if d else f"| {key} | 0 | - | - |")
    out.append("")
    return out


def results_table(res):
    """SPEC 7: one row per variant, columns from the five files."""
    q, b4, gq = res.get("agnews_query_t1"), res.get("agnews_batch_t4"), res.get("glove_query_t1")
    nbq, hlq = cell(q, "numba_f32", 0.95), cell(q, "hnswlib", 0.95)
    nbg = cell(gq, "numba_f32", 0.90)
    nb4 = cell(b4, "numba_f32", 0.95)
    out = ["| variant | build s (1 core) | AG News ef @0.95 | recall@10 | QPS @0.95, 1 thread, per-query [min-max] | x Numba f32 | x hnswlib | QPS @0.95, 4 threads, batch [min-max] | x Numba f32 (4 thr) | GloVe QPS @0.90, 1 thread [min-max] | x Numba f32 |",
           "|---|---:|---:|---:|---|---|---|---|---|---|---|"]
    for v in ORDER:
        c, c4, cg = cell(q, v, 0.95), cell(b4, v, 0.95), cell(gq, v, 0.90)
        out.append(f"| {LABEL[v]} | {c['build_s']:.0f} | " if c else f"| {LABEL[v]} | n/a | ")
        if c:
            out[-1] += (f"{c['ef']} | {c['recall']:.3f} | {fmt_qps(c)} | {fmt_ratio(ratio(c, nbq))} | {fmt_ratio(ratio(c, hlq))} | ")
        else:
            out[-1] += "- | - | not reached | | | "
        out[-1] += f"{fmt_qps(c4)} | {fmt_ratio(ratio(c4, nb4))} | {fmt_qps(cg)} | {fmt_ratio(ratio(cg, nbg))} |"
    return out


def plot(key, rows, thr, xlim, title, path):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 5.6))
    loads = [r[c] for v in rows.values() for r in v.values() for c in ("load_start", "load_end")]
    for v in ORDER:
        if v not in rows:
            continue
        pts = sorted(rows[v].values(), key=lambda r: r["ef"])
        ax.plot([r["recall"] for r in pts], [np.median(r["qps"]) for r in pts], marker="o", ms=3, lw=1.6, color=COLOR[v],
                label=LABEL[v], ls="--" if v.startswith("numba") else "-")
    ax.axvline(thr, color="k", ls=":", lw=1)
    ax.set_xlim(*xlim)
    ax.set_yscale("log")
    ax.set_xlabel("recall@10")
    ax.set_ylabel("queries per second (median over reps, log)")
    ax.set_title(title)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    any_r = next(iter(next(iter(rows.values())).values()))
    fig.text(0.01, 0.01, f"shared host, load average {min(loads):.0f}-{max(loads):.0f}; {int(any_r['reps'])} interleaved reps per point; "
             f"M=16, ef_construction=100; git {any_r['git_sha']}; made by summarize.py from {key}.csv",
             fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    res = {k: load(k) for k in FILES}
    md = ["# Summary (written by summarize.py; every number is computed from results/*.csv)\n",
          "Protocol: one thread per-query = a Python loop of single calls through the public API (`idx.search`, hnswlib `knn_query`, FAISS `search`), "
          "single core, 500 AG News queries (GloVe: first 2,000 test queries), engine order rotated every rep. "
          "QPS@r is read at the smallest ef of the grid with recall@10 >= r. "
          "Ratios are medians of per-rep ratios with [min-max]; see summarize.py for how reps are paired.\n"]
    if res["agnews_query_t1"]:
        md += ["## Results table\n"] + results_table(res) + [""]
    for key, thr in FILES.items():
        md += section(key, res[key], thr)
    md += checks(res)
    md.append("Notes: `build s` is one core for every engine; the six of ours share two Numba builds (f32, int8). "
              "`peak RSS` is the process's maximum resident set (resource.getrusage), the `/usr/bin/time -v` output is in logs/.\n")
    os.makedirs(R, exist_ok=True)
    with open(os.path.join(R, "summary.md"), "w") as f:
        f.write("\n".join(md))
    plot("agnews_query_t1", res["agnews_query_t1"], 0.95, (0.85, 1.0),
         "AG News 120k x 384: recall@10 vs QPS, 1 thread, per-query", os.path.join(R, "agnews_recall_qps.png"))
    plot("glove_query_t1", res["glove_query_t1"], 0.90, (0.45, 0.95),
         "GloVe-100 1.18M: recall@10 vs QPS, 1 thread, per-query", os.path.join(R, "glove_recall_qps.png"))
    print("wrote", os.path.join(R, "summary.md"))


if __name__ == "__main__":
    main()
