"""Turns results/ladder_agnews.csv into markdown tables (results/ladder_agnews.md) for PERF_LOG.md.

Run:  python ladder_table.py
Every cell is a median over the reps of one interleaved run; [min-max] is the spread over reps; "x prev" is the
median of per-rep ratios to the rung named in the `prev` column of the CSV (same rep, same second).
"""
import csv

rows = list(csv.DictReader(open("results/ladder_agnews.csv")))
by = {}
for r in rows:
    by[(r["phase"], r["variant"], int(r["ef"]))] = r


def cell(r, ratio=True):
    if r is None:
        return " | "
    q = f"{float(r['qps_median']):,.0f} [{float(r['qps_min']):,.0f}-{float(r['qps_max']):,.0f}]"
    x = ""
    if ratio and r.get("ratio_vs_prev_median"):
        x = f"{float(r['ratio_vs_prev_median']):.2f} [{float(r['ratio_vs_prev_min']):.2f}-{float(r['ratio_vs_prev_max']):.2f}]"
    return f"{q} | {x}"


def table(phase, variants, title):
    out = [f"### {title}", "", "| variant | what | ef=32 QPS median [min-max] | x prev | ef=128 QPS median [min-max] | x prev | prev |", "|---|---|---|---|---|---|---|"]
    for v in variants:
        a, b = by.get((phase, v, 32)), by.get((phase, v, 128))
        r = a or b
        if r is None:
            continue
        out.append(f"| {v} | {r['desc']} | {cell(a)} | {cell(b)} | {r['prev'] or ''} |")
    return "\n".join(out) + "\n"


def names(phase, prefix):
    seen = []
    for r in rows:
        if r["phase"] == phase and r["variant"].startswith(prefix) and r["variant"] not in seen:
            seen.append(r["variant"])
    return seen


md = []
loads = [(float(r["load_start"]), float(r["load_end"])) for r in rows if r["phase"] == "single"]
if loads:
    md.append(f"Single-thread phase: core 3, load average {min(l[0] for l in loads):.0f}-{max(l[1] for l in loads):.0f} over the run, "
              f"reps = {rows[0]['reps']}, {rows[0]['n_queries']} queries per pass, git {rows[0]['git_sha']}.\n")
md.append(table("single", names("single", "f32:"), "f32 index, AG News 120k, per-query calls from Python (QPS = queries per second)"))
md.append(table("single", names("single", "int8:"), "int8 index"))
if any(r["phase"] == "t4" for r in rows):
    md.append(table("t4", names("t4", "f32:") + names("t4", "int8:"), "R8: batch mode on cores 4-7 (process pinned to 4 cores)"))
open("results/ladder_agnews.md", "w").write("\n".join(md))
print("\n".join(md))


# --- compact table for PERF_LOG.md: the final ladder, f32 then int8 (verdicts are written by hand next to it) ----
def compact(prefix, picks):
    out = ["| rung | what changed | QPS ef=32 median [min-max] | x prev (per rep) | QPS ef=128 median [min-max] | x prev (per rep) |", "|---|---|---|---|---|---|"]
    for v, label in picks:
        a, b = by.get(("single", f"{prefix}:{v}", 32)), by.get(("single", f"{prefix}:{v}", 128))
        if a is None:
            continue
        out.append(f"| {label} | {a['desc']} | {cell(a).replace(' | ', ' | ', 1)} | {cell(b)} |")
    return "\n".join(out)


f32 = [("R0_numba", "R0"), ("R1_naive", "R1"), ("R2_heaps", "R2"), ("R3_visited16", "R3"), ("R4_simd", "R4"),
       ("R5_prefetch1", "R5.1"), ("R5_prefetch2", "R5.2"), ("R5_prefetch3", "R5.3"), ("R5_prefetch4", "R5.4"),
       ("R5_prefetch5", "R5.5"), ("R5_prefetch6", "R5.6"), ("A_pf4_int64_tags", "ablation"), ("R5_best_avx2", "R5 best (= 5.4)"),
       ("S_best_scalar", "scalar + best"), ("api_numba", "API numba"), ("api_cpp", "API cpp"),
       ("R7_batch_numba", "R7 numba"), ("R7_batch_cpp", "R7 cpp"), ("HNSW_NATIVE", "native")]
i8 = [("R0_numba", "R0"), ("R3_visited16", "R3"), ("R4_simd", "R4"), ("R5_prefetch1", "R5.1"), ("R5_prefetch2", "R5.2"),
      ("R5_prefetch3", "R5.3"), ("R5_prefetch4", "R5.4"), ("R5_prefetch5", "R5.5"), ("R5_prefetch6", "R5.6"),
      ("A_pf4_int64_tags", "ablation"), ("R5_best_avx2", "R5 best"), ("S_best_scalar", "scalar + best")]
if __name__ == "__main__":
    print("\nCOMPACT f32\n" + compact("f32", f32) + "\n\nCOMPACT int8\n" + compact("int8", i8))
