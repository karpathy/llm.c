"""
Figures and summary tables for the T4 (bf16 matmuls) part.
Reads the group results in results/ (made with the g13_*.sh scripts, see README_T4.md)
and writes results/figures/t4_*.png and results/t4_summary.md.

usage: python scripts/t4_plots.py [results_dir]
"""

import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# bench labels, in the order of the figures
MODES = ["fp32", "tf32", "bf16"]
# one fixed color per mode, the same in every figure
MODE_COLOR = {"fp32": "#257de0", "tf32": "#f47230", "bf16": "#00b894"}
# a marker shape per mode too, the val points overlap
MODE_MARKER = {"fp32": "o", "tf32": "s", "bf16": "^"}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# the 4 gemms of one layer, in launch order: name, N (out channels), K (in channels)
GEMMS = [("qkv", 2304, 768), ("attproj", 768, 768), ("fc", 3072, 768), ("fcproj", 768, 3072)]
BT = 4 * 1024
# limit of the loss check in bf16 mode, same as k_loss in test_gpt2_fp32.cu
K_LOSS = 24.0


def style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def read_lines(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read().splitlines()


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


# results/bench.csv from g13_bench.sh, one row per run
def parse_bench(results):
    path = os.path.join(results, "bench.csv")
    if not os.path.exists(path):
        return {}
    runs = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            runs.setdefault(r["label"], []).append(r)
    return runs


# -o log of the trainer: "s:<step> trl:<loss>" and "s:<step> tel:<loss>"
def parse_loss_log(path):
    lines = read_lines(path)
    if lines is None:
        return None
    train, val = {}, {}
    for line in lines:
        m = re.match(r"s:(\d+) (trl|tel):([\d.]+)", line)
        if m:
            d = train if m.group(2) == "trl" else val
            d[int(m.group(1))] = float(m.group(3))
    return {"train": sorted(train.items()), "val": sorted(val.items())}


# results/nsys/<label>_kern_sum_1step.csv from g13_nsys.sh: one training step
def parse_nsys(results, mode):
    path = os.path.join(results, "nsys", "%s_kern_sum_1step.csv" % mode)
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((r["Name"], float(r["Total Time (ns)"]), int(r["Instances"])))
    return rows


# ncu text output: one block per kernel with Duration and dram bytes
def parse_ncu_text(path):
    lines = read_lines(path)
    if lines is None:
        return None
    time_unit = {"ns": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0, "s": 1e3, "second": 1e3}
    byte_unit = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3}
    kernels = []
    for line in lines:
        if ", Context" in line and "==PROF==" not in line:
            kernels.append({"name": line.strip().split("(")[0].split(" ")[0]})
            continue
        if not kernels:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        value = parts[-1].replace(",", "")
        unit = parts[-2]
        if parts[0] == "Duration" and unit in time_unit:
            kernels[-1]["ms"] = float(value) * time_unit[unit]
        elif parts[0] == "dram__bytes_read.sum" and unit in byte_unit:
            kernels[-1]["read_mb"] = float(value) * byte_unit[unit]
        elif parts[0] == "dram__bytes_write.sum" and unit in byte_unit:
            kernels[-1]["write_mb"] = float(value) * byte_unit[unit]
    return kernels


# results/ncu/<label>.csv from g13_ncu.sh (details page): a few metrics of the first kernel
def parse_ncu_csv(path):
    if not os.path.exists(path):
        return None
    wanted = {("GPU Speed Of Light Throughput", "Duration"): "duration",
              ("GPU Speed Of Light Throughput", "Compute (SM) Throughput"): "sm_pct",
              ("GPU Speed Of Light Throughput", "DRAM Throughput"): "dram_pct",
              ("Memory Workload Analysis", "Memory Throughput"): "dram_rate"}
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["ID"] != "0":
                continue
            key = wanted.get((r["Section Name"], r["Metric Name"]))
            if key and key not in out:
                out[key] = (float(r["Metric Value"].replace(",", "")), r["Metric Unit"])
            out.setdefault("name", r["Kernel Name"])
            out.setdefault("grid", r["Grid Size"])
            out.setdefault("block", r["Block Size"])
    return out


# bf16 test output: relative error in units of u per check
def parse_test(path):
    lines = read_lines(path)
    if lines is None:
        return None
    checks, losses = [], []
    for line in lines:
        m = re.match(r"(\S+)\s+n=\s*\d+ .*\|\s+([\d.]+) u \(limit\s+([\d.]+) u\) (OK|NOT OK)", line)
        if m:
            checks.append((m.group(1), float(m.group(2)), float(m.group(3)), m.group(4) == "OK"))
        m = re.search(r"(?:loss ok at step|LOSS MISMATCH AT STEP) (\d+): [\d.]+ [\d.]+ \(([\d.]+) u\)", line)
        if m:
            losses.append((int(m.group(1)), float(m.group(2))))
    return {"checks": checks, "losses": losses}


def fig_perf(results, out, summary):
    bench = parse_bench(results)
    names = [m for m in MODES if m in bench]
    if not names:
        print("skip fig_perf: no fp32/tf32/bf16 rows in bench.csv")
        return
    ms = {m: mean([float(r["mean_ms"]) for r in bench[m]]) for m in names}
    ms_std = {m: std([float(r["mean_ms"]) for r in bench[m]]) for m in names}
    tok = {m: mean([float(r["tok_per_s"]) for r in bench[m]]) for m in names}
    colors = [MODE_COLOR[m] for m in names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, values, title, fmt in [(ax1, ms, "Time per training step (ms)", "%.1f"),
                                   (ax2, tok, "Throughput (tokens/s)", "%.0f")]:
        bars = ax.bar([m.upper() for m in names], [values[m] for m in names], color=colors, width=0.6)
        for b, m in zip(bars, names):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt % values[m],
                    ha="center", va="bottom", color=TEXT, fontsize=9)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(out, "t4_perf.png"))
    plt.close(fig)
    summary.append("## Performance (g13_bench.sh: mean of steps 4-74, mean over runs)\n")
    summary.append("| mode | runs | ms/step | std over runs | tokens/s | vs fp32 | vs tf32 | llmc_mem MiB | gpu_mem MiB | first val | final val (mean) | final val (min-max) |")
    summary.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in names:
        rs = bench[m]
        fv = [float(r["final_val_loss"]) for r in rs]
        s32 = "%.2fx" % (ms["fp32"] / ms[m]) if "fp32" in ms else "-"
        stf = "%.2fx" % (ms["tf32"] / ms[m]) if "tf32" in ms else "-"
        summary.append("| %s | %d | %.2f | %.3f | %.0f | %s | %s | %s | %s | %s | %.6f | %.6f-%.6f |" % (
            m, len(rs), ms[m], ms_std[m], tok[m], s32, stf, rs[0]["llmc_mem_mib"], rs[0]["gpu_mem_mib"],
            rs[0]["first_val_loss"], mean(fv), min(fv), max(fv)))
    summary.append("")


def fig_loss(results, out, summary):
    logs = {}
    for m in MODES:
        files = sorted(glob.glob(os.path.join(results, "losses", "%s_run1_*.txt" % m)))
        if files:
            logs[m] = parse_loss_log(files[-1])
    if not logs:
        print("skip fig_loss: no results/losses/<mode>_run1_*.txt files")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for m, l in logs.items():
        x, y = zip(*l["train"])
        ax1.plot(x, y, color=MODE_COLOR[m], linewidth=1.5, label=m.upper() + " train")
        if l["val"]:
            vx, vy = zip(*l["val"])
            ax1.plot(vx, vy, color=MODE_COLOR[m], linewidth=0, marker=MODE_MARKER[m], markersize=8,
                     markeredgecolor="white", markeredgewidth=1.5, label=m.upper() + " val")
    ax1.set_title("Loss per step (run 1)")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax1.legend(ncol=2, fontsize=8)
    # difference to fp32, the curves above overlap too much to see it
    if "fp32" in logs:
        ref_train = dict(logs["fp32"]["train"])
        ref_val = dict(logs["fp32"]["val"])
        ax2.axhline(0, color=TEXT2, linewidth=1)
        for m in ["tf32", "bf16"]:
            if m not in logs:
                continue
            d = [(s, v - ref_train[s]) for s, v in logs[m]["train"] if s in ref_train]
            if d:
                x, y = zip(*d)
                ax2.plot(x, y, color=MODE_COLOR[m], linewidth=1.5, label=m.upper() + " train")
                # label the largest difference, it is the first AdamW step
                s_max, d_max = max(d, key=lambda p: abs(p[1]))
                if m == "bf16":
                    ax2.annotate("step %d: %+.3f" % (s_max, d_max), (s_max, d_max), xytext=(12, -4),
                                 textcoords="offset points", color=TEXT, fontsize=8)
            d = [(s, v - ref_val[s]) for s, v in logs[m]["val"] if s in ref_val]
            if d:
                x, y = zip(*d)
                ax2.plot(x, y, color=MODE_COLOR[m], linewidth=0, marker=MODE_MARKER[m], markersize=8,
                         markeredgecolor="white", markeredgewidth=1.5, label=m.upper() + " val")
        ax2.set_title("Difference to FP32 (same data, same order)")
        ax2.set_xlabel("step")
        ax2.set_ylabel("loss - loss FP32")
        ax2.legend(ncol=2, fontsize=8)
        # largest train loss difference, for the text
        for m in ["tf32", "bf16"]:
            if m in logs:
                d = [abs(v - ref_train[s]) for s, v in logs[m]["train"] if s in ref_train]
                summary.append("- max |train loss %s - fp32| over the run: %.4f" % (m, max(d)))
        summary.append("")
    else:
        ax2.set_visible(False)
    fig.savefig(os.path.join(out, "t4_loss.png"))
    plt.close(fig)


# group the kernels of one profile into a few classes
def kernel_class(name):
    n = name.lower()
    if "matmul_forward_kernel4" in n:
        return "kernel4 (fp32 forward matmul)"
    if any(k in n for k in ["gemm", "nvjet", "cutlass", "xmma", "splitk"]):
        return "cuBLAS GEMM"
    if "convert_bf16" in n:
        return "fp32 to bf16 conversion"
    if "add_bias" in n:
        return "bias add"
    if "softmax" in n:
        return "softmax"
    if "adamw" in n:
        return "AdamW"
    return "other kernels"


CLASSES = ["kernel4 (fp32 forward matmul)", "cuBLAS GEMM", "fp32 to bf16 conversion", "bias add",
           "softmax", "AdamW", "other kernels"]
CLASS_COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def fig_breakdown(results, out, summary):
    profiles = {m: parse_nsys(results, m) for m in MODES}
    profiles = {m: p for m, p in profiles.items() if p}
    if not profiles:
        print("skip fig_breakdown: no results/nsys/<mode>_kern_sum_1step.csv files")
        return
    per_step = {}
    for m, rows in profiles.items():
        per_step[m] = {c: 0.0 for c in CLASSES}
        for name, ns, _ in rows:
            per_step[m][kernel_class(name)] += ns / 1e6
        print("%s: kernels of one training step by class:" % m)
        for name, ns, inst in sorted(rows, key=lambda r: -r[1])[:12]:
            print("  %8.2f ms %4d x  %-28s %s" % (ns / 1e6, inst, kernel_class(name), name[:60]))
    names = list(profiles)
    fig, ax = plt.subplots(figsize=(10, 0.8 + 0.7 * len(names)))
    for row, m in enumerate(names):
        left = 0.0
        for c, color in zip(CLASSES, CLASS_COLOR):
            w = per_step[m][c]
            if w <= 0:
                continue
            ax.barh(row, w, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.6)
            if w > 25:
                ax.text(left + w / 2, row, "%.0f" % w, ha="center", va="center", color="white", fontsize=8)
            left += w
        ax.text(left + 4, row, "%.0f ms" % left, va="center", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([m.upper() for m in names])
    ax.invert_yaxis()
    ax.set_xlabel("GPU kernel time of one training step (ms)")
    ax.set_title("Where the time goes (nsys, one training step)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLOR]
    ax.legend(handles, CLASSES, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.savefig(os.path.join(out, "t4_breakdown.png"))
    plt.close(fig)
    summary.append("## Kernel time of one training step (nsys, ms)\n")
    summary.append("| class | " + " | ".join(names) + " |")
    summary.append("|---|" + "---|" * len(names))
    for c in CLASSES + ["total"]:
        vals = [sum(per_step[m].values()) if c == "total" else per_step[m][c] for m in names]
        summary.append("| %s | " % c + " | ".join("%.1f" % v for v in vals) + " |")
    summary.append("")


def fig_gemm(results, out, summary):
    k4 = parse_ncu_text(os.path.join(results, "ncu", "t4_fwd4_kernel4.txt"))
    bf = parse_ncu_text(os.path.join(results, "ncu", "t4_fwd4_bf16.txt"))
    if not k4 or not bf or len(k4) < 4 or len(bf) < 4:
        print("skip fig_gemm: need 4 kernels in results/ncu/t4_fwd4_kernel4.txt and t4_fwd4_bf16.txt")
        return
    labels = [g[0] for g in GEMMS]
    x = range(len(labels))
    w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in [(ax1, "ms", "Time per GEMM (ms)"), (ax2, "mb", "DRAM traffic per GEMM (MB, read + write)")]:
        for off, ks, label, color in [(-w / 2, k4, "kernel4 (FP32, CUDA cores)", MODE_COLOR["fp32"]),
                                      (w / 2, bf, "cuBLAS BF16 (Tensor Cores)", MODE_COLOR["bf16"])]:
            vals = [k[key] if key == "ms" else k["read_mb"] + k["write_mb"] for k in ks[:4]]
            ax.bar([i + off for i in x], vals, width=w, color=color, edgecolor="white", linewidth=1.5, label=label)
        # speedup on top of the bf16 bars
        for i, a, b in zip(x, k4, bf):
            va = a["ms"] if key == "ms" else a["read_mb"] + a["write_mb"]
            vb = b["ms"] if key == "ms" else b["read_mb"] + b["write_mb"]
            ax.text(i + w / 2, vb, "%.1fx\n%s" % (va / vb, "faster" if key == "ms" else "less"),
                    ha="center", va="bottom", color=TEXT, fontsize=8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    ax1.legend(fontsize=8)
    fig.suptitle("The 4 forward GEMMs of layer 0 (ncu)", color=TEXT, fontsize=11, y=1.02)
    fig.savefig(os.path.join(out, "t4_gemm.png"))
    plt.close(fig)
    summary.append("## Forward GEMMs of layer 0 (ncu)\n")
    summary.append("| GEMM | GFLOP | kernel4 ms | kernel4 TFLOP/s | kernel4 DRAM R/W MB | bf16 ms | bf16 TFLOP/s | bf16 DRAM R/W MB | speedup |")
    summary.append("|---|---|---|---|---|---|---|---|---|")
    for (name, n, k), a, b in zip(GEMMS, k4, bf):
        gflop = 2.0 * BT * n * k / 1e9
        summary.append("| %s | %.2f | %.3f | %.1f | %.1f / %.1f | %.3f | %.1f | %.1f / %.1f | %.1fx |" % (
            name, gflop, a["ms"], gflop / a["ms"], a["read_mb"], a["write_mb"],
            b["ms"], gflop / b["ms"], b["read_mb"], b["write_mb"], a["ms"] / b["ms"]))
    summary.append("")


# the full ncu reports of the qkv gemm: speed of light numbers for the text
def qkv_table(results, summary):
    rows = []
    for label in ["k4-qkv", "bf16-qkv"]:
        r = parse_ncu_csv(os.path.join(results, "ncu", "%s.csv" % label))
        if r:
            rows.append((label, r))
    if not rows:
        print("skip qkv table: no results/ncu/k4-qkv.csv or bf16-qkv.csv")
        return
    summary.append("## qkv GEMM of layer 0, full ncu report (g13_ncu.sh)\n")
    summary.append("| report | kernel | grid x block | duration | SM throughput % | DRAM throughput % (ncu) | DRAM GB/s | DRAM MB (rate x time) |")
    summary.append("|---|---|---|---|---|---|---|---|")
    for label, r in rows:
        d, du = r.get("duration", (0, ""))
        rate, ru = r.get("dram_rate", (0, ""))
        sec = d * {"ns": 1e-9, "us": 1e-6, "usecond": 1e-6, "ms": 1e-3, "msecond": 1e-3}.get(du, 0)
        gbs = rate * {"Gbyte/s": 1.0, "Tbyte/s": 1e3, "Mbyte/s": 1e-3}.get(ru, 0)
        summary.append("| %s | %s | %s x %s | %.2f %s | %.1f | %.1f | %.0f | %.1f |" % (
            label, r.get("name", "")[:40], r.get("grid", ""), r.get("block", ""), d, du,
            r.get("sm_pct", (0, ""))[0], r.get("dram_pct", (0, ""))[0], gbs, gbs * sec * 1e3))
    summary.append("")


def fig_test(results, out, summary):
    t = parse_test(os.path.join(results, "test_bf16.txt"))
    if not t or not t["checks"]:
        print("skip fig_test: no checks in results/test_bf16.txt")
        return
    names = [c[0] for c in t["checks"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, max(4.5, 0.3 * len(names))), gridspec_kw={"width_ratios": [3, 2]})
    y = range(len(names))
    ax1.barh(list(y), [c[1] for c in t["checks"]], color=MODE_COLOR["bf16"], height=0.6, label="measured")
    ax1.plot([c[2] for c in t["checks"]], list(y), linewidth=0, marker="|", markersize=12,
             markeredgewidth=2, color=TEXT, label="limit of the test")
    ax1.set_xscale("log")
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("relative error of the tensor, in units of u = 2^-8")
    ax1.set_title("BF16 test: logits and gradients")
    ax1.grid(axis="y", visible=False)
    ax1.legend(fontsize=8, loc="upper right")
    if t["losses"]:
        sx, su = zip(*t["losses"])
        ax2.plot(sx, su, color=MODE_COLOR["bf16"], linewidth=1.5, marker="o", markersize=7,
                 markeredgecolor="white", markeredgewidth=1.5, label="measured")
        ax2.axhline(K_LOSS, color=TEXT, linewidth=1.5, label="limit of the test")
        ax2.set_ylim(0, K_LOSS * 1.15)
        ax2.set_xlabel("training step of the test")
        ax2.set_ylabel("relative error, in units of u")
        ax2.set_title("BF16 test: loss vs PyTorch reference")
        ax2.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(out, "t4_test.png"))
    plt.close(fig)
    summary.append("## BF16 test (relative error in units of u = 2^-8)\n")
    summary.append("| check | measured | limit | ok |")
    summary.append("|---|---|---|---|")
    for name, v, lim, ok in t["checks"]:
        summary.append("| %s | %.1f | %.1f | %s |" % (name, v, lim, "yes" if ok else "NO"))
    for s, v in t["losses"]:
        summary.append("| loss step %d | %.1f | %.1f | %s |" % (s, v, K_LOSS, "yes" if v <= K_LOSS else "NO"))
    summary.append("")


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = os.path.join(results, "figures")
    os.makedirs(out, exist_ok=True)
    style()
    summary = ["# T4 summary (generated by scripts/t4_plots.py)\n"]
    fig_perf(results, out, summary)
    fig_loss(results, out, summary)
    fig_breakdown(results, out, summary)
    fig_gemm(results, out, summary)
    qkv_table(results, summary)
    fig_test(results, out, summary)
    with open(os.path.join(results, "t4_summary.md"), "w") as f:
        f.write("\n".join(summary) + "\n")
    print("wrote %s/t4_*.png and %s" % (out, os.path.join(results, "t4_summary.md")))


if __name__ == "__main__":
    main()
