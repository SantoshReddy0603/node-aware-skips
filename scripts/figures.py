#!/usr/bin/env python3
"""
Four-panel results figure for the paper, from the stage-3 benchmark files.

    python3 scripts/figures.py --bench results/s3_6n_job31618.txt results/s3_6n_job31621.txt \
        --ib results/ibcount_job31625.txt --out figures/results.png

(a) time relative to the best library algorithm against vector size, at N x 20
(b) speedup over the best library algorithm against ranks per node, at one size
(c) inter-node blocks per process and phase against ranks per node (computed)
(d) inter-node bytes counted by the benchmark against the InfiniBand counters

"Best library" is the faster of Intel MPI's default MPI_Allreduce and its forced
ring (I_MPI_ADJUST_ALLREDUCE=8) at each point. With several benchmark files the
per-file medians are averaged.
"""
import argparse
import csv
import io
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from internode import seq_halving, seq_product, traffic  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# one color and marker per entity, the same in every panel
STYLE = {
    "native": ("library default", "#52514e", "o"),
    "native-8": ("library ring", "#a3a19b", "x"),
    "multilane": ("multi-lane", "#6250d6", "v"),
    "halving-rr": ("halving skips, rr", "#eb6834", "^"),
    "halving-blk": ("halving skips, blk", "#eda100", "s"),
    "product": ("product skips", "#1baf7a", "D"),
    "product-g512k": ("product, 512 KiB seg.", "#2a78d6", "P"),
}


def load(paths):
    """{(N, n, bytes): {alg: mean of per-file medians in seconds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for path in paths:
        lines = [l[4:] for l in open(path) if l.startswith("CSV,")]
        if not lines:
            continue
        header = lines[0]
        for r in csv.DictReader(io.StringIO(header + "".join(l for l in lines if l != header))):
            if r["ok"] == "1":
                acc[(int(r["nodes"]), int(r["ppn"]), int(r["bytes"]))][r["alg"]].append(
                    float(r["median_s"]))
    return {k: {a: statistics.mean(v) for a, v in d.items()} for k, d in acc.items()}


def best_lib(d):
    return min(d[a] for a in ("native", "native-8") if a in d)


def human(b):
    for unit, f in (("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if b >= f:
            return f"{b / f:g} {unit}"
    return f"{int(b)} B"


def style_axis(ax):
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#898781")


def line(ax, xs, ys, alg, **kw):
    label, col, mk = STYLE[alg]
    ax.plot(xs, ys, color=col, marker=mk, markersize=4.5, linewidth=1.6, label=label,
            markeredgecolor="white", markeredgewidth=0.6, **kw)


def panel_a(ax, data, N, n):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    sizes = sorted(b for (NN, nn, b) in data if NN == N and nn == n)
    for alg in ("native", "native-8", "multilane", "halving-rr", "product", "product-g512k"):
        pts = [(b, data[(N, n, b)][alg] / best_lib(data[(N, n, b)]))
               for b in sizes if alg in data[(N, n, b)]]
        if pts:
            line(ax, *zip(*pts), alg)
    ax.axhline(1.0, color=INK, linewidth=0.9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([16, 1024, 65536, 2 ** 22, 2 ** 26]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: human(v)))
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("vector size", fontsize=8, color=INK)
    ax.set_ylabel("time / best library time", fontsize=8, color=INK)
    ax.set_title(f"(a) {N} nodes x {n} ranks: below 1 beats the library", fontsize=8.5,
                 color=INK, loc="left")


def panel_b(ax, data, N, size):
    ns = sorted(nn for (NN, nn, b) in data if NN == N and b == size)
    for alg in ("multilane", "halving-rr", "product", "product-g512k"):
        pts = [(nn, best_lib(data[(N, nn, size)]) / data[(N, nn, size)][alg])
               for nn in ns if alg in data[(N, nn, size)]]
        if pts:
            line(ax, *zip(*pts), alg)
    ax.axhline(1.0, color=INK, linewidth=0.9)
    ax.set_xticks(ns)
    ax.set_xlabel("ranks per node", fontsize=8, color=INK)
    ax.set_ylabel("speedup over best library", fontsize=8, color=INK)
    ax.set_title(f"(b) {N} nodes, {human(size)}: above 1 beats the library", fontsize=8.5,
                 color=INK, loc="left")


def panel_c(ax, N, nmax=20):
    ns = list(range(1, nmax + 1))
    rows = {"halving-blk": [], "halving-rr": [], "product": []}
    for n in ns:
        p = N * n
        rows["halving-blk"].append(sum(r[2] for r in traffic(seq_halving(p), N, n, "blk")))
        rows["halving-rr"].append(sum(r[2] for r in traffic(seq_halving(p), N, n, "rr")))
        rows["product"].append(sum(r[2] for r in traffic(seq_product(p, N), N, n, "rr")))
    for alg, ys in rows.items():
        label, col, _ = STYLE[alg]
        ax.plot(ns, ys, color=col, linewidth=1.6, label=label, marker=STYLE[alg][2],
                markersize=3.5, markeredgecolor="white", markeredgewidth=0.5)
    ax.plot(ns, [N - 1] * len(ns), color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(nmax / 2 + 0.5, (N - 1) * 0.9, f"product skips = lower bound N-1 = {N - 1}",
            fontsize=7, color=MUTED, ha="center", va="top")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_yscale("log")
    ax.set_ylim((N - 1) * 0.7, (N * nmax) * 1.15)
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([1, 4, 8, 12, 17, 20])
    ax.set_xlabel("ranks per node", fontsize=8, color=INK)
    ax.set_ylabel("inter-node blocks per process", fontsize=8, color=INK)
    ax.set_title(f"(c) {N} nodes: blocks that leave the node (of p-1)", fontsize=8.5,
                 color=INK, loc="left")


def load_ib(path):
    """[(layout, alg, measured bytes per call and node, counted bytes per call and node)]"""
    rows = [l.strip().split(",") for l in open(path) if l.startswith("IB,")]
    calls = 25
    out, native = [], {}
    for r in rows:
        lay, alg, delta, idle = r[1], r[2], float(r[3]), float(r[4])
        N, n = (int(x) for x in lay.split("x"))
        csvf = r[6:]  # CSV,alg,p,nodes,ppn,elems,bytes,reps,median,min,mean,inter,intra,...
        inter_rank = float(csvf[11]) if len(csvf) > 11 else 0.0
        net = max(delta - idle, 0.0)
        if alg == "native":
            native[lay] = net / (calls + 1)
            continue
        counted = inter_rank * n
        if alg == "multilane":  # not counted by the benchmark: (N-1)/N of the vector per phase
            counted = 2 * (N - 1) / N * float(csvf[6])
        out.append((lay, alg, (net - native.get(lay, 0.0)) / calls / N, counted))
    return out


def panel_d(ax, ib):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    names = {"halving-blk": "halving, blk", "halving-rr": "halving, rr", "product": "product",
             "multilane": "multi-lane"}
    ib = list(reversed(ib))  # first row on top
    y = list(range(len(ib)))
    h = 0.38
    cnt = [c / 2 ** 20 for _, _, _, c in ib]
    meas = [m / 2 ** 20 for _, _, m, _ in ib]
    ax.barh([v + h / 2 + 0.01 for v in y], cnt, h, color="#a3a19b", label="counted (model)")
    ax.barh([v - h / 2 - 0.01 for v in y], meas, h, color="#2a78d6",
            label="measured (IB counter)")
    for v, m, c in zip(y, meas, cnt):
        ax.text(max(m, c) * 1.06, v, f"{m / c:.2f}x", fontsize=6.5, color=MUTED,
                va="center", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lay}  {names.get(alg, alg)}" for lay, alg, _, _ in ib], fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(15, 1500)
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MiB sent off-node per node and call", fontsize=8, color=INK)
    ax.set_title("(d) inter-node bytes at 16 MiB", fontsize=8.5,
                 color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", nargs="+", required=True)
    ap.add_argument("--ib")
    ap.add_argument("--nodes", type=int, default=6)
    ap.add_argument("--size", type=int, default=67108864)
    ap.add_argument("--out", default="figures/results.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load(args.bench)
    N = args.nodes
    nfull = max(nn for (NN, nn, _) in data if NN == N)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    panel_a(axes[0][0], data, N, nfull)
    panel_b(axes[0][1], data, N, args.size)
    panel_c(axes[1][0], N)
    if args.ib and os.path.exists(args.ib):
        panel_d(axes[1][1], load_ib(args.ib))
    else:
        axes[1][1].set_visible(False)
    for ax in axes.flat:
        style_axis(ax)
    axes[1][1].grid(axis="y", visible=False)
    # one legend for the algorithm entities of panels a-c
    seen = {}
    for ax in (axes[0][0], axes[0][1], axes[1][0]):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, frameon=False,
               fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.2, w_pad=1.0)
    fig.savefig(args.out, dpi=300, facecolor="white")
    if args.out.endswith(".png"):
        fig.savefig(args.out[:-4] + ".pdf", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
