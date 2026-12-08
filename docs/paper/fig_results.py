#!/usr/bin/env python3
"""Fig. 2 of the paper: the four result panels of scripts/figures.py in one row.

    python3 docs/paper/fig_results.py     # writes docs/paper/fig_results.pdf

Same data and the same loaders as scripts/figures.py (two 6-node jobs and the
InfiniBand counter job); only the layout and panel (d) differ: (d) plots counted
against measured bytes instead of paired bars.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from figures import STYLE, best_lib, human, load, load_ib  # noqa: E402
from internode import seq_halving, seq_product, traffic  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BENCH = [os.path.join(ROOT, "results", f) for f in ("s3_6n_job31618.txt", "s3_6n_job31621.txt")]
IB = os.path.join(ROOT, "results", "ibcount_job31625.txt")
N, SIZE = 6, 64 * 2 ** 20


def style(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=6.5, length=0, pad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#898781")


def line(ax, xs, ys, alg, ms=3.6):
    label, col, mk = STYLE[alg]
    ax.plot(xs, ys, color=col, marker=mk, markersize=ms, linewidth=1.2, label=label,
            markeredgecolor="white", markeredgewidth=0.4)


def fmt(ax, axis, ticks, f=lambda v: f"{v:g}"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f(v)))


def panel_a(ax, data, n=20):
    sizes = sorted(b for (NN, nn, b) in data if NN == N and nn == n)
    for alg in ("native", "native-8", "multilane", "halving-rr", "product", "product-g512k"):
        pts = [(b, data[(N, n, b)][alg] / best_lib(data[(N, n, b)]))
               for b in sizes if alg in data[(N, n, b)]]
        line(ax, *zip(*pts), alg)
    ax.axhline(1.0, color=INK, linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    fmt(ax, "x", [16, 1024, 65536, 2 ** 26], lambda v: human(v).replace(" ", ""))
    fmt(ax, "y", [0.5, 1, 2, 4, 8, 16, 32])
    ax.set_xlabel("vector size", labelpad=1)
    ax.set_ylabel("time / best Intel", labelpad=1)


def panel_b(ax, data):
    ns = sorted(nn for (NN, nn, b) in data if NN == N and b == SIZE)
    for alg in ("multilane", "halving-rr", "product", "product-g512k"):
        pts = [(nn, best_lib(data[(N, nn, SIZE)]) / data[(N, nn, SIZE)][alg])
               for nn in ns if alg in data[(N, nn, SIZE)]]
        line(ax, *zip(*pts), alg)
    ax.axhline(1.0, color=INK, linewidth=0.8)
    ax.set_xticks(ns)
    ax.set_ylim(0.15, 1.5)
    ax.set_xlabel("ranks per node", labelpad=1)
    ax.set_ylabel("speedup vs. best Intel", labelpad=1)


def panel_c(ax, nmax=20):
    ns = list(range(1, nmax + 1))
    rows = {"halving-blk": [], "halving-rr": [], "product": []}
    for n in ns:
        p = N * n
        rows["halving-blk"].append(sum(r[2] for r in traffic(seq_halving(p), N, n, "blk")))
        rows["halving-rr"].append(sum(r[2] for r in traffic(seq_halving(p), N, n, "rr")))
        rows["product"].append(sum(r[2] for r in traffic(seq_product(p, N), N, n, "rr")))
    for alg, ys in rows.items():
        line(ax, ns, ys, alg, ms=2.8)
    ax.set_yscale("log")
    ax.set_ylim(3.0, 140)
    fmt(ax, "y", [5, 10, 20, 50, 100])
    ax.set_xticks([1, 4, 8, 12, 17, 20])
    ax.text(10.5, 4.55, "product = bound N-1 = 5", fontsize=6.5, color=MUTED, ha="center", va="top")
    ax.set_xlabel("ranks per node", labelpad=1)
    ax.set_ylabel("inter-node blocks", labelpad=1)


def panel_d(ax, ib):
    mk = {"halving-blk": "s", "halving-rr": "^", "product": "D", "multilane": "v"}
    col = {a: STYLE[a][1] for a in mk}
    ax.plot([15, 900], [15, 900], color=INK, linewidth=0.8, zorder=1)
    for lay, alg, meas, cnt in ib:
        ax.scatter(cnt / 2 ** 20, meas / 2 ** 20, marker=mk[alg], s=24 if lay == "6x20" else 16,
                   facecolor=col[alg] if lay == "6x20" else "white", edgecolor=col[alg],
                   linewidth=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 900)
    ax.set_ylim(15, 900)
    fmt(ax, "x", [20, 50, 100, 200, 500])
    fmt(ax, "y", [20, 50, 100, 200, 500])
    ratios = [m / c for _, _, m, c in ib]
    ax.text(0.04, 0.96, f"measured / model\n{min(ratios):.2f}-{max(ratios):.2f}",
            transform=ax.transAxes, fontsize=6.5, va="top", color=MUTED)
    ax.text(0.97, 0.04, "filled: 6x20\nopen: 6x17", transform=ax.transAxes, fontsize=6.5,
            va="bottom", ha="right", color=MUTED)
    ax.text(36, 27, "product,\nmulti-lane", fontsize=6.5, color=MUTED, ha="left", va="center")
    ax.set_xlabel("model (MiB per node, call)", labelpad=1)
    ax.set_ylabel("IB counter (MiB)", labelpad=1)


def main():
    data = load(BENCH)
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.78))
    panel_a(axes[0], data)
    panel_b(axes[1], data)
    panel_c(axes[2])
    panel_d(axes[3], load_ib(IB))
    for ax, t in zip(axes, "abcd"):
        style(ax)
        ax.text(-0.02, 1.03, f"({t})", transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right", va="bottom")
    seen = {}
    for ax in axes[:3]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=7, frameon=False,
               fontsize=6.5, handlelength=1.8, columnspacing=1.0, handletextpad=0.4,
               bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    out = os.path.join(HERE, "fig_results.pdf")
    fig.savefig(out)
    fig.savefig(out[:-4] + ".png", dpi=250)
    print("wrote", out)


if __name__ == "__main__":
    main()
