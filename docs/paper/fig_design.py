#!/usr/bin/env python3
"""Fig. 1 of the paper: rank numbering and per-round inter-node traffic.

    python3 docs/paper/fig_design.py      # writes docs/paper/fig_design.pdf

(a) schematic, 2 nodes x 4 ranks, skips 8 4 2 1, block vs round-robin numbering.
(b) blocks per process and round at 7 x 20, split into intra- and inter-node,
    computed with scripts/internode.py (the same model as results/internode.csv).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
from internode import seq_halving, seq_product, traffic  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_BLK, C_RR, C_PROD = "#eda100", "#eb6834", "#1baf7a"
CROSS, LOCAL = "#d03b2a", "#1baf7a"


def arrow(ax, a, b, color, lw, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=6, color=color, linewidth=lw, linestyle=ls,
                                 shrinkA=5.5, shrinkB=5.5, zorder=2))


def nodes(ax, y, labels, show_names):
    """two node boxes side by side; returns {rank: (x, y)}"""
    pos = {}
    for k, (x0, ranks) in enumerate(((0.2, labels[0]), (5.2, labels[1]))):
        ax.add_patch(FancyBboxPatch((x0, y - 0.5), 4.2, 1.0,
                                    boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc="#f4f3ef", ec="#898781", lw=0.6, zorder=1))
        if show_names:
            ax.text(x0 + 2.1, y - 0.65, f"node {'AB'[k]}", ha="center", va="top",
                    color=MUTED, fontsize=6.5)
        for i, r in enumerate(ranks):
            pos[r] = (x0 + 0.6 + i * 1.0, y)
    xs, ys = zip(*pos.values())
    ax.scatter(xs, ys, s=62, facecolor="white", edgecolor=INK, linewidth=0.6, zorder=3)
    for r, (x, yy) in pos.items():
        ax.text(x, yy, str(r), ha="center", va="center", zorder=4, fontsize=6.5)
    return pos


def panel_a(ax):
    ax.set_xlim(0, 9.6)
    ax.set_ylim(-0.75, 8.3)
    ax.axis("off")
    # block numbering: round 1 (skip 4) pairs every rank with the other node
    ax.text(0.75, 8.1, "block numbering, rank = node$\\cdot$n + local: skip 4 crosses",
            fontsize=7, va="top")
    p = nodes(ax, 5.35, ([0, 1, 2, 3], [4, 5, 6, 7]), True)
    for r in range(4):
        (x1, y1), (x2, y2) = p[r], p[r + 4]
        arrow(ax, (x1, y1), (x2, y2), CROSS, 1.3, rad=-0.25)
    # round-robin numbering: skips 4 and 2 are multiples of N = 2
    ax.text(0.75, 3.85, "round-robin, rank = local$\\cdot$N + node: skip 4 stays inside",
            fontsize=7, va="top")
    p = nodes(ax, 1.0, ([0, 2, 4, 6], [1, 3, 5, 7]), False)
    for a, b in ((0, 4), (2, 6), (1, 5), (3, 7)):
        arrow(ax, p[a], p[b], LOCAL, 1.3, rad=-0.6)
    arrow(ax, p[6], p[7], CROSS, 0.8, rad=0.3, ls=(0, (2, 1.5)))


def panel_b(ax):
    N, n = 7, 20
    p = N * n
    cfg = [("halving, block", seq_halving(p), "blk", C_BLK),
           ("halving, round-robin", seq_halving(p), "rr", C_RR),
           ("product, round-robin", seq_product(p, N), "rr", C_PROD)]
    w = 0.27
    for j, (name, s, numb, col) in enumerate(cfg):
        rows = traffic(s, N, n, numb)  # (skip, blocks, inter) per round
        xs = [i + (j - 1) * w for i in range(len(rows))]
        inter = [r[2] for r in rows]
        intra = [r[1] - r[2] for r in rows]
        tot = sum(inter)
        ax.bar(xs, inter, w * 0.92, color=col, label=f"{name}: {tot:g} of {p - 1} cross")
        ax.bar(xs, intra, w * 0.92, bottom=inter, color=col, alpha=0.28, linewidth=0)
    sh, sp = seq_halving(p), seq_product(p, N)
    ax.set_xticks(range(len(sh) - 1))
    ax.set_xticklabels([f"{a}\n{b}" for a, b in zip(sh[1:], sp[1:])], fontsize=6.5, color=MUTED)
    ax.text(-0.75, -9.2, "halving\nproduct", ha="right", va="top", fontsize=6.5, color=MUTED,
            clip_on=False)
    ax.set_xlim(-0.6, len(sh) - 1.45)
    ax.set_ylim(0, 74)
    ax.set_ylabel("blocks per process", fontsize=7)
    ax.set_xlabel("skip in rounds 1-8 (7 nodes x 20 ranks, p = 140)", fontsize=7, labelpad=2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=6.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#898781")
    leg = ax.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1.2,
                    title="solid: inter-node, light: intra-node", title_fontsize=6.5)
    leg._legend_box.align = "left"


def main():
    fig = plt.figure(figsize=(7.16, 1.42))
    ax_a = fig.add_axes([0.012, 0.0, 0.405, 1.0])
    ax_b = fig.add_axes([0.505, 0.255, 0.49, 0.72])
    panel_a(ax_a)
    panel_b(ax_b)
    fig.text(0.005, 0.965, "(a)", fontsize=7, fontweight="bold", va="top")
    fig.text(0.432, 0.965, "(b)", fontsize=7, fontweight="bold", va="top")
    out = os.path.join(HERE, "fig_design.pdf")
    fig.savefig(out)
    fig.savefig(out[:-4] + ".png", dpi=250)
    print("wrote", out)


if __name__ == "__main__":
    main()
