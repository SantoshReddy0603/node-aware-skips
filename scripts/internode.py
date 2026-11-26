#!/usr/bin/env python3
"""
Intra-node and inter-node traffic of the circulant-graph reduce-scatter for a
given skip sequence and rank numbering. Needs no MPI.

    python3 scripts/internode.py                      table for the default layouts
    python3 scripts/internode.py 8x20 5x20 --plot figures/internode.png
    python3 scripts/internode.py 8x20 --rounds        per-round breakdown
    python3 scripts/internode.py 8x20 --dp --bytes 8388608

Blocks are counted per process and per phase (the allgather repeats the same
rounds backwards, so an allreduce moves twice as much).

Numberings
    blk  rank = node * n + local   consecutive ranks share a node
    rr   rank = local * N + node   ranks N apart share a node
"""
import argparse
import math
import sys


def halving(v):
    out = []
    while v > 1:
        v = (v + 1) // 2
        out.append(v)
    return out


def seq_halving(p, N=1):
    return [p] + halving(p)


def seq_pow2(p, N=1):
    s = [p]
    while s[-1] > 1:
        v = 1
        while 2 * v < s[-1]:
            v *= 2
        s.append(v)
    return s


def seq_product(p, N):
    n = p // N
    return [p] + [N * v for v in halving(n)] + halving(N)


def valid(s, p):
    if s[0] != p or s[-1] != 1:
        return False
    return all(a > b and a <= 2 * b for a, b in zip(s, s[1:]))


def node_of(v, N, n, numbering):
    return v // n if numbering == "blk" else v % N


def traffic(s, N, n, numbering):
    """Per round: (skip, blocks sent, average inter-node blocks per process)."""
    p = N * n
    rows = []
    for sp, sk in zip(s, s[1:]):
        crossing = sum(
            node_of(r, N, n, numbering) != node_of((r + sk) % p, N, n, numbering)
            for r in range(p)
        )
        rows.append((sk, sp - sk, (sp - sk) * crossing / p))
    return rows


def dp_skips(N, n, nbytes, a_in, b_in, a_out, b_out, gamma, share):
    """
    Cheapest valid sequence under rr numbering for an allreduce of nbytes.
    A round with skip s is intra-node for every process when N divides s and
    inter-node for every process otherwise. Round cost (both phases):
        2 * alpha + (2 * beta + gamma) * bytes moved
    with the inter-node beta multiplied by the processes sharing the adapter.
    """
    p = N * n
    blk = nbytes / p
    best = [0.0] * (p + 1)
    nxt = [0] * (p + 1)
    for s in range(2, p + 1):
        best[s] = math.inf
        for t in range((s + 1) // 2, s):
            inter = t % N != 0
            a = a_out if inter else a_in
            b = b_out * share if inter else b_in
            c = 2 * a + (2 * b + gamma) * (s - t) * blk + best[t]
            if c < best[s]:
                best[s], nxt[s] = c, t
    seq = [p]
    while seq[-1] > 1:
        seq.append(nxt[seq[-1]])
    return seq, best[p]


def model_cost(s, N, n, nbytes, a_in, b_in, a_out, b_out, gamma, share):
    blk = nbytes / (N * n)
    c = 0.0
    for sp, sk in zip(s, s[1:]):
        inter = sk % N != 0
        a = a_out if inter else a_in
        b = b_out * share if inter else b_in
        c += 2 * a + (2 * b + gamma) * (sp - sk) * blk
    return c


def cases(N, n):
    p = N * n
    return [
        ("halving", "blk", seq_halving(p)),
        ("halving", "rr", seq_halving(p)),
        ("pow2", "blk", seq_pow2(p)),
        ("product", "rr", seq_product(p, N)),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="*", default=["8x20", "5x20", "7x20", "8x17", "8x10", "8x4"])
    ap.add_argument("--rounds", action="store_true", help="per-round breakdown")
    ap.add_argument("--csv", help="write the summary table to this file")
    ap.add_argument("--plot", help="write a bar chart of inter-node blocks per round")
    ap.add_argument("--dp", action="store_true", help="also choose skips with the cost model")
    ap.add_argument("--bytes", type=float, default=8 * 2 ** 20, help="vector size for --dp")
    ap.add_argument("--alpha-intra", type=float, default=0.3e-6)
    ap.add_argument("--beta-intra", type=float, default=0.15e-9)
    ap.add_argument("--alpha-inter", type=float, default=1.5e-6)
    ap.add_argument("--beta-inter", type=float, default=0.30e-9)
    ap.add_argument("--gamma", type=float, default=0.25e-9)
    ap.add_argument("--share", type=float, default=0,
                    help="processes sharing the adapter (default: ranks per node)")
    args = ap.parse_args()

    summary = []
    per_layout = {}
    for lay in args.layouts:
        N, n = (int(x) for x in lay.lower().split("x"))
        p = N * n
        todo = cases(N, n)
        if args.dp:
            share = args.share or n
            par = (args.alpha_intra, args.beta_intra, args.alpha_inter, args.beta_inter,
                   args.gamma, share)
            s, _ = dp_skips(N, n, args.bytes, *par)
            todo.append(("dp", "rr", s))
        per_layout[lay] = []
        for name, numbering, s in todo:
            if not valid(s, p):
                sys.exit(f"invalid sequence {name} for p={p}: {s}")
            rows = traffic(s, N, n, numbering)
            total = sum(r[1] for r in rows)
            inter = sum(r[2] for r in rows)
            assert total == p - 1
            summary.append((lay, name, numbering, len(rows), total, inter, s))
            per_layout[lay].append((name, numbering, rows))

    print(f"{'layout':7} {'skips':8} {'numb.':5} {'rounds':>6} {'blocks':>6} "
          f"{'inter':>7} {'share':>6} {'bound':>5}  sequence")
    for lay, name, numbering, rounds, total, inter, s in summary:
        N = int(lay.lower().split("x")[0])
        print(f"{lay:7} {name:8} {numbering:5} {rounds:6d} {total:6d} {inter:7.2f} "
              f"{100 * inter / total:5.1f}% {N - 1:5d}  {' '.join(map(str, s))}")
    print("\nblocks, inter: per process and per phase; bound: N-1, the fewest "
          "inter-node blocks any schedule can send")

    if args.dp:
        print(f"\ncost model at {args.bytes:.0f} bytes "
              f"(alpha/beta intra {args.alpha_intra:g}/{args.beta_intra:g}, "
              f"inter {args.alpha_inter:g}/{args.beta_inter:g}, gamma {args.gamma:g})")
        for lay, name, numbering, rounds, total, inter, s in summary:
            if numbering != "rr":
                continue
            N, n = (int(x) for x in lay.lower().split("x"))
            share = args.share or n
            c = model_cost(s, N, n, args.bytes, args.alpha_intra, args.beta_intra,
                           args.alpha_inter, args.beta_inter, args.gamma, share)
            print(f"  {lay:7} {name:8} {c * 1e3:9.3f} ms")

    if args.rounds:
        for lay, lst in per_layout.items():
            print(f"\n{lay}")
            for name, numbering, rows in lst:
                print(f"  {name}/{numbering}")
                for k, (sk, sent, inter) in enumerate(rows, 1):
                    print(f"    round {k}: skip {sk:4d}  sends {sent:4d}  inter-node {inter:7.2f}")

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("layout,skips,numbering,rounds,blocks,inter_blocks,sequence\n")
            for lay, name, numbering, rounds, total, inter, s in summary:
                f.write(f"{lay},{name},{numbering},{rounds},{total},{inter:.4f},"
                        f"{' '.join(map(str, s))}\n")

    if args.plot:
        plot(per_layout, args.plot)


def plot(per_layout, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#898781", "#e4e3df"
    series = [("halving", "blk", "flat halving, block numbering", "#2a78d6"),
              ("halving", "rr", "flat halving, round-robin numbering", "#eb6834"),
              ("product", "rr", "product skips", "#1baf7a")]
    lays = list(per_layout)
    fig, axes = plt.subplots(1, len(lays), figsize=(4.2 * len(lays), 3.4), sharey=True)
    if len(lays) == 1:
        axes = [axes]
    for ax, lay in zip(axes, lays):
        found = {(nm, nb): rows for nm, nb, rows in per_layout[lay]}
        maxr = max(len(found[(nm, nb)]) for nm, nb, _, _ in series)
        w = 0.26
        for i, (nm, nb, label, col) in enumerate(series):
            rows = found[(nm, nb)]
            xs = [k + 1 + (i - 1) * w for k in range(len(rows))]
            total = sum(r[2] for r in rows)
            ax.bar(xs, [r[2] for r in rows], width=w - 0.03, color=col,
                   label=f"{label} ({total:.1f})" if len(lays) == 1 else label)
            ax.text(0.97, 0.93 - 0.09 * i, f"{total:.1f}", color=ink, fontsize=9,
                    ha="right", va="top", transform=ax.transAxes)
            ax.plot([0.80], [0.905 - 0.09 * i], marker="s", color=col, markersize=6,
                    transform=ax.transAxes, clip_on=False)
        ax.text(0.97, 1.0, "total per process", color=muted, fontsize=8, ha="right",
                va="top", transform=ax.transAxes)
        N, n = lay.lower().split("x")
        ax.set_title(f"{N} nodes x {n} ranks", fontsize=10, color=ink, loc="left")
        ax.set_xticks(range(1, maxr + 1))
        ax.set_xlabel("round", color=ink, fontsize=9)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(muted)
    axes[0].set_ylabel("inter-node blocks sent per process", color=ink, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
