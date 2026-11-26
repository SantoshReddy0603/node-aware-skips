#!/usr/bin/env python3
"""
Plots from bench_allreduce output (lines starting with "CSV,").

    python3 scripts/plot.py results/bench_job.txt --layouts 7x20 5x20 4x20 \
            --out figures/bench.png
    python3 scripts/plot.py results/bench_job.txt --table
    python3 scripts/plot.py results/a.txt results/b.txt --extra product-g256k="product, 256 KiB segments"

Top row: median time against vector size. Bottom row: time relative to the
library MPI_Allreduce (below 1 is faster than the library).
"""
import argparse
import csv
import io
from collections import defaultdict

SERIES = [
    ("native", "MPI_Allreduce (library)", "#52514e", "o"),
    ("halving-blk", "flat halving, block numbering", "#2a78d6", "s"),
    ("halving-rr", "flat halving, round-robin numbering", "#eb6834", "^"),
    ("product", "product skips", "#1baf7a", "D"),
    ("multilane", "multi-lane composition", "#6250d6", "v"),
    ("native-8", "MPI_Allreduce, ring forced", "#a3a19b", "x"),
]
EXTRA_STYLE = [("#c2185b", "P"), ("#8a6d00", "*"), ("#00838f", "h")]


def load(paths):
    """Rows of several files; a later file replaces equal (layout, alg, size) rows."""
    data = defaultdict(dict)
    for path in paths:
        lines = [l[4:] for l in open(path) if l.startswith("CSV,")]
        if not lines:
            continue
        header = lines[0]
        body = [l for l in lines if l != header]
        for row in csv.DictReader(io.StringIO(header + "".join(body))):
            lay = f"{row['nodes']}x{row['ppn']}"
            data[lay].setdefault(row["alg"], {})[int(row["bytes"])] = row
    return data


def human(b):
    for unit, f in (("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if b >= f:
            return f"{b / f:g} {unit}"
    return f"{b} B"


def table(data, layouts):
    for lay in layouts:
        algs = data[lay]
        sizes = sorted(algs["native"])
        names = [a for a in algs]
        print(f"\n{lay}: median time in ms, in brackets inter-node MiB sent per rank")
        print(f"{'size':>10} " + " ".join(f"{a:>18}" for a in names))
        for b in sizes:
            cells = []
            for a in names:
                r = algs[a].get(b)
                if not r:
                    cells.append(f"{'-':>18}")
                    continue
                t = float(r["median_s"]) * 1e3
                inter = float(r["inter_bytes_per_rank"]) / 2 ** 20
                flag = "" if r["ok"] == "1" else "!"
                cells.append(f"{t:10.3f}{flag} [{inter:5.1f}]" if inter >= 0.05
                             else f"{t:10.3f}{flag}        ")
            print(f"{human(b):>10} " + " ".join(cells))


def plot(data, layouts, out, extra=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#898781", "#e4e3df"
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    fig, axes = plt.subplots(2, len(layouts), figsize=(3.9 * len(layouts), 6.2),
                             sharex=True, sharey="row", squeeze=False)
    for j, lay in enumerate(layouts):
        algs = data[lay]
        native = algs["native"]
        N, n = lay.split("x")
        series = SERIES + [(name, label, *EXTRA_STYLE[i % len(EXTRA_STYLE)])
                           for i, (name, label) in enumerate(extra)]
        for name, label, col, mk in series:
            if name not in algs:
                continue
            xs = sorted(algs[name])
            ts = [float(algs[name][b]["median_s"]) for b in xs]
            axes[0][j].plot(xs, [t * 1e3 for t in ts], color=col, marker=mk, markersize=4,
                            linewidth=1.6, label=label)
            if name != "native":
                axes[1][j].plot(xs, [t / float(native[b]["median_s"]) for t, b in zip(ts, xs)],
                                color=col, marker=mk, markersize=4, linewidth=1.6)
        axes[1][j].axhline(1.0, color="#52514e", linewidth=1.2)
        axes[0][j].set_title(f"{N} nodes x {n} rank{'s' if n != '1' else ''}", fontsize=10,
                             color=ink, loc="left")
        axes[0][j].set_yscale("log")
        axes[1][j].set_yscale("log", base=2)
        axes[1][j].yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
        axes[1][j].yaxis.set_minor_locator(NullLocator())
        axes[1][j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axes[1][j].set_xlabel("vector size", fontsize=9, color=ink)
        for ax in (axes[0][j], axes[1][j]):
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator([8, 512, 32768, 2 ** 21, 2 ** 24]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: human(int(v))))
            ax.grid(color=grid, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(colors=muted, labelsize=8, length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(muted)
    axes[0][0].set_ylabel("median time (ms)", fontsize=9, color=ink)
    axes[1][0].set_ylabel("time / library time", fontsize=9, color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
               fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="more series as alg=label, e.g. product-g256k='product, 256 KiB segments'")
    ap.add_argument("--layouts", nargs="*")
    ap.add_argument("--out", default="figures/bench.png")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    data = load(args.files)
    extra = [tuple(e.split("=", 1)) if "=" in e else (e, e) for e in args.extra]
    layouts = args.layouts or list(data)
    if args.table:
        table(data, layouts)
    else:
        plot(data, layouts, args.out, extra)


if __name__ == "__main__":
    main()
