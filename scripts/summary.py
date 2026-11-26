#!/usr/bin/env python3
"""
Tables for the report from bench_allreduce output.

For each layout and size: the library default, Intel's ring (native-8), the
circulant allreduce with halving and product skips, and the ratio of the best
library time to product skips (above 1: product is faster). With two or more
files for the same rows (repeated jobs), the median of the per-job medians is
used and the spread between jobs is printed.

    python3 scripts/summary.py results/s3_7n_job*.txt results/s3_5n_job*.txt
    python3 scripts/summary.py results/s3_*.txt --sizes 262144 16777216 67108864 --md
"""
import argparse
import csv
import io
import statistics
from collections import defaultdict

COLS = [("native", "default"), ("native-8", "ring"), ("multilane", "multi-lane"),
        ("halving-rr", "halving rr"), ("product-rot", "product, copies"),
        ("product", "product"), ("product-g512k", "product 512K seg")]


def load(paths):
    """{(layout, bytes): {alg: [median per file]}}"""
    data = defaultdict(lambda: defaultdict(list))
    for path in paths:
        lines = [l[4:] for l in open(path) if l.startswith("CSV,")]
        if not lines:
            continue
        header = lines[0]
        for r in csv.DictReader(io.StringIO(header + "".join(l for l in lines if l != header))):
            if r["ok"] != "1":
                continue
            lay = f"{r['nodes']}x{r['ppn']}"
            data[(lay, int(r["bytes"]))][r["alg"]].append(float(r["median_s"]) * 1e3)
    return data


def human(b):
    for unit, f in (("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if b >= f:
            return f"{b // f} {unit}"
    return f"{b} B"


def lay_key(l):
    N, n = map(int, l.split("x"))
    return (-n, -N)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--sizes", nargs="*", type=int)
    ap.add_argument("--md", action="store_true", help="Markdown table")
    args = ap.parse_args()
    data = load(args.files)
    keys = sorted(data, key=lambda k: (lay_key(k[0]), k[1]))
    if args.sizes:
        keys = [k for k in keys if k[1] in args.sizes]
    cols = [(a, h) for a, h in COLS if any(a in data[k] for k in keys)]
    head = ["layout", "size"] + [h for _, h in cols] + ["best library / best product", "job spread"]
    if args.md:
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---"] * 2 + ["---:"] * (len(head) - 2)) + "|")
    else:
        print("  ".join(f"{h:>12}" for h in head))
    for k in keys:
        d = data[k]
        med = {a: statistics.median(v) for a, v in d.items()}
        lib = [med[a] for a in ("native", "native-8", "multilane") if a in med]
        prod = [med[a] for a in med if a == "product" or a.startswith("product-g")]
        ratio = f"{min(lib) / min(prod):.2f}" if lib and prod else ""
        spread = max((max(v) / min(v) - 1 for v in d.values() if len(v) > 1), default=None)
        cells = [k[0], human(k[1])] + [f"{med[a]:.3g}" if a in med else "" for a, _ in cols]
        cells += [ratio, f"{100 * spread:.0f}%" if spread is not None else ""]
        if args.md:
            print("| " + " | ".join(cells) + " |")
        else:
            print("  ".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()
