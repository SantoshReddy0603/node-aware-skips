#!/usr/bin/env python3
"""
Fit a round-level cost model to bench_allreduce output and choose skips with it.

For the circulant allreduce every row of the benchmark gives
    R  rounds (both phases),
    I  bytes sent to other nodes per rank,
    A  bytes sent inside the node per rank,
    M  vector size in bytes,
and the model for a layout with n ranks per node is

    T = alpha * R + b_inter(n) * I + b_intra(n) * A + mu(n) * M

alpha: cost per round; b_inter, b_intra: cost per byte with n ranks sharing the
adapter and the memory system; mu: copies of the whole vector (send buffer to
work buffer, result out). Coefficients are fitted by non-negative least squares
on relative error, one set per ranks-per-node value.

Checks reported:
  - fit error on the rows used,
  - leave-one-sequence-out: refit without one skip sequence, predict it,
  - cross-layout: fit on one layout, predict the others with the same n.

    python3 scripts/fit.py results/bench_job30804.txt
    python3 scripts/fit.py results/*.txt --min-bytes 65536 --dp
"""
import argparse
import csv
import io
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from internode import dp_skips, model_cost, seq_product  # noqa: E402

LIBRARY = ("native", "multilane")


def load(paths):
    rows = []
    for path in paths:
        lines = [l[4:] for l in open(path) if l.startswith("CSV,")]
        if not lines:
            continue
        header = lines[0]
        body = [l for l in lines if l != header]
        for r in csv.DictReader(io.StringIO(header + "".join(body))):
            if r["ok"] != "1":
                continue
            r["file"] = os.path.basename(path)
            rows.append(r)
    return rows


def is_traff(name):
    base = name.split("@")[0]
    return not any(base == l or base.startswith(l + "-") for l in LIBRARY)


def features(r):
    return [float(r["rounds"]), float(r["inter_bytes_per_rank"]),
            float(r["intra_bytes_per_rank"]), float(r["bytes"])]


def fit(rows, stat):
    X = np.array([features(r) for r in rows])
    y = np.array([float(r[stat]) for r in rows])
    w = 1.0 / y
    coef, _ = nnls(X * w[:, None], y * w)
    return coef


def predict(coef, r):
    return float(np.dot(coef, features(r)))


def rel_err(coef, rows, stat):
    return [abs(predict(coef, r) / float(r[stat]) - 1) for r in rows]


def q(v, f):
    return float(np.quantile(v, f)) if v else math.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--stat", default="median_s", choices=["median_s", "min_s", "mean_s"])
    ap.add_argument("--min-bytes", type=int, default=0, help="ignore smaller vectors")
    ap.add_argument("--dp", action="store_true",
                    help="choose skips with the fitted model for each layout and size")
    ap.add_argument("--csv", help="write fitted coefficients to this file")
    args = ap.parse_args()

    rows = [r for r in load(args.files)
            if is_traff(r["alg"]) and int(r["bytes"]) >= args.min_bytes]
    if not rows:
        sys.exit("no circulant-allreduce rows")
    by_n = defaultdict(list)
    for r in rows:
        by_n[int(r["ppn"])].append(r)

    print(f"model T = alpha*R + b_inter*I + b_intra*A + mu*M, fitted on {args.stat}, "
          f"vectors >= {args.min_bytes} B, files: {', '.join(sorted({r['file'] for r in rows}))}")
    print(f"{'n':>3} {'rows':>5} {'alpha us':>9} {'b_inter ns/B':>13} {'b_intra ns/B':>13} "
          f"{'mu ns/B':>8} | {'fit med':>7} {'fit p90':>7} | {'LOSO med':>8} {'LOSO p90':>8}")
    coefs = {}
    for n in sorted(by_n):
        rs = by_n[n]
        c = fit(rs, args.stat)
        coefs[n] = c
        e = rel_err(c, rs, args.stat)
        loso = []
        for name in sorted({r["alg"] for r in rs}):
            train = [r for r in rs if r["alg"] != name]
            test = [r for r in rs if r["alg"] == name]
            if len(train) >= 4:
                loso += rel_err(fit(train, args.stat), test, args.stat)
        print(f"{n:3d} {len(rs):5d} {c[0] * 1e6:9.2f} {c[1] * 1e9:13.3f} {c[2] * 1e9:13.3f} "
              f"{c[3] * 1e9:8.3f} | {100 * q(e, .5):6.1f}% {100 * q(e, .9):6.1f}% | "
              f"{100 * q(loso, .5):7.1f}% {100 * q(loso, .9):7.1f}%")

    print("\ncross-layout (fit on one layout, predict the others with the same n): "
          "median / p90 relative error")
    any_cross = False
    for n, rs in sorted(by_n.items()):
        lays = sorted({r["nodes"] for r in rs}, key=int)
        if len(lays) < 2:
            continue
        for L in lays:
            train = [r for r in rs if r["nodes"] == L]
            test = [r for r in rs if r["nodes"] != L]
            e = rel_err(fit(train, args.stat), test, args.stat)
            print(f"  n={n:<3} fit {L}x{n:<4} -> others {100 * q(e, .5):6.1f}% {100 * q(e, .9):6.1f}%")
            any_cross = True
    if not any_cross:
        print("  (no n with more than one layout)")

    print("\nper sequence (median relative error of the full fit, sign = over/under)")
    for n, rs in sorted(by_n.items()):
        c = coefs[n]
        parts = []
        for name in sorted({r["alg"] for r in rs}):
            sel = [r for r in rs if r["alg"] == name]
            s = [predict(c, r) / float(r[args.stat]) - 1 for r in sel]
            parts.append(f"{name} {100 * float(np.median(s)):+.0f}%")
        print(f"  n={n:<3} " + ", ".join(parts))

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("ppn,alpha_s,b_inter_s_per_B,b_intra_s_per_B,mu_s_per_B\n")
            for n, c in sorted(coefs.items()):
                f.write(f"{n},{c[0]:.6e},{c[1]:.6e},{c[2]:.6e},{c[3]:.6e}\n")

    if args.dp:
        print("\nskips chosen by the fitted model (rr numbering), predicted time without mu*M")
        lays = sorted({(int(r["nodes"]), int(r["ppn"])) for r in rows})
        sizes = sorted({int(r["bytes"]) for r in rows})
        for N, n in lays:
            if N < 2 or n not in coefs:
                continue
            a, bI, bA, _ = coefs[n]
            # DP round cost is 2*alpha + 2*b*(blocks)*blk: R and the byte counts
            # in the benchmark cover both phases, so the coefficients carry over.
            par = (a, bA, a, bI, 0.0, 1.0)
            prod = seq_product(N * n, N)
            for b in sizes:
                s, cost = dp_skips(N, n, b, *par)
                cp = model_cost(prod, N, n, b, *par)
                if s == prod:
                    same = "= product"
                elif cost >= cp * (1 - 1e-9):
                    same = "tie with product"
                else:
                    same = " ".join(map(str, s))
                print(f"  {N}x{n:<3} {b:>9d} B  dp {cost * 1e3:9.4f} ms  product "
                      f"{cp * 1e3:9.4f} ms  {same}")


if __name__ == "__main__":
    main()
