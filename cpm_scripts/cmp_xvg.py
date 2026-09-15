#!/usr/bin/env python3
"""Compare two GROMACS .xvg / gcd_analysis .dat columns.

Usage:
    cmp_xvg.py A B [--colA i] [--colB j] [--lo r] [--hi r] [--interp]

By default the two files are compared index by index (first --col columns,
default 1).  With --interp the first file is linearly interpolated at the
abscissa of the second (useful when one tool reports bin centres and the
other bin edges, e.g. gcd_analysis vs g_rdf).

Lines starting with '#' or '@' are ignored.  Prints the number of compared
points, the maximum absolute difference and the maximum relative difference.
"""
import argparse


def read_xvg(fn, col):
    r, v = [], []
    for line in open(fn):
        if line.startswith('#') or line.startswith('@'):
            continue
        p = line.split()
        if len(p) > col:
            r.append(float(p[0]))
            v.append(float(p[col]))
    return r, v


def interp(r, v, x):
    if x <= r[0]:
        return v[0]
    if x >= r[-1]:
        return v[-1]
    for i in range(len(r) - 1):
        if r[i] <= x <= r[i + 1]:
            t = (x - r[i]) / (r[i + 1] - r[i])
            return v[i] * (1 - t) + v[i + 1] * t
    return v[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--colA", type=int, default=1)
    ap.add_argument("--colB", type=int, default=1)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--interp", action="store_true")
    args = ap.parse_args()

    ra, va = read_xvg(args.a, args.colA)
    rb, vb = read_xvg(args.b, args.colB)

    mx = 0.0
    rel = 0.0
    cnt = 0
    if args.interp:
        for i in range(len(rb)):
            x = rb[i]
            if args.lo is not None and x < args.lo:
                continue
            if args.hi is not None and x > args.hi:
                continue
            ya = interp(ra, va, x)
            d = abs(ya - vb[i])
            mx = max(mx, d)
            if abs(vb[i]) > 1e-9:
                rel = max(rel, d / abs(vb[i]))
            cnt += 1
    else:
        n = min(len(va), len(vb))
        for i in range(n):
            x = ra[i]
            if args.lo is not None and x < args.lo:
                continue
            if args.hi is not None and x > args.hi:
                continue
            d = abs(va[i] - vb[i])
            mx = max(mx, d)
            if abs(va[i]) > 1e-9:
                rel = max(rel, d / abs(va[i]))
            cnt += 1

    print("compared %d points" % cnt)
    print("max abs diff %.6g" % mx)
    print("max rel diff %.6g" % rel)


if __name__ == "__main__":
    main()
