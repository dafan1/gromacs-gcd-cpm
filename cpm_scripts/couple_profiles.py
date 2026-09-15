#!/usr/bin/env python3
"""Electrode-ion coupling: combine an ion density profile with an electrode
charge (or potential) profile on a common coordinate.

The ion profile comes from g_gcd_analysis (e.g. "density" along z), the
electrode profile from g_gcd_electrode -bin (the time-averaged electrode
charge per positional bin, <o>.bins.dat).  Both are 1-D profiles over the
same coordinate; this script interpolates them onto the overlap and reports
the Pearson correlation, i.e. how the ion distribution tracks the induced
electrode charge.

Usage:
    couple_profiles.py <ion.dat> <elec.bins.dat> [-o out] \
                       [--ion-col i] [--elec-col j]

Outputs:
    <out>.dat        coord  ion  elec   (interpolated onto the overlap)
    <out>.phase.dat  elec  ion           (paired points, for a scatter plot)
and prints the Pearson correlation coefficient.
"""
import argparse


def read_profile(fn, col):
    xs, vs = [], []
    for line in open(fn):
        if line.startswith('#') or line.startswith('@'):
            continue
        p = line.split()
        if len(p) > col:
            try:
                x = float(p[0])
                v = float(p[col])
            except ValueError:
                continue
            xs.append(x)
            vs.append(v)
    return xs, vs


def interp(xs, vs, x):
    if x <= xs[0]:
        return vs[0]
    if x >= xs[-1]:
        return vs[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return vs[i] * (1 - t) + vs[i + 1] * t
    return vs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ion")
    ap.add_argument("elec")
    ap.add_argument("-o", default="couple")
    ap.add_argument("--ion-col", type=int, default=1)
    ap.add_argument("--elec-col", type=int, default=2)
    args = ap.parse_args()

    xi, vi = read_profile(args.ion, args.ion_col)
    xe, ve = read_profile(args.elec, args.elec_col)
    if not xi or not xe:
        print("empty profile")
        return

    lo = max(min(xi), min(xe))
    hi = min(max(xi), max(xe))
    n = 200
    coords, ioni, eleci = [], [], []
    for k in range(n + 1):
        x = lo + (hi - lo) * k / n
        coords.append(x)
        ioni.append(interp(xi, vi, x))
        eleci.append(interp(xe, ve, x))

    # Pearson correlation over the overlap
    m = len(coords)
    mi = sum(ioni) / m
    me = sum(eleci) / m
    cov = sum((ioni[k] - mi) * (eleci[k] - me) for k in range(m))
    si = sum((ioni[k] - mi) ** 2 for k in range(m)) ** 0.5
    se = sum((eleci[k] - me) ** 2 for k in range(m)) ** 0.5
    corr = cov / (si * se) if si > 0 and se > 0 else float("nan")

    with open(args.o + ".dat", "w") as f:
        f.write("# electrode-ion coupling\n")
        f.write("# coord ion_density elec_charge\n")
        for k in range(m):
            f.write("%.6g %.10g %.10g\n" % (coords[k], ioni[k], eleci[k]))

    with open(args.o + ".phase.dat", "w") as f:
        f.write("# elec_charge ion_density\n")
        for k in range(m):
            f.write("%.10g %.10g\n" % (eleci[k], ioni[k]))

    print("overlap [%.4g, %.4g]  Pearson corr(ion, elec) = %.4f" % (lo, hi, corr))
    print("wrote %s.dat and %s.phase.dat" % (args.o, args.o))


if __name__ == "__main__":
    main()
