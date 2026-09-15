#!/usr/bin/env python3
"""Potential of mean force from the GCD/CPM potential grid and an ion density
profile.

Reads a <prefix>.grid dump (mdrun -cpmdumpgrid), averages the PME potential
over the in-plane directions to obtain phi(z) (in volt, using
potUnit = 0.010364272), then combines it with an ion density profile (from
g_gcd_analysis) to give the ion density as a function of the electrostatic
potential and the PMF, -kT ln(rho/rho_ref).

Usage:
    pmf_profile.py --grid <gridprefix> <ion.dat> [-o out] \
                   [--ion-col i] [-T 350] [--ref bulk|max|mean]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gridio

POT_UNIT = 0.010364272


def read_grid_zprofile(prefix):
    if prefix.endswith(".grid"):
        prefix = prefix[:-5]
    gx, gy, gz, nkx, nky, nkz, order, box, recs = gridio.read_grid(prefix)
    zs, phi = gridio.phi_z(gx, gy, gz, order, box, recs)
    return zs, phi, len(recs)


def read_profile(fn, col):
    xs, vs = [], []
    for line in open(fn):
        if line.startswith('#') or line.startswith('@'):
            continue
        p = line.split()
        if len(p) > col:
            try:
                xs.append(float(p[0]))
                vs.append(float(p[col]))
            except ValueError:
                pass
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
    ap.add_argument("--grid", required=True, help="grid dump prefix (<p>.grid)")
    ap.add_argument("ion", help="ion density profile (g_gcd_analysis)")
    ap.add_argument("-o", default="pmf")
    ap.add_argument("--ion-col", type=int, default=1)
    ap.add_argument("-T", type=float, default=350.0)
    ap.add_argument("--ref", choices=["bulk", "max", "mean"], default="bulk")
    args = ap.parse_args()

    zs, phi, nrecs = read_grid_zprofile(args.grid)
    xi, vi = read_profile(args.ion, args.ion_col)
    if not xi:
        print("empty ion profile")
        return

    kT = 8.314462618e-3 * args.T  # kJ/mol
    lo = max(min(zs), min(xi))
    hi = min(max(zs), max(xi))
    n = 200
    rows = []
    for k in range(n + 1):
        z = lo + (hi - lo) * k / n
        rho = interp(xi, vi, z)
        p = interp(zs, phi, z)
        rows.append((z, rho, p))

    if args.ref == "max":
        rho_ref = max(r for _, r, _ in rows)
    elif args.ref == "mean":
        rho_ref = sum(r for _, r, _ in rows) / len(rows)
    else:
        # bulk reference: median of the last 20% of the overlap
        tail = sorted(r for _, r, _ in rows)[-max(1, len(rows) // 5):]
        rho_ref = tail[len(tail) // 2]
    if rho_ref <= 0:
        rho_ref = 1.0

    with open(args.o + ".dat", "w") as f:
        f.write("# electrode-ion PMF\n")
        f.write("# z(nm) rho(z) phi(z)(V) PMF(kJ/mol)\n")
        for z, rho, p in rows:
            pmf = -kT * (__import__("math").log(rho / rho_ref) if rho > 0 else 0.0)
            f.write("%.6g %.10g %.10g %.10g\n" % (z, rho, p, pmf))

    print("grid %s: %d records, phi(z) in [%.3f, %.3f] V"
          % (fn, nrecs, min(phi), max(phi)))
    print("wrote %s.dat (rho_ref=%.4g)" % (args.o, rho_ref))


if __name__ == "__main__":
    main()
