#!/usr/bin/env python3
"""Reader/stitcher for the GCD/CPM potential grid dump (-cpmdumpgrid).

Single rank writes <prefix>.grid; under DD every rank writes <prefix>.r<rank>
with its local grid and offsets in the header.  read_grid(prefix) returns the
global grid (stitched by offset) as

    (gx, gy, gz, order, box, [(step, time, flat_grid), ...])

with the PME layout grid[(ix*gy + iy)*gz + iz].  Only numpy-free, standard
library.
"""
import os
import struct

HDR = 8 + 40 + 72   # magic + 10 int32 + 9 double


def _read_header(f):
    magic = f.read(8)
    if magic != b"GCDGRID1":
        raise ValueError("not a GCDGRID1 file: %r" % magic)
    (pnx, pny, pnz, nkx, nky, nkz, six, siy, siz, order) = \
        struct.unpack("<10i", f.read(40))
    box = struct.unpack("<9d", f.read(72))
    return (pnx, pny, pnz, nkx, nky, nkz, six, siy, siz, order, box)


def _rank_files(prefix):
    if os.path.exists(prefix + ".grid"):
        return [prefix + ".grid"]
    files = []
    i = 0
    while os.path.exists("%s.r%d.grid" % (prefix, i)):
        files.append("%s.r%d.grid" % (prefix, i))
        i += 1
    return files


def read_grid(prefix):
    files = _rank_files(prefix)
    if not files:
        raise FileNotFoundError(prefix + ".grid")

    hdrs = []
    for fn in files:
        with open(fn, "rb") as f:
            hdrs.append(_read_header(f))

    gx = max(h[6] + h[0] for h in hdrs)
    gy = max(h[7] + h[1] for h in hdrs)
    gz = max(h[8] + h[2] for h in hdrs)
    order = hdrs[0][9]
    box = hdrs[0][10]
    nkx, nky, nkz = hdrs[0][3], hdrs[0][4], hdrs[0][5]

    nrecs = []
    for fn, h in zip(files, hdrs):
        npn = h[0] * h[1] * h[2]
        nrecs.append((os.path.getsize(fn) - HDR) // (16 + 4 * npn))
    nr = min(nrecs)

    recs = []
    for r in range(nr):
        g = [0.0] * (gx * gy * gz)
        step = time = 0
        for fn, h in zip(files, hdrs):
            (pnx, pny, pnz, nkx, nky, nkz, six, siy, siz, order, box) = h
            npn = pnx * pny * pnz
            with open(fn, "rb") as f:
                f.seek(HDR + r * (16 + 4 * npn))
                step, time = struct.unpack("<qd", f.read(16))
                vals = struct.unpack("<%df" % npn, f.read(4 * npn))
            for ix in range(pnx):
                gix = six + ix
                for iy in range(pny):
                    giy = siy + iy
                    sbase = (ix * pny + iy) * pnz
                    gbase = (gix * gy + giy) * gz + siz
                    g[gbase:gbase + pnz] = vals[sbase:sbase + pnz]
        recs.append((step, time, g))
    return gx, gy, gz, nkx, nky, nkz, order, box, recs


def phi_z(gx, gy, gz, order, box, recs, pot_unit=0.010364272):
    """In-plane-averaged potential profile phi(z) in volt."""
    z0 = order // 2 - 1
    boxz = box[8]
    zs = [(iz - z0) * boxz / gz for iz in range(gz)]
    phi = [0.0] * gz
    n = len(recs)
    for (_, _, g) in recs:
        for iz in range(gz):
            s = 0.0
            for ix in range(gx):
                base = ix * gy * gz + iz
                for iy in range(gy):
                    s += g[base + iy * gz]
            phi[iz] += s / (gx * gy)
    if n > 0:
        phi = [v / n * pot_unit for v in phi]
    return zs, phi
