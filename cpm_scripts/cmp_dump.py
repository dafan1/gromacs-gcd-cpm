import struct
import os
import sys


def read_all(fn):
    f = open(fn, "rb")
    magic = f.read(8)
    assert magic == b"GCDDUMP1", magic
    nrec, ncol = struct.unpack("<ii", f.read(8))
    recid = struct.unpack("<%di" % nrec, f.read(4 * nrec))
    grp = struct.unpack("<%di" % nrec, f.read(4 * nrec))
    pos = struct.unpack("<%df" % (3 * nrec), f.read(12 * nrec))
    hdr = 16 + 20 * nrec
    recsize = 16 + 4 * nrec * ncol
    nbody = os.path.getsize(fn) - hdr
    nrecs = nbody // recsize
    recs = []
    for i in range(nrecs):
        f.seek(hdr + i * recsize)
        step, time = struct.unpack("<qd", f.read(16))
        q = struct.unpack("<%df" % nrec, f.read(4 * nrec))
        phi = struct.unpack("<%df" % nrec, f.read(4 * nrec))
        recs.append((step, time, q, phi))
    return nrec, recid, recs


a = read_all(sys.argv[1])
b = read_all(sys.argv[2])
print("A: nrec", a[0], "records", len(a[2]), "steps", [r[0] for r in a[2]][:5])
print("B: nrec", b[0], "records", len(b[2]), "steps", [r[0] for r in b[2]][:5])
# compare the record with the same first step
sa = {r[0]: r for r in a[2]}
sb = {r[0]: r for r in b[2]}
common = sorted(set(sa) & set(sb))
if not common:
    print("no common step")
    sys.exit(0)
s = common[0]
qa, pa = sa[s][2], sa[s][3]
qb, pb = sb[s][2], sb[s][3]
print("common first step", s)
print("max |dq|", max(abs(qa[i] - qb[i]) for i in range(a[0])))
print("max |dphi|", max(abs(pa[i] - pb[i]) for i in range(a[0])))
