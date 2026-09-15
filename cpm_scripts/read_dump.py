import struct
import sys

fn = sys.argv[1] if len(sys.argv) > 1 else "edump.dump"
f = open(fn, "rb")
magic = f.read(8)
assert magic == b"GCDDUMP1", magic
nrec, ncol = struct.unpack("<ii", f.read(8))
recid = struct.unpack("<%di" % nrec, f.read(4 * nrec))
grp = struct.unpack("<%di" % nrec, f.read(4 * nrec))
pos = struct.unpack("<%df" % (3 * nrec), f.read(12 * nrec))
hdr = 16 + 20 * nrec
recsize = 8 + 8 + 4 * nrec * ncol

# count records
import os
size = os.path.getsize(fn)
nbody = size - hdr
nrecs = nbody // recsize
print("magic", magic, "nrec", nrec, "ncol", ncol, "records", nrecs)
print("recid[0..4]", recid[:5], "grp[0..4]", grp[:5])
print("grp counts: pos", grp.count(1), "neg", grp.count(-1), "other", grp.count(0))
print("pos[0..2]", [round(x, 4) for x in pos[:3]])

# read last record
f.seek(hdr + (nrecs - 1) * recsize)
step, time = struct.unpack("<qd", f.read(16))
q = struct.unpack("<%df" % nrec, f.read(4 * nrec))
phi = struct.unpack("<%df" % nrec, f.read(4 * nrec))
print("last step", step, "time", time)
print("sum q", sum(q), "min/max q", min(q), max(q))
print("q[0..4]", [round(x, 6) for x in q[:5]])
print("phi[0..4]", [round(x, 6) for x in phi[:5]])
