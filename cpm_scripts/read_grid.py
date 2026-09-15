import struct
import os
import sys

fn = sys.argv[1] if len(sys.argv) > 1 else "gdump.grid"
f = open(fn, "rb")
magic = f.read(8)
assert magic == b"GCDGRID1", magic
pnx, pny, pnz, six, siy, siz, order = struct.unpack("<7i", f.read(28))
box = struct.unpack("<9d", f.read(72))
hdr = 8 + 28 + 72
npn = pnx * pny * pnz
recsize = 8 + 8 + 4 * npn
nrecs = (os.path.getsize(fn) - hdr) // recsize
print("magic", magic, "dims", pnx, pny, pnz, "start", six, siy, siz,
      "order", order, "records", nrecs)
print("box diag", round(box[0], 4), round(box[4], 4), round(box[8], 4))

# last record stats
f.seek(hdr + (nrecs - 1) * recsize)
step, time = struct.unpack("<qd", f.read(16))
vals = struct.unpack("<%df" % npn, f.read(4 * npn))
print("last step", step, "time", time)
print("min/max/mean grid", round(min(vals), 6), round(max(vals), 6),
      round(sum(vals) / len(vals), 6))
