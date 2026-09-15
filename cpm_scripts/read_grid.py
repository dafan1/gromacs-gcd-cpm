import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gridio

prefix = sys.argv[1] if len(sys.argv) > 1 else "gdump"
if prefix.endswith(".grid"):
    prefix = prefix[:-5]

gx, gy, gz, nkx, nky, nkz, order, box, recs = gridio.read_grid(prefix)
print("dims", gx, gy, gz, "nk", nkx, nky, nkz, "order", order, "records", len(recs))
print("box diag", round(box[0], 4), round(box[4], 4), round(box[8], 4))
if recs:
    step, time, g = recs[-1]
    print("last step", step, "time", time)
    print("min/max/mean", round(min(g), 6), round(max(g), 6),
          round(sum(g) / len(g), 6))
    zs, phi = gridio.phi_z(gx, gy, gz, order, box, recs)
    print("phi(z) range", round(min(phi), 4), round(max(phi), 4), "V")
