import random
random.seed(7)
nmol = 16
atoms = 3
nat = nmol * atoms
L = 6.0
lines = ["LJ regression test", "%d" % nat]
aid = 1
for m in range(nmol):
    cx = random.uniform(0.4, L - 0.6)
    cy = random.uniform(0.4, L - 0.6)
    cz = random.uniform(0.4, L - 0.6)
    pos = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.15, 0.0)]
    for a in range(atoms):
        x = cx + pos[a][0]
        y = cy + pos[a][1]
        z = cz + pos[a][2]
        lines.append("%5d%-5s%5s%5d%8.3f%8.3f%8.3f" %
                     (1, "MOL", "LJ%d" % (a + 1), aid, x, y, z))
        aid += 1
lines.append("%10.5f%10.5f%10.5f" % (L, L, L))
open("conf.gro", "w").write("\n".join(lines) + "\n")
print("wrote conf.gro with", nat, "atoms")
