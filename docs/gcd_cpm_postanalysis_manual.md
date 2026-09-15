# GCD/CPM Post-Analysis Toolkit — User Manual

This manual documents the general post-analysis tools built on top of the
customised GROMACS 4.6.7 in this repository.  It covers the universal
trajectory analyser `g_gcd_analysis`, the GCD/CPM runtime data tools
(`-cpmdump`, `-cpmdumpgrid`, `g_gcd_electrode`, `g_gcd_couple`), the helper
scripts and the regression test.

The design rationale is in `docs/gcd_cpm_postanalysis.md`; this file is the
practical reference.

---

## 1. Overview

```
                 +-------------------- mdrun (GCD/CPM) --------------------+
                 |  -cpmdump edump            -cpmdumpgrid g              |
                 +---------+----------------------------+-----------------+
                           |                            |
                     edump.dump                     g.grid (.r<rank>.grid)
                           |                            |
        +------------------+------------+               |
        |                               |               |
 g_gcd_electrode                 g_gcd_couple           |
   time series / ACF               PMF / potential /    |
   Green-Kubo / position bins      local E field        |
        |                               |               |
        +-------- couple_profiles.py ---+---------------+--> pmf_profile.py
                     ^
                     |
              g_gcd_analysis  <-- run.trr / run.tpr / index.ndx
              (density, RDF, energy, ...)
```

All analysis is offline: mdrun only writes raw data, and the analysis tools
read it.  The MD core never performs analysis.

**Units** follow GROMACS internal units: nm, ps, amu, e, kJ/mol, V.

---

## 2. Building

```bash
cd build
make g_gcd_analysis g_gcd_electrode g_gcd_couple -j8
```

Binaries are `build/src/tools/g_gcd_analysis_d` etc. (`_d` = double precision).
The CPM runtime switches are in `build/src/kernel/mdrun_d`.

---

## 3. `g_gcd_analysis` — universal trajectory analyser

### 3.1 Command line

```
g_gcd_analysis -f traj.trr -s topol.tpr -n index.ndx \
               -ref <group> [-sel <group>] -config analysis.cfg -o out [options]
```

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-f` | file | — | Trajectory (`.trr`/`.xtc`/…); velocities needed for `current`/`velocity`, forces for `force` |
| `-s` | file | — | Run input / topology (`.tpr`) |
| `-n` | file | — | Index file (`.ndx`) |
| `-ref` | string | `System` | Reference index group; whole molecules are selected |
| `-sel` | string | — | Selection index group (for `cn`/`bond`/`rdf`/`rdf2d`/`energy`/`cluster`/`sk`/`localang`) |
| `-cen` | int | 2 | Molecule centre: 0 number, 1 charge, 2 mass, 3 geometry |
| `-molmode` | int | 0 | Molecule granularity: 0 topology, 1 residue, 2 atoms, 3 atom |
| `-atoms` | int | 0 | Atoms per molecule for `-molmode 2` |
| `-partial` | int | 0 | Partial molecule policy: 0 error, 1 ignore, 2 fragment |
| `-coords` | int | 0 | 0 cartesian, 1 cylindrical, 2 spherical |
| `-center` | vec | `0 0 0` | Centre for cylindrical/spherical coordinates |
| `-axis` | vec | `0 0 1` | Axis for cylindrical coordinates / polar direction |
| `-cylcenter` | str | — | Index group whose per-frame center replaces `-center` (moving frame) |
| `-wrap` | int | 1 | Wrap centres into the box before region/binning (1/0) |
| `-periodic` | string | — | Periodic axes, e.g. `1,1,0` or `x,y`; unlisted axes are non-periodic |
| `-config` | string | `gcd_analysis.cfg` | Config file with `region`/`out` declarations |
| `-o` | string | `analysis` | Output prefix |
| `-b`, `-e` | int | 0, -1 | First / last (exclusive) frame index |
| `-rmin`, `-rmax` | real | 0, 1.2 | Pair cutoffs (nm) for `cn`/`bond`/`energy`/`localang` |
| `-D` | real | 1 | Dielectric constant for the `energy` Coulomb term |
| `-kmax`, `-kdim` | real,int | 3, 2 | Structure-factor max \|k\| (1/nm) and normal direction (0/1/2) |
| `-pA1`, `-pA2`, `-pA3` | int | -1 | Atom indices (within the molecule) defining the orientation |
| `-orient` | int | 0 | Orientation vector: 0 bisector, 1 plane normal |
| `-vec` | vec | `0 0 1` | Reference direction for the `orient` angle |
| `-pD`, `-pH`, `-pA` | int | -1 | Donor/H/acceptor atom indices for the bond angle criterion |
| `-bondangle` | real | 0 | Minimum D–H···A angle (deg); 0 disables it |
| `-selgroups`, `-cutoff` | string | — | Comma-separated groups / cutoffs for the `species` observable |
| `-probe`, `-dx`, `-ratom` | real | 0, 0.1, 0.15 | Free-volume probe radius, lattice spacing, obstacle radius (nm) |
| `-tbllo`, `-tblhi`, `-tblnb` | real,real,int | 0, 1, 100 | Topology-bond length histogram bounds and bins |
| `-nt` | int | 0 | Number of OpenMP threads (0 = system default) |
| `-dipole-ref` | int | 0 | Dipole reference: 0 com, 1 origin, 2 `-dipole-origin` |
| `-dipole-origin` | vec | `0 0 0` | Reference point for `-dipole-ref 2` |
| `-current-mode` | int | 0 | Current: 0 atomwise `Σq·v`, 1 molecular `Q_mol·v_com` |
| `-wall`, `-wallsigma`, `-walleps` | str,real,real | —,0.3,0.5 | Wall `.gro` and its LJ σ/ε for `walllj` |

### 3.2 Config file

The config file declares **regions** and **outputs**, one per line:

```
# comment
region <name> = <expression>
out <name> <observable> <region> <reduce> [<dim>:<nbin>:<low>:<up> ...] [shell=<lo>:<hi>[:<label>] ...]
cutoff <speciesA> <speciesB> <value>
```

- `region` — a boolean expression over geometric primitives (see §3.4).
- `out` — one output.  The **first tokens are positional** (`name observable
  region reduce`), then any number of bin specs `name:nbin:low:up` (one per
  output axis) and optional `shell=lo:hi[:label]` tokens.
- `cutoff` — per-species-pair upper cutoff (nm) for `cn`/`bond`.

Example:

```
region upper = slab(z, 14, 28)
region lower = slab(z, 0, 14)
region both  = upper + lower
region pore  = cyl(z, 1.38, 1.862, 1.0) & slab(z, 0, 28)

out dens density both avg  z:140:0:28
out rho  density pore avg  r:20:0:1 z:140:0:28
out vacf velocity both acf
out surv bond    both survival shell=0:0.35:CIP shell=0.35:0.7:SIP z:20:0:28
```

A region named `all` or `none` (or simply not defined) means "no spatial
restriction".

### 3.3 Object selection

Objects are whole molecules derived from the **topology**, so the index order
does not matter.  `-molmode` selects the granularity:

| `-molmode` | Meaning |
|---|---|
| 0 `topology` | Whole molecules from `top.mols` (default, most robust) |
| 1 `residue` | Consecutive selected atoms sharing a residue index |
| 2 `atoms` | Chunks of `-atoms` consecutive selected atoms |
| 3 `atom` | Each atom is its own object |

With `-molmode 0` an index group that splits a molecule is handled by
`-partial` (0 = fatal, 1 = drop the molecule, 2 = keep the fragment).

The molecule centre is set by `-cen` (number / charge / mass / geometry
weighted); charge and mass come from the topology.

### 3.4 Regions

Regions are boolean expressions over geometric primitives, combined with
`+` (union), `&` (intersection), `-` (difference) and parentheses.  Named
regions may be reused in later expressions.

| Primitive | Meaning |
|---|---|
| `slab(axis, lo, hi)` | `lo <= x[axis] < hi` |
| `box(xlo,xhi, ylo,yhi, zlo,zhi)` | axis-aligned box |
| `sphere(cx,cy,cz, r)` | sphere |
| `cyl(axis, c_u, c_w, r[, r2])` | cylinder around `axis`; `c_u,c_w` are the two perpendicular centre coordinates, `r2` an optional inner radius |
| `halfspace(axis, pos, dir)` | `dir*(x[axis]-pos) >= 0` |

`axis` is `x`/`y`/`z` or `0`/`1`/`2`.

### 3.5 Coordinates and binning

The output dimensionality is **exactly the set of axes you declare** in the
`out` line; unlisted spatial axes are integrated over.

- `-coords 0` (cartesian): axes `x`, `y`, `z`.
- `-coords 1` (cylindrical): axes `r`, `phi`, `z`, with `-center` and `-axis`.
- `-coords 2` (spherical): axes `r`, `theta`, `phi`, with `-center` and `-axis`.

For non-cartesian coordinates the `density` observable is normalised by the
correct cell volume element (the Jacobian): `r·dr·dφ·dz` for cylindrical and
`r²·sinθ·dr·dθ·dφ` for spherical coordinates; axes that are not declared are
integrated over their full domain (`2π` in `phi`, `2` in `theta`, the box
length in `z`).  Cartesian density is unchanged.

`-cylcenter <group>` replaces the fixed `-center` with the (mass/charge
weighted, per `-cen`) center of an index group evaluated **every frame**, so
the coordinate system follows a moving reference (e.g. a pore or a drifting
droplet).  The group is made whole before averaging, so it may straddle a
periodic boundary.

Bin centres are written (left-edge binning internally).  With `-periodic` you
can turn off the minimum image on individual axes for confined systems.

### 3.6 Observables

Each observable is named in the `out` line.  "Dims" lists the required
declared axes; extra axes are binned spatially and the observable is averaged
per cell.

| Observable | Dims | Components | Description |
|---|---|---|---|
| `density` | any | 1 | Number density (1/nm³) |
| `charge` | any | 1 | Mean total charge per bin (e) |
| `mass` | any | 1 | Mean total mass per bin (amu) |
| `count` | any | 1 | Raw count per bin |
| `dipole` | any | x,y,z | Dipole `Σq(r−r_ref)` (e·nm); `-dipole-ref` selects the reference (com/origin/point) |
| `current` | any | x,y,z | Charge current (e·nm/ps); `-current-mode 0` = `Σqv`, `1` = `Q_mol·v_com` |
| `velocity` | any | x,y,z | Weighted velocity centre (nm/ps) |
| `force` | any | x,y,z | Weighted force centre (kJ/mol/nm) |
| `cn` | any | one per shell | Mean coordination number to `-sel` |
| `bond` | any | one per shell | Fraction of refs with ≥1 `-sel` neighbour in the shell |
| `rdf` | `r` first | 1 | Radial distribution g(r) |
| `rdf2d` | `r`, `h` first | 1 | 2D pair distribution g(R,H): in-plane R, axial H |
| `orient` | `ang` first | 1 | Orientation angle distribution P(angle) |
| `localang` | `ang` first | 1 | Local-frame neighbour angle to the molecular axis |
| `energy` | any | LJ, Coul | LJ + Coulomb interaction energy to `-sel` (kJ/mol) |
| `cluster` | — | — | Connected-component cluster size distribution |
| `sk` | — | — | In-plane partial structure factor S(k) |
| `freevol` | any | 1 | Free-volume fraction (probe sampling) |
| `tbond` | — | — | Topology bond/constraint length distribution |
| `species` | — | — | Solvation-species (coordination-combination) populations |
| `traj` | any | — | Per-molecule centre trajectory |
| `distmat` | — | — | Per-frame centre–centre distance matrix |
| `walllj` | any | 1 | LJ energy of each molecule with a fixed wall (`-wall`, `-wallsigma`, `-walleps`) |

Observable-specific notes:

- **`cn` / `bond`** need `-sel`.  Multiple shells are given with repeated
  `shell=lo:hi[:label]` tokens (e.g. CIP/SIP/AGG).  A per-species-pair cutoff
  matrix can be supplied with `cutoff <A> <B> <r>` lines.  Adding
  `-pD/-pH/-pA/-bondangle` switches `bond` to the D–H···A angle criterion
  (hydrogen bonds are just a special case); the shell then applies to the
  H···A distance.
- **`energy`** sums LJ (`c12/r¹²−c6/r⁶`, from the topology) and Coulomb
  (`138.9355/D · qq/r`) over selection molecules whose centre is within
  `[rmin,rmax)`.
- **`sk`** writes `<o>.sk2d.dat` (`kx ky S`) and the radial average
  `<o>.sk.dat` (`k S`); `-kdim` is the normal direction.
- **`cluster`** builds a graph over the reference (and selection) molecules
  with edges for centre distances below `-rmax` and writes
  `<o>.clusters.dat` (`size mean_count`).  Cost is O(N²) per frame.
- **`species`** needs `-selgroups` (comma list) and `-cutoff` (comma list);
  it writes `<o>.species.dat` (`label mean_count`) with labels such as
  `Li(TFSI)2(H2O)3`.
- **`freevol`** samples a probe lattice (spacing `-dx`) and marks a point free
  when no reference atom is within `-ratom + -probe`; cost is O(npoints·natoms).
- **`tbond`** reads `F_BONDS`, `F_CONSTR` and `F_CONSTRNC` from the topology.

### 3.7 Reductions

The `reduce` token selects how the per-frame data is combined.

| `reduce` | Requires | Output |
|---|---|---|
| `avg` | — | Frame average |
| `none` | — | One row per frame (time axis) |
| `acf` | — | Autocorrelation `C(lag)=<A(t)·A(t+lag)>` per cell |
| `vacf` | `velocity` | Per-molecule velocity autocorrelation per cell |
| `survival` | `bond` | Pair survival probability per cell and shell |
| `msd` | `pos` | Mean-square displacement per cell |
| `ngp` | `pos` | `<r²>`, `<r⁴>` and `α₂ = 3<r⁴>/(5<r²>²)−1` per cell |
| `vanhove` | `pos` | Van Hove self-correlation `G_s(r)` at lag `-vlag` (radial axis first) |

`acf`, `vacf`, `survival`, `msd` and `ngp` add a leading **lag** axis to the
output; the lag time is `dt` (from the first two frames) times the lag index.

### 3.8 Output format

Each `out` writes `<prefix>.<name>.dat` (self-describing text) and a
companion `<prefix>.<name>.dat.meta` (key = value) describing the grid,
coordinate system, units and command line.  Headers start with `#`.

Examples:

```
# dims: z 140 0 28
# value: density (1/nm^3)
0.1 4.378181479
...

# dims: lag 100 0 0.5 z 20 0 28
# value: VACF (nm^2/ps^2)
0.0025 0.7 0.06941282014
...
```

Special observables write their own file names (`<o>.clusters.dat`,
`<o>.sk2d.dat`, `<o>.sk.dat`, `<o>.tbonds.dat`, `<o>.species.dat`,
`<o>.traj.dat`, `<o>.distmat.dat`).

---

## 4. GCD/CPM runtime data

### 4.1 mdrun options

| Option | Default | Meaning |
|---|---|---|
| `-cpmdump <prefix>` | off | Write `<prefix>.dump`: per electrode record, charge + potential (+ position, polarity) at every charge-solve step |
| `-cpmdumpgrid <prefix>` | off | Write the PME potential grid: `<prefix>.grid` (single rank) or `<prefix>.r<rank>.grid` (DD) |
| `-cpmdumpnst <n>` | 0 | Electrode-dump interval in steps (0/1 = every charge solve) |
| `-cpmdumpgridnst <n>` | 0 | Grid-dump interval in steps (0/1 = every charge solve) |

The dump layout (little-endian):

```
header:  char magic[8]="GCDDUMP1"; int32 nrec; int32 ncol(=2);
         int32 recid[nrec]; int32 grp[nrec]; float pos[3*nrec]
record:  int64 step; double time(ps); float q[nrec](e); float phi[nrec](V)
```

`grp` is `+1` for the positive electrode, `-1` for the negative, `0`
otherwise.  Continuations append; a fresh run (step 0) rebuilds the file.

The grid layout:

```
header:  char magic[8]="GCDGRID1"; int32 pnx,pny,pnz; int32 nkx,nky,nkz;
         int32 start_ix,start_iy,start_iz; int32 order; double box[9]
record:  int64 step; double time(ps); float grid[pnx*pny*pnz]
```

The grid is `grid[(ix*pny+iy)*pnz+iz]`; convert to volt with
`potUnit = 0.010364272`.

### 4.2 `g_gcd_electrode`

```
g_gcd_electrode -dump <prefix> [-o <outprefix>] [-reduce none|acf] [-gk] \
                [-bin <axis>:<nbin>:<low>:<up>] [-maxlag N]
```

- Groups the electrode records by polarity, sums the total charge `Q±(t)` and
  the mean potential `phi±(t)`, and forms the current `I± = dQ±/dt`.
- `-reduce none`: `<o>.dat` with `step time Q_pos Q_neg I_pos I_neg phi_pos phi_neg`.
- `-reduce acf`: current autocorrelation `lag C_pos C_neg C_tot`; with `-gk`
  also the running Green–Kubo integral `intC_pos intC_neg intC_tot`.
- `-bin axis:nbin:low:up` (axis x/y/z) writes `<o>.bins.dat` with the
  time-averaged electrode charge per positional bin (surface charge profile).

### 4.3 `g_gcd_couple`

```
g_gcd_couple -grid <prefix> -f traj.trr -s topol.tpr -n index.ndx \
             -ref <iongroup> [-o out] [-nbin 100] [-low -5] [-up 5] \
             [-b 0] [-e -1] [-cen 2] [-molmode 0]
```

Interpolates the potential grid (trilinear, periodic) at every ion centre and
writes:

- `<o>.pmf.dat` — `phi(V) count density` (ion density vs potential)
- `<o>.pot.dat` — `step time mean_phi(V)`
- `<o>.efield.dat` — `step time Ex Ey Ez` (V/nm, local field `E=−∇φ`)

It reads `<prefix>.grid` (single rank) or, when that is absent, stitches the
DD per-rank files `<prefix>.r<rank>.grid` automatically (using the sub-grid
origin/size recorded in each header).  The stitched result is identical to a
single-rank run to within round-off.

---

## 5. Helper scripts (`cpm_scripts/`)

| Script | Purpose |
|---|---|
| `read_dump.py <prefix>.dump` | Inspect the electrode dump |
| `cmp_dump.py A.dump B.dump` | Compare two dumps at a common step |
| `read_grid.py <prefix>` | Inspect the potential grid (stitches DD rank files) |
| `gridio.py` | Library: `read_grid`, `phi_z` |
| `pmf_profile.py --grid <prefix> <ion.dat> -o out` | In-plane-averaged φ(z) PMF |
| `couple_profiles.py <ion.dat> <elec.bins.dat> -o out` | Correlate an ion profile with an electrode profile |
| `cmp_xvg.py A B [--interp]` | Generic column comparison |
| `p0_validate.sh <build> <sysdir>` | Cross-check `g_gcd_analysis` against `g_density`/`g_rdf` |

---

## 6. Regression test and CI

```
bash cpm_scripts/regression/run.sh build              # compare against golden
REGRESSION_UPDATE=1 bash cpm_scripts/regression/run.sh build   # refresh golden
```

A self-contained 48-atom LJ system (16 three-atom molecules with bonds) is
bundled under `cpm_scripts/regression/system/`.  `regression.cfg` exercises
every observable and writes 55 output files, compared against
`cpm_scripts/regression/golden/`.  A successful run prints
`PASS: 55 files match the golden output`.

Unit tests for the analysis kernel (region parser, coordinate transforms,
binning) live in `cpm_scripts/tests/`:

```
bash cpm_scripts/tests/run.sh build     # 116 checks
```

Everything can be run in one go with `cpm_scripts/ci.sh` (unit tests,
regression, and the P0 cross-check against `g_density`/`g_rdf` when a real
system is available):

```
bash cpm_scripts/ci.sh build [system_dir]
```

---

## 7. Worked examples

**1. Number density and charge density along z**

```
region all = slab(z, 0, 28)
out dens density all avg z:140:0:28
out chg  charge  all avg z:140:0:28
```
```
g_gcd_analysis -f run.trr -s run.tpr -n index.ndx -ref CAT -cen 2 \
               -config dens.cfg -o cat
```

**2. Ion-pair speciation and lifetime (coarse-grained ions)**

```
region all = slab(z, 0, 28)
out cip  bond all avg shell=0:0.35:CIP shell=0.35:0.7:SIP z:20:0:28
out life bond all survival shell=0:0.7:pair z:20:0:28
```
```
g_gcd_analysis -f run.trr -s run.tpr -n index.ndx -ref CAT -sel ANI \
               -rmax 0.7 -cen 2 -config pair.cfg -o pair
```

**3. Velocity autocorrelation (VACF)**

```
out vacf velocity all vacf
```
```
g_gcd_analysis -f run.trr -s run.tpr -n index.ndx -ref CAT -cen 2 \
               -config vacf.cfg -o vacf
```

**4. Solvation species**

```
out sp species all avg
```
```
g_gcd_analysis -f run.trr -s run.tpr -n index.ndx -ref Li \
               -selgroups TFSI,H2O -cutoff 0.35,0.30 -cen 2 \
               -config solv.cfg -o solv
```

**5. Electrode current autocorrelation and conductivity (GCD/CPM)**

```
mdrun -s run.tpr -deffnm run -ntmpi 4 -cpmdump edump
g_gcd_electrode -dump edump -o elec -reduce acf -gk
```

**6. Potential of mean force at ion positions**

```
mdrun -s run.tpr -deffnm run -ntmpi 1 -cpmdumpgrid g
g_gcd_couple -grid g -f run.trr -s run.tpr -n index.ndx -ref electrolyte \
             -o pmf -nbin 60 -low -3 -up 3
```

---

## 8. Notes and limitations

- **Box shape**: intermolecular pair distances use GROMACS `pbc_dx`, so
  **triclinic boxes are handled correctly**.  The per-molecule trajectory
  unwrapping (`msd`/`vacf`/`ngp`) also uses `pbc_dx` and is triclinic-safe,
  and the free-volume probe lattice spans the full box vectors (reducing to
  the orthogonal grid for an orthorhombic box).  A warning is printed if a
  triclinic box is used with a non-periodic axis.
- **Uniform time step**: the lag axes of `acf`/`vacf`/`msd`/`ngp`/`survival`
  assume a constant frame spacing (taken from the first two frames).
- **Performance**: the O(N²) kernels (`cn`/`bond` pair counts, `rdf`,
  `energy`, `freevol`, `cluster`) and the per-molecule kernels `species`
  and `sk` are OpenMP-parallel.  Use `-nt N` or the
  `OMP_NUM_THREADS` environment variable.  Parallel results match the serial
  ones exactly for the integer-count observables and to floating-point
  rounding for the energy; the regression test uses `-nt 1` for a
  deterministic golden comparison.
- `g_gcd_couple` reads `<prefix>.grid`, or stitches the DD per-rank
  `<prefix>.r<rank>.grid` files automatically.
- Electrode atoms are frozen in CPM/GCD, so per-atom electrode forces are not
  written (only the electrode charge/potential, which are the meaningful
  quantities).

---

## 9. Migration from the old `post/` suite

The original analysis programs (in the sibling `post/` directory) are
superseded by `g_gcd_analysis`.  Key changes:

| Old | New |
|---|---|
| `MSD_charge_para.dat` (hard-coded molecules/weights) | index groups + topology (`-ref`/`-sel`, `-cen`) |
| `-tN1` / `-tN2` (type index) | `-ref` / `-sel` group names |
| `-NCM` | `-cen` (0 number, 1 charge, 2 mass) |
| `-nstart1` / `-nm1` | inferred from the topology |
| `-dim` / `-nbin` / `-lowPos` / `-upPos` | per-output `dim:nbin:low:up` in the config |
| fixed slab / cylinder code | region expressions + `-coords` |

Old program → new usage:

| Old program(s) | New |
|---|---|
| `9g_1Ddensity`, `9g_NumDensity_*`, `cal_numDens_1D/2D` | `density` (+ `dims`, `-coords`) |
| `9g_msd_cm`, `cal_msd` | `pos` + `reduce=msd` |
| `9g_VACF_cm`, `cal_vecACF` | `velocity` + `reduce=vacf` |
| `9g_nonGaussian*` | `pos` + `reduce=ngp` |
| `9rdf_*`, `cal_RDF_sphere/Plane` | `rdf` |
| `9rdf_...-2D` | `rdf2d` |
| `6rdf_...HB` | `bond` with `-pD/-pH/-pA/-bondangle` |
| `6rdf_...Force/Electric` | `force` (grid field for `efield`) |
| `9g_energy_bin*`, `cal_Energy_bin`, `calc_energy` | `energy` |
| `9g_freevolume*` | `freevol` |
| `9g_ion_nature*` | `bond` + `survival` + `cluster` |
| `9g_ion_pair*`, `9g_IP_lifetime*`, `cal_IP_lifetime` | `bond` + `survival` |
| `9g_clust_*` | `cluster` |
| `9g_dipoleACF_cm`, `cal_DipoleMoment` | `dipole` + `reduce=acf` |
| `9g_ECACF_cm`, `cal_Current` | `current` + `reduce=acf` |
| `9g_orientation_water`, `Orient-plane-*`, `cal_Orient_*` | `orient` / `localang` |
| `cal_StructureFactor_2D` | `sk` |
| `9g_bondlength_cm` | `tbond` |
| `cal_solvation_*`, `post2020_*` | `species` |
| `9g_traj_xyz*`, `9g_distance`, `9g_mol_com_out` | `traj` / `distmat` |

Not ported (no general equivalent): the MOF/phase-change specific tools.
The wall LJ potentials (`LJ-wall-*`) map to `walllj` (`-wall`/`-wallsigma`/
`-walleps`) and van Hove to `reduce=vanhove`.
