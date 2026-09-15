# GROMACS 4.6.7 with GCD-CPM

A modified version of [GROMACS](http://www.gromacs.org) 4.6.7 that adds the
**GCD-CPM** method (galvanostatic charge–discharge / constant-potential
electrochemistry) for polarizable electrodes. It targets simulations of
supercapacitors and memristor-like devices where the electrode charge is
determined self-consistently (constant potential) or driven by a prescribed
current (constant current).

The GCD-CPM core is based on the original implementation and extends it with
thread-MPI (domain-decomposition) support, constant-current waveforms, a
restart of the charge waveform, and a set of input/matrix helper tools.

## Features

- **CPM (constant potential)** — the electrode charges are re-solved every
  `CalcQfreq` steps so that every electrode site sits at a prescribed
  potential. The applied potential follows one of the CPM waveforms
  (`CPMVoltageMode` 0–9: constant, square, triangle, sine, and positive /
  rectified variants).
- **GCD (constant current)** — a **negative** `CPMVoltageMode` (−1 … −9)
  selects constant current; `|mode|` selects the same waveform shapes, now
  driving the electrode charge (the current is its time derivative). GCD uses
  an N+2 inverse matrix instead of the CPM N+1 matrix.
- **Multi-rank** — runs with `-ntmpi N` (thread-MPI / domain decomposition).
  The electrode solve is distributed: the matrix-vector product is row-split
  across ranks with a reduction, and each rank only loads its own matrix rows.
  `-npme 0` is required (no separate PME ranks); `-pd` (particle decomposition)
  is not supported.
- **Restart** — the charge-waveform phase is not part of the GROMACS
  checkpoint, so a dedicated state file (`gcd_cpm_restart.dat`) stores the
  phase, counters and output accumulators. Continuations with `-cpi` keep the
  waveform exactly where it stopped.
- **Helper tools** to build the electrode matrices and to inspect them.

## Building

Requires CMake (2.8+) and a C/C++ compiler. A typical build of this tree:

```bash
mkdir build && cd build
cmake .. -DGMX_THREAD_MPI=ON -DGMX_OPENMP=ON -DGMX_DOUBLE=ON \
         -DCMAKE_BUILD_TYPE=Release
make -j
```

The main binary is `build/src/kernel/mdrun_d` (double precision). The helper
tools are `build/src/tools/g_gcd_rawmatrix_d`, `g_gcd_matrix_d` and
`g_gcd_convert_d`.

## Running

The GCD/CPM method is configured through the `itpgcd.bin` control file and a
few extra `mdrun` options:

| Option | Default | Meaning |
|---|---|---|
| `-cpmcontrol` | `itpgcd.bin` | electrode/control file |
| `-cpmmatrix`  | `inv_MatrixA_cc.bin` | inverse electrode matrix |
| `-cpmmatrix2` | `MatrixA.bin` | extra matrix (rerun helper only) |
| `-cpmvoltage` | `BulkOUT.dat` | potential / charge output file |
| `-cpmcharge`  | `out_charge.txt` | per-electrode charge output |
| `-cpmrestart` | `gcd_cpm_restart.dat` | restart state (waveform phase) |
| `-cpmdump`    | off | per-electrode charge+potential dump (`<prefix>.dump`) for offline analysis |
| `-cpmdumpgrid`| off | PME potential grid dump (`<prefix>.grid`; DD writes one file per rank) |

Constant-potential example:

```bash
mdrun_d -s run -deffnm run -ntmpi 4 -ntomp 1 \
        -cpmcontrol sys.itpgcd.bin -cpmmatrix sys.invM_N1.bin
```

Constant-current example (the control file carries a negative
`CPMVoltageMode`; the N+2 matrix is built with `g_gcd_matrix -m2`):

```bash
mdrun_d -s run -deffnm run -ntmpi 4 -ntomp 1 \
        -cpmcontrol sys_gcd.itpgcd.bin -cpmmatrix sys.invM_N2.bin
```

## Input files

- **`itpgcd.bin`** — the GCD/CPM control file: cycle parameters, `P`/`Q`,
  `CPMVoltageMode`, frequencies, and one record per electrode site
  (position, prescribed potential / sign, global atom id). Build it with
  `cpm_scripts/Generate_Itpgcd_Bin.py`.
- **`inv_MatrixA_cc.bin`** — the pre-computed inverse electrode interaction
  matrix. CPM uses the N+1 system, GCD the N+2 system; build it with
  `g_gcd_matrix`.
- **`MatrixA.bin`** — the raw N×N electrode interaction matrix (input of
  `g_gcd_matrix`); build it with `g_gcd_rawmatrix`.

## Helper tools

- **`g_gcd_rawmatrix`** — build the raw electrode interaction matrix A (N×N)
  from a `.gro` file using the Ewald electrode kernel (port of the itptools
  `matrix` sub-program). The electrode atoms are the first N atoms.
- **`g_gcd_matrix`** — invert A into the CPM N+1 system (`-m1`) or the GCD
  N+2 system (`-m2 -control itpgcd.bin`), in double precision.
- **`g_gcd_convert`** — convert the matrices between binary (row-major
  float32) and text.
- **`g_gcd_analysis`** — universal trajectory analyser (density, RDF, energy,
  coordination/association, VACF/MSD/ACF, structure factor, clusters, …).
  See the user manual.
- **`g_gcd_electrode`** — analyse the `-cpmdump` output (electrode charge /
  current / potential time series, current autocorrelation, Green–Kubo
  integral, positional binning).
- **`g_gcd_couple`** — interpolate the `-cpmdumpgrid` potential at ion
  positions (potential of mean force, local electric field).

See `docs/gcd_cpm_status.md` for the full command reference, the project
parameters (`-ewald 3.0967`, `-k …`) and validation notes, and
`docs/gcd_cpm_postanalysis_manual.md` for the post-analysis toolkit
(design: `docs/gcd_cpm_postanalysis.md`).

## Python helpers

`cpm_scripts/` contains helper Python scripts (control-file generation,
electrode-charge extraction, memristor analysis); see its `README.md`.

## Output

- **`BulkOUT.dat`** (`-cpmvoltage`): bulk potential, average positive- and
  negative-electrode potential, and then, for CPM, the prescribed potentials,
  or, for GCD, the applied **charge** (e) and **current** (e/ps).
- **`out_charge.txt`** (`-cpmcharge`): the per-electrode charges, **in
  electrode-record order** (not atom order — use the `UserElectrodeID` mapping
  from `itpgcd.bin`).

## Caveats

- Only `-npme 0` (all ranks do PP+PME) and domain decomposition; `-pd` and
  separate PME ranks abort with a clear error.
- No GPU support.
- The electrode-bulk forces are added, but their virial contribution is not,
  so the method is intended for NVT runs (the electrodes are frozen,
  `T-electrode = 0`).
- Only two electrode groups (positive/negative) are supported.

## License

This distribution is a derivative work of GROMACS 4.6.7, which is distributed
under the **GNU Lesser General Public License, version 2.1 (LGPL-2.1)**. The
GCD-CPM modifications and the additional tools are distributed under the same
license. See `COPYING` for the full license text and the notices for the
third-party code included in GROMACS, and `LICENSE` for the license notice of
this distribution.

## Method reference

The GCD-CPM method used here was introduced in:

> Zeng, L., Wu, T., Ye, T., Mo, T., Qiao, R. & Feng, G. Modeling galvanostatic
> charge–discharge of nanoporous supercapacitors. *Nature Computational Science*
> **1**, 725–731 (2021). https://doi.org/10.1038/s43588-021-00153-5

This distribution is based on the publicly-released implementation accompanying
that work (Code Ocean, https://doi.org/10.24433/co.5990421.V1). If you use the
GCD-CPM method, please cite the paper above.

## Attribution

Based on GROMACS 4.6.7, Copyright (c) 1991–2000, University of Groningen, The
Netherlands; Copyright (c) 2001–2013, the GROMACS development team. If you use
GROMACS in published work, please cite GROMACS.

## Disclaimer

This work is based on the **publicly-released** GCD-CPM implementation (a
modification of GROMACS 4.6.7) and is independently extended and maintained
here. It is **not affiliated with, endorsed by, or supported by** the original
authors, and no earlier work is responsible for the behavior of this code.
This distribution is provided as-is and without warranty (see `LICENSE`).
