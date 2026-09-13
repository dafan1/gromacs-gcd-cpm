# CPM / GCD helper scripts

Auxiliary Python scripts for preparing inputs and analysing the GCD/CPM
(constant-potential / constant-current) simulations. They are kept here so
that the workflow does not depend on any external tool distribution.

## Scripts

| Script | Purpose |
|---|---|
| `Generate_Itpgcd_Bin.py` | Build `itpgcd.bin` (electrode positions, prescribed potentials, polarity, `P`/`Q`, cycle mode, frequencies) from a `.gro` + `.top`. |
| `itpgcd_bin_to_txt.py` | Dump `itpgcd.bin` to a human-readable text file (record order). |
| `Extract_Electrode_Charges.py` | Extract per-electrode charges from `out_charge.txt` for a single run. |
| `Extract_Electrode_Charges_All_2.py` | Same, for many runs/directories (batch comparison). |
| `Memristor_Analysis.py` | Memristor analysis (Q-V / G-V / I-V loops, switching ratio, ...). |
| `Generate_Inverse_Matrix.py` | Reference implementation of the N+1 / N+2 inverse (now superseded by the `g_gcd_matrix` GROMACS tool). |

## Generating `itpgcd.bin`

```bash
python3 Generate_Itpgcd_Bin.py \
    --gro start.gro --top topol.top \
    --output itpgcd.bin \
    --select-mode position --electrode-types GRA \
    --pot-pos 10 --pot-neg -10 \
    --curve-mode -8 --gcdq 10 --tmpgcd 200
```

Key options (see `--help` for all):

* `--select-mode {type,first,position}` and `--electrode-types` select which
  atoms are electrodes; `--invert` swaps the positive/negative assignment.
* `--pot-pos/--pot-neg` set `UserSetPot`; the sign defines the two electrode
  groups (used by the matrix builder and the charge output).
* `--curve-mode` is `CPMVoltageMode`: `>= 0` constant potential (CPM),
  `-1 .. -9` constant current (GCD, shape = `|mode|`).
* `--gcdq` (`GCDQ`) and `--tmpgcd` (`P`, in ps) set the GCD current amplitude
  and period. The original single-hump triangle is `--curve-mode -8` with
  `--tmpgcd` equal to twice the single-hump period.

## Notes / pitfalls

* **`out_charge.txt` is in electrode-record order, not atom order.**
  The code writes `ElectrodeQ[rec] = chargeA[atom_of_record(rec)]`, so when
  interpreting the columns use the record order of `itpgcd.bin`
  (`UserElectrodeID[rec]`), not the global atom index.
* `Generate_Inverse_Matrix.py` is kept for reference only. Prefer the
  `g_gcd_matrix` tool built with this GROMACS tree:
  * `g_gcd_matrix -f MatrixA.bin -o inv_MatrixA_cc.bin -m1`  (CPM, N+1)
  * `g_gcd_matrix -f MatrixA.bin -o invM2.bin -m2 -control itpgcd.bin`  (GCD, N+2)
  It reads the electrode polarity from `itpgcd.bin` and inverts in double
  precision.
