#!/usr/bin/env python3
"""
Generate the itpgcd.bin file for GCD-CPM simulations.
Also output a human-readable text file (same name, .txt) for inspection.

Folding rule: coordinates are mapped into the interval [high-L, high].
If a coordinate > high, subtract L; if a coordinate < high-L, add L.
By default high = L/2 (standard minimum image, interval [-L/2, L/2]).

Usage:
    python generate_itpgcd.py --gro start.gro --top topol.top --output itpgcd.bin

Optional arguments:
    --rcutoff 1.2
    --freqCal 1                  # potential calculation frequency in pme.c
    --freqOut 100                # potential output frequency in pme.c
    --calc-q-freq 1              # charge calculation frequency in force.c
    --out-q-freq 100             # charge output frequency in force.c
    --tmpgcd 0.0                 # tmpgcd (time period) in force.c
    --gcdq 0.0                   # GCDQ (constant total charge) in force.c
    --boundary 23.0 23.0
    --boundary2 23.0 23.0
    --electrode-types GRA
    --pot-pos 0.5
    --pot-neg -0.5
    --select-mode type           # options: type, first, position
    --n-electrode 1360           # first mode only
    --fold-high X Y Z            # high threshold for each dimension, default L/2
    --no-fold                    # disable folding
    --split-axis z               # position mode only, splitting axis
    --split-value 0.0            # position mode only, splitting threshold (default: box center)
    --invert                     # position mode only, invert the positive/negative assignment
    --nelectrode-outer N         # number of outer-electrode atoms in force.c (if neither outer nor inner is given, automatically set to the total electrode atom count)
    --nelectrode-inner M         # number of inner-electrode atoms in force.c (if not given, outer is automatically set to the total electrode atom count and inner to 0)
    --period-denominator D       # offsets 0-3: period denominator (default 1)
    --start-period-numerator S   # offsets 4-7: start period numerator (default 0)
    --end-period-numerator E     # offsets 8-11: end period numerator (default 0)
    --curve-mode C               # offsets 12-15: curve mode (default 0)
"""

import struct
import argparse
import re
import sys
import os

def read_gro(filename):
    """Read a gro file and return the atom list (resname, atomname, x, y, z) and box size"""
    with open(filename, 'r') as f:
        lines = f.readlines()
    n_atoms = int(lines[1].strip())
    atoms = []
    for line in lines[2:2+n_atoms]:
        try:
            resname = line[5:10].strip()
            atomname = line[10:15].strip()
            x = float(line[20:28].strip())
            y = float(line[28:36].strip())
            z = float(line[36:44].strip())
        except (ValueError, IndexError):
            parts = line.split()
            if len(parts) >= 7:
                resname = parts[0]
                atomname = parts[1]
                x, y, z = map(float, parts[3:6])
            else:
                raise ValueError(f"Cannot parse atom line: {line}")
        atoms.append((resname, atomname, x, y, z))
    box_line = lines[-1].strip().split()
    box = list(map(float, box_line))
    if len(box) >= 3:
        box = box[:3]
    else:
        box = [0.0, 0.0, 0.0]
    return atoms, box

def read_topology(filename):
    """Read molecule types and counts from a top file"""
    mols = []
    with open(filename, 'r') as f:
        in_mol = False
        for line in f:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
            if line.startswith('[') and 'molecules' in line.lower():
                in_mol = True
                continue
            if in_mol and line.startswith('['):
                break
            if in_mol:
                parts = line.split()
                if len(parts) >= 2:
                    mols.append((parts[0], int(parts[1])))
    return mols

def pbc_fold_robust(coord, L, high, max_iter=100):
    """
    Fold the coordinate into the interval [high-L, high] iteratively, ensuring convergence.
    """
    val = coord
    for _ in range(max_iter):
        if val > high:
            val -= L
        elif val < high - L:
            val += L
        else:
            break
    # if still out of range, possibly L<=0 or a numerical issue; clamp it
    if val > high:
        val = high
    elif val < high - L:
        val = high - L
    return round(val, 12)

def write_itpgcd_bin(filename,
                     period_denominator, start_period_numerator, end_period_numerator, curve_mode,
                     tmpgcd, gcdq,
                     nelectrode, nelectrode_outer, nelectrode_inner,
                     calc_q_freq, out_q_freq,
                     NAllAtoms, rcutoff, freqCal, freqOut,
                     boundary, boundary2,
                     N, coords, pots, ids):
    with open(filename, 'wb') as f:
        # offsets 0-15: 4 meaningful ints
        f.write(struct.pack('iiii',
                            period_denominator,
                            start_period_numerator,
                            end_period_numerator,
                            curve_mode))
        # offsets 16-23: tmpgcd (double)
        f.write(struct.pack('d', tmpgcd))
        # offsets 24-31: GCDQ (double)
        f.write(struct.pack('d', gcdq))
        # offsets 32-51: 5 ints (force.c parameters)
        f.write(struct.pack('iiiii',
                            nelectrode,
                            nelectrode_outer,
                            nelectrode_inner,
                            calc_q_freq,
                            out_q_freq))
        # offsets 52-55: NAllAtoms (int)
        f.write(struct.pack('i', NAllAtoms))
        # offsets 56-63: rcutoff (double)
        f.write(struct.pack('d', rcutoff))
        # offsets 64-67: freqCal (int)
        f.write(struct.pack('i', freqCal))
        # offsets 68-71: freqOut (int)
        f.write(struct.pack('i', freqOut))
        # offsets 72-79: boundary[0] (double)
        f.write(struct.pack('d', boundary[0]))
        # offsets 80-87: boundary[1] (double)
        f.write(struct.pack('d', boundary[1]))
        # offsets 88-95: boundary2[0] (double)
        f.write(struct.pack('d', boundary2[0]))
        # offsets 96-103: boundary2[1] (double)
        f.write(struct.pack('d', boundary2[1]))
        # offsets 104-107: NUserSelectGrid (int)
        f.write(struct.pack('i', N))
        # loop to write the data of each point
        for i in range(N):
            x, y, z = coords[i]
            f.write(struct.pack('d', x))
            f.write(struct.pack('d', y))
            f.write(struct.pack('d', z))
            f.write(struct.pack('d', pots[i]))
            f.write(struct.pack('i', ids[i]))

def write_itpgcd_txt(filename,
                     period_denominator, start_period_numerator, end_period_numerator, curve_mode,
                     tmpgcd, gcdq,
                     nelectrode, nelectrode_outer, nelectrode_inner,
                     calc_q_freq, out_q_freq,
                     NAllAtoms, rcutoff, freqCal, freqOut,
                     boundary, boundary2,
                     N, coords, pots, ids):
    with open(filename, 'w') as f:
        f.write("=== itpgcd.bin contents (byte-order details) ===\n")
        f.write(f"offset 0-3   (period_denominator)     : {period_denominator}\n")
        f.write(f"offset 4-7   (start_period_numerator) : {start_period_numerator}\n")
        f.write(f"offset 8-11  (end_period_numerator)   : {end_period_numerator}\n")
        f.write(f"offset 12-15 (curve_mode)             : {curve_mode}\n")
        f.write(f"offset 16-23 (tmpgcd)                 : {tmpgcd:.6f}\n")
        f.write(f"offset 24-31 (GCDQ)                   : {gcdq:.6f}\n")
        f.write(f"offset 32-35 (NelectrodeAtom)          : {nelectrode}\n")
        f.write(f"offset 36-39 (NelectrodeAtomOuter)     : {nelectrode_outer}\n")
        f.write(f"offset 40-43 (NelectrodeAtomInner)     : {nelectrode_inner}\n")
        f.write(f"offset 44-47 (CalcQfreq)              : {calc_q_freq}\n")
        f.write(f"offset 48-51 (OutQfreq)               : {out_q_freq}\n")
        f.write(f"offset 52-55 (NAllAtoms)              : {NAllAtoms}\n")
        f.write(f"offset 56-63 (rcutoff)                : {rcutoff:.6f}\n")
        f.write(f"offset 64-67 (freqCal)                : {freqCal}\n")
        f.write(f"offset 68-71 (freqOut)                : {freqOut}\n")
        f.write(f"offset 72-79 (boundary[0])            : {boundary[0]:.6f}\n")
        f.write(f"offset 80-87 (boundary[1])            : {boundary[1]:.6f}\n")
        f.write(f"offset 88-95 (boundary2[0])           : {boundary2[0]:.6f}\n")
        f.write(f"offset 96-103(boundary2[1])           : {boundary2[1]:.6f}\n")
        f.write(f"offset 104-107(NUserSelectGrid)       : {N}\n")
        f.write("Atom list (index, global ID, coordinates, pot):\n")
        for i in range(N):
            x, y, z = coords[i]
            f.write(f"{i:4d}: id={ids[i]:4d}, coord=({x:12.6f}, {y:12.6f}, {z:12.6f}), pot={pots[i]:8.6f}\n")

def main():
    parser = argparse.ArgumentParser(description='Generate itpgcd.bin and text dump')
    parser.add_argument('--gro', required=True, help='Input conf.gro file')
    parser.add_argument('--top', required=True, help='Input topol.top file')
    parser.add_argument('--output', default='itpgcd.bin', help='Output itpgcd.bin (also generates .txt unless --no-txt)')
    # pme.c parameters
    parser.add_argument('--rcutoff', type=float, default=1.2)
    parser.add_argument('--freqCal', type=int, default=1)
    parser.add_argument('--freqOut', type=int, default=100)
    parser.add_argument('--boundary', type=float, nargs=2, default=[23.0, 23.0])
    parser.add_argument('--boundary2', type=float, nargs=2, default=[23.0, 23.0])
    # force.c parameters
    parser.add_argument('--tmpgcd', type=float, default=0.0, help='tmpgcd (time period) used in force.c')
    parser.add_argument('--gcdq', type=float, default=0.0, help='GCDQ (constant total charge) used in force.c')
    parser.add_argument('--calc-q-freq', type=int, default=1, help='CalcQfreq in force.c')
    parser.add_argument('--out-q-freq', type=int, default=100, help='OutQfreq in force.c')
    # inner/outer layer parameters
    parser.add_argument('--nelectrode-outer', type=int, default=None,
                        help='NelectrodeAtomOuter in force.c (if not set and inner not set, auto = total electrode atoms)')
    parser.add_argument('--nelectrode-inner', type=int, default=None,
                        help='NelectrodeAtomInner in force.c (if not set, outer auto = total electrode atoms, inner=0)')
    # four leading integer parameters (new)
    parser.add_argument('--period-denominator', type=int, default=1,
                        help='Period denominator (int) for offset 1')
    parser.add_argument('--start-period-numerator', type=int, default=0,
                        help='Start period numerator (int) for offset 4')
    parser.add_argument('--end-period-numerator', type=int, default=0,
                        help='End period numerator (int) for offset 8')
    parser.add_argument('--curve-mode', type=int, default=0,
                        help='Curve mode (int) for offset 12')
    # selection mode related
    parser.add_argument('--electrode-types', nargs='+', default=['GRA'],
                        help='Residue names of electrode atoms')
    parser.add_argument('--pot-pos', type=float, default=0.5)
    parser.add_argument('--pot-neg', type=float, default=-0.5)
    parser.add_argument('--select-mode', choices=['type', 'first', 'position'], default='type',
                        help='How to select electrode atoms: type (by residue name), first (first N atoms), position (filter by name then split by coordinate)')
    parser.add_argument('--n-electrode', type=int, default=1360, help='Number of electrode atoms (only for first mode)')
    parser.add_argument('--fold-high', type=float, nargs=3, default=None,
                        help='High thresholds for X Y Z (default: L/2 for each axis), maps coords to [high-L, high]')
    parser.add_argument('--no-fold', dest='apply_fold', action='store_false', default=True,
                        help='Disable coordinate folding (folding is enabled by default)')
    parser.add_argument('--no-txt', action='store_true', help='Do not generate text file')
    parser.add_argument('--split-axis', choices=['x', 'y', 'z'], default='z',
                        help='Axis for splitting electrodes in position mode (default: z)')
    parser.add_argument('--split-value', type=float, default=None,
                        help='Splitting threshold along the chosen axis (default: half of box length)')
    parser.add_argument('--invert', action='store_true', default=False,
                        help='Invert positive/negative assignment (position mode only)')
    args = parser.parse_args()

    # read atoms and box
    try:
        atoms, box = read_gro(args.gro)
    except Exception as e:
        print(f"Error reading GRO file '{args.gro}': {e}")
        sys.exit(1)

    try:
        mols = read_topology(args.top)
    except Exception as e:
        print(f"Error reading topology file '{args.top}': {e}")
        sys.exit(1)

    NAllAtoms = len(atoms)
    print(f"Total atoms: {NAllAtoms}, Box: {box}")

    # determine the fold high thresholds
    if args.fold_high is None:
        highs = [L/2 for L in box]
    else:
        highs = list(args.fold_high)
    print(f"Fold high thresholds: X={highs[0]:.6f}, Y={highs[1]:.6f}, Z={highs[2]:.6f}")
    print(f"Resulting intervals: X=[{highs[0]-box[0]:.6f}, {highs[0]:.6f}], "
          f"Y=[{highs[1]-box[1]:.6f}, {highs[1]:.6f}], Z=[{highs[2]-box[2]:.6f}, {highs[2]:.6f}]")

    axis_index = {'x':0, 'y':1, 'z':2}[args.split_axis]

    # ---------- select electrode atoms (i.e. virtual points) ----------
    if args.select_mode == 'type':
        selected = []
        for idx, (resname, _, _, _, _) in enumerate(atoms):
            base = re.sub(r'^[0-9]+', '', resname)
            if base in args.electrode_types:
                selected.append(idx)
        if len(selected) == 0:
            print(f"Error: No atoms found with residue types {args.electrode_types}")
            sys.exit(1)

        coords_pos, ids_pos, coords_neg, ids_neg = [], [], [], []
        for idx in selected:
            resname = atoms[idx][0]
            base = re.sub(r'^[0-9]+', '', resname)
            if base == args.electrode_types[0]:
                coords_pos.append((atoms[idx][2], atoms[idx][3], atoms[idx][4]))
                ids_pos.append(idx)
            elif len(args.electrode_types) > 1 and base == args.electrode_types[1]:
                coords_neg.append((atoms[idx][2], atoms[idx][3], atoms[idx][4]))
                ids_neg.append(idx)

        if len(args.electrode_types) == 1:
            print("Warning: Only one electrode type provided. The selected atoms will be split into two equal halves "
                  "for positive and negative potentials.")
            all_coords = coords_pos
            all_ids = ids_pos
            mid = len(all_coords) // 2
            coords_pos = all_coords[:mid]
            ids_pos = all_ids[:mid]
            coords_neg = all_coords[mid:]
            ids_neg = all_ids[mid:]

        # apply folding
        if args.apply_fold:
            fold_func = lambda c: (pbc_fold_robust(c[0], box[0], highs[0]),
                                   pbc_fold_robust(c[1], box[1], highs[1]),
                                   pbc_fold_robust(c[2], box[2], highs[2]))
            coords_pos = [fold_func(c) for c in coords_pos]
            coords_neg = [fold_func(c) for c in coords_neg]
        else:
            coords_pos = [(round(x,12), round(y,12), round(z,12)) for x,y,z in coords_pos]
            coords_neg = [(round(x,12), round(y,12), round(z,12)) for x,y,z in coords_neg]

        coords = coords_pos + coords_neg
        ids = ids_pos + ids_neg
        N = len(coords)
        pots = [args.pot_pos] * len(coords_pos) + [args.pot_neg] * len(coords_neg)
        print(f"Selected {len(coords_pos)} positive and {len(coords_neg)} negative electrode atoms")

    elif args.select_mode == 'first':
        N = args.n_electrode
        if N > NAllAtoms:
            print(f"Error: n-electrode ({N}) > total atoms ({NAllAtoms})")
            sys.exit(1)
        coords = []
        ids = []
        for idx in range(N):
            x, y, z = atoms[idx][2], atoms[idx][3], atoms[idx][4]
            if args.apply_fold:
                x = pbc_fold_robust(x, box[0], highs[0])
                y = pbc_fold_robust(y, box[1], highs[1])
                z = pbc_fold_robust(z, box[2], highs[2])
            else:
                x, y, z = round(x,12), round(y,12), round(z,12)
            coords.append((x, y, z))
            ids.append(idx)
        mid = N // 2
        n_pos = mid
        n_neg = N - mid
        pots = [args.pot_pos] * n_pos + [args.pot_neg] * n_neg
        print(f"Selected first {N} atoms: {n_pos} positive, {n_neg} negative")

    elif args.select_mode == 'position':
        selected = []
        for idx, (resname, _, _, _, _) in enumerate(atoms):
            base = re.sub(r'^[0-9]+', '', resname)
            if base in args.electrode_types:
                selected.append(idx)
        if len(selected) == 0:
            print(f"Error: No atoms found with residue types {args.electrode_types}")
            sys.exit(1)

        raw_coords = [(atoms[i][2], atoms[i][3], atoms[i][4]) for i in selected]
        raw_ids = list(selected)
        if args.apply_fold:
            folded_coords = []
            for x, y, z in raw_coords:
                fx = pbc_fold_robust(x, box[0], highs[0])
                fy = pbc_fold_robust(y, box[1], highs[1])
                fz = pbc_fold_robust(z, box[2], highs[2])
                folded_coords.append((fx, fy, fz))
        else:
            folded_coords = [(round(x,12), round(y,12), round(z,12)) for x, y, z in raw_coords]

        if args.split_value is None:
            split_val = box[axis_index] / 2.0
            print(f"No --split-value provided, using box[{args.split_axis}]/2 = {split_val:.6f}")
        else:
            split_val = args.split_value

        coords_pos, ids_pos = [], []
        coords_neg, ids_neg = [], []
        for (x, y, z), idx in zip(folded_coords, raw_ids):
            coord_val = (x, y, z)[axis_index]
            if coord_val >= split_val:
                coords_pos.append((x, y, z))
                ids_pos.append(idx)
            else:
                coords_neg.append((x, y, z))
                ids_neg.append(idx)

        if args.invert:
            coords_pos, coords_neg = coords_neg, coords_pos
            ids_pos, ids_neg = ids_neg, ids_pos
            print("Positive/negative assignment inverted.")

        coords = coords_pos + coords_neg
        ids = ids_pos + ids_neg
        N = len(coords)
        pots = [args.pot_pos] * len(coords_pos) + [args.pot_neg] * len(coords_neg)
        print(f"Position mode: using axis '{args.split_axis}', split at {split_val:.6f}")
        print(f"  Positive electrode: {len(coords_pos)} atoms (coord >= {split_val:.6f})")
        print(f"  Negative electrode: {len(coords_neg)} atoms (coord < {split_val:.6f})")

    else:
        print(f"Unknown select mode: {args.select_mode}")
        sys.exit(1)

    # ---------- determine the inner/outer layer parameters for force.c ----------
    # NelectrodeAtom = number of selected atoms N
    nelectrode = N

    # if the user did not set --nelectrode-inner (i.e. None)
    if args.nelectrode_inner is None:
        # set outer to the total electrode atom count and inner to 0
        nelectrode_outer = N
        nelectrode_inner = 0
        print(f"Auto-set NelectrodeAtomOuter = {nelectrode_outer}, NelectrodeAtomInner = {nelectrode_inner} (no --nelectrode-inner provided)")
    else:
        # the user explicitly specified the inner count; outer uses the user-specified value (default 0 if not given)
        nelectrode_outer = args.nelectrode_outer if args.nelectrode_outer is not None else 0
        nelectrode_inner = args.nelectrode_inner
        print(f"Using user-specified outer={nelectrode_outer}, inner={nelectrode_inner}")

    # other force.c parameters
    calc_q_freq = args.calc_q_freq
    out_q_freq = args.out_q_freq

    # ---------- write binary ----------
    write_itpgcd_bin(args.output,
                     args.period_denominator,
                     args.start_period_numerator,
                     args.end_period_numerator,
                     args.curve_mode,
                     args.tmpgcd, args.gcdq,
                     nelectrode, nelectrode_outer, nelectrode_inner,
                     calc_q_freq, out_q_freq,
                     NAllAtoms, args.rcutoff, args.freqCal, args.freqOut,
                     args.boundary, args.boundary2,
                     N, coords, pots, ids)
    print(f"Binary written: {args.output}")

    if not args.no_txt:
        txtfile = os.path.splitext(args.output)[0] + '.txt'
        write_itpgcd_txt(txtfile,
                         args.period_denominator,
                         args.start_period_numerator,
                         args.end_period_numerator,
                         args.curve_mode,
                         args.tmpgcd, args.gcdq,
                         nelectrode, nelectrode_outer, nelectrode_inner,
                         calc_q_freq, out_q_freq,
                         NAllAtoms, args.rcutoff, args.freqCal, args.freqOut,
                         args.boundary, args.boundary2,
                         N, coords, pots, ids)
        print(f"Text written: {txtfile}")

if __name__ == '__main__':
    main()