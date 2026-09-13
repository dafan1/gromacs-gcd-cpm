#!/usr/bin/env python3
"""
Convert itpgcd.bin to a human-readable text file showing all fields and their meanings.
Usage: python itpgcd_bin_to_txt.py [itpgcd.bin]
If no input file is given, itpgcd.bin is read by default.
"""

import struct
import sys

def read_itpgcd(filename):
    with open(filename, 'rb') as f:
        data = f.read()
    offset = 0
    
    # offsets 0-15: 4 garbage ints
    trash_ints = struct.unpack_from('iiii', data, offset)
    offset += 4*4
    
    # offsets 16-31: 2 doubles
    tmpgcd = struct.unpack_from('d', data, offset)[0]
    gcdq = struct.unpack_from('d', data, offset+8)[0]
    offset += 2*8
    
    # offsets 32-51: 5 ints (force.c parameters)
    (nelectrode, nelectrode_outer, nelectrode_inner,
     calc_q_freq, out_q_freq) = struct.unpack_from('iiiii', data, offset)
    offset += 5*4
    
    # offsets 52-107: pme.c parameters
    NAllAtoms = struct.unpack_from('i', data, offset)[0]; offset += 4
    rcutoff = struct.unpack_from('d', data, offset)[0]; offset += 8
    freqCal = struct.unpack_from('i', data, offset)[0]; offset += 4
    freqOut = struct.unpack_from('i', data, offset)[0]; offset += 4
    boundary0 = struct.unpack_from('d', data, offset)[0]; offset += 8
    boundary1 = struct.unpack_from('d', data, offset)[0]; offset += 8
    boundary2_0 = struct.unpack_from('d', data, offset)[0]; offset += 8
    boundary2_1 = struct.unpack_from('d', data, offset)[0]; offset += 8
    NUserSelectGrid = struct.unpack_from('i', data, offset)[0]; offset += 4
    
    # loop to read the data of each point
    coords = []
    pots = []
    ids = []
    for i in range(NUserSelectGrid):
        x = struct.unpack_from('d', data, offset)[0]; offset += 8
        y = struct.unpack_from('d', data, offset)[0]; offset += 8
        z = struct.unpack_from('d', data, offset)[0]; offset += 8
        pot = struct.unpack_from('d', data, offset)[0]; offset += 8
        idx = struct.unpack_from('i', data, offset)[0]; offset += 4
        coords.append((x, y, z))
        pots.append(pot)
        ids.append(idx)
    
    return (trash_ints, tmpgcd, gcdq,
            nelectrode, nelectrode_outer, nelectrode_inner,
            calc_q_freq, out_q_freq,
            NAllAtoms, rcutoff, freqCal, freqOut,
            (boundary0, boundary1), (boundary2_0, boundary2_1),
            NUserSelectGrid, coords, ids, pots)

def write_itpgcd_txt(infile, outfile=None):
    if outfile is None:
        outfile = infile.replace('.bin', '.txt')
    
    (trash_ints, tmpgcd, gcdq,
     nelectrode, nelectrode_outer, nelectrode_inner,
     calc_q_freq, out_q_freq,
     NAllAtoms, rcutoff, freqCal, freqOut,
     boundary, boundary2,
     N, coords, ids, pots) = read_itpgcd(infile)
    
    with open(outfile, 'w') as f:
        f.write("=== itpgcd.bin contents parsed (by byte offset) ===\n")
        f.write(f"File: {infile}\n\n")
        
        # header fields
        f.write("[offsets 0-15] 4 garbage ints (unused):\n")
        f.write(f"  0-3  : {trash_ints[0]}\n")
        f.write(f"  4-7  : {trash_ints[1]}\n")
        f.write(f"  8-11 : {trash_ints[2]}\n")
        f.write(f"  12-15: {trash_ints[3]}\n\n")
        
        f.write("[offsets 16-31] force.c related parameters (double):\n")
        f.write(f"  16-23: tmpgcd  = {tmpgcd:.6f}\n")
        f.write(f"  24-31: GCDQ    = {gcdq:.6f}\n\n")
        
        f.write("[offsets 32-51] force.c related parameters (int):\n")
        f.write(f"  32-35: NelectrodeAtom      = {nelectrode}\n")
        f.write(f"  36-39: NelectrodeAtomOuter = {nelectrode_outer}\n")
        f.write(f"  40-43: NelectrodeAtomInner = {nelectrode_inner}\n")
        f.write(f"  44-47: CalcQfreq           = {calc_q_freq}\n")
        f.write(f"  48-51: OutQfreq            = {out_q_freq}\n\n")
        
        f.write("[offsets 52-107] pme.c related parameters:\n")
        f.write(f"  52-55 : NAllAtoms     = {NAllAtoms}\n")
        f.write(f"  56-63 : rcutoff       = {rcutoff:.6f}\n")
        f.write(f"  64-67 : freqCal       = {freqCal}\n")
        f.write(f"  68-71 : freqOut       = {freqOut}\n")
        f.write(f"  72-79 : boundary[0]   = {boundary[0]:.6f}\n")
        f.write(f"  80-87 : boundary[1]   = {boundary[1]:.6f}\n")
        f.write(f"  88-95 : boundary2[0]  = {boundary2[0]:.6f}\n")
        f.write(f"  96-103: boundary2[1]  = {boundary2[1]:.6f}\n")
        f.write(f"  104-107: NUserSelectGrid = {N}\n\n")
        
        f.write("[Atom list] (index, global ID, coordinates, set potential):\n")
        for i in range(N):
            x, y, z = coords[i]
            f.write(f"{i:4d}: id={ids[i]:4d}, coord=({x:12.6f}, {y:12.6f}, {z:12.6f}), pot={pots[i]:8.6f}\n")
        
        f.write("\nNote: the first 52 bytes contain a header shared by force.c and pme.c, but each reads different fields.\n")
        f.write("     NUserSelectGrid should match the number of atoms (in this application).\n")

if __name__ == "__main__":
    infile = sys.argv[1] if len(sys.argv) > 1 else 'itpgcd.bin'
    outfile = infile.replace('.bin', '.txt')
    write_itpgcd_txt(infile, outfile)
    print(f"Conversion done, output file: {outfile}")