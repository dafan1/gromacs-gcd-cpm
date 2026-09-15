#!/usr/bin/env bash
#
# P0 validation: cross-check g_gcd_analysis against the GROMACS built-in tools
# (g_density for the number density, g_rdf for the radial distribution) on a
# real system.  The built-ins read the index groups from stdin, so the group
# names are piped in.
#
# Usage:
#   p0_validate.sh <build_dir> <system_dir> [index.ndx] [ref] [sel] [t_end]
#
# Example (MXENE 10V_350K_7):
#   p0_validate.sh build build/mxene/10V_350K_7 index.ndx ANI ANI 0.495
#
# Outputs (in ./p0_work): g_density/g_rdf reference files, g_gcd_analysis
# outputs, and the printed max abs/rel differences.
set -e

BUILD=${1:?usage: p0_validate.sh <build_dir> <system_dir> [index.ndx] [ref] [sel] [t_end]}
SYS=${2:?system dir with run.tpr and run.trr}
NDX=${3:-index.ndx}
REF=${4:-ANI}
SEL=${5:-ANI}
TEND=${6:-0.495}

TOOLS=$BUILD/src/tools
WORK=${P0_WORK:-p0_work}
SL=${P0_SL:-140}      # g_density slices
RMAX=${P0_RMAX:-1.5}  # rdf range (nm)
NBINR=${P0_NBINR:-100} # rdf bins
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$WORK"
cd "$WORK"

echo "== number density of $REF (g_density vs g_gcd_analysis) =="
printf '%s\n' "$REF" | "$TOOLS/g_density_d" \
    -f "$SYS/run.trr" -s "$SYS/run.tpr" -n "$SYS/$NDX" \
    -dens number -d Z -sl "$SL" -b 0 -e "$TEND" -o gdens.xvg >/dev/null 2>&1

cat > cfg_density <<EOF
region all = slab(z, 0, 28)
out dens density all avg z:${SL}:0:28
EOF
"$TOOLS/g_gcd_analysis_d" \
    -f "$SYS/run.trr" -s "$SYS/run.tpr" -n "$SYS/$NDX" \
    -ref "$REF" -cen 2 -config cfg_density -b 0 -e 100 -o mine >/dev/null 2>&1
python3 "$SCRIPT_DIR/cmp_xvg.py" gdens.xvg mine.dens.dat

echo "== rdf $REF-$SEL (g_rdf vs g_gcd_analysis) =="
printf '%s\n%s\n' "$REF" "$SEL" | "$TOOLS/g_rdf_d" \
    -f "$SYS/run.trr" -s "$SYS/run.tpr" -n "$SYS/$NDX" \
    -rdf mol_com -bin 0.015 -ng 1 -b 0 -e "$TEND" -o grdf.xvg >/dev/null 2>&1

cat > cfg_rdf <<EOF
region all = slab(z, 0, 28)
out rdf rdf all avg r:${NBINR}:0:${RMAX}
EOF
"$TOOLS/g_gcd_analysis_d" \
    -f "$SYS/run.trr" -s "$SYS/run.tpr" -n "$SYS/$NDX" \
    -ref "$REF" -sel "$SEL" -cen 2 -config cfg_rdf -b 0 -e 100 -o mine >/dev/null 2>&1

echo "-- raw index compare --"
python3 "$SCRIPT_DIR/cmp_xvg.py" grdf.xvg mine.rdf.dat --lo 0.05 --hi 1.3
echo "-- interpolated (bin-alignment corrected) --"
python3 "$SCRIPT_DIR/cmp_xvg.py" grdf.xvg mine.rdf.dat --lo 0.05 --hi 1.3 --interp

echo "done. see $WORK/"
