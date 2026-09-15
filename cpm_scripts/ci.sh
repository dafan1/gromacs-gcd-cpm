#!/usr/bin/env bash
#
# CI entry point for the GCD/CPM post-analysis tools.
#
#   ci.sh [build_dir] [system_dir]
#
# Runs, in order:
#   1. the analysis-kernel unit tests          (cpm_scripts/tests/run.sh)
#   2. the golden regression on the LJ system  (cpm_scripts/regression/run.sh)
#   3. the P0 cross-check against GROMACS built-ins (p0_validate.sh), only if a
#      system directory with run.tpr/run.trr is given or found under
#      build/mxene/10V_350K_7.
#
# Exits non-zero on the first failure.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
BUILD=${1:-$ROOT/build}
BUILD=$(cd "$BUILD" && pwd)
SYS=${2:-$ROOT/build/mxene/10V_350K_7}

echo "== unit tests =="
bash "$HERE/tests/run.sh" "$BUILD"

echo "== regression =="
bash "$HERE/regression/run.sh" "$BUILD"

if [ -f "$SYS/run.tpr" ] && [ -f "$SYS/run.trr" ]; then
    echo "== P0 cross-check ($SYS) =="
    export P0_WORK=$(mktemp -d)
    trap 'rm -rf "$P0_WORK"' EXIT
    bash "$HERE/p0_validate.sh" "$BUILD" "$SYS"
else
    echo "== P0 cross-check skipped (no run.tpr/run.trr in $SYS) =="
fi

echo "CI OK"
