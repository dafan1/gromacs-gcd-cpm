#!/usr/bin/env bash
#
# Regression test for g_gcd_analysis on the bundled LJ system.
#
#   run.sh [build_dir]           # build_dir defaults to ./build
#
# Runs every observable, compares the data (ignoring '#' header lines) against
# the golden files in regression/golden, and reports PASS/FAIL.  Set
# REGRESSION_WORK to choose the scratch directory (default regression/work).
# Use REGRESSION_UPDATE=1 to refresh the golden files from the current build.
set -e

BUILD=${1:-build}
BUILD=$(cd "$BUILD" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
SYS=$HERE/system
GOLD=$HERE/golden
WORK=${REGRESSION_WORK:-$HERE/work}

if [ ! -x "$BUILD/src/tools/g_gcd_analysis_d" ]; then
    echo "ERROR: $BUILD/src/tools/g_gcd_analysis_d not found (build first)"
    exit 2
fi

mkdir -p "$WORK"
cd "$WORK"

"$BUILD/src/tools/g_gcd_analysis_d" \
    -f "$SYS/run.trr" -s "$SYS/run.tpr" -n "$SYS/index.ndx" \
    -ref System -sel System -selgroups System -cutoff 0.6 \
    -molmode 0 -cen 2 -pA1 0 -pA2 1 -pA3 2 -orient 1 \
    -rmin 0 -rmax 0.6 -kmax 3 -kdim 2 -dx 0.5 -ratom 0.15 -probe 0 \
    -nt 1 \
    -config "$HERE/regression.cfg" -o out >/dev/null 2>&1

if [ "${REGRESSION_UPDATE:-0}" = "1" ]; then
    mkdir -p "$GOLD"
    for f in "$WORK"/out.*; do
        cp "$f" "$GOLD/$(basename "$f")"
    done
    echo "golden updated ($(ls "$GOLD" | wc -l) files)"
    exit 0
fi

if [ ! -d "$GOLD" ]; then
    echo "ERROR: no golden directory; run with REGRESSION_UPDATE=1 first"
    exit 2
fi

fail=0
n=0
for g in "$GOLD"/out.*; do
    b=$(basename "$g")
    n=$((n + 1))
    if [ ! -f "$WORK/$b" ]; then
        echo "FAIL $b (missing)"
        fail=1
        continue
    fi
    if ! diff <(grep -v '^#' "$g") <(grep -v '^#' "$WORK/$b") >/dev/null; then
        echo "FAIL $b"
        fail=1
    fi
done

if [ "$fail" = "0" ]; then
    echo "PASS: $n files match the golden output"
else
    echo "REGRESSION FAILED (see $WORK vs $GOLD)"
    exit 1
fi
