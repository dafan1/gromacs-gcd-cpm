#!/usr/bin/env bash
#
# Build and run the GCD/CPM analysis-kernel unit tests.
#
#   run.sh [build_dir]      # build_dir defaults to ./build
#
# Compiles cpm_scripts/tests/unit_gcd.c against the headers and the built
# libgmx (which contains gcd_analysis.c) and runs it.  Exits non-zero if any
# check fails.
set -e

BUILD=${1:-build}
BUILD=$(cd "$BUILD" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

CC=${CC:-cc}
LIB="$BUILD/src/gmxlib/libgmx_d.so.8"

if [ ! -f "$LIB" ]; then
    echo "ERROR: $LIB not found (build gmxlib first)"
    exit 2
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

"$CC" -O0 -g -fopenmp -DHAVE_CONFIG_H \
    -I"$BUILD/src" -I"$BUILD/include" -I"$ROOT/include" \
    "$HERE/unit_gcd.c" -o "$WORK/unit_gcd" \
    -Wl,-rpath,"$BUILD/src/gmxlib" "$LIB" -lfftw3 -ldl -lm

"$WORK/unit_gcd"
