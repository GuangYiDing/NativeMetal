#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
# Build and run the MPS / CoreML / Vision sweep (nm_ml_sweep.m) on a Mac, then list what the NativeMetal side
# logged during the run. Test only. Usage: run.sh [outdir]   (default /tmp/nm_ml_sweep)
# Needs clang from the Command Line Tools; without them build nm_ml_sweep.m on the runner or another Mac and copy the binary.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/tmp/nm_ml_sweep}"
mkdir -p "$OUT"
clang -fobjc-arc -O1 -o "$OUT/nm_ml_sweep" "$HERE/nm_ml_sweep.m" \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework CoreML -framework Vision \
  -framework CoreGraphics -framework CoreText || { echo "BUILD FAILED"; exit 2; }
T0="$(date '+%Y-%m-%d %H:%M:%S')"
# one hard limit per run: a hung GPU job must not wedge the session
perl -e 'alarm shift; exec @ARGV' 120 "$OUT/nm_ml_sweep" | tee "$OUT/result.txt"
RC=${PIPESTATUS[0]}
# what the driver said during the run (nmv2-* lines, refusals, faults); log show can need sudo on some builds
log show --start "$T0" --style compact \
  --predicate 'eventMessage CONTAINS "nmv2-" OR eventMessage CONTAINS "NativeAdrenoMetalV2" OR process == "nm_ml_sweep"' 2>/dev/null \
  | grep -iE 'refus|unsupported|unimplemented|fail|fault|hang|timeout|nil_tex|nmv2-oomretry' > "$OUT/driver-lines.txt" || true
echo "driver lines of interest: $(wc -l < "$OUT/driver-lines.txt") (see $OUT/driver-lines.txt)"
echo "sweep exit status $RC (number of FAIL cases); REFUSED lines in result.txt are API gaps, not crashes"
exit "$RC"
