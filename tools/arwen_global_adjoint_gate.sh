#!/usr/bin/env bash
# The adjoint's release-cut gate (docs/adjoint.md), run on the release card
# from the INSTALLED candidate wheel, beside the G1 card recipe.
#
# THE BREAKAGE THIS PREVENTS: a release whose adjoint no longer agrees with
# the engine it differentiates.  It runs the door at the release size on the
# shipped analytic T42 L40 case: windows of 1 and 6 steps from a 36-step
# (3 h) model-evolved state, with a direction in each field as well as the
# grouped ones.  Each receipt lands in OUT.  Exit 1 if any receipt has G1,
# G2 or G4 not holding, or any G3 direction that fails.
#
#   bash tools/arwen_global_adjoint_gate.sh OUT_DIR
set -uo pipefail
OUT=${1:?receipt folder}
mkdir -p "$OUT"
cd "$OUT"
status=0
for n in 1 6; do
  gpuwm-global adjoint-test --config arwen_global_adjoint_t42_l40 --steps "$n" --spinup 36 --per-field \
    --json "$OUT/adjoint-test-t42-l40-${n}step.json" > "$OUT/adjoint-test-t42-l40-${n}step.log" 2>&1 || status=1
  tail -n 20 "$OUT/adjoint-test-t42-l40-${n}step.log"
done
exit $status
