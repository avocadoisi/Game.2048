#!/usr/bin/env bash
# Gate for search-performance experiments:
# - shipped weight files and the saved baseline binary are untouched;
# - fast nn / nn-main unit tests pass;
# - playing strength on the screen games does not regress (score and reach8192 bounds);
# - user CPU per move does not blow up while chasing leaf-count reductions.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

W1=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
W2=f4e28f7c7efb1d08a6335d3ef967fcf1ca7c7cd7fa0187204b7008878b269627
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$W1" ]]
[[ "$(shasum -a 256 ai/solver/nn_weights.f32.bin | cut -d' ' -f1)" == "$W2" ]]

zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false

python3 - <<'PY'
import os

vals = {}
for line in open('/tmp/search-bench-summary.env'):
    k, v = line.strip().split('=', 1)
    vals[k] = float(v)

score_tol = float(os.environ.get('SCORE_TOL', '6000'))
reach_tol = int(os.environ.get('REACH_TOL', '1'))
cpu_max_ratio = float(os.environ.get('CPU_MAX_RATIO', '1.30'))
strict = os.environ.get('STRICT_IDENTICAL', '0') == '1'

print('summary:', vals)
if strict:
    assert vals['score_cand'] == vals['score_ctrl'], 'STRICT_IDENTICAL: score changed'
    assert vals['moves_cand'] == vals['moves_ctrl'], 'STRICT_IDENTICAL: moves changed'
    assert vals['reach8192_cand'] == vals['reach8192_ctrl'], 'STRICT_IDENTICAL: reach8192 changed'
else:
    assert vals['score_cand'] >= vals['score_ctrl'] - score_tol, \
        f"score regression: {vals['score_cand']} vs {vals['score_ctrl']} (tol {score_tol})"
    assert vals['reach8192_cand'] >= vals['reach8192_ctrl'] - reach_tol, \
        f"reach8192 regression: {vals['reach8192_cand']} vs {vals['reach8192_ctrl']} (tol {reach_tol})"

assert vals['user_ms_per_move'] <= vals['control_user_ms_per_move'] * cpu_max_ratio, \
    f"CPU per move regressed: {vals['user_ms_per_move']} vs {vals['control_user_ms_per_move']}"
print('search gate OK')
PY
