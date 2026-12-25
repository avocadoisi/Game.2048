#!/usr/bin/env bash
# Strict bit-identical gate for pure speedup experiments on row 74 (nn2e4r):
# shipped weights untouched, unit tests pass, and screen score/moves/reach8192 are EXACTLY equal to baseline.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

W1=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
W2=f4e28f7c7efb1d08a6335d3ef967fcf1ca7c7cd7fa0187204b7008878b269627
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$W1" ]]
[[ "$(shasum -a 256 ai/solver/nn_weights.f32.bin | cut -d' ' -f1)" == "$W2" ]]

zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false

python3 - <<'PY'
vals = {}
for line in open('/tmp/search-bench-summary.env'):
    k, v = line.strip().split('=', 1)
    vals[k] = float(v)

print('summary:', vals)
assert vals['score_cand'] == vals['score_ctrl'], f"score changed: {vals['score_cand']} vs {vals['score_ctrl']}"
assert vals['moves_cand'] == vals['moves_ctrl'], f"moves changed: {vals['moves_cand']} vs {vals['moves_ctrl']}"
assert vals['reach8192_cand'] == vals['reach8192_ctrl'], 'reach8192 changed'
print('bit-identical strict gate OK')
PY
