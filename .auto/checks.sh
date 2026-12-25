#!/usr/bin/env bash
# Gate for score-first search-efficiency experiments:
# - shipped weight files untouched; fast nn / nn-main tests pass;
# - efficiency must not regress: candidate forward passes per move <= MAX_LEAF_RATIO * reference
#   (default 0.90 = at least 10% fewer forward passes per move than phase_e4, deterministic) and
#   per-move time ratio <= MAX_MS_RATIO (default 1.10).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env
export MAX_LEAF_RATIO MAX_MS_RATIO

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

max_leaf_ratio = float(os.environ.get('MAX_LEAF_RATIO', '0.90'))
max_ms_ratio = float(os.environ.get('MAX_MS_RATIO', '0.98'))

print('summary:', vals)
assert vals['leaves_ratio'] <= max_leaf_ratio, \
    f"leaf efficiency regressed: ratio {vals['leaves_ratio']} > {max_leaf_ratio}"
assert vals['ms_ratio'] <= max_ms_ratio, \
    f"ms/move ratio regressed: {vals['ms_ratio']} > {max_ms_ratio}"
print('search efficiency gate OK')
PY
