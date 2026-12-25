#!/usr/bin/env bash
# Gate for wasm speed experiments: shipped weights untouched, unit tests pass, wasm-smoke passes,
# and the candidate must pick the identical move as the baseline on all 480 board solves.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

W1=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
W2=f4e28f7c7efb1d08a6335d3ef967fcf1ca7c7cd7fa0187204b7008878b269627
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$W1" ]]
[[ "$(shasum -a 256 ai/solver/nn_weights.f32.bin | cut -d' ' -f1)" == "$W2" ]]

zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false
zig build test-solver -Dslow-tests=false
node scripts/wasm-smoke.mjs

python3 - <<'PY'
import json
d = json.load(open('/tmp/wasm-bench.json'))
print('wasm bench:', d)
assert d['moveDiff'] == 0, f"moves changed: {d['moveDiff']}/{d['moveTotal']}"
print('wasm move-identical gate OK')
PY
