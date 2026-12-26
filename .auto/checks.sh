#!/usr/bin/env bash
# Gate for deeper-search experiments: shipped weights untouched, fast unit tests pass, and the deeper
# candidate stays inside the same-time budget (<=2.0x nn2e4r forward passes, <=2.2x ms/move), so a
# keep only happens when the extra depth is affordable within the old phase_e4 budget or less.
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
for line in open('/tmp/deeper-summary.env'):
    k, v = line.strip().split('=', 1)
    vals[k] = float(v)
print('summary:', vals)
assert vals['leaves_ratio'] <= 2.0, f"over same-time budget: leaves ratio {vals['leaves_ratio']} > 2.0"
assert vals['ms_ratio'] <= 2.2, f"over same-time budget: ms ratio {vals['ms_ratio']} > 2.2"
print('same-time budget gate OK')
PY
