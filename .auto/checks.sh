#!/usr/bin/env bash
# Canonical gate: both test suites (scalar + SIMD), then a fresh untouched 160-game 2-ply holdout
# for the model the canonical run produces.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-canonical-shallow20.bin
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$x" && -f "$d" && -f "$s" ]]
zig build nn -Doptimize=ReleaseFast -- 0 40 27600 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-canonical-quality.log
python3 - <<'PY'
import re
line = next(x for x in open('/tmp/game2048-canonical-quality.log') if x.startswith('nn 2-ply'))
score = float(re.search(r'avg score=([0-9.]+)', line).group(1))
r4 = int(re.search(r'reach4096=(\d+)', line).group(1))
r8 = int(re.search(r'reach8192=(\d+)', line).group(1))
print('canonical model score', score, 'reach4096', r4, 'reach8192', r8)
assert score > 140000 and r4 >= 156 and r8 >= 140
PY
