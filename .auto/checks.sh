#!/usr/bin/env bash
# Gate: the candidate model must not regress reach4096/reach8192 against the control at the same budget.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
c=/tmp/game2048-mix-eval-control.log
x=/tmp/game2048-mix-eval-candidate.log
[[ -f "$c" && -f "$x" ]]
zig build test-nn -Dslow-tests=false
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-mix-eval-control.log')
n = read('/tmp/game2048-mix-eval-candidate.log')
print('control  ', c[0], c[1], c[2])
print('candidate', n[0], n[1], n[2])
assert n[1] >= c[1] - 4, 'reach4096 regression'
assert n[2] >= c[2] - 4, 'reach8192 regression'
PY
