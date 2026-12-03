#!/usr/bin/env bash
# Screen gate: fast tests, then both produced models on one untouched 20-game 2-ply holdout.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
c=/tmp/game2048-screen-control.bin
x=/tmp/game2048-screen-shallow20.bin
[[ -f "$c" && -f "$x" && -f "$d" && -f "$s" ]]
zig build nn -Doptimize=ReleaseFast -- 0 20 25500 0 2 riskmix 30 "$c" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-screen-control-quality.log
zig build nn -Doptimize=ReleaseFast -- 0 20 25500 0 2 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-screen-shallow-quality.log
python3 - <<'PY'
import re
def row(path):
    return next(x for x in open(path) if x.startswith('nn 2-ply'))
def read(path):
    line = row(path)
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
cs, c4, c8 = read('/tmp/game2048-screen-control-quality.log')
xs, x4, x8 = read('/tmp/game2048-screen-shallow-quality.log')
print(f'control  score {cs:.1f} reach4096 {c4}/20 reach8192 {c8}/20')
print(f'shallow  score {xs:.1f} reach4096 {x4}/20 reach8192 {x8}/20')
print(f'ratio {xs/cs:.6f}')
assert xs / cs >= 0.97, 'score ratio below 0.97'
assert x4 >= c4 - 1, 'reach4096 fell'
assert x8 >= c8 - 1, 'reach8192 fell'
PY
