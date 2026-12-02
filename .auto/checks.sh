#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false
dump=/tmp/game2048-risk-v1.dmp
control=/tmp/game2048-riskmix40-lr3-screen.bin
candidate=/tmp/game2048-riskmix40-lr4-screen.bin
zig build nn -Doptimize=ReleaseFast -- 0 10 10400 0 2 riskmix 30 "$control" 1 - "$dump" 40 0 2>&1 | tee /tmp/game2048-control-eval.log
zig build nn -Doptimize=ReleaseFast -- 0 10 10400 0 2 riskmix 30 "$candidate" 1 - "$dump" 40 0 2>&1 | tee /tmp/game2048-candidate-eval.log
python3 - /tmp/game2048-control-eval.log /tmp/game2048-candidate-eval.log <<'PY'
import re
import sys

def values(path):
    text = open(path).read()
    match = re.search(r"nn 1-ply: avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20", text, re.S)
    if not match:
        raise SystemExit(f"missing trained-model 1-ply score row in {path}")
    return tuple(map(float, match.groups()))

cs, c4096, c8192 = values(sys.argv[1])
xs, x4096, x8192 = values(sys.argv[2])
ratio = xs / cs
print(f"screen_strength_ratio={ratio:.6f} control={cs:.1f} candidate={xs:.1f}")
print(f"reach4096={x4096:.0f}/20 reach8192={x8192:.0f}/20")
if ratio < 0.95:
    raise SystemExit("screen regression: trained candidate 1-ply score is below 95% of control")
if x4096 < c4096 - 2 or x8192 < c8192 - 2:
    raise SystemExit("screen reach regression")
PY
