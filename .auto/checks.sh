#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false
dump=/tmp/game2048-risk-v1.dmp
control=/tmp/game2048-riskmix40-serial-screen.bin
candidate=/tmp/game2048-riskmix40-par-screen.bin
zig build nn -Doptimize=ReleaseFast -- 0 10 11000 0 2 riskmix 30 "$control" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-control-eval.log
zig build nn -Doptimize=ReleaseFast -- 0 10 11000 0 2 riskmix 30 "$candidate" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-candidate-eval.log
python3 - /tmp/game2048-control-eval.log /tmp/game2048-candidate-eval.log <<'PY'
import re
import sys

def values(path):
    text = open(path).read()
    match = re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20", text, re.S)
    if not match:
        raise SystemExit(f"missing trained-model score row in {path}")
    return tuple(map(float, match.groups()))
cs, c4096, c8192 = values(sys.argv[1])
xs, x4096, x8192 = values(sys.argv[2])
ratio = xs / cs
print(f"screen_strength_ratio={ratio:.6f} control={cs:.1f} candidate={xs:.1f}")
print(f"reach4096={x4096:.0f}/20 reach8192={x8192:.0f}/20")
if ratio < 0.95:
    raise SystemExit("parallel-screen score below 95% of serial control")
if x4096 < c4096 - 1 or x8192 < c8192 - 1:
    raise SystemExit("parallel-screen reach regression")
PY
