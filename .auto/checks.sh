#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-persistentpool-1k.bin
r=/tmp/game2048-time64-1k.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
zig build nn -Doptimize=ReleaseFast -- 0 5 21800 0 4 riskmix 30 "$r" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-fma-reference-quality.log
zig build nn -Doptimize=ReleaseFast -- 0 5 21800 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-fma-candidate-quality.log
python3 - /tmp/game2048-fma-reference-quality.log /tmp/game2048-fma-candidate-quality.log <<'PY'
import re,sys
def row(path):
    m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",open(path).read(),re.S)
    if not m: raise SystemExit(f"missing score in {path}")
    return float(m[1]),int(m[2]),int(m[3])
a,b=row(sys.argv[1]),row(sys.argv[2]); ratio=b[0]/a[0]
print(f"reference_score={a[0]} candidate_score={b[0]} ratio={ratio:.6f} reference_reach={a[1]}/{a[2]} candidate_reach={b[1]}/{b[2]}")
if ratio < .97 or b[1] < a[1]-1 or b[2] < a[2]-1: raise SystemExit(1)
PY
