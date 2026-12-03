#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-simd-fused-3250.bin
r=/tmp/game2048-w2fuse-full.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 10 21300 0 4 riskmix 30 "$r" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-simd-fused-control.log
zig build nn -Doptimize=ReleaseFast -- 0 10 21300 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-simd-fused-candidate.log
python3 - /tmp/game2048-simd-fused-control.log /tmp/game2048-simd-fused-candidate.log <<'PY'
import re,sys
def value(path):
    match=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40", open(path).read(), re.S)
    if not match: raise SystemExit(f"missing output: {path}")
    return tuple(map(float, match.groups()))
cs,c4,c8=value(sys.argv[1]); xs,x4,x8=value(sys.argv[2]); ratio=xs/cs
print(f"strength_ratio={ratio:.6f} reach4096={x4:.0f}/40 reach8192={x8:.0f}/40 exact_model=true")
if ratio < .97 or x4 < c4-2 or x8 < c8-2: raise SystemExit("produced-model quality gate failed")
PY
