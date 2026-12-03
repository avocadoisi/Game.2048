#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-fma-full.bin
r=/tmp/game2048-simd-fused-3250.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
zig build nn -Doptimize=ReleaseFast -- 0 5 22000 0 4 riskmix 30 "$r" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-fma-full-reference-quality.log
zig build nn -Doptimize=ReleaseFast -- 0 5 22000 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-fma-full-candidate-quality.log
python3 - /tmp/game2048-fma-full-reference-quality.log /tmp/game2048-fma-full-candidate-quality.log <<'PY'
import re,sys
def rows(path):
 m=list(re.finditer(r"nn 2-ply \(deep\): avg score=([0-9.]+) ± ([0-9.]+).*?reach4096=(\d+)/(\d+) reach8192=(\d+)/(\d+)",open(path).read(),re.S))
 if not m: raise SystemExit(f"missing deep row in {path}")
 z=m[-1]; return float(z[1]),float(z[2]),int(z[3]),int(z[4]),int(z[5]),int(z[6])
a,b=rows(sys.argv[1]),rows(sys.argv[2]); ratio=b[0]/a[0]
print(f"reference_score={a[0]} candidate_score={b[0]} ratio={ratio:.6f} reference_reach4096={a[2]}/{a[3]} candidate_reach4096={b[2]}/{b[3]} reference_reach8192={a[4]}/{a[5]} candidate_reach8192={b[4]}/{b[5]}")
if ratio < .97 or b[2] < a[2]-2 or b[4] < a[4]-2: raise SystemExit(1)
PY
