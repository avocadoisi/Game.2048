#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-full-backprop-fma.bin
r=/tmp/game2048-simd-fused-3250.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
for kind in reference candidate; do
  w=$r; [[ $kind == candidate ]] && w=$x
  zig build nn -Doptimize=ReleaseFast -- 0 10 22200 0 4 riskmix 30 "$w" 1 - "$d" 40 2 2>&1 | tee "/tmp/game2048-full-backprop-fma-${kind}.log"
done
python3 - /tmp/game2048-full-backprop-fma-reference.log /tmp/game2048-full-backprop-fma-candidate.log <<'PY'
import re,sys
def row(path):
 m=list(re.finditer(r"nn 2-ply \(deep\): avg score=([0-9.]+) ± ([0-9.]+).*?reach4096=(\d+)/(\d+) reach8192=(\d+)/(\d+)",open(path).read(),re.S))
 if not m: raise SystemExit(f"missing row in {path}")
 z=m[-1]; return tuple(map(float,z.groups()))
a,b=row(sys.argv[1]),row(sys.argv[2]); ratio=b[0]/a[0]
print(f"reference={a} candidate={b} ratio={ratio:.6f}")
if ratio < .97 or b[2] < a[2]-2 or b[4] < a[4]-2: raise SystemExit(1)
PY
