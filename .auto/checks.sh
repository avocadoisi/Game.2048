#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd;zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-uninitialized-cache-1k.bin;r=/tmp/game2048-simd-merge-1k.bin;d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" ]];cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 5 17900 0 4 riskmix 30 "$r" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-uninitialized-cache-control-eval.log
zig build nn -Doptimize=ReleaseFast -- 0 5 17900 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-uninitialized-cache-candidate-eval.log
python3 - /tmp/game2048-uninitialized-cache-control-eval.log /tmp/game2048-uninitialized-cache-candidate-eval.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",open(p).read(),re.S)
 if not m: raise SystemExit(f"missing {p}")
 return tuple(map(float,m.groups()))
cs,c4,c8=v(sys.argv[1]);xs,x4,x8=v(sys.argv[2]);r=xs/cs
if r<.97 or x4<c4-1 or x8<c8-1: raise SystemExit("uninitialized cache screen failed")
print(f"strength_ratio={r:.6f} reach8192={x8:.0f}/20")
PY
