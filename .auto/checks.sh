#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd;zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-callerchunk-1k.bin;r=/tmp/game2048-w1v8-1k.bin;d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" ]];cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 5 20100 0 4 riskmix 30 "$r" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-callerchunk-screen-control.log
zig build nn -Doptimize=ReleaseFast -- 0 5 20100 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-callerchunk-screen-candidate.log
python3 - /tmp/game2048-callerchunk-screen-control.log /tmp/game2048-callerchunk-screen-candidate.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",open(p).read(),re.S)
 if not m: raise SystemExit(f"missing {p}")
 return tuple(map(float,m.groups()))
cs,c4,c8=v(sys.argv[1]);xs,x4,x8=v(sys.argv[2]);q=xs/cs
if q<.97 or x4<c4-1 or x8<c8-1: raise SystemExit("caller chunk screen failed")
print(f"strength_ratio={q:.6f} reach8192={x8:.0f}/20 exact_model=true")
PY
