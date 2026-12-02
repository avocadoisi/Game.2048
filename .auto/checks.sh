#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false
d=/tmp/game2048-risk-v1.dmp
c=/tmp/game2048-batch5-sqrt-screen.bin
x=/tmp/game2048-batch6-scale2-screen.bin
zig build nn -Doptimize=ReleaseFast -- 0 10 12400 0 2 riskmix 30 "$c" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-batch6s2-control-eval.log
zig build nn -Doptimize=ReleaseFast -- 0 10 12400 0 2 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-batch6s2-candidate-eval.log
python3 - /tmp/game2048-batch6s2-control-eval.log /tmp/game2048-batch6s2-candidate-eval.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",open(p).read(),re.S)
 return tuple(map(float,m.groups())) if m else (_ for _ in ()).throw(SystemExit(f"missing {p}"))
cs,c4,c8=v(sys.argv[1]);xs,x4,x8=v(sys.argv[2]);r=xs/cs
print(f"strength_ratio={r:.6f} control={cs:.1f} candidate={xs:.1f} reach8192={x8:.0f}/20")
if r<.97 or x4<c4-1 or x8<c8-1:raise SystemExit("batch6-scale2 screen gate failed")
PY
