#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn-main -Dslow-tests=false
d=/tmp/game2048-risk-v1.dmp
c=/tmp/game2048-batch6-scale2-3500-control.bin
x=/tmp/game2048-batch6-scale2-3250.bin
zig build nn -Doptimize=ReleaseFast -- 0 10 13000 0 4 riskmix 30 "$c" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-b6s2-accepted-control.log
zig build nn -Doptimize=ReleaseFast -- 0 10 13000 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-b6s2-accepted-candidate.log
python3 - /tmp/game2048-b6s2-accepted-control.log /tmp/game2048-b6s2-accepted-candidate.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40",open(p).read(),re.S)
 return tuple(map(float,m.groups())) if m else (_ for _ in ()).throw(SystemExit(f"missing {p}"))
cs,c4,c8=v(sys.argv[1]);xs,x4,x8=v(sys.argv[2]);r=xs/cs
print(f"strength_ratio={r:.6f} control={cs:.1f} candidate={xs:.1f} reach8192={x8:.0f}/40")
if r<.97 or x4<c4-2 or x8<c8-2:raise SystemExit("accepted batch6 3250 trained-model gate failed")
PY
