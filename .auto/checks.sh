#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false; zig build test-nn-main -Dslow-tests=false
dump=/tmp/game2048-risk-v1.dmp; control=/tmp/game2048-riskmix40-serial-3500c.bin; candidate=/tmp/game2048-riskmix40-par5b-3500.bin
zig build nn -Doptimize=ReleaseFast -- 0 10 11700 0 4 riskmix 30 "$control" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-control-eval.log
zig build nn -Doptimize=ReleaseFast -- 0 10 11700 0 4 riskmix 30 "$candidate" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-candidate-eval.log
python3 - /tmp/game2048-control-eval.log /tmp/game2048-candidate-eval.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40",open(p).read(),re.S); return tuple(map(float,m.groups())) if m else (_ for _ in ()).throw(SystemExit(f"missing row in {p}"))
cs,c4,c8=v(sys.argv[1]); xs,x4,x8=v(sys.argv[2]); r=xs/cs
print(f"strength_ratio={r:.6f} control={cs:.1f} candidate={xs:.1f} reach8192={x8:.0f}/40")
if r<.97 or x4<c4-2 or x8<c8-2: raise SystemExit("five-game parallel full gate failed")
PY
