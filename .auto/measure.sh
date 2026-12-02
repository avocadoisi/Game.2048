#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;c=/tmp/game2048-riskmix40-serial-3500d.bin;x=/tmp/game2048-riskmix40-par6b-3500.bin;[[ -f "$c"&&-f "$x"&&-f "$d" ]]
zig build nn -Doptimize=ReleaseFast -- 0 10 12100 0 4 riskmix 30 "$c" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-control-v6.log
zig build nn -Doptimize=ReleaseFast -- 0 10 12100 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-candidate-v6.log
python3 - /tmp/game2048-control-v6.log /tmp/game2048-candidate-v6.log <<'PY'
import re,sys
def v(p):
 m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40",open(p).read(),re.S);return tuple(map(float,m.groups())) if m else (_ for _ in ()).throw(SystemExit(f"missing {p}"))
cs,c4,c8=v(sys.argv[1]);xs,x4,x8=v(sys.argv[2]);r=xs/cs
print(f"METRIC verification_score_ratio={r:.6f}\nMETRIC control_score={cs:.1f}\nMETRIC candidate_score={xs:.1f}\nMETRIC candidate_reach4096={x4:.0f}\nMETRIC candidate_reach8192={x8:.0f}")
if r<.97 or x4<c4-2 or x8<c8-2:raise SystemExit("independent six-batch quality gate failed")
PY
