#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false;zig build test-nn-main -Dslow-tests=false
c=/tmp/game2048-riskdraw-control-3250.bin;x=/tmp/game2048-riskdraw-candidate-3250.bin;d=/tmp/game2048-risk-v1.dmp
cmp "$c" "$x"
zig build nn -Doptimize=ReleaseFast -- 0 10 14000 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-riskdraw-candidate-3250-eval.log
python3 - /tmp/game2048-riskdraw-candidate-3250-eval.log <<'PY'
import re,sys
p=open(sys.argv[1]).read();m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40",p,re.S)
if not m:raise SystemExit('missing eval output')
s,r4,r8=map(float,m.groups());print(f"strength_score={s:.1f} reach4096={r4:.0f}/40 reach8192={r8:.0f}/40")
if r4<39 or r8<35:raise SystemExit('generated-model transition guard failed')
PY
