#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-notrace-3250.bin
r=/tmp/game2048-simd-fused-3250.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 10 21500 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-notrace-3250-control.log
python3 - /tmp/game2048-notrace-3250-control.log <<'PY'
import re,sys
m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40",open(sys.argv[1]).read(),re.S)
if not m: raise SystemExit("missing score")
score,n4096,n8192=m.groups()
print(f"score={score} reach4096={n4096}/40 reach8192={n8192}/40 exact_model=true")
PY
