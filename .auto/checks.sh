#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-notrace-1k.bin
r=/tmp/game2048-stepv8-1k.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 5 21400 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-notrace-screen.log
python3 - /tmp/game2048-notrace-screen.log <<'PY'
import re,sys
text=open(sys.argv[1]).read()
m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",text,re.S)
if not m: raise SystemExit("missing score")
score,n4096,n8192=m.groups()
print(f"score={score} reach4096={n4096}/20 reach8192={n8192}/20 exact_model=true")
PY
