#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-persistentpool-1k.bin
r=/tmp/game2048-time64-1k.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 5 21800 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-persistentpool-quality.log
python3 - /tmp/game2048-persistentpool-quality.log <<'PY'
import re,sys
m=re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20",open(sys.argv[1]).read(),re.S)
if not m: raise SystemExit("missing score")
print(f"score={m.group(1)} reach4096={m.group(2)}/20 reach8192={m.group(3)}/20 exact_model=true")
PY
