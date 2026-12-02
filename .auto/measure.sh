#!/usr/bin/env bash
# Independent quality verification: no retraining, reuse the two 3,500-game models from #193.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp
control=/tmp/game2048-riskmix40-serial-3500b.bin
candidate=/tmp/game2048-riskmix40-par4b-3500.bin
[[ -f "$control" && -f "$candidate" && -f "$dump" ]]
zig build nn -Doptimize=ReleaseFast -- 0 10 11500 0 4 riskmix 30 "$control" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-control-verify.log
zig build nn -Doptimize=ReleaseFast -- 0 10 11500 0 4 riskmix 30 "$candidate" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-candidate-verify.log
python3 - /tmp/game2048-control-verify.log /tmp/game2048-candidate-verify.log <<'PY'
import re, sys

def values(path):
    text = open(path).read(); match = re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/40 reach8192=(\d+)/40", text, re.S)
    if not match: raise SystemExit(f"missing trained-model score row in {path}")
    return tuple(map(float, match.groups()))
cs, c4096, c8192 = values(sys.argv[1]); xs, x4096, x8192 = values(sys.argv[2]); ratio = xs / cs
print(f"METRIC verification_score_ratio={ratio:.6f}")
print(f"METRIC control_score={cs:.1f}")
print(f"METRIC candidate_score={xs:.1f}")
print(f"METRIC candidate_reach4096={x4096:.0f}")
print(f"METRIC candidate_reach8192={x8192:.0f}")
if ratio < 0.97 or x4096 < c4096 - 2 or x8192 < c8192 - 2:
    raise SystemExit("independent quality gate failed")
PY
