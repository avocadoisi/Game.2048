#!/usr/bin/env bash
# Training candidates must preserve the score and tile-transition behavior of the trained
# control. The primary metric measures update cost; this gate evaluates the produced model.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

zig build test -Dslow-tests=false

candidate=/tmp/game2048-deepmix40.bin
if [[ -f "$candidate" ]]; then
  control=/tmp/game2048-riskmix40-screen.bin
  dump=/tmp/game2048-risk-v1.dmp
  zig build nn -Doptimize=ReleaseFast -- 0 10 10000 0 2 riskmix 30 "$control" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-control-eval.log
  zig build nn -Doptimize=ReleaseFast -- 0 10 10000 0 2 deepmix 30 "$candidate" 1 - "$dump" 40 2 2>&1 | tee /tmp/game2048-candidate-eval.log
  python3 - /tmp/game2048-control-eval.log /tmp/game2048-candidate-eval.log <<'PY'
import re
import sys

def read(path):
    text = open(path, encoding="utf-8").read()
    match = re.search(r"nn 2-ply \(deep\): avg score=([0-9.]+).*?reach4096=(\d+)/20 reach8192=(\d+)/20", text, re.S)
    if not match:
        raise SystemExit(f"score/reach missing from {path}")
    return tuple(map(float, match.groups()))

control_score, control_4096, control_8192 = read(sys.argv[1])
candidate_score, candidate_4096, candidate_8192 = read(sys.argv[2])
ratio = candidate_score / control_score
print(f"strength_ratio={ratio:.6f} control={control_score:.1f} candidate={candidate_score:.1f}")
print(f"reach4096={candidate_4096:.0f}/20 reach8192={candidate_8192:.0f}/20")
if ratio < 0.97:
    raise SystemExit("strength regression: trained candidate score is below 97% of control")
if candidate_4096 < control_4096 - 1 or candidate_8192 < control_8192 - 1:
    raise SystemExit("transition regression: reach4096/reach8192 fell by more than two games")
PY
fi
