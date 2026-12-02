#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;base=/tmp/game2048-leafrepeat-base;c=/tmp/game2048-leafrepeat-control-1000.bin;x=/tmp/game2048-leafrepeat-candidate-1000.bin
[[ -f "$d" ]]
rm -rf "$base";git worktree add --detach "$base" HEAD^ >/dev/null
trap 'git worktree remove --force "$base" >/dev/null 2>&1 || true' EXIT
: >/tmp/game2048-leafrepeat-control.log;: >/tmp/game2048-leafrepeat-candidate.log
for r in 1 2 3; do
 cp ai/solver/nn_weights.bin "$c";cp ai/solver/nn_weights.bin "$x"
 (cd "$base" && GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40) 2>&1|tee -a /tmp/game2048-leafrepeat-control.log
 GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1|tee -a /tmp/game2048-leafrepeat-candidate.log
done
python3 - /tmp/game2048-leafrepeat-control.log /tmp/game2048-leafrepeat-candidate.log <<'PY'
import re,sys,statistics
def vals(p):return [float(x) for x in re.findall(r'trained 1000 games, (\d+) moves in ([0-9.]+) s',open(p).read()).strip()]
cs=[];xs=[]
for p,out in [(sys.argv[1],cs),(sys.argv[2],xs)]:
 rows=re.findall(r'trained 1000 games, (\d+) moves in ([0-9.]+) s',open(p).read());out.extend((int(m),float(s)) for m,s in rows)
cm=statistics.median(m for m,s in cs);xm=statistics.median(m for m,s in xs);ct=statistics.median(s for m,s in cs);xt=statistics.median(s for m,s in xs)
print(f'METRIC training_seconds={xt:.2f}\nMETRIC training_moves={xm:.0f}\nMETRIC control_training_seconds={ct:.2f}\nMETRIC control_training_moves={cm:.0f}')
print(f'candidate_times={[s for m,s in xs]} control_times={[s for m,s in cs]}')
PY
