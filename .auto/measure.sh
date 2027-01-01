#!/usr/bin/env bash
# Paired search-strength screen for deeper search under the same time budget:
# A = row 74 (nn2e4r, current default), B = candidate row (default 75) on one recorded spawn tape per pair.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env

SEED=${PAIR_SEED:-200000}
PER_RANGE=${PAIR_GAMES_PER_RANGE:-32}
RANGES=${PAIR_RANGES:-2}
ROW_A=${PAIR_A:-74}
ROW_B=${PAIR_B:-77}

WEIGHT_SHA=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$WEIGHT_SHA" ]]

zig build nn-bin -Doptimize=ReleaseFast
BIN=/tmp/game2048-deeper-nn
cp zig-out/bin/nn "$BIN"
chmod +x "$BIN"

/usr/bin/time -p env GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4 GAME2048_PAIR_THREADS=4 \
  "$BIN" 0 "$PER_RANGE" "$SEED" 0 "$RANGES" pairrow 30 ai/solver/nn_weights.bin 1 - "$ROW_A" "$ROW_B" \
  > /tmp/deeper-pairrow.log 2>&1
cp /tmp/deeper-pairrow.log /tmp/deeper-pairrow-${SEED}.log
cat /tmp/deeper-pairrow.log | grep -E "pair A vs B|pairrow [AB]=" || true

python3 - <<'PY'
import json, re

text = open('/tmp/deeper-pairrow.log').read()
m = re.search(r'pair A vs B: games=(\d+) mean diff=([-\d.]+) ± ([\d.]+) \(stderr\) better=(\d+) worse=(\d+)', text)
assert m, text[-1500:]
games = int(m.group(1)); diff = float(m.group(2)); se = float(m.group(3))
better = int(m.group(4)); worse = int(m.group(5))

sides = {}
for side in ('A', 'B'):
    line = next(l for l in text.splitlines() if l.startswith(f'pairrow {side}='))
    sides[side] = dict(
        avg=float(re.search(r'avg=([-\d.]+)', line).group(1)),
        r8=int(re.search(r'reach8192=(\d+)/', line).group(1)),
        r16=int(re.search(r'reach16384=(\d+)/', line).group(1)),
        lpm=float(re.search(r'leaves/move=([-\d.]+)', line).group(1)),
        ms=float(re.search(r'ms/move=([-\d.]+)', line).group(1)),
        moves=float(re.search(r'score/([-\d.]+) moves', line).group(1)),
        post=float(re.search(r'post8192=([-\d.]+)', line).group(1)),
    )
a, b = sides['A'], sides['B']
vals = {
    'pair_score_diff': round(diff, 4),
    'pair_stderr': round(se, 2),
    'pair_better': better,
    'pair_worse': worse,
    'leaves_ratio': round(b['lpm'] / a['lpm'], 4),
    'ms_ratio': round(b['ms'] / a['ms'], 4),
    'leaves_cand': b['lpm'],
    'leaves_ctrl': a['lpm'],
    'score_cand': b['avg'],
    'score_ctrl': a['avg'],
    'reach8192_cand': b['r8'],
    'reach8192_ctrl': a['r8'],
    'reach16384_cand': b['r16'],
    'reach16384_ctrl': a['r16'],
    'moves_cand': b['moves'],
    'moves_ctrl': a['moves'],
    'games': games,
}
with open('/tmp/deeper-summary.env', 'w') as fh:
    for k, v in vals.items(): fh.write(f'{k}={v}\n')
print(json.dumps(vals))
for k, v in vals.items(): print(f'METRIC {k}={v}')
PY
