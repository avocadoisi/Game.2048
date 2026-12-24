#!/usr/bin/env bash
# Paired search score-vs-efficiency screen via `pairrow`: A = reference policy (row 60 phase_e4) and
# B = candidate row (default 72) play on identical spawn tapes in one binary (same NN caches/leaf code).
# Primary metric: pair_score_diff (mean B - A full-game score over PAIR_GAMES_PER_RANGE*PAIR_RANGES pairs,
# deterministic integer average for fixed seeds/policy). Efficiency is a hard gate in checks.sh plus reported ratios.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env

POOL=/tmp/game2048-risk-v2.dmp
if [[ ! -f "$POOL" ]]; then
  cp .auto/pools/risk-v2.dmp "$POOL"
fi

PAIR_SEED=${PAIR_SEED:-61000}
PER_RANGE=${PAIR_GAMES_PER_RANGE:-24}
RANGES=${PAIR_RANGES:-2}
ROW_A=${PAIR_A:-60}
ROW_B=${PAIR_B:-75}

WEIGHT_SHA=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$WEIGHT_SHA" ]]

zig build nn-bin -Doptimize=ReleaseFast
BIN=/tmp/game2048-search-pairrow-nn
cp zig-out/bin/nn "$BIN"
chmod +x "$BIN"

/usr/bin/time -p env GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4 GAME2048_PAIR_THREADS=4 \
  "$BIN" 0 "$PER_RANGE" "$PAIR_SEED" 0 "$RANGES" pairrow 30 ai/solver/nn_weights.bin 1 - "$ROW_A" "$ROW_B" \
  > /tmp/search-pairrow.log 2>&1
cat /tmp/search-pairrow.log | grep -E "pair A vs B|pairrow [AB]=|nodeTT" || true

python3 - <<'PY'
import re

text = open('/tmp/search-pairrow.log').read()
m = re.search(r'pair A vs B: games=(\d+) mean diff=([-\d.]+) ± ([\d.]+) \(stderr\) better=(\d+) worse=(\d+)', text)
assert m, text[-2000:]
games = int(m.group(1))
diff = float(m.group(2))
se = float(m.group(3))
better = int(m.group(4))
worse = int(m.group(5))

sides = {}
for side in ('A', 'B'):
    line = next(l for l in text.splitlines() if l.startswith(f'pairrow {side}='))
    sides[side] = dict(
        avg=float(re.search(r'avg=([-\d.]+)', line).group(1)),
        r8=int(re.search(r'reach8192=(\d+)/', line).group(1)),
        r16=int(re.search(r'reach16384=(\d+)/', line).group(1)),
        lpm=float(re.search(r'leaves/move=([-\d.]+)', line).group(1)),
        ms=float(re.search(r'ms/move=([-\d.]+)', line).group(1)),
    )
a, b = sides['A'], sides['B']
vals = {
    'pair_score_diff': round(diff, 4),
    'pair_stderr': round(se, 2),
    'pair_better': better,
    'pair_worse': worse,
    'ms_ratio': round(b['ms'] / a['ms'], 4),
    'ms_b': b['ms'],
    'ms_a': a['ms'],
    'leaves_ratio': round(b['lpm'] / a['lpm'], 4),
    'leaves_b': b['lpm'],
    'leaves_a': a['lpm'],
    'score_b': b['avg'],
    'score_a': a['avg'],
    'reach8192_b': b['r8'],
    'reach8192_a': a['r8'],
    'reach16384_b': b['r16'],
    'reach16384_a': a['r16'],
    'games': games,
}
with open('/tmp/search-bench-summary.env', 'w') as fh:
    for k, v in vals.items():
        fh.write(f'{k}={v}\n')
for k, v in vals.items():
    print(f'METRIC {k}={v}')
PY
