#!/usr/bin/env bash
# Paired search-performance screen on fixed fresh full-game seeds (no training).
# Primary metric: leaves_per_move (actual NN forward passes per move of candidate on row 60 = phase_e4,
# deterministic integer count per move -- zero wall-clock / thermal noise).
# Secondary: user CPU ms/move for candidate and same-run baseline binary, score and reach8192.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
# Optional untracked per-run overrides (used for fresh-seed confirmation runs only).
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env

# Keep the deep pool present (the nn CLI's riskmix variant loads it at startup).
POOL=/tmp/game2048-risk-v2.dmp
if [[ ! -f "$POOL" ]]; then
  cp .auto/pools/risk-v2.dmp "$POOL"
fi

SEED=${SEARCH_EVAL_SEED:-43100}
PER_RANGE=${SEARCH_EVAL_GAMES:-4}
RANGES=${SEARCH_EVAL_RANGES:-4}
ROW=${SEARCH_EVAL_ROW:-60}
THREADS=${SEARCH_EVAL_THREADS:-4}
GAMES=$((PER_RANGE * RANGES))

BASE_BIN=.auto/cache/search-base/nn
[[ -x "$BASE_BIN" ]]
# Verify shipped weights are untouched before and after building.
WEIGHT_SHA=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$WEIGHT_SHA" ]]

zig build nn-bin -Doptimize=ReleaseFast
CAND_BIN=/tmp/game2048-search-cand-nn
cp zig-out/bin/nn "$CAND_BIN"
chmod +x "$CAND_BIN"

run_arm() { # name binary
  local name=$1 bin=$2
  local out=/tmp/search-bench-$name.log
  /usr/bin/time -p env GAME2048_MAP_MODE=dynamic GAME2048_ROOT_THREADS=1 GAME2048_THREADS="$THREADS" \
    "$bin" 0 "$PER_RANGE" "$SEED" 0 "$RANGES" riskmix 30 ai/solver/nn_weights.bin 1 - "$POOL" 40 "$ROW" \
    > "$out" 2>&1
  cat "$out"
}

run_arm candidate "$CAND_BIN"
run_arm control "$BASE_BIN"

python3 - <<'PY'
import re

def read(path):
    text = open(path).read()
    lines = [l for l in text.splitlines() if l.startswith('nn ')]
    assert len(lines) == 1, (path, lines)
    line = lines[-1]
    f = lambda pat: re.search(pat, line)
    score = float(f(r'avg score=([0-9.]+)').group(1))
    moves = float(f(r'avg moves=([0-9.]+)').group(1))
    leaves = int(f(r'leaves=(\d+)').group(1))
    lpm = float(f(r'leaves/move=([0-9.]+)').group(1))
    r8 = int(f(r'reach8192=(\d+)/').group(1))
    user = float(re.search(r'^user ([0-9.]+)$', text, re.M).group(1))
    games = int(re.search(r'^eval: games=(\d+)/range ranges=(\d+)', text, re.M).group(1)) * \
            int(re.search(r'^eval: games=(\d+)/range ranges=(\d+)', text, re.M).group(2))
    # total forward evaluations / total moves is exact (no rounded lpm needed)
    total_moves = round(moves * games)
    return dict(score=score, moves=moves, leaves=leaves, lpm_exact=leaves / total_moves,
                lpm_printed=lpm, r8=r8, user=user, total_moves=total_moves,
                cpu_ms=user * 1000.0 / total_moves)

c = read('/tmp/search-bench-candidate.log')
b = read('/tmp/search-bench-control.log')
vals = {
    'leaves_per_move': round(c['lpm_exact'], 4),
    'control_leaves_per_move': round(b['lpm_exact'], 4),
    'leaf_drop_pct': round(100.0 * (1 - c['lpm_exact'] / b['lpm_exact']), 4),
    'user_ms_per_move': round(c['cpu_ms'], 4),
    'control_user_ms_per_move': round(b['cpu_ms'], 4),
    'cpu_speedup': round(b['cpu_ms'] / c['cpu_ms'], 4),
    'score_cand': c['score'],
    'score_ctrl': b['score'],
    'score_diff': round(c['score'] - b['score'], 2),
    'reach8192_cand': c['r8'],
    'reach8192_ctrl': b['r8'],
    'moves_cand': c['moves'],
    'moves_ctrl': b['moves'],
    'games': b['total_moves'] and int(c['total_moves'] and (b['total_moves'] / b['moves'])),
}
with open('/tmp/search-bench-summary.env', 'w') as fh:
    for k, v in vals.items():
        fh.write(f'{k}={v}\n')
for k, v in vals.items():
    print(f'METRIC {k}={v}')
PY
