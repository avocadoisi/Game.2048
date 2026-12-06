#!/usr/bin/env bash
# Staged evaluation (#495): pay for the cheap arcs first and stop at the first stage a candidate loses.
#
#   scripts/stage-eval.sh <candidate weights> [control weights] [pool]
#
# The stages are rung starts from a pool (see `## 梯子評価` in docs/measurement.md), ordered by cost:
#
#   stage 2048:40    can it still reach 4096?       (40 games,  the check the mid game never survives)
#   stage 4096:160   can it still reach 8192?       (160 games, the arc the last accepted net moved)
#   stage 8192:160   does it reach 16384 more often? (160 games, expensive to measure from an opening)
#   stage full:320   score on whole games            (only when FULL=1; this is the headline metric)
#
# Every stage runs both nets over the same rung boards with `GAME2048_EVAL_TRACE=1`, so
# `scripts/stage-stats.py` can pair board by board and report an exact McNemar difference. A stage whose
# control reaches the target on every board is `flat` and is skipped with a note: start deeper instead.
#
# Knobs: POOL, STAGES, FULL, RANGES, SEED, GAMES-per-stage in STAGES, METRICS=1 to print METRIC lines.
set -euo pipefail
cd "$(dirname "$0")/.."

candidate=${1:?usage: scripts/stage-eval.sh <candidate weights> [control weights] [pool]}
control=${2:-ai/solver/nn_weights.bin}
pool=${3:-${POOL:-/tmp/game2048-risk-v2.dmp}}
stages=${STAGES:-"2048:40 4096:160 8192:160"}
ranges=${RANGES:-8}
seed=${SEED:-29960}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for file in "$candidate" "$control" "$pool"; do
  test -e "$file" || {
    echo "missing $file" >&2
    exit 1
  }
done

# one eval: rung (empty = whole games), games, weights, trace path -> prints the eval row
run_eval() {
  local rung=$1 games=$2 weights=$3 trace=$4 log=$5
  local per_range=$((games / ranges))
  if [ -n "$rung" ]; then
    GAME2048_EVAL_RUNG=$rung GAME2048_EVAL_POOL=$pool GAME2048_EVAL_TRACE=1 \
      zig build nn -Doptimize=ReleaseFast -- 0 "$per_range" "$seed" 0 "$ranges" riskmix 30 "$weights" 1 - "$pool" 40 2 \
      2>&1 | tee "$log" > /dev/null
  else
    GAME2048_EVAL_TRACE=1 \
      zig build nn -Doptimize=ReleaseFast -- 0 "$per_range" "$seed" 0 "$ranges" riskmix 30 "$weights" 1 - "$pool" 40 2 \
      2>&1 | tee "$log" > /dev/null
  fi
  grep -E '^trace ' "$log" > "$trace"
  grep -E '^nn 2-ply' "$log" | tail -1
}

printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' stage games cand ctrl diff p secs verdict
started=$(date +%s)
status=0
for stage in $stages; do
  rung=${stage%%:*}
  games=${stage##*:}
  target=$((rung * 2))
  s=$(date +%s)
  run_eval "$rung" "$games" "$control" "$tmp/ctrl.trace" "$tmp/ctrl.log" > /dev/null
  run_eval "$rung" "$games" "$candidate" "$tmp/cand.trace" "$tmp/cand.log" > /dev/null
  secs=$(($(date +%s) - s))
  line=$(python3 scripts/stage-stats.py --label "$rung->$target" --target "$target" "$tmp/cand.trace" "$tmp/ctrl.trace")
  echo "$line"
  # shellcheck disable=SC2034  # n/se/`better`/`worse` are for the reader of the stats line
  read -r _ target n cand ctrl diff se p _ _ verdict <<< "$line"
  printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' "$rung->$target" "$games" "$cand" "$ctrl" "$diff" "$p" "$secs" "$verdict"
  if [ "$verdict" = fail ]; then
    status=1
    break
  fi
  if [ "$verdict" = flat ]; then
    echo "note: the control reaches $target on every board, so stage $rung carries no information; start deeper" >&2
  fi
done

if [ "${FULL:-0}" = 1 ] && [ "$status" -eq 0 ]; then
  s=$(date +%s)
  run_eval "" 320 "$control" "$tmp/ctrl-full.trace" "$tmp/ctrl-full.log" > /dev/null
  cand_row=$(run_eval "" 320 "$candidate" "$tmp/cand-full.trace" "$tmp/cand-full.log")
  secs=$(($(date +%s) - s))
  cand_score=$(sed -E 's/.*avg score=([0-9.]+).*/\1/' <<< "$cand_row")
  ctrl_score=$(sed -E 's/.*avg score=([0-9.]+).*/\1/' <<< "$(grep -E '^nn 2-ply' "$tmp/ctrl-full.log" | tail -1)")
  printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' full 320 "$cand_score" "$ctrl_score" \
    "$(python3 -c "print(f'{float('$cand_score') - float('$ctrl_score'):+.1f}')")" - "$secs" -
fi

total=$(($(date +%s) - started))
# The pool's own provenance line, taken from the eval that started from it: which weights, seed,
# variant and band recorded the pool this run measured on.
provenance=''
if [ -f "$tmp/ctrl.log" ]; then
  provenance=$(grep -m1 '^pool provenance: ' "$tmp/ctrl.log" || true)
fi
echo "staged evaluation: $total s, pool $pool, seed $seed, $ranges ranges${provenance:+, $provenance}"
if [ "${METRICS:-0}" = 1 ]; then
  echo "METRIC stage_eval_seconds=$total"
fi
exit "$status"
