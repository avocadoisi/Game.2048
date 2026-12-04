#!/usr/bin/env bash
# Mission-split screen (#408): control is the adopted risk-mix value (riskmix 40% + mid-depth 30%),
# `GAMES` and `SHARE` scale the recipe so the two arms are always run at the same budget.
# candidate is the same recipe on the mission-split value (one net per tile being built). Everything
# else is fixed: 3,250 games, batch 6, merged scale 2, lr 3e-4, seed 1, the same dumps and the same
# eval (80 games, 2-ply), so the two numbers differ only in the value function.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=${DUMP:-/tmp/game2048-risk-v1.dmp}
s=${SHALLOW_DUMP:-/tmp/game2048-shallow-both-v1.dmp}
[[ -f "$d" && -f "$s" ]]
share=${SHARE:-30}
games=${GAMES:-3250}
eseed=${EVAL_SEED:-29000}
eranges=${EVAL_RANGES:-2}

arm_run() { # arm variant
  local arm=$1 variant=$2 out=/tmp/game2048-mix-score-$1.bin
  cp ai/solver/nn_weights.bin "$out"
  env ${SPLIT_ENV:-} GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=$share \
    zig build nn -Doptimize=ReleaseFast -Dnn-simd -- "$games" 0 9000 0.0003 1 "$variant" 30 "$out" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-mix-$arm.log"
  local line
  line=$(grep "trained $games games," "/tmp/game2048-mix-$arm.log" | tail -1)
  printf 'METRIC training_seconds_%s=%s\n' "$arm" "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
  printf 'METRIC training_moves_%s=%s\n' "$arm" "$(printf '%s' "$line" | sed -E 's/.*trained [0-9]+ games, ([0-9]+) moves.*/\1/')"
  # holdout score of the produced model, on the same spawn tape for both arms
  zig build nn -Doptimize=ReleaseFast -- 0 40 "$eseed" 0 "$eranges" "$variant" 30 "$out" 1 - "$d" 40 2 2>&1 | tee "/tmp/game2048-mix-eval-$arm.log"
  local score reach
  score=$(grep -o 'avg score=[0-9.]*' "/tmp/game2048-mix-eval-$arm.log" | tail -1 | cut -d= -f2)
  reach=$(grep -o 'reach4096=[0-9]*/[0-9]* reach8192=[0-9]*/[0-9]*' "/tmp/game2048-mix-eval-$arm.log" | tail -1)
  printf 'METRIC score_%s=%s\n' "$arm" "$score"
  eval "score_$arm=\$score"
  printf 'METRIC reach_%s=%s\n' "$arm" "$(printf '%s' "$reach" | sed -E 's#reach4096=([0-9]+)/([0-9]+) reach8192=([0-9]+)/([0-9]+)#\1, \3#')"
}

mode=${ARM:-all}
[[ "$mode" == all || "$mode" == control ]] && arm_run control riskmix
[[ "$mode" == all || "$mode" == candidate ]] && arm_run candidate mission
# the primary metric is the candidate's holdout score; the control number is the same-run reference
[[ -n "${score_candidate:-}" ]] && printf 'METRIC holdout_score=%s\n' "$score_candidate"
[[ -n "${score_control:-}" ]] && printf 'METRIC control_score=%s\n' "$score_control"
