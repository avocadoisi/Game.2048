#!/usr/bin/env bash
# Ladder evaluation (#494): play the tail of a game instead of the whole thing.
#
# A full game spends ~6,000 moves on the part of the distribution every strong net saturates
# (2048 and 4096 are reached in ~99% of games), and then resolves the part that actually decides the
# comparison — the 4096 -> 8192 -> 16384 arcs — with a handful of games. Starting from a stored board
# whose max tile is the rung turns the whole budget into the arc above it:
#
#   rung 4096, 320 games  ~= 0.6 M moves   -> P(8192 | started at 4096)
#   rung 8192, 320 games  ~= 0.25 M moves  -> P(16384 | started at 8192)
#   full game, 320 games  ~= 2.0 M moves   -> both arcs, plus the score
#
# The starts come from a pool file in pool order, so two nets play the same boards (paired on the
# board, not only on the seed). The arcs compose: P(8192) = P(4096) * P(8192 | 4096), and the rung
# probabilities are the ones a comparison should look at, because they isolate where a net is weaker.
#
# The pool has to hold checkpoints of the net being compared: it is recorded by a reference policy,
# so a candidate whose play differs is evaluated on boards it may never reach. Both arms of an A/B
# share the pool, so the comparison stays fair; re-record the pool per epoch to keep it honest.
#
# usage: ladder-eval.sh <weights> [pool]
#   pool defaults to /tmp/game2048-risk-v2.dmp (deep checkpoints, recorded by the kept recipe).
# env: RUNGS (default "4096 8192"), GAMES (40, per range), RANGES (8), SEED (29960), VARIANT (deep)
set -euo pipefail

if (($# < 1)); then
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

weights=$1
pool=${2:-/tmp/game2048-risk-v2.dmp}
rungs=${RUNGS:-4096 8192}
games=${GAMES:-40}
ranges=${RANGES:-8}
seed=${SEED:-29960}
variant=${VARIANT:-riskmix}

if [[ ! -f $weights ]]; then
  echo "no such weights file: $weights" >&2
  exit 1
fi
if [[ ! -f $pool ]]; then
  echo "no such pool file: $pool" >&2
  exit 1
fi

zig build nn -Doptimize=ReleaseFast

printf '%-6s %8s %9s %9s %7s %8s %7s\n' rung games score moves seconds r8192 r16384
for rung in $rungs; do
  log=$(mktemp)
  GAME2048_EVAL_RUNG=$rung GAME2048_EVAL_POOL=$pool \
    zig build nn -Doptimize=ReleaseFast -- 0 "$games" "$seed" 0 "$ranges" "$variant" 30 "$weights" 1 - "$pool" 40 2 2>&1 |
    tee "$log" > /dev/null
  # arg 12 is the eval-row filter (`2` = the 2-ply `deep` row), not a training knob.
  row=$(grep -E '^nn 2-ply' "$log" | tail -1)
  score=$(sed -E 's/.*avg score=([0-9.]+).*/\1/' <<< "$row")
  moves=$(sed -E 's/.*avg moves=([0-9.]+).*/\1/' <<< "$row")
  seconds=$(sed -E 's/.*elapsed=([0-9.]+) s.*/\1/' <<< "$row")
  r8192=$(sed -E 's/.*reach8192=([0-9]+)\/.*/\1/' <<< "$row")
  r16384=$(sed -E 's/.*reach16384=([0-9]+)\/.*/\1/' <<< "$row")
  total=$(sed -E 's/.*reach4096=[0-9]+\/([0-9]+).*/\1/' <<< "$row")
  printf '%-6s %8s %9s %9s %7s %8s %7s\n' "$rung" "$total" "$score" "$moves" "$seconds" "$r8192" "$r16384"
  rm -f "$log"
done

cat << 'NOTE'

Read it as: from rung 4096 the `r8192` column is P(8192 | started at 4096), from rung 8192 the
`r16384` column is P(16384 | started at 8192). Compose with the base rate
P(8192) = P(4096) * P(8192 | 4096). A rung whose reach rate is 100% carries no information: start
the measurement at the deepest saturated rung, not at 1024.
NOTE
