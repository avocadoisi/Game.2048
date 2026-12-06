#!/usr/bin/env bash
# Chained rung evaluation (#454): buy the tail arcs separately, then multiply the rates.
#
# One rung measures one arc. Rung 2048 measures P(4096 | reached 2048) plus the whole chain above it,
# rung 4096 measures P(8192 | 4096), rung 8192 measures P(16384 | 8192). All three are cheaper per game
# than a full game (a rung game stops nothing, it *starts* late), and the deepest rung is the only one
# that spends every move on the arc nobody saturates:
#
#   full game   6,217 moves/game   -> all three arcs, plus the score          (224 s / 320 games)
#   rung 2048   4,163 moves/game   -> P(4096|2048) and everything above        (152 s)
#   rung 4096   4,078 moves/game   -> P(8192|4096)                             ( 99 s)
#   rung 8192   2,524 moves/game   -> P(16384|8192)                            ( 65 s)
#
# The chain: P(8192) = P(2048) * c(2048) * c(4096) and P(16384) = that * c(8192), where c(r) is the
# conditional measured in that rung's own games. P(2048) is not measurable from a rung (every rung
# board already has its tile), so it is the calibrated constant P_2048 (0.997 on this pool).
# The score splits the same way: score_at_2048 (calibrated, 20,199) + the rung-2048 run's avg score.
#
# usage: rung-chain.sh <weights> [pool]
#   pool defaults to ${GAME2048_EVAL_POOL:-/tmp/game2048-risk-v2.dmp}.
# env: RUNGS ("2048 4096 8192"), GAMES (80), RANGES (8), SEED (29000), VARIANT (riskmix), ROWS (2),
#      FULL (0; 1 also plays GAMES full games and prints measured vs predicted, for the calibration),
#      P_2048 (0.997), SCORE_AT_2048 (20199), C_2048 / C_4096 / C_8192 (override a measured coefficient).
set -euo pipefail

if (($# < 1)); then
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

weights=$1
pool=${2:-${GAME2048_EVAL_POOL:-/tmp/game2048-risk-v2.dmp}}
rungs=${RUNGS:-2048 4096 8192}
games=${GAMES:-80}
ranges=${RANGES:-8}
seed=${SEED:-29000}
variant=${VARIANT:-riskmix}
rows=${ROWS:-2}
full=${FULL:-0}
p2048=${P_2048:-0.997}
score2048=${SCORE_AT_2048:-20199}

for f in "$weights" "$pool"; do
  if [[ ! -f $f ]]; then
    echo "no such file: $f" >&2
    exit 1
  fi
done

run_row() { # $1 = rung (0 = full game, i.e. the env must stay unset), prints the policy row
  local rung=$1 log
  log=$(mktemp)
  local -a rung_env=()
  if [[ $rung != 0 ]]; then
    rung_env=(GAME2048_EVAL_RUNG="$rung" GAME2048_EVAL_POOL="$pool")
  fi
  env "${rung_env[@]}" \
    zig build nn -Doptimize=ReleaseFast \
    -- 0 "$games" "$seed" 0 "$ranges" "$variant" 30 "$weights" 1 - "$pool" 40 "$rows" > "$log" 2>&1 || {
    echo "eval failed for rung $rung:" >&2
    tail -5 "$log" >&2
    rm -f "$log"
    exit 1
  }
  grep -E 'avg score=' "$log" | tail -1
  rm -f "$log"
}

field() { sed -E "s/.*$1=([0-9.]+).*/\1/" <<< "$2"; }
count() { sed -E "s/.*reach$1=([0-9]+)\/.*/\1/" <<< "$2"; }
pct() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", (b > 0 ? 100 * a / b : 0) }'; }

declare -A score_of seconds_of r4096 r8192 r16384 total_of
printf '%-6s %6s %10s %9s %8s %8s %8s %8s\n' rung games score moves seconds r4096 r8192 r16384
for rung in $rungs; do
  row=$(run_row "$rung")
  score_of[$rung]=$(field 'avg score' "$row")
  seconds_of[$rung]=$(field elapsed "$row")
  total_of[$rung]=$(sed -E 's/.*reach4096=[0-9]+\/([0-9]+).*/\1/' <<< "$row")
  r4096[$rung]=$(count 4096 "$row")
  r8192[$rung]=$(count 8192 "$row")
  r16384[$rung]=$(count 16384 "$row")
  [[ -n ${total_of[$rung]} ]] || total_of[$rung]=0
  printf '%-6s %6s %10s %9s %8s %8s %8s %8s\n' "$rung" "${total_of[$rung]}" "${score_of[$rung]}" \
    "$(field 'avg moves' "$row")" "${seconds_of[$rung]}" "${r4096[$rung]}" "${r8192[$rung]}" "${r16384[$rung]}"
done
# Coefficients: each rung's own conditional. The 8192 rung is defined as "8192 or deeper", so its
# reach8192 is the whole sample and c(8192) is just its reach16384 rate.
c2048=$(awk -v a="${r4096[2048]:-0}" -v b="${total_of[2048]:-0}" 'BEGIN { printf "%.4f", (b > 0 ? a / b : 0) }')
c4096=$(awk -v a="${r8192[4096]:-0}" -v b="${r4096[4096]:-0}" 'BEGIN { printf "%.4f", (b > 0 ? a / b : 0) }')
c8192=$(awk -v a="${r16384[8192]:-0}" -v b="${total_of[8192]:-0}" 'BEGIN { printf "%.4f", (b > 0 ? a / b : 0) }')
printf '\n'
printf 'coefficients   measured   source\n'
printf 'c(2048->4096)  %8s   rung 2048: reach4096 / games\n' "$c2048"
printf 'c(4096->8192)  %8s   rung 4096: reach8192 / reach4096\n' "$c4096"
printf 'c(8192->16384) %8s   rung 8192: reach16384 / games\n' "$c8192"

eff_c2048=${C_2048:-$c2048}
eff_c4096=${C_4096:-$c4096}
eff_c8192=${C_8192:-$c8192}
pred4096=$(awk -v p="$p2048" -v c="$eff_c2048" 'BEGIN { printf "%.4f", p * c }')
pred8192=$(awk -v p="$pred4096" -v c="$eff_c4096" 'BEGIN { printf "%.4f", p * c }')
pred16384=$(awk -v p="$pred8192" -v c="$eff_c8192" 'BEGIN { printf "%.4f", p * c }')
pred_score=$(awk -v s="$score2048" -v t="${score_of[2048]:-0}" 'BEGIN { printf "%.1f", s + t }')
seconds_total=$(awk -v a="${seconds_of[2048]:-0}" -v b="${seconds_of[4096]:-0}" -v c="${seconds_of[8192]:-0}" \
  'BEGIN { printf "%.1f", a + b + c }')

printf '\nchain prediction (P(2048) = %s from calibration)\n' "$p2048"
printf 'P(4096)  %6s%%   = %s * c(2048->4096)\n' "$(awk -v x="$pred4096" 'BEGIN { printf "%.1f", 100 * x }')" "$p2048"
printf 'P(8192)  %6s%%   = P(4096) * c(4096->8192)\n' "$(awk -v x="$pred8192" 'BEGIN { printf "%.1f", 100 * x }')"
printf 'P(16384) %6s%%   = P(8192) * c(8192->16384)\n' "$(awk -v x="$pred16384" 'BEGIN { printf "%.1f", 100 * x }')"
printf 'score    %8s   = score_at_2048 (%s) + rung 2048 avg score\n' "$pred_score" "$score2048"
printf 'cost     %8s s for %s games per rung (%s arc samples)\n' "$seconds_total" "$((games * ranges))" \
  "$((games * ranges))"

if [[ $full == 1 ]]; then
  frow=$(run_row 0)
  f4096=$(count 4096 "$frow")
  f8192=$(count 8192 "$frow")
  f16384=$(count 16384 "$frow")
  ftotal=$(sed -E 's/.*reach4096=[0-9]+\/([0-9]+).*/\1/' <<< "$frow")
  fscore=$(field 'avg score' "$frow")
  printf '\nfull game, same %s games, same seed\n' "$games"
  printf '%-10s %10s %10s %8s\n' quantity predicted measured ratio
  printf '%-10s %10s %10s %8s\n' P4096 "$(awk -v x="$pred4096" 'BEGIN { printf "%.1f%%", 100 * x }')" \
    "$(pct "$f4096" "$ftotal")%" "$(awk -v a="$pred4096" -v b="$f4096" -v t="$ftotal" 'BEGIN { printf "%.2f", (b > 0 ? (t * a) / b : 0) }')"
  printf '%-10s %10s %10s %8s\n' P8192 "$(awk -v x="$pred8192" 'BEGIN { printf "%.1f%%", 100 * x }')" \
    "$(pct "$f8192" "$ftotal")%" "$(awk -v a="$pred8192" -v b="$f8192" -v t="$ftotal" 'BEGIN { printf "%.2f", (b > 0 ? (t * a) / b : 0) }')"
  printf '%-10s %10s %10s %8s\n' P16384 "$(awk -v x="$pred16384" 'BEGIN { printf "%.1f%%", 100 * x }')" \
    "$(pct "$f16384" "$ftotal")%" "$(awk -v a="$pred16384" -v b="$f16384" -v t="$ftotal" 'BEGIN { printf "%.2f", (b > 0 ? (t * a) / b : 0) }')"
  printf '%-10s %10s %10s %8s\n' score "$pred_score" "$fscore" \
    "$(awk -v a="$pred_score" -v b="$fscore" 'BEGIN { printf "%.3f", (b > 0 ? a / b : 0) }')"
fi

cat << 'NOTE'

A ratio far from 1 means the pool boards are not the boards the net actually reaches: they were
recorded by a reference policy, so a much weaker or a much stronger net meets different boards above
the rung. Read the chain as a cheap *comparison* between two nets; read the full game when the
absolute reach rate matters. `c(2048->4096)` is 1.000 for every strong net, so the informative
coefficients are the two above it.
NOTE
