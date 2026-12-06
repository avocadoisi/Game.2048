#!/usr/bin/env bash
# Rung budget allocation (#455): the same seconds, spent three ways, compared by resolution.
#
# #454 calibrated the chain with the *same* number of games at every rung, and there the ladder costs
# more than a full game for the same question (85 s vs 61 s for 80 games). The ladder only pays when
# the budget can be *shifted*: a rung game is short because it starts late
# (rung 8192 is 2,776 moves against 6,406 for a full game), so the deepest rung buys ~1.6x the samples
# per second — and binomial resolution grows with sqrt(n), so the resolution gain is ~1.6x, not 3x.
#
# Three plans, each spending BUDGET seconds:
#   full    everything in full games                    -> P(8192), P(16384), score, from one sample set
#   equal   BUDGET/3 at each rung                       -> the #454 allocation
#   target  a minimum at 2048/4096, the rest at 8192    -> what the chain is actually for
#
# Each plan reports P(8192), P(16384) with a delta-method standard error, and the resolution ratio
# against the full plan (1.0 = same resolution for the same seconds).
#
# usage: rung-budget.sh <weights> [pool]
#   pool defaults to ${GAME2048_EVAL_POOL:-/tmp/game2048-risk-v2.dmp}
# env: BUDGET (120 s per plan), PILOT (8 games per rung for the cost calibration), RANGES (8),
#      SEED (29000), VARIANT (riskmix), ROWS (2), MIN_RUNG_GAMES (16 for the shallow rungs of `target`),
#      DEEP_GAMES (0 = derive the rung-8192 count from BUDGET), P_2048 (0.997), PLANS ("full equal target", subset ok), METRIC (0 = table,
#      1 = `METRIC plan_<name>_arc8192=...` lines for the research runner).
set -euo pipefail

if (($# < 1)); then
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

weights=$1
pool=${2:-${GAME2048_EVAL_POOL:-/tmp/game2048-risk-v2.dmp}}
budget=${BUDGET:-120}
pilot=${PILOT:-8}
ranges=${RANGES:-8}
seed=${SEED:-29000}
variant=${VARIANT:-riskmix}
rows=${ROWS:-2}
min_rung=${MIN_RUNG_GAMES:-16}
p2048=${P_2048:-0.997}
plans=${PLANS:-full equal target}
metric=${METRIC:-0}
deep_games=${DEEP_GAMES:-0}

for f in "$weights" "$pool"; do
  if [[ ! -f $f ]]; then
    echo "no such file: $f" >&2
    exit 1
  fi
done

# run_games <rung|0> <total games>: prints the eval row (rung 0 = full game, env stays unset).
run_games() {
  local rung=$1 total=$2 per_range log
  per_range=$(((total + ranges - 1) / ranges))
  ((per_range < 1)) && per_range=1
  log=$(mktemp)
  local -a rung_env=()
  if [[ $rung != 0 ]]; then
    rung_env=(GAME2048_EVAL_RUNG="$rung" GAME2048_EVAL_POOL="$pool")
  fi
  env "${rung_env[@]}" \
    zig build nn -Doptimize=ReleaseFast \
    -- 0 "$per_range" "$seed" 0 "$ranges" "$variant" 30 "$weights" 1 - "$pool" 40 "$rows" > "$log" 2>&1 || {
    echo "eval failed (rung $rung, $per_range per range):" >&2
    tail -5 "$log" >&2
    rm -f "$log"
    exit 1
  }
  grep -E 'avg score=' "$log" | tail -1
  rm -f "$log"
}

field() { sed -E "s/.*$1=([0-9.]+).*/\1/" <<< "$2"; }
count() { sed -E "s/.*reach$1=([0-9]+)\/.*/\1/" <<< "$2"; }
total_of() { sed -E 's/.*reach4096=[0-9]+\/([0-9]+).*/\1/' <<< "$1"; }

echo "calibrating cost with $pilot games per rung"
declare -A cost
for rung in 0 2048 4096 8192; do
  row=$(run_games "$rung" "$pilot")
  n=$(total_of "$row")
  sec=$(field elapsed "$row")
  cost[$rung]=$(awk -v s="$sec" -v n="$n" 'BEGIN { printf "%.3f", (n > 0 ? s / n : 0) }')
  printf '  rung %-5s %6s games  %7s s  %6s s/game\n' "$rung" "$n" "$sec" "${cost[$rung]}"
done

s_full=${cost[0]}
s2048=${cost[2048]}
s4096=${cost[4096]}
s8192=${cost[8192]}

n_full=$(awk -v b="$budget" -v s="$s_full" 'BEGIN { printf "%d", b / s }')
n_equal=$(awk -v b="$budget" -v a="$s2048" -v c="$s4096" -v d="$s8192" 'BEGIN { printf "%d", b / (a + c + d) }')
n_target=$(awk -v b="$budget" -v m="$min_rung" -v a="$s2048" -v c="$s4096" -v d="$s8192" \
  'BEGIN { n = (b - m * (a + c)) / d; printf "%d", (n < m ? m : n) }')
if ((deep_games > 0)); then
  n_target=$deep_games
fi

echo
echo "plan      rungs (games)                     budget use"
printf 'full      %s\n' "$n_full"
printf 'equal     each rung %s\n' "$n_equal"
printf 'target    2048 %s / 4096 %s / 8192 %s\n' "$min_rung" "$min_rung" "$n_target"

echo
printf '%-8s %-6s %6s %8s %9s %9s %8s %8s\n' plan rung games P8192 P16384 se8192 se16384 seconds

# a plan is "wanted" when its name appears in PLANS; compared inline rather than through a helper,
# because shellcheck's SC2310 forbids calling a function in an if-condition (`set -e` is off there).
want_full=0
[[ " $plans " == *" full "* ]] && want_full=1

# full plan: one sample set, straight rates
# shellcheck disable=SC2310 # `want` is one `[[ ]]` membership test, so nothing in it can fail
if ((want_full)); then
  row=$(run_games 0 "$n_full")
  fn=$(total_of "$row")
  fh8192=$(count 8192 "$row")
  fh16384=$(count 16384 "$row")
  fsec=$(field elapsed "$row")
  full_line=$(awk -v n="$fn" -v b="$fh8192" -v c="$fh16384" -v s="$fsec" '
  BEGIN {
    p2 = b / n; p3 = c / n
    se2 = sqrt(p2 * (1 - p2) / n); se3 = sqrt(p3 * (1 - p3) / n)
    printf "%.4f %.4f %.4f %.4f %.1f %d %d", p2, p3, se2, se3, s, c, n
  }')
  read -r full_p2 full_p3 full_se2 full_se3 full_sec _ full_n <<< "$full_line"
  printf '%-8s %-6s %6s %8s %9s %9s %8s %8s\n' full game "$full_n" "$full_p2" "$full_p3" "$full_se2" "$full_se3" "$full_sec"

fi

# equal plan: three rungs, chain the rates
# shellcheck disable=SC2310 # `want` is one `[[ ]]` membership test, so nothing in it can fail
if [[ " $plans " == *" equal "* ]]; then
  eq2048=$(run_games 2048 "$n_equal")
  eq4096=$(run_games 4096 "$n_equal")
  eq8192=$(run_games 8192 "$n_equal")
  e1=$(total_of "$eq2048")
  e1a=$(count 4096 "$eq2048")
  e2=$(total_of "$eq4096")
  e2b=$(count 8192 "$eq4096")
  e3=$(total_of "$eq8192")
  e3c=$(count 16384 "$eq8192")
  eq_line=$(awk -v base="$p2048" -v n1="$e1" -v a1="$e1a" -v n2="$e2" -v a2="$e2b" -v n3="$e3" -v a3="$e3c" \
    -v s1="$(field elapsed "$eq2048")" -v s2="$(field elapsed "$eq4096")" -v s3="$(field elapsed "$eq8192")" '
  BEGIN {
    c1 = (n1 > 0 ? a1 / n1 : 0); c2 = (n2 > 0 ? a2 / n2 : 0); c3 = (n3 > 0 ? a3 / n3 : 0)
    p2 = base * c1 * c2; p3 = p2 * c3
    # the 8192 rate is p2; its variance is dominated by c2
    se2 = p2 * sqrt((c2 > 0 && c2 < 1 ? (1 - c2) / (c2 * n2) : 0) + (c1 > 0 && c1 < 1 ? (1 - c1) / (c1 * n1) : 0))
    se3 = p3 * sqrt((c3 > 0 && c3 < 1 ? (1 - c3) / (c3 * n3) : 0) + (c2 > 0 && c2 < 1 ? (1 - c2) / (c2 * n2) : 0) + (c1 > 0 && c1 < 1 ? (1 - c1) / (c1 * n1) : 0))
    printf "%.4f %.4f %.4f %.4f %.1f %d %d", p2, p3, se2, se3, s1 + s2 + s3, a3, n3
  }')
  read -r eq_p2 eq_p3 eq_se2 eq_se3 eq_sec _ eq_n <<< "$eq_line"
  printf '%-8s %-6s %6s %8s %9s %9s %8s %8s\n' equal chain "$eq_n" "$eq_p2" "$eq_p3" "$eq_se2" "$eq_se3" "$eq_sec"

fi

# target plan: minimal shallow rungs, the rest at rung 8192
# shellcheck disable=SC2310 # `want` is one `[[ ]]` membership test, so nothing in it can fail
if [[ " $plans " == *" target "* ]]; then
  tg2048=$(run_games 2048 "$min_rung")
  tg4096=$(run_games 4096 "$min_rung")
  tg8192=$(run_games 8192 "$n_target")
  t1=$(total_of "$tg2048")
  t1a=$(count 4096 "$tg2048")
  t2=$(total_of "$tg4096")
  t2b=$(count 8192 "$tg4096")
  t3=$(total_of "$tg8192")
  t3c=$(count 16384 "$tg8192")
  tg_line=$(awk -v base="$p2048" -v n1="$t1" -v a1="$t1a" -v n2="$t2" -v a2="$t2b" -v n3="$t3" -v a3="$t3c" \
    -v s1="$(field elapsed "$tg2048")" -v s2="$(field elapsed "$tg4096")" -v s3="$(field elapsed "$tg8192")" '
  BEGIN {
    c1 = (n1 > 0 ? a1 / n1 : 0); c2 = (n2 > 0 ? a2 / n2 : 0); c3 = (n3 > 0 ? a3 / n3 : 0)
    p2 = base * c1 * c2; p3 = p2 * c3
    se2 = p2 * sqrt((c2 > 0 && c2 < 1 ? (1 - c2) / (c2 * n2) : 0) + (c1 > 0 && c1 < 1 ? (1 - c1) / (c1 * n1) : 0))
    se3 = p3 * sqrt((c3 > 0 && c3 < 1 ? (1 - c3) / (c3 * n3) : 0) + (c2 > 0 && c2 < 1 ? (1 - c2) / (c2 * n2) : 0))
    printf "%.4f %.4f %.4f %.4f %.1f %d %d", p2, p3, se2, se3, s1 + s2 + s3, a3, n3
  }')
  read -r tg_p2 tg_p3 tg_se2 tg_se3 tg_sec _ tg_n <<< "$tg_line"
  printf '%-8s %-6s %6s %8s %9s %9s %8s %8s\n' target chain "$tg_n" "$tg_p2" "$tg_p3" "$tg_se2" "$tg_se3" "$tg_sec"

fi
if ((want_full)); then
  printf '\nresolution against the full plan (same budget, higher is better)\n'
fi
for plan in equal target; do
  [[ " $plans " == *" $plan "* ]] || continue
  case $plan in
    equal) p2=$eq_p2 p3=$eq_p3 se2=$eq_se2 se3=$eq_se3 ;;
    target) p2=$tg_p2 p3=$tg_p3 se2=$tg_se2 se3=$tg_se3 ;;
    *)
      echo "unknown plan: $plan" >&2
      exit 2
      ;;
  esac
  [[ $plan == equal && -z ${eq_p2:-} ]] && continue
  [[ $plan == target && -z ${tg_p2:-} ]] && continue
  ((want_full)) || continue
  printf '%-8s P8192 %5s%% (se %4s) x%s   P16384 %4s%% (se %4s) x%s\n' "$plan" \
    "$(awk -v x="$p2" 'BEGIN { printf "%.1f", 100 * x }')" "$se2" \
    "$(awk -v a="$full_se2" -v b="$se2" 'BEGIN { printf "%.2f", (b > 0 ? a / b : 0) }')" \
    "$(awk -v x="$p3" 'BEGIN { printf "%.1f", 100 * x }')" "$se3" \
    "$(awk -v a="$full_se3" -v b="$se3" 'BEGIN { printf "%.2f", (b > 0 ? a / b : 0) }')"
done

cat << 'NOTE'

A ratio of 1.0 means the plan resolves the rate as well as full games for the same seconds; anything
above 1.0 buys resolution. Expect sqrt of the cost ratio, not the cost ratio: variance falls as 1/n.
P(16384) is a ~1% event, so even the target plan's error is large (a handful of hits); the ladder is
for comparing two nets on the arc, not for pinning its absolute value.
NOTE

if [[ $metric == 1 ]]; then
  metric_pairs=(full:"${full_p2:-}":"${full_p3:-}" equal:"${eq_p2:-}":"${eq_p3:-}" target:"${tg_p2:-}":"${tg_p3:-}")
  for entry in "${metric_pairs[@]}"; do
    IFS=: read -r name p2 p3 <<< "$entry"
    [[ -z $p2 || -z $p3 ]] && continue
    echo "METRIC arc8192_$name=$p2"
    echo "METRIC arc16384_$name=$p3"
  done
fi
