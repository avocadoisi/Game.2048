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
# control reaches the target on every board is `flat` and is skipped with a note: start deeper instead. Each eval game ends at the target
# (`GAME2048_STOP_AT_TILE`, #418), which cannot change a reach verdict; `STOP=0` turns that off.
#
# The control arm plays the same games for the same weights, pool, seed and executable, so a second
# candidate measured on the same conditions reuses its eval log from the content-addressed store of
# `.auto/control-cache.sh` (#419) instead of replaying it. The candidate is never stored.
#
# (#420) A stage can fail early: `LOOKS=2` (or 4) splits its ranges into equal, disjoint blocks and
# re-reads the paired McNemar after each. A look may stop the stage only when the candidate is behind and
# its p beats the O'Brien-Fleming boundary of that look (`.0056` at look 1 of 2, `.0001` at look 1 of 4),
# so the stop cannot spend the stage's 5% before the final verdict would have. `LOOKS=1` (the default)
# is the fixed sample the issue's tables were measured with; `ALPHA=5` is the stage's error in percent.
#
# Knobs: POOL, STAGES, FULL, RANGES, SEED, GAMES-per-stage in STAGES, LOOKS, ALPHA, METRICS=1 to print
#        METRIC lines, CACHE=0 to replay the control even when an entry matches, STAGE_CACHE_DIR for the
#        store (default .auto/cache/stage-control).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091 # the store lives outside scripts/, next to the runner that owns it
. .auto/control-cache.sh

candidate=${1:?usage: scripts/stage-eval.sh <candidate weights> [control weights] [pool]}
control=${2:-ai/solver/nn_weights.bin}
# The default pool is the dedicated evaluation pool (#408): a pool recorded by a separate self-play pass,
# never the dump a training run consumed, so a rung verdict is not a score on boards the net has seen.
pool=${3:-${POOL:-$(scripts/eval-pool.sh)}}
# `TRAIN_DUMP` is the dump a training run reads. Passing the same file as the pool would evaluate on the
# trainer's own boards, so that combination is refused unless `ALLOW_SEEN_POOL=1` measures the leak on
# purpose.
train_dump=${TRAIN_DUMP:-}
if [[ -n "$train_dump" && "$pool" == "$train_dump" && ${ALLOW_SEEN_POOL:-0} != 1 ]]; then
  printf 'stage-eval: the pool is the training dump (%s), so every start board is one the trainer read (#408).\n' "$pool" >&2
  printf 'Record a separate pool with scripts/eval-pool.sh, or set ALLOW_SEEN_POOL=1 to measure the leak.\n' >&2
  exit 1
fi
stages=${STAGES:-"2048:40 4096:160 8192:160"}
ranges=${RANGES:-8}
seed=${SEED:-29960}
cache=${CACHE:-1}
looks=${LOOKS:-1}
alpha=${ALPHA:-5}
root=${STAGE_CACHE_DIR:-.auto/cache/stage-control}
hits=0
misses=0
saved=0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for file in "$candidate" "$control" "$pool"; do
  test -e "$file" || {
    echo "missing $file" >&2
    exit 1
  }
done

# The eval command one (rung, games, weights) needs: eval_env is what `env` adds to the inherited
# environment and eval_argv is the build flags plus the nn argv, so both are also the key material.
eval_cmd() { # rung games weights seed ranges
  local rung=$1 games=$2 weights=$3 seed=$4 ranges=$5
  eval_env=(GAME2048_EVAL_TRACE=1)
  eval_argv=(zig build nn -Doptimize=ReleaseFast -- 0 "$((games / ranges))" "$seed" 0 "$ranges" riskmix 30 "$weights" 1 - "$pool" 40 2)
  if [ -n "$rung" ]; then
    eval_env=(GAME2048_EVAL_RUNG="$rung" GAME2048_EVAL_POOL="$pool" "${eval_env[@]}")
    # (#418) A stage asks whether the rung's next tile arrived; the moves after it cannot change that
    # verdict, so the eval ends each game there. `stop=` in the trace marks those games, and `STOP=0`
    # plays them to game over for a before/after measurement.
    if [ "${STOP:-1}" = 1 ]; then
      eval_env=(GAME2048_STOP_AT_TILE="$((rung * 2))" "${eval_env[@]}")
    fi
  fi
}

eval_run() { # rung games weights log seed ranges
  eval_cmd "$1" "$2" "$3" "$5" "$6"
  env "${eval_env[@]}" "${eval_argv[@]}" 2>&1 | tee "$4" > /dev/null
}

# The trace and the eval row every caller reads out of one eval log.
eval_row() { # log trace -> prints the eval row
  grep -E '^trace ' "$1" > "$2"
  grep -E '^nn 2-ply' "$1" | tail -1
}

# one eval: rung (empty = whole games), games, weights, trace path -> prints the eval row
run_eval() { # rung games weights trace log seed ranges
  eval_run "$1" "$2" "$3" "$5" "$6" "$7"
  eval_row "$5" "$4"
}

# The control arm of one stage. The log is the artifact because the trace, the eval row and the pool
# provenance all come out of it; `cc_lookup` restores it only when every element of the key matches and
# every artifact still hashes to what the entry recorded. Only the cache lines go to stdout, and the
# seconds a hit reports are the ones the fresh run that filled the entry measured.
control_eval() { # rung games trace log seed ranges
  local rung=$1 games=$2 trace=$3 log=$4 seed=$5 ranges=$6
  local secs_file=$log.secs verdict='' secs started
  eval_cmd "$rung" "$games" "$control" "$seed" "$ranges"
  if [ "$cache" = 0 ]; then
    printf '%s\n' 'control cache: off (CACHE=0, fresh run)'
    eval_run "$rung" "$games" "$control" "$log" "$seed" "$ranges"
  else
    cc_material_reset
    cc_material_add control_sha256 "$(cc_sha256 "$control")"
    cc_material_add pool_sha256 "$(cc_sha256 "$pool")"
    cc_material_add eval_executable "zig $(zig version)" "$(cc_build_inputs build.zig build.zig.zon src ai)"
    cc_material_add rung "$rung"
    cc_material_add games "$games"
    cc_material_add seed "$seed"
    cc_material_add ranges "$ranges"
    cc_material_add eval_env "${eval_env[@]}"
    cc_material_add ambient_env "$(cc_ambient_env)"
    cc_material_add eval_argv "${eval_argv[@]}"
    verdict=$(cc_lookup "$root" "log=$log" "secs=$secs_file")
    if [ "$verdict" = hit ]; then
      cc_restore "$root" "log=$log" "secs=$secs_file"
      secs=$(< "$secs_file")
      hits=$((hits + 1))
      saved=$((saved + secs))
      printf 'control cache: hit %s (saved %s s)\n' "$(cc_key)" "$secs"
    else
      misses=$((misses + 1))
      printf 'control cache: miss %s (%s)\n' "$(cc_key)" "${verdict#miss }"
      started=$(date +%s)
      eval_run "$rung" "$games" "$control" "$log" "$seed" "$ranges"
      printf '%s\n' "$(($(date +%s) - started))" > "$secs_file"
    fi
  fi
  eval_row "$log" "$trace" > /dev/null
  # Storing comes after the trace is read out of the log: an eval that recorded no game has already
  # stopped the run there, so a broken control arm never becomes an entry.
  if [ "$cache" != 0 ] && [ "$verdict" != hit ]; then
    cc_store "$root" "log=$log" "secs=$secs_file"
  fi
}

printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' stage games cand ctrl diff p secs verdict
started=$(date +%s)
status=0
if [ "$looks" -gt 1 ]; then
  if [ $((ranges % looks)) -ne 0 ]; then
    echo "LOOKS=$looks does not divide RANGES=$ranges; pick a divisor of the range count" >&2
    exit 2
  fi
  per_look=$((ranges / looks))
else
  per_look=$ranges
fi
for stage in $stages; do
  rung=${stage%%:*}
  games=${stage##*:}
  target=$((rung * 2))
  per_range=$((games / ranges))
  s=$(date +%s)
  # The cumulative trace of every look played so far in this stage: the McNemar of a look is the one a
  # fixed-sample stage would report if it had stopped sampling there, which is what the boundary prices.
  cum_cand=$tmp/cum.cand.trace
  cum_ctrl=$tmp/cum.ctrl.trace
  : > "$cum_cand"
  : > "$cum_ctrl"
  played=0
  verdict=''
  for ((k = 1; k <= looks; k++)); do
    look_seed=$((seed + (k - 1) * per_look))
    control_eval "$rung" "$games" "$tmp/ctrl.trace" "$tmp/ctrl.log" "$look_seed" "$per_look"
    run_eval "$rung" "$games" "$candidate" "$tmp/cand.trace" "$tmp/cand.log" "$look_seed" "$per_look" > /dev/null
    cat "$tmp/ctrl.trace" >> "$cum_ctrl"
    cat "$tmp/cand.trace" >> "$cum_cand"
    played=$((played + per_look * per_range))
    line=$(python3 scripts/stage-stats.py --label "$rung->$target" --target "$target" "$cum_cand" "$cum_ctrl")
    # `stage-stats.py` prints `name=value` fields; the look decision needs the numbers alone.
    read -r _ _target n cand ctrl diff se p _ _ verdict <<< "$(sed -E 's/(^| )[a-z_]+=/\1/g' <<< "$line")"
    if [ "$looks" -gt 1 ] && [ "$k" -lt "$looks" ]; then
      boundary=$(python3 scripts/stage-stats.py --obf "$looks" "$k" "$alpha")
      printf 'look %-5s %6s %9s %9s %9s %7s %7s %s\n' "$k/$looks" "$played" "$cand" "$ctrl" "$diff" "$p" - \
        "$(awk -v d="$diff" -v p="$p" -v b="$boundary" 'BEGIN { if (d < 0 && p < b) print "early fail"; else print "continue" }')"
      if awk -v d="$diff" -v p="$p" -v b="$boundary" 'BEGIN { exit !(d < 0 && p < b) }'; then
        verdict=fail
        break
      fi
    fi
  done
  secs=$(($(date +%s) - s))
  line=$(python3 scripts/stage-stats.py --label "$rung->$target" --target "$target" "$cum_cand" "$cum_ctrl")
  echo "$line"
  # shellcheck disable=SC2034  # n/se/`better`/`worse` are for the reader of the stats line
  read -r _ _target n cand ctrl diff se p _ _ verdict <<< "$(sed -E 's/(^| )[a-z_]+=/\1/g' <<< "$line")"
  printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' "$rung->$target" "$played" "$cand" "$ctrl" "$diff" "$p" "$secs" "$verdict"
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
  control_eval "" 320 "$tmp/ctrl-full.trace" "$tmp/ctrl-full.log" "$seed" "$ranges"
  cand_row=$(run_eval "" 320 "$candidate" "$tmp/cand-full.trace" "$tmp/cand-full.log" "$seed" "$ranges")
  secs=$(($(date +%s) - s))
  cand_score=$(sed -E 's/.*avg score=([0-9.]+).*/\1/' <<< "$cand_row")
  ctrl_score=$(sed -E 's/.*avg score=([0-9.]+).*/\1/' <<< "$(grep -E '^nn 2-ply' "$tmp/ctrl-full.log" | tail -1)")
  printf '%-10s %6s %9s %9s %9s %7s %6s %s\n' full 320 "$cand_score" "$ctrl_score" \
    "$(python3 -c "print(f'{float('$cand_score') - float('$ctrl_score'):+.1f}')")" - "$secs" -
fi

if [ "$cache" != 0 ]; then
  printf 'control cache summary: %s hit(s), %s miss(es), saved %s s\n' "$hits" "$misses" "$saved"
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
