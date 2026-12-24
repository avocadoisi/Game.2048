#!/usr/bin/env bash
# Paired screen: control and candidate are the same recipe on the same budget, and differ only in what
# the run under test changes (the start pool, the value function, a split axis).
# Recipe: riskmix 40% + mid-depth 30%, batch 6, merged scale 2, lr 3e-4, seed 1, 3,250 games, 80-game
# 2-ply holdout on one spawn tape. Both arms are evaluated on the same tape, so the two numbers are one
# paired comparison and a single run of this script cannot drift with machine noise in the weights.
#
#   DUMP, SHALLOW_DUMP         start pools shared by both arms (default: the adopted v2/v1 pools)
#   CONTROL_DUMP, CANDIDATE_DUMP          per-arm override (a pool-bootstrap then reads here)
#   CONTROL_SHALLOW, CANDIDATE_SHALLOW    per-arm override
#   CONTROL_VARIANT, CANDIDATE_VARIANT    builder per arm (default riskmix)
#   GAMES, SHARE, EVAL_SEED, EVAL_RANGES  budget and holdout knobs (default holdout: 320 games)
#   CONTROL_SHARE, CANDIDATE_SHARE        per-arm mid-depth share
#                                         80 games carries ~4k of model-to-model noise (#422),
#                                         so a decision needs 8 ranges (stderr ~1.5k)
#   SPLIT_ENV                             extra env for both arms, e.g. GAME2048_SPLIT=mixture
#   CONTROL_ENV, CANDIDATE_ENV            extra env for one arm, e.g. GAME2048_ADAM_LR=3e-4
#   ARM                                   all | control | candidate
#   CACHE                                 0 = train and evaluate the control arm fresh (default 1 = reuse
#                                         the entry whose key covers everything the arm depends on)
#   CONTROL_CACHE_DIR                     where those entries live (default .auto/cache/control)
set -euo pipefail
# Optional per-run overrides (gitignored): the experiment runner always invokes this exact path, so a
# screen is selected by writing `.auto/screen.env` rather than by prefixing the command with variables.
# shellcheck disable=SC1091 # the override file is optional and untracked
[[ -f .auto/screen.env ]] && . .auto/screen.env
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
# The eval maps one game per core, so the per-move root pool would hand four threads to every game and
# its three workers spin for the whole run (#92, the same reason `.auto/score.sh` sets this). The pool
# only splits a root move across threads and falls back to the caller's serial loop when it is taken,
# so the move -- and with it every score, move count and leaf count -- is bit-identical either way:
# one 40-game range measured 123,737.9 / 5012.9 moves / 164,526,446 leaves both ways, in 143.6 s with
# the pool and 49.4 s without. Training is 1-ply greedy and never reaches the pool.
export GAME2048_ROOT_THREADS="${GAME2048_ROOT_THREADS:-1}"
# shellcheck disable=SC1091 # the helper sits next to this script
. .auto/control-cache.sh
d=${DUMP:-/tmp/game2048-risk-v2.dmp}
s=${SHALLOW_DUMP:-/tmp/game2048-shallow-both-v1.dmp}
share=${SHARE:-30}
games=${GAMES:-5000}
eseed=${EVAL_SEED:-29000}
eranges=${EVAL_RANGES:-8}
arc_pool=${ARC_POOL:-${DUMP:-/tmp/game2048-risk-v2.dmp}}

arm_train_metrics() { # arm games
  local arm=$1 arm_games=$2 stints
  # Every stint counts: a two-pass pipeline trains `arm_games` twice per seed, so taking the last line
  # would report half the cost (that is how `PIPELINE=restart` looked 2x cheaper than it was, #492).
  stints=$(grep -c "trained $arm_games games," "/tmp/game2048-mix-$arm.log" || true)
  printf 'METRIC training_stints_%s=%s\n' "$arm" "$stints"
  printf 'METRIC training_seconds_%s=%s\n' "$arm" "$(grep "trained $arm_games games," "/tmp/game2048-mix-$arm.log" | sed -E 's/.* in ([0-9.]+) s .*/\1/' | awk '{s+=$1; n+=1} END {printf "%.1f", s}')"
  printf 'METRIC training_moves_%s=%s\n' "$arm" "$(grep "trained $arm_games games," "/tmp/game2048-mix-$arm.log" | sed -E 's/.*trained [0-9]+ games, ([0-9]+) moves.*/\1/' | awk '{s+=$1; n+=1} END {printf "%.0f", s}')"
}

# Both metric functions read the arm's own logs, so a cache hit prints what a fresh run prints.
arm_eval_metrics() { # arm
  local arm=$1 score reach tapes=${EVAL_SEEDS:-$eseed} tape scores=() i=0
  for tape in $tapes; do
    i=$((i + 1))
    scores+=("$(grep -o 'avg score=[0-9.]*' "/tmp/game2048-mix-eval-$arm-$i.log" | tail -1 | cut -d= -f2)")
  done
  score=$(printf '%s\n' "${scores[@]}" | awk '{s+=$1; n+=1} END {printf "%.1f", s/n}')
  reach=$(grep -o 'reach4096=[0-9]*/[0-9]* reach8192=[0-9]*/[0-9]*' "/tmp/game2048-mix-eval-$arm.log" | tail -1)
  printf 'METRIC score_%s=%s\n' "$arm" "$score"
  eval "score_$arm=\$score"
  printf 'METRIC reach_%s=%s\n' "$arm" "$(printf '%s' "$reach" | sed -E 's#reach4096=([0-9]+)/([0-9]+) reach8192=([0-9]+)/([0-9]+)#\1, \3#')"
}

# shellcheck disable=SC2206 # the env and build-flag blocks expand to words (NAME=value, -Dword)
arm_run() { # arm variant
  local arm=$1 variant=$2 out=/tmp/game2048-mix-score-$1.bin
  local dump shallow arm_env arm_share arm_games arm_batch arm_restart arm_lr arm_scale arm_par_arg arm_row
  if [[ "$arm" == control ]]; then
    arm_share=${CONTROL_SHARE:-$share}
    arm_games=${CONTROL_GAMES:-$games}
    arm_batch=${CONTROL_BATCH:-6}
    arm_restart=${CONTROL_RESTART:-70}
    arm_replay=${CONTROL_REPLAY:-30}
    arm_lr=${CONTROL_LR:-0.0003}
    arm_scale=${CONTROL_SCALE:-2}
    arm_par_arg=par; if [[ "${CONTROL_PAR:-1}" == 0 ]]; then arm_par_arg='-'; fi
    arm_row=${CONTROL_EVAL_ROW:-2}
    arm_build=${CONTROL_BUILD:-}
    arm_start=${CONTROL_START:-ai/solver/nn_weights.bin}
    arm_soup_start=${CONTROL_SOUP_START:-0}
    arm_pipeline=${CONTROL_PIPELINE:-single}
    arm_env=${CONTROL_ENV:-}
    dump=${CONTROL_DUMP:-$d}
    shallow=${CONTROL_SHALLOW:-$s}
  else
    arm_share=${CANDIDATE_SHARE:-$share}
    arm_games=${CANDIDATE_GAMES:-$games}
    arm_batch=${CANDIDATE_BATCH:-6}
    arm_restart=${CANDIDATE_RESTART:-70}
    arm_replay=${CANDIDATE_REPLAY:-30}
    arm_lr=${CANDIDATE_LR:-0.0003}
    arm_scale=${CANDIDATE_SCALE:-2}
    arm_par_arg=par; if [[ "${CANDIDATE_PAR:-1}" == 0 ]]; then arm_par_arg='-'; fi
    arm_row=${CANDIDATE_EVAL_ROW:-2}
    arm_build=${CANDIDATE_BUILD:-}
    arm_start=${CANDIDATE_START:-ai/solver/nn_weights.bin}
    arm_soup_start=${CANDIDATE_SOUP_START:-0}
    arm_pipeline=${CANDIDATE_PIPELINE:-single}
    arm_env=${CANDIDATE_ENV:-}
    dump=${CANDIDATE_DUMP:-$d}
    shallow=${CANDIDATE_SHALLOW:-$s}
  fi
  local arm_seeds
  if [[ "$arm" == control ]]; then arm_seeds=${CONTROL_SEEDS:-}; else arm_seeds=${CANDIDATE_SEEDS:-}; fi
  # The start census (#414) rides on the candidate only: it counts, draws nothing, and leaving it out of
  # the control's env keeps every stored control entry reusable under its old key.
  local -a census_env=()
  if [[ "$arm" == candidate ]]; then census_env=(GAME2048_START_STATS=1); fi
  [[ -f "$dump" && -f "$shallow" ]]
  local tapes=${EVAL_SEEDS:-$eseed} eval_rung=${EVAL_RUNG:-2048}
  local train_log=/tmp/game2048-mix-$arm.log
  local -a artifacts=("weights=$out" "train_log=$train_log" "eval_log=/tmp/game2048-mix-eval-$arm.log")
  local -a cmd_env=() cmd_argv=()
  local tape i=0
  for tape in $tapes; do
    i=$((i + 1))
    artifacts+=("eval_$i=/tmp/game2048-mix-eval-$arm-$i.log")
  done

  # The control arm is deterministic, so a screen that changes only the candidate reuses it by content
  # key (#440). The `record` phase keys exactly the commands the `run` phase executes; a hit skips both
  # the training and the evaluation. `CACHE=0` runs fresh and stores nothing.
  local cache=${CACHE:-1} root=${CONTROL_CACHE_DIR:-.auto/cache/control} phase verdict
  cc_material_reset
  if [[ "$arm" == control && "$cache" == 0 ]]; then printf 'control cache: off (CACHE=0, fresh run)\n'; fi

  for phase in record run; do
    if [[ $phase == record ]]; then
      [[ "$arm" == control && "$cache" != 0 ]] || continue
      cc_material_add nn_executable "zig $(zig version)" "$(cc_build_inputs build.zig build.zig.zon src ai)"
      cc_material_add ambient_env "$(cc_ambient_env)"
      cc_material_add arm_start_sha256 "$(cc_sha256 "$arm_start")"
      cc_material_add dump_sha256 "$(cc_sha256 "$dump")"
      cc_material_add shallow_sha256 "$(cc_sha256 "$shallow")"
      # The seed average is produced outside `zig build nn`, so its interpreter and script are inputs too.
      if [[ -n "$arm_seeds" || "${arm_soup_start:-0}" == 1 ]]; then
        cc_material_add train_tools "$(python3 --version 2>&1)" "$(cc_sha256 scripts/nn_avg.py)"
      fi
    else
      : > "$train_log"
      # The eval logs of a previous run can outnumber this run's tapes (three vs two), and the gate
      # globs them: clear this arm's old logs so a check can only ever read what this run played.
      rm -f "/tmp/game2048-mix-eval-$arm.log" "/tmp/game2048-mix-eval-$arm"-*.log
    fi
    # A seed list trains several fine-tunes and scores their weight average (#424): one realization of the
    # recipe is a ±5k lottery at 80 games, so the average is the stable object to compare.
    local seed_files=() seed
    for seed in ${arm_seeds:-1}; do
      local target=$out
      if [[ -n "$arm_seeds" ]]; then target=/tmp/game2048-mix-$arm-seed$seed.bin; fi
      # `arm_start` is the file the run warm-starts from: the shipped weights by default, or a random-init
      # net (made by the `base` variant, the one family that random-inits) for a build whose weight shapes
      # differ from the shipped file (#440).
      if [[ $phase == run ]]; then cp "$arm_start" "$target"; fi
      local arm_dump=$dump
      local passes=1
      # `PIPELINE=twopass` is one round of expert iteration (#442): fine-tune for `games` on the shipped
      # pools, re-record *both* start classes from that model, then fine-tune a second `games` from it on
      # the refreshed starts. It costs two passes of games and one extra recording pass, so the secondary
      # time metric is what decides whether it pays.
      # `PIPELINE=restart` (#479) runs a second stint of the same length from the stint-1 model with the
      # lr schedule restarted, so the decayed tail of pass 1 is followed by a fresh 3e-4 -> 10% anneal
      # instead of the near-zero steps that make a longer single stint worse (#457). No recording pass:
      # the pools stay as they are, which is the only difference from `twopass`.
      if [[ "${arm_pipeline:-}" == twopass || "${arm_pipeline:-}" == restart ]]; then passes=2; fi
      local pass pass_dump=$dump
      local pass_shallow=$shallow
      for ((pass = 1; pass <= passes; pass++)); do
        cmd_env=("${census_env[@]}" ${SPLIT_ENV:-} ${arm_env:-} GAME2048_BATCH_SIZE="$arm_batch" GAME2048_SHALLOW_DUMP="$pass_shallow" GAME2048_SHALLOW_PERCENT="$arm_share")
        # Serial (`-` par slot) has no batch_scale slot: the restart percent sits right after the
        # dump path at arg 12 instead (#499).
        if [[ $arm_par_arg == par ]]; then
          cmd_argv=(zig build nn -Doptimize=ReleaseFast -Dnn-simd ${arm_build:-} -- "$arm_games" 0 9000 "$arm_lr" 1 "$variant" "$arm_replay" "$target" "$seed" par "$pass_dump" "$arm_scale" "$arm_restart")
        else
          cmd_argv=(zig build nn -Doptimize=ReleaseFast -Dnn-simd ${arm_build:-} -- "$arm_games" 0 9000 "$arm_lr" 1 "$variant" "$arm_replay" "$target" "$seed" - "$pass_dump" "$arm_restart")
        fi
        if [[ $phase == record ]]; then
          cc_material_add train_env "${cmd_env[@]}"
          cc_material_add train_argv "${cmd_argv[@]}"
        else
          env "${cmd_env[@]}" "${cmd_argv[@]}" 2>&1 | tee -a "$train_log"
        fi
        if [[ "${arm_pipeline:-}" == twopass && "$pass" -eq 1 ]]; then
          if [[ $phase == run ]]; then cp "$target" "$target.pass1"; fi
          # Only the shallow class is re-recorded, and only the `dump` family saves the buffers: the save
          # block lives inside `if (is_dump)`, so a `riskmix` run writes neither file, and the family is
          # serial (`par` is rejected). The deep file this pass writes is scratch; pass 2 keeps the
          # shipped deep pool. The shallow file is written from scratch, which is what a refresh needs.
          arm_dump=$dump
          pass_shallow=/tmp/game2048-twopass-$arm-shallow.dmp
          if [[ $phase == run ]]; then rm -f "$pass_shallow" "/tmp/game2048-twopass-$arm-deep.dmp"; fi
          cmd_env=("${census_env[@]}" ${SPLIT_ENV:-} ${arm_env:-} GAME2048_SHALLOW_DUMP="$pass_shallow" GAME2048_SHALLOW_RECORD=1 GAME2048_SHALLOW_PERCENT="$arm_share")
          cmd_argv=(zig build nn -Doptimize=ReleaseFast -Dnn-simd ${arm_build:-} -- "$arm_games" 0 9000 0 1 dump "$arm_replay" "$target.pass1" "$seed" - "/tmp/game2048-twopass-$arm-deep.dmp")
          if [[ $phase == record ]]; then
            cc_material_add train_env "${cmd_env[@]}"
            cc_material_add train_argv "${cmd_argv[@]}"
          else
            env "${cmd_env[@]}" "${cmd_argv[@]}" 2>&1 | tee -a "$train_log"
          fi
          pass_dump=$arm_dump
        fi
      done
      seed_files+=("$target")
    done
    # `SOUP_START=1` averages the run's start file into the seed average (#464): the shipped net is a
    # different basin from any single fine-tune, and mixing it in costs one more file in the average.
    if [[ -n "$arm_seeds" ]]; then
      if [[ "$arm" == candidate && -n "${CANDIDATE_SOUP_COVER:-}" ]]; then
        # Coverage-aware soup for the trailing corner table (see .auto/soup_cover.py): the 12-seed
        # mean otherwise dilutes entries only some seeds touched.
        cmd_argv=(python3 .auto/soup_cover.py "$out" "$CANDIDATE_SOUP_COVER" "${seed_files[@]}")
      else
        cmd_argv=(python3 scripts/nn_avg.py "$out" "${seed_files[@]}")
      fi
      if [[ $phase == record ]]; then
        cc_material_add train_argv "${cmd_argv[@]}"
      else
        "${cmd_argv[@]}"
      fi
    fi
    if [[ "${arm_soup_start:-0}" == 1 ]]; then
      cmd_argv=(python3 scripts/nn_avg.py "$out" "$arm_start" "$out")
      if [[ $phase == record ]]; then
        cc_material_add train_argv "${cmd_argv[@]}"
      else
        "${cmd_argv[@]}"
      fi
    fi
    if [[ $phase == run ]]; then arm_train_metrics "$arm" "$arm_games"; fi
    # Holdout score of the produced model, on the same spawn tape for both arms. `EVAL_SEEDS` (#482)
    # plays the same 320-game block on several tapes and averages them: a single 320-game tape carries
    # 1.4-2.1k of sampling error, and two artifacts of the same recipe can differ by 6k on one tape while
    # agreeing on another, so the primary metric is the mean over the tapes (each tape is disjoint, so the
    # mean is one measurement of the artifact, not of the tape).
    # Mid-start evaluation (#496): `EVAL_RUNG` starts every eval game at that rung instead of the opening
    # (rung 2048 reproduces the full game's reach exactly at 0.68x the time). The number it reports is then
    # the *tail* score, so the metric is emitted as `tail_score_320`; `EVAL_RUNG=0` restores whole games and
    # `score_320g`.
    local rung_env=()
    if [[ "$eval_rung" != 0 ]]; then
      rung_env=(GAME2048_EVAL_RUNG="$eval_rung" GAME2048_EVAL_POOL="$dump")
    fi
    # Optional per-arm eval env (`CANDIDATE_ENSEMBLE`, #499): evaluate a function ensemble of the
    # arm's member weight files instead of its soup, without touching the training command.
    if [[ "$arm" == candidate && -n "${CANDIDATE_ENSEMBLE:-}" ]]; then
      rung_env+=(GAME2048_ENSEMBLE="$CANDIDATE_ENSEMBLE")
    fi
    # Optional per-arm eval env (`CANDIDATE_EVAL_ENV="GAME2048_LEAF_SCALE=0.8 ..."`, #501):
    # search-side knobs for the candidate's evaluation only; the control stays the plain kept row.
    if [[ "$arm" == candidate && -n "${CANDIDATE_EVAL_ENV:-}" ]]; then
      # shellcheck disable=SC2206 # the value is a whitespace list of NAME=value words
      rung_env+=(${CANDIDATE_EVAL_ENV})
    fi
    i=0
    for tape in $tapes; do
      i=$((i + 1))
      cmd_env=("${rung_env[@]}")
      cmd_argv=(zig build nn -Doptimize=ReleaseFast ${arm_build:-} -- 0 40 "$tape" 0 "$eranges" "$variant" 30 "$out" 1 - "$dump" 40 "$arm_row")
      if [[ $phase == record ]]; then
        cc_material_add eval_env "${cmd_env[@]}"
        cc_material_add eval_argv "${cmd_argv[@]}"
      else
        env "${cmd_env[@]}" "${cmd_argv[@]}" 2>&1 | tee "/tmp/game2048-mix-eval-$arm-$i.log"
      fi
    done
    if [[ $phase == record ]]; then
      verdict=$(cc_lookup "$root" "${artifacts[@]}")
      if [[ $verdict == hit ]]; then
        cc_restore "$root" "${artifacts[@]}"
        printf 'control cache: hit %s (training and evaluation skipped)\n' "$(cc_key)"
        arm_train_metrics "$arm" "$arm_games"
        arm_eval_metrics "$arm"
        return 0
      fi
      printf 'control cache: miss %s (%s)\n' "$(cc_key)" "${verdict#miss }"
    else
      cp "/tmp/game2048-mix-eval-$arm-1.log" "/tmp/game2048-mix-eval-$arm.log"
      arm_eval_metrics "$arm"
      if [[ "$arm" == control && "$cache" != 0 ]]; then cc_store "$root" "${artifacts[@]}"; fi
    fi
  done
}

mode=${ARM:-all}
[[ "$mode" == all || "$mode" == control ]] && arm_run control "${CONTROL_VARIANT:-riskmix}"
[[ "$mode" == all || "$mode" == candidate ]] && arm_run candidate "${CANDIDATE_VARIANT:-riskmix}"
# the primary metric is the candidate's holdout score; the control number is the same-run reference
# The headline metric's name follows the eval mode: full games emit `full_score_320` (the name the
# full-game campaign used for the same 4-tape mean), rung starts emit `tail_score_320`.
if [[ -n "${score_candidate:-}" ]]; then
  printf 'METRIC holdout_score=%s\n' "$score_candidate"
  if [[ "${EVAL_RUNG:-2048}" = 0 ]]; then printf 'METRIC full_score_320=%s\n' "$score_candidate"; else printf 'METRIC tail_score_320=%s\n' "$score_candidate"; fi
fi
if [[ -n "${score_control:-}" ]]; then printf 'METRIC control_score=%s\n' "$score_control"; fi
# Baseline mode (`ARM=control BASELINE=1`): the control arm alone is the measurement, so a fresh
# source tree can establish the baseline (and store the control cache) without training a candidate.
if [[ -z "${score_candidate:-}" && -n "${score_control:-}" && "${BASELINE:-0}" == 1 ]]; then
  printf 'METRIC full_score_320=%s\n' "$score_control"
fi
# Staged arc check (#495): opt-in (`ARC=1`). The cheap rungs answer "did the mid game survive?" and
# "did the 4096->8192 arc move?" for about a third of the full-game cost, and they fail before spending
# the expensive eval. The headline metric stays `score_320g`: a rung game starts at 0, so it has no score.
if [[ "${ARC:-1}" == 1 && -f /tmp/game2048-mix-score-candidate.bin && -f /tmp/game2048-mix-score-control.bin ]]; then
  arc_log=/tmp/game2048-arc.log
  arc_stages=${ARC_STAGES:-2048:40 4096:160}
  if METRICS=1 STAGES="$arc_stages" RANGES="$eranges" POOL="$arc_pool" \
    ./scripts/stage-eval.sh /tmp/game2048-mix-score-candidate.bin /tmp/game2048-mix-score-control.bin "$arc_pool" > "$arc_log" 2>&1; then
    printf 'METRIC arc_verdict=1\n'
  else
    printf 'METRIC arc_verdict=0\n'
  fi
  grep -E '^METRIC ' "$arc_log" | sed 's/^METRIC stage_eval_seconds=/METRIC arc_seconds=/' || true
fi
# Target-allocation arc block (#457): the same seconds spent as #455's `target` plan -- a minimal block
# at rung 2048/4096 and the rest at rung 8192. At a 120 s budget this resolves P(16384) about 2.5-3x
# better than a full game and P(8192) about 0.4x, so it is the deep-arc instrument, not a score. Read the
# two arms side by side: `arc8192_320` is the 4096->8192 conditional, `arc16384_320` the 8192->16384 one.
if [[ "${ARC_TARGET:-1}" == 1 ]]; then
  for arc_arm in control candidate; do
    arc_weights=/tmp/game2048-mix-score-$arc_arm.bin
    [[ -f $arc_weights ]] || continue
    PLANS=target METRIC=1 BUDGET="${ARC_BUDGET:-120}" PILOT="${ARC_PILOT:-4}" \
      MIN_RUNG_GAMES="${ARC_RUNG4_GAMES:-80}" DEEP_GAMES="${ARC_DEEP_GAMES:-160}" \
      RANGES="$eranges" POOL="$arc_pool" \
      ./scripts/rung-budget.sh "$arc_weights" "$arc_pool" 2>/dev/null \
      | sed -E "s/^METRIC arc8192_target=/METRIC arc8192_$arc_arm=/; s/^METRIC arc16384_target=/METRIC arc16384_$arc_arm=/" || true
  done
fi
exit 0
