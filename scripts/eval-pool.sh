#!/usr/bin/env bash
# The dedicated evaluation pool (#408): rung evaluation must not start games on the boards the trainer
# consumed. `scripts/stage-eval.sh` and `.auto/measure.sh` therefore take their start boards from a pool
# recorded by a *separate* self-play pass with its own seed, never from the training dump.
#
#   pool=$(scripts/eval-pool.sh)     # prints the path; records the pool on the first call
#
# The recipe is the trainer's own start recipe (`riskdump2`, balanced buckets from 2-ply self-play) so the
# boards sit at the same rungs, at a seed the training run never plays. Recording 30 games takes a couple
# of minutes, so the pool is stored under a content key and every later screen reuses it.
#
# Knobs: EVAL_POOL_GAMES (30), EVAL_POOL_SEED (991100), EVAL_POOL_WEIGHTS (the shipped net),
#        EVAL_POOL_BUILD (extra build flags for the recording run), EVAL_POOL_CACHE_DIR
#        (default .auto/cache/eval-pool).
#
# `--print-key` prints the content key and records nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

games=${EVAL_POOL_GAMES:-30}
seed=${EVAL_POOL_SEED:-991100}
weights=${EVAL_POOL_WEIGHTS:-ai/solver/nn_weights.bin}
build=${EVAL_POOL_BUILD:-}
root=${EVAL_POOL_CACHE_DIR:-.auto/cache/eval-pool}

test -e "$weights" || {
  printf 'eval-pool: missing %s\n' "$weights" >&2
  exit 1
}

# The key is the recording command, so a change to the games, seed, weights or recipe records a new pool
# instead of silently reusing boards the new recipe would not produce.
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
key=$(printf 'variant=riskdump2\ngames=%s\nseed=%s\nweights=%s\nbuild=%s\n' \
  "$games" "$seed" "$(sha256 "$weights")" "$build" | shasum -a 256 | cut -d' ' -f1)

if [[ ${1:-} == --print-key ]]; then
  printf '%s\n' "$key"
  exit 0
fi

pool=$root/$key.dmp
if [[ -f "$pool" ]]; then
  printf '%s\n' "$pool"
  exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# The recording run plays self-play games, so the runner refuses a weights path at the shipped net
# (`refusing to train into the shipped net`): the recording copy is the candidate file.
cp "$weights" "$tmp/start.bin"
mkdir -p "$root"
# The recording run prints its own metrics; stdout stays reserved for the path this script prints.
# shellcheck disable=SC2086 # EVAL_POOL_BUILD is a list of build flags, split on purpose
if ! zig build nn -Doptimize=ReleaseFast $build -- "$games" 0 "$seed" 0 1 riskdump2 30 \
  "$tmp/start.bin" 1 - "$tmp/pool.dmp" >&2; then
  printf 'eval-pool: recording failed\n' >&2
  exit 1
fi
# Move atomically: a screen that starts while another records must see either no pool or a whole one.
mv "$tmp/pool.dmp" "$pool.part"
mv "$pool.part" "$pool"
printf '%s\n' "$pool"
