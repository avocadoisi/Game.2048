#!/usr/bin/env bash
# Does a rung verdict depend on the pool's generator? (#421)
#
#   scripts/cross-pool.sh <net A> <net B>
#
# A rung evaluation starts its games from a pool, and the pool of a training run is recorded by that run's
# own policy (`#408` made sure the pool is at least recorded by a *separate* pass). This script asks the
# cross-pool question the way the issue states it: two nets, each with the pool its own self-play records,
# and each net measured on both pools.
#
#   interaction = (B on B's pool - A on B's pool) - (B on A's pool - A on A's pool)
#
# If the interaction is within its standard error, the pool's generator does not decide the verdict; if it
# is not, screens that compare nets trained under different policies need the pool held fixed and named.
# Every cell is one `riskmix 30` rung-2048 eval of `GAMES` games on `RANGES` seeds, so the four cells share
# the board set within a column and the difference inside a column is a paired reading.
#
# Knobs: GAMES (320), RANGES (8), SEED (29000), POOL_GAMES (30), POOL_SEED_A (991100), POOL_SEED_B (991700),
#        RUNG (2048), BUILD (extra build flags).
set -euo pipefail
cd "$(dirname "$0")/.."

net_a=${1:?usage: scripts/cross-pool.sh <net A> <net B>}
net_b=${2:?usage: scripts/cross-pool.sh <net A> <net B>}
games=${GAMES:-320}
ranges=${RANGES:-8}
seed=${SEED:-29000}
rung=${RUNG:-2048}
build=${BUILD:-}

for file in "$net_a" "$net_b"; do
  test -e "$file" || {
    printf 'cross-pool: missing %s\n' "$file" >&2
    exit 1
  }
done

# A pool per net: the recipe is the trainer's own start recipe (`riskdump2`, 2-ply self-play, balanced
# buckets) recorded by that net at its own seed, so each pool is the boards its own policy visits. The
# content key is (weights, seed, games), so a second run on the same nets reuses both files. This mirrors
# `scripts/eval-pool.sh` (#408), inlined here so the measurement does not depend on that PR landing first.
pool_of() { # net seed
  local weights=$1 seed=$2 games="${POOL_GAMES:-30}" root=.auto/cache/eval-pool tmp key pool
  key=$(printf 'variant=riskdump2\ngames=%s\nseed=%s\nweights=%s\n' "$games" "$seed" \
    "$(shasum -a 256 "$weights" | cut -d' ' -f1)" | shasum -a 256 | cut -d' ' -f1)
  pool=$root/$key.dmp
  if [[ -f "$pool" ]]; then
    printf '%s\n' "$pool"
    return
  fi
  tmp=$(mktemp -d)
  cp "$weights" "$tmp/start.bin"
  mkdir -p "$root"
  zig build nn -Doptimize=ReleaseFast -- "$games" 0 "$seed" 0 1 riskdump2 30 \
    "$tmp/start.bin" 1 - "$tmp/pool.dmp" >&2 || {
    printf 'cross-pool: recording %s failed\n' "$weights" >&2
    rm -rf "$tmp"
    exit 1
  }
  mv "$tmp/pool.dmp" "$pool.part"
  mv "$pool.part" "$pool"
  rm -rf "$tmp"
  printf '%s\n' "$pool"
}

# One cell: `riskmix 30` rung eval of `games` games over `ranges` disjoint seeds. Prints the eval row.
cell() { # net pool
  # shellcheck disable=SC2086 # BUILD is a list of extra build flags, split on purpose
  GAME2048_EVAL_RUNG="$rung" GAME2048_EVAL_POOL="$2" zig build nn -Doptimize=ReleaseFast $build -- \
    0 "$((games / ranges))" "$seed" 0 "$ranges" riskmix 30 "$1" 1 - "$2" 40 2 2>&1 |
    grep -E '^nn 2-ply' | tail -1
}

pool_a=$(pool_of "$net_a" "${POOL_SEED_A:-991100}")
pool_b=$(pool_of "$net_b" "${POOL_SEED_B:-991700}")
printf 'pool A (%s): %s\npool B (%s): %s\n' "$(basename "$net_a")" "$pool_a" "$(basename "$net_b")" "$pool_b"

rows=()
for pool in "$pool_a" "$pool_b"; do
  for net in "$net_a" "$net_b"; do
    started=$(date +%s)
    row=$(cell "$net" "$pool")
    secs=$(($(date +%s) - started))
    read -r score se <<< "$(sed -E 's/.*avg score=([0-9.]+) ± ([0-9.]+).*/\1 \2/' <<< "$row")"
    rows+=("$(basename "$net") $(basename "$pool") $score $se $secs")
    printf '%-14s %-22s score=%10s ± %-8s %4s s\n' "$(basename "$net")" "$(basename "$pool")" "$score" "$se" "$secs"
  done
done

printf '%s\n' "${rows[@]}" | python3 -c '
import sys
rows = [line.split() for line in sys.stdin if line.strip()]
cells = {(net, pool): (float(score), float(se)) for net, pool, score, se, _ in rows}
nets = sorted({net for net, _ in cells})
pools = sorted({pool for _, pool in cells})
if len(nets) != 2 or len(pools) != 2:
    sys.exit("cross-pool: expected two nets and two pools")
(a, b), (pa, pb) = nets, pools
first = (cells[(b, pb)][0] - cells[(a, pb)][0]) - (cells[(b, pa)][0] - cells[(a, pa)][0])
se = sum(cells[key][1] ** 2 for key in cells) ** 0.5
print(f"interaction={first:+.1f} ± {se:.1f} (B-on-Bpool minus A-on-Bpool, minus the same on Apool)")
print("verdict=" + ("pool generator matters" if abs(first) > 2 * se else "no interaction at this resolution"))
'
