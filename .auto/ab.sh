#!/usr/bin/env bash
# A/B the serial 2-ply ms/move of the working tree against a git ref, alternately, so clock
# scaling and contended memory (this box runs other heavy jobs) hit both sides equally.
#
# usage: ./.auto/ab.sh [ref]     (env: GAMES=1 REPS=3 SEED=9200 BASE_DIR=.auto/ab-base
#                                 ANCHOR=4.06 BASE_REF=<ref>)
# prints: METRIC cpu_ms_per_move_worktree / _ref / ratio (wall clock per move; the key names
# are historical -- see ms_per_move below) (worktree / ref, <1 is faster) and
# METRIC ms_per_move = ANCHOR * ratio, i.e. this tree's latency on the scale the 4.06 ms baseline
# was logged on. Anchoring to a fixed ref makes runs separated by hours comparable even when the
# box is busy: both sides of every ratio are measured in the same window.
set -euo pipefail
REF="${1:-${BASE_REF:-HEAD}}"
ANCHOR="${ANCHOR:-4.06}"
GAMES="${GAMES:-1}"
REPS="${REPS:-5}"
SEED="${SEED:-9200}"
BASE_DIR="${BASE_DIR:-.auto/ab-base}"
ARGS=(0 "$GAMES" "$SEED" 0.003 1 resume 30 ai/solver/nn_weights.bin 1 - - - 0,2)
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

exe_from_log() {
  sed -n "s#^info(verbose): \([^ ]*/nn\)\$#\1#p; s#^info(verbose): \([^ ]*/nn\) .*#\1#p" "$1" | tail -1
}

# build <dir> <args...>: build + first run in <dir>, echo the absolute exe path.
build() {
  local dir="$1"
  shift
  (cd "$ROOT" && git worktree remove --force "$dir" >/dev/null 2>&1 || true)
  git worktree add --force --detach "$dir" "$REF" >/dev/null
  (cd "$dir" && zig build nn -Doptimize=ReleaseFast --verbose -- "${ARGS[@]}" >/dev/null 2>"$TMP/build-ref")
  local exe
  exe="$(exe_from_log "$TMP/build-ref")"
  printf '%s/%s' "$(cd "$dir" && pwd)" "${exe#./}"
}

# ms_per_move <dir> <exe>: one timed run; prints ms/move|score|moves|reach8192.
ms_per_move() {
  local dir="$1" exe="$2" wall moves line
  (cd "$dir" && /usr/bin/time -p "$exe" "${ARGS[@]}") >"$TMP/out" 2>&1 || true
  # `real`, not `user`: the metric is per-move latency, and user seconds sum every thread, so a
  # parallel move would look worse the more threads it uses. The METRIC keys keep their historical
  # names so the log stays one series; both sides of the ratio are always measured in one window,
  # so a busy box cancels out.
  wall="$(sed -n 's/^real //p' "$TMP/out")"
  line="$(grep '^nn 2-ply' "$TMP/out" || true)"
  moves="$(sed -n 's/.* moves=\([0-9.]*\) .*/\1/p' <<<"$line")"
  [ -z "$wall" ] && {
    echo "run failed:"
    tail -5 "$TMP/out"
    exit 1
  }
  local score reach lpm
  score="$(sed -n 's/.* score=\([0-9.]*\) .*/\1/p' <<<"$line")"
  reach="$(sed -n 's#.*reach8192=\([0-9]*\)/.*#\1#p' <<<"$line")"
  lpm="$(sed -n 's#.*leaves/move=\([0-9.]*\).*#\1#p' <<<"$line")"
  # ms|score|moves|reach|leaves_per_move: the caller runs in a subshell, so values go on stdout
  printf '%s|%s|%s|%s|%s' "$(awk -v c="$wall" -v m="$moves" 'BEGIN{printf "%.3f", c * 1000 / m}')" \
    "$score" "$moves" "$reach" "$lpm"
}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WT_EXE="$(cd "$ROOT" && zig build nn -Doptimize=ReleaseFast --verbose -- "${ARGS[@]}" >/dev/null 2>"$TMP/build-wt" && exe_from_log "$TMP/build-wt")"
WT_EXE="$ROOT/${WT_EXE#./}"
REF_EXE="$(build "$BASE_DIR" ref)"
trap 'cd "$ROOT" && git worktree remove --force "$BASE_DIR" >/dev/null 2>&1 || true; rm -rf "$TMP"' EXIT

# The ratio is paired inside each rep (worktree and ref alternate inside one window) and the
# MEDIAN of the per-rep ratios is published: `min(wt)/min(ref)` lets one lucky ref rep bias the
# ratio down, which read as a 10% regression for identical code (#61).
wt_best="" ref_best="" wt_score="" wt_moves="" wt_reach="" wt_lpm="" ratios=""
for _ in $(seq 1 "$REPS"); do
  res="$(ms_per_move "$ROOT" "$WT_EXE")" || true
  IFS='|' read -r wt wt_score wt_moves wt_reach wt_lpm <<<"$res"
  case "$wt" in *[0-9]*) ;; *)
    echo "worktree run failed: $res"
    exit 1
    ;;
  esac
  res="$(ms_per_move "$BASE_DIR" "$REF_EXE")" || true
  IFS='|' read -r rf _ _ _ _ <<<"$res"
  case "$rf" in *[0-9]*) ;; *)
    echo "ref run failed: $res"
    exit 1
    ;;
  esac
  ratio="$(awk -v a="$wt" -v b="$rf" 'BEGIN{printf "%.4f", a / b}')"
  ratios="$ratios $ratio"
  echo "wt=$wt ref=$rf ratio=$ratio"
  if [ -z "$wt_best" ] || awk "BEGIN{exit !($wt < $wt_best)}"; then wt_best="$wt"; fi
  if [ -z "$ref_best" ] || awk "BEGIN{exit !($rf < $ref_best)}"; then ref_best="$rf"; fi
done
echo "METRIC cpu_ms_per_move_worktree=$wt_best"
echo "METRIC cpu_ms_per_move_ref=$ref_best"
# Word splitting is the point: the ratios arrive as one space-separated string.
# shellcheck disable=SC2086
median="$(printf '%s\n' $ratios | sort -g | awk '{v[NR] = $1} END {print (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2}')"
awk -v r="$median" -v anchor="$ANCHOR" \
  'BEGIN{printf "METRIC ratio_worktree_over_ref=%.3f\nMETRIC ms_per_move=%.3f\n", r, anchor * r}'
# The worktree now runs four threads, so its wall time tracks the scheduler: a descheduled worker
# stalls the whole move while the single-threaded reference never notices. Report the load the
# verdict was taken under, and refuse to call a slow run a regression when the box was busy.
load1="$(uptime | sed -n 's/.*load averages*: \([0-9.]*\).*/\1/p')"
: "${load1:=0}"
echo "METRIC load1=$load1"
awk -v l="$load1" 'BEGIN{ if (l + 0 > 2) print "warning: load " l " > 2, parallel wall time is not trustworthy"; }'
echo "METRIC avg2ply=$wt_score"
echo "METRIC reach8192=$wt_reach"
echo "METRIC leaves_per_move=$wt_lpm"
echo "METRIC moves=$wt_moves"
