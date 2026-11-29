#!/usr/bin/env bash
# Speed harness: forward-pass microbench + 2-ply ms/move.
#
# Both metrics are USER CPU seconds, not wall clock: this machine runs other heavy
# processes (a game, other agents), and wall clock drifts by 2-3x with the load. One
# 2-ply game is single-threaded, so user CPU per move is the honest serial latency.
#
# usage: ./.auto/speed.sh    (env: GAMES=1 REPS=3 SEED=9200)
set -euo pipefail
# `/usr/bin/time -p` is the whole metric, and a minimal container may not ship it.
[ -x /usr/bin/time ] || {
  echo "speed.sh needs /usr/bin/time (apt-get install -y time)" >&2
  exit 1
}

GAMES="${GAMES:-1}"
REPS="${REPS:-3}"
SEED="${SEED:-9200}"
NET="${NET:-ai/solver/nn_weights.bin}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# exe_from_verbose <step> <log>: the executable path Zig ran (the verbose line may carry args).
exe_from_verbose() {
  sed -n "s#^info(verbose): \([^ ]*/$1\)\$#\1#p; s#^info(verbose): \([^ ]*/$1\) .*#\1#p" "$2" | tail -1
}

# build_exe <step> [build args...]: builds a step and echoes the executable path Zig ran.
build_exe() {
  local step="$1"
  shift
  zig build "$step" --verbose "$@" >/dev/null 2>"$TMP/build"
  exe_from_verbose "$step" "$TMP/build"
}

# cpu_seconds <exe> <args...>: user CPU seconds of one run. The tool prints its report on stderr,
# so both streams land in $TMP/out and callers grep there.
cpu_seconds() {
  local exe="$1"
  shift
  /usr/bin/time -p "$exe" "$@" >"$TMP/out" 2>&1 || true
  sed -n 's/^user //p' "$TMP/out"
}

# best_ns_per_call <simd true|false>: min over REPS of user CPU / 1e6 iterations.
best_ns_per_call() {
  local exe best="" cpu
  exe="$(build_exe bench-forward -Doptimize=ReleaseFast -Dnn-simd="$1")"
  for _ in $(seq 1 "$REPS"); do
    cpu="$(cpu_seconds "$exe")"
    [ -z "$cpu" ] && continue
    local ns
    ns="$(awk -v c="$cpu" 'BEGIN{printf "%.2f", c * 1000}')"
    if [ -z "$best" ] || awk "BEGIN{exit !($ns < $best)}"; then best="$ns"; fi
  done
  grep -E '^(forward|leaf):' "$TMP/out" || true
  printf '%s' "$best"
}

fw_out="$(best_ns_per_call true)"
fw_ns="${fw_out##*$'\n'}"
printf '%s\n\n' "${fw_out%$'\n'*}"
echo "METRIC forward_ns=$fw_ns"
fs_out="$(best_ns_per_call false)"
fs_ns="${fs_out##*$'\n'}"
printf '%s\n\n' "${fs_out%$'\n'*}"
echo "METRIC forward_scalar_ns=$fs_ns"

# One 2-ply game: 6000+ moves of serial search, so msg/move is the real latency.
zig build nn -Doptimize=ReleaseFast --verbose -- 0 "$GAMES" "$SEED" 0.003 1 resume 30 "$NET" 1 - - - 0,2 \
  >"$TMP/first" 2>"$TMP/build"
nn_exe="$(exe_from_verbose nn "$TMP/build")"
echo "nn exe: $nn_exe"
cat "$TMP/first"
best_ms=""
score=""
moves=""
reach=""
for _ in $(seq 1 "$REPS"); do
  [ -z "$moves" ] && moves="$(sed -n 's/.* moves=\([0-9.]*\) .*/\1/p' "$TMP/first" | head -1)"
  cpu="$(cpu_seconds "$nn_exe" 0 "$GAMES" "$SEED" 0.003 1 resume 30 "$NET" 1 - - - 0,2)"
  line="$(grep '^nn 2-ply' "$TMP/out" || true)"
  [ -z "$line" ] && { echo "run failed:"; tail -5 "$TMP/out"; exit 1; }
  [ -z "$score" ] && score="$(sed -n 's/.* score=\([0-9.]*\) .*/\1/p' <<<"$line")"
  [ -z "$moves" ] && moves="$(sed -n 's/.* moves=\([0-9.]*\) .*/\1/p' <<<"$line")"
  [ -z "$reach" ] && reach="$(sed -n 's#.*reach8192=\([0-9]*\)/.*#\1#p' <<<"$line")"
  ms="$(awk -v c="$cpu" -v m="$moves" 'BEGIN{printf "%.3f", c * 1000 / m}')"
  echo "METRIC ms_per_move=$ms (user ${cpu}s / ${moves} moves)"
  if [ -z "$best_ms" ] || awk "BEGIN{exit !($ms < $best_ms)}"; then best_ms="$ms"; fi
done
echo "METRIC ms_per_move=$best_ms"
echo "METRIC avg2ply=$score"
echo "METRIC reach8192=$reach"
echo "METRIC moves=$moves"
