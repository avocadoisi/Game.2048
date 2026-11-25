#!/usr/bin/env bash
# Same-clock A/B of the microbenchmark between the working tree and a git ref.
#
# `search_deep` plays a whole deterministic game inside one process, so it resolves ~0.3% and,
# unlike consecutive runs of the same binary, both sides see the same clock: the ref is built in
# a throwaway worktree and the two binaries are alternated rep by rep. Absolute numbers from
# different hours are worthless on this machine - the box drifts 10% between runs.
#
# usage: ./.auto/abbench.sh [ref]   (default HEAD)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
base=${1:-HEAD}
worktree=.auto/abbench-base
trap 'git worktree remove --force "$worktree" >/dev/null 2>&1 || true' EXIT

exe_of() {
    local dir=$1 step=$2 log
    log=$PWD/.auto/.build-$3.log
    ( cd "$dir" && zig build "$step" -Doptimize=ReleaseFast --verbose 2>"$log" )
    sed -n "s#^info(verbose): \([^ ]*/$step\)\$#\1#p" "$log" | tail -1
}

git worktree remove --force "$worktree" >/dev/null 2>&1 || true
git worktree add --force --detach "$worktree" "$base" >/dev/null
ref=$(exe_of "$worktree" bench-forward ref)
wt=$(exe_of . bench-forward wt)
echo "ref=$base $ref"
echo "wt=    $wt"

pick() { "$1" 2>&1 | grep -E "^$2:" | sed -E 's/.* ([0-9]+(\.[0-9]+)?) ns\/(call|move|iter).*/\1/' | head -1; }

for line in search_deep leafl32; do
    printf '%-12s' "$line"
    for rep in 1 2 3; do
        r=$(pick "./$worktree/$ref" "$line")
        w=$(pick "./$wt" "$line")
        printf '  rep%d ref=%s wt=%s (%+.1f%%)' "$rep" "$r" "$w" "$(awk -v r="$r" -v w="$w" 'BEGIN{print (w/r-1)*100}')"
    done
    echo
done
