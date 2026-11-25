#!/usr/bin/env bash
# Autoresearch entry point. Primary metric: serial 2-ply ms/move (lower is better).
#
# Wall clock is useless here: this box runs other heavy jobs, so the CPU clock scales by ~2x
# between windows. Every number is therefore an A/B ratio: the working tree and a fixed anchor
# commit (BASE_REF, the pre-SIMD-dot baseline) each play one 2-ply game, alternately, and the
# reported ms/move is ANCHOR * (worktree user-CPU ms/move) / (anchor user-CPU ms/move).
# ANCHOR is the 4.06 ms/move the anchor commit was logged at on a quiet machine, so the metric is
# comparable across hours. avg2ply here is a 1-game sanity check (148,112 for an unchanged net);
# use .auto/score.sh for the real 20-game strength gate.
#
# usage: ./.auto/measure.sh   (env: GAMES=1 REPS=2 SEED=9200 BASE_REF=f07dca1 ANCHOR=4.06)
set -euo pipefail
export BASE_REF="${BASE_REF:-f07dca1}"
export ANCHOR="${ANCHOR:-4.06}"
exec bash "$(dirname "$0")/ab.sh"
