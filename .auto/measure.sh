#!/usr/bin/env bash
# Autoresearch entry point. Primary metric: average score of the shipped policy on a fixed
# 100-game suite (higher is better).
#
# The score is deterministic: the same net, policy row and seeds replay the same games on any
# machine, at any load. So this metric needs no A/B anchor — unlike the old ms/move metric, whose
# recipe lives on in .auto/ab.sh. Only the `ms/move` column of the output is load-sensitive.
#
# The suite is 5 seed blocks x 20 games = 100 games (seeds 9000, 9020, 9040, 9060, 9080 by default),
# which is the documented 9000s protocol widened: the 100-game mean has se ~= 2.1k (~1.3%).
#
# usage: ./.auto/measure.sh
#   env: ROW=8 (policy row: 8 = phase_h4 = the shipped nn3e default in solver.zig:233),
#        BASE=7000, NSEEDS=12, GAMES=20, NET=ai/solver/nn_weights.bin, MAXJOBS=5
#
# The defaults measure the SHIPPED row on the 7000s block, the only 240-game block nobody has tuned
# against (the 9000s are contaminated for depth, block 9060 is an h4 outlier, and the 5000s/6000s
# already served the h4-vs-deep3 decision). suite.sh prints `avg_score` only, while this session's
# primary metric is `avg2ply`, so the wrapper re-emits it under that name.
set -euo pipefail
ROW="${ROW:-8}"
BASE="${BASE:-7000}"
NSEEDS="${NSEEDS:-12}"
GAMES="${GAMES:-20}"
rc=0
out="$(bash "$(dirname "$0")/suite.sh" "$ROW" "$BASE" "$NSEEDS" "$GAMES")" || rc=$?
printf '%s\n' "$out"
printf '%s\n' "$out" | awk -F'[= ]' '/^METRIC avg_score=/{print "METRIC avg2ply=" $3}'
exit "$rc"
