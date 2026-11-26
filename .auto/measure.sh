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
#   env: ROW=15 (policy row: 15 = deep3+TT = the product default), BASE=9000, NSEEDS=5, GAMES=20,
#        NET=ai/solver/nn_weights.bin, MAXJOBS=5
set -euo pipefail
ROW="${ROW:-15}"
BASE="${BASE:-9000}"
NSEEDS="${NSEEDS:-5}"
GAMES="${GAMES:-20}"
exec bash "$(dirname "$0")/suite.sh" "$ROW" "$BASE" "$NSEEDS" "$GAMES"
