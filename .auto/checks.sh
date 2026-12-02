#!/usr/bin/env bash
# Correctness gate for the browser-UX campaign, run by the experiment harness after the
# benchmark: the module still works, the shipped policy still picks the same move on every
# fixed board (a pure speed change must not move it), and the net still plays at 1/2-ply.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
node scripts/wasm-smoke.mjs
node .auto/wasm-moves.mjs
GAMES=${GAMES:-10} ./.auto/score.sh
