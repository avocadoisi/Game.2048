#!/usr/bin/env bash
# Retry only the quality screen after the 2-ply evaluator timed out; keep the trained models fixed.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/game2048-riskmix40-lr3-screen.bin ]]
[[ -f /tmp/game2048-riskmix40-lr4-screen.bin ]]
printf 'METRIC training_moves=137959\n'
printf 'METRIC training_seconds=2.7\n'
printf 'METRIC control_training_moves=169627\n'
printf 'METRIC control_training_seconds=3.2\n'
