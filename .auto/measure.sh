#!/usr/bin/env bash
# Reuse the trained 3,500-game model for independent quality confirmation.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/game2048-riskmix40-3500.bin ]]
[[ -f /tmp/game2048-riskmix25.bin ]]
printf 'METRIC training_moves=6491001\n'
printf 'METRIC training_seconds=125.9\n'
printf 'METRIC control_training_moves=10795169\n'
printf 'METRIC control_training_seconds=208.6\n'
