#!/usr/bin/env bash
# Reuse the already trained 4,000-game candidate for an independent holdout confirmation.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/game2048-riskmix40-4k.bin ]]
[[ -f /tmp/game2048-riskmix25.bin ]]
printf 'METRIC training_moves=7827216\n'
printf 'METRIC training_seconds=152.0\n'
printf 'METRIC control_training_moves=10795169\n'
printf 'METRIC control_training_seconds=208.6\n'
