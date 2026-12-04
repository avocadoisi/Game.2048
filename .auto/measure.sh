#!/usr/bin/env bash
# The primary metric of the browser-UX campaign: the shipped policy's per-move wall
# clock inside the bundled wasm module (zig-out/web/game2048.wasm), measured on node's
# V8 over a committed board list so the work is identical before and after a change.
# Emits METRIC wasm_ms_per_move (lower is better); the budget is ~100 ms for autoplay.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build wasm -Doptimize=ReleaseFast
exec node .auto/wasm-bench.mjs "${ALGO:-2}" "${REPEATS:-3}"
