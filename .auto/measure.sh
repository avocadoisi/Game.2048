#!/usr/bin/env bash
# Interleaved A/B wasm benchmark of candidate build vs saved wasm baseline on 240 fixed late-game boards.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env

BASE=.auto/cache/wasm-base/game2048.wasm
BOARDS=.auto/cache/wasm-boards.json
[[ -f "$BASE" && -f "$BOARDS" ]]
W1=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$W1" ]]

if [[ -n "${WASM_CAND_OVERRIDE:-}" ]]; then
  CAND="$WASM_CAND_OVERRIDE"
else
  zig build wasm -Doptimize=ReleaseFast
  CAND=zig-out/web/game2048.wasm
fi

node .auto/wasm_bench.mjs "$BASE" "$CAND" "$BOARDS" nn2e4r 2 > /tmp/wasm-bench.json
cat /tmp/wasm-bench.json
python3 - <<'PY'
import json
d = json.load(open('/tmp/wasm-bench.json'))
print(f"METRIC wasm_ms_ratio={d['ratio']:.6f}")
print(f"METRIC wasm_ms_cand={d['msB']:.4f}")
print(f"METRIC wasm_ms_base={d['msA']:.4f}")
print(f"METRIC move_diff={d['moveDiff']}")
print(f"METRIC move_total={d['moveTotal']}")
PY
