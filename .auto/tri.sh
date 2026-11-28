#!/usr/bin/env bash
# THREE (or more) eval rows over the same seed blocks, one process per block.
#
# Why: a paired comparison needs the rows to see the *same* games, and running one row per
# process would give each row a different set of boards whenever the block list changes. Here one
# process plays a block once per row back to back, so every row is scored on identical seeds.
#
# usage: .auto/tri.sh <rows> <seed-base> <n-seeds> [games-per-seed]
#   e.g. .auto/tri.sh 8,31,29 5000 12 20    # h4, h4c3, h5 on seeds 5000..5239
#   env: NET=<weights file> MAXJOBS=<parallel blocks> EXTRA=<extra zig build flags>
set -euo pipefail
ROWS="${1:?comma-separated row indices}"
BASE="${2:?seed base}"
NSEEDS="${3:?number of seeds}"
GAMES="${4:-20}"
NET="${NET:-ai/solver/nn_weights.bin}"
MAXJOBS="${MAXJOBS:-3}"
EXTRA="${EXTRA:-}"
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"
OUT="${TRI_DIR:-/tmp/tri-last}"
rm -rf "$OUT"
mkdir -p "$OUT"

# Build once: five concurrent `zig build` calls serialize on the cache lock and can push a single
# deep row past the 30-minute per-game eval cap.
GAME2048_ROOT_THREADS=1 zig build nn -Doptimize=ReleaseFast $EXTRA -- 0 1 0 0.003 1 resume 30 "$NET" 1 - - - 3 >"$OUT/build.log" 2>&1 ||
    { echo "build failed"; tail -3 "$OUT/build.log"; exit 1; }
BIN="$(cd .zig-cache && ls -t o/*/nn 2>/dev/null | head -1)"
BIN="$(cd "$DIR" && echo ".zig-cache/$BIN")"

pids=()
for i in $(seq 0 $((NSEEDS - 1))); do
    s=$((BASE + i * GAMES))
    ( GAME2048_ROOT_THREADS=1 "$BIN" 0 "$GAMES" "$s" 0.003 1 resume 30 "$NET" 1 - - - "$ROWS" >"$OUT/$s.log" 2>&1 ) &
    pids+=($!)
    while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 1; done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
if [ "$status" -ne 0 ]; then
    echo "METRIC eval_error=1"
    grep -h "error\|panic\|timed out" "$OUT"/*.log | head -4
    exit 1
fi

python3 - "$OUT" "$BASE" "$GAMES" "$NSEEDS" "$ROWS" <<'PY'
import math, re, sys, os
out, base, games, nseeds, rows_arg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rows = rows_arg.split(",")
per_row = {r: [] for r in rows}
for i in range(nseeds):
    seed = base + i * games
    text = open(os.path.join(out, f"{seed}.log")).read()
    hits = re.findall(r"avg score=([0-9.]+).*?avg moves=([0-9.]+).*?leaves/move=([0-9.]+).*?ms/move=([0-9.]+).*?reach8192=([0-9]+)/([0-9]+)", text)
    if len(hits) != len(rows):
        print(f"seed {seed}: expected {len(rows)} row results, got {len(hits)}")
        sys.exit(1)
    for r, (sc, mv, lm, ms, r8, r8n) in zip(rows, hits):
        per_row[r].append((seed, float(sc), float(mv), int(r8), int(r8n), float(lm), float(ms)))

for r in rows:
    data = per_row[r]
    print(f"== row {r}")
    for (seed, sc, mv, r8, r8n, lm, ms) in data:
        print(f"seed {seed}: {sc:10.1f}  moves={mv:7.1f}  8192={r8}/{r8n}  leaves/move={lm:8.1f}  ms/move={ms:6.2f}")
    scores = [d[1] for d in data]
    mean = sum(scores) / len(scores)
    sd = (sum((x - mean) ** 2 for x in scores) / max(len(scores) - 1, 1)) ** 0.5
    print(f"row {r}: mean {mean:.1f}  sd {sd:.1f}  se {sd / math.sqrt(len(scores)):.1f}"
          f"  leaves/move {sum(d[5] for d in data) / len(data):.0f}"
          f"  ms/move {sum(d[6] for d in data) / len(data):.2f}"
          f"  8192 {sum(d[3] for d in data)}/{sum(d[4] for d in data)}")
    print(f"METRIC r{r}_mean={mean:.1f}")

base_row = rows[0]
for r in rows[1:]:
    diffs = [b[1] - a[1] for a, b in zip(per_row[base_row], per_row[r])]
    m = sum(diffs) / len(diffs)
    sd = (sum((d - m) ** 2 for d in diffs) / max(len(diffs) - 1, 1)) ** 0.5
    se = sd / math.sqrt(len(diffs))
    wins = sum(1 for d in diffs if d > 0)
    t = m / se if se else 0.0
    print(f"paired row{r} - row{base_row}: mean {m:+.1f}  sd {sd:.1f}  se {se:.1f}  t={t:+.2f}  wins {wins}/{len(diffs)}")
    print(f"METRIC paired_r{r}={m:.1f}")
PY
