#!/usr/bin/env bash
# Average score of ONE eval row over a suite of eval seeds.
#
# Score is deterministic: the same net, row and seeds replay the same games whatever the machine
# load, so a suite can run one process per seed in parallel and its answer never depends on the
# clock (unlike `.auto/measure.sh`). Only `ms/move` in the output is load-sensitive.
#
# usage: .auto/suite.sh <row-index> <seed-base> <n-seeds> [games-per-seed]
#   e.g. .auto/suite.sh 15 9000 5 20      # shipped 3-ply row, seeds 9000-9099, 100 games
#   env: NET=<weights file> MAXJOBS=<parallel seeds> KEEP=1 (leave the raw logs in the dir below)
#        EXTRA=<extra zig build flags> (e.g. "-Dh1=160 -Dh2=40" for a widened net)
#
# Seeds are the historical protocol: seed s means games s..s+games-1.
set -euo pipefail
ROW="${1:?row index}"
BASE="${2:?seed base}"
NSEEDS="${3:?number of seeds}"
GAMES="${4:-20}"
NET="${NET:-ai/solver/nn_weights.bin}"
MAXJOBS="${MAXJOBS:-5}"
EXTRA="${EXTRA:-}"
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"
# A run-owned directory: two suites sharing one path made the second run's `rm -rf` delete the
# first run's per-seed logs while its games were still running, and the parser then died at the end
# with FileNotFoundError after hours of compute (#144).
OUT="${SUITE_DIR:-/tmp/suite-$(date +%Y%m%d-%H%M%S)-$$}"
rm -rf "$OUT"; mkdir -p "$OUT"

pids=()
for i in $(seq 0 $((NSEEDS - 1))); do
    s=$((BASE + i * GAMES))
    ( GAME2048_ROOT_THREADS=1 GAME2048_THREADS="${BLOCK_THREADS:-2}" zig build nn -Doptimize=ReleaseFast $EXTRA -- \
        0 "$GAMES" "$s" 0.003 1 resume 30 "$NET" 1 - - - "$ROW" >"$OUT/$s.log" 2>&1 ) &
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

python3 - "$OUT" "$BASE" "$GAMES" "$NSEEDS" <<'PY'
import math, re, sys, glob, os
out, base, games, nseeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rows = []
for i in range(nseeds):
    seed = base + i * games
    path = os.path.join(out, f"{seed}.log")
    text = open(path).read()
    def g(pat):
        m = re.search(pat, text)
        return m
    sc = g(r"avg score=([0-9.]+)")
    if not sc:
        print(f"missing score for seed {seed}"); sys.exit(1)
    score = float(sc.group(1))
    moves = float(g(r"avg moves=([0-9.]+)").group(1))
    r8 = g(r"reach8192=([0-9]+)/([0-9]+)")
    lm = float(g(r"leaves/move=([0-9.]+)").group(1))
    ms = float(g(r"ms/move=([0-9.]+)").group(1))
    rows.append((seed, score, moves, int(r8.group(1)), int(r8.group(2)), lm, ms))
    print(f"seed {seed}: {score:10.1f}  moves={moves:7.1f}  8192={r8.group(1)}/{r8.group(2)}"
          f"  leaves/move={lm:8.1f}  ms/move={ms:6.2f}")
scores = [r[1] for r in rows]
mean = sum(scores) / len(scores)
sd = (sum((x - mean) ** 2 for x in scores) / max(len(scores) - 1, 1)) ** 0.5
se = sd / math.sqrt(len(scores))
print(f"suite: n_seeds={len(rows)} games/seed={games} total_games={len(rows)*games}")
print(f"score mean {mean:.1f}  sd {sd:.1f}  se {se:.1f}  min {min(scores):.1f}  max {max(scores):.1f}")
print(f"METRIC avg_score={mean:.1f}")
print(f"METRIC score_se={se:.1f}")
print(f"METRIC avg_moves={sum(r[2] for r in rows)/len(rows):.1f}")
print(f"METRIC reach8192={sum(r[3] for r in rows)}/{sum(r[4] for r in rows)}")
print(f"METRIC leaves_per_move={sum(r[5] for r in rows)/len(rows):.1f}")
print(f"METRIC ms_per_move={sum(r[6] for r in rows)/len(rows):.2f}")
PY
