#!/usr/bin/env bash
# Interleaved mirrored CPU screen for bit-identical speedups on row 74 (Mode.e4_rec / Policy.nn2e4r).
# Candidate binary (built from working tree) vs saved pre-change nn2e4r baseline binary.
# checks.sh enforces exact equality of score and moves (no move changes allowed).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f /tmp/search-bench-override.env ]] && . /tmp/search-bench-override.env

POOL=/tmp/game2048-risk-v2.dmp
if [[ ! -f "$POOL" ]]; then
  cp .auto/pools/risk-v2.dmp "$POOL"
fi

SEED=${SEARCH_EVAL_SEED:-101000}
ROW=${SEARCH_EVAL_ROW:-74}
THREADS=${SEARCH_EVAL_THREADS:-4}

BASE_BIN=.auto/cache/nn2e4r-base/nn
[[ -x "$BASE_BIN" ]]
WEIGHT_SHA=678c263ab97f90630e3f031459c061d0f83ac8bdf765ab697dc8b681e3ff95fa
[[ "$(shasum -a 256 ai/solver/nn_weights.bin | cut -d' ' -f1)" == "$WEIGHT_SHA" ]]

zig build nn-bin -Doptimize=ReleaseFast
CAND_BIN=/tmp/game2048-nn2e4r-cand-nn
cp zig-out/bin/nn "$CAND_BIN"
chmod +x "$CAND_BIN"

rm -f /tmp/search-bench-blocks.txt
# 4 blocks of 4 games each -> seeds SEED+0..SEED+15 per arm, order A B B A B A A B (A = baseline binary).
ORD=(A B B A B A A B)
for i in 0 1 2 3 4 5 6 7; do
  arm=${ORD[$i]}
  bseed=$((SEED + (i / 2) * 4))
  if [[ "$arm" == A ]]; then
    bin="$BASE_BIN"
    tag="ctrl_$i"
  else
    bin="$CAND_BIN"
    tag="cand_$i"
  fi
  out=/tmp/search-bench-$tag.log
  /usr/bin/time -p env GAME2048_MAP_MODE=dynamic GAME2048_ROOT_THREADS=1 GAME2048_THREADS="$THREADS" \
    "$bin" 0 4 "$bseed" 0 1 riskmix 30 ai/solver/nn_weights.bin 1 - "$POOL" 40 "$ROW" > "$out" 2>&1
  python3 - "$arm" "$tag" "$out" <<'PY' >> /tmp/search-bench-blocks.txt
import re, sys
arm, tag, path = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
line = [l for l in text.splitlines() if l.startswith('nn ')][-1]
score = float(re.search(r'avg score=([0-9.]+)', line).group(1))
moves = float(re.search(r'avg moves=([0-9.]+)', line).group(1))
leaves = int(re.search(r'leaves=(\d+)', line).group(1))
r8 = int(re.search(r'reach8192=(\d+)/', line).group(1))
user = float(re.search(r'^user ([0-9.]+)$', text, re.M).group(1))
print(f"{arm} {tag} {score} {moves} {leaves} {r8} {user}")
PY
done

python3 - <<'PY'
import json

rows = []
for line in open('/tmp/search-bench-blocks.txt'):
    arm, tag, score, moves, leaves, r8, user = line.split()
    rows.append(dict(arm=arm, tag=tag, score=float(score), moves=float(moves),
                     leaves=int(leaves), r8=int(r8), user=float(user)))

def agg(side):
    sel = [r for r in rows if r['arm'] == side]
    total_moves = sum(round(r['moves'] * 4) for r in sel)
    total_leaves = sum(r['leaves'] for r in sel)
    total_user = sum(r['user'] for r in sel)
    return dict(
        cpu_ms=total_user * 1000.0 / total_moves,
        lpm=total_leaves / total_moves,
        score=sum(r['score'] for r in sel) / len(sel),
        r8=sum(r['r8'] for r in sel),
        games=len(sel) * 4,
        avg_moves=total_moves / (len(sel) * 4),
    )

c = agg('B')
b = agg('A')
rel = 100.0 * c['cpu_ms'] / b['cpu_ms']
vals = {
    'relative_ms_per_move': round(rel, 4),
    'user_ms_per_move': round(c['cpu_ms'], 4),
    'control_user_ms_per_move': round(b['cpu_ms'], 4),
    'leaves_per_move': round(c['lpm'], 4),
    'control_leaves_per_move': round(b['lpm'], 4),
    'score_cand': round(c['score'], 2),
    'score_ctrl': round(b['score'], 2),
    'moves_cand': round(c['avg_moves'], 4),
    'moves_ctrl': round(b['avg_moves'], 4),
    'reach8192_cand': c['r8'],
    'reach8192_ctrl': b['r8'],
    'games': b['games'],
}
with open('/tmp/search-bench-summary.env', 'w') as fh:
    for k, v in vals.items():
        fh.write(f'{k}={v}\n')
for k, v in vals.items():
    print(f'METRIC {k}={v}')
PY
