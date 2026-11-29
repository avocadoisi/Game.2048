#!/usr/bin/env bash
# Control (10k 1-ply polish) vs 2-ply self-play polish at the same net and row 15.
# Chained so the box runs one thing at a time and each result lands in its own log.
set -uo pipefail
cd "$(dirname "$0")/.."

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "eval 1-ply 10k polish"
NET=/tmp/pl10k.bin .auto/suite.sh 15 9000 5 20 >/tmp/ev_pl10k.log 2>&1
grep -E "^METRIC avg_score" /tmp/ev_pl10k.log

cp ai/solver/nn_weights.bin /tmp/p2pol.bin
log "train 2-ply self-play polish, 5000 games at lr 3e-4"
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 resumep2 30 /tmp/p2pol.bin 1 par \
    >/tmp/train_p2pol.log 2>&1
grep -E "^trained" /tmp/train_p2pol.log

log "eval 2-ply polish"
NET=/tmp/p2pol.bin .auto/suite.sh 15 9000 5 20 >/tmp/ev_p2pol.log 2>&1
grep -E "^METRIC avg_score" /tmp/ev_p2pol.log
log done
