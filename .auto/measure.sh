#!/usr/bin/env bash
# Wall-time check: alternate 3 control and 3 shallow trainings so thermal drift hits both arms,
# then report the median of each. Moves are identical to the paired 3,250 runs by construction.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
c=/tmp/game2048-wt-control.bin
x=/tmp/game2048-wt-shallow.bin
[[ -f "$d" && -f "$s" ]]
rm -f "$c" "$x"
: > /tmp/game2048-wt-control.log
: > /tmp/game2048-wt-shallow.log
for i in 1 2 3; do
  # `nn` continues from an existing weights_path, so every timed run starts from the shipped net.
  cp ai/solver/nn_weights.bin "$c"
  cp ai/solver/nn_weights.bin "$x"
  GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40 2>&1 | grep 'trained 3250 games,' | sed -E 's/.* in ([0-9.]+) s .*/\1/' >> /tmp/game2048-wt-control.log
  GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
    zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1 | grep 'trained 3250 games,' | sed -E 's/.* in ([0-9.]+) s .*/\1/' >> /tmp/game2048-wt-shallow.log
done
python3 - <<'PY'
import statistics
def med(path):
    xs = [float(x) for x in open(path) if x.strip()]
    print(path, 'runs', xs, 'median', statistics.median(xs))
    return statistics.median(xs)
c = med('/tmp/game2048-wt-control.log')
x = med('/tmp/game2048-wt-shallow.log')
print(f'shallow/control wall ratio {x/c:.4f}')
print(f'METRIC training_seconds={x:.2f}')
print(f'METRIC control_median_s={c:.2f}')
print(f'METRIC shallow_median_s={x:.2f}')
PY
