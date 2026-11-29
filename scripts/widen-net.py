#!/usr/bin/env python3
"""Widen a value net so two nets of different capacity can be compared by `pairw`.

`pairw` runs both nets in one process, so both must have the same `h1` / `h2` (the widths are a
compile-time build option, `zig build nn -Dh1=… -Dh2=…`). A narrow net widens exactly: the extra
hidden units get zero weights, so their activation is `relu(0) = 0` and they contribute nothing —
the widened file computes the same value as the original, bit for bit.

    scripts/widen-net.py ai/solver/nn_weights.bin /tmp/ship128.bin --h1 128 --h2 128
    zig build nn -Doptimize=ReleaseFast -Dh1=128 -Dh2=128 -- \
      0 20 9000 0.003 1 pairw 30 /tmp/ship128.bin 1 - /tmp/cand.bin

Layout (little endian, `ai/solver/nn.zig`): 16-byte header (8-byte magic `2048-NN`, u32 version,
u32 endian marker 0x01020304), then f64 weights in struct order:
`w1[256][h1]`, `b1[h1]`, `w2[h2][h1]`, `b2[h2]`, `w3[h2]`, `b3`, then the `-Dfeat` global rows
`wf[feat][h1]` (absent when the source build has no features; `--feat` pads them with zeros).
"""

import argparse
import struct
import sys
from pathlib import Path

INPUTS = 256  # BoardCellCount * levels, see nn.zig
HEADER_LEN = 16


def dims(count: int):
    """Return (h1, h2) for a weight count, or None when no small width fits."""
    for h1 in range(8, 1025, 8):
        rest = count - INPUTS * h1 - h1 - 1
        if rest < 0:
            break
        # rest = h2*h1 + h2 + h2
        if rest % (h1 + 2) == 0:
            h2 = rest // (h1 + 2)
            if h2 > 0:
                return h1, h2
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--h1", type=int, required=True)
    ap.add_argument("--h2", type=int, required=True)
    ap.add_argument("--src-h1", type=int, default=0, help="source h1 (default: infer, which is ambiguous)")
    ap.add_argument("--src-h2", type=int, default=0, help="source h2 (default: infer, which is ambiguous)")
    ap.add_argument(
        "--feat",
        type=int,
        default=0,
        help="global feature rows of the destination build (zig build nn -Dfeat); the source must have none",
    )
    ap.add_argument(
        "--dup",
        action="store_true",
        help="fill the extra units by duplicating existing ones with a zero readout weight: still "
        "value-preserving, but the new units can train (a zero-padded unit is dead under plain ReLU)",
    )
    a = ap.parse_args()

    raw = Path(a.src).read_bytes()
    if len(raw) < HEADER_LEN or raw[:8] != b"2048-NN\0":
        sys.exit(f"{a.src}: not a value net (bad magic)")
    version, marker = struct.unpack("<II", raw[8:HEADER_LEN])
    body = raw[HEADER_LEN:]
    values = list(struct.unpack(f"<{len(body) // 8}d", body))
    if a.src_h1 and a.src_h2:
        h1o, h2o = a.src_h1, a.src_h2
        if len(values) != INPUTS * h1o + h1o + h2o * h1o + h2o + h2o + 1:
            sys.exit(f"{a.src}: {len(values)} values does not match {h1o}/{h2o}")
    else:
        found = dims(len(values))
        if found is None:
            sys.exit(f"{a.src}: {len(values)} values is not a net width")
        h1o, h2o = found
    h1n, h2n = a.h1, a.h2
    if h1n < h1o or h2n < h2o:
        sys.exit(f"cannot narrow {h1o}/{h2o} to {h1n}/{h2n}")

    i = 0
    w1 = [values[i + r * h1o : i + (r + 1) * h1o] for r in range(INPUTS)]
    i += INPUTS * h1o
    b1 = values[i : i + h1o]
    i += h1o
    w2 = [values[i + j * h1o : i + (j + 1) * h1o] for j in range(h2o)]
    i += h2o * h1o
    b2 = values[i : i + h2o]
    i += h2o
    w3 = values[i : i + h2o]
    i += h2o
    b3 = values[i]
    i += 1
    assert i == len(values)

    # `--dup` fills the extra units by copying existing ones instead of zeroing them. The value is
    # still identical (a copy starts with a zero readout weight, so it contributes nothing), but the
    # new units are *alive*: plain ReLU has gradient 0 at z = 0, so a zero-padded unit can never train
    # (its incoming weight stays 0 forever) and widening would just be a re-polish.
    out = []
    n1 = h1n - h1o
    n2 = h2n - h2o
    for row in w1:
        out += row + ([row[j % h1o] for j in range(h1o, h1n)] if a.dup else [0.0] * n1)
    out += b1 + ([b1[j % h1o] for j in range(h1o, h1n)] if a.dup else [0.0] * n1)
    # every hidden-layer-2 unit, old or new, reads only the original h1 units, so the duplicated h1
    # columns never change a pre-activation; the new h1 units train through their own zero readout.
    for j in range(h2n):
        out += (w2[j] if j < h2o else w2[j % h2o]) + [0.0] * n1
    out += b2 + ([b2[j % h2o] for j in range(h2o, h2n)] if a.dup else [0.0] * n2)
    out += w3 + [0.0] * n2
    out += [b3]
    # (#226) the global-feature rows sit at the very end and start at zero: a zero row contributes
    # nothing, so the padded file computes the same value as the original.
    out += [0.0] * (a.feat * h1n)

    with Path(a.dst).open("wb") as f:
        f.write(b"2048-NN\0" + struct.pack("<II", version, marker))
        f.write(struct.pack(f"<{len(out)}d", *out))
    extra = f", feat {a.feat}" if a.feat else ""
    print(f"{a.src} ({h1o}/{h2o}) -> {a.dst} ({h1n}/{h2n}{extra}), {len(out)} values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
