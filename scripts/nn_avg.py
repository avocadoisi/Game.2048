#!/usr/bin/env python3
"""Average the f64 weight payloads of several single-net 2048 weight files.

The file layout is 16 bytes of header (magic, version, endian) followed by the little-endian f64
weights; averaging is done on the payload and the first input's header is kept, so the result parses
exactly like any other weight file.
"""

import sys
from array import array
from pathlib import Path

HEADER = 16


def payload(path):
    raw = Path(path).read_bytes()
    a = array("d")
    a.frombytes(raw[HEADER:])
    if sys.byteorder != "little":
        a.byteswap()
    return raw[:HEADER], a, len(raw)


def main(out, srcs, weights=None):
    header, acc, size = payload(srcs[0])
    w = weights or [1.0] * len(srcs)
    total = sum(w)
    acc = array("d", [x * w[0] / total for x in acc])
    for src, wi in zip(srcs[1:], w[1:], strict=False):
        _, a, s = payload(src)
        if s != size:
            sys.exit(f"{src}: size {s} != {size}")
        for i, x in enumerate(a):
            acc[i] += x * wi / total
    if sys.byteorder != "little":
        acc.byteswap()
    Path(out).write_bytes(header + acc.tobytes())
    print(f"{out}: {len(acc)} weights averaged from {len(srcs)} files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
