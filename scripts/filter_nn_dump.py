# ruff: noqa: INP001

"""Filter a 2048-DMP checkpoint pool without changing its binary format."""

import argparse
import struct
from pathlib import Path
from typing import Final

MAGIC: Final = b"2048-DMP"
HEADER_SIZE: Final = 12
ENTRY_SIZE: Final = 16


def filter_dump(
    data: bytes,
    *,
    min_tile: int,
    min_empties: int,
    max_empties: int,
) -> bytes:
    """Keep entries whose maximum tile and empty-cell count are in range."""
    if min_tile <= 0 or min_tile & (min_tile - 1):
        msg = "min tile must be a positive power of two"
        raise ValueError(msg)
    if not 0 <= min_empties <= max_empties <= ENTRY_SIZE:
        msg = "empty range must satisfy 0 <= min <= max <= 16"
        raise ValueError(msg)
    if len(data) < HEADER_SIZE:
        msg = "dump too short"
        raise ValueError(msg)
    if data[: len(MAGIC)] != MAGIC:
        msg = "bad dump magic"
        raise ValueError(msg)

    count = struct.unpack_from("<I", data, len(MAGIC))[0]
    expected_size = HEADER_SIZE + count * ENTRY_SIZE
    if len(data) != expected_size:
        msg = f"wrong dump size: expected {expected_size}, got {len(data)}"
        raise ValueError(msg)

    min_level = min_tile.bit_length() - 1
    kept: list[bytes] = []
    for index in range(count):
        start = HEADER_SIZE + index * ENTRY_SIZE
        entry = data[start : start + ENTRY_SIZE]
        empties = entry.count(0)
        if max(entry) >= min_level and min_empties <= empties <= max_empties:
            kept.append(entry)

    return MAGIC + struct.pack("<I", len(kept)) + b"".join(kept)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a 2048-DMP pool by maximum tile and empty-cell count.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-tile", type=int, default=8192)
    parser.add_argument("--min-empties", type=int, default=1)
    parser.add_argument("--max-empties", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = args.input.read_bytes()
    total = struct.unpack_from("<I", data, len(MAGIC))[0] if len(data) >= HEADER_SIZE else 0
    result = filter_dump(
        data,
        min_tile=args.min_tile,
        min_empties=args.min_empties,
        max_empties=args.max_empties,
    )
    kept = struct.unpack_from("<I", result, len(MAGIC))[0]
    args.output.write_bytes(result)
    print(f"kept {kept}/{total} entries in {args.output}")


if __name__ == "__main__":
    main()
