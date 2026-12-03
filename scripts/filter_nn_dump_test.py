# ruff: noqa: INP001

import struct
import unittest

from filter_nn_dump import filter_dump

MAGIC = b"2048-DMP"
ENTRY_SIZE = 16


def rejection_message(data: bytes) -> str:
    try:
        filter_dump(data, min_tile=8192, min_empties=1, max_empties=1)
    except ValueError as error:
        return str(error)
    return ""


def encoded_dump(*entries: bytes) -> bytes:
    for entry in entries:
        assert len(entry) == ENTRY_SIZE
    return MAGIC + struct.pack("<I", len(entries)) + b"".join(entries)


def board(max_level: int, empties: int) -> bytes:
    assert 0 <= empties <= ENTRY_SIZE - 1
    occupied = ENTRY_SIZE - empties
    cells = bytearray([0] * empties)
    cells.extend([max_level] + [1] * (occupied - 1))
    return bytes(cells)


class FilterDumpTest(unittest.TestCase):
    def test_filters_by_minimum_tile_and_empty_range(self) -> None:
        terminal = board(13, 1)
        roomy = board(13, 2)
        shallower = board(12, 1)
        data = encoded_dump(terminal, roomy, shallower)

        result = filter_dump(
            data,
            min_tile=8192,
            min_empties=1,
            max_empties=1,
        )

        assert result == encoded_dump(terminal)

    def test_rejects_wrong_magic(self) -> None:
        message = rejection_message(b"bad-magic" + struct.pack("<I", 0))
        assert "bad dump magic" in message

    def test_rejects_truncated_entries(self) -> None:
        data = MAGIC + struct.pack("<I", 1) + b"short"
        message = rejection_message(data)
        assert "wrong dump size" in message


if __name__ == "__main__":
    unittest.main()
