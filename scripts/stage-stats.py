#!/usr/bin/env python3
"""Exact paired statistics for the staged evaluation (#495).

Reads two `GAME2048_EVAL_TRACE=1` traces (`trace i=<i> best=<tile> score=<s> moves=<m> h=<start board
hash>`) and reports how often each net finished at or above `--target` on the same boards. Both arms
play the same boards, so the comparison is paired: b = candidate reached the target and the control did
not, c = the other way round, and the pair (b, c) drives an exact McNemar test.

    python3 scripts/stage-stats.py --target 8192 cand.trace ctrl.trace

Prints one machine-readable line:

    target=8192 n=160 cand=0.9250 ctrl=0.8313 diff=+0.0938 se=0.0257 p=0.0004 verdict=pass

Boards are paired on `h`, the hash of the board a game started from, so a run recorded with a different
RANGES or EVAL_GAMES is refused instead of being paired on a game index that now names another board.
`--by index` restores the pairing on `i`, which is what a trace recorded before `h=` needs.

`verdict` is `pass`, `fail` or `flat`: `fail` needs the 95% upper bound of the difference below
-`--tolerance` (default 0.01), or - when the control is at or above `--saturated` (0.95) - a candidate
more than `--floor-gap` (0.05) under it. `flat` means the control pinned the arc at 100% and the
candidate matched it, so the stage carries no information: start deeper.
"""

import argparse
import math
import sys
from pathlib import Path


class TraceMismatchError(Exception):
    """The two traces do not describe the same games, so they cannot be paired."""


def read_trace(path):
    """Return one dict of ints per `trace` line, keyed by field name."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith("trace "):
            continue
        rows.append({name: int(value) for name, value in (item.split("=", 1) for item in line.split()[1:])})
    return rows


def index_by_hash(rows, path):
    """Return {h: row} for one trace, or raise when a line cannot be paired on its board."""
    index = {}
    for row in rows:
        if "h" not in row:
            game = row.get("i")
            message = f"{path}: no h= start board hash on the line for i={game}; re-record it or pass --by index"
            raise TraceMismatchError(message)
        if row["h"] in index:
            first = index[row["h"]]["i"]
            message = f"{path}: h={row['h']} appears twice (i={first} and i={row['i']})"
            raise TraceMismatchError(message)
        index[row["h"]] = row
    return index


def pair_by_hash(cand, ctrl, cand_path, ctrl_path):
    """Pair the two traces on the start board hash.

    `i` is the game index (`eval_seed + range * eval_games + g`), so it names the same board in both
    runs only when both used the same RANGES and EVAL_GAMES. `h` names the board itself; the two sides
    must still agree on which game played it, so a board that moved to another index is refused too.
    """
    cand_by_hash = index_by_hash(cand, cand_path)
    ctrl_by_hash = index_by_hash(ctrl, ctrl_path)
    unmatched = sorted(set(cand_by_hash) ^ set(ctrl_by_hash))
    if unmatched:
        first = unmatched[0]
        side = cand_path if first in cand_by_hash else ctrl_path
        message = f"{len(unmatched)} start board(s) are on one side only, e.g. h={first} is in {side} only"
        raise TraceMismatchError(message)
    for board_hash, row in cand_by_hash.items():
        other = ctrl_by_hash[board_hash]["i"]
        if other != row["i"]:
            message = f"h={board_hash} is game i={row['i']} in {cand_path} but i={other} in {ctrl_path}"
            raise TraceMismatchError(message)
    keys = sorted(cand_by_hash)
    return keys, {key: cand_by_hash[key]["best"] for key in keys}, {key: ctrl_by_hash[key]["best"] for key in keys}


def pair_by_index(cand, ctrl):
    """Pair on the game index `i`; a repeated `i` keeps the last line and only shared indices count."""
    cand_best = {row["i"]: row["best"] for row in cand}
    ctrl_best = {row["i"]: row["best"] for row in ctrl}
    return sorted(set(cand_best) & set(ctrl_best)), cand_best, ctrl_best


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p value for b discordant pairs one way and c the other."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--saturated", type=float, default=0.95)
    parser.add_argument("--floor-gap", type=float, default=0.05)
    parser.add_argument("--label", default="stage")
    parser.add_argument("--by", choices=["hash", "index"], default="hash")
    parser.add_argument("candidate")
    parser.add_argument("control")
    args = parser.parse_args()

    cand = read_trace(args.candidate)
    ctrl = read_trace(args.control)
    try:
        if args.by == "index":
            shared, cand_best, ctrl_best = pair_by_index(cand, ctrl)
        else:
            shared, cand_best, ctrl_best = pair_by_hash(cand, ctrl, args.candidate, args.control)
    except TraceMismatchError as error:
        print(f"{args.label}: {error}", file=sys.stderr)
        return 2
    if not shared:
        print(f"{args.label}: no shared game indices between the two traces", file=sys.stderr)
        return 2

    succ_c = sum(1 for key in shared if cand_best[key] >= args.target)
    succ_k = sum(1 for key in shared if ctrl_best[key] >= args.target)
    b = sum(1 for key in shared if cand_best[key] >= args.target and ctrl_best[key] < args.target)
    c = sum(1 for key in shared if cand_best[key] < args.target and ctrl_best[key] >= args.target)
    n = len(shared)
    diff = (b - c) / n
    # Var(p_cand - p_ctrl) for paired proportions, (b + c)/n^2 - ((b - c)/n)^2 / n.
    var = ((b + c) - (b - c) ** 2 / n) / n**2
    se = math.sqrt(var)
    p = exact_mcnemar(b, c)
    # A gate fails on evidence, not on a point estimate: either the 95% upper bound of the difference
    # is still below -tolerance, or - when the control has pinned this arc at >= `--saturated` - the
    # candidate is more than `--floor-gap` under it (a saturated arc must stay saturated).
    upper = diff + 1.96 * se
    cand_rate = succ_c / n
    ctrl_rate = succ_k / n
    saturated = ctrl_rate >= args.saturated
    below_floor = saturated and cand_rate < ctrl_rate - args.floor_gap
    if below_floor or upper < -args.tolerance:
        verdict = "fail"
    elif saturated and cand_rate == ctrl_rate:
        verdict = "flat"
    else:
        verdict = "pass"
    print(
        f"{args.label} target={args.target} n={n} cand={succ_c / n:.4f} ctrl={succ_k / n:.4f} "
        f"diff={diff:+.4f} se={se:.4f} p={p:.4f} better={b} worse={c} verdict={verdict}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
