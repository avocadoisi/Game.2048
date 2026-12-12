#!/usr/bin/env python3
"""Exact paired statistics for the staged evaluation (#495).

Reads two `GAME2048_EVAL_TRACE=1` traces (`trace i=<i> best=<tile> score=<s> moves=<m> h=<start board
hash> sb=<start board max tile>`) and reports how often each net reached `--target` on the same
boards. A game counts as a reach only when it started below the target (`best >= target` and
`sb < target`): a rung board whose max tile is already the target reaches it without playing a move.
Both arms play the same boards, so the comparison is paired: b = candidate reached the target and the
control did not, c = the other way round, and the pair (b, c) drives an exact McNemar test.

    python3 scripts/stage-stats.py --target 8192 cand.trace ctrl.trace

Prints one machine-readable line:

    target=8192 n=160 cand=0.9250 ctrl=0.8313 diff=+0.0938 se=0.0257 p=0.0004 verdict=pass

and, on a second line, the same comparison in moves rather than yes/no (#410):

    moves-to-target=8192 pairs=160 both=140 cand_median=2980 ctrl_median=3290 median_diff=-310 \
        faster=96 slower=44 ties=0 p=0.0000 censored=20/20 reach200=0.0100/0.0000 ...

`moves-to-target` reads the `r<target>=` field a trace records: the moves the game had played when the
target first stood on the board ("move 0" means the start board already held it, which `sb` filters
out). A game that never reached the target is censored - not dropped and not counted as a huge move
count - so `both` is the number of games both arms reached on, `cand_median`/`ctrl_median`/`median_diff`
are over those games, and `faster`/`slower` feed an exact two-sided sign test. `reach<N>` is the share of
all `n` games that had the target by N moves. A trace recorded before `r<target>=` existed falls back to
the game's whole length and says so on stderr.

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
import statistics
import sys
from pathlib import Path
from statistics import NormalDist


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


def reached(row, target):
    """Whether one game reached the target from a board that was still below it.

    A trace recorded before `sb=` existed leaves the start board unknown, so the old rule stands for
    it; `warn_start_boards` says how many games that covers.
    """
    return row["best"] >= target and row.get("sb", 0) < target


def reach_moves(row, target):
    """The moves the game had played when the target first stood on the board, or None (censored).

    `moves` is the whole game's length, not the move the target fell on, so a trace without the
    `r<target>=` field can only be read as an upper bound; `main` warns when that fallback is used.
    """
    if not reached(row, target):
        return None
    return row.get(f"r{target}", row["moves"])


def warn_reach_field(label, path, rows, keys, target):
    """Warn about the games counted on their whole length because the trace has no `r<target>=`."""
    missing = sum(1 for key in keys if reached(rows[key], target) and f"r{target}" not in rows[key])
    if missing:
        print(
            f"warning: {label}: {missing} game(s) in {path} have no r{target}= reach field; "
            "counted on the whole game's moves",
            file=sys.stderr,
        )


def warn_stopped(label, path, rows, keys):
    """Say when the trace ends games at the target, so `score=`/`moves=` are values at that move.

    `#418` makes that opt-in for the arc evals. The reach counts and the `r<target>=` fields are
    unaffected (a stopped game ends on the move it reached), but anything that averages `score=` or
    `moves=` over these rows would mix a partial game with a complete one.
    """
    stopped = sum(1 for key in keys if rows[key].get("stop", 0) == 1)
    if stopped:
        print(
            f"warning: {label}: {stopped} of {len(keys)} game(s) in {path} ended at the target "
            "(stop=1), so their score= and moves= are values at that move",
            file=sys.stderr,
        )


def warn_start_boards(label, path, rows, keys, target):
    """Warn about the games whose start board makes a reach automatic or unknowable."""
    above = sum(1 for key in keys if rows[key].get("sb", 0) >= target)
    if above:
        print(
            f"warning: {label}: {above} game(s) in {path} started at or above target {target}; "
            "they cannot count as a reach",
            file=sys.stderr,
        )
    unknown = sum(1 for key in keys if "sb" not in rows[key])
    if unknown:
        print(
            f"warning: {label}: {unknown} game(s) in {path} have no sb= start board max tile; "
            f"counted on best >= {target} alone",
            file=sys.stderr,
        )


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
    return sorted(cand_by_hash), cand_by_hash, ctrl_by_hash


def pair_by_index(cand, ctrl):
    """Pair on the game index `i`; a repeated `i` keeps the last line and only shared indices count."""
    cand_rows = {row["i"]: row for row in cand}
    ctrl_rows = {row["i"]: row for row in ctrl}
    return sorted(set(cand_rows) & set(ctrl_rows)), cand_rows, ctrl_rows


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p value for b discordant pairs one way and c the other."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def fmt_value(value):
    """A median or a difference as an int when it is one, one decimal otherwise, `-` when there is none."""
    if value is None:
        return "-"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def moves_line(label, target, arms, shared, horizons):
    """The moves-to-target line: paired median difference on the games both arms reached (#410)."""
    cand_rows, ctrl_rows = arms
    cand = {key: reach_moves(cand_rows[key], target) for key in shared}
    ctrl = {key: reach_moves(ctrl_rows[key], target) for key in shared}
    both = [key for key in shared if cand[key] is not None and ctrl[key] is not None]
    diffs = [cand[key] - ctrl[key] for key in both]
    faster = sum(1 for diff in diffs if diff < 0)
    slower = sum(1 for diff in diffs if diff > 0)
    ties = len(diffs) - faster - slower
    medians = " ".join(
        f"{name}={fmt_value(statistics.median([times[key] for key in both]) if both else None)}"
        for name, times in (("cand_median", cand), ("ctrl_median", ctrl))
    )
    n = len(shared)
    reach = " ".join(
        f"reach{name}={by_horizon(cand, shared, moves):.4f}/{by_horizon(ctrl, shared, moves):.4f}"
        for name, moves in horizon_columns(horizons, ctrl)
    )
    censored_cand = sum(1 for key in shared if cand[key] is None)
    censored_ctrl = sum(1 for key in shared if ctrl[key] is None)
    return (
        f"{label} moves-to-target={target} pairs={n} both={len(both)} {medians} "
        f"median_diff={fmt_value(statistics.median(diffs) if diffs else None)} "
        f"faster={faster} slower={slower} ties={ties} p={exact_mcnemar(faster, slower):.4f} "
        f"censored={censored_cand}/{censored_ctrl} {reach}"
    )


def scored(row):
    """The whole game's score: `total=` when the trace has it, else the tail `score=` (#409)."""
    return int(row.get("total", row["score"]))


def score_line(label, target, arms, shared):
    """The score line: paired mean/median difference on the whole game, not only the reaches (#409).

    A rung game counts only its tail in `score=`, so its number is not comparable with a full game until the
    banked score of the start board is added back; `total=` is that sum, and this line is the paired test the
    binary reach verdict cannot give.
    """
    cand_rows, ctrl_rows = arms
    diffs = [scored(cand_rows[key]) - scored(ctrl_rows[key]) for key in shared]
    better = sum(1 for diff in diffs if diff > 0)
    worse = sum(1 for diff in diffs if diff < 0)
    ties = len(diffs) - better - worse
    cand_mean = statistics.fmean(scored(cand_rows[key]) for key in shared) if shared else 0.0
    ctrl_mean = statistics.fmean(scored(ctrl_rows[key]) for key in shared) if shared else 0.0
    mean_diff = cand_mean - ctrl_mean
    pct = 100.0 * mean_diff / ctrl_mean if ctrl_mean else 0.0
    median_diff = statistics.median(diffs) if diffs else 0.0
    return (
        f"{label} score-to-target={target} pairs={len(shared)} cand_mean={cand_mean:.1f} "
        f"ctrl_mean={ctrl_mean:.1f} mean_diff={mean_diff:+.1f} diff_pct={pct:+.2f}% "
        f"median_diff={median_diff:+.1f} better={better} worse={worse} ties={ties} "
        f"p={exact_mcnemar(better, worse):.4f}"
    )


def by_horizon(times, keys, horizon):
    """Share of all paired games that had the target by `horizon` moves (censored games never do)."""
    if not keys:
        return 0.0
    return sum(1 for key in keys if times[key] is not None and times[key] <= horizon) / len(keys)


def horizon_columns(horizons, ctrl):
    """(name, move count) pairs for the `reach<name>=` columns.

    A fixed horizon only separates the arms when it sits near the reach times the stage actually produces:
    a rung-2048 game hands out 4096 around move 900, so `reach200` would read 0/0 for every net. `auto`
    - the default - takes the control's own quartiles instead, which always splits the distribution, and
    names them `reach25` / `reach50` / `reach75`. Pass `--horizons 200,400,600` for fixed move counts.
    """
    if isinstance(horizons, list):
        return [(str(horizon), horizon) for horizon in horizons]
    times = sorted(time for time in ctrl.values() if time is not None)
    if not times:
        return []
    return [(f"{percent}", nearest_rank(times, percent / 100)) for percent in (25, 50, 75)]


def nearest_rank(sorted_values, fraction):
    """Nearest-rank quantile: exact for the handful of games a stage has (`statistics.quantiles` is not)."""
    return sorted_values[min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))]


def obf_boundary(looks, look, alpha):
    """The O'Brien-Fleming boundary a look must beat to stop a stage early (#420).

    `look` of `looks` equally sized looks: a two-sided exact test whose level at look `k` is
    `2 * (1 - Phi(z_{1-alpha/2} / sqrt(k/K)))`. The first looks are therefore very hard to fail on —
    the shape that keeps a group-sequential stop from spending the stage's error early — while the
    last look lands on `alpha` itself, so an early fail never costs the final verdict its meaning.
    """
    t = look / looks
    z = NormalDist().inv_cdf(1 - alpha / 2) / math.sqrt(t)
    return 2 * (1 - NormalDist().cdf(z))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int)
    parser.add_argument(
        "--obf",
        type=int,
        nargs=3,
        metavar=("LOOKS", "LOOK", "ALPHA_PERCENT"),
        help="print the O'Brien-Fleming boundary of one look (ALPHA_PERCENT is 5 for a 5% stage) and exit",
    )
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--saturated", type=float, default=0.95)
    parser.add_argument("--floor-gap", type=float, default=0.05)
    parser.add_argument("--label", default="stage")
    parser.add_argument("--by", choices=["hash", "index"], default="hash")
    parser.add_argument(
        "--horizons",
        default="auto",
        help="`auto` (the control's quartiles) or comma separated move counts for the reach<N> columns",
    )
    parser.add_argument("candidate", nargs="?")
    parser.add_argument("control", nargs="?")
    args = parser.parse_args()
    if args.obf:
        looks, look, alpha_percent = args.obf
        if not 1 <= look <= looks:
            parser.error(f"--obf: look {look} must be within 1..{looks}")
        print(f"{obf_boundary(looks, look, alpha_percent / 100):.6f}")
        return 0
    if args.target is None:
        parser.error("--target is required unless --obf is given")
    if not args.candidate or not args.control:
        parser.error("candidate and control traces are required")
    args.horizons = (
        "auto" if args.horizons.strip() == "auto" else [int(value) for value in args.horizons.split(",") if value]
    )

    cand = read_trace(args.candidate)
    ctrl = read_trace(args.control)
    try:
        if args.by == "index":
            shared, cand_rows, ctrl_rows = pair_by_index(cand, ctrl)
        else:
            shared, cand_rows, ctrl_rows = pair_by_hash(cand, ctrl, args.candidate, args.control)
    except TraceMismatchError as error:
        print(f"{args.label}: {error}", file=sys.stderr)
        return 2
    if not shared:
        print(f"{args.label}: no shared game indices between the two traces", file=sys.stderr)
        return 2

    warn_start_boards(args.label, args.candidate, cand_rows, shared, args.target)
    warn_start_boards(args.label, args.control, ctrl_rows, shared, args.target)
    succ_c = sum(1 for key in shared if reached(cand_rows[key], args.target))
    succ_k = sum(1 for key in shared if reached(ctrl_rows[key], args.target))
    b = sum(1 for key in shared if reached(cand_rows[key], args.target) and not reached(ctrl_rows[key], args.target))
    c = sum(1 for key in shared if not reached(cand_rows[key], args.target) and reached(ctrl_rows[key], args.target))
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
    warn_stopped("candidate", args.candidate, cand_rows, shared)
    warn_stopped("control", args.control, ctrl_rows, shared)
    warn_reach_field("candidate", args.candidate, cand_rows, shared, args.target)
    warn_reach_field("control", args.control, ctrl_rows, shared, args.target)
    print(moves_line(args.label, args.target, (cand_rows, ctrl_rows), shared, args.horizons))
    print(score_line(args.label, args.target, (cand_rows, ctrl_rows), shared))
    return 0


if __name__ == "__main__":
    sys.exit(main())
