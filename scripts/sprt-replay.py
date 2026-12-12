#!/usr/bin/env python3
"""Offline replay of a truncated Wald SPRT on a paired score series (#441).

Reads the `pair N: A=.. B=..` lines that `zig build nn -- ... pairrow ...` prints, i.e. one
paired sample per game (same spawn tape, same net, two eval rows), and asks whether an early
*fail* rule would have stopped the screen before its fixed budget of 320 games — and whether it
would have stopped a series that the fixed rule calls a tie (self-comparison).

    scripts/sprt-replay.py /tmp/sprt-self.log /tmp/sprt-lose.log --delta1 4000 8000

The rule under test, and the only one this script implements:

  d_i = score_A(i) - score_B(i)                      (paired difference, one per game)

A is the candidate: "early fail" means A is worse than B by delta1 or more, which is the only action
the live screen would take. Adopting early, and reading a stop-time mean as an effect size, are out
of scope by the issue's own "Not doing".
  H0: mean(d) <= 0        H1: mean(d) >= delta1      (delta1 = the smallest effect worth finding)
  LLR_n = (delta1/s^2) * sum(d_1..n) - n * delta1^2 / (2 s^2),  s^2 = plug-in sample variance
  stop fail when LLR <= log(beta/(1-alpha)), stop adopt when LLR >= log((1-beta)/alpha)

Only "stop fail" is proposed for the live screen: ad option is a decision on the 320-game number,
so this script counts early adopts separately and never recommends them. `alpha` 0.025 / `beta`
0.2 are the published ones (#441). Truncation is the fixed budget: a series that reaches it
undecided is judged by its mean sign, which is what the screen does today.

The output deliberately reports the mean *at the stop* only to show it is biased (the README the
issue cites warns exactly this): the verdict columns never use it.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path

PAIR = re.compile(r"^pair (\d+): A=(\d+) \((\d+)\) B=(\d+) \((\d+)\) diff=(-?\d+)")
ALPHA = 0.025
BETA = 0.2
BUDGET = 320
# A screen that stops after three games has not sampled the tape, and the plug-in variance is still
# wildly wrong there: the published procedure also fixes an order and reads the first block before it
# may stop. 20 games is the smallest block the screen itself uses for a quick look.
MIN_GAMES = 20
# Two samples are the minimum for a variance; below that there is nothing to test yet.
MIN_VARIANCE_SAMPLES = 2


def read_series(path: str) -> list[int]:
    """Paired score differences in game order, one per `pair` line."""
    diffs: list[int] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            m = PAIR.match(line)
            if m:
                diffs.append(int(m.group(2)) - int(m.group(4)))
    return diffs


def llr(diffs: list[int], delta1: float) -> float:
    """Truncated Wald LLR of H1 (mean >= delta1) against H0 (mean <= 0), plug-in variance."""
    n = len(diffs)
    if n < MIN_VARIANCE_SAMPLES:
        return 0.0
    var = statistics.variance(diffs)
    if var <= 0:
        # A run of identical differences has variance 0 and the formula divides by it. Self-comparison
        # is exactly this case (every difference 0) and must never stop a screen, so it answers 0:
        # no evidence either way. A constant non-zero run cannot happen on real games (scores vary).
        return 0.0
    total = sum(diffs)
    return (delta1 / var) * total - n * delta1 * delta1 / (2 * var)


def replay(diffs: list[int], delta1: float, checkpoints: tuple[int, ...], min_games: int = MIN_GAMES) -> dict:
    """Where the LLR crosses first, and what the fixed-budget rule says at the end."""
    a = math.log(BETA / (1 - ALPHA))
    b = math.log((1 - BETA) / ALPHA)
    fail_at = adopt_at = None
    trace = []
    for n in range(2, min(len(diffs), BUDGET) + 1):
        value = llr(diffs[:n], delta1)
        if n in checkpoints or n == min(len(diffs), BUDGET):
            trace.append((n, value))
        if fail_at is None and adopt_at is None and n >= min_games:
            if value <= a:
                fail_at = n
            elif value >= b:
                adopt_at = n
    final = sum(diffs[:BUDGET]) / min(len(diffs), BUDGET)
    return {
        "n": min(len(diffs), BUDGET),
        "mean": final,
        "fail_at": fail_at,
        "adopt_at": adopt_at,
        "verdict": "tie" if final == 0 else ("cand worse" if final < 0 else "cand better"),
        "trace": trace,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="pairrow logs to replay")
    ap.add_argument("--delta1", nargs="+", type=float, default=[4000.0, 8000.0])
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[80, 160, 240, BUDGET])
    ap.add_argument("--min-games", type=int, default=MIN_GAMES)
    args = ap.parse_args(argv)

    checkpoints = tuple(args.checkpoints)
    for delta1 in args.delta1:
        print(f"\ndelta1 = {delta1:,.0f}   (alpha {ALPHA}, beta {BETA}, budget {BUDGET})")
        fail_bound = math.log(BETA / (1 - ALPHA))
        adopt_bound = math.log((1 - BETA) / ALPHA)
        print(f"  bounds: stop fail <= {fail_bound:+.2f}, stop adopt >= {adopt_bound:+.2f}")
        print(
            f"{'series':<28} {'n':>4} {'A-B mean':>10} {'fixed':>12} "
            f"{'early fail':>11} {'games saved':>12} {'mean@stop':>10}"
        )
        for path in args.logs:
            diffs = read_series(path)
            if len(diffs) < MIN_VARIANCE_SAMPLES:
                print(f"{path:<28} {'no pair lines':>4}")
                continue
            r = replay(diffs, delta1, checkpoints, args.min_games)
            stop_mean = sum(diffs[: r["fail_at"]]) / r["fail_at"] if r["fail_at"] else float("nan")
            saved = f"{r['n'] - r['fail_at']}" if r["fail_at"] else "-"
            fail = f"n={r['fail_at']}" if r["fail_at"] else "no"
            name = path.rsplit("/", 1)[-1][:28]
            print(
                f"{name:<28} {r['n']:>4} {r['mean']:>10,.0f} {r['verdict']:>12} "
                f"{fail:>11} {saved:>12} {stop_mean:>10,.0f}"
            )
            print("   LLR: " + "  ".join(f"{n}:{v:+.2f}" for n, v in r["trace"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
