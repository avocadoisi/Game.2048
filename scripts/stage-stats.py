#!/usr/bin/env python3
"""Exact paired statistics for the staged evaluation (#495).

Reads two `GAME2048_EVAL_TRACE=1` traces (`trace i=<i> best=<tile> score=<s> moves=<m>`) and reports
how often each net finished at or above `--target` on the same `i` boards. Because the rung pool hands
board `i` to game `i` in both runs, the comparison is paired: b = candidate reached the target and the
control did not, c = the other way round, and the pair (b, c) drives an exact McNemar test.

    python3 scripts/stage-stats.py --target 8192 cand.trace ctrl.trace

Prints one machine-readable line:

    target=8192 n=160 cand=0.9250 ctrl=0.8313 diff=+0.0938 se=0.0257 p=0.0004 verdict=pass

`verdict` is `pass`, `fail` or `flat`: `fail` needs the 95% upper bound of the difference below
-`--tolerance` (default 0.01), or - when the control is at or above `--saturated` (0.95) - a candidate
more than `--floor-gap` (0.05) under it. `flat` means the control pinned the arc at 100% and the
candidate matched it, so the stage carries no information: start deeper.
"""

import argparse
import math
import sys
from pathlib import Path


def read_trace(path):
    """Return {game index: best tile} from a `trace` line file."""
    best = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("trace "):
            continue
        fields = dict(item.split("=", 1) for item in line.split()[1:])
        best[int(fields["i"])] = int(fields["best"])
    return best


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
    parser.add_argument("candidate")
    parser.add_argument("control")
    args = parser.parse_args()

    cand = read_trace(args.candidate)
    ctrl = read_trace(args.control)
    shared = sorted(set(cand) & set(ctrl))
    if not shared:
        print(f"{args.label}: no shared game indices between the two traces", file=sys.stderr)
        return 2

    succ_c = sum(1 for i in shared if cand[i] >= args.target)
    succ_k = sum(1 for i in shared if ctrl[i] >= args.target)
    b = sum(1 for i in shared if cand[i] >= args.target and ctrl[i] < args.target)
    c = sum(1 for i in shared if cand[i] < args.target and ctrl[i] >= args.target)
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
