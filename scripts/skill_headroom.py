#!/usr/bin/env -S uv run --quiet --with numpy python3
"""Aggregate the `diag-play skill` headroom probe.

Each worker file holds, per sampled position, the policy's own pick (`#pick`) and the final score of
every legal direction finished on the same spawn tape (`pos,dir,stream,score,legal,tail_moves`). Per
direction the mean over streams is that move's expected score, so the position has a measured best
direction.

Two numbers matter:

  regret  the policy's pick against the measured best (biased low: `best` is a noisy max)
  oracle  split-half: name the best direction on half the tapes, score it on the other half, and
          compare to the policy's own direction there. Unbiased, and it is the ceiling for any
          rerank that could name the winning direction perfectly.

Usage: `scripts/skill_headroom.py [worker.csv ...]` (default: every `<tmp>/skill/w*.csv`).
"""

import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

DIRS = ["U", "L", "D", "R"]
HALF_TOURS = 2  # `pick == best` needs both halves; fewer tapes cannot be split
MIN_DIRS = 2  # a position with one legal direction has nothing to choose
MIN_SELECTED = 3  # a bucket of two positions is not a mean
SPREAD_MARKS = (1, 2, 4)  # spread / sample-se ratios worth a separate line
WORST = 8
ROW_COLUMNS = 5  # pos,dir,stream,score,legal (tail_moves rides after them)
DEFAULT_DIR = Path(tempfile.gettempdir(), "skill")


def load(paths: list[Path]) -> dict:
    picks = {}
    rows = defaultdict(dict)  # (path, pos) -> dir -> {stream: score}
    for path in paths:
        for line in path.read_text().splitlines():
            if not line:
                continue
            if line.startswith("#pick,"):
                _, pos, move, d, v, empties, mx, score = line.split(",")
                picks[path, int(pos)] = {
                    "dir": d,
                    "v": float(v),
                    "move": int(move),
                    "empties": int(empties),
                    "max": int(mx),
                    "score": int(score),
                }
            elif line.startswith("#"):
                continue
            else:
                pos, d, stream, score, legal = line.split(",")[:ROW_COLUMNS]
                if legal != "1":
                    continue
                rows[path, int(pos)].setdefault(d, {})[int(stream)] = int(score)
    out = {}
    for key, pick in picks.items():
        per = rows.get(key, {})
        legal = [d for d in DIRS if d in per]
        if len(legal) < MIN_DIRS:
            continue
        streams = sorted(set().union(*(per[d] for d in legal)))
        mat = np.array([[per[d].get(s, np.nan) for s in streams] for d in legal], float)
        out[key] = {"pick": pick, "dirs": legal, "mat": mat}
    return out


def analyse(data: dict) -> list[dict]:
    recs = []
    for (_, pos), r in data.items():
        mat, legal = r["mat"], r["dirs"]
        n = mat.shape[1]
        if n < HALF_TOURS:
            continue
        pick = r["pick"]["dir"]
        if pick not in legal:
            continue
        pi = legal.index(pick)
        mean_a = np.nanmean(mat[:, : n // 2], axis=1)
        mean_b = np.nanmean(mat[:, n // 2 :], axis=1)
        bi = int(np.nanargmax(mean_a))
        means = np.nanmean(mat, axis=1)
        recs.append(
            {
                "pos": pos,
                "ndirs": len(legal),
                "pick": pick,
                "pick_v": r["pick"]["v"],
                "empties": r["pick"]["empties"],
                "max": r["pick"]["max"],
                "move": r["pick"]["move"],
                "mean_best": float(np.nanmax(means)),
                "mean_pick": float(means[pi]),
                "spread": float(np.nanmax(means) - np.nanmin(means)),
                "oracle": float(mean_b[bi] - mean_b[pi]),
                "correct": int(legal[bi] == pick),
                "se": float(np.nanstd(mat) / np.sqrt(n)),
                "regret": float(np.nanmax(means) - means[pi]),
            }
        )
    return recs


def bucket(recs: list[dict], mask: np.ndarray, label: str) -> None:
    count = int(mask.sum())
    if count < MIN_SELECTED:
        return
    correct = np.array([r["correct"] for r in recs])[mask]
    regret = np.array([r["regret"] for r in recs])[mask]
    oracle = np.array([r["oracle"] for r in recs])[mask]
    se = oracle.std() / np.sqrt(count)
    print(
        f"  {label}: n={count:3d}  pick==best {correct.mean():.3f}  "
        f"regret {regret.mean():7.0f}  oracle {oracle.mean():7.0f} (se {se:.0f})"
    )


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv] or sorted(DEFAULT_DIR.glob("w*.csv"))
    recs = analyse(load(paths))
    if not recs:
        print("no complete positions yet")
        return 0
    spread = np.array([r["spread"] for r in recs])
    regret = np.array([r["regret"] for r in recs])
    oracle = np.array([r["oracle"] for r in recs])
    correct = np.array([r["correct"] for r in recs])
    se = np.array([r["se"] for r in recs])
    ndirs = np.mean([r["ndirs"] for r in recs])
    print(f"positions {len(recs)}  (mean {ndirs:.1f} legal dirs)")
    print(f"pick == best-dir(A)      {correct.mean():.3f}  ({correct.sum()}/{len(recs)})")
    print(f"mean spread over dirs    {spread.mean():7.0f}  (median {np.median(spread):.0f})")
    print(f"mean regret (biased max) {regret.mean():7.0f}")
    se_oracle = oracle.std() / np.sqrt(len(oracle))
    print(f"split-half oracle gain   {oracle.mean():7.0f}  (median {np.median(oracle):.0f}, se {se_oracle:.0f})")
    print(f"per-position sample se   {se.mean():7.0f}")
    # Only positions whose spread clears the tape noise are decidable at all.
    for thr in SPREAD_MARKS:
        bucket(recs, spread > thr * se, f"spread > {thr}*se")
    print("\nworst positions by oracle gain:")
    for r in sorted(recs, key=lambda r: -r["oracle"])[:WORST]:
        print(
            f"  pos {r['pos']:3d} move {r['move']:5d} e{r['empties']} max{r['max']:5d} "
            f"pick {r['pick']} spread {r['spread']:6.0f} oracle {r['oracle']:7.0f} "
            f"se {r['se']:5.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
