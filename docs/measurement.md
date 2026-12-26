# Measurement notes

How the solver's strength is measured, what each number costs, and what it can and cannot decide.

## The noise law

| block | games | sampling error | what it can decide |
| --- | ---: | ---: | --- |
| one seed, one tape | 80 | ±5k | nothing below 10k |
| one seed, one tape | 320 | ±1.5-2.1k | a recipe step above ~5k |
| three seeds, two tapes | 1,920 | ±0.9k | ~2k (`score_320g`) |

Train-seed spread is ~4k on the same recipe, so a single-seed arm at any tape length is a lottery; the
screen averages seeds 2 3 4 by default (`CANDIDATE_SEEDS`). The shipped net sits at 137.1k on a 320-game
2-ply tape, the kept mix recipe at 150,297, the strongest policy (`nn3e`) at 167.5k over 80 games.

## Mid-game starts (#496, #497)

An eval game that starts at rung 2048 is 0.68x the cost and reproduces the full game's reach exactly,
so the screen scores every arm from a rung-2048 start (`EVAL_RUNG=2048`, pool `/tmp/game2048-risk-v2.dmp`).
The reported number is the *tail* score: the mean score accumulated after the served policy first builds
2048 with 7-8 empty cells is 20,199 (`diag_play` traces; measured remainder 126,467 against the tail's
127,240.8, 0.6% apart), so `full = 20,199 + tail` and `METRIC tail_score_320` counts up from zero.
Two traps: `GAME2048_EVAL_RUNG=0` is an error (leave the env unset for a full game), and `nn`'s arg 12 is
an eval-row filter, not a training knob.

## Start census (#414): what the 70/30 recipe actually starts from

`GAME2048_START_STATS=1` counts every realized training start into a `(band, max tile, empty cells)`
histogram and prints it after the run. The bands are the recipe's own classes — `risk` (deep pool,
2048/4096/8192+ and 1..6 empty cells), `mid` (1024..2048, 7..8), `shallow` (512..1024, 9..13) and
`opening` — and the tile slot is log2 of the start board's max tile.

| line | meaning |
| --- | --- |
| `METRIC start_band_<band>=n` | starts of that class |
| `METRIC start_share_<band>=f` | its share of every start, 0..1 |
| `METRIC start_configured_risk/shallow=f` | the shares the options asked for |
| `METRIC start_risk_draws/redraws/fallbacks=n` | deep draws, extra draws they needed, draws that gave up |
| `METRIC start_<band>_<tile>_<empties>=n` | one cell of the histogram |

The point is `risk` and the deep pool's tile mix: a start share of 70% is only 70% of *games*, and the
pool is thin at 8192, so `GAME2048_RISK_MIN_TILE` can redraw up to `risk_min_tries` times and then fall
back to any deep board. The counters separate "the draw needed a second look" from "the pool had nothing
at that tile", which a bare share cannot. The census draws nothing from any rng, so a seed's start stream
is identical with the knob on or off; `.auto/measure.sh` sets it for the candidate arm only, which keeps
the control cache keys of earlier screens usable, and `.auto/checks.sh` fails when the realized
risk/mid-depth shares are more than 2pp from `start_configured_*` (5000 games: ~3σ of the 70/30 binomial).

## Pool caps as samples, not prefixes (#413)

A pool cap that keeps the *first* boards keeps the first few games of a run, and the opening games come
from the weakest policy of that run: the recorded mid-depth pool offered 245,354 boards, kept 4,096
(1.7%) and every one of them came from the first games. `GAME2048_POOL_RESERVOIR=1` changes the rule past
the cap: the `index`-th board replaces a slot with probability `cap / (index + 1)`, and the accept decision
and the slot both come from `hash(board, salt)` (`GAME2048_POOL_SALT`, default the run's `train_seed`).
Consequences worth knowing before reading a number:

| fact | why it matters |
| --- | --- |
| the same board always maps to the same slot | two identical boards cannot both occupy the pool, and a recording replays to the same pool (test: `the mid pool keeps the first boards at the cap and samples the run with the reservoir (#413)`) |
| the first `cap` boards keep their order | a run that never fills its cap is bit-identical with the knob on or off, and a pool that was recorded before this change stays exactly as it is |
| the knob is off by default | every seed that reads `/tmp/game2048-risk-v2.dmp` or the shallow pool keeps the entries it had, so the knob cannot silently re-baseline an experiment |
| the risk pool keeps per-bucket slot maps | a bucket's boards are scattered through `entries` (three buckets share one array), so the replacement needs `risk_entry[bucket][k]`; `parse` rebuilds it, and the provenance trailer re-buckets the entries, so both stay consistent |

`printPoolStats` prints one block per capped pool after the dump is written (`METRIC pool_<pool>_seen`,
`_kept`, `_replaced`, `_freeze_share`). `freeze_share` is the stream position of the last board that changed
the pool over the boards offered: 0.041 on a first-come pool (it froze where the cap filled), 1.000 on a
reservoir pool. A 600-game `riskdump` recording measured 428,643 / 594,473 / 154,533 offers for the three
risk buckets with 64,787 / 72,183 / 42,646 replacements — matching `cap * ln(n / cap)` = 65k, so the
sampling rate is what the formula says, not a hash artifact.

## Rung score with the banked score (#409)

A rung game starts from a board the policy already built, so its `score=` is the *tail* only: the score the
board had banked when it was recorded is not in it. That is why the score axis used to fall back to a
320-game full run. Three pieces now put the banked score back:

| piece | what it does |
| --- | --- |
| `<pool>.banked` sidecar | `Dump.offer` / `offerRisk` / `offerShallow` take the score at record time and `save` writes it beside the dump (magic `2048-BNK`). The entry stays 16 bytes, and a pool recorded before this change loads with every score 0. |
| `start_score` option | the rung eval copies the start board's banked score into `Options.start_score` and `PlayResult.banked`. The game still counts its own moves from zero, so training and `tail_score_320` are untouched. |
| trace `banked=` / `total=` | `total = banked + score` is the whole game's score; `scripts/stage-stats.py` prints a paired `score-to-target=` line (mean and median difference, win/loss counts, exact sign test) beside the reach verdict and the moves line. |

Read `total=` with the pool's provenance: a pool without the sidecar reports `banked=0`, and then
`total=` is the tail again — the number is only a whole-game score when the pool was recorded with scores.
`GAME2048_EVAL_RUNG` needs a pool anyway, so a rung comparison is paired on the same boards by
construction; the score line uses exactly the rows the reach verdict uses.

## Staged gates (#495): `scripts/stage-eval.sh`

`2048:40` -> `4096:160` -> `8192:160` -> optional `full:320`, each an exact McNemar test between two
independent nets on the same boards, with verdicts `pass` / `fail` / `flat` (`--tolerance 0.01`,
`--saturated 0.95`, `--floor-gap 0.05`). Cost 80 s against 437 s for the full sweep.

### The same stage in moves (#410)

A reach is a yes/no over 160 boards, so the grid is 2.4pp wide. The trace also records how *long* the
target took, and `stage-stats.py` prints that as a second line:

```
4096->8192  moves-to-target=8192 pairs=160 both=140 cand_median=2980 ctrl_median=3290 median_diff=-310
            faster=96 slower=44 ties=0 p=0.0000 censored=20/20 reach25=0.9000/0.8500 ...
```

`r<target>=` on the trace line is the moves the game had played when the target first stood on the board
(`0` = it was already there at move 0, which `sb=` filters out of the reach counting; a target the game
never reached also keeps `0`, so read that slot next to `best=`). A game that never reached is
**censored**, not dropped and not counted as a long game: `both=` is how many games both arms reached
on, and `cand_median` / `ctrl_median` / `median_diff` / `faster` / `slower` / `p` (exact two-sided sign
test) are over those games only. `reach<N>=cand/ctrl` is the share of *all* `n` games that had the target
by N moves - the survival view the censored games cannot distort.

Those columns are the **control's own quartiles** (`--horizons auto`, the default) rather than fixed move
counts, because a fixed N only separates the arms when it sits near the reach times the stage produces: a
rung-2048 game builds 4096 around move 912 (32 games, shipped net), so `--horizons 200,400,600` would
print `0.0000/0.0000` in all three columns for every net. `--horizons 200,400,600` is still there for a
fixed grid.

This line never decides anything: the verdict above it is still the binary one. The point is the case the
binary test cannot see - both arms reach on every board (`verdict=flat`) while the candidate gets there
hundreds of moves sooner, which is the fixture in `scripts/stage-stats.test.mjs` (a `flat` verdict beside
`faster=8 slower=0 median_diff=-75`). A trace recorded before `r<target>=` existed still works: the moves
columns fall back to the whole game's length and say so on stderr.

### Games end at the target (#418)

A stage asks one question — did the rung's next tile arrive — and answers it on the move it arrives. The
rest of that game (rung 4096 -> 8192: on average 2,400 more moves) cannot change the verdict, so
`scripts/stage-eval.sh` now sets `GAME2048_STOP_AT_TILE=<target>` and the play loop ends the game on the
first board that holds the target or more. `Options.stop_at_tile` is the library side of that; nothing but
the eval rows in `nn_main` reads it, so training, the paired runs (`pairw` / `pairrow`) and full-game
measurements still play every game to game over.

The trace marks those games with `stop=1` (`stop=0` = a complete game). A stopped game's `score=` and
`moves=` are the values **at the target**, so anything that averages a score over a trace has to skip
them; `stage-stats.py` says so on stderr (`36 of 40 game(s) ... ended at the target`). The fields a stage
reads are unaffected: `best=` is still ≥ the target, and `r<target>=` is the same move it always was, since
the loop breaks at the top *before* the move that would follow the reach. A game that never reaches the
target plays to game over, so a censored game keeps its whole length and the `reach<N>=` horizons stay
comparable. `sb=` keeps filtering a start board that already held the target: with the stop on, such a
game ends at move 0 with `stop=1`.

Same pool, seeds and weights, rung 4096 -> 8192, 160 games per arm, `SEED=29960`, `RANGES=8`
(`STOP=0` vs the default `STOP=1` on `scripts/stage-eval.sh`):

| | reach | better/worse | median moves to 8192 | wall | total moves | leaves |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `STOP=0` (full games) | 0.8875 / 0.9000 | 14 / 16, p=0.8555 | 1705 / 1708.5 | 113 s | 645,838 | 482,495,479 |
| `STOP=1` (default) | 0.8875 / 0.9000 | 14 / 16, p=0.8555 | 1705 / 1708.5 | 48 s | 269,668 | 210,705,585 |

The verdict, the discordant pairs, the p-value and both moves endpoints are identical; wall drops 2.3×
and leaves 2.3×. The 40-game short check (`STAGES=4096:40`) gave the same picture: 26 s -> 12 s with
`cand=0.9000 ctrl=0.8750 better=5 worse=4` in both. The saving is bounded by how far past the target the
games play; at rung 2048 -> 4096, where every game reaches, it is 2.2× and at rung 8192 -> 16384, where
almost none do, it is small.

### Which split `parallel.map` uses (#424)

`parallel.map` hands games out either as a fixed contiguous chunk per worker (`.static`) or one index at
a time from an atomic counter (`.dynamic`). `GAME2048_MAP_MODE=dynamic` switches it for one process, so
one command line can time both splits on the same corpus:

```
GAME2048_MAP_MODE=dynamic GAME2048_THREADS=8 zig build nn -- 0 160 1000 0 1 nn 30 ai/solver/nn_weights.bin 1 - 
```

`.static` stays the default until a measurement shows the hand-out wins; the knob exists so that
measurement can happen without editing code.

**Measured (2026-12-09): no gain, so `.static` stays.** rung 4096, `riskmix` row table, 80 games
(`0 40 1000 0 2 riskmix 30 <shipped> 1 - /tmp/pool-409.dmp 40 2`), `GAME2048_THREADS=8`, three runs per
split on the same net and pool:

| split | wall (s) | user (s) | score | moves | leaves |
|---|---|---|---|---|---|
| static | 29.7 / 31.5 / 31.7 | 210.3 / 225.0 / 225.5 | 96007.8 | 3989.6 | 125,078,894 |
| dynamic | 30.8 / 31.0 / 30.9 | 223.4 / 228.4 / 228.8 | 96007.8 | 3989.6 | 125,078,894 |

Wall is a wash (30.9 s mean both ways) while user time rises 1–3 % — the atomic hand-out costs more than
the tail it removes, because the arc's loaded workers stay loaded to the end anyway. The content columns
are identical to the last digit, which is the invariance the issue asked to protect. A corpus that would
flip this needs a few very long games among short ones (e.g. 16384 starts beside opening starts); the
rung-4096 pool here has one game reaching 16384 out of 80, which is not enough to do it. Both splits write `out[i]` for the same `i` and seed every
game from its index, so the content is the same — on a 2-game rung-2048 run the trace lines, the scores
and all nine eval rows were byte-identical between the modes and only `elapsed=` moved. Record `wall` and
`CPU time` (`/usr/bin/time -l`), and the §noise law applies to any wall difference you claim.

## Row 9 as the screen's eval row (#442)

The screen evaluates on row 2 (`nn 2-ply (deep)`, two tapes per arm). Row 9 is the same tree with the
5 % mass cutoff, and #373 measured it at −26 % leaves/move on 60 paired games. The question here was
whether the screen could take that and finish sooner.

**320 games, rung 2048, spawn seed 29000, `GAME2048_EVAL_POOL=/tmp/game2048-risk-v9.dmp`:**

| row | wall | `avg_score` | `avg_moves` | `leaves/move` | `ms/move` | `reach8192` |
|---|---|---|---|---|---|---|
| 2 `nn 2-ply (deep)` | 237.9 s | 122714.1 | 4918.7 | 798.5 | 0.15 | 288/320 |
| 9 `nn 2-ply + mass cutoff (#182)` | 242.9 s | 124029.6 | 4971.5 | 589.2 | 0.15 | 287/320 |

The leaves drop (798.5 → 589.2, −26 %) but the wall does not: 237.9 s against 242.9 s. An 80-game pair
of the same two rows ran the other way (107.7 s against 78.4 s, −27 %), which is what makes this a
"not reproducible" rather than a "slower": the per-move cost is dominated by something the cutoff does
not touch, and a 320-game screen is not long enough to average that away. **The screen stays on row 2.**

The issue's cross-net half — does row 9 keep a known gap between two nets — could not be run: the two
nets it names (`/tmp/kept-150k.bin` and `ai/solver/nn_weights.bin`) are byte-identical on this machine
(`fc7655f5…`), so the +12.8k gap it quotes no longer exists to preserve, and the other nets on disk are
transitive-layer nets that row 2 and row 9 refuse (`nn transitive failure`).

## The speed harness measures the campaign's config (#434)

The gate's speed job and the campaign disagreed by 43 %: `.auto/speed.sh` reported 0.577 ms/move while
the campaign recorded 0.404. Nothing had regressed; the two were building and running differently.

`nn_main.zig` turns the root pool off whenever `games > 1`, so every campaign eval is serial, while
`speed.sh` ran `GAMES=1` with the pool on — and its metric is *user CPU seconds*, which with four
threads is the sum of all four divided by one game's moves. Fixing the move count alone is not enough
(the pool's work is real CPU); pinning `GAME2048_ROOT_THREADS=1` is what makes the number comparable.

Same net, seed 9200, `resume 30 … 0,2`, one 2-ply game (6742 moves), best of 3:

| weights | `-Dnn-simd` | root pool | ms/move |
| --- | --- | --- | ---: |
| f32 (default) | off | off (**campaign**) | 0.393 |
| f32 | on | off | 0.390 |
| f32 | off | on (`GAMES=1`, old harness) | 0.570 |
| f32 | on | on | 0.565 |
| f64 | off | off | 0.762 |
| f64 | on | off | 0.742 |
| f64 | off | on | 1.175 |
| f64 | on | on | 1.182 |

- The 0.404 → 0.577 gap is the pool, in full: 0.570 against 0.393, +45 %. With the pin,
  `GAMES=1 REPS=2 bash .auto/speed.sh` reports 0.398 on this machine.
- `-Dnn-simd` is −1 % (noise) on this build; the flag stays in the forward-pass microbenchmark where it
  is the thing being measured.
- f64 weights cost +90 % (0.742 against 0.393) on identical work, which is #348's subject, not a
  regression.

So `speed.sh` now builds `-Dnn-f32=true` explicitly and runs with `GAME2048_ROOT_THREADS=1`
(`ROOT_THREADS` to override); `.auto/suite.sh` already pinned the pool and `measure.sh`'s multi-game
runs get the same setting from `nn_main.zig`. The `SPEED_MS_PER_MOVE` threshold stays at 1.50: it is a
wide watch on a shared runner, not a calibration of this laptop.

## A batch and the root pool (#432)

`nn.deepMove` can split one root over three pool workers plus the caller. A batch of runs already puts
one search on every core, so the question was whether the pool helps or hurts inside a batch, and
whether it corrupts anything. `bench.runPlan` now decides it in one place
(`bench.batch_root_pool`, read from `GAME2048_BATCH_ROOT_POOL`, unset = on), and the pool keeps its
one-search-at-a-time invariant: the search that claims it runs four branches in parallel, every other
search runs its own serial loop. `ranking`, `evalab` and `solve` read the switch at startup.

**Triage (`zig build ranking -- 8 5 1000 nn2`, seed 1000, 40 games, 10-core box).**

| pool in batch | wall | user | `avg_score` | min / max | `avg_moves` | `best_tile` | `reach_8192` |
|---|---|---|---|---|---|---|---|
| on (default) | 7 m 19 s | 53 m 53 s | 151779.4 | 71764 / 266120 | 6304.3 | 16384 | 37/40 |
| off (`=0`) | 8 m 54 s | 52 m 12 s | 151779.4 | 71764 / 266120 | 6304.3 | 16384 | 37/40 |

Every score-side number is identical, which is the invariance the claim in `claimRootPool` promises, and
the pool is 18 % faster here: the box has cores the serial fallback leaves idle. The earlier note that
"8 threads x root pool" made nn runs pathologically slow does not reproduce on this machine — the cost it
described is what the claim turned into a serial fallback, not a race. A box with no spare cores is what
`GAME2048_BATCH_ROOT_POOL=0` is for; the comment on `batch_root_pool` records both numbers.

## The control arm is cached (#440)

A screen trains and evaluates the control arm even when only the candidate changed, and the control is
deterministic for a fixed recipe, code and pool. `.auto/measure.sh` therefore keys the control's weights
and both tape logs by content — the build inputs behind `zig build nn`, the ambient env, the SHA-256 of
`arm_start` / the deep pool / the shallow pool, and every word of the train and eval argv and env — and
reuses the entry:

```
control cache: miss <key> (train_argv differs)
control cache: hit <key> (training and evaluation skipped)
```

`CACHE=0` runs the control fresh and stores nothing; the miss line names the element that changed, so a
stale hit is impossible by construction (an entry whose artifacts no longer hash to what it recorded is a
miss and is never restored). `bash .auto/control-cache.sh selftest` exercises the store on synthetic
files and trains nothing.

**Short check (40 games, `ARM=control EVAL_RANGES=1`, pools v9/v7).** Fresh 61 s and a second fresh 61 s
gave the same `control_score=131226.9`; the first cached run stored it (miss, 61 s) and the next two runs
hit and printed the same score in 32 s; changing the deep pool turned the same key into
`miss … (train_argv differs)` and changing nothing else left it a hit.

**Three consecutive real screens (5,000 games, 320-game holdout, pools v9/v7).**

| screen | control | wall | control_score | control arc |
|---|---|---|---|---|
| 1 | miss | 12 m 20 s | 124398.0 | 64 s |
| 2 | hit | 9 m 01 s | 124398.0 | 33 s |
| 3 | hit | 9 m 02 s | 124398.0 | 33 s |

Every number the screen reports is identical across the three; the wall drops 739 s → 541 s, **27 %**, and
that is the control's share of the run (57 s train + 302 s eval). Later screens in a campaign keep paying
that, so a campaign of N screens with one fresh control saves `(N-1) · 198 s`.

## Chained rungs (#454): `scripts/rung-chain.sh`

`P(4096) = 0.997 · c(2048->4096)`, `P(8192) = P(4096) · c(4096->8192)`, `P(16384) = P(8192) · c(8192->16384)`,
`score = 20,199 + rung-2048 avg`. At 80 games per rung it reproduced a full-game row within 1% on all
three probabilities (ratios 1.00 / 1.01 / 0.94, score 0.973) for 85 s against 61 s.

Measured on the shipped net at 80 games per rung (seed 29000, `FULL=1`, 2026-12-07):

| rung | score | moves | s | reach4096 | reach8192 | reach16384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 129,623.0 | 5,266.2 | 37.0 | 80/80 | 71/80 | 1/80 |
| 4096 | 106,194.6 | 4,348.4 | 35.6 | 80/80 | 75/80 | 0/80 |
| 8192 | 61,157.0 | 2,775.5 | 23.1 | 80/80 | 80/80 | 1/80 |

with `c(2048->4096) = 1.0000`, `c(4096->8192) = 0.9375`, `c(8192->16384) = 0.0125`, so
`P(8192) = 93.5%` predicted against 92.5% measured and `P(16384) = 1.2%` against 1.2% (ratios 1.01 /
0.94); `c(2048->4096)` saturates at 80 games, so the informative coefficients are the two above it.

## 2026-12-07: 同じ秒数をどう配分するか（#455）— 均等配分はフルに負ける、深い弧に寄せると 3.4 倍

#454 の連鎖は「各 rung に同じ局数」で較正していた。同じ局数なら連鎖の総コストはフルを上回るので、
予算を**配分**できるときにだけ意味がある。`scripts/rung-budget.sh <weights> [pool]` は同じ秒予算を
3 通りに配分して、`P(8192)` / `P(16384)` の標準誤差を比べる。

同梱 net、`BUDGET=120`、pilot 8 局、seed 29000、2-ply:

| plan | 配分 | 局数 | P(8192) | se | P(16384) | se | 秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 全部フル対局 | 160 | 92.5% | 2.08pp | 1.25% | 0.88pp | 124.9 |
| equal | 3 rung 均等 | 88 ずつ | 92.9% | 2.68pp | 1.06% | 1.05pp | 121.0 |
| target | 2048:16 / 4096:16 / 8192:329 | 336 | 87.2% | 8.24pp | 0.26% | 0.26pp | 108.1 |

解像度（同じ予算のフルに対する比、高いほど良い）: `equal` 0.78 / 0.84、`target` 0.25 / **3.38**。

- **均等配分はフルに負ける**。同じ局数を 3 分割するとどの段も標本不足。
- **深い弧に寄せると 3.4 倍**。rung 8192 は 0.31 s/局なので同じ 120 s で 329 局。
  ただし `P(8192)` は 0.25 倍: 2048 の段が 16 局だと係数 `c(4096->8192)` の誤差が 8pp になり、
  掛け算で深い弧に伝わる。
- 効き方は **sqrt**。コスト比 3.0 倍は解像度 1.7 倍。3.4 倍になったのは `P(16384)` の誤差が
  rung 8192 のヒット数で決まるため、そこに予算を寄せたから。

## 2026-12-07: target 配分を標準に組み込む（#457）

浅い段の局数（`MIN_RUNG_GAMES`）を振って最適点を探した。`BUDGET=120`、同梱 net:

| MIN_RUNG_GAMES | rung 8192 局数 | P(8192) | se | P(16384) | se |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 329 | 87.2% | 8.24pp | 0.26% | 0.26pp |
| **40** | 250 | 89.7% | **4.73pp** | 0.35% | **0.35pp** |
| 80 | 80 | 93.5% | 2.70pp | 1.17% | 1.16pp |
| (full game) | 160 | 92.5% | 2.08pp | 1.25% | 0.88pp |

16 局だと `c(4096->8192)` が 14/16 = 87.5% と振れ、深い弧が 0.26% と **5 倍低く出る**（分散でなく
バイアス）。80 局まで増やすと深い rung の局数が減って `P(16384)` の誤差が戻る。**40 局**が
120 s 予算での折り返しで、`P(16384)` の解像度はフルより 2.5 倍良い。

既知の A/B を再現するか（`MIN_RUNG_GAMES=40`、`BUDGET=120`）:

| net | rung 8192 局数 | P(8192) | P(16384) |
| --- | ---: | ---: | ---: |
| 同梱 net（2 回） | 289 / 208 | 0.8973 / 0.8973 | 0.30% / 0.43% |
| `/tmp/shipped-prev.bin`（旧 net） | 302 | **0.8020** | **0.00%** |

同じ net は同じ値（浅い段は同じ 40 局なので決定的）、旧 net は 8192 の弧で 9.5pp 低く、
16384 は 300 局で 0 回。**順序は正しく出る**が、`P(8192)` の差は 1.6σ（se 6.2pp）なので、
8192 の弧の比較には向かない — そこは rung 4096 を多く打つ（`stage-eval.sh` の `4096:160`）のが best。

### 採用形

`.auto/measure.sh` は毎アームで target 配分を 1 本走らせ、`METRIC arc8192_<arm>` /
`METRIC arc16384_<arm>` を出す（`ARC_TARGET=0` で無効、`ARC_RUNG4_GAMES=80` /
`ARC_DEEP_GAMES=160` / `ARC_PILOT=4` が既定、1 アーム ~135 s）。読み方:

- **`arc8192_<arm>`** = `0.997 · c(2048->4096) · c(4096->8192)`。se 3pp 程度。両アームを並べる。
- **`arc16384_<arm>`** = `arc8192 · c(8192->16384)`。率が 0.3% 程度なので、既定の 160 局では
  ヒットが 0〜1 回になりがち。**16384 の弧が本題のときだけ** `ARC_DEEP_GAMES=400`（~125 s）に上げる。
- スコアは出せない（rung の対局は 0 点から始まる）ので、主指標は `tail_score_320` のまま。
  target 配分は**弧の指標**として併記する。

## 2026-12-07: CI のテスト段は何分かかるか（#448）

`scripts/gate.sh all` は 6 段（format / lint / **test** / **test-slow** / wasm / node tests）。実測は 2 通り:

| 段 | キャッシュあり | キャッシュ無し（`--cache-dir /tmp/…`） | 内容 |
| --- | ---: | ---: | --- |
| `zig build test`（fast tier） | ~1 s | **9m28s** | 19 ターゲット / 478 本。コンパイルが約 2 分 × 19 本（並列）で支配的、run は合計 ~35 s |
| `zig build test-slow` | 0.15 s | **2m51s** | 57 本。compile 1m + run 49s（最大の 1 本が 8s 級ではない） |
| `zig build wasm -Doptimize=ReleaseFast` | — | **2m00s** | 2,427,952 B |
| `node --test scripts/*.test.mjs` | 0.4 s | 0.4 s | 21 本 |
| `scripts/gate.sh all` 全体 | **9m29s** | 約 15 分 | 上記の和 |

- `docs/solver-history.md:1695` の「`zig build test` は約 50 分」は**古い**。Debug で 2 分 × 19 本の
  コンパイルが並列に走るので、1 周は 10 分前後。CI の `timeout-minutes: 90` に対して余裕は 75 分以上。
- `zig build test` を `-Dslow-tests=false` にしても早くならない（slow は別 root に移った）。pre-push が
  軽いのは fast tier の **run** を省くのではなく、slow root を丸ごと走らせないから。
- 58 → 57 本: `node table is cleared at the start of every top-level search (#263)` は `nn.zig:6347` に
  同じ本文があり、そちらは private に触れるので slow root からは削除した（#458）。

## Web Worker 探索を既定にする（#435）

#319 は worker offload を opt-in のまま close したが、根拠の p50 15.8 → 11.6 ms は wasm キャンペーン前
（431.6 ms/手）の数字で、33.5 ms/手・`nn3e` の今は測り直されていなかった。同じ 1 局を
worker あり / なしで通し、**探索のレイテンシ**と **UI の応答性**を分けて測った。

手順（再現は手作業、Chromium）:

1. `zig build wasm -Doptimize=ReleaseFast` して `zig-out/web` を `python3 -m http.server` で配る。
2. 固定 seed で 1 局打つ: `crypto.getRandomValues` を `[12345, 67890]` に差し替えてから New game →
   Solver: auto。`PerformanceObserver({ type: "longtask" })` を先に張り、終局（`Game over`）までの
   long task の本数と p50 / p95 / max を取る。
3. `?workers=1`（worker あり）と素の URL（`?workers=0`、なし）で同じ操作を繰り返す。

| | worker なし | worker あり |
| --- | ---: | ---: |
| 最終スコア / 最大タイル（seed 12345, 67890） | 153,332 / 8192 | 153,332 / 8192（一致） |
| main thread の long task（> 50 ms） | 590 本、合計 51.6 s | **0 本** |
| long task p50 / p95 / max | 77 / 161 / 323 ms | — |
| 終局までの実時間 | 266.2 s | **187.6 s** |

読み:

- **探索のレイテンシは変わらない**（同じ wasm を worker で走らせるだけ）が、**UI の応答性は 0 本 vs
  590 本**で、違いは尾部そのもの。33.5 ms/手の平均でも終盤は 1 手 161 ms を超え、シリアル経路は
  その間フレームを落とす。
- 実時間は worker ありの方が 30% 短い。シリアル経路は 1 手ごとに main thread を 8 ms 予算の
  `autoLoop` の中で塞ぐので、rAF の待ちが入る。
- スコアが完全一致するので、worker 化は探索の決定を変えない（spawn も同じ）。

判定: **採用（既定で有効、`?workers=0` で無効）**。`RootWorkerPool` の構築に失敗した場合は従来どおり
単一スレッドへ落ちる。

残る未検証はモバイル実機（#319 の残作業）と、`nn2` / `nn3` / `nn3e` 以外の方針がシリアルのままである点。

## f32 一層目の2セル LUT（#422）

探索の f32 leaf は 16 セルの one-hot 入力に対応する `w1` の行を 16 本足す。隣接 2 セルの入力は
16² = 256 通りしかないので、8 ペア分の和を前計算すると leaf は 8 行の lookup になる。演算と load は
半減するが表は 1 MiB（`8 * 256 * 128 * 4 B`）で、`w1` の 256 KiB に対して 4 倍。cache 負けの可能性を
含めて `zig build bench-forward -Doptimize=ReleaseFast` で測った（macOS, ReleaseFast, 1e6 反復）。

| 何 | ns/leaf | 備考 |
| --- | ---: | --- |
| `leafl32`（現行、固定盤面） | 266.7 / 267.1 | 2 回の計測 |
| `leafl32_pairlut`（固定盤面） | 218.0 / 217.9 | **1.22x** |
| `leafl32_rand`（毎回違う盤面） | 300.4 / 301.9 | 実際の探索に近い方 |
| `leafl32_pairlut_rand` | 274.0 / 273.9 | **1.10x** |
| 表の構築 | 0.17 / 0.20 ms | 1,048,576 B |

「毎回違う盤面」で 1.10x しか出ないのは、表が 1 MiB あるため `w1` のように L1 に残らないから。
それでも全探索では差が開く — 同じ seed の 1 局（`search_deep`）:

| 経路 | ns/move | 周回 | score | tile | leaves/move |
| --- | ---: | ---: | ---: | ---: | ---: |
| 現行 | 167,275 | 6,742 手 | 161,140 | 8192 | 1,047.7 |
| pair LUT | 146,651 | 6,742 手 | 161,140 | 8192 | 1,047.7 |

**1.14x 速く、手・score・tile・leaves が完全に一致**（値は f32 の再結合差だけで、5610 盤面での最大差は
1.335e-5。`nn.test` が固定している）。leaf の和は 16 行 → 8 ペア行なので、着手が変わる余地は値の
1e-5 差だけ。

判定: **native は採用に値する**（1 局を同じ手で 14% 速く）。ただし表は 1 MiB の静的確保が要るので、
wasm で既定にするかは static memory 予算と smoke test を通す別の判断とする。この時点の実装は
bench 専用で、探索に繋ぐのは `nn.setPairLutTable`（null が既定）だけ。

再現: `zig build bench-forward -Doptimize=ReleaseFast`。

## 早期失敗（truncated Wald SPRT）の offline replay（#441）

`.auto/measure.sh` の 320 局は 1 tape の stderr が 1.4〜2.1k で、履歴の大半の候補は明確な負け。
そこで「負けを途中で打ち切る」規則を、既存の paired 系列（`pairrow` の `pair N: A=.. B=..`）で
offline に検証した（`scripts/sprt-replay.py`、テストは `scripts/sprt-replay.test.mjs`）:

- 差 `d_i = score_A(i) − score_B(i)`（A = 候補、同じ game 番号 = 同じ spawn tape）
- 帰無 `mean(d) ≤ 0` / 対立 `mean(d) ≥ δ1`、plug-in 分散、`α = 0.025`、`β = 0.2`
- 境界は `LLR ≤ ln(β/(1−α)) = −1.58` で打ち切り（早期採用はしない）、最初の 20 局では判定しない

| 系列（すべて seed 29000） | 局数 | A−B 平均 | 固定 320 の判定 | δ1=4,000 の停止 | δ1=8,000 の停止 |
| --- | ---: | ---: | --- | --- | --- |
| 自己比較（2-ply vs 2-ply） | 320 | 0 | tie | 停止せず | 停止せず |
| greedy vs 2-ply（明確な負け） | 320 | −83,314 | cand worse | **n=20**（300 局節約） | **n=20** |
| 2-ply vs 2-ply+質量カット | 320 | +1,112 | tie（誤差内） | 停止せず | **n=54 で誤停止** |
| `phase_h4` vs `phase_h4_mass`（#433） | 40 | +16,216 | cand better | 停止せず | 停止せず |

LLR の推移（δ1=4,000）: 自己比較は全区画 0.00、明確な負けは 80 局 −18.95 / 160 −31.28 / 240 −44.75 /
320 −60.88、引き分けは 80 −0.89 / 160 −0.52 / 240 −0.29 / 320 −0.64 で境界 −1.58 に届かない。

読み方:
- **δ1 は 4,000 でなければならない。** 8,000 にすると「8k 以上悪い」対「0」の境界になり、+1.1k の
  引き分けが 54 局で負けと判定される。測った雑音床（±4k）より大きい δ1 は誤停止を作る。
- 明確な負けは 20 局（下限）で止まる。2-ply の screen なら 300 局 × 約 2.5 s ≈ 12 分、`phase_h4`
  の screen なら 300 局 × 約 42 s ≈ **3.5 時間**の節約。
- 停止時の平均（−101,230 対 真値 −83,314）は偏る。効果量として読んではいけない（判定は固定 320 の
  数字のまま）。
- 引き分け・自己比較では 320 局まで走る。**早く止まるのは「明確な負け」だけ**で、判定の大半は
  従来どおり 320 局を払う。

live に載せるなら `GAME2048_EVAL_TRACE=1` の trace を評価中に読み、20 局以降で LLR を計算して
`kill` する形になる。この replay はその規則の判定部分（誤停止 0/2、引き分けで停止なし）を与える。

## 評価プールは学習プールと分ける（#408）

`scripts/stage-eval.sh` と `.auto/measure.sh` の rung 評価は、開始盤面を pool の bucket から取る。
学習側の deep pool は「この run が自己対戦で踏んだ盤面」そのものなので、評価に同じファイルを渡すと
320 局の出発点が全部「学習で何度も引いた盤面」になる（`measure.sh` の `EVAL_POOL` は `$dump` に
フォールバックしていた）。既定を分離した:

- `scripts/eval-pool.sh` が評価専用 pool を別 seed の 1 パスで録り、内容キーでキャッシュする
  （`riskdump2`、既定 30 局・seed 991100、初回 2.5 分、以後は再利用）。`--print-key` でキーだけ出る。
- `measure.sh` は `EVAL_POOL` 未指定ならこの pool を使い、`EVAL_POOL=$dump` を渡すと
  `ALLOW_SEEN_POOL=1` なしでは止まる。`stage-eval.sh` も `TRAIN_DUMP` と同じファイルを pool に
  指定すると止まる。

### 生成元の違いは 320 局の検出限界以下

同じ net（同梱）・同じ tape（seed 29000..29319）・rung 2048・320 局で、pool の生成元だけを変えた:

| pool | 生成元 | avg tail score | reach8192 | reach16384 | moves | s |
|---|---|---|---|---|---|---|
| riskdump2 seed 9200（自分の 2-ply 軌道） | 2-ply self-play | 121,632.8 ± 1,432.8 | 286/320 (89.4%) | 0/320 | 4,872.2 | 147.0 |
| riskdump seed 9100（greedy 軌道） | greedy self-play | 122,714.1 ± 1,397.8 | 288/320 (90.0%) | 1/320 | 4,918.7 | 153.4 |

差は score で −1,081（合成 stderr ±2,001）、reach8192 で 2 局。**どちらも検出限界以下**なので、
pool 生成元と評価 net の交互作用はこの解像度では読めない。したがって「単一の held-out pool で足りる」
という判定は保留し、分離は「コストが 1 回のキャッシュ録りだけ」なので既定のままにする。
交互作用そのもの（control-pool / candidate-pool の 2x2、#421）は学習 A/B が要るので別 issue。

注意: この表は「自分で録った pool と別方策で録った pool」の比較で、学習 dump そのものとの比較ではない。
学習 dump を使った場合の差は `ALLOW_SEEN_POOL=1` で同じ手順を回せば測れる。

## int8 / int16 の hidden→output dot（#425）

`zig build bench-int8`（`ai/solver/bench_int8.zig`）。重みは実ネットの `w3`、活性は実ネットが 512 盤面を
打ったときの `a2`。各ベクトルを対称量子化（scale = max|x| / 127 または / 32767、zero point 0）し、
f64x8 の dot と比べる。200 万回、量子化のパス込み（葉が実際に払う形）。

| カーネル | ns/dot | f64 比 | 誤差（f64 基準） |
| --- | ---: | ---: | --- |
| f64x8 | 21.2 | 1.00 | — |
| i16 → i32 蓄積 | 126.0 | 5.94 | worst 1.19e-3 |
| i8 → i16 拡張 → i32 | 137.1 | 6.46 | worst 3.41e-1, mean 1.34e-1 |

- **速くならない。** 32 レーンではカーネル自体が ns 未満になり、速さは「量子化のパスをどう省くか」で決まる。
  その量子化（32 値の走査 + 切り捨て）を入れると f64x8 の 6 倍遅い。wasm に int8 dot が無い以上、
  i8 は i16 への拡張を挟むのでレーン数が増えても命令数が増えるだけ。
- **i16 は i32 蓄積器を溢れさせる。** 32 レーン × 32767² = 3.4e10 > 2.15e9。溢れないのは i8（32 × 127² = 5.2e5）。
  安全に使うには scale を 2^14 未満に抑えるか i64 に上げる必要があり、どちらも利点を消す。
- **i8 の誤差は方策の差を消す大きさ。** 平均 0.13 は出力の O(10〜100) に対して 0.1〜1% で、局面間の差より
  大きい。i16 は 1.2e-3 で許せるが、上記のとおり速くない。

**判定: 採らない。** 既定の経路は変えていない（bench と `zig build test-int8` のみ追加）。
再検討する条件は「wasm の int8 dot が入る」「葉の活性を上流で量子化済みにできる」のどちらか。

## paired arc の早期打ち切り（#420）

`scripts/stage-eval.sh` は各段を固定サンプルで測っていたので、明確に負ける候補でも 160 局を払っていた。
`LOOKS=K` で段の range を K 等分し、look ごとに累積 trace の McNemar を読み直して打ち切れるようにした。

打ち切り境界は O'Brien-Fleming の spending function で、look `k`（=range の累積）の p が
`2(1-Φ(z_{1-α/2}/√(k/K)))` を下回り、かつ候補が負けているときだけ段を `fail` にする（`stage-stats.py --obf`）。

| K | look 1 | look 2 | look 3 | look 4 |
|---|---|---|---|---|
| 2 | 0.0056 | 0.050 | | |
| 4 | 0.000087 | 0.0056 | 0.0236 | 0.050 |

最終 look の境界は α そのものなので、早く止まった段の判定は「固定サンプルで 160 局流したときの判定」と
同じ意味を保つ。逆に look 1 は 0.006 未満でしか止まらない＝ほぼ誤検出しない側に倒してある。
cost は range を分割するだけなので、最後まで走れば固定サンプルと同じゲーム数。

### 実測（pool `/tmp/pool-seen-9200.dmp`、seed 29960）

故意に壊した候補（同梱重みの中間 1/3 を 0 埋め）で、段 4096:160:

| 設定 | 打ち切り | 走った局数 | 判定 | 秒 |
|---|---|---|---|---|
| `LOOKS=1`（固定） | - | 160 | fail (diff −0.9187, p 0.0000) | 39 |
| `LOOKS=2` | look 1/2 | 80 | fail (diff −0.9187, p 0.0000) | 4（control は cache hit） |

判定は一致し、局数は半分。同梱 net 同士（差 0、p 1.0）を seed 29960 / 30120 で `LOOKS=2` に通しても
look 1 は `continue` のまま＝似た 2 本を誤って落とさない。段 2048:40 の `LOOKS=2` は look 1 が 20 局なので、
40 局の段では 2 look にして初めて意味が出る（`LOOKS` は `RANGES` を割り切る必要がある）。

## start mix を batch quota で固定する（#415）

`mixedStartState` はゲームごとに独立抽選するので、batch 8 で pool 30% だと 1 batch の pool 開始が
0〜4 本に振れる。`GAME2048_START_QUOTA=1` はその抽選を batch 単位の quota に置き換える: 各 batch の
pool 本数は累積シェアの差（`floor(n·p) − floor(m·p)`）で決まり、端数は batch をまたいで回転する。
rot は slot の割り当てで行うので、pool 開始がいつも同じ thread に乗ることもない。

40 games・`riskmix 30`・seed 7 の census（`GAME2048_START_STATS=1`）:

| `GAME2048_START_QUOTA` | pool（mid+shallow） | opening | 要求との差 |
| --- | --- | --- | --- |
| 0 | 13（32.5%） | 27 | +1 本 |
| 1 | 12（30.0%） | 28 | 0 本 |

quota on では 40 games の pool 本数が要求どおり 12 本、opening が 28 本で、band シェアの分散が
0 になることが確かめられた（pool 内の mid/shallow の比は pool 抽選のまま）。

3,250 games の fine-tune × seeds 2/3/4、320 games holdout（rung 2048、`riskmix 30`、seed 29000、
8 ranges）:

| seed | 現行 | quota | 差 |
| --- | ---: | ---: | ---: |
| 2 | 121,886.8 | 126,995.4 | +5,109（+4.2%） |
| 3 | 121,773.6 | 123,631.4 | +1,858（+1.5%） |
| 4 | 121,553.3 | 119,850.8 | −1,702（−1.4%） |

平均 +1,755（+1.4%）、符号は 2 勝 1 敗。±4% ルールでは**採らない**（既定 off の opt-in として残す）。
quota が消すのは start mix の分散であって、320 局 holdout の分解能（±1.5〜3k）より小さい差を
安定して作るわけではない、というのがこの結果の読み。決定性（同じ比率で必ず回す）が要る場面のために
knob は残す。

## pool の生成元は verdict を決めるか（#421）

rung 評価は pool の盤面から始まる。pool は「別 seed の自己対戦で記録する」と決まっている（#408）が、
記録する net の policy が pool の中身を変え、その差が verdict を動かすなら、net ごとに pool が違う
screens は比較できない。2 net × 2 pool の 2×2 で interaction を測った。

- net は同 recipe（shipped net から riskmix 20,000 games、train seed 1 と 2）。
- pool は各 net が自分で記録した pool（`riskdump2 30` games、seed 991100 と 991700）。
- 各 cell は `riskmix 30` の rung 2048 eval 320 games（8 ranges × 40、seed 29000）。

| net | pool | score | ± |
| --- | --- | ---: | ---: |
| net1 | pool A（net1 記録） | 120,535.9 | 2,318.7 |
| net2 | pool A | 122,437.5 | 1,488.0 |
| net1 | pool B（net2 記録） | 123,346.2 | 1,628.8 |
| net2 | pool B | 126,860.3 | 2,016.2 |

interaction = (net2 on B − net1 on B) − (net2 on A − net1 on A) = **−1,612.5 ± 3,782.7**。
正負どちらの 2σ も越えない: **pool の生成元が verdict を決める証拠は無い**。

同じ表の列平均からは pool の主効果が出る: pool B は A より **+3,616（± 1,892、約 3%）** 高い。これは
net に依らず B の盤面がわずかに易しいということで、interaction ではない。verdict を動かすには
pool 間の差が net 間の差より net ごとに大きい必要があり、その形は出ていない。

限界: 2 net は同じ recipe の 20,000 games 違いで、pool A と B の分布もそれだけ近い。policy が大きく
違う 2 net では pool の差も大きくなるので、この 0 は「この分解能では 0」であって上限を与えない。

再現: `GAMES=320 RANGES=8 SEED=29000 scripts/cross-pool.sh <net A> <net B>`（同一内容の pool は
`.auto/cache/eval-pool` に残るので 2 回目は記録を飛ばす。1 回 16 分）。

## 同一バッチで複数盤面を流す葉は速くならない（#429）

2 盤面を 1 回の呼び出しで流す葉を足し、`bench-forward -Dnn-f32 -Dnn-simd -Doptimize=ReleaseFast` で
同じプロセス内の 3 形を比べた（1,000,000 ペア、ns は葉あたり・ホストは M 系）:

| 形 | ns/leaf | 対 単発 |
|---|---|---|
| `leafl32`（1 盤面ずつ） | 262.7 | 1.00× |
| `leafl32_pairs`（1 反復で 2 回呼ぶ） | 265.1 | 1.01× |
| `leafl32_pair1`（`forwardLeafF32Pair`: 2 盤面の第 1 層を交互に） | 301.6 | 0.87× |

合計値は 3 形で完全一致（`sum=-5723510.634125/6675183.084379`）ので、paired 版は各盤面の演算順を
そのまま並べただけ（bit-identical、`nn.zig` のテストが `expectEqual` で固定）。

**交互版は 15% 遅い。** 理由は 3 つで、どれも構造的:

1. 第 1 層はすでに幅を埋めている。`layer1LeafF32Into` は 4-lane アキュムレータを 4 本持ち、
   1 反復で 16 本の `w1` 行を流す。空いている実行スロットが無いので、独立仕事を足しても
   レイテンシは隠れない。
2. 2 盤面で共有できる和が無い。盤面ごとに立っている feature が違うので、片方の行和をもう片方に
   足すことはできない（共有できるのは「同じ位置に同じタイル」の場合だけで、探索では隣接ノードが
   だいたい違う）。
3. 同時に流す行が 32 本になり、`w1`（256 KiB）の L1 滞在が壊れる。ペア LUT の `*_rand` 行と同じ
   性質の penalty で、バッチ化はここで自滅する。

lane packing 側も同じ壁: u64 を 2 レーンに詰めると積和は i64 乗算の 3 命令列になり、タイル値
`n∈{1,2,4,8}` で `(1,1)` `(1,3)` の余地はあっても命令数が増える。f64 の 4-lane を 2 盤面で分けると
1 盤面あたり 2-lane になり、SIMD 幅が半分になる。wasm は `simd128` = f64 2-lane なので、
ブラウザではさらに余地が無い。

したがって探索側のバッチ化は打ち切る。葉のコストは第 1 層の行読みと第 2 層の dot で決まっており、
効くのは `#422` の pair LUT（`leafl32_pairlut_rand` 276.0 ns、単発 296.8 ns から 0.93×）のような
「行の本数を減らす」方向だけ。

## root downgrade（#436）

TDL2048 系の定石「root の盤面を学習済みの領域に写してから探索する」を試した。`GAME2048_DOWNGRADE=<tile>`
で、root の最大タイルが `<tile>` 以上のとき `deepMove` は全タイルを半分にした盤面を探索し、返ってきた
方向を実盤面で打つ（半分にしても等しいタイルは等しく、merge の構造は保存されるので合法手は一致する。
その性質は 64 枚の乱数盤面 × 4 方向のテストで固定した）。既定 0 で、この経路に入らないので既存の探索は
bit-identical。

rung 8192 の arc、160 局、`riskmix 30`、seed 29000、同じ pool・同じ net:

| `GAME2048_DOWNGRADE` | score | reach16384 | leaves/move | wall |
| --- | ---: | ---: | ---: | ---: |
| 0（off） | 56,303.1 ± 1,920.4 | 1/160 | 733.2 | 215 s |
| 16384 | 56,563.6 ± 2,081.8 | 1/160 | 733.5 | 251 s |
| 8192 | 37 分で判定に至らず中断 | — | — | >10 倍 |

16384 閾値は 160 局で 1 局しか 16384 に届かないので、その 1 局以外は探索盤面が変わらない。差は
+261（stderr の内側）、leaves も +0.4% で、**動かない**。閾値を 8192 まで下げると全ゲームが対象に
なるが、半分にした盤面は同じ深さで展開が広く、1 局あたりのコストが 10 倍以上に膨らんで 160 局を
打ち切れなかった。つまり「分布外を写す」案は、この rung では (a) 対象局が少なすぎて測れない、
(b) 対象を広げると探索コストで測れない、のどちらかになる。

既定 off のまま採らない。knob とテストは残す（16384 以上の盤面で、より安い探索設定と組み合わせる
余地は残っている）。

## pair LUT を探索に繋ぐ（#422）

bench 専用だった pair LUT（前節）を、探索の葉に既定で入れた。`-Dnn-pair-lut` は既定 true で、
`nnNetF32` が f32 へ変換した直後に 1 MiB の静的表を一度だけ埋め、`setPairLutTable` で据える
（`-Dnn-pair-lut=false` で表ごと落ちる）。shipped net、rung 2048、`riskmix 30`、160 games
（4 ranges × 40、seed 29000、pool は eval-pool の cache）で切り替えた:

| `-Dnn-pair-lut` | score | moves | leaves | ms/move | score/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| false | 124,481.4 ± 1,020.6 | 5,018.3 | 644,546,993 | 0.11 | 233,609.9 |
| true | 124,481.4 ± 1,020.6 | 5,018.3 | 644,546,993 | 0.09 | 266,996.3 |

**手・score・魅力の統計・leaves が全桁一致で 1.143x**。葉の差は 1.3e-5 で、着手段を変えない
（leaves が同じなので探索木も同じ）。

wasm は変わらない: モジュールは 2,427,787 B のまま、`nn3` の ms/move も 23.17 → 23.79 と差が無い。
ブラウザの探索は int16 の `.single` net で葉を読む（`f32_weights = false`）ので LUT を参照しない。
browser が f32 の葉に移るなら +1 MiB の static memory を予算に入れる必要がある。

判定: **native は既定で採用**（同じ手で 1 局 14% 速い、1 MiB の BSS）。wasm は影響なし。
