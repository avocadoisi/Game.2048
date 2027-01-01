# Solver history: what worked

記録は変種ごとに「何を試したか・決めた数字・判定」だけを残す。深さ 2 のスコアは
`zig build solve` の `runs=10 games/run=20 depth=2 seed=1` か、明記した評価コマンドの値。

## Evaluation: the timeline

1. **Corner bonus (expectimax)**: empty ×10 + corner bonus. depth 1 3,673; depth 2 7,606 (seed 1) / 7,866 (seed 2);
   depth 3 11,876 (20 games, 23 s).
2. **Row order + forced-down penalty**: order 1..16 row by row, largest tile bottom-right, −100 when only down is legal.
   depth 2 18,596 / 19,812.
3. **Largest tile at top-left**: 19,198 / 19,352, depth 1 3,343. The earlier 5,421 / 5,106 came from a bug
   (the first non-empty cell was compared against 0); fixed by starting at the first non-empty cell (`?f64`).
4. **Order penalty ×30** (empty 10, mean of seeds 1+2): ×3 10.5k, ×10 19.3k, ×30 **22.5k adopted**, ×50 20.3k, ×100 21.1k.
   Empty 5 → 20.9k, empty 30 → 20.0k, so 10 was kept.
5. **Snake order (adopted)**: row 0 L→R, row 1 R→L, …; weights empty 10 / order 30. depth 2 26,716 / 24,935.
6. **Merge bonus ×10 (adopted)**: `+10 × (adjacent equal non-empty pairs)`. Holdout 200 games: seed 100 26,232 vs 24,627,
   seed 300 25,078 vs 24,140. ×5 (25,428 / 23,983) inconsistent, ×15 24,753, ×30 18,954. Smoothness ×1/×3 25,015 / 24,866 (noise).
   The bonus counts pairs that have not merged yet, so a move that only forms a pair scores; the unit test
   `bestMove takes a merge over a move that does nothing` was rebuilt on a full board where only left/right are legal.

Rejected at this stage: **gap penalty** ×20 (empty cells between two tiles on the snake path) with **down cost** ×50 → 20,199;
down cost alone ×50 → 24,226, both under the snake baseline 25,827. The forced-down penalty already covers the extreme case;
the gap weight was never re-tuned (a smaller one is untested).

## Benchmark (`zig build solve`, runs=10, games/run=20, depth=2, seed=1, ReleaseFast)

| Variant | avg score | avg moves | best tile | games/s | elapsed |
|---|---|---|---|---|---|
| Row order, order ×30 | 20,744 | 1,129 | 4096 | 6.72 | 29.8 s |
| **Snake, order ×30 (adopted)** | **25,827** | **1,366** | **4096** | **5.04-5.14** | **38.9-39.7 s** |
| Snake + down cost 50 | 24,226 | 1,311 | 4096 | 5.12 | 39.1 s |
| Snake + gap 20 + down cost 50 | 20,199 | 1,119 | 4096 | 6.42 | 31.2 s |
| Snake + merge ×10 (holdout seed 100) | 26,232 | 1,398 | 4096 | 2.86 | — |

Weights were tuned on seeds 1-2 (100 games each) and this benchmark reuses seed 1, so the numbers are optimistic;
depth 1 / 3 were not measured for the snake order. The evaluation is hand-set in `ai/solver/solver.zig`; the n-tuple table replaced it.

## Policy ranking (`zig build ranking`)
Served at `/api/ranking` from `src/web/ranking.json`:
`zig build ranking -Doptimize=ReleaseFast -- 5 20 1000 > src/web/ranking.json` (seed 1000 is not used for tuning).
Result: expectimax (depth 2) 25,267 > greedy 3,424 > random 1,062.

## Parallel candidates (ranking seed 1000, 5 runs × 20 games)
- `expectimax_tt` (depth 3 + transposition table): 41,216, about 4× faster than depth 3 (3.4 vs 15.2 s/game).
- `mcts` (200 rollouts/move): 29,722 at 2.0 s/game.
- `expectimax` depth 2: 25,267.
- `beam` (width 32, 3 plies, spawn approximated as 2): 12,696 at 0.07 s/game.
- greedy 3,424; random 1,062.
Speed rule: no policy slower than depth 3 (6.8-15 s/game depending on load).

## Deep learning: small MLP value net (`zig build nn`)

- Model: `ai/solver/nn.zig`, one hidden layer MLP over afterstates, TD(0) in pure Zig (no dependencies).
- Training: 20,000 self-play games, lr 0.003. Weights in `ai/solver/nn_weights.bin` (tracked, embedded by `solver.zig`;
  16-byte header + little-endian f64, see `nn.encode` / `nn.parse`).
- Eval seeds 2000..2099 (100 games, `zig build nn -- 20000 100 2000 0.003`):

| Policy | avg score | avg moves | best tile | time (100 games) |
|---|---|---|---|---|
| NN 1-ply | 21,227 | 1,129 | 4096 | 0.6 s |
| NN + 1 spawn lookahead | 38,734 | 1,919 | 4096 | 36.2 s |
| expectimax depth 2 | 25,004 | 1,328 | 4096 | 19.7 s |

- lr sweep, 20 games on seed 1000 (noisy): 0.0003 → 5,571 / 14,493; 0.001 → 11,452 / 20,286; 0.003 → 18,234 / 34,645.
- One training run, one seed range; the lookahead is not a like-for-like depth comparison and costs about 2× the baseline.

## GA over evaluation weights (`zig build ga-rl`)

- Evolves the 4 snake weights (empty, order_penalty, merge, forced_down) with tournament selection, uniform crossover,
  clamped log-normal mutation: `16 15 8 2 1 500 100` (population 16, 15 generations, 8 games/fitness, depth 2, seed 1, holdout 500, 100 games).
- Holdout 500..599: baseline 24,067 → evolved 25,095 (+4%). Evolved weights: empty 7.028, order 43.174, merge 0, forced_down 0.
- merge and forced_down collapsing to 0 with one run and one holdout range means the +4% may be noise.

## Policies wired into the solver (`ga`, `nn`)

- `ga`: `solver.ga_weights` (3 decimals from `zig build ga-rl`), depth 2. `nn`: embedded `ai/solver/nn_weights.bin` (148 KB), chance-mode net.
- Selectable in `/api/solve?algo=ga|nn` and the UI dropdown; ranking.json regenerated with `zig build ranking -Doptimize=ReleaseFast -- 5 20 1000`.
- Ranking seed 1000: expectimax_tt 41,216 / nn 36,885 / mcts 29,722 / expectimax 25,267 / ga 24,046 / beam 12,696 / greedy 3,424 / random 1,062.
  The GA weights lose to plain expectimax here; the +4% held only on seeds 500-599.

## NN: longer training (200,000 games, lr 0.003 decaying to 10%)

- `zig build nn -- 200000 100 3000 0.003`: 3,316 s, same 64/32 MLP, 148 KB, checkpoint every 5,000 games, linear decay added.
- Eval seeds 3000..3099: NN 1-ply 35,687 (4096); **NN + 1 spawn lookahead 66,600 (8192, 73.8 s)**; expectimax depth 2 24,839 (37.9 s). Previous: 38,734.
- Ranking seed 1000 (5×20): nn 64,113 (was 36,885), above expectimax_tt 41,216, at about 2× expectimax depth 2 per game (0.7 s/game), still faster than depth 3.
- Not measured: wider net 128/64 (slower to train), TD(λ), n-tuple tables.

## Speed work (no change in play)

Every row gives identical moves for the same seed (`zig build solve -- 2 20 2 1`: 22135.1, 1219.0).

| Change | games/s (depth 2, 40 games) |
|---|---|
| Baseline | 5.4 |
| `evaluate`: `@log2(value)` → `@ctz(value)` (tiles are powers of 2) | 7.3 |
| `core.mergeLine`: 65536-entry row table, general path for non-powers-of-2 or ≥ 65536 | 8.3 |

Dropped: a precomputed slide index table (`slide_lines`) in `core.slide` (about 27 ns/slide either way).
The row table costs about 512 KB in the binary and 15-20 s of ReleaseFast compile time. The remaining cost is
`evaluateState` (up to 4 slides per call); a bitboard core would be the next step but changes `Board` everywhere.

## Tried and not merged: packed nibble search (branch `exp/packed-search`)

Rows packed as 4 nibbles (log2 per tile) make a slide one table lookup per row: about 3 ns vs about 28 ns for `GameState.slide`.
`core.Packed` with expectimax on packed boards is bit-identical (`zig build solve -- 2 20 2 1` → 22135.1) but runs 5.5-5.9 games/s,
the same as the merged version: the profile moved to `evaluateStateP` and `Packed.slide`. A pack/unpack wrapper around
`GameState.slide` was slower (about 40 ns). A real speedup needs `GameState` stored packed, which touches about 78 `.board`
uses and needs a separate path for tiles ≥ 65536. Not done.

## Training focus: near-loss states (proposal)

`nn.trainGame` runs TD(0) over every move of every game with the same weight, so boards close to game over — the ones that
decide the score — are rare examples. Candidates, cheapest first:
1. **Diagnose first**: log per-move `|target − V(s)|` by empty count (0..3, 4..7, 8+) and by distance to game over (last 10, 11..30, earlier).
2. **Backward sweep per game**: keep the (afterstate, reward) pairs and train last → first so the terminal value propagates in one pass.
3. **Replay the last K moves** of each lost game (K ≈ 30) in a second pass with a smaller lr.
4. **Prioritized replay** by `|δ|^α` (α ≈ 0.5) with a uniform share (e.g. 50%) so the distribution does not drift.
5. **Restarts from hard boards** with few empty cells (risky: they may be unreachable under the policy, so keep the share small).

Safety rules for all of them: focusing on losing states is off-policy, so keep the uniform per-move update; compare at equal
**moves processed**, not equal games; evaluate with `zig build nn -- 20000 100 2000 0.003`, then a fresh range (3000..3099);
record every run here. All three cheap candidates were built and measured (#32, #33, #34) — conclusion below.

## Diagnostic run (#32)

`zig build nn -Doptimize=ReleaseFast -- 2000 1 2000 0.003 diag` (2,000 games, seed 1; weights restored afterwards).

| empty | moves | steps | mean \|err\| | mean drop | share err |
|---|---|---|---|---|---|
| 0..3 | last 10 | 17979 | 0.2966 | -0.2193 | 7.9% |
| 0..3 | 11..30 | 20110 | 0.1582 | -0.0045 | 4.7% |
| 0..3 | earlier | 62048 | 0.1669 | 0.0224 | 15.3% |
| 4..7 | last 10 | 2021 | 0.1632 | -0.1198 | 0.5% |
| 4..7 | 11..30 | 19620 | 0.1165 | -0.0388 | 3.4% |
| 4..7 | earlier | 355867 | 0.1002 | -0.0061 | 52.6% |
| 8+ | earlier | 150594 | 0.0702 | -0.0136 | 15.6% |

The last 10 moves carry 3-4× the per-step error of the early game (0.2966 vs 0.0702-0.1002) and the value drops about −0.22 there,
but they are only about 8% of total error; 53% sits in the 4..7 empty, earlier bucket. So near-loss states are badly fit per step
but too few to drive the fit: mix them in instead of replacing the uniform update. One run, one seed, 2,000 games.

## Eval variance (#37)

`zig build nn -- 0 20 1000 0.003 5` (eval only, committed weights, seeds 1000..1099 as 5 disjoint ranges of 20 games;
mean ± stderr over the 5 range means, stderr = sd/√5).

| policy | avg score | avg moves | best tile |
|---|---|---|---|
| nn 1-ply | 18851 ± 503 | 1028.1 | 2048 |
| nn + 1 spawn lookahead | 38572 ± 1608 | 1917.1 | 4096 |
| expectimax depth 2 | 24776 ± 1267 | 1319.8 | 4096 |

nn 1-ply vs expectimax: +5,925 with stderr ≈ 1,363 (4.3σ, p < 0.01); lookahead vs expectimax: +13,796, stderr ≈ 2,070 (6.7σ).
The independent-range stderr is conservative because policies share seeds. 100 games per policy total is still thin:
a single 20-game range gives no stderr at all, so policy comparisons need `seed_ranges` ≥ 5. Wall time: lookahead 394 s, 1-ply 5 s per 100 games.

## Fair comparison (#38)

Same command as #37; score/s = total score / CPU seconds for 100 games.

| policy | avg score | avg moves | elapsed | score/s |
|---|---|---|---|---|
| nn 1-ply | 18851 ± 503 | 1028 | 0.6 s | 2,957,818 |
| nn + spawn lookahead | 38572 ± 1608 | 1917 | 42.2 s | 91,306 |
| expectimax depth 2 | 24776 ± 1267 | 1320 | 18.2 s | 136,202 |

The lookahead wins per game (+13.8k) but loses about 33% per CPU second (91k vs 136k), so the gain does not hold at equal time.

## Parallel eval (#40)

`ai/solver/parallel.zig` runs eval games on `std.Thread.spawn` threads, `min(cpu count, 8)`; each game keeps its own PRNG seeded
by its seed, so results do not depend on thread count. `ranking` parallelizes per run (one PRNG per run, games in order inside a run).
Machine: 8 logical CPUs.

| policy | serial | parallel | speedup |
|---|---|---|---|
| nn 1-ply | 0.6 s | 0.1 s | 6× (too short to measure) |
| nn + spawn lookahead | 44.2 s | 9.9 s | 4.5× |
| expectimax depth 2 | 13.1 s | 2.7 s | 4.9× |
| sum | 57.9 s | 12.7 s | 4.6× |

Whole command 58.1 s → 29.4 s (includes build); `zig build ranking -- 5 20 1000` 7m00s → 2m17s. Results are unchanged:
18851.1 ± 503.4 / 1028.1 / 2048, 38572.0 ± 1607.6 / 1917.1 / 4096, 24775.9 ± 1266.8 / 1319.8 / 4096, and the ranking JSON is
byte-identical (`cmp`). Tests: `parallel.map` vs a serial loop, nn games vs a serial loop over 8 seeds, `bench.run` vs a serial loop.
Caveat: `score/s` in `zig build nn` is now per **wall** second, not per CPU second.

## Near-loss focus: conclusion (#28)

Closed after #32 (diagnostic), #33 (replay / backward sweep, PR #48), #34 (priority replay, PR #50).

- At equal training budget (20,000 games, training seed 1; eval on 2000 and fresh 3000..6000, 20 games each):
  base **18,677 ± 717**, replay K=30 **14,973 ± 838**, priority (m=32, α 0.5, 50% uniform) **19,488 ± 1,490**, backward **2,116 ± 80**.
- Nothing beats the uniform per-move TD(0) update. Priority is closest (+811 against a combined stderr ≈ 1,650, 0.5σ) at equal
  moves (14.02M vs 13.97M, +0.3%); replay is 3.4σ worse; the backward sweep collapses. The 8% error share explains it:
  oversampling near-loss states takes fit away from the mid-game states holding half the error.
- Candidate 5 (restarts from hard boards) was never implemented: same 8% argument plus the risk of training on states the policy never reaches.
- Kept: the `diag` flag in `nn_main.zig`; replay/backward/priority stay off by default with the default path pinned by the
  recorded-checksum test ("default trainGame weights match the recorded checksum (5 games, seeds 11/12)").
- Not done: replay at equal moves (it reached 92% of base's moves), K/m/α sweeps, a second training seed.
## Training parallelization (#35)

`trainGame` in parallel batches (opt-in `par`): `N = min(cpu count, 8)` games per batch, game `i` seeded `train_seed + i`,
each training its own copy of the batch-start net; the next net is `net_start + (1/N) * Σ_i (net_after_i - net_start)`
summed in game index order, so weights do not depend on thread count. Serial path unchanged; `diag` merges per-game tables.
(#99 extends batching to the stateless variants — see `par for stateless variants` at the end.)

- `zig build nn -Doptimize=ReleaseFast -- 2000 1 2000 0.003` vs the same plus `1 par`, 8 CPUs, batches of 8, 250 batches:
  9.1 s → 1.6 s (5.7×). The parallel run applies the batch-start lr to the whole batch, so the schedule differs slightly.
- Reproducibility: the test `parallel training batch matches a serial run of the same game seeds` compares a 4-game batched run
  byte-for-byte with a serial loop over seeds 77..80; two parallel CLI runs write byte-identical files.
- The batch average is not "apply 8 games one after another"; it is the aggregation chosen for determinism, and `par` is opt-in,
  so every recorded result above keeps the serial behaviour.

## Replay and backward sweep (#33)

`ai/solver/nn.zig` (`trainGameOpts`, `Options`), default off, default path pinned by the recorded-checksum test.
- `backward`: no per-move update while playing; afterwards every stored afterstate is trained last → first, target `reward + V(next)` recomputed.
- `replay`: normal per-move updates, then the last K = 30 afterstates are re-trained once, oldest first, at 0.5 × lr with fresh targets.
- CLI: `zig build nn -- <train> <eval> <seed> <lr> <-|diag> <base|backward|replay> <K> <weights_path>`; variant runs write to a temp path.

20,000 games, training seed 1; eval on ranges 2000, 3000, 4000, 5000, 6000 (20 games each; 1,000-apart ranges run individually, stderr by hand):

| variant | train moves | nn 1-ply | nn + 1 spawn |
|---|---|---|---|
| base | 13,969,906 | 18,677 ± 717 | 39,715 ± 1,103 |
| backward | 6,272,449 | 2,116 ± 80 | 2,116 ± 80 (no lookahead gain) |
| replay K=30 | 12,811,345 | 14,973 ± 838 | 33,241 ± 740 |

Per-range (1-ply): base 19,110 / 16,668 / 19,592 / 17,423 / 20,589; backward 2,288 / 2,101 / 1,821 / 2,196 / 2,176;
replay 16,664 / 13,497 / 12,655 / 16,871 / 15,177. expectimax depth 2 on seeds 2000..2019: 21,840 in every run.

Neither candidate beats base. Replay is about −20% (3,704 against combined stderr 1,103, 3.4σ); backward collapses to ~2,100
(the policy dies after ~200 moves). Un-tuned: only lr 0.003, only K = 30, no backward lr sweep; replay reached 92% of base's moves,
so the comparison is at equal games, not equal moves.

## Priority replay (#34)

`Options.priority` (CLI variant `priority`), default off. Per-move TD(0) updates unchanged; every update is also stored in a
1024-entry ring buffer (afterstate, reward, next afterstate, terminal flag, |TD error|) that persists across games. After each
game, `m = 32` extra updates draw an entry uniform with p = 0.5, else with p ∝ `(|δ| + 1e-3)^0.5`, target recomputed, the drawn
entry's |δ| refreshed. Tests: sampling share against the analytic mixture (tolerance 0.01), priority pass changes the weights.

Same protocol as #33:

| variant | train moves | nn 1-ply |
|---|---|---|
| base | 13,969,906 | 18,677 ± 717 |
| priority (m=32, α=0.5, 50% uniform) | 14,016,958 | 19,488 ± 1,490 |

Per-range: base as above; priority 18,278 / 14,513 / 23,450 / 20,639 / 20,559. +811 against a combined stderr ≈ 1,650 (0.5σ),
with a much wider spread (13.7k range between ranges). +0.3% moves, so game play barely changed. One training seed, m and α unswept.

## Priority replay across training seeds (#56)

The training seed became CLI argument 9 (after `weights_path`, default 1), so #34's +811 could be re-run per seed.

`zig build nn -Doptimize=ReleaseFast -- 20000 20 2000 0.003 - <variant> 30 /tmp/nnseed/<variant>_s<s>.bin <s>` for seeds 1..5,
each net evaluated on ranges 2000/3000/4000/5000/6000 (20 games each), nn 1-ply. Variants stay on the serial path (`par` trains only plain per-move).

| training seed | base | priority | delta |
|---|---|---|---|
| 1 | 19,611 | 17,413 | -2,197 |
| 2 | 18,011 | 17,107 | -905 |
| 3 | 17,870 | 22,388 | +4,518 |
| 4 | 20,431 | 19,528 | -903 |
| 5 | 17,846 | 19,957 | +2,111 |
| **mean ± stderr (n=5)** | **18,754 ± 534** | **19,279 ± 959** | **+525 ± 1,224** (t = 0.4) |

Priority wins 2 of 5 seeds, so the earlier +811 was a single-seed artefact. Training-seed spread (base 17.8k-20.4k, priority 17.1k-22.4k)
is about 1.5× the between-variant difference, which is why one seed could not decide. Base seed 1 reproduces #34 (19,611 vs 18,677).
Cost: 10 runs × 20,000 games, 300-410 s each. `par` reaches 2,000 games in 1.5 s against 8.6 s serial but cannot run variant paths;
it now accepts `weights_path`, so a parallel run need not overwrite the committed `ai/solver/nn_weights.bin`.

## Mid-game focus (#59)

#32 localised 52.6% of the TD error in the "4..7 empty cells, earlier move" bucket against 7.9% in the last 10 moves, so the extra
post-game updates were drawn from that bucket instead of the near-loss one.

`Options.midgame` (CLI variant `midgame`): per-move TD(0) untouched, same 1024-entry ring buffer, `m = 32` extra updates drawn
**uniformly from entries with 4..7 empty cells** (whole buffer while empty), target recomputed. Default off; default path pinned by
the checksum test (`md5 0a8e6bf01e256adf2fc481317c5072c9` at 2000 games before and after).

Protocol as #56 (5 training seeds, ranges 2000..6000 × 20 games, nn 1-ply; base re-evaluated with the same binary):

| training seed | base | midgame | delta |
|---|---|---|---|
| 1 | 19,611 | 13,311 | -6,300 |
| 2 | 18,011 | 21,087 | +3,076 |
| 3 | 17,870 | 18,056 | +186 |
| 4 | 20,431 | 15,700 | -4,731 |
| 5 | 17,846 | 17,488 | -358 |
| **mean ± stderr (n=5)** | **18,754 ± 534** | **17,128 ± 1,290** | **-1,625 ± 1,710** (t = -1.0) |

No gain and a much wider spread (13.3k-21.1k); two seeds lose 6.3k and 4.7k, the same failure as `replay`: replacing the uniform
sample with a narrow bucket takes fit from the rest of the distribution. So #32 says where the error is, not that concentrating
updates there helps — `replay`, `priority` and `midgame` all point the same way. Untried, in order of expected value: mid-game bucket
mixed with a uniform share, more training games at the same protocol, an lr sweep. Cost: 5 runs, 145-358 s each.

## Training games: 20,000 vs 40,000 (#61)

Protocol as #56, no code change, only `train_games` 20,000 → 40,000 (linear lr decay is a function of the fraction trained, so the
schedule also stretches):

| training seed | 20k | 40k | delta |
|---|---|---|---|
| 1 | 19,611 | 30,770 | +11,160 |
| 2 | 18,011 | 30,283 | +12,272 |
| 3 | 17,870 | 33,257 | +15,387 |
| 4 | 20,431 | 33,314 | +12,883 |
| 5 | 17,846 | 25,906 | +8,060 |
| **mean ± stderr (n=5)** | **18,754 ± 534** | **30,706 ± 1,352** | **+11,952 ± 1,195** (t = 10.0) |

+12,000 for doubling the games, far above seed noise, and the curve has not flattened at 40,000. The committed weights were not
replaced: they are 200,000 games and score 40,282 on these same ranges (38,641 / 34,894 / 34,196 / 50,210 / 43,467). The point:
the #33/#34/#56/#59 protocol uses 20,000-game nets, so all those variant comparisons sit far down the curve. Cost: 5 × 40,000 games, 514-559 s each.

## Mid-game mixed replay (#63)

#59 lost the uniform share; #34 (50% uniform + 50% |TD error| weighted) came closest to base — so the two were combined.

`Options.midmix` (CLI variant `midmix`): per-move TD(0) untouched; after each game `m = 32` extra updates, each either uniform over the
whole buffer (p = 0.5) or `(|δ| + 1e-3)^0.5` weighted **among 4..7-empty entries**, target recomputed. Default off, default path
byte-identical (`md5 0a8e6bf01e256adf2fc481317c5072c9` at 2000 games).

Protocol as #56/#59:

| training seed | base | midmix | delta |
|---|---|---|---|
| 1 | 19,611 | 20,775 | +1,164 |
| 2 | 18,011 | 21,868 | +3,857 |
| 3 | 17,870 | 21,637 | +3,767 |
| 4 | 20,431 | 14,644 | -5,787 |
| 5 | 17,846 | 17,883 | +37 |
| **mean ± stderr (n=5)** | **18,754 ± 534** | **19,362 ± 1,377** | **+608 ± 1,762** (t = 0.3) |

4 of 5 seeds positive and the best mid-game variant so far, but the spread (14.6k-21.9k) is three times the effect. It is however the
first variant not worse on average, which fits the #32/#34 story: keep the uniform share and mix the bucket in rather than replacing it.
Stays opt-in, committed weights unchanged. Cost: 5 runs × 20,000 games, 194-353 s.

## Model update: fine-tuning the committed weights (#66)

`train_games > 0` always started from random init, so the only way forward was 200,000 games from scratch (#62). CLI variant literal
`resume` (positional 6) loads `weights_path` and trains `train_games` more on the plain per-move path:
`zig build nn -Doptimize=ReleaseFast -- 20000 20 2000 0.001 - resume 30 /tmp/x.bin 1`. Default path unchanged (checksum test).

In-protocol ranges 2000..6000 vs held-out 7000..10000 (never used to choose a candidate), nn 1-ply, 20 games per range:

| candidate (from committed) | in-protocol | held-out | vs committed (held-out) |
|---|---|---|---|
| committed (200k, seed 1) | 40,282 | 37,233 | — |
| +20k, lr 1e-3, seed 1 | 42,856 | 43,224 | +5,990 |
| +20k, lr 3e-4, seed 1 | 42,544 | 42,577 | +5,344 |
| +20k lr 1e-3 then +20k lr 3e-4, seed 1 | 43,187 | 45,342 | +8,109 |
| +20k lr 1e-3 then +50k lr 3e-4, seed 1 | 45,118 | 42,089 | +4,856 |
| +50k, lr 1e-3, seed 1 | 37,894 | 40,611 | +3,378 |
| +20k, lr 1e-3, training seed 2 | 33,847 | 38,663 | +1,430 |
| +20k, lr 3e-4, training seed 2 | 41,157 | 37,576 | +343 |

Chosen: **+20k lr 1e-3 then +20k lr 3e-4** (40,000 extra games, 1,028 s + 628 s). It wins in-protocol and held-out, and "high lr
first, low lr to settle" beats the same budget at one lr. Fresh ranges **11000..15000 at 40 games each**: committed 38,402 → 42,609
(+4,207, +11%), ahead on 4 of 5 and tied on the fifth. Canonical bench: nn 64,112.9 → **65,409.9** (+1,297, best tile 4096 → 8192),
all other policies unchanged. New weights `md5 e501bae176f5cf2ff11a25c6f99e75a0` (old `6c9a164b5e05519ca2298c26e30431c4`).
Fine-tuning cannot pass what the 200k run already reached, so the gain is bounded; the longer schedules were only tried at training seed 1.

## Fine-tune extra rounds: overfit past the #66 peak (#97)

Whether more `resume` rounds on the current committed weights keep paying. Protocol as #66 (training seed 1, in-protocol 2000..6000,
held-out 7000..10000, 20 games per range):

| candidate (from committed) | in-protocol | held-out | vs committed (held-out) |
|---|---|---|---|
| committed (200k + 40k) | 43,187 | 45,342 | — |
| +20k, lr 3e-4 (a2) | 43,083 | 41,936 | -3,406 |
| +20k lr 1e-3 then +20k lr 3e-4 (a1r2) | 42,974 | 41,290 | -4,052 |

Held-out is the decider (#66's rule): both are flat in-protocol (~200 against per-range noise of several thousand) and lose 3.4k-4.1k
on ranges that never select a candidate. The recipe that won +8,109 once loses -4,052 the second time. Not adopted, weights unchanged;
more of the same is spent — further gains need new signal (search-based self-play, or the batched-update line in #98/#99).
Cost: 3 × 20,000 games (460 s / 319 s + 345 s / 460 s) plus 3 nets × 9 ranges × 20 eval games.

## 200,000 games from scratch across seeds (#62)

| training seed | in-protocol (2000..6000) | vs committed (40,282) |
|---|---|---|
| 1 | 40,282 | 0 (byte-identical, `md5 6c9a164b...`) |
| 2 | 38,116 | -2,166 |

Seed 1 reproducing the committed file byte-for-byte confirms the committed weights are exactly `200000 games, lr 0.003, seed 1` and
that the pipeline is deterministic. Seed 2 lands below it: retraining from scratch does not improve the model, and the win came from
fine-tuning (#66) at 40,000 games (about 1/5 of the cost). Cost: 2 × 200,000 games, 4,118-4,254 s each.

## Symmetry augmentation + TD(lambda): diverges (#72)

Two ways to get more out of each self-play game: all 8 dihedral orientations per position, and TD(λ) traces backwards along the game.

Opt-in `nn.Options`: `symmetry` applies each per-move TD(0) update to all 8 dihedral transforms with the same target (no RNG);
`lambda` switches to TD(λ) with accumulating traces (`trace = λ * trace + grad V`, `net -= lr * (out - target) * trace`, λ = 0 = TD(0)).
CLI variants `sym` and `symlam` (symmetry + λ = 0.7). `base` and earlier variants stay byte-identical; checksum test untouched.
Correctness: one `sym` step equals eight explicit `forward(transformBoard(k, board))` + `train` steps (1e-15), λ = 0 matches TD(0),
the 8 transforms are distinct and closed under composition, and `forward` on a transformed board equals `forward` with transformed weights.

20,000 games per seed, ranges 2000..6000 × 20 games, nn 1-ply:

| variant | lr | per-seed mean | mean ± stderr | weights |
|---|---|---|---|---|
| base (reference, #56) | 0.003 | — | 18,754 ± 534 | fine |
| `sym` | 0.003 | 2,116 / 3,472 / 2,116 / 2,772 / 3,035 | 2,702 ± 264 | 2 of 5 nets NaN/Inf |
| `sym` | 0.000375 (lr/8) | 4,274 / 6,828 / 2,762 | 4,621 ± 1,187 | finite, collapsed (V ≈ -51 everywhere) |
| `symlam` | 0.000375 | 2,116 / 4,958 / 2,116 | 3,064 ± 947 | 2 of 3 nets all NaN |

Eight updates per position is not eight times the data: it is eight correlated steps against a target from the pre-step net, which
TD(0) with function approximation cannot absorb. At the normal lr the weights blow up to NaN within 20,000 games; at lr/8 they
collapse to a near-constant V (dead ReLUs); λ = 0.7 multiplies the same over-update. Dividing the lr keeps the total step size but
not the dynamics (the per-game lr decay schedule is compressed 8×). Not adopted; both stay off by default. A version that could work
would average the 8 gradients from one snapshot into a single step (true batch augmentation) and clip the gradient norm — a larger
change, not a knob. Cost: 2 settings × 5 seeds and 1 × 3 seeds, ~150-800 s per run.

## Batched symmetry update: symbatch (#98)

Follow-up of #72: reuse the 8 orientations without eight correlated steps.

Opt-in `nn.Options.sym_batch` (CLI variant `symbatch`): for one afterstate and target `t` it runs `forward` + `gradOf` on the 8
transformed boards **while `net` is untouched**, averages them elementwise (`mean_k (V_k - t) * grad V_k`), clips the averaged
gradient's global L2 norm to `nn.sym_batch_clip = 1.0`, and applies one step `net -= lr * clip(mean_k ...)`. Deterministic.
`base` and earlier variants stay byte-identical; checksum tests untouched.

Why 1.0: averaged-gradient norms over one self-play game are 0.04..0.26 on a fresh net but 4..300 late in training on the committed
net (TD errors grow with the value scale, ~36..40 there). A unit clip is a no-op early (where lr is largest) and binds late, capping
one update's displacement at `lr = 0.003` against a committed mean |w| of 0.44 — #72's blow-up path (weights moving by their own
magnitude per move, 8× per position) is cut off instead of pre-empted by a smaller lr.
Correctness: one `symbatch` step equals the averaged gradient applied once (1e-15), differs from eight sequential `sym` steps, and at
t = 100 the applied norm is exactly `lr * sym_batch_clip` while the unclipped average is >10× the clip (the clip branch is exercised).

20,000 games, training seed 1, ranges 2000..6000 × 20 games, nn 1-ply:

| variant | lr | mean over ranges | per-range | train moves (games) |
|---|---|---|---|---|
| base (#56) | 0.003 | 18,754 ± 534 (5 seeds) | — | — |
| `sym` (#72) | 0.003 | 2,702 ± 264 | — | — |
| `sym` (#72) | 0.000375 | 4,621 ± 1,187 | — | — |
| `symbatch` | 0.003 | 1,314 | 1,292 / 1,337 / 1,404 / 1,309 / 1,227 | 2,568,519 (~128/game) |
| `symbatch` | 0.000375 | 794 | 732 / 883 / 766 / 788 / 803 | 1,858,935 (~93/game) |

No NaN (unlike `sym`), but it collapses: 90-130-move games dying at tile 128-256, below even the collapsed `sym` rows. Likely the
clip: norms reach 4-300 late, so a 1.0 cap throttles updates to 1/4-1/300 of natural size exactly when V would mature, and lr/8
shrinks the early updates too — hence the lr/8 row is worse. #72's failure mode is gone, but TD(0) with a bootstrapped target gains
nothing from the extra transforms and the throttled step cannot recover. Not adopted; `sym_batch = false` stays default. If retried:
a clip sweep (10, 100, none) and/or a target averaged over the same 8 transforms so the regression is self-consistent.
Cost: 2 × 20,000 games (435 s + 335 s) plus 5 ranges × 20 eval games per net.

## n-tuple network runner (#70)

`ai/solver/ntuple.zig` holds flat f32 pattern tables (`[16^k]f32`) indexed by the same `levelOf` encoding as the MLP;
`ai/solver/ntuple_main.zig` trains them by TD(0) on afterstates and evaluates them.

- Patterns, one table each, shared across the 8 dihedral transforms: row 0, row 1, 2x2 top-left, 2x2 middle column, main diagonal
  (4-tuples), 2x3 top-left (6-tuple). The index is the minimum over the 8 transforms, so rotated/mirrored boards hit the same weights.
- Index cost: a compile-time `cell -> (table, shift)` slot table, so one 16-cell scan yields all 48 transform accumulators.
- Update: `table[p] += lr * (r + V(next) - V(after)) / n_tuples`, reward = score delta / 1000.
- File: 8-byte magic + version + endianness + pattern count + per-table lengths + f32 LE payload.
- CLI: `zig build ntuple -- <train_games> <eval_games> <eval_seed> <lr> <base|chance> <table_path> [train_seed]`; `train_games = 0`
  loads the table. Eval prints nn-shaped lines labelled `ntuple`. `chance` (spawn-lookahead self-play) is much slower than `base`.
- Not wired into `solver.Policy` / `ranking` / `server` (adoption was a follow-up PR).

Smoke (`zig build ntuple -- 200 20 2000 0.01 base /tmp/t.bin 1`): 200 games, 37,341 moves, 0.2 s. Eval on seeds 2000..2019:
1-ply 2,439, +1 spawn 8,710, expectimax depth 2 21,840. At 2,000 games (10 eval games) 3,118 / 10,213, so the tables do learn.
Table file: 68,419,628 bytes raw, 106,259 bytes with `gzip -9` after 200 games (182,822 after 2,000).

### Scaling the n-tuple tables (#70)

Serial, initial lr 0.01 (linear decay to 10%), training seed 1, 68.4 MB raw (5 four-tuples + one 2x3 six-tuple):

| train games | moves | time | 1-ply | + 1 spawn |
|---|---|---|---|---|
| 200 | 37,341 | 0.2 s | 2,439 | 8,710 |
| 20,000 | 6,218,061 | 3.7 s | 4,426 | 11,385 |
| 200,000 | 86,039,320 | 51.0 s | 7,783 | 15,100 |
| 1,000,000 | 492,306,926 | 288.0 s | 8,832 | 17,093 |

Still climbing at 1M games (~60 games/s) but far below the MLP (`nn2` 72,205). The classic n-tuple result needs tens of millions of
games and a much lower per-sample lr; at this scale the MLP is better per unit time. The six-tuple dominates the raw size while the
gzip payload stays small early. Not adopted as a policy; follow-ups in #73.

## Deeper search: nn2 (2-ply) (#69)

`nn` is 1-ply + one spawn lookahead. Every extra ply costs 4 moves × ~6 empty cells × 2 tile values, but the afterstate value is
cheap enough for one more level, so the question was how much score it buys.

`nn.Mode.deep`: my move → exact spawn over all empty cells × {2, 4} (p = 0.1 for 4) → my move → spawn → leaf = afterstate value
+ score_delta / reward_scale. Deterministic (no RNG), bounded value cache, exposed as `solver.Policy.nn2` (ranking depth 2) and
`/api/solve?algo=nn2`. `nn` unchanged and still default; checksum test untouched.

Committed weights, ranges 2000..6000 × 20 games, ReleaseFast:

| range | nn | nn2 | ms/move nn | ms/move nn2 |
|---|---|---|---|---|
| 2000 | 64,052 | 72,220 | 0.10 | 0.97 |
| 3000 | 64,231 | 73,277 | 0.10 | 1.07 |
| 4000 | 62,665 | 72,320 | 0.10 | 0.81 |
| 5000 | 63,276 | 73,410 | 0.04 | 0.47 |
| 6000 | 67,640 | 69,797 | 0.05 | 0.48 |
| **mean** | **64,373** | **72,205** | **0.08** | **0.76** |

+7,832 (+12.2%) for ~10× the time per move, still under 1 ms/move and ~1,200 leaves/move, so it is affordable in the browser
(expectimax depth 2 needs 0.04-0.08 ms/move for ~22-25k). Adopted as an extra policy: `nn` stays the default for speed, `nn2` is the
quality option. Canonical bench after it landed: nn2 **71,611.4** > nn 65,409.9 > expectimax_tt 41,216.4 > mcts 29,722.0 >
expectimax 25,266.8 > ga 24,046.1 > beam 12,695.9 > greedy 3,423.8 > random 1,061.5; `src/web/ranking.json` regenerated.

## Row-LUT board representation: no gain (#71)

Board packed into one `u64` (4 bits per cell, the `nn.zig` encoding) with 65,536-entry row tables for left/right and a transpose
for up/down — four lookups per slide instead of a per-row scan. `ai/solver/fastboard.zig` (`fromBoard`/`toBoard`,
`slidePacked(board, dir) -> {board, score, changed}`, `emptyMask`, `setCell`), wired into `solver.zig`'s expectimax
(`maxValuePacked`/`chanceValuePacked`, old path kept as the test oracle).
Correctness: 1,000 pseudo-random boards × 4 directions reproduce `core.GameState.slide` exactly (board, score delta, `changed`),
round-trip `toBoard(fromBoard(b)) == b`, and searched values/best moves match. The scores below are byte-identical, so the LUT is right.

ReleaseFast, seed 2000:

| mode | moves/s (branch) | moves/s (main) | avg score | avg moves |
|---|---|---|---|---|
| expectimax depth 2, 20 games | 10,845 | 12,707 | 26,153.6 | 1,373.8 |
| expectimax depth 3, 10 games | 280 | 301 | 42,718.8 | 2,084.0 |

15% slower at depth 2 and 7% slower at depth 3 with the same scores: a slide is 4 lookups plus a transpose for half the directions
while `core.slide` is already a tight 4-row scan, and every leaf pays a `toBoard` because the evaluation still takes a `core.Board`.
Move generation was never the bottleneck — chance-node recursion (6-8 spawns per node) and evaluation dominate. Not adopted, code
dropped: it would only pay off with a packed-native evaluation and packed spawn, i.e. rewriting the search around the representation.

## n-tuple: deep search, light tables, resume (#73)

#70 left the runner at 1-ply / 1-spawn and 68 MiB raw dominated by one 6-tuple.

- `Mode.deep` — my move → exact spawn → my move → spawn → leaf = afterstate value + score_delta / 1000 (same leaf rule as `nn2`).
  Deterministic; the eval line reports `leaves`, `leaves/move`, `ms/move`.
- `Set.light` — only the five 4-tuples, 327,680 entries, **1.3 MiB raw** instead of 68 MiB.
- `resume` / `lightresume` — load the table and train more games; the load validates length, so a full-set file cannot be loaded into
  a light table (`error.TableSizeMismatch`).

20 games per policy on eval seed 2000, ReleaseFast:

| training | 1-ply | + 1 spawn | depth 2 | ms/move (depth 2) |
|---|---|---|---|---|
| light, 2,000 games | 2,444 | 7,502 | 15,915 | 0.39 |
| light, 500,000 games | 7,134 | 17,987 | **25,760** | 0.24 |
| expectimax depth 2 (no table) | — | — | 21,840 | 0.02 |

Self-play training is cheap (500k games in 124 s, 202M moves) but a 1-ply table stays weak (7,134). Almost all strength comes from
depth: the same table jumps to 17,987 with one spawn and 25,760 at depth 2 (0.24 ms/move, ~4.6k leaves/move), beating expectimax
depth 2. Against the MLP on the same protocol (seed 2000, 20 games): `nn` 64,052, `nn2` 72,220, depth-2 n-tuple 25,760 — about 2.5×
below `nn`, so the table is not a replacement for the learned value, only an experiment/runner (and a possible cheap browser-side
fallback if 1.3 MiB matters more than strength). Adopted as the best non-MLP option, so `light` + `deep` is the default sweep config.
Not wired into `algo` (ranking regeneration and `Policy.nntuple` were follow-ups). Cost: 124 s training + 6.5 s per 20 depth-2 games.

## Static WASM build (#68)

`zig build wasm -Doptimize=ReleaseFast` produces a static site in `zig-out/web/` (`index.html` + `game2048.wasm`) that plays and
solves entirely in the browser — no backend, so it can be hosted on GitHub Pages.
`src/wasm.zig` exposes a C ABI (`init(seed_lo, seed_hi)`, `move(dir)`, `solve(algo, depth)`, `board_ptr()`, `score()`,
`best_tile()`, `algo_count()`, `algo_name(i)`) over the same `core`/`solver`; the nn weights are `@embedFile`-ed, so all nine
policies work offline. `src/web/index.static.html` is a separate static UI (it never talks to `/api/*`). `scripts/wasm-smoke.mjs`
(node, no dependencies) builds a game, applies moves and calls every policy, exiting non-zero on a bad direction or unchanged board.

Two browser fixes: `nn.ValueCache.get` indexed with `key & (capacity - 1)` where `usize` is 32-bit on wasm32 (slot made explicitly
`usize`); and the 8,192-entry value cache (128 KiB) lived on `deepMove`'s stack and overflowed the wasm stack
(`RuntimeError: memory access out of bounds` on the first `nn2` call) — the capacity is now comptime-selected, 1,024 on wasm and
8,192 elsewhere, so native `nn2` is unchanged.
Measured: module 745,167 bytes; smoke test passes for all nine policies and ten applied moves.

## Truncated-rollout MCTS with the NN leaf: nnmcts (#82)

`mcts` rolls out whole random games and scores them by raw game score, so it only knows what a random player accumulates. `nnmcts`
keeps the same root UCT but stops each rollout after 8 random plies and scores the truncated board with the trained MLP:
reward = `score gained / 1000 + net value of the final board` (1000 = the `reward_scale` the net was trained on), and a dead board
adds 0 future value.

`nnmctsMove` builds the four root arms from slide legality and per simulation runs `selectArm` (UCT rule extracted verbatim from
`mctsMove`) plus one `nnmctsRollout` reward. The rollout takes uniformly random legal slides and spawns after each ply except the
last, so the leaf is a post-slide, pre-spawn afterstate — the shape the net was trained on. The first version evaluated the
post-spawn board and scored 8,745 (200 sims × 8 plies) against 17,023 for the same budget once the leaf matched: the leaf's board
shape matters more than the rollout length.
Wiring: `Policy.nnmcts` after `nn2`, so `algo=nnmcts`, `algo_count`/`algo_name`, the static UI and the smoke test pick it up;
`src/web/ranking.json` deliberately not regenerated, so the UI still lists the nine adopted policies.

ReleaseFast, committed weights, eval seed 1000, 10 games per row, serial:

| sims × plies | avg score | ms/move |
|---|---|---|
| 200 × 2 | 17,085 | 0.27 |
| 200 × 8 | 17,023 | 0.91 |
| 200 × 16 | 13,717 | 1.19 |
| 500 × 16 | 20,054 | 2.82 |
| 1,000 × 2 | 17,115 | 1.65 |
| 1,000 × 4 | 23,646 | 3.16 |
| 1,000 × 8 (shipped) | 20,137 | 5.41 |
| 1,000 × 16 | 23,113 | 4.12 |
| 2,000 × 8 | 27,346 | 9.61 |
| 5,000 × 2 | 20,026 | 2.91 |

References on the same seed: `mcts` 29,722 (committed ranking, 5 × 20 games); `nn` 64,601 at 0.34 ms/move and its 1-ply greedy
variant 38,616 at 0.008 ms/move (10 games).

Truncation plus a net leaf does not beat plain `mcts`: 2,000 sims reach 27,346, i.e. `mcts`'s 29,722 at ~7× the per-move cost, and the
shipped 1,000 × 8 point lands at 20,137 for 5.4 ms/move (~6.9 s/game against `mcts`'s ~1.3 ms/move). Random play drives the board off
the training distribution, so after 8 random plies the leaf value is noisy and the arm means collapse toward each other; the same leaf
used the way it was trained (argmax over 1-ply afterstates plus one spawn sample) is worth 64,601 at 0.34 ms/move — 3× the score for
1/16 of the time per move. More sims or deeper rollouts produced no consistent improvement even at the best point.
Not adopted for `ranking.json` or as a default; kept as an experimental policy to document the limit of pairing random rollouts with
this value net. The canonical 5 × 20 `zig build ranking` run did not finish within the working timeout, so the decision rests on the
10-game table above (a few thousand points of noise per row). `mcts`/`nn`/`nn2` behaviour unchanged: the UCT and best-arm rules were
extracted verbatim with the same RNG call order. Wasm: three separate 148 KB per-move net copies (one per NN arm) overflowed the wasm
stack (`solve` failed even for `algo=0`, since the copies live in `choose`'s frame); the three arms now share one copy, and the module
grew 745,167 → 753,911 bytes (286,245 gzipped). Smoke test passes for all ten policies and ten applied moves.
## NN-value beam with sampled spawns (#83)

`beam` uses the hand-written snake/merge evaluation and assumes a 2 on every empty cell; `nn`/`nn2` walk only one or two own moves.
`nnbeam` puts the learned value under a small beam: fixed width 8, horizon 3 own moves, 2 sampled spawns between plies.

`nnBeamSearch(net, state, rng, horizon)` keeps two `[8]NnBeamNode` arrays (`state`, `first_move`, `reward`, `value`) with
`insertBeam`-style insertion; rewards are `score_delta / nn.reward_scale`, leaves are `nn.forward` on the afterstate (same rule as `nn`).
Spawns are sampled only *between* plies (uniform empty cell, 2 with p = 0.9 else 4); the last ply inserts the afterstate without a
spawn, matching `nn2`, which ends on `chance(..., 0)` — a post-spawn leaf would ask the net about a board it never saw. A full board
keeps the afterstate as leaf; no legal root move returns `null`. `first_move` is copied from the ply-0 direction (a test asserts
`canSlide`), randomness comes only from the caller's `std.Random` (a test replays 12 random boards twice), `depth` is ignored, and
`Policy.nnbeam` is registered so it reaches the server, the wasm `algo_count`/`algo_name` and the static UI. Wasm: routing `nnbeam`
through its own `nn.parse` arm pushed `choose`'s frame over the wasm stack (even `random` failed, since a frame is allocated on entry);
the three NN policies now share one `nn.parse` per call.

ReleaseFast, one run per policy, same seed and order (`zig build ranking -Doptimize=ReleaseFast -- 1 20 2000`, 3m47s):

| seed 2000 / 20 games | avg score | avg moves | ms/move |
|---|---|---|---|
| nn2 | 72,960.0 | 3,318.7 | 1.947 |
| nn | 63,486.0 | 2,911.5 | 0.200 |
| expectimax_tt | 46,744.8 | 2,267.9 | 0.695 |
| mcts | 29,310.6 | 1,523.3 | 1.001 |
| expectimax | 26,153.6 | 1,373.8 | 0.081 |
| **nnbeam** | **25,480.2** | **1,327.9** | **0.124** |
| ga | 22,189.8 | 1,205.3 | 0.078 |
| beam | 12,584.6 | 760.1 | 0.067 |

`nnbeam` is exactly 2.03× `beam` (25,480 vs 12,585) at 0.124 ms/move, so the sampled beam plus a learned leaf does lift the shallow
baseline, but it stays just below `expectimax` depth 2 and far below `nn`: three plies of width 8 with 2 spawns evaluate ~64 leaves
per move, each reached through one sampled spawn per gap, so the search commits to one spawn outcome instead of averaging it —
the structural reason a sampled beam trails 1-ply-plus-expectation. Kept as an experimental policy, not a default. Correction: the
first version of this section reported seed-1000 10-game numbers (23,875 / 28,493 / 16,513) from an implementation whose last ply
inserted a post-spawn child; those were dropped, and the test `nnbeam evaluates the afterstate before spawn at the final ply` pins the
rule at horizon 1. `src/web/ranking.json` not regenerated (the canonical 5 × 20 run costs ~5 min).

## n-step TD: worse than TD(0) at n = 4 (#84)

TD(0) trains each afterstate from the next afterstate's value, one move old. A finite n-step return
(`reward_t + … + reward_{t+n-1} + V(s_{t+n})`) propagates a terminal reward back n moves per update and stays online, unlike the
failed backward sweep (#33).

Opt-in `nn.Options.nstep` (0 = off, 1 = TD(0), n > 1 = n-step): `NStepWindow` holds the pending steps; each new step's `V` closes
the target of the step leaving the window (`sum of its n rewards + V`), and `nextFinish` at game over flushes the last
min(n, game length) steps with rewards alone (`V(terminal) = 0`). The trajectory matches TD(0) exactly (`n = 1` is byte-identical,
tested); other options are ignored; the weight format is unchanged. CLI variant `nstep` (n = 4).

20,000 games, training seed 1, ranges 2000..6000 × 20 games (same seeds for both nets), ReleaseFast:

| variant | lr | train moves | train time | 1-ply | + 1 spawn | 2-ply |
|---|---|---|---|---|---|---|
| base TD(0) | 0.003 | 13,346,693 | 145.0 s | 19,175 ± 895 | 30,918 ± 816 | 43,048 ± 1,549 |
| `nstep` (n = 4) | 0.003 | 10,150,588 | 100.6 s | 13,055 ± 641 | 23,755 ± 296 | 29,886 ± 679 |
| `nstep` (n = 4) | 0.00075 (lr/4) | 8,335,318 | 89.1 s | 9,019 ± 231 | 15,253 ± 415 | 20,351 ± 584 |

(expectimax depth 2 on the same seeds: 25,004 ± 1,108.)

At the normal lr n = 4 loses 6,120 on 1-ply (−32%) and 13,162 on 2-ply (−31%), far outside stderr, and lr/4 is worse again
(−53% / −42%) — so the n-step target is the problem, not the step size. The same game budget yields 24% fewer training moves: the
policy plays shorter games, so n-step training compounds its own regression (the faster wall time is that, not a gain). A state's
update lands n−1 moves after it was visited, against a net that has moved on, so the bootstrapped part is stale and the target scale
is n rewards — the same failure as the backward sweep (#33) and TD(λ) (#72): value-side tricks that lag or multiply the online update.
Not adopted; `nstep = 0` stays default. Un-tested: n = 2/3, other lr, a frozen-snapshot batch average of n-step targets with a
normalised target scale. One seed, one budget. Cost: 3 × 20,000 games (145 / 101 / 89 s) plus 4 policies × 5 ranges × 20 eval games.

## NN weights parsed once per thread, not once per move (#87)

`choose` re-parsed the embedded ~148 KB weight block into a `Net` on every move of every NN policy. Now a `threadlocal` cache parses
once per thread and each move passes a `*const Net`, so parallel ranking / HTTP / WASM keep one copy per thread with no shared
mutable state. The `parse_count` seam in `nn.zig` pins it (a fixed-seed nn/nn2 game parses exactly once); golden tests pin the moves.
Correctness: seed 1000 / 5 games identical before and after (nn2 71,880.0 / 3,267.2, nn 69,640.8 / 3,151.2, nnbeam 21,096.8 / 1,143.8,
nnmcts 12,864.8 / 763.4); `zig build test` and the wasm smoke (11 policies, 10 moves) pass on the rebased branch.

`latency_ms_per_move` from the #89 instrument:

| policy | before (b389ba5) | after | delta |
|---|---|---|---|
| nn2 | 1.8864 | 1.8658 | -1.1% |
| nn | 0.1995 | 0.1955 | -2.0% |
| nnbeam | 0.1233 | 0.1197 | -2.9% |
| nnmcts | 2.5574 | 2.5930 | +1.4% (noise) |

Seed 2000 / 10 games reproduces the direction (nn 0.1961 → 0.1947, nnbeam 0.1210 → 0.1190); same-code repeats span nn
0.1902-0.1947 and nnbeam 0.1175-0.1190, so every before run sits above every after run for those two, while nn2's -1.1% is inside the
band. The removed work is one 148 KB copy per move — the visible 1-3% for the fast policies; nn2's search dominates and hides it.
Adopted: byte-identical behaviour, and the enabling step for reusing a parsed net inside a search. `src/web/ranking.json` untouched.

## Search workspaces reused per thread and per game (#88)

`nn2`'s `ValueCache` (built inside every `Search`, i.e. every move) and `expectimax_tt`'s 8192-entry TT (allocated and cleared per
`bestMoveTT` call) are now reused workspaces: `nn.sharedValueCache()` and `ttWorkspace()` hand out one threadlocal workspace each
(lazy-cleared on first use), `nn.bestMoveWithCache` lets a caller own the cache, `nn.playWithStats` keeps one cache per game, and
`nnmcts` reuses `sharedValueCache()` across rollouts and moves. Entries validate the full board plus depth and kind (`ValueCache` keys
on the 64-bit board hash and drops on mismatch), so a warm workspace changes speed only.
Correctness: seed 1000 / 5 games identical before and after (nn2 71,880.0 / 3,267.2, expectimax_tt 51,376.0 / 2,426.2, nnmcts
12,864.8 / 763.4). Four tests cover fresh-vs-warm identity over 30 moves (nn) and 2×40 moves across two games (TT, also asserting one
shared workspace), plus slot-collision behaviour (a colliding entry is dropped, never returned). Wasm smoke passes (755,150 bytes,
11 policies).

| policy | before (3 runs, 8986c30) | after (2 runs, 3ac831d) | delta |
|---|---|---|---|
| nn2 | 1.8399-1.8668 | 1.7395-1.7427 | -5.5% |
| expectimax_tt | 0.6965-0.7058 | 0.6613-0.6620 | -5.0% |
| nnmcts | 2.5701-2.5920 | 2.5348-2.5362 | -1.4% |

Bands do not overlap for any of the three. Temporary counters (seed 1000, 200 moves): `nn2` with the shared cache hits 88.2%
(2,418,915 / 2,743,720) and evaluates 1,624.0 leaves/move vs 1,745.6 fresh (−7.0%, 324,805 vs 349,113 leaves); `expectimax_tt` probes
1,261,389 (6,306.9/move) vs 1,313,235 fresh (−3.9% expansions), hit rate 55.7% vs 54.5%. Memory moved from per-call stack to TLS:
TT 8192 × 32 B = 256 KiB/thread, `ValueCache` 2^13 × 16 B = 128 KiB/thread (16 KiB on wasm); the 128 KiB `@splat` reset and the
8,192-entry `valid = false` loop now run once per thread instead of once per move. nnmcts shares only the cache and gains least;
expectimax_tt gains from both the removed clear and cross-move hits. Adopted.

## Order penalty follows the game phase, looser after 4096 (#92)

#92 proposed tightening the snake-order penalty late, so the endgame builds the merge chain that reaches 8192. What shipped is the
mechanism, and the measurement inverted the hypothesis: `Weights.order_penalty_late` is used by `evaluateW` once the largest tile
reaches 4096 (level ≥ 12), defaulting to `order_penalty`, so pre-#92 behaviour is unchanged unless a weight sets it; `ga_weights`
keeps one gene for both phases.

expectimax_tt depth 3, 50 games per cell, seeds 1000-1049 (avg score / ≥4096 / ≥8192 / dead <2048):

| config (mid / late) | avg score | >=4096 | >=8192 | dead <2048 |
|---|---|---|---|---|
| A 30 / 30 (old baseline) | 37,985.2 | 9 | 1 | 10 |
| B 43.174 / 43.174 | 39,981.5 | 14 | 0 | 8 |
| 30 / 60 (tighten late) | 35,069.0 | 9 | 0 | 10 |
| 43.174 / 80 (tighten late) | 39,221.7 | 14 | 0 | 8 |
| 43.174 / 60 | 40,437.0 | 14 | 1 | 8 |
| **43.174 / 25 (loosen late, adopted)** | **42,230.7** | 14 | 2 | 8 |
| 43.174 / 10 | 39,996.6 | 14 | 0 | 8 |
| 43.174 / 0 | 37,956.9 | 16 | 0 | 8 |

Tightening lost to the constant in every variant; loosening won, best at 25. Seeds 2000-2049 confirm: 43.174/25 → 38,383.7 (≥4096 16)
vs A 38,025.2 (≥4096 13). Across both sets 43.174/25 averages 40,307 vs A 38,005 (+6.1%) with 30 vs 22 runs reaching 4096; 50-game
cells reproduce exactly. The 5-game `ranking` snapshot on seed 1000 moved the other way (expectimax 41,107 → 19,964, beam
14,369 → 12,329) but that is small-sample noise: at 50 games expectimax depth 2 is 24,297.7 (C5) vs 24,403.5 (A) on 1000-1049 and
25,385.7 vs 24,220.1 on 2000-2049, beam 12,346.7 vs 11,373.8, greedy 3,195.5 vs 3,109.8, mcts 30,709.7 both (evaluation-independent).
No weight-driven policy regresses at 50 games.

Adopted as `baseline = .{ .order_penalty = 43.174, .order_penalty_late = 25 }`. Reading: the mid-game wants the snake order enforced
(43.174 > 30, as the old GA weights found), but once the 4096 anchor is secured the penalty should relax — holding the chain rigidly
costs the merges that grow 4096 into 8192. The 8192 tail (2 runs vs 1) is suggestive, not conclusive at 100 games. Limits: one machine,
100 games per config; the 5-game ranking snapshots below are too small to compare weight sets; GA evolution is unchanged (one gene);
no sweep between 25 and 43.174.

## par for stateless variants (#99)

`trainBatch` hard-coded `trainGame`, so only the plain per-move variant could batch. It now delegates to `trainBatchOpts(.., opts)`,
which runs each game with `trainGameOpts(.., opts)`: same `net_start + (1/N) * Σ_i (net_after_i - net_start)` aggregation over
variant-trained per-game nets. `trainBatch` stays as the default-options wrapper, so the plain path and its checksum are unchanged.

- CLI: arg 6 `par` keeps its meaning; the new positional arg 10 `par` batches the variant named in arg 6:
  `zig build nn -Doptimize=ReleaseFast -- 20000 20 2000 0.003 - sym 30 /tmp/nnb/sym.bin 1 par`. Arg 10 was an unused trailing slot
  (any 10th positional forced the usage error), so every existing command line keeps its meaning. The log prints `variant=sym+par`.
- Works: `base`, `backward`, `replay`, `sym`, `symlam`, `nstep`, `resume` (the batch starts from the net loaded out of `weights_path`).
- Not supported: `priority`, `midgame`, `midmix` — their 1024-entry ring buffer is cross-game state shared by pointer and the batch mean
  would change their semantics, so the CLI prints usage and refuses; `trainBatchOpts` asserts the buffer is null.
- Reproducibility: `parallel training batch with variant opts matches a serial run of the same game seeds` runs 4-game batches with
  `symmetry` and with `replay_k = 4` on threads and compares byte-for-byte with the serial reconstruction over seeds 77..80; two CLI runs
  each of `sym` + `par` and `replay` + `par` wrote identical files. `zig build test` passes.
- Speedup (8 CPUs, batches of 8): `sym` 2,000 games 16.5 s → 2.7 s (**6.1×**); the #66 `resume` fine-tune +20,000 games lr 3e-4
  460 s → 90.9 s (**5.1×**), so #35's 5.7× carries over to the heavier variants.
- Does batching change the outcome? `resume` +20,000 lr 3e-4, training seed 1, the #97 `a2` recipe as `resume` + `par`: in-protocol
  (2000..6000) 42,736 vs serial 43,083, held-out (7000..10000) 43,388 vs 41,936 — within eval noise on both sets, so batching trades
  nothing measurable for ~5×. (Both stay below the committed 45,342 held-out, which is #97's overfit finding, not a batching effect.)

## Death reward learns moves-to-death, but the fragility penalty does not pay (#101)

Two pieces shipped. `nn` gains an opt-in `death` variant: per-move reward `-1/reward_scale` instead of the score delta, so
V ≈ −(moves to game over)/1000. Training uses the backward full-return sweep, not one-step TD — with −1 per move the TD target is
identical on every board and the net collapsed to a constant (observed, then fixed; the naive scale also blew up to NaN, hence the
`/reward_scale` unit). `evaluateW` gains `Weights.fragility` + `Weights.death_net`, adding `fragility * (0 - V)`; both default inert,
so every existing policy is bit-identical unless a caller opts in.

Probe (temporary harnesses, removed): 1k and 5k death games, then V vs true moves-left on expectimax_tt depth 3 games
(seeds 3000+). In-distribution (the death policy's own games) it works: pearson(V, ml) = −0.447 (1k) → −0.606 (5k). On real games it
does not: 0.023 (1k) / −0.001 (5k) overall, and inside every empties bucket |r| ≤ 0.12 with mixed signs. The ml ≤ 100 tail keeps the
signal: n = 2000, r = −0.230 overall, empties 1-6 → −0.137 / −0.030 / −0.216 / −0.056 / −0.197 / −0.496, terciles monotone. So V ranks
near-death boards and saturates OOD — exactly the training horizon.

A/B of the penalty (50 games × 2 seed sets, expectimax depth 2, death net trained 5k games):

| fragility | avg (1000-1049) | avg (2000-2049) | dead <2048 (both sets) |
|---|---|---|---|
| 0 (off) | 24,297.7 | 25,385.7 | 52/100 |
| 300 | 19,420.6 | 24,644.3 | 58/100 |
| 1000 | 26,354.1 | 25,614.8 | 50/100 |
| 3000 | 26,345.5 | 24,204.2 | 49/100 |

The λ = 1000 bump did not replicate: a paired run (same seeds, off vs on) over 200 games on fresh sets 1000/2000/3000/4000 gives
+2056.4 / +229.1 / −1306.3 / −1490.8, total −127.9 ± 1477.3, and deaths move the wrong way (93 → 104 of 200). Noise with a hint of harm.

Not adopted: `fragility` stays an opt-in field (tested, default 0), nothing sets it, committed weights unchanged; the death variant
works as advertised within its horizon and stays as `nn … death`. The tail correlation (r ≈ −0.23..−0.50 at ml ≤ 100) is real but too
thin to rank mid-game moves, and OOD saturation makes the term nearly constant across candidate boards. A usable fragility signal
needs training on the real policy's game lengths, not on self-play deaths. Limits: one machine; 4 λ × 100 games plus a 200-game paired
run; the ml ≤ 100 cut is post-hoc; death nets trained only 1k/5k games; the A/B plays expectimax depth 2, not nn/nn2.

## 楽観的初期化 (OI) の検証 (#107, 2026-10-28)

Guei et al. 2021 の楽観的初期化を `nn` の TD(0) afterstate 学習に移植し、`base` と同条件で比べた。**この MLP 構成では不採用**。

`nn.scaleInit(net, k)` で初期重み (w1/w2/w3) を k 倍してから学習する。variant `oi` (k=4) と `oi16` (k=16)。既定経路と committed
weights は不変。出力バイアス `b3` を持ち上げる方式は採らなかった: 定数を足しても全 afterstate が同じだけずれるので argmax が
変わらず、学習者に見えるデータも変化しない（no-op）。

`zig build nn -Doptimize=ReleaseFast -- <games> 10 2000 0.003 2 <variant> 30 <tmp weights> <train_seed> par`。
訓練 4k / 20k / 100k / 400k、train_seed 1 と 2、lr 0.003（既存の線形減衰）。評価は seed 2000.. の 20 局 × 2 レンジ、
`nn 2-ply (deep)`。

| 訓練ゲーム数 | base seed1 | base seed2 | oi (×4) seed1 | oi (×4) seed2 | oi16 (×16) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 12,151 | 11,719 | 6,841 | 7,750 | 10,333 |
| 20,000 | 21,279 | 15,212 | 8,813 | 13,069 | 10,333 |
| 100,000 | 30,145 | 25,669 | 14,113 | 11,069 | 10,333 |
| 400,000 | 76,977 | — | 26,952 | — | 10,333 |

expectimax depth 2 は同じ評価 seed で 36,410（base は 100k で追い抜く）。

- **×16 は発散する。** 保存重みの最大絶対値 1e+291、NaN が 4,374/18,561。NaN で比較が常に偽になり手の選択が固定されるため、
  訓練ゲーム数も train_seed も変えて同じスコア (10,333) になる。1-ply と 1-spawn lookahead も同値で、価値関数が定数に潰れた。
- **×4 は発散しないが学習が大幅に遅い。** 100k で base の 1/2、400k でも 27.0k 対 77.0k。曲線は上昇中なので最終性能が
  並ぶ可能性は残るが、「少ないゲームで同じスコア」という OI の主張は逆方向に出た。
- OI の効果は「初期値の分散を上げて自己対戦を促す」ことに尽きるが、この MLP は既定のランダム初期化ですでに分散を持ち、
  スケールを上げると TD(0) の更新が不安定になるだけだった。

残作業: **MS-TD（段階別評価）は未着手**（空きマス数などの段階ごとにパラメータ集合を持ち、重みファイル形式と `Cache`/`train` の
変更を伴う。「学習が遅くなる」報告 (Matsuzaki 2017) があるため別 issue で設計から）。→ 下の節で実装・測定した。

## n-tuple の systematic パターン集合 (#106, 2026-10-29)

6-tuple を 6 本（`{0,1,2,3,4,5}`, `{0,1,2,4,5,6}`, `{0,1,2,5,6,7}`, `{0,1,4,5,6,9}`, `{0,1,5,6,9,10}`, `{0,4,5,9,10,14}`）使っていたが、
Szubert & Jaśkowski の systematic な集合ではなく、文献の 1M ゲーム結果 (1-ply 100,178) には遠く及ばない。足りない要因が
パターン集合か学習率かを切り分けるため、まず学習率だけを掃引した（既存 6 パターン、1M ゲーム、seed 1、20 局 × seed 2000）:

| lr | 1-ply | +1 spawn | depth 2 |
| ---: | ---: | ---: | ---: |
| 0.01 | 8,831.8 | 17,093.4 | 30,750.4 |
| 0.0025 | 6,953.4 | 16,435.0 | 25,763.4 |

低い学習率の方が悪い。文献の α=0.0025 は 2 段階 (afterstate) TD とセットの値で、そのまま持ってきても効かない。**パターン集合が
本質**と判断して次を実装した。

2x3 矩形の対称軌道を列挙すると 12 位置は 2 軌道に分かれる: 8 位置の軌道（既存 `{0,1,2,4,5,6}` が代表）と 4 位置の軌道
（中央寄り）→ `{4,5,6,8,9,10}`。`indices` が 8 対称変換の最小を取る実装なので同一軌道の別位置は同じ表の重複になり、
**追加は 1 本だけ**で 7 本（`.wide`）が実質的な上限。`Set = .light | .full | .wide` を追加し、既存の `ntuple_weights.bin`
（6 本）は `.full` としてそのままロードできる。

| set | パターン数 | entries | raw |
| --- | ---: | ---: | ---: |
| `.light` | 5 | 14,253,888 | 54.4 MiB |
| `.full` | 6 | 17,104,896 | 65.3 MiB |
| `.wide` | 7 | 33,882,112 | 129.3 MiB |

7 本目で entries が 2 倍になるのは中央の 6-tuple の組み合わせ数が多いため。`gzip -9` で 2,963,242 B (2.9 MB) まで縮むが、
static 配信で 1 MB 未満に収めるには量子化が要る。

| 学習 | games | lr | train seed | 1-ply | +1 spawn | depth 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full (6 本) | 1M | 0.01 | 1 | 8,831.8 | 17,093.4 | 30,750.4 |
| wide (7 本) | 1M | 0.01 | 1 | 13,795.0 | 22,773.8 | **39,344.0** |
| wide | 5M | 0.01 | 1 | 15,777.6 | 27,567.4 | 50,103.2 |
| wide | 5M | 0.01 | 2 | 18,788.8 | — | 45,586.4 |
| wide | 5M | 0.02 | 1 | 17,547.4 | — | **50,399.6** |
| wide | 5M | 0.0025 | 1 | 14,576.6 | — | 34,692.8 |
| wide | 5M | 0.01 | 3 | 17,347.0 | — | 46,434.4 |
| wide | 10M | 0.01 | 1 | 20,013.8 | — | **51,950.6** |

（expectimax depth 2 は同じ評価 seed で 36,410。）

- **パターン 1 本の追加で 1M ゲームの depth 2 が 30,750 → 39,344 (+28%)**、同じ計算量で expectimax depth 2 を超える。
  学習率の掃引より効果が大きい。5M で 50,103 (+27%) とまだ頭打ちが見えない。
- 学習率は 0.01〜0.02 が良く 0.0025 は明確に悪い (34,693)。文献の α はパターン集合とセットで意味を持つ値。
- seed 差は 5M で 50,103 対 45,586 (±5%) あり、この規模の比較は複数 seed が要る。depth 2 の評価では 1 ゲーム 2,400 手超。
  8192 到達はまだ出ていない。
- 学習時間は 1M で 554 s、5M で 4,197 s（4 並列時の実測、単独なら ~2,000 s）。5M→10M では depth 2 が 47,374（3 seed 平均）→
  51,951 で +10%、1-ply は 17,304 → 20,014 で +16% と鈍化し、depth 2 は 50k 前後で頭打ちが見え始めた（9,300 s で 8192 到達も無し）。

残作業: `algo=ntuple` の API / WASM 接続はしていない（wide は 129 MiB で、同梱には量子化と 1-ply 運用が前提。`nn2` の 72,205 に
まだ届かないため、接続は頭打ちになってから判断する）。次に効かせるならパターン追加（`.wide` が 7 本で上限）ではなく、
量子化して 2-ply を安く回すか、afterstate の 2 段階 TD に切り替えるか。

## expectimax_id の統計 (#104, 2026-10-30)

`docs/evalab.md` の反復深化の節は 50 局（5 × 10）だったので標本を増やした（seed 9000）。

| policy | 予算 | 局数 | avg score | avg moves | best | 到達深さ | games/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| expectimax（重み付き, depth 3） | — | 200 | 52,735.7 | 2,528.6 | 8192 | 3 | 0.18 |
| expectimax_id | 2 ms | 100 | **75,202.3** | 3,429.3 | 8192 | 8（上限） | 0.07 |

depth 3 は `zig build evalab -- "baseline" 4 50 3 9000`、id は `zig build solve -Doptimize=ReleaseFast -- 10 10 3 9000 expectimax_id`
（予算は `solver.zig` の `id_budget_ms`）。**+43%** で、50 局のときの +34%（1 ms）と整合する。
注意: `baseline` は `#117` で `.monotonic = 32` を採用済み（`ai/solver/solver.zig:52`）なので、`monotonic=32` を明示しても
`baseline` と同じ結果になる（no-op）。
## MS-TD（段階別評価）の検証 (#107, 2026-10-30)

段 = afterstate の空きマス数で 7 分割（`0..2`, `3..4`, `5..6`, `7..8`, `9..10`, `11..12`, `13..16`）。段ごとに独立した MLP を持ち、
TD(0) の更新は遷移先 afterstate の段のネットだけに当てる。探索は `nn.Value = union(enum) { single: *const Net, staged: *const Staged }`
を通して透過に使えるので、1-ply / 2-ply の探索コードは共有のまま staged 価値でも動く。重みファイルは専用 magic を持ち、
既存の単一ネット形式はそのままロードできる。

学習 `zig build nn -Doptimize=ReleaseFast -- <games> 10 2000 0.003 2 {base,mstd} 30 /tmp/w.bin 1`、評価は 20 局
（10 局 × 2 レンジ、seed 2000 から）で全 variant が同一 seed。`par` は使わない。

| 訓練 | 1-ply | +1 spawn | 2-ply | 学習時間 |
| --- | ---: | ---: | ---: | ---: |
| base 100k | 44,901 | 69,546 | 87,824 | 1,064 s |
| mstd 100k | 47,427 | 73,045 | 89,079 | 1,414 s |
| mstd 400k | **2,288** | 2,288 | **10,333** | 1,447 s |

（expectimax depth 2 は同じ評価 seed で 36,410。）

- **100k では base と同等**（89.1k 対 87.8k、stderr ±4.9k / ±1.1k）。段を分けた容量増はこの規模では誤差に埋もれる。
- **400k では崩壊する。** 1-ply 2,288、2-ply 10,333。学習ログの総手数は 147.6M = 369 手/ゲーム（100k では 143.1M = 1,431 手/ゲーム）
  なので、100k 以降に方策が短手数に落ち、以降の自己対戦が学習信号を失っている。段の境界をまたぐブートストラップ（γ=1、報酬は
  終端のみ）は段ごとに独立した価値スケールを持つため、段間の整合が崩れると一気に発散しやすい。`lr * (1 - 0.9 * frac)` の減衰でも
  抑えられなかった。
- 対策案（未検証）: 段の境界をまたぐとき目標を切り離す（段内ブートストラップに限定）、段ごとに学習率・γ を分ける。ただし 100k で
  利得が見えていないので、この MLP では追う価値が薄い。

**結論: この MLP + TD(0) の構成では MS-TD は採用しない**（100k で同等、400k で不安定化）。実装は variant `mstd` として残す。

## 副作用として判明: `par` バッチ学習は 3 倍遅い (2026-10-30)

MS-TD の比較用に `par` 無しの base を回したところ、同じ 100k ゲーム・lr 0.003・seed 1・同一評価 seed で大きな差が出た。

| variant | 1-ply | +1 spawn | 2-ply | 学習時間 |
| --- | ---: | ---: | ---: | ---: |
| base + `par` | 8,832 | 17,093 | 30,145 | 187 s |
| base（par なし） | 44,901 | 69,546 | 87,824 | 1,064 s |

`par` は 8 ゲームぶんの勾配を平均し norm clip して 1 ステップにするので、1 ゲームあたりの実効学習率がおよそ 1/8 になる。
**nn の学習は既定で `par` を使わない（または lr をバッチ数倍にする）**のが正しく、これまでの nn 系の計測（OI の A/B など）は
par 前提だったため絶対値が控えめに出ている（同一条件どうしの相対比較はそのまま有効）。速度は 187 s 対 1,064 s（5.7 倍）なので、
速度が要る場面では lr を上げた par を使う選択肢が残る（未検証）。

## n-tuple 表の量子化と `algo=ntuple` の接続 (#129, 2026-10-30)

`.wide` は 33,882,112 entries × f32 = 129.3 MiB でそのままでは同梱できないので、int16 に量子化して 64.6 MiB にし、
`solver.Policy.ntuple` として API から使えるようにした。

- `ai/solver/ntuple.zig` の `Quantized`: int16 本体 + パターンごとのスケール（f64 × 7）。`q = round(w / scale)`、
  `scale = max|w| / 32767`（表ごと）、復元 `w ≈ q * scale`。実際のステップはパターンあたり 1.7e-4（値域 ±6 程度なので丸め誤差は無視できる）。
- ファイルは magic `2048-NQ\0` + version + endian + パターン数 + 表長 + スケール + i16 本体（f32 形式 `2048-NT\0` も読める）。
- 変換は `zig build ntuple-quant -- <in.bin> <out.q16.bin>`。`zig build ntuple` も出力パスが `.q16.bin` で終われば量子化して保存する。

精度（10M ゲーム wide 表、20 局 seed 2000、量子化表を f32 に戻して同じ評価コードで測定）:

| 表 | 1-ply | +1 spawn | depth 2 |
| --- | ---: | ---: | ---: |
| f32（129.3 MiB） | 20,013.8 | 32,243.4 | 51,950.6 |
| int16（64.6 MiB） | 20,060.8 | 28,912.0 | 53,592.2（8192 到達） |

差は 20 局のばらつき（±10%）に埋もれる。**量子化による劣化は観測できない。**

接続: `Policy.ntuple` を enum の末尾に追加し、`solver.choose` は `ntuple.bestMoveQuantized`（1-ply）を呼ぶ。表は**遅延ロード**
（初めて選ばれたとき、スレッドごとに 1 回だけ `ai/solver/ntuple_wide_q16.bin` を `std.heap.page_allocator` に読む）。
`/api/solve?algo=ntuple` は表が無ければ 503 と理由を返す（`solver.ntupleAvailable()`）。WASM はファイルを読めないので
`src/wasm.zig` の `algo_count()` が `-1` して一覧に出さない（enum の末尾に置いたのはこのため）。`ranking.zig` の既定リストには
入れていない（64.6 MiB を CI/計測で読ませない）。

限界: 1-ply のみ（`chance` / `deep` は solver 側から未接続）。1-ply で約 20,000 なので `nn2`（72,205）には遠く、`ranking.json` にも
入れていない。64.6 MiB を git 管理している（既存 `ntuple_weights.bin` 68.4 MiB と合わせて約 133 MiB）。

### 副産物: WASM ビルドが main で壊れていた

`#104` の `clockNow()` が `std.Io.Threaded.global_single_threaded.io()` を呼ぶため、wasm32-freestanding では `std.Io.Threaded` の
`getrandom` / `IOV_MAX` 解決に失敗して `zig build wasm` が通らなくなっていた（#104 の PR 以降、誰も wasm をビルドしていなかった）。
`clockNow` を freestanding 用のスタブ（固定タイムスタンプを返す）に分岐させて修復した。当初ここには「その場合 `expectimax_id` は
深さ 2 で止まる」と書いていたが**間違いだった**: スタブは 0 を返すので `elapsedMs()` が常に 0 になり、
`while (... elapsedMs(start) < budget_ms)` が常に真 → `id_max_depth = 8` まで深化して 1 手 80 s 以上かかっていた（#145）。
いまは `shouldDeepen()` が「時計が進むターゲット」を条件に入れているので、wasm では `id_min_depth = 2` に固定される。

## n-tuple の TD 目標: afterstate + max backup (#131, 2026-10-31)

現行の目標は「実際に選んだ手の次の afterstate の価値」＝on-policy なサンプル目標。文献（Szubert ら）の **max backup**
（出現後の盤面で `r + max_a V(afterstate(s', a))`）に変えて、同じ総ゲーム数で比較した。

`ntuple.Target = enum { on_policy, max_backup }`、`trainGameWith(net, rng, lr, mode, target)`（`trainGame` は
`trainGameWith(..., .on_policy)` のままで挙動不変。同じ seed で同じ表になることをテストで固定）。`.max_backup` の目標は
`p.reward + bestAfterValue(net, state)`（`state` は出現後の盤面）。variant 名 `maxb` / `maxbchance` / `maxbdeep`（`.wide`）。

20 局、評価 seed 2000、lr 0.01、`.wide`:

| 学習 | 1-ply | depth 2 | 学習時間 |
| --- | ---: | ---: | ---: |
| on-policy 1M, seed 1 | 13,795.0 | 39,344.0 | 554 s |
| on-policy 1M, seed 2 | 14,097.8 | 41,389.2 | 613 s |
| maxb 1M, seed 1 | **19,347.4** | 43,102.0 | 720 s |
| maxb 1M, seed 2 | 13,607.4 | 37,849.2 | 758 s |
| on-policy 5M, seed 1 | 15,777.6 | 50,103.2 | 4,197 s |
| **maxb 5M, seed 1** | **17,567.6** | **52,953.4** | 6,436 s |

1M の平均は 1-ply 13,946 → 16,477（+18%）、depth 2 40,367 → 40,476（±0%）。5M の同一 seed 比較は 1-ply +11%、depth 2 +5.7%
（seed 間のばらつき ±5% と同程度）。学習は 1.2〜1.5 倍遅い（`bestAfterValue` が 1 手あたり 4 回の表引きを足し、ゲームも長くなる）。

- **1-ply の価値は明確に良くなる**: サンプルされた手ではなく最善手の価値で更新するので、表が「今の方策」より一歩先を評価する。
- **2-ply 探索の利得は縮む**（maxb 5M は 52,953 / 17,568 = 3.0 倍、on-policy は 50,103 / 15,778 = 3.2 倍）。価値自体が先読みを
  含むぶん、追加の探索で得られるものが減る。
- 合計では depth 2 で +5.7% だが seed のばらつきに埋もれる。**既定の学習目標は変えない**（`maxb` 系は variant として残す）。
  学習時間あたりでは on-policy が有利。

`zig build ntuple -Doptimize=ReleaseFast -- 5000000 20 2000 0.01 maxb /tmp/table.bin 1`

## 既定 nn 重みの学習レシピ修正 (#133, 2026-10-31)

`#107` で `par` が実効学習率を約 1/8 に薄めると分かった（同一 100k・lr 0.003 で `par` あり 30,145 / なし 87,824）ので、
**`par` なしで 100k 学習した `nn`** を `expectimax_id` と同じプロトコル（100 局 = 10 ゲーム × 10 seed レンジ、seed 9000–9009、2-ply）
で測り、既定重みと比べた。

| 重み | 1-ply | 2-ply | avg moves | 出典 |
| --- | ---: | ---: | ---: | --- |
| 既定 `nn_weights.bin`（200k, 旧レシピ） | 41,611 ± 2,201 | **72,397 ± 832** | 3,282.6 | 再測 |
| 100k / par なし / train seed 1 | 36,562 ± 2,198 | **86,864 ± 2,503** | 3,865.8 | 本節 |
| 100k / par なし / train seed 2 | 39,711 ± 1,895 | **93,852 ± 3,173** | 4,119.0 | 本節 |
| `expectimax_id` 2 ms（#104） | — | 75,202 | 3,429.3 | #104 |
| `expectimax` depth 2（手作り評価、同条件） | — | 34,000 ± 1,616 | 1,745.1 | 再測 |

別の評価 seed（9100–9109）での追試: train seed 2 = 89,622 ± 1,674、train seed 1 = 81,540 ± 2,449。seed 2 が両方の評価で上なので採用。
2 seed 平均 **90,358**。

- **既定の `nn` / `nn2` は 2-ply で 90k 前後**になり `expectimax_id`（75,202）を上回り、しかも 0.57 games/s で 8 倍速い。
- 既定重みが悪いのは `par` ではなく**学習ゲーム数**。100k がこの recipe のピークで、400k まで回すと 73,007 に劣化する
  （自己対戦が短くなり学習信号が減る）。さらに延ばすなら lr 減衰か早期終了が要る。
- 評価は 2-ply（`nn.deepMove`）で leaves/move ≈ 1,040、0.41 ms/手。1-ply は 36k〜42k で伸びない。
- golden テストは 1 局だけなので `nn`（1-ply）の golden は 70,364 → 32,380 と下がったが、母集団の 1-ply は 41,611 → 39,711 でほぼ同等。
  **1 局の golden で優劣を判断しない**（`nn2` の golden は 73,964 → 77,164 に上がっている）。

再現: `zig build nn -Doptimize=ReleaseFast -- 100000 10 9000 0.003 10 base 30 ai/solver/nn_weights.bin 2`
（#452 以降は同梱 net への書き込みなので `GAME2048_ALLOW_SHIPPED_WRITE=1` が要る）

## nn の学習を 100k より延ばせるか (#135, 2026-10-31)

`#133` で 100k / `par` なしが既定になったが、`ai/solver/nn_main.zig:220` を見ると**`par` なしの経路には既に線形減衰
（`lr * (1 - 0.9 * frac)`、100% → 10%）が入っている**。したがって「減衰なしで延ばすと劣化する」ではなく「減衰させても延ばすと
劣化する」が正しく、残るノブは減衰の形と fine tuning だった。train seed 3 で統一、評価は 100 ゲーム（10 × 10 レンジ、seed 9000–9009、2-ply）。

| 学習 | 1-ply | 2-ply | 学習時間 |
| --- | ---: | ---: | ---: |
| 100k / lr 0.003（減衰 0.003 → 0.0003、対照） | 36,743 ± 1,489 | **81,296 ± 1,986** | 1,229 s |
| 200k / lr 0.003（減衰を 200k に引き伸ばす） | 39,633 ± 1,998 | **70,210 ± 1,213** | 2,677 s |
| 100k から +100k / lr 0.001（0.001 → 0.0001 で fine tuning） | 45,662 ± 2,285 | **74,841 ± 476** | 1,800 s |

- **100k がこの recipe の最適点**。減衰を引き伸ばして 200k 回すと −14%、低 lr で追化学習すると −8%。
- fine tuning は **1-ply を大きく上げる**（36,743 → 45,662, +24%）が **2-ply は下げる**。低 lr で追い込むと価値が「今の方策の
  先読み」に寄り、探索の上乗せが効かなくなる。1-ply だけを見て採用判断すると罠になる。
- 100k の train seed 間のばらつきは大きい（seed 1 = 86,864 / seed 2 = 93,852 / seed 3 = 81,296、平均 87,337 ± 6,300）。
  #133 で出荷した seed 2 の 93,852 は**上振れの側**なので、「既定 nn は 90k」は 1 seed の値であって期待値ではない。
  母集団としては 85k 前後と見るのが妥当。
- seed を選んで出荷している以上、この種の数値には選択バイアスが乗る。新しい候補を比べる時は同一 train seed で並べること。

## ranking 表の再生成と速度列（#136）

`src/web/ranking.json` は 2026-10-26 の生成物で、`latency_ms_per_move` / `games_per_sec` を出す前の形式だった。プレビューの表に
速度が無く、スコアも #133 出荷前（nn2 が 72,397）だった。`zig build ranking -Doptimize=ReleaseFast -- 5 20 1000`（5 run × 20 ゲーム、
seed 1000）で作り直し、UI の表に games/s と ms/move の列を足した。生成物を `src/web/ranking.json` に置いたら**ビルドし直す**必要が
ある（`src/server.zig` が `@embedFile` している）。

| policy | depth | avg score | best tile | ms/move | games/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| nn2 | 2 | 82,772 | 8192 | 3.15 | 0.42 |
| nn | 0 | 69,717 | 8192 | 0.31 | 4.8 |
| expectimax_tt | 0 (内部 depth 3) | 55,636 | 8192 | 1.57 | 1.1 |
| expectimax | 2 | 33,218 | 4096 | 0.19 | 15 |
| mcts | 0 | 29,722 | 4096 | 1.67 | 1.8 |
| ga | 2 | 24,046 | 4096 | 0.23 | 16 |
| nnbeam | 0 | 21,048 | 4096 | 0.18 | 25 |
| beam | 0 | 20,440 | 2048 | 0.15 | 28 |
| nnmcts | 0 | 17,037 | 2048 | 4.72 | 1.0 |
| greedy | 0 | 7,789 | 1024 | 0.0007 | 9,891 |
| random | 0 | 1,062 | 512 | 0.0005 | 61,275 |

計測中は nn3 のベンチマークが 2 コアを占有していたので絶対速度は低め。表の中では同条件なので順序
（nn2 ≪ nn ≪ expectimax_tt ≪ expectimax）は信用できる。nn2 は 1 手 3.2 ms（expectimax の 17 倍遅い）でスコアは 2.4 倍。
速度なら nn、強さなら nn2。

## WASM 版はモデル選択をやめて nn2 固定（#143）

（方針は #152 で `nn3` に、速度は「常に最大」から select に変えた。以下の実測値はその時点のもの。）静的版は 13 方針と速度の
ドロップダウンを出していたが、ブラウザで選ばせる意味が薄いので外した。実測（同マシン、V8 上の wasm、1 手あたり、終盤盤面、
depth 2、単一スレッド）:

| policy | ms/move | native avg score |
| --- | ---: | ---: |
| `random` | 0.001 | 1,062 |
| `greedy` | 0.003 | 7,789 |
| `nn` | 0.13 | 69,717 |
| `nnbeam` | 0.12 | 21,048 |
| `ga` | 0.18 | 24,046 |
| `expectimax` | 0.37 | 33,218 |
| `beam` | 0.49 | 20,440 |
| `nn2` | 1.28 | 82,772 |
| `mcts` | 2.63 | 29,722 |
| `nnmcts` | 9.92 | 17,037 |
| `nn3` | 22.9 | 116,205 |
| `expectimax_id` | 深化が止まらず実質無限（下記） | 75,202 |
| `ntuple` | 同梱不可（表 64.6 MiB） | 20,014 |

- **`nn2` 固定**（1 手 1.3 ms で、自動再生でも 1 フレーム 8 ms に収まる）。速度優先なら `nn`、強さ優先なら `nn3`（22.9 ms /
  116,205）だが `nn3` はメインスレッドを掴むので既定にしない（#152 で既定に戻した。22.9 ms は終盤だけの値で序盤は 0.3〜0.4 s）。
- 方針は **index ではなく名前で解決**する（`algo_name` を走査して `"nn2"` を探し、無ければ `expectimax`）。`Policy` の並びが
  変わったときに黙って別の方針になるのを防ぐ。
- 自動再生は `requestAnimationFrame` ごとに 8 ms ぶん解いて返す。以前の "max (no delay)" は `while` で 1 ゲームを同期実行して
  いたのでタブが固まった。
- **`expectimax_id` はブラウザで壊れている**: freestanding の `clockNow` が常に 0 なので時間予算が効かず、`id_max_depth = 8` まで
  深化する。以前の記述（「深さ 2 で止まる」）は実装と食い違っていた。選択肢から外したので実害は無いが、WASM で出すなら時計か
  ノード上限が要る。
- WASM の制約（実測）: モジュール 763,545 B、初期メモリ 2.44 MiB（`memory.grow` 無し）、スタック 1 MiB、TT 640 KiB + `cached_net`
  148 KB が bss。スレッドは使わない。

## 静的版を nn3 に戻し、再生速度を選べるようにした（#152）

（#154 で方針 select が戻り、同梱は `nn2` と `nn3` の 2 つになった。以下の「方針は固定」「smoke test は `SOLVER_NAME` を見る」は
#152 時点の記録。）最大速度では 1 秒に何十手も進んで目で追えないので、既定を `nn3`（native 116,205、`nn2` は 82,772）にし、
自動再生の速度を select で選べるようにした（当初 `max` / 250 ms / 500 ms / 1 s / 2 s、既定 `max`。1 秒以上は使わないので #154 で
1 s / 2 s を外した）。

wasm（ReleaseFast、V8）での 1 手あたり。`nn3` のコストは盤面に強く依存し、#143 の 22.9 ms は終盤だけの値:

| 局面 | 手数 | `nn2` | `nn3` |
| --- | ---: | ---: | ---: |
| 開始直後 | 0 | 14 ms | 270 ms |
| 256 タイル | 250 | 9 ms | 390 ms |
| 2048 タイル | 1,000 | 9 ms | 400 ms |
| 4096 タイル | 2,500 | — | 4 ms |
| 4096 タイル（約 3,500 手） | 3,500 | — | 80 ms |

序盤は空きマスが多く分岐が最大なので 0.3〜0.4 s、詰まると 10 ms 前後。1 ゲーム 4,000 手前後なので `nn3` の自動再生は数分〜十数分。

- 速度は「1 手あたりの待ち時間」。`max` は 1 フレーム 8 ms の予算で回すが、`nn3` は 1 手で予算を超えるので実質 1 フレーム 1 手。
- 待ち時間は *solve が返ってから* 測り直す（solve 自体が 0.3 s の手に 250 ms を上乗せして 2 倍遅くしないため）。
- `nn3` の深さは `nn.bestMove(net, state, .deep3)` で固定なので、`solve` の depth はフォールバック（`expectimax`）用。
- 自動再生のループは 1 本だけ。`stopAuto` が保留中の `requestAnimationFrame` を `cancelAnimationFrame` するので、停止→開始が
  1 タスク内で起きても 2 本目が生まれない（nn3 の solve が 0.3 s 固まる間に押されると起きていた）。
- 速度の `<select>` にフォーカスがあるときは矢印キーを盤面に使わない（以前は select の上下キーが `preventDefault` されて手になった。
  サーバー版の `src/web/index.html` も同じ）。
- `scripts/wasm-smoke.mjs` は「静的版の方針が wasm に載っている」ことを検査する。当時はページ側の定数 `SOLVER_NAME` を見ていたが、
  #154 でページは方針名をモジュールから取るようになり、検査は同梱一覧と既定（`DEFAULT_POLICY`）の突き合わせに置き換わった。

## 同梱する方針を設定ファイルで決め、nn2 / nn3 の 2 択にした（#154）

#143 で 13 方針のドロップダウンを外したが、#152 で `nn3` を既定にすると「速すぎて何が起きているか分からない」局面が出たので
方針 select を戻した。13 方針を全部載せる理由は無いので、**同梱する方針はコードではなく設定ファイル** `wasm.policies` に持たせた
（1 行 1 名、`#` 以降はコメント）。既定は `nn2` と `nn3`。

- `build.zig` が `@embedFile("wasm.policies")` でそのまま `options` モジュールに渡し、`src/wasm.zig` が comptime で解析する。
  未知の名前・重複・n-tuple 表が要る `ntuple` はビルドエラー。ファイルを編集すると wasm が再ビルドされる。
- 同梱した方針だけをリンクするため、`solver.choose` を `chooseOne(comptime policy, ...)` に分け、`solve` は
  `inline 0...policies.len - 1` でインデックスごとに定数方針を渡す。実行時の `switch (policy)` は全アームをリンクしてしまう。
- ABI の `algo` は「モジュールに入れた順」の index になった。`Policy` の並びは ABI ではなくなり、`wasm_policy_count`
  （"表が要る方針は最後" を強制する仕掛け）は消した。
- ページの方針 select は `algo_count()` / `algo_name()` から組み立て、選んだ方針の**測った平均スコアと 1 手の時間**を
  `algo_score()` / `algo_speed()`（`policy_info` の `score` と `speed`）で select の下に出す。実装の説明（`description`）は
  ページには長すぎるので出さない（#155 の指摘）。`speed` はブラウザ実測（V8 on wasm）で native の ms/move とは別物なので、
  測っていない方針は空にしページはスコアだけを出す。ページが自分で持つ方針名は既定を指す `DEFAULT_POLICY = "nn3"` の 1 つだけで、
  同梱していない方針は選べず、UI とモジュールの一覧はずれない（既定が同梱に無いときだけ最後のエントリに落ちる）。
- `scripts/wasm-smoke.mjs` は `wasm.policies` を読み、モジュールの一覧が名前も順序も一致すること、各エントリに説明があること、
  ビルド済み HTML が `algo_count()` で一覧を作っていること、その `DEFAULT_POLICY` が同梱一覧に含まれることを検査する
  （最後は、既定を `wasm.policies` から外したときにページが黙って別の方針になるのを防ぐ）。`scripts/deploy-pages.sh` は
  デプロイログに同梱方針を出す（インラインコメントは落とす。`--skip-smoke` のときは「モジュールと設定ファイルの突き合わせを
  していない」と警告する）。

サイズの実測（ReleaseFast、`zig build wasm`、`wc -c`）:

| 同梱した方針 | バイト |
| --- | ---: |
| 13 方針すべて（#152 まで） | 764,897 |
| `nn2` + `nn3`（既定） | 701,728（説明文をページに出さなくして -298 B、`speed` で +142 B） |
| `nn3` のみ | 701,167 |
| `nn2` のみ | 701,107 |
| NN 以外の 8 方針 | 591,768 |
| `random` のみ（床） | 529,463 |

13 → 2 で 63 KB（8%）しか減らない。`nn2` と `nn3` は同じ net と探索コードを共有していて、2 つ目は 700 B しか増えないため。
方針を削る効果はここで頭打ちになる。

### レビューで見つかって直したこと（#154）

- `solve(algo, depth)` の `depth` を捨てていた。同梱が `nn2`/`nn3` の間は害が無い（両方とも深さ固定）が、`wasm.policies` に
  `expectimax` か `ga` を足すと `depth = 0` が `chanceValueW` で `0 - 1` の u8 ラップで 255 手になり、タブも smoke テストも
  戻ってこない。`depth` を通し、`0` は `policy_info` の既定深さ（`expectimax`/`ga` は 2）を使う、という `expectimax_id` と同じ
  約束にした。`expectimax` を足したビルドで `solve(0, 0)` が 1 手で返ることを確認済み。
- パーサが `nn2#コメント` の名前を捨てていた（`#` の分岐が区切りの処理より先にあった）。区切りとコメントの前で必ず名前を
  確定させ、先頭 BOM も読み飛ばし、`found[32]` の上限も `@compileError` にした。
- smoke テストの 2 s 上限は呼び出しが返ってからしか見ないのでハングを検出できなかった（#143/#145 の保護は実は「depth 引数」）。
  方針ごとに `--solve-one` の子プロセスで回し、5 s で `spawnSync` が kill するようにした。
- `src/wasm.zig` の `depth` ABI 説明と `expectimax_id` の説明（「既定の40ms」→ 実際は `id_budget_ms`）が実装とずれていた。
- 内訳（既定ビルド）: code 11,787 B / data 689,801 B。data の大半は `src/core.zig` の `row_table`（`[65536]RowEntry` = 512 KiB）。
  次にサイズを削るならここ（`RowEntry` は 8 B。score を半分にして u32 に詰めれば 256 KiB 減る）で、方針を削っても効かない。
## 学習の両側を 2-ply に揃える（#158）

評価を 1-ply で学習し探索で 2-ply を使うと、学習目標（サンプルされた手の価値）と方策（最善手）がずれる。
`Options.teacher`（`pickTeacher`）と `Options.target`（`tdBootstrap` の分岐）で両側を独立に切り替えられるようにした。

| セル | 目標 | 手を選ぶ基準 |
| --- | --- | --- |
| `base`（対照） | `reward + V(next afterstate)` | 1-ply argmax |
| `t` | `search2`（2-ply 探索値） | 1-ply |
| `p` | TD | `.deep` |
| `tp` | `search2` | `.deep` |

どのセルも spawn を列挙するので乱数の消費は `base` と同じ（ゲームの spawn 列が揃う）。

**目標の二重計上（レビューで修正）**: 最初の `search2` は `Search.value(spawned, 2, 1)` で、`value` の葉が
「最後の報酬を足した後の afterstate」を評価するため `V` に次の報酬が二重に入っていた（決定的な鎖で
固定点が真値の約 1.5 倍。`test "search2 target does not double count the last reward (#158)"` が差を 8/reward_scale
として固定）。`Search.bootValue(state, rewards, cprob)`（同 `bootChance`）を足して葉を 1 手先へずらし、
`search2Value` は `r_t + r_{t+1} + V(A_{t+2})` を返す。`Search.ply` を `search2_ply + 1` にして置換表のキーも
葉の深さに合わせた（値自体は深さ非依存）。

## 深さを空き数で切り替えてもコストは下がらない（#157）

`deep`（2-ply）/ `deep3`（3-ply, cutoff 1e-2）/ `phase_h1..h3`（空き数で深さを混ぜる）を、同梱 net
（md5 `f584d99667f499184d7da2d5d0e9e0a1`）で 3 局（seed 9000-9002）測った。

| 行 | avg score | ms/move | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| 1-ply | 60,980 | 0.00 | 2/3 | 0/3 |
| +1 spawn lookahead | 64,479 | 0.08 | 2/3 | 0/3 |
| 2-ply (deep) | 69,272 | 0.72 | 3/3 | 0/3 |
| expectimax depth 2 | 23,335 | 0.05 | 0/3 | 0/3 |
| 3-ply (deep3) | 100,728 | 16.58 | 2/3 | 2/3 |
| phase h1 / h2 / h3 | 93,912 / 110,843 / 108,901 | 21.4 / 26.4 / 29.6 | 3/3 | 1/3 / 1/3 / 2/3 |

**空き数で深さを切り替えてもコストは下がらない**（h1-h3 は deep3 より高い）。1 局の手数の大半が空き 4-7 で
消費され、そこを 3-ply にすると一律 3-ply と同じだけ読むため。序盤だけ 2-ply にした分は安いが、全体は深い
局面の 3-ply が支配する。到達率は deep3 と h3 が 8192 に 2/3、deep は 0/3。n=3 なので avg score の差は
判断材料にしない。

**計測事故（同じ轍を踏まないため）**: 最初の計測は作業ツリーの `ai/solver/nn_weights.bin` が #133 以前の
200k+40k net（md5 `0a8e6bf01e256adf2fc481317c5072c9`）に入れ替わっていて全行 4-14 倍低く出た。コードは壊れて
おらず golden（`ai/solver/solver.zig:1865-1879`、`nn` seed 20240601 = 32,380 / `nn2` = 77,164）は同梱 net で緑。
**評価の前に md5 を控え、`/tmp` のコピーを渡す。**

## 終盤だけ 4-ply（#171）

`phase_schedules` に `phase_h4` を足した。中盤は `deep3` のままで、空きマスが 2 以下になってから 4-ply に
する。終盤は分岐が潰れて 1 ply 増やすコストが小さく（終盤 1 手 4 ms 前後、遅くても ~80 ms）、4096 → 8192 の
判断がその数手で決まるため。cutoff は `deep3` と同じ 1e-2（空き 2 では spawn の分岐が数個しかなく木が小さい）。

3 局（seed 9000-9002）: `deep3` 100,728 / 21.4 ms/move / 4096 2/3 → `phase_h4` **131,201** / 31.7 ms/move / 4096 3/3。
**上乗せは約 +48%**、avg score +30%、手数 +28%、8192 は 2/3 のまま。n=3 なので avg score は参考値。

10 局（seed 9000-9009、同梱 net）:

| 方針 | avg score | moves | ms/move | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-ply | 50,496 | 2,384 | 0.00 | 6/10 | 0/10 |
| 2-ply (deep) | 86,565 | 3,828 | 0.58 | **10/10** | 3/10 |
| 3-ply (deep3) | 106,936 | 4,567 | 12.04 | 8/10 | **6/10** |
| phase h4 (#171) | **117,566** | 5,016 | 22.88 | **10/10** | **6/10** |

- **4096 は 2-ply で 10/10**（1 手 0.58 ms）。3-ply の 8/10 は 2 局が 4096 直後で死んだノイズ。
- **8192 は 2-ply 3/10、3-ply 6/10、phase_h4 も 6/10 で上がらない**。一方 avg score は +10%、手数 +10%、
  コスト 1.9 倍。「終盤を深く読むと、8192 に届くかは変わらないが、届いたときの伸びが良くなる」。
- **8192 到達率を動かすには探索の深さではなく評価関数そのもの**（3 段の差はすべて V の質）を良くする必要が
  ある。#167 / #175 の蒸留が本命。

## 深い探索を教師にする蒸留（#167）

3-ply で自己対戦し、目標をその探索値にして、遊ぶときは 2-ply の評価 1 枚で済ませる。

- **目標**: `tdBootstrap` が `teacherValue(vfn, spawned, mode)` = `Search.value(spawned, ply, 1)` を返す
  （`spawned` は指した手の後の spawn 済み盤面、`ply` はモードの位相行の深さ）。`.deep3` は `ply = 3` /
  `cutoff = 1e-2`、`.deep` は #158 の `search2` と同じ木の `value(S, 2)`。
- **方策**: `Options.teacher` を立てると自己対戦も同じモードの探索で指す（`pickTeacherValue`:
  `reward + Search.chance(after, ply, 1)`）。方策と目標が別の木を見ると #135 の再現になるので両側を同じ木から取る。
- セル: `d2`（教師 `.deep`、目標 `value(spawned, 2)`、自己対戦 `.deep` の手）/ `d3`（`.deep3`、`value(spawned, 3)`、
  `.deep3` の手）。既定は不変（`teacher = null`）なので `base` / `t2` / `p2` / `tp2` の checksum はそのまま。
- **コスト**: `d3` の 1 ゲームは `tp2` の 15 倍前後（3-ply は 15-23 ms/手、2-ply は 1.2 ms/手）。`par` は `d2` / `d3`
  では弾く（教師探索が実行時間のほぼ全部）。比較は遊ぶ側を 2-ply で測る。**数値は未取得。**

## 追加学習では 8192 到達率が動かない（#159）

学習は 1 ゲームずつ順に回すので 1 コア。`par`（第 10 引数）は `min(cpu 数, 8)` ゲームを同時に進め、この機械
（8 論理 / 4 物理）で 2,000 ゲームが 31.8 s → 9.1 s（3.5 倍）。`par` は `mstd` / `dist` / `dson` / `dump` 系 /
#158 の 2-ply 系を弾く。`replay_k` は無視しない。

同梱 net から 5,000 ゲーム追加学習、評価 20 局（seed 9000-9019、2-ply）、基準 79,657 / 8192 4/20:
`par` lr 3e-4 86,064（seed 1）/ 77,760（seed 5）、lr 5e-4 93,126 / 81,661 / 91,066 / 88,062（seed 1-4）、
直列 + `replay_k=30` lr 3e-4 93,318 / 84,440 / 85,971、lr 5e-4 82,560。ゲーム数を 10k / 20k / 50k に増やすと
81.8k / 90.1k / 87.2k。蒸留（#175）は同予算で score を壊す（58.4k-63.6k）か浅い局面の価値を崩す（`dson` は
1-ply が 5k まで落ちる）。**自己対戦の追加学習では 8192 は動かない**（+8% は seed ばらつき ±5k と同程度）。

> 訂正（#208）: 上の `par` 行は `batch_scale = 1.0`（8 ゲーム平均 = 直列の 1/8 の更新回数）で回した「弱めの
> 学習」。同じ 20 局で測り直すと batch_scale 8 は直列より +17.3k ± 4.5k（18/20）。表中の score は当時の実測値
> なので残す。

## 行テーブルを 1 エントリ 3 バイトに詰める（#160）

wasm の data（689,801 B）のうち 512 KiB は `src/core.zig` の `row_table`（`[65536]RowEntry`、8 B）だった。
`[65536][3]u8` に詰める: bits 0..15 = マージ後の行（4 ニブル、0 は空）、bits 16..19 / 20..23 = 1 個目 / 2 個目の
合体タイルの指数。`score_delta` は 2 つの指数から `1 << exp` の和として厳密に戻る（4 セルは最大 2 回しか合体せず、
その 2 つは隣接同値ペアなので重複しない）。指数 16（32768 超）はニブルに入らないので `row_overflow`
（`[65536 / 8]u8` のビットセット）に記録し、`mergeLine` は従来の `ok = false` と同じく `mergeLineSlow` に落とす。

`row_table` 524,288 → 196,608 + `row_overflow` 8,192 = 204,800（data は -319,488 B、-31% の見込み）。
全 65,536 キーで `mergeLine` と `mergeLineSlow` の `line` / `changed` / `score_delta` が一致すること、ビットセットが
指数 16 のキーとちょうど一致することをテストで固定。`MergeResult` と `mergeLine` のシグネチャは変えていない。

## 共通乱数でのペア比較（#168）

同じ設定でも 20 局で ±5,000 ばらつくので、片方の出現列をテープに記録してもう片方に食わせる。

- `nn.Spawn`（cell 8 bit + 指数 8 bit）/ `nn.Tape`（`Recording = enum { record, replay }`）
- `playTapedValue` / `playTapedWithStatsValue`: record は平文と同じ 2 回の rng draw（セル → 値）を記録し、
  replay は記録を置くだけで rng を引かない。分岐して記録セルが埋まっていれば最初の空きセルに置き、テープが
  尽きたら通常抽選に戻る。record の結果は平文 `playValue` と盤面まで一致（テスト）。
- `nn.pairStats(diffs)` → `PairSummary { games, mean, stderr, better, worse }`。`pair` モードで `deep`(A) と
  `deep3`(B) を 1 局ずつ比較し、最後に平均差 ± stderr を出す。
- 分岐後の出現位置は記録と食い違うので、分岐前（序盤）の比較が最も鋭い。それでも独立 2 本よりずっと安定する。

## 並列学習の実効学習率（#137 `batch_scale`）

`par` はゲームごとの差分を平均するので更新回数が 1/8 になり実効学習率が薄まる（#133: 同一 100k・lr 0.003 で
`par` 30,145 / 直列 87,824）。arg 12 で倍率を渡せるようにした（`Options.batch_scale`、8 = linear 則 / 2.8284 = sqrt 則）。

同梱 net から 5,000 ゲーム、`par`、lr 3e-4、train seed 1、評価 20 局（2-ply）: 基準 79,657 → 1.0 **91,497**（6/20）/
2.8284 **97,214**（7/20）/ 8 **94,834**（6/20）。直列 + `replay_k=30` は 93,318（6/20）。sqrt 則が一番良い方向だが
seed ばらつき ±5,000 では 1 回で決められない → #168 で分散を落としてから確定。`Options.batch_scale` の既定は
1.0 のままで、#208 で CLI の既定だけバッチ数（linear 則）に変えた。

評価メモ: 評価行は絞り込めないので、行テーブルを 2 行（1-ply と 2-ply）に書き換えて回した。9 行構成では 20 局で 20 分以上。

## 蒸留の混合比と教師 lr（#206）

`#175` の `dist` は「浅い局面の TD」と「深い局面の教師回帰」を 1:1 で混ぜ、それが効かないことは実測済み
（5,000 ゲームで 58,361-63,633、基準 79,657）。原因は共有パラメータを深い局面の信号が引っ張ること。
ノブを 2 つ足した: `distill_every`（arg 12、1 = 毎手）と `distill_lr` の割り算（arg 13、0 = TD と同じ）。
`dson` にも同じ 2 つが効く。例: `... dist 30 /tmp/w.bin 1 - /tmp/deep2.dmp.tch 8 10`。**数値は未取得。**

## オフライン蒸留（#175 / `tch`）

`#167` は学習中の全手を 3-ply で値付けするので 30-46 ms/move、100k ゲームで 35-40 時間/seed。`#159` の dump
（最大タイル 4096 以上の局面を 65,536 個保存）を**一度だけ** 3-ply で値付けすれば 10-20 分で済み、その後の回帰は
通常速度（~0.5 ms/move）で回る。

    1. dump:  1000 ゲーム回して深い局面を貯める（1-ply 自己対戦 = dist の学習側と同じ分布）
    2. tch:   dump 1 局面につき spawn を 1 回引き、post-spawn 盤面を teacherValue(.deep3) で値付け
    3. dist:  自己対戦 TD と 1/2 ずつ混ぜて回帰

保存する目標は spawn 期待値の 1 サンプル推定（1 盤面 1 回の回帰が表現できるのもそこまでなので意図的）。`dist` は 1 手
ごとに確率 1/2 で教師ペアを一様抽選して同じ勾配経路で回帰する（深い局面にしか無いデータで序盤が壊れないように）。
**数値は未取得。**

## 重みの量子化（#170）

f32 形式（148,504 B）は学習・golden・web のすべてが前提にしているので触らず、**第 2 の形式**として int16 を足す。
既定の評価経路は f32 のまま。

| 位置 | 内容 |
| --- | --- |
| 0 | magic `2048-NQ1`（f32 形式の `2048-NN\0` とは別） |
| 8 | u32 version = 1 / u32 endian marker = `0x01020304` |
| 16 | f32 step x 6（ブロック `w1 b1 w2 b2 w3 b3` 順） |
| 40 | f32 step x 2（活性化 `a1 a2`） |
| 48 | i16 x 18,561（`Net` のフィールド順） |

`b3` だけ別ブロックなのは max|w| が 20.39 と `w3`（1.57）の 13 倍あり、同居させると `w3` の分解能が 13 倍悪く
なるため。量子化は `step = max|w| / 32767`、`q = round(w / step)`（32767 でクリップ）。`QPayload` はフィールドを
1 対 1 で写した `extern struct` なのでペイロードをオフセットごと 2 B 幅で読める。**148,504 → 37,170 B（25.0%）。**

`forwardQuantized` は `forward` と同じ形で、隠れ層の入力は i16 x i16 を i64 で合算する（`a2` の step が 3.2e-2 と
粗く、i32 では実際に溢れる）。層の境界で f32 に戻し、ReLU のあと次の層用に再量子化する。活性化の step は
「その層の最大値 / 32767」: 層 1 は `b1[i]` + 列 `i` の正の重み上位 16 個（1 枚が光らせる行は 16 個まで）で 38.78、
層 2 は 1037.4（`a1 = 1.184e-3` / `a2 = 3.166e-2`）。全正重みを足す素朴な上界だと誤差が 2.4 倍になる。

`zig build nn-quant -- ai/solver/nn_weights.bin /tmp/nn_weights_q.bin [games] [seed]` で 3 つ測る（`nn_weights.bin`
は読むだけで上書きしない、量子化ファイルはコミットしない）:

- **round trip**: 最悪 `1.026e-4` = step の 0.500 倍（`round` の理論値どおり）。
- **値の一致**（`games=60, seed=7` の 124,879 盤面）: 重みだけ量子化 mean 5.8e-4 / max 5.1e-3、活性化まで
  int16 で mean 1.0e-2 / max 6.9e-2（値域 −26〜+37 なので相対 3e-4 程度）。
- **対局**: 39,326（f32）/ 41,076（int16）、どちらも最大 4096。20 局だと 20% 開くが差は再現しない。
### 量子化形式の接続（#170 の続き）

`nn.Value` に `.quantized` を足した。`valueAt` が `forwardQuantized` に回すだけで、探索・再生のコードは `Value`
しか見ていないので `nn.playValue(.{ .quantized = &q }, rng, .greedy)` がそのまま動く。既定は `.{ .single = &net }`。
wasm の埋め込みを量子化形式に切り替える作業はしていない（web は `solver.zig` の `@embedFile("nn_weights.bin")`
経由で f32 のまま）。誤差の大半は `a2` の step なので、層 2 を int16 のままにするなら step を層ごとに詰めるか、
層 3 の入力を int8 にする余地がある。

## `par` の move 数と実効学習率を直す（#208）

`par` の要約行が `moves 0` を出していたのは集計漏れ（`use_par` の分岐が `total_moves` に足しておらず、`par` は
最後の 1 ゲームの score しか返していなかった）。`nn.Batch`（`{ score: u32, moves: u64 }`、`sumScores` / `sumMoves`）
を返すようにして直列と同じ moves を報告する。

残る差は #107 の実効学習率の希釈（8 ゲームの差分を平均して 1 ステップ = 更新回数 1/8）。#137 の `batch_scale` の
既定が 1.0 だったので linear 則（倍率 = バッチ数）を既定にしたが、#203 の 100,000 ゲームで崩れたので**今の既定は
sqrt 則（2.8284）**。linear 則は `8` を明示し、`-` で従来の 1.0 に戻せる。

`base` から 20,000 ゲーム、lr 0.003、train seed 1、`pairw` 20 局（A = 直列、B = `par`）:

| `batch_scale` | 学習時間 | moves | B − A（± stderr） | B が勝った局 |
| --- | ---: | ---: | --- | --- |
| 直列 | 112.4 s | 13,346,693 | — | — |
| 1（平均） | 16.7 s | 6,799,634 | −16,552 ± 4,595 | 2/20 |
| 2.8284（sqrt） | 23.8 s | 9,384,508 | −16,759 ± 4,191 | 4/20 |
| 8（linear） | 31.5 s | 11,784,409 | **+17,298 ± 4,474** | 18/20 |

linear 則なら `par` は直列同等以上（3.6 倍速い）。sqrt 則と 1.0 は同じだけ負ける（差は有意）。moves が直列より
少ないのは学習途中の net が弱くゲームが早く終わるため（linear 則で 88% まで戻る）。

同梱 net からの微調整（5,000 ゲーム、lr 3e-4、`replay_k=30`、train seed 1）では差が小さい: 直列 −2,920 ± 10,109
（8/20）、`par` linear −13,766 ± 6,987（6/20）、`par` sqrt −15,037 ± 7,352（7/20）。直列と `par` linear を直接比べると
−3,546 ± 7,677。**短い微調整では `par` の優位は出ない**（微調整は直列、20k ゲーム以上の長い学習は `par` でよい）。

`eval_games = 0`（第 2 引数）は「学習だけ」で 15 行の評価表を飛ばす（以前は usage エラーで、1 局 20 分かかる行も
必ず払っていた）。

## 同梱 net を `base` から焼き直す（#203）

`par`（`batch_size = 8`）、lr 0.003、`replay_k=30`、100,000 ゲームを 3 seed。**linear 則は 100k では崩れる**
（実効 lr 8 倍なので 20k までは直列に勝てたが、そこから overstep する）。A = 同梱 net、`pairw` 20 局（seed 9000、2-ply）:

| 学習 | seed | B − A（± stderr） | B が勝った局 |
| --- | ---: | --- | --- |
| `par` linear | 1 | −56,038 ± 6,322 | 0/20 |
| `par` linear | 2 | −26,379 ± 9,668 | 4/20 |
| `par` linear | 3 | −67,751 ± 6,353 | 0/20 |
| `par` sqrt | 1 | −1,440 ± 7,544 | 13/20 |
| `par` sqrt | 2 | −26,547 ± 5,983 | 2/20 |
| `par` sqrt | 3 | −25,328 ± 7,190 | 2/20 |

sqrt 則の 3 seed 平均は −17,772 ± 4,008。**同梱 net を上回る seed は無い**ので重みは差し替えない。linear 則の崩れは
lr でも戻らない（100k、seed 1: lr 0.003 → 33,878、0.001 → 50,956、0.000375 → 16,017。seed 2 の 0.003 は 73,944 なので
崩れ方に seed 依存が大きい）。

**ペア比較と非ペア表は食い違う。** 非ペア 20 局（`.deep`、seed 9000 / 9100）では sqrt 則 seed 1 が 82,600 / 81,813 で
同梱 net（79,657 / 91,348）を上回って見えるが、ペアでは −1,440 ± 7,544 で互角。**重みの判定はペア比較だけで行う。**
非ペア表: linear seed 1 33,878 / seed 2 73,944 / seed 3 22,499、sqrt seed 1 82,600 / seed 2 71,598 / seed 3 81,082
（8192 到達は 3 以下が多く 0/20）。

`rows` 引数で評価表の行を選べる（`0` = 1-ply、`2` = 2-ply。3-ply 行は 20 局で数十分かかるので測定では落とす）。

## 蒸留の学習率バグ、`ft2` と並列蒸留の否定（#207）

`dist` / `dson`（#175）が収穫を出さなかったのは**学習率の単位の取り違え**。`nn.Options.distill_lr` は絶対値なのに
`nn_main.zig` は `1 / div`（div 10 なら 0.1）を入れていた。TD が lr 0.003 の隣で教師ステップだけ lr 0.1、つまり
30〜300 倍のステップで回り、どの lr でも NaN に飛んでいた。修正は `distillRate(learning_rate, div) = learning_rate / div`。

修正後、同梱 net から 5,000 ゲーム（lr 3e-4、教師 65,536 サンプル）: every 8 / div 10（lr 3e-5）82,973 / 8192 5/20 /
−4,441 ± 8,391（9/20）、every 1 / div 10 61,589 / 0/20 / −32,359 ± 6,553（1/20）。50/50 は教師に引きずられて自己対戦の
半分が消える。20,000 ゲーム・教師 458,752 サンプル（7 seed の dump を `tchadd` で追記）: every 4 / div 3 が
**+1,184 ± 9,370**（9/20）、every 8 / div 10 −12,665 / −19,137、every 4 / div 10 −14,937。**採用バー +15,000（2σ）には
届かない** — 蒸留は同梱 net を「壊さずに保つ」ところまで。

**`ft2` は直せない。** 深い側の教師を自己参照（`pickMove` の値）から `deep3`（`tch` と同じ関数）に差し替えても発散する
（lr 3e-5〜1e-6、deep_every 1 でも 8 でも NaN 1,250〜2,647 個、max 1e89〜1e201）。原因は**教師が固定でないこと**:
`teacherValue` は葉を同じ net の `V` で打ち切るので深い局面の `V` が上がると教師も上がる（`FT2BAD out=1074.1
target=1198.7 wmax=20.82 tile=4096` のように 4096/8192 で `V` が 1,000 台まで育つ）。**`ft2` は非推奨**、同じことを
するならラベルを 1 回だけ固定する `tch` / `tchadd` → `dist` を使う（`dist` が安定なのは教師ファイルが学習中に変わら
ないからで、偶然ではなく設計の差）。

**`par` + `dist` も駄目**（20,000 ゲーム、every 4 / div 3、A = 同梱 net）: 直列 +1,184 ± 9,370（9/20、2,300 s）に対し
`par` mean −31,273 ± 6,653（0/20、90 s）/ √8 −34,859（0/20）/ 8 −30,117（1/20、53 s）。25 倍速いがどのスケールでも
30,000 点負けるので CLI でも拒否する。バッチは 8 ゲーム分の「スナップショットからの差分」を平均するのに教師サンプルは
ゲームごとに違うので、平均で教師信号が薄まるのだと思われる（未検証）。

`opts.batch_scale` が `par` の枝でしか設定されておらず、`sym` / `replay` を `par` で回すと常に 1.0 になっていたのも直した。

## lr スケジュールで 200k〜400k まで伸ばす（#204）

`#133` の「200k で −14%、400k で崩壊」は lr 固定の話で、`batch_scale` 導入後の学習器では測っていなかった。`base` から
seed 1、`replay_k=30`、`par`（sqrt 則）で 4 構成（`resume` を繋ぐだけでスケジュールになる）:

| 構成 | 段 | 学習時間 | moves |
| --- | --- | ---: | ---: |
| 固定 lr | 0.003 × 200k | 689 s | 263,788,497 |
| A 減衰引き伸ばし | 0.003 × 100k → 0.001 × 100k | 795 s | 282,690,191 |
| B 50k ごとに半減 | 0.003 × 100k → 0.0015 → 0.00075 → 0.000375 → 0.0001875 | 1,440 s | 490,473,958 |
| C 1/4 ずつ 2 段 | 0.003 × 100k → 0.00075 × 150k → 0.0001875 × 150k | 2,080 s | 699,065,146 |

ペア比較（20 局、A = 同梱 net）: 固定 200k −11,260 ± 6,566（7/20）、A −11,076 ± 7,912（3/20）、B 300k −12,723 ± 6,019
（4/20）、C 400k −9,385 ± 6,870（5/20）。非ペア（`.deep`、9000 / 9100）: 固定 200k 77,095 / 72,057、A 75,236 / 75,219、
B 83,504 / 80,619、C 76,246 / 73,671。

**崩壊は 400k まで再現しない。** 固定 lr 200k でも −11,260 で「−14%」ほど落ちず、200k / 300k / 400k のペア差は
−9.4k〜−12.7k で横ばい（100k から先はゲーム数を増やしても差が縮まないが、大きく開きもしない）。**スケジュールの優劣は
20 局では決まらない**（非ペアは B、ペアは C で順位が一致しない）。1 seed ずつなので選ぶなら 3 seed 必要。同梱 net を
上回る構成は 4 つとも無く、100k の net（#203、−1,440 ± 7,544）が最も近い。**同梱 net は 100k 規模で頭打ち**で、
次の一手はゲーム数ではなく教師（#207）。

## 蒸留の配合・教師の深さ・ゲーム数（#207 の続き）

すべて A = 同梱 net、`pairw` 20 局 seed 9000、lr 3e-4、学習 seed 1、教師は 7 dump 統合（458,752 サンプル、`deep3`）:

| 蒸留 | 教師 | B − A（± stderr） | better |
| --- | --- | --- | ---: |
| 20k、every 4 / div 3 | `deep3` 458,752 | **+1,184 ± 9,370** | 9/20 |
| 20k、every 4 / div 2 | `deep3` 458,752 | −16,585 ± 11,599 | 5/20 |
| 20k、every 2 / div 3 | `deep3` 458,752 | −20,110 ± 6,303 | 2/20 |
| 20k、every 6 / div 3 | `deep3` 458,752 | −30,848 ± 5,586 | 1/20 |
| 20k、every 4 / div 3 | `h4` 589,824 | −15,588 ± 6,249 | 6/20 |
| 100k、every 4 / div 3 | `deep3` 458,752 | −4,696 ± 8,005 | 5/20 |

配合が互角なのは 1 点だけで両側は −17k〜−31k（20 局の stderr 6〜12k ではほぼノイズ、+1,184 も再現値ではない）。
**教師を深くしても効かない**（`tch` に教師モード arg 12 を足し、`h4` で 9 dump を貼り直し。4.0 ms/sample 対 `deep3` の
1.5 ms/sample、ラベル差 mean|Δ| 6.4 / max 44.4。589,824 サンプルで −15,588 と 458,752 の `deep3` より悪い）。
**ゲーム数も効かない**（100,000 ゲーム 1,788.7 s / 191,593,848 moves で −4,696 ± 8,005、20k の +1,184 と同じ帯で飽和）。

**結論**: 教師ラベルを深くする・増やす・蒸留を長くする、のどれも同梱 net を超えない。蒸留は「壊さない」ための道具で、
伸ばす道具ではない。次に試す価値があるのは教師の中身そのもの（探索の目的関数、局面表現、ネット構造）で配合の調整ではない。

## ネットの幅を広げる（#220）

ゲーム数（#203 / #204）、lr スケジュール（#204）、蒸留（#207）が否定されたので容量を振った。`h1` / `h2` は #205 で
build option（`-Dh1=128 -Dh2=128`）。同梱 net は 64/32（148,504 B）。`base` からスクラッチ、lr 0.003、seed 1、`par`
sqrt 既定、評価は 2-ply 20 局（seed 9000）:

| 幅 (h1/h2) | ゲーム数 | 2-ply | 8192 | ms/move | 1 局のコスト |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64/32（同梱） | — | 79,657.0 | 4/20 | 0.48 | 1.0x |
| 128/128 | 100,000 | 72,012.4 | 2/20 | 3.02 | 6.3x |
| 128/128 | 300,000 | **92,952.6** | **7/20** | 5.81 | 12x |
| 128/128 | 300,000 + lr 3e-4 で 300,000 | 84,118.2 | 2/20 | 5.18 | 11x |
| 128/32 | 300,000 | 78,499.8 | 3/20 | 1.23 | 2.6x |

**容量はゲーム数を食う**（128/128 でも 100k では 72,012 で負ける）。300k で初めて 92,953（+13,296）、8192 は 7/20。
同じ 300k でも 128/32 は 78,500 なので**効いているのは `h2` の広さ**で、`h1` を広げても意味がない。**継続学習は逆効果**
（300k の net から lr 3e-4 で 300k 追加すると 84,118 に落ちる）。

幅が違う net 同士は `pairw` が 1 プロセスで両方を回す都合で同じ `h1`/`h2` ビルドでないと比べられない。`scripts/widen-net.py`
で同梱 net をゼロ埋めすると**値がビット単位で同じ** 128/128 net が作れる（余分なユニットは `relu(0) = 0`）。ゼロ埋め net の
2-ply は 79,657.0 / 3,588.1 moves / 4-of-20 で同梱 net と完全一致した。ペア比較は **+8,623.8 ± 7,679.3**（13 勝 7 敗）で
採用バー（mean − 2·stderr > 0、≒ +15,000）に届かない。非ペアの +13,296 と同じ向きで効果自体は本物だが、12 倍のコストで
+8k は割に合わない。

| 続きの試行 | 結果 | 判定 |
| --- | --- | --- |
| 128/128 300k → lr 0.0015 で +120k（計 420k） | 2-ply 69,888.0、8192 0/20 | 追加学習は逆効果 |
| 64/128（`h2` だけ広い）195k | 70,222.8、1/20、2.70 ms/move | 300k には届かない見込みで打ち切り |
| 128/128 300k を教師に `dson` 30k（7.36M 回帰） | pairw **−68,521 ± 7,048**（0/20）、2-ply 23,080 | 広い net の値を 64/32 に移せない |
| 128/128 300k を教師に `dist` 100k（every 4 / div 3） | −55,826 ± 6,287（0/20）、39,612 | 同上 |

教師ラベルのスケールはほぼ同じ（128/128 net の `tch` は mean 16.48 / max 55.45、同梱 net は 15.79 / 50.54）なのに、
生徒（64/32）は真似すると崩壊する。**広い net の `V` はその net 自身の 2-ply 探索とセットで初めて意味を持つ**値で、
単体の回帰ターゲットには使えない（#185 の「残差だけ学習」も同じ理由で期待できない）。

**seed を変えると再現しない（重要）**: 128/128 を seed 2 で 200k〜280k まで伸ばすと非ペア 85,397.8 だが `pairw` は
**−12,116.8 ± 5,847.5（5 勝 15 敗）**。seed 1 の +8,624 と合わせて散らばりは ±20k 規模（64/32 の seed 分散と同じ）。
**128/128 の +8,624 は容量の効果ではなく seed の引き**で、採用候補にならない。

**結論**: `h2` 中心に 128/128 まで広げても seed で再現せず、コスト 12 倍、300k 超は lr を下げても劣化。伸びしろは 300k 付近で
止まっており、seed を増やしても平均は同梱 net と区別できない。

## 自己対戦の分布を広げる — 探索ノイズと開幕ランダム（#224）

`#169` / `#159` 系（`restart`、dump カリキュラム）は「深い局面から始める」で全滅した。同じ発想を自己対戦側から試した:
① `explore`（一定確率で合法手を一様ランダムに打つ）、② `open8` / `open16`（開幕 N 手だけランダム、その間は学習しない）。
`base` から、lr 0.003、train seed 1、`par` sqrt。非ペア 2-ply（seed 9000、20 局）、同梱 net は 79,657.0 / 4/20:

| 変種 | ゲーム数 | moves | 時間 | 2-ply | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `explore` 5% | 100k | 22,806,876 | 64.3 s | **21,224.4** | 0/20 |
| `explore` 5% | 400k | 114,043,957 | 345.7 s | 12,614.2 | 0/20 |
| `open8` | 100k | 64,155,562 | 176.1 s | 30,916.6 | 0/20 |

ランダム手を混ぜると 1 ゲームの moves が 1/4〜1/6 に縮む（同梱 net 級の自己対戦は 100k で 90〜130M moves）。
`explore` は moves を揃えても 12,614 で、**TD のターゲットにランダム手を含めた時点で値が壊れる**。`open8` はランダム手を
ターゲットから外したのに 30,917 まで落ちる。理由は分布のずれではなく**価値関数の外挿性の無さ**で、greedy の軌道から
外れた盤面では `V` の誤差が大きく、そこでの学習が
**結論**: この net は on-policy（greedy 自己対戦の軌道）でしか学習できない。`restart`（深い局面）、dump カリキュラム（序盤を飛ばす）、
`explore` / `open8`（ランダム手）という 4 系統の分布シフトがすべて −50k〜−70k で失敗しており、状態分布を広げる方向は打ち切り。

## 同梱 net は現行レシピの不動点（#225）

同梱 net から `resume` で自己対戦を続けると必ず数 % 下がり、lr とゲーム数を振っても同じ。**同梱 net はこのレシピ
（TD(0) + greedy 自己対戦 + sqrt 則）の不動点**とみてよい。

| 追学習 | moves | 非ペア 2-ply（9000） | `pairw` vs 同梱 net |
| --- | ---: | ---: | --- |
| 100k、lr 3e-4 | 214,702,634 | 84,839.4（8192 3/20） | −5,495.6 ± 6,887.4（8 勝 12 敗） |
| 300k、lr 1e-4 | 652,561,501 | 81,283.8（8192 2/20） | −5,341.4 ± 9,281.0（5 勝 15 敗） |

非ペア表では +5,182 / +2,628 と「改善」に見えるがペアでは負ける（seed 9000 の非ペア表は同梱 net 自身の 79,657 に対して ±5k
動く）。TD(0) で離れると裾（8192 到達）が先に落ち、平均は互角から少し下に張り付く。

**結論**: 学習ゲーム数・lr・スケジュール・蒸留（配合/教師/移植）・容量・探索ノイズ・開幕ランダム・対称性・backward・`mstd` の
すべてが同梱 net を超えない（13 ラウンド）。現行の目的関数と入力表現の範囲では同梱 net がほぼ最適点で、残る伸びしろは局面表現
（入力特徴）か報酬系の変更だけ。

## 入力に手作り特徴を足す（`-Dfeat`、#226）

one-hot 256 入力に大域特徴を足せるようにした（空きセル数 / 最大レベル / 単調性 / 滑らかさ / 最大タイルが角か / レベルの総和。
0..1 に正規化し `Net.wf[feature_count][h1]` の行として入力層に足す。既定 `-Dfeat=0` は現行の 256 入力とファイル形式のまま）。
`scripts/widen-net.py --feat 6` でゼロ埋めするとビット一致（79,657.0 / 4/20 を再現）。`base` から、lr 0.003、seed 1、64/32:

| 条件 | ゲーム数 | 学習 | 2-ply（9000） |
| --- | ---: | --- | ---: |
| 特徴なし（対照） | 20k | 直列 | 48,279.2 |
| `-Dfeat=1`（空きセル数だけ） | 20k | 直列 | **60,776.4**（14.1M moves） |
| 特徴なし（#203 sqrt s1） | 100k | `par` sqrt | 82,600 |
| `-Dfeat=1` | 100k | 直列 | 81,959.0（8192 2/20） |
| `-Dfeat=1` | 100k | `par` sqrt | 27,432.6（壊れる） |
| `-Dfeat=6` | 100k | `par` sqrt | 46,200.2（壊れる） |

**20k では特徴が効く**（+12.5k）が、100k では 82,600 → 81,959 で差が消える（one-hot の net が同じ情報を自力で覚える）。特徴は
「学習の初速」を上げるだけで収束先を変えない。`par` + 特徴は明確に壊れる（原因未特定。重みのスケールが小さく max|w| 1.76 対
同梱 20.39 で、バッチ平均が特徴行の方向を打ち消している可能性）。**バッチ経路は特徴ビルドを拒否する**ようにした
（`parSupported` が `nn.feature_count != 0` で false）。

## 2-ply に揃えた学習を測る — `t2` は発散し `p2` だけが残る（#228）

測る前に 2 つ修正: (1) `search2Value` と `pickTeacherValue` は重み更新をまたいで `sharedValueCache()` を読んでいた
（`ValueCache.clear` 自身のコメントが「重み更新の間の価格計算は空の表から始めろ」と言っているのに `teacherValue` だけが clear
していた）。両方の入口で clear し、`test "search2 target and deep2 pick price with the current weights, not the shared cache
(#228)"` で固定。(2) `parSupported` が `td1` + `greedy1` 以外を拒否していたので `search2` + `greedy1|deep2` を許可（価値表は
threadlocal で手ごとに clear するので衝突しない）。`use_resume` に `t2`/`p2`/`tp2` を足した。

同梱 net から、seed 9000、lr 3e-4（`par` は sqrt 則で 1e-3）:

| variant | ゲーム数 | moves/ゲーム | 結果 |
| --- | ---: | ---: | --- |
| `resume`（td1、対照） | 200 | 1,932 | 安定 |
| `t2`（`lr=0`） | 5 | 1,875 | 方策は `resume` と同一（9,376 moves 一致） |
| `t2` | 1 / 2 | 1,795 / 2,358 | まだ普通 |
| `t2` | 5 / 10 / 20 / 50 | 1,752 / 929 / 645 / 378 | 崩壊 |
| `t2` | 5,000 | 212 | 崩壊（最後の 1 局 1,864 点） |
| `tp2` | 50 | 692 | 崩壊 |
| `p2` | 50 | 4,180 | 安定（2-ply 評価は約 3,600 moves/ゲーム） |

lr を下げても崩壊は遅れるだけ（200 ゲームで lr 1e-4 は 357、1e-3 は 219 moves/ゲーム）。`lr=0` では `t2` と `resume` のゲームが
1 手も変わらないので目標の計算自体は正しい。`diag` では `lr=0` の `t2` の平均 |TD 誤差| が 0.17〜0.30 で `resume`（0.13〜0.23）と
ほぼ同じ、100 ゲーム後は全体 2.77 / 空き 0〜3 で 7.01、`V(s') - V(s)` の平均 −3.5（終盤で楽観側に発散）。

**読み**: `search2` の目標は `r_{t-1} + max_d [r_t + E_spawn max_d' V(A_{t+1})]`、つまり目標の中に max が入った 2 段の値反復
（γ=1、関数近似あり）。`td1` は方策評価で max が無いから同じ lr で安定する。max を内側に入れると V のノイズが楽観側に増幅され、
argmax がノイズで選ばれ、ゲームが数百手に縮み、崩れた盤面（最大タイル 256 以下が 74%）で学習する悪循環になる。`bootValue` /
`bootChance` の正規化（`mass` で割るので `p` に `/empties` が無くても比は正しい）は正しく、直すべきは演算子の側だった。

`p2`（自己対戦だけ `.deep`、目標は `td1`）は安定するので **#158 で残ったセルは `p2` だけ**。評価が訪れる深い盤面を自分で訪ねる
ので、`dumpp2` / `restart`（古い方策の深い盤面）と違って分布が今の方策に一致する。ところが測ると**負ける**。同梱 net から
1,000 ゲーム（lr 3e-4、直列、100 ゲームずつ 10 本）:

| 指標 | 同梱 | `p2` 1,000 |
| --- | --- | --- |
| `pairw` 20 局 seed 9000 | — | **−23,980.6 ± 7,205.4**（4 勝 16 敗） |
| 2-ply 20 局 seed 9000 | 79,657.0（4/20） | 71,903.0（2/20） |
| 2-ply 20 局 seed 9100 | 91,348.0（5/20） | 81,754.0（4/20） |

学習中のゲームは 3,251〜3,966 moves で崩れない（`t2` とは別物）が、評価は両方向に負ける。#135 の「2-ply 側に寄せると 1-ply は
+24%、2-ply は −8%」と同じ向きで、**探索の上乗せは V が 1-ply greedy の分布で鍛えられているから効く**という説明と一致する。

`p2` を `par` で回すと詰まる（8 ゲームのバッチが最も長い 1 局を待つので 4 時間で 2,700 ゲーム、CPU 時間 597 分・平均 2.5 コア、
終盤は 1 コア相当）。`t2`/`tp2` の崩壊 net が長いゲームを出すのも同じで、**ゲーム長の上限が無い**のが効いている。`p2` の実測は
直列 100 ゲーム刻み（1 本 9〜11 分）。**#158 の軸はここで閉じる**（`t2`/`tp2` は発散、`p2` は安定するが悪化）。

## 容量の切り分けをやり直す: 入力側を広げた 128/32 が +57,424 で採用（#233）

#220 は「128/128 は seed の引き、効いているのは `h2`」と結論していたが、128/32 の 300,000 ゲームを同条件（`base` スクラッチ、
lr 0.003、seed 1、`par`、`batch_scale` = sqrt(8) = 2.8284271247461903、評価 20 局 seed 9000）で回し直すと **113,682.2** が出て
記録の 78,500 と食い違った。今回の測定は 2 点で裏が取れている: 生成物が 296,472 B = 16 + 37,057 × 8 で 37,057 =
256×128 + 128 + 32×128 + 32 + 32 + 1（本当に 128/32）、同梱 64/32 を `scripts/widen-net.py --h1 128 --h2 32 --src-h1 64
--src-h2 32` でゼロ埋めすると **79,657.0 を小数まで完全再現**する。78,500 は 64/32 の 300k とほぼ一致するので、`-Dh1` が exe に
届いていなかったか `batch_scale` のスロットに `2` を渡していた（64/32 では 51,483 まで落ちる罠、#231）可能性が高い。
**以後、容量の測定は重みファイルのサイズとゼロ埋め対照で必ず裏を取る。**

| 評価 | 128/32 300k（採用） | 同梱 net（64/32） |
| --- | --- | --- |
| 非ペア 2-ply seed 9000 | **113,682.2**（8192 11/20、4,919 手、0.89 ms/move） | 79,657.0（4/20、0.87〜0.97） |
| 非ペア 2-ply seed 9100 | **129,456.2**（14/20、5,486 手、0.98） | 91,348（5/20） |
| 非ペア 1-ply seed 9000 / 9100 | 57,285.0 / 57,133.8 | 48,873.6 / — |
| `pairw` 20 局 seed 9000（A = ゼロ埋め同梱） | **+57,424.4 ± 7,567.9、19 勝 1 敗**（681〜682 s） | — |

`mean diff − 2*stderr = +42,288` で採用条件（≒ +15,000）を 3 倍近く上回る。**`h2` を広げる必要は無く、`h1` を 64 → 128 に
するだけで足りる**（128/128 の 300k は 92,953 なので `h2` はむしろ邪魔）。コストは学習 2.6 倍（100k で 5 分 → 300k で 61 分）、
推論 1.2 倍。

採用した変更:
- `ai/solver/nn_weights.bin` を 128/32 の 296,472 B に差し替え（旧 64/32 は `/tmp/ship64_32.bin` に退避）。
- `build.zig` の `-Dh1` / `-Dh2` の既定を 128 / 32 に変更（既定ビルドが同梱重みと一致する）。
- `nn.Staged` は 7 net（128/32 で約 2 MB）になったので `heapStaged` を足してヒープに置く（スタックだとテストランナーが
  セグメンテーション違反）。
- 固定値のテスト更新: golden play（`nn` 32,380 → 81,104 / `nn2` 77,164 → 132,164、moves・checksum も）、学習チェックサム
  （1621370333 → 3042928886、4199351724 → 3379822721）、量子化の重み数（18,561 → 37,057）とファイル長（37,170 → 74,162）、
  `mid_board` の greedy/chance（.left/.left → .up/.down）、death の学習ゲーム数（60 → 200、64 ゲームでは値が 0 付近で動かない）、
  量子化の丸め許容（step/2 + step×1e-6 → ×1e-3、f32 の丸めで比が 0.5003 になる）。
- `zig build test` は exit 0（約 50 分）。`zig build wasm -Doptimize=ReleaseFast` は 538,377 B で `node scripts/wasm-smoke.mjs`
  が OK（nn2/nn3 の 2 方策、10 手、最遅 solve 595 ms）。

seed 2 の再現は #234、300k より先は #204 / #220 で否定済み、`h1` 96/192/256 の追試は下記。

### 追試: h1=96/192/256 は 128/32 を超えない（#233 継続）

`h2=32`、300,000 ゲームをスクラッチから、lr 0.003、`par`、`batch_scale=2.8284271247461903`、train seed 1 と 2。重みのバイト数が
`16 + 8 × (256×h1 + h1 + 32×h1 + 2×32 + 1)` と一致することも確認（96/32 222,488 B、192/32 444,440 B、256/32 592,408 B）。
評価は同梱 128/32 を候補幅へゼロ拡張し同じ幅で回した（`pairw` 20 局 seed 9000 + 非ペア 2-ply）。

| h1 | seed | moves / train s | pairw B−A ± stderr（勝/敗） | 2-ply 9000（8192） | 2-ply 9100（8192） |
| ---: | ---: | ---: | --- | ---: | ---: |
| 96 | 1 | 518,762,880 / 2,192.3 | −42,002.4 ± 9,381.9（4/16） | 78,799.0（1/20） | 75,376.8（0/20） |
| 96 | 2 | 469,812,682 / 2,136.2 | −46,028.2 ± 10,577.7（3/17） | 77,286.4（0/20） | 75,743.0（0/20） |
| 192 | 1 | 570,706,944 / 5,218.7 | −94,978.0 ± 8,382.3（0/20） | 25,003.2（0/20） | 25,018.2（0/20） |
| 192 | 2 | 565,281,160 / 4,932.2 | −50,149.4 ± 9,327.7（2/18） | 75,324.8（0/20） | 75,277.4（0/20） |
| 256 | 1 | 562,207,909 / 6,878.0 | −64,878.2 ± 8,466.6（0/20） | 54,514.8（0/20） | 54,789.0（0/20） |
| 256 | 2 | 598,721,027 / 7,272.5 | −75,009.2 ± 11,080.3（2/18） | 66,123.8（0/20） | 66,254.0（0/20） |

全 6 run で負け、非ペアの平均点・8192 到達率も大きく下回る。192/256 は推論も遅い。**判定: 不採用**。300k・現行レシピでは
h1=128 が最良で、同条件の単純な h1 拡大は追加しない。

## 128/32 は seed で当たり外れが出る: 発散・lr・clamp（#234）

採用した 128/32 は seed 1 で 113,682 を出したが **seed 2 では発散した**: 300,000 ゲームが 96,836,342 手（**323 手/ゲーム**）で
終わり、`|w|` 1.685e86・**37,057 個のうち 6,334 個が NaN**。1-ply 2,091.6 / 2-ply 11,478.4（4096 到達 0/20、死 <2048 が 20/20）。
崩壊は 100,000 と 300,000 の間で起きる（seed 2 の 100,000 ゲームは 143,217,467 手 / 1,041.8 s で正常、2-ply **84,040.6**・8192 4/20）。
「学習の途中で値が暴走する」型で、急に別の解に落ちるわけではない。

| 条件（seed 2、128/32、300k） | 2-ply 9000 | 8192 | 2-ply 9100 | 手/ゲーム | max\|w\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| lr 0.003（発散） | 11,478.4 | 0/20 | — | 323 | 1.685e86 |
| lr 0.0015 | 76,366.6 | 0/20 | — | 1,818 | 21.96 |
| lr 0.003 + `clamp` 200 | 70,131.8 | 0/20 | 71,369.0 | 1,862 | 29.93 |
| （参考）seed 1、lr 0.003、採用 net | **113,682.2** | **11/20** | **129,456.2** | 1,844 | 27.06 |

**読み**: 採用 net の 8192 11/20 は、lr 0.003 が安定域のぎりぎり外側にある状態でしか出ていない。lr を半分に落としても、TD 目標を
200（スコア 200,000）で切っても、学習は「4096 で終わる」安定な解に落ち着き**裾が出ない**（`clamp` は 3-ply の代わりに V の上限を
作るので、終盤の「まだ伸びる」局面の価値を押し下げる）。1 本 61 分の当たり外れなので、**seed を 2〜3 回振って bar を超えたものを
採る**のが実務的な運用（#233 の +57,424 は 19 勝 1 敗なので採択 net 自体が引きである可能性は低い）。

**発散ガード（実装済み）**: 発散した実行は最後の良いチェックポイントを上書きしてしまう（5,000 ゲームごとに `nn.save`）ので、毎ゲーム
`nn.weightsFinite` を見て非有限か `|w| > 1e6` なら `diverged at N/M games (non-finite or |w| > 1e6), not saving <path>` を出して exit 1
する。lr 0.05 の人工発散では 1,976/20,000 ゲーム目で発火しファイルが作られないことを確認。`mstd` は 7 net すべてを見る
（`stagedFinite`）。

**`clamp` variant**: 13 番目の引数に上限を渡す（既定 200 = スコア 200,000、`par` と併用可）。上の表のとおり**不採用**。

## 反復 DAgger は「壊した分を戻す」だけ（#236）

`ft2` は #207 で発散すると分かっているので、**凍結ラベルの `tch` → `dist` を 1 周とみなし 2 周**回した（A = 同梱 128/32）。
dump は 1 周目 288 局 / 2 周目 144 局を lr 0 の `dumpp2` で集める（lr > 0 だとゲームが進むほど方策が壊れて 4096 に届かず dump が
0 件になる）。

| 周 | dump（局 / 記録 / 破棄 / 時間） | 教師 | `dist` 20k every4 div3 | 2-ply（9000 / 9100） | 8192 | `pairw` vs 同梱 |
| --- | --- | --- | ---: | --- | --- | --- |
| 1 | 288 / 65,536 / 918,953 / 96 分 | 65,536（214 s、3.3 ms/sample） | 1,048 s | 103,142.4 / 96,618.8 | 9/20, 7/20 | **−27,244.4 ± 12,873.1**（6 勝 14 敗） |
| 2 | 144 / 65,536 / 325,584 / 43 分 | 65,536（209 s） | 1,014 s | **114,409.8** / 115,239.8 | 13/20, 11/20 | **+2,366.8 ± 9,601.5**（10 勝 10 敗） |

1 周目で −27k まで落ち、2 周目は「壊した分」を戻して同梱と同点。seed 9000 の 8192 到達は 13/20 と多いがペアでは 10 勝 10 敗。
65,536 個の `deep3` ラベルへ 20,000 ゲームかけて引っ張るので方策が「深い局面で教師が指す手」に寄り、裾を作っていた自己対戦の
多様性が削がれる。**DAgger は安定化の道具**で、教師が同梱より強いときにしか上積みしない（今の `tch` の教師は #167 で終局前の
誤差 0.30 と測られ、同梱より強い保証がない）。コストは 1 周 2〜2.5 時間。

## `pairw` の共通 spawn を盤面ごとに一様に写像する（#237）

#235 は spawn の記録を「空きマス index」に直したが、A と B の空き数が違うと B 側で index を末尾へ clamp するため穴の分布が偏る
（4 穴の A から 2 穴の B へ渡す例では B の 2 番目の穴が 75%）。tape は盤面に依存しない一様な `u32 pick` を記録し、各盤面が
`floor(pick × empty_count / 2^32)` で自身の row-major 空きマスへ写像する（各 hole bucket は `floor(2^32 / n)` か `ceil(...)` なので
偏りは最大 1 pick / 2^32）。

`Spawn` は 1 → 8 bytes、`tape_capacity = 8192` は 64 KiB、`pairw` は 20,000 件を heap に確保するので 20 KB → 160 KB。記録側の
cell draw が bounded `usize` index から full-range `u32` に変わるので、同じ seed の `playValue` と byte-for-byte 同じゲームになる
保証はなくなった（tape の record / replay の再現性は維持）。テストは空き数 1..16 の全 bucket 境界、4-hole → 2-hole の偏り例、raw
pick の記録/replay、ゼロ容量と通常容量でゲーム・乱数状態が一致することを確認。**#237 より前の pairw 結果は index+clamp の旧テープ
による歴史値**で、今後候補を判定するときは現在の実装で A/B を取り直す。

## 学習 seed 3 は 60k で病的な長ゲームに落ちる（#241）

採用レシピ（128/32、300k、`base` スクラッチ、lr 0.003、`par`、sqrt 8）を train seed 3 で回したところ、
`train 55000/300000 last game score 12208`（開始 8 分）→ `train 60000/300000 last game score 51200`（開始 61 分）で、
55,000 → 60,000 の 1 バッチ（8 ゲーム）に 53 分かかった。CPU は動いており（`sample` で `nn.forward` / `nn.train`）、8 ゲームの
うち少なくとも 1 本が異常に長い。`nn.weightsFinite` は有限のままなので発散ガードは不発。seed 2 の「NaN」とは別の失敗形で、
**重みは壊れないがゲームだけが異常に長くなる**。開始 62 分でプロセスを止め、60k チェックポイント 296,472 B が残った。
**判定: 不採用（未完走）。** seed 3 の 300k から seed 1 の 113,682.2 を超える net は出ていない。

## 手数上限で病的な長ゲームを止め、seed 3 の 300k を判定する（#242）

- `ai/solver/nn.zig`: `default_move_cap = 100_000` と `Options.move_cap`（0 で無効、既定 100,000）。`trainGameOpts` の 3 経路
  （per-move / `nstep` / `backward`・`replay`・`death`）と `trainGameStaged` が上限で打ち切り `GameResult.capped = true` を返す。
  `par` は `BatchOutcome.capped_game` / `capped_moves` で「バッチの何番目が何手で上限か」を返す。
- CLI はどの経路でも `game 60001/300000 hit the 100000-move cap at 100000 moves, stopping the run and not saving <path>` を出して
  `error.MoveCap`（exit 1）。`diverged` と同じく最後の good checkpoint を書かない。
- 上限チェックは rng を引かないので、上限未満のゲームは従来と同じ乱数列・更新・`moves`。テスト
  `move cap leaves a normal game bit-identical and stops a long one (#242)` と
  `the parallel batch reports and aggregates the capped game (#242)` が固定。

**実測（seed 3、128/32、300k、lr 0.003、`par`、sqrt 8）**: `508,236,212 moves / 2,995.3 s`（wall 50.6 分）、上限メッセージなしで
**完走**。1 ゲーム 1,694 手。同コマンドを 60k で 2 回回すと checkpoint（296,472 B）とログがバイト一致で**再走は決定的**
（`trained 60000 games, 53164118 moves`、292.7 s と 308.1 s の差は wall だけ）。ただし #241 の 60k checkpoint とは**一致しない**
——あの run は環境差で別の軌道を走っており、「55k→60k に 53 分」は今日のこのマシンでは再現しない。上限は再発への保険。

| net | seed | avg_score | 8192 | ms/move |
| --- | ---: | ---: | ---: | ---: |
| 同梱 128/32 | 9000 / 9100 | 113,682.2 / 129,456.2 | 11/20 / 14/20 | 0.89 / 0.85 |
| seed 3 300k | 9000 / 9100 | 22,924.0 / 22,774.0 | 0/20 / 0/20 | 0.91 / 0.89 |

`pairw`（A = 同梱、B = seed 3、20 局、seed 9000）: **−97,245.0 ± 8,392.3**（0 勝 20 敗、468.5 s）。**判定: REJECT**（同梱 net の
約 1/5）。重みは有限のまま方策だけが壊れている。#241 の失敗形（長ゲームで止まる）とは別。lr 0.003 の 128/32 は **3 seed 中
1 seed だけが実用**（seed 1 = 113,682.2、seed 2 は発散、seed 3 は完走しても弱い）。seed を増やす方向は打ち切り、次は安定化。

### clamp の上限を緩めても seed 2 の裾は戻らない（#244）

`clamp` は TD 目標を ±ceiling で切る。200 は完走したが 8192 0/20 だったので 300 / 500 / 1000 / 2000 を seed 2 / 128/32 / 300k /
lr 0.003 / `par` / sqrt 8 で測った。**上限は on/off のスイッチ**として効く。

| 条件（すべて seed 2） | 完走 | 停止位置 | max\|w\| | moves | 手/ゲーム | 2-ply 9000 | 8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `clamp` 200（#234） | ○ | — | 29.93 | — | 1,862 | 70,131.8 | 0/20 |
| `clamp` 300 | ○ | — | 29.19 | 552,475,563 | 1,842 | 71,981.8 | 0/20 |
| `clamp` 500 / 1000 / 2000 / なし | × | 50,440 | 17.17（50k） | — | — | 69,586.6（50k） | 1/20（50k） |
| （参考）seed 1 採用 net | ○ | — | 27.06 | 553,202,634 | 1,844 | **113,682.2** | **11/20** |

500 以上は**一度も効かない**: 500 / 1000 / 2000 / なし の 4 本は停止位置（50,440）だけでなく 50k checkpoint の md5 まで一致
（`38818bb4c8b3cfa2fd2481ab3b946f25`、max\|w\| 17.17）。目標が 500 を超える前に `|w| > 1e6` へ達してガードが止めている。
300 は完走するが 71,981.8 / 0/20、best tile 4096、評価で 3,269 手/ゲーム（`clamp` は V の上限を作り、終盤の「まだ伸びる」局面を
押し下げる）。

**発散の原因は目標の大きさではない**: 目標 500 未満でも |w| は 50k の 17.17 から 440 ゲームで 1e6 を超える。次は**更新量**
（1 step の `|Δw|` か勾配ノルム）の制限。なお 50k 時点で既に 2-ply 3,221 手/ゲーム（8192 1/20）と長ゲーム側に寄っており、ガードが
止めたのは「重みが壊れた瞬間」で「方策が壊れ始めた瞬間」ではない。**判定: 不採用**（`pairw` も未実施）。

### 弱い clamp（300）は seed 3 でも効かず、net は clamp なしとバイト一致（#245）

seed 3 / 128/32 / 300k / lr 0.003 / `par` / sqrt 8 に `clamp` 300 を適用: 300,000 games / 508,236,212 moves / 3,053.8 s /
max\|w\| 28.80。できた net の md5 `78ed71734004c9a994abd7224193764b` は #243 の clamp なし seed 3 と一致し、サイズも同じ
296,472 B ——**`variant=clamp+par` と表示されても学習の軌道は `base+par` とバイト単位で同じ**。評価は 22,924.0 / 22,774.0
（0/20）、`pairw` −97,245.0 ± 8,392.3、`eval-net.sh` の VERDICT は REJECT（paired margin −114,029.6）。

**clamp の上限は seed ごとに効く/効かないが変わる on/off スイッチ**で、seed 3 の弱さは clamp では動かない（seed 3 は目標が 300 に
届く前に学習が終わる）。**判定: 不採用。**

### 更新量の上限 variant `clip` を足した（#246）

- `nn.Options.grad_clip`: `par` が 1 バッチで適用するマージ済み delta の L2 ノルム上限。超えたら delta 全体を同じ比で縮める
  （方向は保つ）。`sym_batch_clip` と同じ流儀。
- `nn.Options.step_clip`: 1 step の要素ごとの `|Δw|` 上限。直列の 1 手 1 更新と `par` の 1 バッチ 1 step の両方に効く
  （バッチ内の各ゲームは勾配を貯めるだけなので切らない）。
- どちらも既定 0 = 上限なし、0 では演算を足さないので既存 run はバイト一致。CLI は variant `clip`（arg 13 = 上限、既定 1 =
  `sym_batch_clip` と同スケール、arg 14 = `norm`|`step`、`norm` は `par` 必須）。ログは `variant=clip:norm+par` / `clip:step+par`。
- 200 ゲームのスモークで、上限 1e9 は base と md5 一致（`976fea58b0c4b1e28eca694e5b78c445`）、`step` 0.001 は
  `ddc4a1101382af9720be0dc6e4c1d0ff`、`norm` 1e-5 は `b1a79e29bbd5604b80457b62ada778e1` と重みが変わる。

### 更新量の上限は seed 2 を完走させるが、8192 の裾は戻らない（#247）

60k のスクリーニング（norm 1 / 3 / 5）は 3 本とも完走し、3 と 5 は上限なしと md5 一致（`bd70b6e0d4f7d17b893d6d759cc73cb8`、
59,774,960 moves）、1 だけ重みが変わった（`033f8fb2cd2716af43ef5d36353946ce`、max\|w\| 12.33 対 12.56）。ただし 60k は lr 減衰が
速く上限なしでも発散しないので**60k の完走では 300k の可否を予測できない**。実測した delta ノルムは序盤 2.3e-2 から 35k〜41k で
5e-1（要素最大 1e-2 → 1e-1）なので、300k には 3 と 10 を進めた。

| 条件（seed 2、300k） | 完走 | max\|w\| | moves | 手/ゲーム | 2-ply 9000 / 9100 | 8192 | ms/move |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `clip` norm 3 | ○ | 30.38 | 559,274,117 | 1,864 | 69,415.8 / 68,284.4 | 0/20 | 1.09 / 1.10 |
| `clip` norm 10 | ○ | 28.13 | 552,796,927 | 1,843 | 73,388.0 / 73,560.2 | 0/20 | 0.95 / 0.97 |
| `clamp` 300 | ○ | 29.19 | 552,475,563 | 1,842 | 71,981.8 / — | 0/20 | — |
| 上限なし（対照） | × | 17.17（50k） | — | — | 69,586.6（50k） | 1/20（50k） | — |
| 同梱 net | ○ | 27.06 | 553,202,634 | 1,844 | **113,682.2 / 129,456.2** | **11/20** | 0.91 / 0.88 |

**上限は「完走」だけを買う。** 有限・NaN なし・move cap 不発・手/ゲームも正常（1,864 / 1,843）なのに、評価は 4096 で終わる
3,000 手超の長ゲームに落ち、`clamp` 300 とほぼ同じ位置に着地する。発火は**1 回だけ**、50,4xx の巨大 step（`clipbind` の
`norm=4.960741e86 scale=2.016e-86`、位置は #244 の停止位置の直後）。3 と 10 の差は seed 内ばらつき程度で、**3〜10 のどこに
置いても結果は同じ**。**判定: 不採用**（`pairw` 未実施）。次に疑うのは上限の値ではなく発散前（40k〜50k）の軌道そのもの。

### seed 2 の 300k を 5k 境界で評価（#249）

`train_games=300000` 固定で 20k〜50k の checkpoint を採取（50,440 で発散する前に 50k まで書けた。50k の md5
`38818bb4c8b3cfa2fd2481ab3b946f25` が #244 と一致し同じ軌道を確認）。

| checkpoint | last game score | 2-ply 9000 | 手/ゲーム | 8192 | max\|w\| |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20k | 27,476 | 45,651.6 | 2,216.1 | 0/20 | 6.7368 |
| 25k | 15,360 | 55,266.8 | 2,620.0 | 0/20 | 9.6964 |
| 30k | 15,308 | 52,510.6 | 2,487.9 | 0/20 | 12.4800 |
| 35k | 15,348 | 59,061.2 | 2,784.3 | 0/20 | 15.1056 |
| 40k | 34,276 | 61,401.8 | 2,883.9 | 0/20 | 15.8696 |
| 45k | 51,392 | 63,885.6 | 2,982.0 | 0/20 | 16.1464 |
| 50k | 34,476 | 69,586.6 | 3,221.2 | 1/20 | 17.1687 |

50k の seed 9100 は 75,496.2 / 3,454.7 手 / 2/20。**結論: 8192 の裾が「落ちた」checkpoint は 20k〜50k に観測されない**（最初の
計測点 20k が既に 0/20 なので、消失は 20k 以前か、seed 9000 の 20 局では見えていない）。50k で 1/20 に戻ったので、#244 の
「50k で 1/20」は tail が突然落ちた位置ではなく、20k〜45k で見えず 50k で一度戻った結果。`last game score` は 15,308〜51,392 と
大きく揺れ、単独では長ゲーム化の開始点を指さない。評価の手/ゲームと max\|w\| は 2,216→3,221、6.74→17.17 と増える。

（注意: 各 N を `train_games` にして独立学習すると lr 減衰が `frac = g / train_games` に依存するので N ごとに別スケジュールになり、
300k レシピの途中 checkpoint とは別軌道になる。上の表は 300k horizon を固定して実際の 5k checkpoint を採った結果を優先。比較の
ために回した独立 N run は 20k〜50k のすべてで 8192 0/20 だったが、300k レシピの回答には混ぜない。）

### seed 2 の 300k を 5k〜15k で評価（#250）

同じ run の序盤 checkpoint（5k の md5 `9668ecdfc0de7e3b10ddecfa981d4a63`、10k `813c330ba2a4af1e614ad33aaf8bd274`、15k
`9d551ef0a83fe4e3af91e823377eef6e`、20k `2b541e6f1df0fb550906ed4bdf3ac9d6`）。

| checkpoint | last game score | 2-ply 9000 | 手/ゲーム | 8192 | max\|w\| |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5k | 2,944 | 22,583.8 | 1,236.5 | 0/20 | 0.7573 |
| 10k | 8,736 | 28,080.0 | 1,474.9 | 0/20 | 2.0638 |
| 15k | 15,476 | **34,053.6** | **1,729.5** | 0/20 | 4.1976 |
| 20k | 27,476 | 45,651.6 | 2,216.1 | 0/20 | 6.7368 |

15k の seed 9100 は 33,017.6 / 1,680.0 手 / 0/20（同梱 net は 129,456.2 / 5,486 手 / 14/20）。**結論: 5k〜15k に有望な
checkpoint は無く、悪化開始点もこの窓では特定できない**（avg_score と手数は 5k から 20k まで順に伸びるが 8192 は全点 0/20）。
単一 seed の 20 局では裾の消失を 20k より前と断定できず、「20k 以前に落ちた」か「20 局では観測できなかった」かは未解決。

### `clip` norm 1 はさらに弱い（#251）

seed 2 / 128/32 / 300k / lr 0.003 / `par` / sqrt 8 / `clip` norm 1: 300k 完走、547,999,305 moves（1,826 手/ゲーム）、
max\|w\| 27.2242、NaN なし、296,472 B（md5 `cd786cd1b7f9a74bd9a96c17d2102d92`）、2,997.5 s（shell wall 99m22.7s）。上限なしが
50,440 で発散するので上限は少なくとも 1 回発火（回数は未計測）。

| 候補 | avg_score 9000 / 9100 | 手/ゲーム | 8192 | ms/move |
| --- | ---: | ---: | --- | --- |
| `clip` norm 1 | 46,417.4 / 46,907.4 | 2,069.6 / 2,072.6 | 0/20 | 1.08 / 1.03 |
| `clip` norm 3 | 69,415.8 / 68,284.4 | 3,134 / 3,076 | 0/20 | 1.09 / 1.10 |
| `clip` norm 10 | 73,388.0 / 73,560.2 | 3,327 / 3,335 | 0/20 | 0.95 / 0.97 |
| 同梱 net | **113,682.2 / 129,456.2** | — / 5,486 | **11/20 / 14/20** | 0.91 / 0.88 |

norm 1 は norm 3 より約 23k / 21k、norm 10 より約 27k / 27k 低い。**判定: 不採用**、clip 上限を下げる方向は打ち切り。

### 学習 seed 4 は同梱 net の 6 割（#252）

128/32 / 300k / `base` / lr 0.003 / `par` / sqrt 8 / train seed 4: 完走、512,708,842 moves、2,903.6 s、296,472 B
（md5 `ef6248aed329fa2ae9c64c4d5bd721c7`、SHA-256 `697bfac28373bdedd8e9bf32928b8d37682a7412e9bd803dbc52883bbf4544b8`）、
発散・move cap なし。

| net | avg_score 9000 / 9100 | 手/ゲーム | 8192 | ms/move |
| --- | ---: | ---: | --- | --- |
| train seed 4 | 67,497.8 / 66,838.0 | 3,036.0 / 2,987.3 | 0/20 | 0.94 / 0.89 |
| 同梱 net（seed 1） | **113,682.2 / 129,456.2** | 4,919.0 / 5,486.0 | **11/20 / 14/20** | 0.85 / 0.87 |

両 seed で約 40.6% / 48.4% 減、8192 0/20。事前条件「両 seed で大きく悪化しない」を満たさないので `eval-net.sh` / `pairw` の
正式判定には進まず**不採用**（seed 1 の強さは seed 4 で再現しない）。

### 128/32 の train seed 5 も同梱 net を大きく下回る（#254）

seed 5: 300k 完走、548,853,567 moves、3,089.6 s（51m29.6s）、最終ゲーム score 56,324、296,472 B
（md5 `2a8e37fa81284b6085fe532d5986b36a`）、5k〜295k の checkpoint と 300k を退避、発散・長ゲーム停止なし。
| net | seed | avg_score | 手/ゲーム | 8192 | ms/move |
| --- | ---: | ---: | ---: | --- | ---: |
| 同梱 128/32 | 9000 / 9100 | 113,682.2 / 129,456.2 | 4,919.0 / 5,486.0 | 11/20 / 14/20 | 0.87 / 0.85 |
| seed 5 / 300k | 9000 / 9100 | 55,401.6 / 55,363.8 | 2,509.0 / 2,504.7 | 0/20 / 0/20 | 1.05 / 0.93 |

**判定: 不採用**（両 seed で同梱の約半分、8192 0/20）。seed 1 の成功は train seed に敏感、という結論が補強された。

## 探索深度の再評価（#255、#267）

同梱 128/32 net を固定し、40 局（seed 9000–9019 と 9100–9119、各 20 局、非ペア):

| policy | 40 局 avg_score | 8192 | pooled ms/move |
| --- | ---: | ---: | ---: |
| 2-ply（`deep`） | 121,569.2 | 25/40 | 0.884 |
| 3-ply（`deep3`） | **137,341.6** | **33/40** | 19.326 |
| 終盤 4-ply（`phase_h4`） | 136,593.3 | 30/40 | 43.272 |

3-ply は 2-ply より +15,772.4（+13.0%）、8192 は +8 局、コストは 21.9 倍。`phase_h4` は 3-ply より 748.3 低く 8192 も 3 局
少ないのに 2.24 倍遅いので次候補にしない。**既定の 2-ply は置き換えない**（avg score 優先の用途では 3-ply）。

`deep4`（`ply=4`、cutoff 1e-2、node TT 付き、row 17）は seed 9000 の 1 局で `deep3` に 44,024 点差で負け（130,656 対
174,680）、ms/move 25.95 倍・leaves/move 24.53 倍。空き 4/6/8 の probe で `deep3` の 20.1/21.8/22.6 倍の葉を読む。10 局
スクリーニングは 3 時間 22 分で 1 局も終わらず 9 本を停止した。**不採用**（row 17 と `pairrow` は高速化検討用に opt-in で残す）。

## 探索の枝葉を削る評価（#258、#260）

downside risk（policy 13、40 局）: `deep` 121,569.2 / 25/40 / 0.95 ms → +risk 0.3 で 119,489.8 / 23/40 / 0.98。seed 9000 は
+3,738.8 だが seed 9100 は −7,897.6(sic)、40 局で **−2,079.4（−1.7%）**、8192 は 2 局減。**不採用**（#187 の `risk_weight=0.3` は
現行 net でも効かない）。

葉の直前の報酬を省く `omit_leaf_reward`（#260、opt-in の評価専用、既定 false）: 20 局ペアで −1,911.6 ± 12,264.9
（12 勝 8 敗、mean−2σ = −26,441.4）。非ペア 40 局は +1,597.6 だが seed 9100 で −14,710.0、8192 3 局減、ms/move 0.86 → 0.96。
**不採用**（スイッチのみ残す）。

## node TT: 内部探索値の再利用で 3-ply が 39.5% 速い（#263、#266）

`ValueCache` は葉（afterstate）だけを覚え、`Search.value` / `Search.chance` の内部ノード値は再訪されても毎回計算していた。
`Options.node_tt` に direct-mapped の `NodeCache` を足す。キーは盤面 16 バイト（`log2 + 1`、空き 0）、`value`/`chance` の別、残り深さ、
cprob（固定 spawn カットが効く深さだけ: `chance` は depth > 1、`value` は depth > 2。浅いノードは cprob 非依存で 1 キー共有）。
ハッシュはスロット選択だけ、衝突は 16 バイト全比較でミス。予算切れの値は保存せず、トップレベル探索ごとにクリア。1 スロット 48 B
（#260 の `direct_leaf` も同居）、desktop 4096 スロット = 192 KiB/thread、wasm 512 = 24 KiB。

#266 で `Options.node_tt` を `?bool = null` にし、**未指定なら 3-ply 以上で on、`false` で明示 off**。2-ply の `deep` は確保も probe も
せず結果はビット単位で不変。深さは探索開始後に決まるのでテーブル確保もその後。phase 行では 3-ply のパート（`h1`〜`h3` の深い側、
`h4` の 4-ply）が on、2-ply のパートは off。

10 局（seed 9000–9009）を row 4（明示 off）と 15（既定）で同じ spawn:

| row | policy | avg score | 手/ゲーム | 8192 | ms/move | leaves/move | node hit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `deep3` TT off | 138,669.6 | 5,862.8 | 8/10 | 22.95（#263 では 23.87） | 19,278.4 | — |
| 15 | `deep3` 既定（TT on） | 138,669.6 | 5,862.8 | 8/10 | **12.80**（#263 では 14.45） | 10,675.8 | 20.0% |

probe 661,724,183 回 / hit 132,069,729 回。節約分を spawn カット 1e-3 に回す案（`pairtt`、A = TT 1e-2、B = 1e-3、20 局）は
10 勝 10 敗、−14,324.4 ± 11,574.6（mean−2σ = −37,473.5）、A 149,533.6 対 B 135,209.2、ms/move 69.47 対 96.12。**1e-3 は不採用**
（row 16 に候補として残す）。wasm は 540,957 B（29 ページ）→ 566,031 B（同ページ、data +24,628 B と code +446 B）。`clear` を
`@splat` にすると同サイズ定数が data にもう 1 つ入って 590,156 B になるため 1 エントリずつ代入する（約 24 KiB 減）。

テスト `node TT defaults on for 3-ply and never for 2-ply (#266)` が、2-ply 既定 = 明示 off と同じ手・同じ leaves/hits で probe 0、
3-ply 既定がクリア・probe・hit することを固定。

## 凍結 target net で bootstrap を止める `tnet` は短いゲームに流れる（#262）

`nn.Options.target_net`（既定 null = 従来とバイト一致）。`bootstrapValue` が `target_net orelse net` を引く。効く経路は 4 つ
（`td1` の 1 手 1 更新、`replay_k > 0` の online 更新（`tdBootstrap` を通らない）、backward/replay の末尾、priority の追加更新）。
終端の最終 afterstate は reward だけ。CLI variant `tnet` は `par` 必須・arg 13 = 何バッチごとに同期（既定 100）・scratch 開始。
`par` の各バッチは同じ target を読み、バッチ終了後にだけ live をコピーする。arg 13 の 0 は `error.InvalidTargetEvery`。
契約テスト: `target_net = null` で live と一致、lr=0 のゲームは live のみと完全一致、3 経路すべてで更新後の重みが変わる、
`TargetSync` は同期間隔の途中でコピーしない。

300k（128/32、lr 0.003、`par`、sqrt 8、seed 2、対照 `replay 30`）:

| 条件 | moves / train s | 最後のゲーム | 2-ply 9000 / 9100 | 判定 |
| --- | ---: | ---: | --- | --- |
| `replay 30`（対照） | 539,243,727 / 3,184.9 | 65,476 | 66,186.0 / 66,126.8（0/20） | 安定、裾なし |
| `tnet 30`、同期 100 | 79,205,713 / 694.2 | 3,156 | 7,213.4 / 7,784.8（0/20） | 崩壊（267 手/ゲーム） |
| `tnet 30`、同期 100（seed 1） | 80,097,021 / 627.9 | 3,480 | — | 崩壊 |
| `tnet 0`、同期 100 | 90,486,323 / 649.6 | 6,324 | — | 崩壊（302 手） |
| `tnet 0`、同期 1 | 108,272,536 / 753.4 | 5,480 | — | 崩壊（361 手） |
| `tnet 30`、同期 1、`batch_scale` 0.25 | 101,230,912 / 742.4 | 4,352 | — | 崩壊（337 手） |

`pairw` は同梱に対して **−112,444.4 ± 8,419.5**（0 勝 20 敗）。target を同梱 net に固定したまま（同期を実質無効化）5,000 ゲームだけ回すと
最後のゲーム 31,356 点 / 5,708,577 手で安定するので、`target_net` の読み出しと `TargetSync` は壊れていない。同期間隔・`replay_k`・
`batch_scale` を変えても 300k では同じ崩壊なので、原因は「greedy 1-ply の on-policy データで live から target を更新する閉ループ」。
target を固定した場合だけ値が保たれるが、それは学習ではなく同梱 net への回帰。**不採用**（opt-in variant として残す）。

## 対称変換を 1 手ごとにランダムに引く `rsym` / `rtgt` は発散・悪化（#271、#273）

`rsym`（`nn.Options.rsym`、既定 false）: `trainGamePerMove` の TD 更新で `p.after` を `T_k(p.after)`
（`k = rng.uintLessThan(usize, symmetry_count)`）に差し替える。`distill_only` は対象外、`base` は rng を引かず従来と同一。100k base は
134,574,330 moves / 767.2 s で完走（296,472 B）だが、同じ設定の `rsym` は `par` で 40/100000 局、serial で 8/100 局で
`diverged (non-finite or |w| > 1e6)`。初期化直後の net で 10 局続けると max|w1| が 0.2500 → 0.3170 → 0.8955（6 局目）と増え、非対称 probe の
V は 0.16–0.37 → 13.2–16.1 → 負 → 0.87–0.93。spawn 列だけ rsym と同じ対照は安定するので乱数列の変化が原因ではない。解釈: `r + V(s')` の
`V(s')` は方策が常に正準の向きで評価する値なので、net が対称になる前は回した入力の目標がその盤面の値にならず、正準の補正が 1/8 しか
入らない。lr 1/8 なら 5,000 局は完走する（smoke のみ）。**不採用**。

`rtgt`（`nn.Options.rtgt`、既定 false）: 1 手につき 1 回 `k` を引き、入力 `p.after` と目標の `next.after` を同じ `T_k` で回す
（`t2`/teacher は `spawned` を回す）。終端は入力だけ回し目標は reward。5k smoke 完走、100k は 100,000 局 / 28,086,194 moves / 208.8 s・
最終局 6,964 点 / max|w1| 0.61（base は 134,574,330 moves・3.25）。`pairw` 20 局 **−77,064.0 ± 5,507.7**（0 勝 20 敗）、非ペア 2-ply は
seed 9000 10,159.6 / seed 9100 12,042.8（base は 83,796.0 / 93,993.4）。`eval-net.sh` は REJECT（paired margin −88,079.4）。解釈: 同じ
`k` で回しても `V(T_k next.after)` は「正準盤面で方策が選んだ手の回転」の値で、回転盤面で方策が選ぶ最善手の値ではない（off-policy
バイアス）。値が縮み短い局（281 対 1,346 手）に流れた。契約テストは各 k で指定どおりの更新になることを固定しているので実装ミスではない。
**不採用**。回転盤面で search し直す `t2` 経路ならこのバイアスは入らないが未測定。

## h2 を 32→64 に広げると 2-ply が大きく下がる（#275）

h1=128 固定で h2 32→64、300k（`base`、lr 0.003、`par`、sqrt 8、`replay_k=30`）: 300,000 局 / 503,885,360 moves / 4,923.5 s /
最終局 76,448 点 / 329,752 B / SHA-256 `d1d063755f4a19ff933a10843173b3460fa16cdd3afffb8dcdf712de9727f9e0`、move cap・発散なし。
パラメータ 37,057 → 41,217（1.11 倍）、学習 61 分 → awake 82 分（1.34 倍）。A = 同梱 128/32 を `scripts/widen-net.py` で 128/64 に
ゼロ拡張（非ペア 113,682.2 / 129,456.2 を再現）:

| net | seed 9000 | 8192 | ms/move | seed 9100 | 8192 | ms/move |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| A: 128/32 ゼロ拡張 | 113,682.2 | 11/20 | 1.47 | 129,456.2 | 14/20 | 1.41 |
| B: 128/64、300k | **75,074.0** | 0/20 | 1.63 | **74,915.0** | 0/20 | 1.73 |

`pairw` 20 局: **−60,678.0 ± 8,993.0**（1 勝 19 敗、mean−2σ = −78,664.0）。**判定: REJECT**（score / reach / ms すべて fail。
ms は seed 9100 で +23%）。h2 は 32 が上限で、128/32 は現行レシピの局所最適。次の lever は報酬関数・局面表現（#184 / #185）。

## 空きマス potential による reward shaping（#277）

報酬系の次の候補として、空きマス数だけを使う potential-based reward shaping を実装した。
盤面 `b` の potential を `Phi(b) = shape_c * empties(b) / 15` とし、非終端の TD 目標を `reward + Phi(next.after) - Phi(p.after) + V(next.after)`、
終端を `reward - Phi(p.after)` にする（γ=1、終端 `Phi=0`）。`nn.Options.shape_c`（既定 0）、CLI は variant `shape` の arg 13 に係数
（既定と `-` は 1、0 は `base` と同じなので拒否、負値は有効）。`shape_c == 0` は生の報酬を返す分岐にして `reward + 0.0` を挟まないので
既存の `base`/`par` は bit-identical（5 局 checksum `3042928886` も不変、テストで固定）。potential shaping を実装していない経路
（replay、tnet、teacher、nstep、death、backward、priority、distill、rsym、rtgt、lambda、`td1`/`greedy1` 以外）は `validateOptions` が
`error.ShapeRequiresPlainTd1` で拒否する（afterstate を再学習する経路で生の報酬に黙って落ちると指定の意味が消えるため）。

## 空きマス potential shaping は 100k の一次判定で対照に負ける（#278）

100k・128/32・train seed 1・lr 0.003・`par`・sqrt 8・`replay_k` 30 で `shape_c=0.5`（`Phi = 0.5*empties/15`、1 空き 0.0333 は平均
score_delta/1000 の 0.03〜0.04 と同じ桁）:

| run | moves | 学習 | 最終局 | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| 対照 `base` | 134,574,330 | 777.1 s | 54,340 | `5cd1ffc6f54f7d81db07595ee366247a9ecea35da09e28f811ffa5d52fd09148` |
| 候補 `shape 0.5` | 122,551,827 | 743.5 s | 36,144 | `14ca7e0e1c218759759dcaec5c58e41af64049c223983ff384327361d3ead16b` |

候補は moves が 8.9% 少なく 1 局が短い。`pairw` 20 局 **−12,442.4 ± 6,702.5**（7 勝 13 敗、mean−2σ = −25,847.4）。非ペア 2-ply:

| net | seed 9000 | seed 9100 | 8192 |
| --- | ---: | ---: | --- |
| 対照 | 83,796.0 | 93,993.4 | 4/20・5/20 |
| 候補 | 75,298.0 | 80,757.2 | 1/20・2/20 |

**判定: Gate 1 不採用**（300k は回さない）。γ=1・終端 0 の potential shaping はエピソード収益を定数 `−Phi(start)` ずらすだけで最適方策は
変わらないが、TD 目標が状態ごとに `V − Phi` へ移り、空きマス数は候補手の afterstate 間で異なるので近似 V では greedy の順位が変わる。
学習中の 1 局が短くなり（134.6M → 122.6M moves）、評価でも 3,729→3,408 / 4,138→3,631 手と短命化して score と裾が落ちた。空きマス入力が
100k で差を失う #226 の観察とも整合し、この方向は 100k で打ち切る。

## 3-ply の spawn カットと深さ配分（#281、#256、#259、#257、#261）

`deep3` の chance node は各空きに 2/4 を置く枝（`ai/solver/nn.zig:692`、`ChanceBranch.p = cprob * spawn.p` 同 `:695`）。`depth > 1` で
`branch.p / empties < cutoff` の枝を落とし（同 `:999`）、残りを再正規化する。既定 cutoff 1e-2 は 4 タイル枝を空き 11 以上で刈る
（2 タイル枝は 16 空きでも刈られない。ただし `cprob < 1` の後続ノードでは 2 タイル枝も対象になり得る）。

| row | 変更 | 40 局 avg_score | 8192 | leaves/move（seed 9000 / 9100） | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| 15 | 既定（cut 1e-2、TT on） | 137,341.6 | 33/40 | 10,574 / 10,786 | — |
| 18 | cut 0.02 | 135,084.8 | 30/40 | 5,174 / 5,233（−51%） | 不採用 |
| 19 | cut 0.05 | 130,918.0 | 27/40 | 3,654 / 3,594 | 不採用 |
| 16 | cut 1e-3 | 137,251.7 | 32/40 | 15,349 / 14,699（+36〜45%） | 不採用 |

- #281（cut 0.02 / 0.05）: 40 局平均で row 18 は −2,256.8、row 19 は −6,423.6。common-spawn `pairrow` 20 局は −9,258.4 ± 15,571.7
  （8 勝 12 敗、mean−2σ = −40,401.8）。node hit は 19.9% → 16.7%。ms/move は負荷依存で、同一 run ログの seed 9000 は
  10.00 / 5.01（2.00 倍）、`pairrow` は 38.09 / 18.40（2.07 倍）——安定した 2.62 倍ではない。
- #256（cut 1e-3）: 40 局で差 −89.9 点（seed 9000 −7,315.2、seed 9100 +7,135.4 と逆転）、ms/move は約 1.53〜1.58 倍。
- #259（`phase_h1` = 空き 8 以上 2-ply / 未満 3-ply）: 20 局 130,887.8 / 13/20 対 row 15 の 140,438.2 / 17/20 で **−9,550.4 ± 10,052.8**
  （mean−2σ = −29,656.0）。leaves/move は −5.3% だけ、ms/move は 1.17 倍遅い。空き 8 以上の 2-ply パートはゲームの大半を占める
  空き 8 未満の 3-ply のコストに埋もれる。
  40 局（seed 9100 を追加）でも順位は変わらない:

  | policy | seed 9000 | seed 9100 | 40 局 avg | 8192 | leaves/move (9100) | ms/move (9100) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | row 2 `deep` | 113,682.2 | 129,456.2 | 121,569.2 | 25/40 | 969 | 1.45 |
  | row 5 `phase_h1` | 130,887.8 | 136,903.4 | 133,895.6 | 28/40 | 10,054 | 14.85 |
  | row 15 `deep3` | 140,438.2 | 134,245.0 | **137,341.6** | **33/40** | 10,786 | 16.56 |

  seed 9100 の 3 行は 1 プロセスで共通 spawn 列を共有して測った（`zig build nn -Doptimize=ReleaseFast -- 0 20 9100 0.003 1 base 30
  ai/solver/nn_weights.bin 1 - - - 2,5,15`）。3 行を 1 プロセスで回すと ms/move は単独 run より大きくなるので、行間の比だけを見る
  （h1 は deep3 の 0.90 倍）。40 局の差は h1 − deep3 = −3,446.0、seed 9100 の同時比較で +2,658.4、seed 9000 の `pairrow` で
  −9,550.4 ± 10,052.8 と符号が割れ、採用目安 `mean − 2σ > 0` を満たさない。leaves/move は 9100 で −6.8%、9000 の 20 局では −5.3%。
- #257（`phase_h2` / `phase_h3`、20 局 × 2 seed）: 4 局の一次判定（row 15 129,335.0 / 3/4 に対し h2 +880.0 ± 21,438.0、
  h3 +14,725.0 ± 27,938.9）を、同じ同梱 net・同じ seed・同じコードで 20 局ずつに広げた。seed 9000 は
  `zig build nn -Doptimize=ReleaseFast -- 0 20 9000 0.003 1 base 30 ai/solver/nn_weights.bin 1 - - - 2,15,6,7` の 1 プロセス、
  seed 9100 は h2/h3 をそれぞれ単独プロセスで測った（row 2 / row 15 の 9100 は #259 の 20 局値をそのまま使い、seed 9000 の
  row 2 / row 15 はこの run と一致した）。

  | policy | seed 9000 | seed 9100 | 40 局 avg | 8192 | leaves/move (9000) | ms/move (9000) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | row 2 `deep` | 113,682.2 | 129,456.2 | 121,569.2 | 25/40 | 996 | 0.89 |
  | row 6 `phase_h2` | 133,926.4 | 134,869.6 | 134,398.0 | 30/40 | 11,590 | 9.94 |
  | row 7 `phase_h3` | 148,547.6 | 138,872.0 | **143,709.8** | **33/40** | 12,701 | 11.34 |
  | row 15 `deep3` + TT | 140,438.2 | 134,245.0 | 137,341.6 | **33/40** | 10,574 | 9.69 |

  - h2 は 40 局で deep3 −2,944.0、8192 は 30/40 対 33/40 で既定に負ける。leaves/move +9.6%、ms/move 1.03 倍。
  - h3 は 40 局で deep3 +6,368.2（+4.6%）。seed 別でも +8,109.4 / +4,627.0 と同符号で、8192 は 33/40 で並ぶ。ただし採用線
    `mean − 2σ > 0`（≈ +15,000 点）には届かず、leaves/move +20%、ms/move 1.17 倍。共通 spawn の 1 ペア（seed 9000 の 1 局目）は
    deep3 174,680 対 h3 132,868（−41,812、36.97 / 46.73 ms/move）で、4 局の一次判定（+14,725.0）と符号が割れる。差は 40 局の
    ノイズ帯（±9,000〜13,000）の中なので、**既定は `deep3` のまま、h2/h3 は opt-in の eval row に残す**。
  - 20 局の `pairrow` は 1 ペア 8.8 分（A 268.7 s + B 260.2 s）で 20 ペア ≈ 3 時間かかり、しかも per-game diff の σ が ~40,000 なので
    この差を 2σ で切るには足りない。同じ工数なら非ペア 40 局を積むほうが安い。
- #261（`deep3_recover` = 刈った枝も子盤面から一段浅く評価して全 spawn を元の確率で加重、row 20）: seed 9000 の 20 局で
  +7,453.2（12 勝 8 敗、stderr 10,695.1、mean−2σ = −13,937.0）、leaves +0.5%、8192 は 17→16。旧測定の 40 局は +2,564 だが
  seed 9100 で −2,325.2、pooled ms +0.8%。旧 tape 比較 20 局は +17,141.2 ± 12,838.7（10 勝 9 敗 1 分、mean−2σ = −8,536.1）。
  **どれも採用目安 `mean − 2σ > 0` を満たさず既定にしない**（row 18/19/20 は再現用に opt-in で残す）。

既定 cutoff 1e-2、既定方針 `deep3` + node TT を維持。

## extended-TD 論文は全文が入手できず実装しない（#291）

Wang・Matsuzaki, "Refining Evaluation Functions for Game 2048 by Extended Temporal Difference Learning," *IEEE Transactions on Games*
18(1), 56–65 (2026), DOI 10.1109/TG.2025.3606517（IEEE Xplore document 11151781）。abstract と導入冒頭のみ公開で、続きは
"Sign in to Continue Reading"。Crossref の全文 PDF は取得できず、OpenAlex `best_oa_location: null`、Semantic Scholar の
`openAccessPdf.url` は空、arXiv と著者所属の検索でも著者版が見つからない。abstract は 2 つの refinement algorithm と NN / n-tuple の
スコア向上を述べるが、更新則・前提・評価条件は不明で、別実装の数値を期待値にはしない（#107 の optimistic initialization /
multi-stage TD、#231 の Adam と混同しないため方法を推測して実装するのは不適切）。

**判定: no-go**（全文または著者稿が入手できたら方法と互換性を確認して再検討）。

## replay 掃引を TD(λ) にする推測実装は既定にしない（#300）

このプロジェクトの refinement は 128/32 net の fine-tune で、末尾 `replay_k`（=30）局をやり直す掃引が本家の refinement に当たる。
その掃引は `trainAfter` による **TD(0)**（1 局ごとに独立の one-step 更新）だったので、1 本の accumulating eligibility trace での
**TD(λ)**（backward view）に置き換えた（#72 の `lambda` は online per-move の trace で、掃引側は未着手だった）。opt-in のみ:
`nn.Options.sweep_lambda`（既定 0 = 従来の TD(0) で bit-identical）、variant `lam`（scratch + `replay_k` + TD(λ)、arg 13 = λ、既定 0.7）、
`rlam`（同じものを resume）。

128/32・scratch・`par`・lr 0.003・`replay_k` 30・train seed 1、評価は row 1 = nn + 1 spawn lookahead、seed 9000..9099 の 100 局:

| λ | 20,000 games | 100,000 games（seed 1） | 100,000 games（seed 2） |
| --- | ---: | ---: | ---: |
| 0（TD(0)） | **13,196.0**（782.8 手） | 16,081.1（920.8） | 18,104.5（1,015.5） |
| 0.3 | 13,065.1 | 17,775.5 | 18,029.5 |
| 0.5 | 12,238.1 | 13,934.4 | — |
| 0.7 | 10,656.5 | — | — |
| 0.9 | 10,732.6 | — | — |

20k では λ を上げるほど単調に悪化（λ0.5 で −7.3%、0.7/0.9 で −19%）。100k の λ0.3 は seed 1 で +1,694.4、seed 2 で −75.0（平均 +809.7）で
λ0 の seed 間差 ±1,012 の内側。λ0.5 は 100k でも −13.3%（best tile 1024 止まり）。総 moves も λ とともに減る（20k: 7.31M → 5.51M）——
trace が末尾の短い trajectory に長く効き、伸びる方向に働かない。

副産物: **収束済み net の fine-tune（`rlam` = resume + `replay_k`）は λ に関係なく即発散**する（`par` で 2,552/20,000 局、serial で
5/20,000 局で `|w| > 1e6`）。online 側の bootstrap が自分の 1-ply `pick.value` で、stale な盤面に replay が乗る形になるため（`deepStep` の
注記と同じ機構）。「収束済み net を refinement する」という論文の前提自体が今の self-play bootstrap では測れず、測るには `tnet` の凍結
bootstrap か teacher label（`tch` / `dist`）で target を切る必要がある。

**判定: no-go**（`sweep_lambda` は既定 0 の opt-in、variant とテストだけ残す）。

## 4-ply の spawn を有限個サンプルすると同じ予算で deep3 に勝てない（#320）

#267 の full-width `deep4` は `deep3` の約 26 倍の葉を読み実測でも負けたので、評価関数と合法手を変えず **chance node の spawn だけを
有限個サンプル**して 4-ply を 3-ply と同じ時間予算に収める案を試した。

実装（`Search` / `Depth` / `Options`、row 21–26）:
- 各 chance node で branch を**重み付き・非復元抽出**。重みは `cprob × spawn.p`（2 タイル 0.9 / 4 タイル 0.1 を空きに均等）。
  Efraimidis–Spirakis の key `-log(u)/p` を全 branch で計算し小さい順に K 個を残す（`sampleMask`）。
- 残した branch の p の和で**残存 mass に再正規化**するので、kept 内の 2:4 は 0.9:0.1 のまま、スケールは full-width の平均と揃う。
  復元抽出ではないので K がそのまま葉の分岐数。
- 乱数は**ゲームの spawn tape を消費しない**。node の board hash・chance depth・`sample_seed`（既定 `0x9e3779b97f4a7c15`）から splitmix64 で
  作る per-branch 一様乱数なので同じ盤面・深さ・seed は常に同じサンプル → 再探索は同じ手、node TT の値と一致、`pairrow` の A/B は
  同じ tape で比較できる。`cprob` は key に混ぜない（全重みを同倍するだけでサンプル集合も再正規化値も変わらない）。
- `ValueCache` の key は不変（葉はサンプルに関係なく net の exact V）。`sample = 0`（既定）は bit-identical。
- `sample_min_depth`（既定 1 = すべての spawn 層）を 2 にすると**葉の直上の spawn 層だけ full width** になり、最後の 1 手が死ぬかを
  正確に残したまま深い層だけ間引ける（K=2 + min depth 2 が K=3・全層とほぼ同じコスト）。

スクリーニング（1 局 seed 9000、同梱 net）:

| 方策 | row | score | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: |
| `deep3` + TT | 15 | 80,708 | 11,914.3 | 42.69 |
| 4-ply K=2 全層 | 21 | 71,420 | 2,938.7 | 10.47 |
| 4-ply K=3 全層 | 22 | 79,540 | 8,500.2 | 30.46 |
| 4-ply K=4 全層 | 23 | 168,352 | 16,161.9 | 57.80 |

K=3 が deep3 の 0.71 倍の葉・0.71 倍の時間で予算に最も近い（K=4 は 1.36 倍で超過）。以後 K=3 を本命、K=2 + min depth 2 を対照にした。

ペア測定（row 15 = A、row 22 = K=3 = B、同じ tape、12 局）: A 153,229 / 10 万点超 10/12、B 105,217 / 4/12、ms/move 比 B/A = 0.78。
平均差 **−48,012.3**（stderr 21,388.0、2 勝 10 敗、`mean + 2σ = −5,236 < 0` で 95% 水準でも deep3 より悪い）。row 25（K=2・
min depth 2）は 4 ペアで **0 勝 4 敗、−100,932 点**（sd 85,815）。

**原因**: サンプルが**死ぬ枝を消す**。空き 6 のノードは 12 branch で 4 タイル枝の重みは 0.1/6、K=3 の非復元抽出で 4 タイル枝が 1 本入る
確率は約 5%（6 本のどれかでも 25% 前後）。残り 3/4 のノードは 4 タイル spawn を見ないまま「安全」に再正規化され、さらに max が
ノイズの乗った推定の上振れを選ぶ（sparse sampling の optimism）。full width が守っていた「最後の 1 手が死ぬ確率」を層ごとに薄く
してしまう。B の負け方は揃っており、12 局中 8 局が 75,560–80,488 点（4096 止まり、3,500–3,700 手）に密集する。

**判定: 不採用**（row 21–26 は opt-in で残す）。次に試すなら K を増やすのではなく「4 タイル branch を必ず 1 本残す層化サンプル」か
「root の各手で同じサンプル集合を共有する common random numbers」で、比較ノイズと tail の欠落を分けて潰す。

## 探索の盤面を packed u64 にしても上限は 5%（#316）

`sample`（1 ms 間隔、macOS）で `nn.bestMoveWithCache` の top-of-stack を数えた。同梱 128/32 net、
`-Doptimize=ReleaseFast`、固定 4 局面（終盤セットは 16384 / 32768 を含む 4 局面）。

| 探索 | 局面 | samples | `nn.forward` | `core.GameState.slide` | `_platform_memset` | `_platform_memmove` | その他 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-ply | 序中盤 4 | 6,022 | 5,569 (92.4%) | 227 (3.8%) | 62 (1.0%) | 33 (0.5%) | 131 |
| 2-ply | 終盤 4 | 6,005 | 5,567 (92.7%) | 178 (3.0%) | 87 (1.4%) | 42 (0.7%) | 131 |
| deep3 | 序中盤 4 | 577 | 542 (93.9%) | 18 (3.1%) | 5 (0.9%) | 0 | 12 |

盤面のコピー・行変換・move は `slide` + `memset` + `memmove` で 5% 前後で、TT key の hash は上位に
現れない。探索を u64 の 4-bit 盤面にしても、葉の net は 16 マス配列を one-hot にするので pack/unpack の
変換は `forward` と同じ支配経路に残る。wasm も同じ Zig コードで、SIMD が無いぶん `forward` の比率は
上がる方向にしか動かないため、wasm の profile は判定を変えないと判断して省いた。

**判定: 不採用（試作しない）**。上限 5% のために探索・TT key・合法手・65536 以上の fallback を二重化する
代償に見合わない。node key を速くするなら、まず `Search` の key 計算そのものを測るのが先。

## 公開ページの平均スコア表示を現行 net に更新（#344）

`policy_info.score` の `nn2` / `nn3` は 2026-10-31 の ranking（seed 1000、5×20、旧 64/32 net）の値のままだった。
11/6 の 128/32 net 差し替え（#233）は重みと golden test を更新したが、この表示文字列は更新していなかった。
デプロイ済み wasm は 128/32 を埋め込んでいるので、ページの「平均 82,772 点 / 116,205 点」は現行 net より
低く見えていた。

同梱 128/32 net を固定した 40 局（seed 9000–9019 / 9100–9119、各 20 局、非ペア）の実測に合わせる:

| 表示 | policy | 40 局 avg_score | 8192 | ms/move |
| --- | --- | ---: | ---: | ---: |
| `nn2` | `deep`（eval row 2） | 121,569.2 | 25/40 | 0.884 |
| `nn3` | `deep3` + node TT（eval row 15） | 137,341.6 | 33/40 | 19.326 |

`nn2` / `nn3` は探索の深さが違うだけで、どちらも同じ net。ページの文字列を `平均 121,569 点` /
`平均 137,342 点` にし、README と静的ページのコメントの条件も「seed 9000–9019 / 9100–9119 の 40 局」に
揃えた。探索・学習・既定の方針は変えていない。

## n-tuple の全対称和 read-out は同じ 1M ゲームで 3 倍（#322）

n-tuple は D4 対称な盤面に対して変換のうち **canonical minimum の 1 つだけ**を index にしていた。8 変換すべての index を
合算する read-out を opt-in で実装し（`Symmetry = .canonical | .summed`、CLI `summed` / `widesum`、PR #342 = 5bef85f）、
同じゲーム数で学習し直して比べた。

- `Entries{canonical, summed}` を 16 セル走査 1 回で作る。`valueSummed` は 8 変換の index を重複込みで合算する。
- 学習は summed のとき各 index を `lr*delta/(8*n_tuples)` 動かす。1 パターンあたりの合計は `lr*delta` で canonical と同値なので、
  学習率スケールは変えていない（1 ゲームあたりに触る index は 8 倍）。
- 表のレイアウトは canonical と同じ（`wide` = 129.25 MiB）。学習済み重みの意味だけが変わる。TC(λ) / delayed TD(λ) は
  canonical index 前提なので併用を `assert` で拒否する。
- 推論コストは 1 葉あたりほぼ同じ。学習は **4.0 倍遅い**（50k ゲームで 18.7 s → 74.9 s、1M で約 65 分）。

学習 train seed 1・lr 0.01・1M ゲーム、評価は seed 9000/9100/9200/9300 の各 20 局（同じ variant で 1-ply と depth 2）:

| 学習 | eval | 9000 | 9100 | 9200 | 9300 | 平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `wide`（canonical） | 1-ply | 13,945.4 | 16,713.8 | 14,229.2 | 15,361.4 | 15,062.5 |
| `wide` | depth 2 | 31,287.8 | 39,134.0 | 37,630.8 | 33,598.2 | 35,412.7 |
| `widesum` | 1-ply | 64,809.2 | 63,400.2 | 72,593.4 | 72,731.0 | 68,383.5 |
| `widesum` | depth 2 | 110,408.6 | 101,242.6 | 105,188.0 | 104,421.8 | 105,315.3 |

参照として `wide` 3M（同 seed）は 1-ply 17,107.2 / 16,847.6、depth 2 44,606.4 / 36,625.6（seed 9000/9100）。
3M は `widesum` だと約 5 時間かかり `docs/measurement.md` の 4 時間上限を超えるため、比較は 1M に揃えた。

- depth 2 で **35,412.7 → 105,315.3（3.0 倍）**、1-ply で 4.5 倍。8192 は seed 9000 の depth 2 で 9/20（対照 0/20）、
  4 seed すべてで best tile 8192（対照は 4096 止まり）。
- 4 seed の平均差は per-game stderr（2,000〜4,000）に対して 20σ 超。train seed 2 は未実施。
- 1 行の depth 2 は leaves/move 5,284.9・ms/move 0.43（同じ `wide` 1M の対照は 6,283.7・0.72。別プロセス計測なので
  比は目安）。手数が 4,800 手まで伸びるため 1 局の wall は長くなる。
- 解釈: 8 変換の平均は推論時の価値の分散を下げ、価値が盤面の向きに依存しなくなる。学習量（1 パターンあたりの delta）は
  変えていないので、伸びは「8 オービットすべてに更新が届く + 推論が平均になる」ぶん。

**判定: 採用（opt-in の `widesum` / `summed` として出荷、既定の canonical と同梱表は不変）**。既定を summed にするには
学習済み 129 MiB の表を同梱する必要があるので、量子化（#346）と蒸留（#347）の結果を見て別に決める。

## L 字 6 マスを 8 本目に足しても 1M ゲームでは seed 変動を超えない（#323）

`.wide` の 7 本は矩形だけで、L 字 6 マス（`{0,1,2,4,8,12}`）の orbit は 1 本も入っていない。8 本目として足す opt-in を実装し
（`Set.lshape`、CLI `lshape` / `lshaperesume`、PR #341 = f33a7f6）、`.wide` のファイルレイアウトは変えずに（`wide_count = 7`）
新しい表を 1 本追加した。表は `wide` の 129.25 MiB から **193.25 MiB（1.50 倍）**。

1M ゲーム・train seed 1・lr 0.01・TD(0)/canonical、評価は seed 9000/9100/9200/9300 の各 20 局（`wide` の対照は #322 の節と同じ run）:

| seed | `wide` 1-ply | `lshape` 1-ply | `wide` depth 2 | `lshape` depth 2 |
| --- | ---: | ---: | ---: | ---: |
| 9000 | 13,945.4 | 16,781.8 | 31,287.8 | 39,256.8 |
| 9100 | 16,713.8 | 15,691.0 | 39,134.0 | 40,705.6 |
| 9200 | 14,229.2 | 13,054.4 | 37,630.8 | 36,041.4 |
| 9300 | 15,361.4 | 13,675.6 | 33,598.2 | 42,889.8 |
| 平均 | 15,062.5 | 14,800.7 | 35,412.7 | 39,723.4 |

- depth 2 は平均 **+4,310.7（+12.2%）** だが per-seed の差は +7,969.0 / +1,571.6 / −1,589.4 / +9,291.6 と符号が揃わず、
  paired の stderr ≈ 2,505 で `mean − 2σ ≈ −699 < 0`。`docs/measurement.md` の採用線（≈ +15,000）には遠い。
- 1-ply は平均で −261.8（−1.7%）と改善なし。8192 到達は 4 seed × 20 局で 0（best tile も全て 4096）。
- 費用は表 1.50 倍・ゲームあたりの index アクセス 8/7 倍・1M ゲームの学習が 21 分（`wide` は 14 分、同じ機械の wall）。

**判定: 見送り**（`lshape` / `lshaperesume` は opt-in で残す）。#106 の「矩形 7 本が実質上限」という結論は、L 字を 1 本足しても
1M ゲームでは覆らない。次に試すならパターン追加ではなく、#322 の summed read-out のように**既にある 8 変換を使い切る**方向。

## temporal coherence は 1-ply を 18% 落とし depth 2 の伸びも seed 変動内（#288）

Sutton らの temporal coherence（TC）を opt-in の学習則として実装し（`Learner.temporal_coherence`、CLI `widetc` /
`widedeep_tc`、λ = 0.5 固定、PR #330 = 既にマージ済み）、既定の TD(0) と同じ条件で比べた。線形 TD の枠組みに
h-state の適格性トレースを足すだけで、パターン・表・read-out は変えていない。

1M ゲーム・train seed 1・lr 0.01、評価は seed 9000/9100/9200/9300 の各 20 局（`wide` の対照は #322 の節と同じ run）:

| seed | `wide` 1-ply | `widetc` 1-ply | `wide` depth 2 | `widetc` depth 2 |
| --- | ---: | ---: | ---: | ---: |
| 9000 | 13,945.4 | 11,833.4 | 31,287.8 | 34,208.0 |
| 9100 | 16,713.8 | 13,253.4 | 39,134.0 | 35,129.8 |
| 9200 | 14,229.2 | 12,893.6 | 37,630.8 | 42,311.8 |
| 9300 | 15,361.4 | 11,219.6 | 33,598.2 | 40,678.6 |
| 平均 | 15,062.5 | 12,300.0 | 35,412.7 | 38,082.1 |

- 1-ply は平均 **−2,762.5（−18.3%）** で 4 seed すべて負け（同符号）。greedy の自己対戦で「楽観的な値」が失われるぶん、
  即時 1 手読みの質が落ちる。
- depth 2 は平均 +2,669.4（+7.5%）だが per-seed 差は +2,920.2 / −4,004.2 / +4,681.0 / +7,080.4 と符号が揃わず、
  paired stderr ≈ 2,345 で `mean − 2σ ≈ −2,021 < 0`。
- `+1 spawn lookahead` も 30,732.8 → 22,938.6（seed 9000）で 4 seed とも 23,000 前後に張り付き、対照より明確に悪い。
- 費用は表も学習時間もほぼ同じ（1M ゲームで 19 分、`wide` は 14 分）。メモリ増は h-state の数だけで無視できる。
- 8192 到達は 0/80。

**判定: 不採用**（`widetc` / `widedeep_tc` は opt-in で残す）。λ = 0.5 固定・1M ゲームでは、greedy 運用の損失を depth 2 で
取り返せていない。λ や replay 長を同時に振るのはこの issue の範囲外（#106 の結論「学習則より read-out とパターン」と整合）。

n-tuple には `pairw` 相当の共通 tape harness が無いため paired 比較は seed ごとの 20 局で代替した。

## delayed TD(λ) は同じ 1M ゲームで depth 2 を 38% 伸ばす（#290）

TC(λ) の実装と同じ論文系譜にある delayed TD(λ)（履歴 h+1 個の TD 誤差を溜め、最も古い afterstate に λ 減衰付きの
和で 1 回だけ更新を当てる）を opt-in で実装し（`Learner.delayed_td_lambda`、CLI `widedelay`、λ = 0.5・horizon = 3 固定、
PR #331 = 既にマージ済み）、素朴な TD(λ) reference との一致テスト（`trainTdLambdaReference`）を付けてある。

1M ゲーム・train seed 1・lr 0.01・TD(0)/canonical、評価は seed 9000/9100/9200/9300 の各 20 局（対照 `wide` は #322 の節と同じ run）:

| seed | `wide` 1-ply | `widedelay` 1-ply | `wide` depth 2 | `widedelay` depth 2 |
| --- | ---: | ---: | ---: | ---: |
| 9000 | 13,945.4 | 16,865.6 | 31,287.8 | 46,272.6 |
| 9100 | 16,713.8 | 15,378.2 | 39,134.0 | 51,835.2 |
| 9200 | 14,229.2 | 14,468.0 | 37,630.8 | 43,111.6 |
| 9300 | 15,361.4 | 14,950.6 | 33,598.2 | 54,096.8 |
| 平均 | 15,062.5 | 15,415.6 | 35,412.7 | 48,829.1 |

- depth 2 は平均 **+13,416.4（+37.9%）**。per-seed 差 +14,984.8 / +12,701.2 / +5,480.8 / +20,498.6 は 4 seed とも同符号で、
  paired stderr ≈ 3,158、`mean − 2σ ≈ +7,101 > 0` で 95% 水準を超える。
- 1-ply は平均 +353.1（+2.3%）で悪化なし。8192 は seed 9100 の depth 2 で 1/20（対照 0/80 全体）。
- `+1 spawn lookahead` は 30,732.8（対照 seed 9000）に対し 24,290.2–31,233.2（平均 27,745）でやや弱い。
- 処理量: 同じ 200k ゲームを冷起動から回すと `wide` 161.2 s に対し `widedelay` 115.6 s（1.40 倍速）。ただしゲーム長が
  変わるので純粋な実装コストではない。実装は「state ごとに 1 回の集約更新」で TD(0) と同じ更新回数、追加メモリは
  h+1 = 4 個の `Indices`（無視できる）。1M ゲームの学習は 20 分（`wide` は 14 分、同じ機械の wall）。
- λ = 0.5・horizon = 3 は固定。λ と horizon の同時掃引はこの issue の範囲外。

**判定: 採用**（opt-in の `widedelay` として出荷、既定の TD(0) は不変）。#322 の summed read-out は canonical index 前提の
delayed 実装と併用できない（`assert` で拒否）ので、**併用解禁が次の最有力**（summed 単独で 3.0 倍、delayed 単独で 1.38 倍）。

## 行テーブル評価の packed 探索は 3-ply を 2.5 倍速くする（#349）

#316 の測定では NN 探索の 92〜94% が `nn.forward` で、盤面を u64 にしても上限は 5% だった。葉が net で
ある限り探索の作りは時間を動かさない。逆に葉を表引きにすれば探索側の速さがそのまま出る。#349 は
その確かめで、nneonneo の実装（3〜14-ply、葉は 8 回の表引き）と同じ形を作って比べた。

実装は `ai/solver/bitboard.zig`（u64 の 4-bit 盤、行 16-bit の merge delta を左右 2 表で 256 KiB、
行特徴を u64 に詰めて 512 KiB）と `ai/solver/bb_main.zig`（`zig build bb`）。評価は `evaluateW` の
行ローカル分解で、行内の順序罰・merge・単調性・合計は行表から、行間の上昇だけ境界項で足す。
スネーク経路の奇数行は行内の上昇も逆順に数えるので、特徴表は反転した行を引く（ここを first/last
だけ反転させると 1 行あたり数点ずれ、3-ply の平均が数百点変わる）。

一致の確認は 2 本: `evalState` が `evaluateStateW` と全 65536 行で一致すること（テスト）、1-ply が
参照 `expectimax` と同じゲームになること（同一 seed で score と最大タイルが一致、テスト）。同梱
128/32 net、seed 9000、40 局（10 runs × 4 局）、`-Doptimize=ReleaseFast`、逐次 1 本。

| 探索 | depth | 40 局 avg_score | 8192 | ms/move | 壁 moves/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `expectimax_tt`（参照、行スキャン葉） | 3 | 58,501.2 | — | 2.1 | 2,120 |
| packed + 行テーブル葉 | 3 | 62,123.2 | 4/40 | 0.8 | 5,510 |
| packed + 同梱 net 葉 | 2 | 92,007.3 | 14/40 | 5.0 | — |

葉 1 回は 30 ns（3,370 万回/秒/スレッド）。nneonneo の 1 move eval が約 100 ns なので、葉の速さは
同級になった。差は深さと評価にある。ただし 3-ply の差 +6.2% は 40 局の stderr（±7,500 前後）の中に
入るので、**強さは変わらず速さだけが成果**。

net 葉に差し替えると 2-ply で 5.0 ms/move、92,007 点で、`nn2`（0.884 ms/move、121,569 点）に
速度でも点でも負ける。探索の枝刈りが緩く葉数が 6 倍近いためで、探索を速くしても葉が net のままでは
#316 と同じ壁に戻る。

wasm へは出さない。表だけで 768 KiB（merge 256 + 特徴 512）、置換表 1 MiB で、初期 2.44 MiB・
`memory.grow` なしの予算に入らないうえ、点は 62,123 で `nn2` の 121,569 を下回る。

**判定: 採用しない（wasm の既定は `nn2` / `nn3` のまま）**。ただし「探索の速さは律速ではない」を
測って示したので、次の一手は学習（#346 / #347 / #350）に寄せる。

## 全 spawn 期待値の TD(0) は同じ 20k ゲームで 2-ply を 2 倍にする（#321）

`expspawn` は afterstate の target を「実 spawn の標本」から「全空きマス × {2: 0.9, 4: 0.1} の期待値」に
置き換える（`Options.expected_spawn`、`expectedSpawnValue` が `bestAfterValue` を平均する。spawn RNG は
消費せず、重みも固定）。盤面 1 枚について最大 32 分岐 × 最大 4 手の forward を回すので、1 手あたりの
計算は素直に 2 桁増える。

同条件（128/32、`par`、train seed 1、20k ゲーム、lr 0.001）で `base` と `expspawn` を学習し、
pairw 20 局（同一 spawn tape）と非ペア 2-ply 20 局で比べた:

| net | 1 ゲームの move 数 | 学習 wall | move/s | 非ペア 2-ply seed 9000 | seed 9100 | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` 20k（対照） | 523.8 | 219.1 s | 47,800 | 30,655.0 | 31,771.2 | 1.35 / 1.38 |
| `expspawn` 20k | 863.9 | 2,890.5 s | 5,977 | 61,617.4 | 57,553.2 | 1.14 / 1.18 |

- pairw: `mean diff = +23,038.4 ± 5,787.7`（stderr）、better/worse = 17/3、`mean − 2σ = +11,463 > 0`。
  非ペア 2-ply も両 seed でほぼ 2 倍、8192 は 1/20（対照 0/20）。
- 学習コストは 13.2 倍（wall）、move あたり 8.0 倍。ゲームが長くなった分（1.65 倍の move 数）を除いた
  純粋な per-move コストは約 4.8 倍。
- **lr 0.003 では 2,081 ゲームで発散する**（`diverged at 2081/50000 games (non-finite or |w| > 1e6)`）。
  次元が 32 の one-hot 入力に対して target の分散が標本 TD より小さく、同じ lr では歩幅が過大になるため。
  lr 0.001 では 20k ゲーム発散せず、`base` 側も同 lr に揃えてある（対照の公平性のため）。
- 20k ゲームでは同梱 net（300k ゲーム、113,682.2）の 54% に届くところまで。コスト 13 倍を考えると
  300k ゲームで追いつくには 12 時間規模が要る。

**判定: 採用**（opt-in の `expspawn` として出荷、`ExpectedSpawnRequiresPlainTd1` で他の target 変更とは
排他のまま。既定は `base` の標本 TD(0)、lr 0.003 の既定 recipe も不変）。同じゲーム数で 2 倍という結果は
「target の分散を下げる方向が効く」ことの直接証拠なので、#347 / #350 の蒸留側でも target の平滑化として
参照する。配布 net を `expspawn` で作り直すのはコスト 13 倍なので、この issue の範囲では見送る。

## f32 重みと f32x4 の葉で wasm の探索を 1.4 倍速くする（#348）

`nn.forward` は葉 1 回あたり 48 KiB の f64 重みを読み、256 本の行内積を足す。f32 にすれば読む量が
半分になり、4 レーンに割れば依存の鎖も切れる。#348 はその 2 つを分けて測った。

実装は `nn.Net32`（f32 の同じ 128/32 構造）と `nn.forwardF32`（第 1 層は `@Vector(4, f32)` のレーン
別加算、第 2 層は積和 + `@reduce(.Add)`、`-Dnn-simd` のときだけ SIMD）、`2048-NF\0` の f32 ファイル
形式（`encodeF32` / `decodeF32` / `saveF32` / `loadF32`、`zig build nn-f32` で書き出しと計測）、
`Value.f32` と `solver.nnValue()`。学習は f64 のままで、重みだけを窄める。wasm では f32 ファイルを
埋め込まず初回利用時に f64 から窄める（埋め込むと +146 KB になるため）。

変換の誤差は重み 37,057 個で worst 6.996e-7（f32 の丸めだけ）。10,600 盤面の |ΔV| は平均 2.1e-6・
最大 1.1e-5、手が変わったのは 0（near tie 68 件でも 0）。40 局 8 万手では avg_score 46,695 対 47,106、
手数 80,024 対 80,025 で、80,024 手のうち 1 手だけ差が出た。

| 構成 | native ns/leaf | wasm nn2 ms/move | wasm nn3 ms/move | wasm サイズ |
| --- | ---: | ---: | ---: | ---: |
| f64（既定） | 4,405.8 | 7.91 | 287.78 | 574,807 B |
| f64 + `-Dnn-simd` | 3,943.8 | 8.28 | — | 572,942 B |
| f32 | 4,367.9 | 12.45 | — | 575,469 B |
| f32 + `-Dnn-simd` | 668.5 | 5.36 | 205.79 | 573,604 B |

wasm は node 24（V8）で 40 局 8 万手（nn2）と 2 局 501 手（nn3）、`scripts/wasm-nn-bench.mjs`。
f64 の SIMD は速くならない（3,943.8 ns と 8.28 ms/move は誤差）。f32 も SIMD 無しでは速くならない
（V8 が f64 の縮小版を同じように動かす）。**f32 と f32x4 が揃ったときだけ 1.4 倍**になる。

**判定: 採用**（wasm の既定を `-Dnn-f32 -Dnn-simd` にする。サイズは 1.2 KB 減、点は同じ、探索は
1.4 倍速い）。native の既定は f64 のまま（668 ns は `--release` の 8 コア機械で 1 スレッドの値で、
native の律速は探索ではなく評価本数だから）。f32 ファイルは形式の参照物として同梱し、テストで
f64 から窄めた結果と一致することを固定する。

## PopArt 型の target 正規化は同じ 50k ゲームで 2-ply を 58% 落とす（#289）

#240 / #241 で value の標準偏差が 1 桁ずれると学習が鈍ることが分かっていたので、target を running
平均・分散で正規化して出力を戻す PopArt を opt-in（`popart` / `popartresume`、sidecar は
`<weights>.popart`）で入れ、同じ 50k ゲームで比べた。学習は serial（PopArt の EMA は手をまたぐ状態
なので `par` と併用できない。対照も serial に揃えた）。

| 学習（50k、lr 0.003、seed 1） | moves | 学習 wall | 2-ply 9000 | 2-ply 9100 | 8192 | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base`（対照） | 61,177,485 | 1,497.5 s | 103,715.0 | 97,263.8 | 10/20, 9/20 | 1.13 |
| `popart` | 41,005,310 | 1,133.8 s | 43,616.0 | 41,329.2 | 0/20, 0/20 | 1.35 |

正規化そのものは動いていて、target の μ=12.425 / var=32.816（σ=5.728）に対し value の μ=12.429 /
var=32.633（σ=5.713）で、分布は追従している。それでも手数が 4,496 → 2,120 に縮み、点は 58% 落ちた。
paired 20 局（seed 9000、A=`base` B=`popart`）は **0 勝 20 敗**、mean diff −47,429.2 ± 6,001.4
（`mean − 2σ = −59,432.0`）。

落ちた理由は target の分散ではなく、正規化で失われる「点そのものの大小」だと考えている。2-ply の
探索は子局面の値を比較するだけなので、単調変換は順位を変えない。ところが学習では、正規化した値を
戻す係数（σ と μ）が EMA で動くため、同じ局面の target が手を追うごとに違う値へ動く。終盤の 1 手
（score delta が 100 点規模）と序盤の 1 手（数点）を同じ lr で扱う情報が消え、深い局面の差が潰れる。

**判定: 採用しない**（`popart` / `popartresume` は実験として残すが、既定は `base`、lr 0.003・50k の
recipe も不変）。値のスケールを揃える目的は #321 の `expspawn`（target の分散を下げる方向で 2 倍）が
すでに満たしている。

## 4×6-tuple の n-tuple は 20M ゲームでも wide の 1M に届かない（#346）

`four6`（6 マスを 4 本、4 × 16^6 = 67,108,864 エントリ、int16 で 134 MiB）を `four6stage`
（lr 0.1、50% で ×0.1、75% で ×0.01、5M ゲームごとに checkpoint）で 4 時間回した。25M ゲームの
予定だったが、1,386 games/s では 4 時間で 20,030,000 ゲームに届いたところで止め、20M の
checkpoint を採点した（seed 9000 / 9100、各 20 局）。

| 学習ゲーム数 | 1-ply (9000) | depth 2 (9000) | 1-ply (9100) | depth 2 (9100) |
| --- | ---: | ---: | ---: | ---: |
| 1M（lr 0.01 線形、`wide` と同条件） | 6,533.8 | 25,656.6 | — | — |
| 5M | 11,446.2 | 30,642.6 | — | — |
| 10M | 10,815.2 | 35,883.8 | — | — |
| 20M | 12,266.4 | 37,784.8 | 11,906.2 | 39,184.6 |

対照 `wide` 1M（7 本 + 2x3 2 本 + L 字、lr 0.01 線形、4 seed 平均）は 1-ply 15,062.5 / depth 2
35,412.7（seed 9000 で 13,945.4 / 31,287.8）。1-ply は 5M から 20M で 11.4k → 12.3k（+7%）しか
動かず、100M へ外挿しても +3% 程度。250k 級は 20 倍以上遠い。depth 2 は 20M で wide 1M と同水準
（seed 9000 で +6,497、9100 で +51）だが、それは探索が埋める差で、表そのものは負けている。

速度は開始直後 4,854 games/s（表が空でキャッシュに載る）、15M〜20M で 1,300〜1,700 games/s、平均
1,386 games/s。100M は約 20 時間で 4 時間予算の 5 倍。f32 の表は 268 MiB、深さ 2 の評価中のピーク
RSS は 770 MiB（表 256 MiB + 探索の値キャッシュ）。

**判定: 採用しない**。6 マス 4 本では 1-ply の分解能が足りず、ゲーム数を 20 倍にしても 7〜8 本の
`wide` に追いつかない。`four6` / `four6stage` は実験として残す。

## n-tuple 1-ply を教師にした蒸留は 128/32 を 57% 落とす（#347）

2-ply self-play の 65,536 局面（max tile ≥ 4096、`dumpp2`、lr 3e-4 で 30 ゲーム・122,139 手。
lr 3e-3 は 1 ゲーム目で発散する）を `four6` の 10M 表で価値付けし（spawn 期待値で mean 6.269、
range [−2.680, 11.967]）、`dist` で 20,000 ゲーム・every 4 / div 3・lr 3e-3 蒸留した。

| 方策 | 9000 | 9100 | 8192 | ms/move |
| --- | ---: | ---: | ---: | ---: |
| 同梱 128/32 | 113,682.2 | 129,456.2 | 11/20, 14/20 | 1.96 |
| 蒸留 20k | 49,125.2 | 47,339.4 | 0/20 | — |

paired 20 局（A=同梱、B=蒸留）は **0 勝 20 敗**、mean diff −69,033.2 ± 8,651.8。

教師（n-tuple 1-ply）の実力は 1-ply で 12.3k、生徒の 2-ply は 113.7k。教師のほうが 1 桁弱く、
蒸留は生徒を弱い評価関数へ引き戻すだけだった。蒸留は「生徒より強い教師」が前提で、n-tuple の
1-ply は `four6` が 20M で 12k に届いても 2-ply の 128/32 には遠い。同じ dump を deep3 の探索価値で
価値付けし直すのが #350。

**判定: 採用しない**（`dist` / `tch` の経路は実験として残す）。

## deep3 の探索値を蒸留しても 128/32 は 40k 落ちる（#350）

2-ply self-play の 65,536 局面（`dumpp2`、max tile ≥ 4096）を同梱 net 自身の deep3 探索で価値付けし
（`tch` の既定モード、65,536 サンプル、6.6 ms/サンプル、431.7 s）、`dist` で 20,000 ゲーム・
every 4 / div 3・lr 1e-3 蒸留した（lr 3e-3 は 1,705 ゲーム目で発散）。

| 方策 | 9000 | 9100 | 8192 | ms/move |
| --- | ---: | ---: | ---: | ---: |
| 同梱 128/32 | 113,682.2 | 129,456.2 | 11/20, 14/20 | 2.07, 2.12 |
| deep3 蒸留 20k | 84,611.4 | 75,101.6 | 3/20, 1/20 | 2.77, 2.88 |

paired 20 局（seed 9000、A=同梱、B=蒸留）は **3 勝 17 敗**、mean diff −40,183.4 ± 10,883.7
（`mean − 2σ = −61,950.8`）。ms/move の +20% は手数が縮んだぶんの 1 手あたり固定費で、探索の計算量は
同じ。

#207 の `dist`（458,752 サンプル、同じ deep3 モード、lr 3e-3）は +1,184 ± 9,370 の引き分けだった。
サンプルを 1/7 にし lr を 1/3 にした今回は明確に負ける。原因は教師の水準ではなく値の意味の違いで、
deep3 の探索値は「spawn 済み局面を 3 手先まで読んだ V」、TD(0) の target は「この手の再帰で得た
afterstate の V」で、蒸留は生徒の V を探索値へ寄せて 2-ply の比較に使う校正を壊す。

**判定: 採用しない**。200k 局面・深さ 5 の教師は 1 サンプル 6.6 ms の 10 倍以上（深さ 5 は 65,536 で
4 時間を超える）で 4 時間予算に入らず、65,536 で負けた方向がサンプル 3 倍で逆転する根拠も薄い。

## spawn をセル単位で層化しても 4-ply は deep3 に遠く及ばない（#353）

#320 の「4 タイル枝が消えるから負ける」という説明を切り分けるため、空きセルを一様に K 個選び、選んだ
セルは 2 と 4 の**両方**を必ず残す層化サンプルを実装した（`stratifiedMask`、`Options.stratified_cells`、
row 27 と 28 = K 1/2）。枝はセルごとに 2 → 4 の順に生成されるので、残した枝を元の確率で重み付けすると
0.9·mean(V2) + 0.1·mean(V4) になり、子の値が固定なら seed について不偏。`cutoff` と `mass_cutoff` は
0 にして 4 タイル枝を落とさない。乱数は board hash・chance depth・seed の純関数で、spawn tape を消費しない。

スクリーニング（1 局、seed 8000、同梱 net）:

| 方策 | row | score | moves | leaves/move | ms/move | node TT hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deep3` + TT | 15 | 155,692 | 6,437 | 10,254 | 38.47 | 19.7% |
| 4-ply K=3（#320） | 22 | 77,748 | 3,539 | 8,438 | 32.40 | 13.7% |
| 4-ply 層化 1 セル | 27 | 26,936 | 1,392 | 5,998 | 23.76 | 3.1% |
| 4-ply 層化 2 セル | 28 | 71,452 | 3,267 | 38,939 | 145.37 | 11.1% |

ペア測定（seed 9000、A = row 15、B = row 27、同じ tape、6 局）: 差 −114,660 / −64,532 / −102,440 /
−232,536 / −9,076 / −127,320、平均 **−108,427.3 ± 30,349.1**、0 勝 6 敗。A 154,869（8192 4/6、
10,318.9 leaves/move、39.53 ms/move）に対し B 46,442（8192 0/6、5,878.4 leaves/move、21.70 ms/move）。
葉も時間も 57% で済むが、点は 30% しか出ない。

**機構（仮説、未検証）**: 4 タイル比を保っても、chance node のセル被覆を 1/12〜1/6 に落とすと、max を
取る親の下では子の推定ノイズが上振れとして選ばれる。さらに同じ盤面・深さには同じセル集合が決定的に
選ばれるので、層を跨いで平均化されない。node TT の hit 率も 19.7% → 3.1% に落ちており、cprob を key に
含む表がサンプルごとに別エントリになることも効いている可能性がある（両者は分離していない）。

**判定: 採用しない**（row 27/28 は opt-in で残す）。#320 の「4 タイル枝の欠落」は主因ではなく、
spawn 層のセル被覆そのものが効いている、というのが本測定の読み。次に測るなら「root の各手で同じ
セル集合を共有する common random numbers」で比較ノイズを消し、被覆の効果だけを残す。

## 探索値は「局面」ではなく「手数」を説明しており、深さを上げても値はほとんど動かない（#356）

深さを上げても点が伸びない原因を切り分けるため、診断ツール `zig build nn-diag`（`ai/solver/nn_diag.zig`）
を追加した。1 局を 2-ply で打ちながら一定手数ごとに局面を採取し、各局面で

- `v_afterstate` = `nn.valueAt`（その盤面の葉の V）
- `v_deep` / `v_deep3` = `nn.scoreRootMoveValue` を 4 方向で最大化した探索値
- `outcome` = 同じ局面から `.greedy` の独立な継続を K 回打った最終スコア（`reward_scale` 1000 で正規化）

を CSV で出す。測定は 1 局・60 局面（25 手ごと）・K = 32、seed 7001、同梱 net。

| 指標 | 値 |
| --- | --- |
| `v_afterstate` mean / sd | 48.29 / 6.72 |
| `v_deep` / `v_deep3` mean | 48.45 / 48.45 |
| `outcome` mean / sd | 47.38 / 8.11 |
| `v_deep3 − v_afterstate` | +0.161（sd 0.386、最大 2.601） |
| `v_deep3 − v_deep` | +0.002（sd 0.065） |
| `v_deep3 − outcome` | +1.07（sd 4.11） |

- 全局面を通した相関は `v_deep3` vs `outcome` で Pearson +0.863 / Spearman +0.874 だが、これは
  **手数**が両方を動かしているだけ。手数帯で切ると 0–600 手 r = +0.52、600–1000 手 r = +0.39、
  1000–1500 手 r = +0.48、±100 手以内のペアでの順位一致は 130/230 = **0.57**（偶然の 0.5 とほぼ同じ）。
- つまり探索値の**順位**は「この局面が良い局面か」をほとんど当てておらず、ほぼ手数の関数になっている。
- 2-ply と 3-ply の値は平均差 +0.002、sd 0.065。探索を 1 層増やしても値は**動いていない**。
  値の広がり（sd 6.72）に対して探索が動かす量は 2.4%（afterstate → deep3）しかない。
- 較正は 1,070 点ぶん楽観（sd 4,110 点）。ただし継続が `.greedy`（1-ply）なので、これは
  「1-ply で続けた場合の実現点」との差であり、2-ply 自己対戦の値との差ではない。実際 `.deep` の
  継続では 1 局面だけ確認して平均 111.9（sd 33.3）で、V 58.4 を大きく上回った。値の絶対水準が
  継続方策に強く依存する以上、**楽観/悲観の数値は方策を明示しない限り意味を持たない**。

**読み**: #320（spawn の 4 タイル枝欠落）も #353（セル層化）も 4-ply の負けを説明するが、根はさらに
手前にある。2-ply と 3-ply の値が実質同一なので、深さを増やす操作は「ほぼ同じ値の並べ替え」に
なっており、max の取る差は推定誤差と同じ桁に埋もれる。探索の深さを上げる方向の改善は、値の関数形を
変えない限り構造的に効きにくい、というのが本測定の結論。次に効きそうなのは、値の差ではなく
**同一 spawn tape 上の 2 手のペア比較**（決定比較）で探索の寄与を測る方向（#354 のロールアウト、
#355 の異種 rerank もこの線に沿う）。

再現: `zig build nn-diag -Doptimize=ReleaseFast -- ai/solver/nn_weights.bin 60 32 25 7001`。

## 30k polish at the final lr (#autoresearch)

同梱 net を `resume` で 30,000 ゲーム、lr 0.0003（一定）で磨き直した（`base` と同じ per-move TD、
`par` sqrt 則、train seed 1、547 s）。ゲーム数・lr スケジュール・アーキテクチャは変えていない。

| eval (20 games) | shipped | polished |
|---|---|---|
| seed 9000 | 113,682.2 (11/20 8192) | **136,147.2** (17/20) |
| seed 9200 | 134,867.2 (15/20) | **144,437.4** (18/20) |
| seed 9300 | 125,321.2 (14/20) | **129,883.8** (16/20) |
| seed 9000, 40 games | 121,569.2 (25/40) | **135,032.0** (34/40) |

ms/move は 1.03 → 1.07（+4%）。1-ply も 60,864.6 → 62,810.4 と上がっており、#135 の
「微調整は 1-ply を上げ 2-ply を下げる」パターンとは違う。

注意: 同じ 30k/lr 3e-4 を train seed 4 でやると 134,058.2（−809、ほぼ同等）で、磨き直しの効果は
訓練軌道に依存する。採用したのは seed 1 の 1 個体で、レシピとしての再現性は未確認。ゴールデン
テスト（solver.zig の nn / nn2）と f32 ファイルは新しい net で記録し直した。

## 60k polish (second 30k pass)

同梱の 30k 磨き net に、同じ `resume` 30,000 ゲーム・lr 0.0003・train seed 1 をもう1周（566 s）。
4 シード 20 局の合計は 545,257.4 → **584,697.0**（+7.2%）、8192 到達 66/80 → 69/80。

| seed | 30k | 60k |
|---|---|---|
| 9000 | 136,147.2 | 135,419.4 |
| 9200 | 144,437.4 | **150,747.2** |
| 9300 | 129,883.8 | **144,828.0** |
| 9400 | 134,789.0 | **153,702.4** |

ms/move 1.06–1.15。9000 だけ微減なので、磨きは「まだ効くが飽和に近い」とみる。golden / f32 は
新しい net で記録し直した。

### 60k 磨き net のシード外検証

どの判断にも使っていない 2 シード（20 局）で、磨き前の 300k net と比較した。

| seed | 300k (0k) | 60k |
|---|---|---|
| 9500 | 118,945.0 (12/20) | **155,944.2** (19/20) |
| 9600 | 122,604.4 (14/20) | **151,678.0** (19/20) |

+31.1% / +23.7%。6 シード平均は 124.9k → 148.7k（+19%）。磨きの効果はシード選択の
産物ではなく、未知シードでも再現する。

### 同梱 net 更新後の表示スコア再測定（ページの嘘を消す）

60k 磨き net を同梱した後、`policy_info` の表示スコア（`nn` 69,717 / `nn2` 121,569 / `nn3` 137,342）は
旧 net の測定値のままだった。ブラウザのピッカーはこの文字列をそのまま出すので、実際より 19,694 点
低い強さを名乗っていた。文書化された手順（seed 9000、`resume`、`0,2` / `0,15`）で測り直した:

| policy | 旧表示 | 新表示 | 条件 |
|---|---|---|---|
| `nn`（1-ply） | 69,717 | **71,742** | 40 局 seed 9000 |
| `nn2`（2-ply） | 121,569 | **141,885** | 20 局 seed 9000 + 20 局 seed 9100 |
| `nn3`（3-ply + node TT） | 137,342 | **152,463** | 同上 40 局（9000: 157,429 / 9100: 147,497） |

nn2 の上振れは磨きの効果（seed 9000 は選定に使った 4 シードの 1 つ）。README と同じ 20+20 局
プロトコルに揃えた（9000 は 135,419.4、9100 は 148,349.8）。数字は「同梱 net で今測った値」に統一し、ページと実力の
乖離を残さない。

### 反復する兆候: 1-ply が上がり 2-ply が下がる平滑化（5例）

同梱 net の磨きとは別に、「価値関数を滑らかにする／平均する」系の変更は、5回とも同じ署名を出した:
1-ply は改善し 2-ply は悪化する。

| 変更 | 1-ply | 2-ply |
|---|---|---|
| 葉を8対称平均（`sym_leaf` #178） | — | 29,308.6（死 3/20） |
| 単一 run の SWA（avg4/8/16/32） | 64,190.6 → 84,518 | 134,867 → 118,982 / 112,633 / 84,518 / 74,840 |
| 低 lr で 300k（0.002 / 0.0028） | 54,423.8 / 55,792.6 | 101,526.4 / 113,191.8 |
| 60k の後に lr 1e-4 で 10k 尾 | 改善 | 9200 −8,287、9300 −3,598 |
| 別軌道 60k net との重み平均 | 71,091 / 66,575 / 68,412 / 75,099 | 132,255 / 151,912 / 140,198 / 145,380（合計 −2.6%） |

どれも「平均して滑らかにする」操作。1-ply は1手先のわずかな差を比較するので滑らかな `V` が効くが、
2-ply は**相手の最善手に対する2手目の差**を見るので、`V` の鋭い識別力（同じ盤面でも手番・空き数で
価値が跳ねる情報）が本質で、平滑化はそれを壊す。2-ply の改善は「平滑化」ではなく「識別力の獲得」
（60k 磨き）でのみ起きている。今後も 1-ply の改善を 2-ply の根拠にしない。

### 4シードで選んでも外れる: seed-2 磨きの教訓（#26 の追試）

60k 磨きを train seed 2 でもう一度やり、4 シード（9000-9400、選定に使用）で合計 609,407 と
同梱（584,697）を +4.2% 上回った。1-ply は −15% だったので採用しなかった（#26）。

その後、判断に一度も使っていない 9500 / 9600 で測ると **152,174.6 / 147,647.6** で、同梱の
**155,944.2 / 151,678.0** に両方負けた（−3,770 / −4,030）。**4 シードで選んだ差は選定効果**で、
外では反転する。20 局/シードの比較は ±4% の帯を持ち、4 シードでも +4% を確定できない。

以後、net の採否は「選定に使っていない 2 シードで両方勝つ」を必須にする（docs/measurement.md の
非ペア規則の強化）。1-ply の劣化は副次的だが、今回のように主指標の利得が選定効果のときは
判断材料として有効だった。

### ペア比較（`pairw`）で磨きの方向を確認

A = 同梱 60k 磨き net、B = 磨き前 300k net、`pairw` 10 局 seed 9000（同じ出現列を両者で再生）。
結果は mean diff（B − A）= **−9,852.0 ± 13,416.3**、B が勝ったのは 3/10。つまり**同梱 net が
+9,852 リード**で、方向は非ペアの +21,737（20 局 seed 9000）と一致する。10 局では 2σ = 26,833 に
届かず、docs の採否基準（mean diff − 2σ > 0）を満たすには 20 局必要。

注意: `pairw` のゲームは非ペア評価と同じ seed でも**同じ出現列ではない**（出現テープの消費順が
違う）。絶対値（155k〜176k）を非ペアの表と直接比べない。比べるのは差の符号と大きさだけ。

### 同梱 net の汎化（9 seed、すべて未使用 seed を含む）

20 局ずつ、seed 9000 / 9100 / 9200 / 9300 / 9400 / 9500 / 9600 / 9700 / 9800:

| seed | 磨き前 300k | 同梱 60k 磨き |
|---|---|---|
| 9000 | 113,682.2 | 135,419.4 |
| 9100 | 129,456.2 | 148,349.8 |
| 9200 | 134,867.2 | 150,747.2 |
| 9300 | 125,321.2 | 144,828.0 |
| 9400 | — | 153,702.4 |
| 9500 | 118,945.0 | 155,944.2 |
| 9600 | 122,604.4 | 151,678.0 |
| 9700 | — | 151,499.4 |
| 9800 | — | 144,591.8 |

9 seed 平均 148,528.9。比較可能な 6 seed では 124,146.0 → 147,827.8（**+19.1%**）。どの seed でも
135k を下回らず、8192 到達は 17〜19/20、2048 未満は 0/20。ベンチ seed 9200 は 9 seed のほぼ中央で、
最高値ではない（ベンチ用に選んだ seed ではない）。

### 終盤 3-ply（`phase_h6`）は 5 seed で利得なし＝棄却

`phase_h6` = 空き 4 以上は 2-ply、空き 3 以下は `phase_tight_cutoff` の 3-ply。同梱 net で測定:

| seed | 2-ply | h6 | 差 | 備考 |
|---|---|---|---|---|
| 9000 | 141,548.0 | 144,256.0 | +2,708.0 ± 8,531.5 | paired 20 局、10 勝 10 敗 |
| 9200 | 150,747.2 | 148,593.8 | −2,153.4 | 20 局、8192 18/20、3.29 ms/手（3.2 倍） |
| 9300 | 126,404.6 | 137,206.4 | +10,801.8 ± 10,050.1 | paired 20 局、12 勝 8 敗 |
| 9400 | 133,705.2 | 134,452.8 | +747.6 | paired 20 局 |
| 9800 | 145,885.6 | 149,881.6 | +3,996.0 ± 9,395.2 | paired 20 局、12 勝 8 敗 |

5 seed の平均 +3,220（=+2.2%）、いずれも 1.1σ 未満、代償は 3.2〜3.6 倍の ms/手。ベンチ seed では
わずかに負ける。**読みの深さはこれで打ち止め**（製品に 1 手あたりの時間予算を入れるなら別）。

注意: eval row の添字はずれた。4-ply の spawn sample 行が増えた後は h4 が 8、h6 が 9。
`pairrow` の A/B は args[11] / args[12] の**2 引数**で渡す（`2,9` の 1 引数ではない）。番号は
`nn_main.zig` の `all_rows` で必ず確認する（#353 が 27/28 に層化 4-ply を足したため、以前の
「row 27 = 4-ply spawn sample」という前提はもう成り立たない）。

### ペア比較 20 局（`pairw`）: 磨きの利得 +16,403

A = 同梱 60k net、B = 磨き前 300k net（`git show 017da7f^:ai/solver/nn_weights.bin`、
sha256 `c98ea27c…`）、20 局 seed 9000、同じ出現列を両者で再生。

- mean diff（**B − A**）= **−16,403.2 ± 13,079.5**、B が勝ったのは 7/20、902.5 s
- 非ペア 20 局の差（135,419.4 vs 113,682.2 = +21,737）と同じ向き・同じ桁
- docs の採否基準（mean diff − 2σ > 0）を満たすには 20 局では足りない（1.25σ）。
  1 局あたりの差が −91k〜+45k と広いため、2σ には 60 局前後が要る。**採否は 9 seed の
  非ペア集計（+19.1%、どの seed も負けない）で判断するのが実用的**。

注意: 以前の 10 局ペア比較は B に lr 4e-4 の磨き net を渡していた（`/tmp/old300k.bin` が
その学習の出力で上書きされていた）。磨き前 net は git から取り直すこと。

追試（同日）: `git show 017da7f^:… > /tmp/pre_polish.bin`（sha256 `c98ea27c…`）で 20 局を
再実行 → **−16,403.2 ± 13,079.5（B 7/13、852.9 s）** で全桁一致。上の 20 局の B は正しい。

### 磨きの train seed 分布（3 標本）: レシピに余力はない

同じ磨き前 net から 60k × lr 3e-4 を train seed 1 / 2 / 3 で回した 4 seed 合計:

| 標本 | 9000 | 9200 | 9300 | 9400 | 合計 | 8192 |
|---|---|---|---|---|---|---|
| seed 1（同梱） | 135,419 | 150,747 | 144,828 | 153,702 | **584,697** | 69/80 |
| seed 2 | 132,256 | 155,704 | 140,198 | 181,249 | 609,407 | — |
| seed 3 | 121,742 | 139,297 | 142,744 | 147,059 | 550,843 | 69/80 |

平均 581,649、標本 sd 29,300（±5%）。同梱 net は平均のすぐ上で、**磨き 1 回の当たり外れが
±5%**。seed 2 の +4.2% は上振れで、未使用 seed では負けた（#32）。つまり「磨きを何回か回して
最良を選ぶ」は選択バイアスで、分散を食い潰すだけで利得にならない。**このレシピは上限**。

補足: 300k base は 3 回の独立実行（553,202,634 moves）がすべて sha256 `c98ea27c…` で
**ビット一致**。同一 seed の再現誤差はゼロで、分散はすべて seed 選択に由来する。

### 容量は 128 が頂点（h1=160 は −38%）

`-Dh1=160` で同じレシピ（300k base + 60k 磨き、lr 3e-3 → 3e-4、par sqrt）を回した:

| seed | 9000 | 9200 | 9300 | 9400 | 合計 | 8192 |
|---|---|---|---|---|---|---|
| h1=160 | 86,882 | 93,071 | 89,585 | 92,080 | **361,618** | 19/80 |
| h1=128（同梱） | 135,419 | 150,747 | 144,828 | 153,702 | 584,697 | 69/80 |

−38%。base の自己対戦スコアは終盤 78k まで伸びるのに 2-ply は 93k 止まりで、**広げた分が
V の較正を壊す**（同じ lr/batch_scale では 160 幅に勾配が足りない）。96 も 192/256 も負けており、
**h1=128 が容量の頂点**。`zig build test` は既定幅 128 のみを検証するので影響なし。

### 20 ゲーム pairw を 40 ゲームに延長: 磨きは採用基準を満たす

A = 同梱 60k net、B = 磨き前 300k net、seed 9000、`pairw` 40 ゲーム（2025.3 s）:
**mean diff (B − A) = −22,510.5 ± 9,470.6**、A が勝ち 27 / B が勝ち 13。差は 2.38σ で、
docs の 20 ゲーム基準（mean − 2·stderr > 0）を 40 ゲームで満たした。10 ゲーム版
（−9,852 ± 13,416）は同符号だが 1σ 未満だったので、**採用の正式記録はこの 40 ゲーム**。

### 製品経路（wasm = f32 重み）の検証

wasm は f32 重み（`ai/solver/nn_weights.f32.bin`）で動くので、その量子化だけを再現して測った:
`nn_weights.f32.bin` を f64 に広げたファイルで 2-ply 20 ゲーム seed 9200 = **154,007.4**
（8192 19/20、982.9 leaves/move、1.02 ms/move）。f64 重みの 150,747.2（18/20）と同等以上で、
**量子化で製品の強さは落ちていない**。`nn-f32` の再生成は既存ファイルとバイト一致（同期済み）、
`zig build wasm` は通り `strings` に 141,885 / 152,463 が出る。1-ply は f32/f64 で別のゲームに
分岐する（同ツールの 20 ゲームで 74,937 vs 53,228）が、2-ply の強さには影響しない。

### 活性化は ReLU が最良（`-Dleaky=0.01` は −36%）

値 net の ReLU を leaky（slope 0.01）にすると 32 幅の第2層が死なずに済む、という仮説を
`-Dleaky`（既定 0 = 従来の ReLU、重み形式は不変）で検証した。300k base + 60k 磨きを
同一レシピで回した結果:

| seed | 9000 | 9200 | 9300 | 9400 | 合計 | 8192 |
|---|---|---|---|---|---|---|
| leaky 0.01 | 89,600 | 100,823 | 101,724 | 84,239 | **376,386** | 23/80 |
| ReLU（同梱） | 135,419 | 150,747 | 144,828 | 153,702 | 584,697 | 69/80 |

−36%。負側の傾きがあると自己対戦の負の値が増幅され、V の較正が壊れる。**活性化は ReLU 固定**。
`-Dleaky` は既定 0 なので同梱の挙動・ファイルは不変（比較用のノブとして残す）。

### 60k 磨きは未使用 seed でも 30k に勝つ（選択効果ではない）

60k 採用（996140a）が「4 seed で選んだ上振れ」でないことを、未使用 seed で 30k net と比較した:

| net | 9500 | 9600 | 合計 |
|---|---|---|---|
| 30k（017da7f） | 137,741.8 (17/20) | 145,915.6 (17/20) | 283,657.4 |
| 60k（同梱） | 155,944.2 (19/20) | 151,678.0 (19/20) | 307,622.2 |

両 seed で +18,202 / +5,762、合計 +8.4%。**2 回目の磨きは未使用 seed でも効いており、
seed 選択の上振れではない**（対照的に seed 2 の磨きは未使用 seed で負けた #32）。

### リポジトリ公式ゲートでの確認（scripts/eval-net.sh）

旧 30k net を候補として公式の採用検査を回すと **REJECT**:
paied mean diff −2,632.0 ± 14,427.2（B 12/8）、seed 9100 で 139,861.0 < 148,349.8（−3% 帯外）、
8192 16/20 < 19/20。同梱 60k net は 135,419.4 / 148,349.8（16/20, 19/20）で、測定値は本表と一致。
つまり**同梱 net はリポジトリ自身の採用基準で旧 net に勝っている**。

### `p2` 磨き（2-ply 自己対戦での微調整）: 2-ply も 1-ply も壊れる

動機: V は 1-ply 貪欲の軌跡で学び、評価は 2-ply 探索で行う。状態分布のずれを詰めれば
2-ply が上がるのでは、という最後の構造仮説。同梱 60k net から `p2`（自己対戦の手を
2-ply 探索に置換、`load_weights` で同梱 net を読む）+ `par` sqrt(8)、lr 3e-4 で 1,000 ゲーム
（4,072,007 手、3,726 s、4,072 手/ゲーム）。

- 9200 20 局: **118,066.4**（−21.7%）、8192 14/20、1-ply **3,077.6**（崩壊）、
  ただし 16384 到達が 1/20（同梱 net は 0/20）
- 機構: 2-ply 探索の値をそのまま目標にすると V が探索の自己評価に引きずられ、貪欲 1-ply が
  壊れ、探索自身の値整合性も失われる（#228 の「p2 は −24k」を微調整領域でも再確認）
- 副次的発見: 2-ply 自己対戦は 4,072 手/ゲームと長く、1,000 ゲームで 62 分。16384 に届く
  系列が混ざるので「深い到達」自体は V の質と別軸で起きうる
- 結論: 状態分布のずれは磨きでは埋まらない。`p2`/`tp2` 系は完全に閉じる

## 実行速度（2026-11-25、速度セッション）

**目的**: 同梱 2-ply (`deep`) 評価の 1 手あたり時間を、強さを動かさずに削る。点数キャンペーンは
閉じている（レシピ軸は全部測定済み）ので、残る軸は時間だけ。

**計測**: `.auto/measure.sh` が作業ツリーと速度作業前の anchor `f07dca1` を worktree でビルドし、
交互に走らせて `ratio = worktree / ref` を出す。公開指標は `4.06 * ratio`（anchor の記録値）。
壁時計は他人の `ranking`/`bench` で 2 倍以上ぶれるので **user CPU 秒**だけを使い、5% 未満の差は
`zig build bench-forward` の**同一プロセス内 A/B**（`leafl32` vs `leafl32_rows`）で判定する。

| # | 変更 | ms/move | 効果 |
|---|---|---|---|
| — | anchor f07dca1 | 4.06 | — |
| 51 | 葉の forward を f64x4 の再結合 dot に (`forwardLeaf`) | 1.967 | 2.1x |
| 52 | ValueCache を 2^13 → 2^15 エントリ | 1.736 | 葉 1033 → 931/手 |
| 53 | 葉用に 4 acc の `dotLeaf` + 行和を 4 行/acc（latency-bound 対策） | 1.141 | 1.5x |
| 54 | 葉を f32 ネットに (`forwardLeafF32`)、既定 `-Dnn-f32=true` | 0.814 | 1.4x |
| 55 | f32 版 act (型変換除去) + 8 acc、ValueCache 2^16 | 0.785 | — |
| 56 | `leafValueSym` の `Cache` を `undefined` に（毎葉 2.3 KiB のゼロ埋め） | 0.752 | — |
| 57 | `slide` を comptime 方向分岐に + `mergeLine` の分岐除去 | 0.720 | — |
| 59 | 葉の 2 層目を 4 出力まとめて (a1 のロード共有) | 0.687 | 320 ns/葉 |
| 64 | `slide` が行キーを盤から直接詰めて表を引く（`[4]Tile` を作らない）+ `dirty = v & (v-1)` | 0.618 | 10% |
| 66 | `slide` が 4 行のキーを全部詰めてから表を引く（L2 ロードを重ねる）2 パス化 | 0.600 | 3% |
| 67 | `slideTrusted`（探索用、power-of-two 検査を省く） | 0.586 | 2.3% |
| 71 | 葉の ReLU を層 1 の acc ストアに畳む（`a1` を直接書く） | 0.550 | 6.1% |
| 73 | `slideAll` が 8 本の行キーを 1 回詰め、`down`/`right` はニブル反転で導く | 0.521 | 5.3% |
| 74 | チャンス枝の 4 方向は親 afterstate の slide を 1 行だけ差し替えて作る (`SlideAll.patch`) | 0.505 | 3.1% |
| 75 | 葉キャッシュの鍵を 8 ワード畳みに（FNV はスポーン抽選の種専用 `keyOfPolicy` へ分離） | 0.486 | 3.8% |
| 76 | `SlideAll` が詰めた行キーを公開し、`patch` はスポーンしたマスのニブル差し替えだけ | 0.468 | 3.8% |
| 77 | 子が葉に載るとき `valueResultChildren` が `chanceResult` を介さず直接 `leaf` を呼ぶ | 0.438 | 6.8% |

合計 **9.3 倍**（4.06 → 0.438 ms/move）。内訳は葉の forward 8 割強、記帳 1 割強、手生成 2-3%。

#76/#77 の教訓: 残っていたのは算術ではなく**関数呼び出しの形**だった。`chanceResult` は
チャンス節点で枝を組み立てる大きな関数で、深さ 0 では `self.leaf(state.board)` を返すだけだが、
インライン化されないため 1 手 6,096 回そのフレームを作り直していた（-6.8%）。同じ理由で
`patch` は毎回 4 マスを詰め直していた（行キーは親が既に持っている、-3.8%）。
「ホットな経路に残っている関数境界を数える」のがこの段階の仕事だった。

#75 の教訓: `keyOf` は「policy だから触るな」と記録してあったが、実際に policy だったのは
**スポーン抽選の種**として使う 2 箇所（ai/solver/nn.zig:1357/1359）だけで、キャッシュのスロットを
決める用途は値を 1 ビットも変えない（当たり外れが変わるだけで、外れは同じ値を計算し直す）。
両者を `keyOfPolicy`（16 セルの FNV）と `keyOf`（盤を 8 個の u64 として 4 ラウンドの乗算・XOR・回転で
畳む）に分けたら、毎手 6,096 回の探索が 10 ns → 3 ns になり 4.4-4.7% 速くなった。
教訓は「禁止事項は、その理由がどの用途に掛かるのかまで書く」。

#73/#74 の教訓: 探索が盤を 4 方向に滑らせる回数そのものを減らすのが最後の大きな軸だった。
1 手あたり value ノード 1,524 個はどれも親チャンスノードの afterstate + 1 タイルなので、4 方向の
slide のうち 3 方向 3 行は親の slide と同じ結果になる。親で 1 回滑らせ、子は**スポーンした
マスを含む 1 行だけ**マージし直せば、1 手のマージ回数は 24,384 → 8,240 になる。同じ発想で
`slideAll` は 8 本のキーから 16 本を導く（反転キーのマージ結果は反転したマージ結果）。
両方とも値は 1 ビットも変わらない（`slideAll matches the four single slides` テストが
ランダムな 1 マス編集についても全方向を突き合わせる）ので、強さのゲートも 587,849.0 で不変。

#64-#67 の内訳と教訓:
- `slide` のコストは**表引きの前後の配列往復**と**キー詰めのループ**だった。行を `[4]Tile` に
  詰めてから `mergeLine` に渡す形をやめ、盤から直接キーを作り `mergeKey` で引くと 10% 速い。
  同じ理由で `bad`（4 回の `@popCount`）を `value & (value - 1)` の OR に置き換えた。
- 表は 192 KiB で L2 から来る。**4 行ぶんのキーを先に作ってから 4 回引く**と 4 つのロードが
  重なり、依存鎖が切れて 3% 速い（1 行ずつ詰めて書く旧構造は毎回 L2 待ちだった）。
- 探索が触る盤のタイルは必ず 2 の冪（spawn は 2/4、merge は倍）なので、power-of-two 検査は
  探索用の `slideTrusted` に分けて省く。公開 `slide` は任意タイル値のまま（Debug では assert）。
- base-13 圧縮表（85 KiB、L1 に載る）は**測って負け**: 索引計算（4 回の比較 + 乗算 + 依存加算）が
  L2 の 1 回のロードより高くつく（同一プロセス A/B で 18.67 vs 4.37 ns/行）。行テーブルの
  キャッシュ階層をいじる案はこれで打ち切り。
- #71 の教訓: **書いて読み返す形をやめる**。葉は `z1` を書いてから 128 個を読み直して ReLU し
  `a1` に詰めていた。acc から直接 `a1` へ `@max(z, 0)` で書くと、行数にして 128 個ぶんの
  ロード/ストアが消えるだけでなく、層 1 のストアが層 2 のロードに直結して 13%（葉）速くなった
  （`leafl32` 332.5 → 289.0 ns、手あたり 6.8%）。同じ値（`@max` は `act32` と同一）なので
  黄金値も `leaves/move` も不変。
- 速度 5% 未満の判定は `.auto/abbench.sh`（worktree の ref と `bench-forward` を交互に走らせ、
  `search_deep` = 決定的に 6,048 手を打つ同一プロセス計測）で 0.3% まで見える。時刻をまたいだ
  絶対値の比較は 3 回裏切られたので使わない。#69（層 2 を 8 出力まとめ）は microbench が
  +3.3% と言い、同一時刻 A/B では −0.4% だった。

**強さの確認**: #64-#67 後の 4 seed × 20 局は 135,296.0 / 154,022.6 / 144,828.0 / 153,702.4
（合計 587,849.0、#59 時点と完全一致）で、速度作業前の 584,697.0 と seed ノイズ（±1%）の内側。葉の値は
f32 + 再結合で丸めが変わるが、選ぶ手は変わらない（同 seed の黄金値 148,112.0 / 6,048 手が一致）。

**捨てた案と理由**:
- f32 ネット化だけ（演算順を変えない）は速度が動かない。層 2 が 1 本の依存 FMA 連鎖で
  latency-bound だったため（probe: 層 1 126 ns / 層 2 240 ns）。
- 8 幅ベクトル (`@Vector(8, f32)`)、行テーブルの u32 化、`w2` 1 行の複製 probe（帯域律速の検証）
  はすべて中立か悪化 → 葉は FMA 発行律速で、帯域でもロード本数でもない。
- 2-ply で interior node TT を有効化（`ply>=2`）: hit は葉の 1.3% しか減らず、毎手 768 KiB の
  `clear()` が 3.5% を食うので差し引き負け。
- `ValueCache.keyOf` のハッシュ高速化: この関数は**spawn サンプルの種**でもある
  （`nn.zig` の `sampleMask`/`stratifiedMask`）。変えると手が変わる（148,112 → 120,992）ので、
  速度作業の対象外。eval は sample=2 で走っているため、ハッシュは方針の一部。
- 空セル行の畳み込み（`b1` に空行和を吸収し、層 1 で空セルを飛ばす）は**測って負け*#70*:
  飛ばすには行数が実行時になるループが要り、`leafl32` が 332.3 → 345.9 ns に悪化した。
- 現実の残り: 行テーブルを L1 に載せる（base-13 圧縮 84 KiB）で 3-4% 程度。forward は M1 の
  FMA 発行限界の 1.5 倍まで来ており、これ以上の削減はアルゴリズム（葉の数・ネット形状）＝
  方針変更になる。

### 速度の床（計測の限界、#61/#62）

同じソース（0.687 ms/move の状態）を 1 時間後に測り直すと ratio 0.169 → 0.181 になり、anchor の
ref ビルド自身も 3.89 → 4.19-4.34 ms/move へ遅れていた。他ジョブが載った箱では **A/B 比でも
±7% 動く**ので、5% 未満の改善は end-to-end では判定できない。局所の改善は
`zig build bench-forward` の同一プロセス内比較（`leafl32` vs `leafl32_rows`、`merge` vs
`merge_compact`）で判定し、end-to-end は 10% 以上の差だけを検出する道具として扱う。

- 行テーブルの base-13 化（85 KiB、`mergeLineCompact`）は単体で 6.19 → 4.75 ns/call（1.30x）
  だったが、end-to-end では差が出ず（0.187 → 0.187 相当）、表を 2 枚抱える複雑さに見合わない
  ので取り下げた。#61 の「10% 遅い」は測定ノイズであり、実際は「差が検出できない」が正しい。
- `ValueCache.keyOf` の書き換え（#60）は速度中立で、しかも手が変わった（148,112 → 120,992）。
  この関数は spawn サンプルの種（`nn.zig` の `sampleMask`/`stratifiedMask`）なので速度作業の
  対象外。

### ルート並列（#89 失敗 → #92 成功）

2 手読みの根の 4 手は互いに独立なので、1 ムーブを 4 スレッドに分ける（各分岐の予算はそのまま、
選ばれる手は直列版とビット単位で同一）。#89 はムーブごとに `std.Thread.spawn` + join して
1.14 倍止まりだったが、#92 は 3 ワーカーを常駐させ（この Zig には `std.Thread.Mutex` も futex も
無いので、2 つの atomic と `std.Thread.yield` のハンドシェイクで実装）、壁時計 **0.455 → 0.225
ms/move（2.0 倍）**、インプロセスで 394,554-455,283 → 239,249 ns。ゲーム進行は
6048 手 / 148,112 / 8192 で完全一致、4 シード合計は 585,396.4（従来 587,849.0 の ±1% 内）。
葉のミス率は 901.5 → 1073.8 に増える（方向ごとにキャッシュを分けたため）が、キャッシュは
純粋なメモ化なので強さは変わらない。ゲームを並列で回すバッチ実行では `nn.root_pool_enabled`
を false にして過剰なスレッド化を避ける。

### 現在地（速度セッションの終了時点）

直列（CPU 時間）で 4.06 → 0.404 ms/move（10.05 倍）、ルート並列を含む壁時計で
0.171-0.225 ms/move（23.7 倍）。ゲーム進行は 6048 手 / 148,112 点 / 8192 で開始時と
ビット単位で同一、4 シード合計 585,396.4 も不変。強さを犠牲にしない範囲の改善は
ここで打ち止めで、残る手段（2 手読みの確率カット、chance 認識ネットの再学習）はいずれも
方針を変えるため、ユーザーの判断待ち。計測は `.auto/measure.sh`（CPU 時間と負荷の刻印）、
小さな差分は `.auto/abbench.sh`（同一プロセス内 A/B）で行う。

## 表現の軸：学習埋め込み + 畳み込み（#131-#134、2026-11-27）

同梱 net のレシピが不動点であることは #1-#129 で 13 回の再試験から確認済みで、残る未試験の
軸は「盤面の表現」と「報酬系」だけだった（`docs/solver-history.md` の 1583-1597 行）。この節は
表現側を測って閉じた記録。実装は製品経路に触れない別モジュール（`ai/solver/conv.zig`、
`ai/solver/conv_main.zig`、`zig build conv` / `zig build test-conv`）で行った。理由は
`solver.zig` と `wasm.zig` が `Net.w1`/`w2` を直接添字するため、`-Darch` の分岐では
製品ビルドと f32/量子化経路が壊れるから。

### 何を測ったか

証拠の土台は TD(0) の貪欲自己対戦を同じ予算（5 万ゲーム、同じ線形アニール）で回した比較。
参照は 1-hot MLP（128/32、`base`、直列）。スコアはすべて 2 手読み・100 ゲーム
（シード 9000-9099）で、`.auto/suite.sh 2 9000 5 20` 相当。

| 表現 | 5 万ゲームの 2 手読み | 学習時間 | 1 ムーブ当たりの葉 |
|---|---|---|---|
| 1-hot MLP（対照、train_seed 1） | 96,820.4 | 20 分 | 881 |
| 1-hot MLP（対照、train_seed 7） | 82,127.1 | 26 分 | 927 |
| 埋め込み+畳み込み（stride 2、16ch、64 入力） | 37,572.5 | 45 分 | 884 |
| 埋め込み+畳み込み（stride 1、8ch、128 入力） | 35,999.2 | 100 分 | 1,105 |
| 同 net をさらに 5 万ゲーム（計 10 万） | 33,947.8 | +121 分 | 1,207 |
| hybrid（1-hot 256 + 畳み込み 128 を同じ密層へ） | 74,026.0 | 206 分 | 1,156 |

### 読み方

- **プーリングは原因ではない。** stride 2 の 16ch（37,572.5）を stride 1 の 8ch（35,999.2）に
  しても差は 4% で、悪化した。4x4 の全セルを残しても届かない。
- **遅咲きでもない。** 5 万ゲームの checkpoint からさらに 5 万ゲーム回すと 33,947.8 で、
  わずかに下がる。曲線は 5 万で飽和している（特徴量の軸が 20k で判断できたのとは違う）。
- **足し算でも足を引っ張る。** hybrid は MLP の 1 層目をそのまま含むのに 74,026.0 で、
  MLP の悪い方のシード（82,127.1）すら下回る。畳み込みの 128 入力は情報を足すのではなく、
  1-hot の 256 入力の学習を薄める。
- 機構の説明：MLP の 1 層目は (セル, レベル) ごとに独立な重みを持つ表で、隠れユニット
  1 個あたり 256 個の自由な重みがある。畳み込みはセル間でフィルタを共有するので、同じ
  パラメータ数では「この隅に 512 がある」を同じコストで表現できない。学習状態は 1,000 万
  以上あり、共有の利点（データ不足への耐性）が効く局面ではない。これは同リポジトリの
  既存の観測（対称性は情報の破壊、`-Dfeat` は無効、n-tuple は 5 万点で頭打ち）と同じ方向。
- 副産物として、5 万ゲーム時点の MLP の参照値はシードで 82.1k-96.8k と 18% 振れる。
  50 万点規模の比較では 1 シードの参照で 2 倍近い差を語らないこと。

### 結論

TD(0) 貪欲自己対戦というレシピの下では、1-hot の (セル, レベル) 表が正しい表現で、
学習したパターン特徴は置き換えても追加しても負ける。表現の軸はここで閉じる。残るのは
報酬系（未試験）と、探索側の h4（点推定 +2.0%、コスト 2.24 倍で製品判断）だけ。
`conv.zig` は製品経路から独立したまま残してある（テスト付き、`zig build test` に含まれる）。

## Web のページに到達率と 20 手の Undo を出す（#369）

`bench.Summary` は到達率を固定のカウンタ（`reach_4096` / `reach_8192` / `reach_16384`、#156）で
持っていた。ページには「選択中のモデルが各タイルまで何 % のゲームで到達したか」を出したいので、
2048 / 1024 のような刻みもほしい。ゲーム終了時の最大タイルを **1 局 1 ビン**で数える
`max_tile_counts: [17]u32`（bin i ↔ `2 << i`）に置き換え、`reach_*` はその suffix sum として
導出する。カウンタとヒストグラムが食い違うことがない。

計測は既存のレシピ（`zig build ranking -Doptimize=ReleaseFast -- 5 20 1000`）。`nn3` は既定の
ランキングに入っていない（重い）ので、`ranking` の filter が `policy_info` 全体から名前を引くように
して、同じコマンド・同じ JSON 形式で測れるようにした（64 MiB の表が要る `ntuple` だけは不明な名前として弾く）。

| policy | 局数 | avg score | 2048 | 4096 | 8192 | 16384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nn2` | 100（5×20、seed 1000） | 144,524.9 | 100% | 98% | 87% | 0% |
| `nn3` | 40（8×5、seed 1000–1007） | 147,278.9 | 100% | 100% | 88% | 0% |
| `nn` | 100（5×20、seed 1000） | 127,406.5 | 98% | 95% | 75% | 0% |
| `expectimax_tt` | 100（5×20、seed 1000） | 55,635.8 | 92% | 52% | 7% | 0% |
| `expectimax` | 100（5×20、seed 1000） | 33,218.0 | 77% | 14% | 0% | 0% |

- 同梱 net は 2048 を割らない（`nn2` / `nn3` の 2048 未満は 0 局）。差は上の帯で出る:
  `nn2` の 4096 は 98% だが `nn3` は 100%、8192 は 87% 対 88% で、40 局では区別できない。
- 16384 は同梱 net でも 0%（#228 の `p2` 磨きで 1/20 が出た系列）。ページの 16384 行が 0% なのは
  計測漏れではなく、そういう結果。
- `expectimax_tt` は 4096 到達 52% で `nn2` の半分、`expectimax` は 14%。到達率はスコアより
  「どこで死ぬか」を直接示すので、ページの比較表の下に閾値 256–16384 のラダーとして出す。

`src/web/ranking.json` はこの実行で置き換えた（同梱 128/32 net の数字になり、`nn` は 69,717 →
127,406.5）。1 局が長くなった（`nn2` は 6047 手/ゲーム）ぶん、ms/move と games/s は旧ファイルより
遅い側に出る。速度は同じ実行・同じマシンの相対値で、この計測時はマシンに別の負荷が載っていた。

Undo は「直前の 20 局面まで戻れる」で、それ以前は捨てる（ユーザの指定）。`core.History`（20 要素の
リングバッファ、`push` / `pop` / `clear`）を `Session`（HTTP）と wasm の両方が持ち、盤面が変わらない
手は push してすぐ pop する（戻る価値がない手を履歴に残さない）。HTTP は `POST /api/undo`、状態 JSON に
`undo`（戻れる残り数）を足してボタンの活性を決める。wasm は `undo` / `undo_count` を export し、
`scripts/wasm-smoke.mjs` が「20 手で頭打ち・1 手戻すと盤面とスコアが 1 手前と一致・20 手戻すと初期に戻る」
を実機の module で確認する。New game は履歴を捨てる。

探索・学習・既定の方針は変えていない。

## Web のページに score の詳細（分布・スコア帯・到達タイル別平均）を出す（#371）

ページが選択中のモデルについて出す点数は、`policy_info` の「平均 141,885 点」1 つだけだった。
平均は強さの 1 つの面しか見ていない: 同じ平均でも「たまに伸びる」のか「安定して伸びる」のかは
分からないし、どのスコア帯で死んでいるのかも見えない。#344 で平均を測り直したが、散らばりは
測っていなかった。

`bench.Summary` は合計点だけを持っていたので、**1 局 1 つの得点**を `RunCtx.scores`
（run `r` の game `i` は `r * games_per_run + i`）に集め、`scoreStats()` が分布を作る:

- 最小・中央値・最大・標準偏差（中央値は局の得点を並べて真ん中を取る。スコア帯からの近似ではない）
- `bands: [40]u32`（10,000 点幅、0〜400,000。上限は最後の帯に丸める）
- 到達タイル別の平均は `max_tiles` を `[17]TileTally{ games, score }` にして、到達率と同じ
  suffix sum（`reachedTally`）で出す。到達率と平均点が別々の数え方で食い違うことがない

`zig build ranking` の JSON は `min_score` / `median_score` / `max_score` / `stddev_score`、
`max_tiles[].avg_score`、`score_bands[{ from, to, games }]` を出す。両方のページが
`src/web/ranking.json` を読む（静的ページは `zig build wasm` が `zig-out/web/ranking.json` に置き、
`deploy-pages.sh` が公開する）ので、2 つのページで同じ数字になる。`policy_info` の `score` も
同じバッチに揃えた（picker の説明と詳細が食い違わないように）。

計測は `zig build ranking -Doptimize=ReleaseFast -- 8 5 1000`（12 方針、40 局、seed 1000–1007）。
#369 のファイルは 100 局だったが、`nn3` を同じファイルに載せる必要が出た（静的ページの既定の方針）
ので、全行を同じ条件（40 局）に揃えた。`nn3` の 100 局は 14 CPU 時間かかる。

| policy | avg | 中央値 | 最小 | 最大 | 標準偏差 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nn3` | 147,278.9 | 161,542 | 67,608 | 176,604 | 31,034 | 100% | 88% |
| `nn2` | 142,294.7 | 155,546 | 32,288 | 243,288 | 39,697 | 95% | 85% |
| `nn` | 124,215.2 | 132,774 | 15,760 | 173,500 | 43,525 | 92% | 68% |
| `expectimax_tt` | 59,008.4 | 58,670 | 17,088 | 143,008 | 26,780 | 58% | 8% |
| `expectimax` | 35,071.5 | 34,814 | 8,596 | 68,512 | 14,494 | 18% | 0% |
| `mcts` | 24,819.7 | 27,134 | 7,088 | 52,000 | 9,701 | 2% | 0% |
| `nnbeam` | 24,413.0 | 26,848 | 6,852 | 56,016 | 9,837 | 2% | 0% |
| `ga` | 23,356.7 | 21,518 | 6,488 | 71,600 | 12,250 | 2% | 0% |
| `beam` | 21,005.2 | 17,192 | 3,736 | 38,712 | 9,997 | 0% | 0% |
| `nnmcts` | 10,870.3 | 11,730 | 5,232 | 16,080 | 3,629 | 0% | 0% |
| `greedy` | 7,912.5 | 7,372 | 3,188 | 15,440 | 3,864 | 0% | 0% |
| `random` | 1,088.8 | 986 | 240 | 2,984 | 571 | 0% | 0% |

- `nn2` の中央値は平均より 13,251 点高い。早く死ぬ局（最小 32,288、帯 30k〜90k に 6 局）が平均を
  引き下げ、逆に 16,384 に 1 局だけ到達した 243,288 点が上に伸びる。中央値で見ると `nn2` は
  `nn3` に 5,996 点負けるが、最大は `nn2` が 66,684 点勝つ。平均 1 つでは見えなかった差。
- 130,000〜180,000 に `nn2` は 30/40 局、`nn3` は 28/40 局が入る。どちらも「帯の中央に厚く、
  下に長い裾」で、平均と中央値のずれはその形のぶん。
- `expectimax` は 2048 到達 80%・4096 18% で、中央値 34,814。手作りの評価は 2048/4096 の境目で
  止まる、という #369 の到達ラダーの読みを分布が裏づける。
- 速度（games/s、ms/move）は同じ実行から出しているが、この計測は他の zig test とゲームが載った
  マシンで走らせたので絶対値は遅い側（`nn3` は 80 ms/move）。得点と分布は負荷に依らない。

`ranking` の filter を 12 方針で渡すと `error.TooManyPolicies` になった（`main` の作業用バッファが
既定リストの長さだった）。バッファを `solver.policy_info.len` にし、既定の長さでは 12 方針が入らない
ことをテストで固定した。

探索・学習・既定の方針は変えていない。

## 危険度トリガー第2案（1位と2位の差で深さを足す）は、形を変えても負ける（#383）

#381 の分割案の 2 番目。h4 の 4 方向を通常どおり評価したあと、1 位と 2 位の差が
`pad_margin`（ネットの単位、1 = 1,000 点）未満なら**その 2 方向だけ** spawn カットを外して
（`cutoff = 0`、`mass_cutoff = 0`）読み直し、大きいほうを採る。全方向を深くする #188 の失敗は
マージンの単位（0.05 = 50 点）が尾の実スケールと合っていなかったことで、こちらは 1〜3 単位。

- 実装は `Depth.pad_margin`（`0` で全ツリー従来どおり）。root pool は 1 方向 1 ワーカーなので
  2 位の値を見られず、`pad_margin != 0` のときは直列ループに落ちる。
- 最初の狙いは「1 位と 2 位を 1 手だけ深く読む」だったが、試作で **h4 の 6.3 倍の葉**になった
  （4 手の 2 方向を 5 手にすると各方向が spawn 5 分岐 × さらに 4 方向）。予算 1.3 倍に収まらないので、
  「同じ深さで spawn カットだけ外す」に変えた。2 方向ぶんの追加で **+8〜10% の葉**。

測定（clean seed 5000–5060 の 4 ブロック・80 局ペア）:

| 行 | 平均 | h4 とのペア差 | 葉/手 |
| --- | --- | --- | --- |
| h4（`nn3e`） | 160,170.3 | — | 14,136.5 |
| h4 + pad 1 | 155,178.4 | **−4,991.9**（sd 3,594、se 1,797、t=−2.78、1/4 勝） | 15,826 |

2 局のコスト探査（seed 9000–9001）では **0.5 / 1 / 3 の 3 つが全く同じスコア**
（168,950.0 対 h4 173,130.0）、葉は 15,348 / 15,446 / 15,533、ms/手 3.68 / 4.18 / 5.28（h4 3.07）。
マージンを 6 倍にしても手が変わらない＝**この比較はほぼ毎手発火しており、マージンは閾値として
機能していない**（h4 の値差は 0.5 単位より小さいことが多い）。したがって 0.5〜3 の掃引に意味はない。

**機序（推測）**: 2 位を「カットを外した別の推定器」で測り直し、その絶対値を 1 位の値と比べている。
spawn 4 を見る分だけ値の水準が変わるので、2 つの候補の max は**同じ推定器どうしの比較ではなく**なり、
選択が推定誤差の方向へ寄る。#188 が「毎手発火して遅いだけ」だったのに対し、こちらは毎手発火した上に
推定器を混ぜているので、負ける理由が説明できる。ただし機構は未測定（同一局面で深さ k/k+1 の
値の水準差を測れば確定する）。

**読み**: 「1 位と 2 位が近い＝迷っている」は h4 の尾ではほぼ常に真で、危険度の信号にならない。
#383 の判定は**不採用**。行 51–53 は `#385`（anytime）が同じ tie-margin 信号を使う可能性があるため
木に残すが、既定は `pad_margin = 0` のまま。次は #382（出現 4 のギャップ）と #384（複数信号）で、
どちらも「毎手発火しない」閾値の設計が先。

## 2026-11-30: 盤面の形（snake か 2 列ブロックか）は強さを予測しない（#386）

ユーザーの観察: 序盤で snake（abcd/hgfe/ijkl/ponm）に寄っていくのではなく、**左上 2 列だけが埋まり
右と下が空いた形**（abcx/defx/gxxx/xxxx）に収束する。立ち上がりは安定しているが、尾で効率が悪いのでは
ないか、という指摘。

`ai/solver/diag_play.zig` の 1 手 1 行 CSV に形の列を足した（3 列とも afterstate ではなく**指す前**の盤）:

- `snake_breaks`: 蛇行順（行 0 は左→右、行 1 は右→左…）に並べた 16 セルのレベル列で、**登る段の数**。
  理想の snake は単調非増加なので 0。空き→タイルの段も 1 つと数える。
- `lane_mass`: レベル合計のうち、**最大タイルがある辺に近い 2 列**に入っている割合（%）。
- `usable_empties`: 32 以上のタイルに隣接する空きマス。大きなタイルの裏に封じられた空きは数えない。

測定は同梱 net + `phase_h4`、clean seed 5000–5019 の **20 局・140,976 手**（ReleaseFast、33 分）。

| 時点 | 空き | breaks | lane % | usable |
| --- | --- | --- | --- | --- |
| 500 手 | 6.70 | 5.45 | 84.7 | 0.85 |
| 2,000 手 | 5.30 | 5.85 | 83.7 | 0.55 |
| 5,000 手 | 2.85 | 7.00 | 84.0 | 0.60 |

**形は最初からそうなっている**（500 手で既に level の 85% が 2 列）。そして空きマス帯の内側で
「残り手数」との Spearman は:

| 空き | n | breaks | lane | usable | V |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 25,510 | +0.045 | +0.092 | −0.083 | +0.853 |
| 2–3 | 39,353 | +0.010 | −0.080 | −0.081 | +0.887 |
| 4–6 | 59,035 | −0.049 | −0.098 | −0.066 | +0.923 |
| 7–10 | 16,818 | −0.198 | −0.143 | −0.231 | +0.926 |

形の 3 列は**どれも ρ < 0.2**、符号も揃わない。一方 V は同じ帯で +0.85〜0.93。
ゲーム間でも差は出ない（スコア下位 1/3 は lane≥80% の手が 78.9%、上位 1/3 は 74.7%、
breaks は全群 6.59 で同一）。

**読み**: 2 列ブロックはこの方策の**普通の形**であって、尾の差を作っているのは形ではない。
ユーザーの見立て（空きが無駄になっている）は方向としては正しいが、効果は 4% 程度でノイズ内。
閉じる条件（ρ < 0.2）を満たしたので #386 は負で閉じる。形を良くする報酬系（#379 の案 B）は、
形が結果を予測しない以上、優先度を上げる根拠がない。

## 2026-11-30: 「使える領域」の計測は経路の取り違えで無効だった（#387）

#386 の 3 列（`snake_breaks` / `lane_mass` / `usable_empties`）に、蛇行経路を基準にした 3 列
（`line_span` / `holes` / `tail_gap`）と「単調性を保つ方向の数」`dir_ok` を足して、同じ 20 局
（seed 5000–5019、140,904 手）で測った。結果、**計測の前提そのものが違っていた**。

### 実際の盤面（`diag-play whatif`、3,000 手時点）

```
seed 5003                      seed 5014
 4  4 128    2                 2  4 64 128
 4  8  16  256                 0  2  8 256
 0 16   4 2048                 2  0  4 2048
 2  8  16 4096                 0  0  0 4096
```

大きいタイル（2048/4096）は**右端の列**に縦に積まれ、残りは小タイルの寄せ集め。蛇行ではない。
方策が作っているのは「**1 本の腕（端の列）+ スクラッチ領域**」で、腕の向きは盤面の辺に沿う。
したがって蛇行経路を基準にした 7 列は、どれも**この形の使える領域を測っていない**:

| 列 | 20 局での値 | なぜ無効か |
| --- | --- | --- |
| `line_span` | 14.1（500 手）〜14.5 | 経路の末尾に**小タイルが 1 枚**あるだけで 15 になる。腕の長さではない |
| `holes` | 5.8 → 2.2 | 小タイルより手前の空きを数えるので、腕の「死にスロット」ではない |
| `tail_gap` | 0.05 → 0.00 | 最大タイルは常に腕の中で隣接しており、情報がない |
| `dir_ok` | 500 手以降 **100% が 0** | 一様なスライドは蛇行経路（行ごとに向きが反転）に沿えない。**定義からして退化**。削除 |

倍々間隔を従属変数にした相関も、`holes` の ρ = −0.949 が**区間内で単調に減る量**を区間平均した
ことによる見かけの相関で、使えない（`span` +0.458 も予測と逆符号）。**区間平均ではなく、倍々が
始まった時点の盤から固定ホライズンで予測する**設計に変える必要がある。

### 理論の立て直し

「使える領域」は 2 つに分かれている: **腕**（階段が載っている 2〜4 セル）と**スクラッチ**（残り）。
蛇行の主張は「1 本の線で 16 セル全部を腕にできる」で、いまの方策はそれを 2 つに割っている。
効き目は生存手数ではなく**スクラッチの圧力**に出るはずで、定義は次のように置ける:

> 腕を凍結する（レベル最大−1 以上のタイルは動かさない）スライドだけを許したとき、空きマスから
> 到達できるセルの集合 = **自由領域**。スクラッチに湧いたタイルが自由領域の外なら、そのタイルは
> 腕を動かさずには合体できない。

これを BFS で数えれば「ユーザーの言う使える領域」になる。#387 はこの定義で測り直す。

## 2026-11-30: 葉の転置平均は有害 — V(s) と V(sᵀ) は等しくない（#359）

`V(s) = V(sᵀ)` は厳密な対称性で、転置（`symmetryMap` の k = 7）は**角の最大タイルを動かさない
唯一の非自明な変換**なので、8 変換の平均（#178）と違って方策の向きを混ぜずに葉の分散だけを
下げられるはずだった。`Options.transpose_leaf`（既定 off、葉 1 箇所、`Value` の追加 forward 1 回）
を入れて `pairrow` で測った。

```
zig build nn -- 0 20 9000 0.003 - pairrow 0 ai/solver/nn_weights.bin 1 - 2 54
```

（#450 以降は `pairrow` が `replay_k` を読まないので、このコマンドは拒否される。当時の実行も `replay_k` は無視されていた）

| 行 | avg | reach 8192 | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: |
| A: 2-ply | 149,405.6 | 18/20 | 867.2 | 6.08 |
| B: 2-ply + 転置平均 | 109,841.4 | 11/20 | 823.9 | 9.75 |

**20 ペアの差 −39,564.2 ± 10,117.7（3.9σ）、勝ち 3 / 負け 17。コスト 1.60 倍。** 採用条件
（+1,500 以上・1.3 倍以内）は両方で落ちる。

### なぜか

- 定数の偏りなら argmax は変わらない。−39.5k は**転置ギャップが 2-ply の候補間の差を並べ替える
  大きさ**だという意味で、この net の V は転置対称からほど遠い。`|V(s) − V(sᵀ)|` を測るまでもなく、
  平均すると「同じゲームの別の値」を混ぜて**方策が選ぶ手を変えてしまう**。
- コストは想定どおり（葉の forward が 2 回、葉は 1 手の約 63% なので 1.6 倍）。
- 8 変換の平均（#178）が壊れた理由と同型ではないが、結論は同じ向き: **対称化は学習で入れるもの**
  で、推論時に後から平均して得るものではない。対称性は `#72/#98/#271` の系で扱う。

`transpose_leaf` は既定 off のまま残す（行 54/55 に記録）。3-ply は測っていない — 2-ply で
3.9σ 負けており、深さを増やしても葉の誤差が増える方向にしか働かない。

## 2026-11-30: 「自由領域」を実測 — 腕は 1〜2 セル、空きの 92% は腕から離れている（#387）

#387 の理論を実装に落とした。腕 = 最大タイルとその 1 つ下のレベル（4 近傍で連結）とし、
空きセルを「腕に 8 近傍で触れる」か「触れない（2 スライド以上かかる）」に分けて、倍々が
**始まった瞬間**の盤から次の倍々までの手数を予測した（区間平均ではない）。20 局・168 区間。

| 量 | 倍々開始時の平均 | 次の倍々までの手数との ρ（全体） | empties 7–9 / 10+ の帯 |
| --- | ---: | ---: | --- |
| `arm_len`（腕の長さ） | **1.00** | +0.00 | +0.00 / +0.00 |
| `arm_near_empty`（腕に触れる空き） | **0.75** | −0.16 | +0.02 / −0.13 |
| `far_empty`（腕に触れない空き） | 7.92 | −0.41 | −0.22 / −0.14 |
| `far_share` | **0.917** | —（empties と強く共線） | −0.07 / +0.05 |
| `snake_breaks` | 4.21 | +0.28 | +0.11 / +0.08 |
| `lane_mass` | 82.5 | −0.22 | −0.07 / −0.05 |
| `empties` | 8.67 | **−0.51** | — |

### 読み

1. **腕は 1 セル**（倍々の瞬間の平均 1.00、全手平均でも 1〜2）。階段は「腕」ではなく、最大
   タイルが角に 1 枚あるだけで、2 枚目（半分の値）はたいてい離れている。
2. **空きの 91.7% は腕に触れない**。ユーザーの言う「使える領域」は、腕に触れる 0.75 セルの
   細い回廊だけで、残りはスクラッチ。蛇行なら 15 セルが回廊になるので、**形の差は確かにある**。
3. しかし **empties の帯の中で形の列はどれも予測しない**（|ρ| ≤ 0.22、n = 110/45）。全体の
   `far_empty` −0.41 は empties との共線で、`far_share` にすると消える。
4. 予測するのは **empties だけ**（−0.51）。つまり形は「空きが増えた結果」であって、独立した
   レバーではない。**回廊が細いことは律速ではない** — 律速は空きの総数。

### 結論

「使える領域」を増やす方向（蛇行）は理論的には正しいが、いまの方策では**回廊の細さが
ボトルネックになっていない**ので、形を直しても倍々は速くならない。形を効かせるには、まず
回廊が律速になる局面（空き 1〜3）を作る必要があり、そこは n < 20 で測れていない。同種の
計測をするときは **empties で層別し、区間平均ではなく倍々開始時点から固定ホライズン**で。

`diag-play` に `arm_len` / `arm_near_empty` / `far_empty` を追加（既定の play CSV）。

## 2026-11-30: 「決まる局面」の検出器は作れない — 安い信号は AUC 0.5、効くのは空きだけ（#384）

危険度トリガー第 3 案の前提を測った。`diag-play decide` を追加し、`phase_h4` で打った実戦の
6 局・**8,342 局面**（5 手ごとに採取）で「2-ply の best が 3-ply の best と一致するか」をラベルに、
安い信号の AUC を出した。

| 信号 | AUC |
| --- | ---: |
| `gap2`（上位 2 手の差） | **0.494** |
| `sd2`（4 方向の root 値の sd） | 0.435（符号反転で 0.565） |
| `merges`（合法手の数） | 0.412 |
| `empties` | **0.851** |

- **基準率 93.1%** — 2-ply と 3-ply はほぼ常に同じ手を選ぶ。深さは 93% の手で何も変えない。
- 空きで層別すると、一致率は **空き 0–2 で 79.3%**（n=2,748）、**空き 3 以上で 99.9%**（n=5,594）。
  つまり「深さで手が変わる局面」はほぼ空き 1–2 に限られ、**その空きは h4 が既にスケジュールに
  使っている**。
- `gap2` が AUC 0.494 なのは #383 の飽和と同じ理由（差が spawn ノイズの内側）。`sd2` も同様。

### 結論

- 「決まる局面」を安い探索信号で当てる検出器は**作れない**（AUC 0.5）。当てられる唯一の変数は
  空きで、それは既に深さの割り当てに使われている → **トリガー第 3 案は追加の情報を持たない**。
- #385 の anytime 打ち切りも同じ理由で閉じた（信号が死んでいる）。#382（出現 4 の当たり）が
  生き残るには、**空き 2 の帯の中で**判別できることを示す必要がある。
- 逆に言えば、**深さを足す余地は 7% の手にしかない**。#142/#145/#155/#160 の拡大がすべて
  外れたのはこれで説明できる。

## 2026-11-30: 尾では回廊は「細い」のではなく「閉じている」— 高得点は尾の前に作られる（#388）

#387 の枠（倍々区間のプール）を直し、尾（空き ≤ 3）**だけ**で回廊幅を測った。`corridor` =
腕の行/列にあって腕まで遮られずに空いているセル数（＝腕が伸びる線の幅）。

20 局・139,514 行（うち尾 63,330 行）。

| 帯 | `corridor = 0` の割合 | 中央 次倍々まで | ρ(todbl) | ρ(left) |
| --- | ---: | ---: | ---: | ---: |
| 空き 1 | **98.2%**（16,008/16,298） | 789 手 | +0.04 | −0.06 |
| 空き 2 | **96.8%**（17,675/18,255） | 884 手 | +0.05 | −0.06 |
| 空き 3 | **93.6%**（18,766/20,051） | 935 手 | +0.07 | −0.03 |

- **尾では回廊が 0** — 腕の行/列は塞がっていて、空きは腕の外側にある。#387 の `arm_near_empty`
  0.75 は「触れない」だったが、こちらの数え方では「**通れない**」。
- 分散がほぼ無い（空き 1 で 98.2% が 0）ので、**そもそも何も予測できないのは当然**。AUC は
  0.39–0.51 で、#387 の「効かない」を尾で確かめたのではなく、**測れるほどの差が無い**ことを
  確かめた形になった。
- **倍々は尾で始まらない**: 20 局 236 回の最大タイル更新のうち、開始時の空き ≤ 3 は **0 回**。
  倍々の開始点は空き 4 以上で、尾は**変換（小タイルを腕の隣へ寄せる）に使われる**区間。
- 尾で生存（+20 手）は 99.4%、+10 手以内の V 急落は 88.8% と、ラベル自体が退化していた
  （尾は 1 局あたり 2,000–3,000 手続く）。「尾で不安定」という事実はない。

### 結論

- **尾の回廊は律速でも資源でもない。全員が閉じた回廊で同じように 2,000 手以上を過ごす。**
- 高得点は**尾に入る前**に作られる（倍々の開始点は空き 4–6）。尾の形をいくら整えても、
  倍々の回数を増やすことにはならない。
- 次のレバーは「尾での安定」ではなく**尾に入る前の準備速度**（空き 4–6 帯で倍々まで何手か）に
  ある。ここは未測定。

## 2026-11-30: 準備速度は「max/2 との距離」で少しだけ決まる（#389）

尾の回廊が閉じていた（#388）ので、倍々が実際に始まる**空き 4–6** の帯で準備速度を測った。
`partner_n` = 盤上の max/2 の枚数、`partner_d` = 最も近い max/2 から max タイルまでのマンハッタン距離。

20 局・139,514 行（うち空き 4–6 で 24,837 行）＋ 距離の定義を直した 6 局で再測。

| 帯 | 中央 d | ρ(d, 次倍々まで) | ρ(mass) | d=1 | d=2 | d=3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 空き 4 | 1 | +0.10 | +0.26 | 502 手 | 800 手 | 1,301 手 |
| 空き 5 | 1 | +0.17 | +0.41 | 501 手 | 926 手 | 1,307 手 |
| 空き 4–6 | 1 | +0.13 | +0.34 | 497 手 | 867 手 | 1,355 手 |

- **d=1 が 86.8%** — 方策は既に max/2 を隣に置いている。`partner_n` の ρ は ≈ 0（枚数は無関係）、
  `pairmax` も ≈ 0。
- 距離の効果は mass で層別しても**中位までは残る**（ρ +0.12 / +0.17 / +0.14）、**最上位の
  mass 四分位では消える**（+0.04）。盤が大きいタイルで埋まると、合流はもう残った手でしかない。
- 効果量: d≥2 を d=1 に直せても、1 倍々あたり 0.13 × 370 手 ≈ **48 手**（≈10%）で、issue の
  採否基準（ρ ≥ 0.25）には届かない。

### 結論

- **「max/2 を温存する」方策は単独では報われない**。方策は既に隣接を保っており、崩れるのは 13% の
  局面だけ。そこを直しても 10% 程度。
- 準備速度の主因は**盤の充填度**（mass）と、#387/#388 で見た「空き」そのもの。形や残し方の
  二次的な指標は、効果があってもこの規模に収まる。

## 2026-11-30: expspawn の 2 倍は「セルの平均」ではなく「spawn を target から外す」こと（#360）

#321 の `expspawn`（target = 全 spawn の期待値）は 20k で 2 倍になるが wall 13.2 倍で 300k が
12 時間だった。空きセルを K 個に絞る `expected_spawn_cells` を入れ、決定的に（盤面ハッシュから、
rng を引かずに）選ぶ 2 本の変種 `expspawn1` / `expspawn2` で測った。

### 空きセル数の分布（20 局・140,537 手）

| E | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| % | 6.3 | 11.6 | 13.2 | 14.5 | 15.3 | 15.0 | 12.0 | 7.4 | 4.5 |

平均 E = **3.81**（E ≥ 4 が 54.3%）。コストモデルの 2E 分岐は平均 7.6 本。

### 20k ゲーム・lr 0.001・seed 1（`pairw` 60 局、2-ply 同士）

| 比較 | 平均差 ± stderr | 勝敗 | wall（20k） | 倍率 |
| --- | ---: | ---: | ---: | ---: |
| base 20k | — | — | 240 s | 1.0x |
| **K=1 vs base** | **+27,193 ± 2,509**（10.8σ） | 51–9 | 762 s | 3.17x |
| **K=2 vs base** | **+27,044 ± 3,030**（8.9σ） | 51–9 | 1,199 s | 5.00x |
| K=2 vs K=1 | +1,936 ± 3,721（0.5σ） | 35–24 | — | — |

- **K=1 で #321 の効果（+23,038）と同水準**。コストは 13.2 倍 → **3.2 倍**。300k は ≈3.2 時間で
  4 時間上限に収まる。
- **K=2 は K=1 と区別できない**（0.5σ）。セルを増やしても得しない。
- つまり #321 の分散低減の主成分は「**どのセルに落ちるか**」ではなく「**target から実際に引いた
  1 枚を外す**」こと。K=1 はタイル側（2/4）だけを期待値にし、セルは 1 個に固定している。
- per-move は 3.47x（K=1）/ 5.2x（K=2）。E の分布から 2E/2K = 3.8 倍が予測で、実測 3.47 倍。

### expspawn1 の fine tune と 300k（#360 の続き）

300k を lr 0.001 で回すと **45,392 ゲームで発散**（`diverged ... |w| > 1e6`）。20k では出ないので、
K=1 のバイアスが長時間 self-play で増幅する方向。300k の Done 条件は lr を下げないと埋まらない。

配布 net への fine tune（3,000 ゲーム、lr 0.001）は 1-ply self-play が支配的で、**どちらも net を壊す**:

| fine tune（3,000 ゲーム） | vs 配布 net（60 局） | 勝敗 |
| --- | ---: | ---: |
| `resume`（対照） | **−55,672 ± 5,642** | 5–55 |
| `resumexp1` | **−47,219 ± 5,275** | 10–50 |
| `resumexp1` vs `resume`（直接） | **+13,150 ± 5,044**（2.6σ） | 41–19 |

- 期待値 target 自体は効いている（同条件の resume より 2.6σ 良い）。ただし **2-ply で鍛えた net を
  1-ply で fine tune すると 3,000 ゲームで −47k** で、target の差では覆らない。
- したがって fine tune の本筋は **2-ply self-play + 期待値 target**（`resumep2` の target を期待値化）。
  実装は `expectedSpawnValue` を deep2 の枝に拡張する必要があり、コストは 2E × 2-ply。

### chance 質量カットは 2-ply でも 3-ply でも「タダ」（#373）

配布 net、`pairrow` で同じ spawn tape の A/B:

| 行 | 60 局（seed 9000） | leaves/move | ms/move |
| --- | ---: | ---: | ---: |
| 2 = 2-ply | 149,318.0 | 858.4 | 0.37 |
| 9 = 2-ply + mass 0.05 | **150,834.1** | 637.7（−26%） | **0.27（−27%）** |
| 15 = 3-ply + node TT | 152,725.9 | 8,085.9 | 3.44 |
| 56 = 3-ply + mass 0.05 | **157,073.2** | 5,641.5（−30%） | **2.38（−31%）** |

- 追加 seed: 9001（40 局）A 156,954.3 / B 155,047.5（−1,907）、9002 は打ち切り。200 局合計で差は
  ±1σ 以内、時間は −30% で再現。
- **質量カットは強さを測れるほど落とさずに 1.45 倍速い**。落ちるのは 4 の低確率テールで、カットした枝は
  1 手浅い板として残る（`massCutMask`）。
- 製品の既定は 3-ply（`deep3_cutoff = 1e-2`）なので、既定を動かすなら 4 シードゲート
  （585,396.4 ±1%）に 2-ply ではなく 3-ply 版を載せる。行 56 を用意したので、ゲートは
  `pairrow 15 56` を 4 シードで回すだけでよい。

### 3 手読みのルート並列は既に入っている（#377）＋ eval の env 上書きを修正

`deepMove` のプール分岐は ply を見ていないので、**3 手読みも #92 のプールに乗っている**（拡張作業は無い）。
見えていなかったのは eval 経路が `root_pool_enabled = games <= 1` を無条件で代入し、
`GAME2048_ROOT_THREADS=1` を上書きしていたため。`games > 1` のときだけ false にするよう修正。

配布 net、1 局・seed 9000、`ms/move`（load ~3.5）:

| 行 | serial（root=1） | pool（root=4） | 倍 |
| --- | ---: | ---: | ---: |
| 2 = 2-ply | 0.35 | **0.15–0.16** | 2.3x |
| 15 = 3-ply | 3.36 | **1.47–1.99** | 2.0x |
| 56 = 3-ply + mass 0.05 | 2.59 | **1.14** | 2.3x |

- 3 手読みでも 2 倍。issue の「3 手読みは 1 手 50-100 倍なので並列化が効く」は当たりで、**既に効いていた**。
- ノード予算（`nodes_left`）の凍結は不要だった: `RootRun` は枝ごとに独立した `Search` と予算を持ち、
  選択は直列ループと同じ順序・同じ早期停止なので手は bit-identical。
- 行 56 + プールで **1.14 ms/move**（行 15 の 1.47 から −22%）。

### 出現 4 のトリガーは「いつ」を測っていた（#382）

`diag_play spawn4`（新モード）で、根の各方向について子の葉値に 2 と 4 を同じ空きマスへ置いた平均を取り、
方向ごとの差の最大 = `gap` を測った（単位 = 1,000 点）。6 局・seed 5000–5005・100 手ごと、404 局面。

| τ | 発火率 | 発火局面の中央空き数 | 2-ply からのコスト |
| --- | ---: | ---: | ---: |
| 1 | 45.8% | 3 | 5.0x |
| 2 | 17.8% | 2 | 2.6x |
| 3 | 12.9% | 2 | 2.1x |
| 4 | 10.6% | **1** | 1.9x |
| 6 | 6.2% | **1** | 1.5x |
| 8 | 4.7% | **1** | 1.4x |

- `gap` の中央値は 0.89 単位（890 点）で、空き数とほぼ同じもの: 発火率は空き 1–2 で 65%、7 以上で 11%。
  **#383 と同じ「空きマスの代理変数」**で、「なぜ危険か」を測っていない。
- τ ≥ 4 では発火局面の中央空き数が 1 = **`phase_h4` が既に 4 手読みしている帯**。追加の深さは上乗せになる。
  τ ≤ 3 なら空き 5–6 でも 30% 発火するが、コストが 2.1–5.0 倍で issue の 1.3 倍基準を大きく超える。
- 4 が同じマスに来ることで **最善方向が変わるのは 8.9%**（尾では 16%）だけ。3 手読みの手の変化 6.9%（#384）と同程度で、
  4 の有無は「最善手」をほとんど動かさない。
- 結論: 発火率で測ると τ の掃引に勝つ点が無い。採らず閉じる。深さの増やし方を変えるなら
  `phase_h4` の境目（空き 2→3）を測るのが筋で、それは #135/#136/#156 で済んでいる。

### 転置の TD 拡張は 20k で負ける（#362）

`Options.transpose_updates`（新しい `td1t` variant）: 1 手ごとの更新の半分を、afterstate の代わりに
その転置盤で行う。転置は最大タイルの隅を保つ唯一の非自明な変換なので、`rsym` の 8 方向より安全なはず
だった。`updateSym` に分岐を足すだけで、コストは base と同じ。

20k ゲーム、lr 0.001、`pairw` 60 ペア（共通 tape、2-ply）:

| 学習 seed | base 20k | td1t 20k | 差 | 勝敗 |
| --- | ---: | ---: | ---: | ---: |
| 1 | — | — | **−6,288.9 ± 1,858.0 (3.4σ)** | 20–40 |
| 2 | — | — | **−2,740.1 ± 1,603.2 (1.7σ)** | 22–38 |

- 2 seed とも負け、プールで −4,515 前後。しかも td1t のゲームは明らかに短い
  （移動数 6.86M / 5.77M 対 base 10.47M / 10.50M）＝ 方策が早く死んでいる。
- 機構の推測: V は「最大タイルの隅」だけでなく**行方向の偏り**（h4 は左・下に寄せる）も符号化している。
  転置で対称化すると、その方向の事前情報が消える。`#359` の「転置葉は −39.6k」と同じ向きの結果で、
  **このネットの非対称性は欠陥ではなく方策の一部**。
- 註: `transpose_updates` は更新ごとに 1 回 rng を引くので、spawn stream が base と変わる（`rsym` と同じ交絡）。
  ただし移動数が揃って短いので、乱数だけでは説明しにくい。

不採用。`td1t` は残す（既定 off、`base` は bit-identical のまま）。

## 期待値 target の 300k と、2 net 葉平均（#390、#361）

`#390` は `#360` の続きで、期待値 spawn target（`expspawn1`）を 300k まで回せるかを見た。`#361` は
葉を 2 net の平均にする案。どちらも「1 度測れば閉じる」探索で、実装は製品経路の外に置いた。

### 期待値 target 300k（#390）

`nn 300000 0 9000 0.0005 - expspawn1 0 …` は **576,604,267 moves / 25,959 s** で完走し、発散しなかった
（`#360` で lr 0.001 は 45,392 ゲームで発散）。ただし強さは出ない:

| 比較（`pairw` 60 ペア、seed 9000、両者 2-ply） | 平均差 | 勝敗 |
| --- | ---: | --- |
| 同梱 net vs expspawn 300k（磨きなし） | −70,021.7 ± 4,126.7 | 1–59 |
| 同梱 net vs 素の 300k + 30k polish（対照） | −7,856.9 ± 4,903.6 | 24–36 |
| 同梱 net vs expspawn 300k + 30k polish | −71,597.8 ± 4,188.9 | 1–59 |

対照（素の 300k に同じ 30k 磨き）は同梱まで 7.9k 差に戻る。expspawn は 30k 磨いても 71.6k 差のまま。
expspawn 300k net の自己評価は 1-ply 73.9k、2-ply 75,592 で、深さを足しても +1.7k しか増えない。
期待値 target は「spawn 後の値を平均した V」を作り、2 手読みの葉が聞く「spawn 前の afterstate の値」
と意味がずれる。20k のスクリーンで +27k だったのは、まだ V が素朴でずれが効いていなかったため。
**製品レシピには入れない**（既定 `expected_spawn_cells = 0`、bit 同一）。

### 2 net 葉平均（#361）

`Value.pair` / `Pair`（f64）と `Pair32`（f32、同梱の既定経路）を追加し、`pairesn` 変種で
A = 1 net / B = A の net と 2 つ目の net の平均、同じ spawn tape で比較できるようにした。
最初の実装は f32 経路で `if (comptime nn.f32_weights)` が先に break しており、`pairesn` が
`pairw` と同一の数字を出した（`btag=f32` のデバッグ出力で判明）。`Pair32` を足して修正。

同梱 net と、その 1 つ手前（素の 300k + 30k 磨き、146.7k）の平均:

| A / B | 平均差 | 勝敗 |
| --- | ---: | --- |
| 2-ply（同梱 net） vs 2-ply（平均） | **−14,888.1 ± 5,079.9**（2.9σ） | 25–35 |

同じ系列（base 300k を共有）の 2 個体という、相関が最も高い組み合わせでも 2.9σ で負け、
葉コストは 2 倍。混合は「弱い方の V に引きずられる」方向に働く。等強度の独立 2 個体を作るには
300k をもう 1 本回す必要があり、その予算で `#362` 系の方が見込みがある。**棄却。**

## V は隅ではなく構造を評価している — 隅ペナルティは作らない（#379 の反証、診断）

ユーザーの観察（「最大タイルは終局前に隅を離れ、それが負けの原因」、issue #379）に対して、
`corner_weight`（`maxTileHoldsCorner` でない葉から重みを引く、既定 0、行 33/34/38–40）を測る前に
まず **ネットが隅を値付けているか** を同一盤面で確かめた。診断は `ai/solver/diag_play.zig` の
`corner` モード（`zig build diag-play -- corner <games> <seed> <weights> <every>`）で、`phase_h4` の
ゲーム中、最大タイルが一意な局面ごとにそのタイルを全セルへ入れ替え、
`nn.valueAt` の差を出す。盤面のタイル集合は不変で、変わるのは位置だけ。

まず **観測**（8 ゲーム、`play` モードのログ 54,555 行）を最大タイル・空きマス・手数帯で層別すると、
隅を持つ盤面の V は平均 +4.2 単位（= +4,200 点）高い。`mx=8192`・空き 4 以下では +11〜12.5k、
`mx=4096`・空き 6–8 では **−3.1〜−3.6k**。また `mx>=1024` のときに隅を離れた手の割合は、
132,868 / 131,960 のゲームで 2% / 7%、169,700–176,868 のゲームで 16–37% だった
（長いゲームほど離れる機会が多いだけの交絡で、負けとは結びつかない）。

次に **反実仮想**（seed 9000、4 ゲーム、100 手ごと、262 局面、3,930 行）。同じ盤面で最大タイルを
動かしたときの V の差:

| 最大タイルの現在地 | 別の隅へ | 辺へ | 内部へ |
| --- | ---: | ---: | ---: |
| 隅にある | −17.2 | −13.5 | −16.0 |
| 隅にない | −4.0 | −4.2 | −6.6 |

単位は 1.0 = 1,000 点。隅にない局面で 3 種の行き先がすべて存在した 51 局面では
**「隅へ = 辺へ」の差が平均 −1.026 単位（−1,026 点）、27/51 勝ち＝コイン投げ**。
`mx=8192` で隅にいない局面でも、隅へ −2,935 点 対 辺へ −3,175 点。差は誤差。

**読み**: V は「隅という座標」を値付けていない。値付けているのは **最大タイルがラダーの
想定位置に留まること**で、隅と辺はほぼ等価。観測の +11k は「隅を保てている盤面は良い盤面」という
選択効果であって、隅そのものの価格ではない。したがって `corner_weight` は V がすでに符号化して
いる構造を二重計上する項になり、**3.2 時間の掃引（行 33/34/38–40）を回さずに棄却**する。
`#356`（探索値は手数の関数で、深さを増やしても値の順位は 0.57）と同じ結論の裏返しで、
終盤の改善は「同じ値の並べ替え」ではなく **値の関数形（構造の期待値）** を変えないと出ない。
残る唯一の未着手は生の盤面から終盤の生存/最終スコアを教師ありで学習する系統（`#157` で
10 特徴は閉じたので、生盤面の小モデルに限る）。

再現: `zig build diag-play -Doptimize=ReleaseFast -- corner 4 9000 ai/solver/nn_weights.bin 100`
（CSV は stderr）。

## 終盤の上界: 1 手の価値は測れず、順位付け rerank の余地は ±2k しかない（診断）

`#356` は「探索値の順位は実現スコアと 0.57 でしか一致しない」と言い、`#379` は「V は構造を
値付けている」と言った。では **方針の手選択そのもの** は測定された最善手にどれだけ近いのか、
近くないとしたら **完璧な rerank は何点の価値があるのか** を直接測った。

手法（`diag-play skill`、`scripts/skill_headroom.py`）: 方針（`phase_h4`）で打ち、25 手ごと・
空き 4 以下・`max>=8192` の局面を 6 局面/ゲーム採取する。各局面で 4 方向すべてを **同じ出現列
（spawn テープ）** で最後まで打ち切り、方向ごとの平均最終スコアを「その手の期待値」とする。
テープを共有するので、方向の差は強制した 1 手だけの差になる。V の値は `streams=0` の第二パス
（秒で終わる）で全方向ぶん取り、局面と手選択が一致することを `diff` で確認した。

規模: 6 ゲーム（seed 9000–9005）×6 局面 = **36 局面**、平均 3.6 方向が合法、各方向 6 テープ。
打ち切りは `deep3`（1 手目だけ測るので末尾は安い参照でよい）。

| 量 | 値 |
| --- | ---: |
| 方針の手 = (前半テープの)最善手 | 7/36 = **0.194**（コイン投げは 0.28） |
| 方向間の平均スコア差（spread） | 11,231（中央値 10,017） |
| 局面あたりの標本 se（6 テープ） | 6,656 |
| 前半最大による regret（上振れ込み） | 5,885 |
| **split-half oracle gain**（不偏の上界） | **−757 ± 1,750** |
| V の順位 vs 実測スコアの順位（Spearman） | +0.094（n=35、正が 57%） |
| 同一局面内の V の幅 | 4,024 点 |
| corr(V の幅, 実測の幅) | +0.244 |
| ノイズを超える局面（spread > 2se）での oracle | +1,694 ± 2,060（n=12） |

**読み**: 方向間の spread は大きい（中央値 1 万点）が、その大半はテープの運で、6 テープでは
方向ごとの se が 6,656 点ある。不偏推定量である split-half oracle は **−757 ± 1,750**、
つまり「最善手を完璧に当てる reranker」でも 1 手あたり **0 ± 1.75k 点**しか取れない。
採用バーは 4%（= 6.4k）、スイート 1 本の se が 1.5k なので、**学習 rerank の上界は測定限界の
下**にある。V の順位相関 +0.094 は「探索は方向を実現スコア順に並べていない」ことを示すが、
並べ直しても取り分がないので同じ結論になる。実際、6 テープ中 3 テープでは 4 方向すべてが
同一スコアに収束した（1 手目が盤面を変えない）——1 手の選択が効く局面とまったく効かない局面が
混在している。

したがって **「末尾スコア予測器で rerank する」系統を棄却する**（`#157` の特徴量、`#158` の
2-net、`#363` の ladder/snake の再ランクがすべて ≤0 だったことと整合）。`#356` の 0.57 は
「値の分解能が足りない」のではなく「終盤の 1 手はそもそも測れない」ことの現れだった。

未説明の観測: この局面で V は残りスコアを **30.5 単位（=30,500 点）** と予測するが、実測の
残りは約 63,000 点（平均最終 161k − 手数時点 98k）。2 倍の過小評価で、順位には効かないが
絶対値を使う調整（`pad_margin` など）には効く。次に触るならここを先に確かめる。

再現: `zig build diag-play -Doptimize=ReleaseFast -- skill 1 9000 ai/solver/nn_weights.bin 25 6 4 6 8192 0 deep3`
（6 ワーカーを seed 9000–9005 で回し、`streams=0` の第二パスで `#v` を取る）、
`uv run --quiet --with numpy python3 scripts/skill_headroom.py /tmp/skill/w*.csv /tmp/skill/v*.csv`。

## 出荷ポリシーの最終確認とキャンペーンの締め（2026-12-02、検証実行）

未使用の 12 ブロック **7000–7220（240 局）** で出荷行（`nn3e` = `phase_h4`、行 8）を測った。
チューニングに一度も使っていない種だけを使い、`./.auto/measure.sh`（既定が行 8 / 7000 になった）で
再現できる。

| ブロック | 局数 | 平均 | se |
| --- | --- | --- | --- |
| 5000–5220 | 240 | 161,150.8 | — |
| 6000–6220 | 240 | 159,953.3 | — |
| 9000 + 9700 | 40 | 161.9k | — |
| **7000–7220（未使用）** | **240** | **162,669.5** | **2,265** |

`reach8192 = 231/240`（96%）、`leaves/move = 14,136.7`、`ms/move = 7.96`（負荷込み。静かな箱で 3.2）。
4 スイートを合わせた出荷値は **≈161.4k、se ≈1k**。ブロック間 sd は 7,846 なので、240 局でも
se 2.3k あり、**±4.5k 未満の改善は 1 回のスイートでは判定できない**（採用バー 4% = 6.4k の根拠）。

キャンペーンの実質的な改善は 4-ply 終盤（`#171` の `phase_h4`）の +2.5% ただ 1 本で、これは
採用バー（4%）に届かないまま製品判断で採用した。以降の 40 本以上（深さ・葉の項・表現・報酬・
レシピ・終盤 rerank）はすべて ≤0 で、**残っているスコアのレバーは無い**。根拠は 3 本:

1. `#356`: 探索値の順位は実現スコアと 0.57 でしか一致せず、深さを足しても値は 0.002 しか動かない
   （= V はほぼ手数の関数）。深さ方向の改善は構造的にノイズの中にある。
2. `#380`: 終盤の 1 手を完璧に当てる reranker でも **0 ± 1.75k 点**（split-half oracle）。上界が
   測定限界の下なので、末尾予測器を作る動機そのものが無い。
3. `#379`: V は隅ではなく「最大タイルが梯子の期待位置に居ること」を評価しており、隅ペナルティは
   二重計上になる。隅の調整は反証で閉じた（掃引 3.2 h を節約）。

棄却リストと再開条件は `.auto/ideas.md` にある（同じ仮定のまま再試行しない）。次に触るなら
スコアではなく、`ranking.json` の再生成（799 CPU 分、`nn3e` を含める）、製品の時間予算
（10.03 ms/move on a loaded box）、`docs` の `#137–#150` 追記。

較正の観測（未説明、順位には無害）: 開始局面で V は **66.8**、実測の最終は 162.7k なので
`reward_scale = 1000`（nn.zig:33）に対して **2.4 倍の過小評価**。TD(0) は
`V(s) = E[r + V(s')]` を強制するので、学習中の行動方策が最終方策より弱かったことの痕跡だと読める。
探索は `reward + V` の比較しかしないため順位に影響せず、レバーでもない（記録のみ）。

## 同梱 wasm での `nn3e` の実時間（2026-12-02、ブラウザ側の最後の空欄）

`policy_info` の `nn3e` は `speed` が空で、ページはスコアだけを出していた（`nn2` / `nn3` には実測の
ms がある）。同梱 wasm（`zig build wasm -Doptimize=ReleaseFast`、633,802 B）を node の V8 で回して
1 局を最後まで指し、1 手あたりを測った:

| 指標 | 値 |
| --- | --- |
| スコア / 手数（seed 1000、1 局） | 142,928 / 5,779 |
| 1 手あたり（全 5,779 手） | **431.6 ms** |
| 空き 2 以下（1,252 手） | 792.4 ms |
| 空き 4 以下（3,014 手） | 427.3 ms |
| 最遅の 1 手 | 8,623 ms（未調査。JIT の段上がりか 4 手読み初回と見ている） |

**読み**: 時間を食っているのは**終盤ではなく序中盤の 3 手探索**。空き 4 以下の帯（427 ms）は全手平均
（432 ms）とほぼ同じで、4 手読みの帯は「分岐が細い」ぶんコストが相殺されている。したがって
「wasm を速くするために 4 手読みの帯を狭める」は筋が悪い（`phase_h4w` の逆方向の実験も −1,286 で
すでに負けている）。wasm の速度が要るなら、`nn2`（node で 20 ms/手、ページで 9〜14 ms）に落とすか、
3 手探索そのものを安くするしかない。

`policy_info` に `speed = "430〜800 ms"` を入れ、ページの select 下に時間が出るようにした。README の
同梱表も 3 行に直した（`wasm.policies` は前から `nn3e` を含んでいたのに、表は 2 つだった）。
再現: `zig build wasm -Doptimize=ReleaseFast` のあと、`zig-out/web/game2048.wasm` を
`WebAssembly.instantiate` して `solve(algo, 0)` を `performance.now()` で挟みながら `move` を繰り返す。

## 同梱 wasm の `nn3e` を 431.6 → 33.5 ms/手にした（2026-12-02、ブラウザ UX 予算のキャンペーン）

`docs/concept.md` の自動再生（既定 `nn3e`）は 1 局 40 分かかっていた。予算は 1 手 100 ms。上の
「同梱 wasm での `nn3e` の実時間」で「序中盤の 3 手探索が支配する」ところまで分かっていたので、
探索の形は変えず（手を変えないことが条件）、**wasm ビルドだけの 3 点**を直した。

| 変更 | 固定盤面 24 枚の平均（node の V8） | 手は不変か |
| --- | ---: | --- |
| 出発点（f32 の葉、wasm 用に縮めた表） | 308.9 ms | — |
| wasm の target に `simd128` + `bulk_memory` | 291.9 ms | 64/64 同一 |
| 葉を f32 ではなく f64 で評価（`build.zig` の wasm だけ） | 64.4 ms | 64/64 同一 |
| 値キャッシュ 1<<10 → 1<<14、節点表 1<<9 → 1<<13 | 21.0 ms | 64/64 同一 |
| 値キャッシュ 1<<16、節点表 1<<14（native と同じ） | **12.0 ms** | 64/64 同一 |

**原因 1（最大）: wasm では f32 の葉が f64 の 4.8 倍遅い。** x86 の AVX では f32 が 1.4 倍速いので
`-Dnn-f32` は native の既定のままでよいが、wasm の JIT では `@Vector(4, f32)` の積和が遅い（wasm の
f32 は非正規化数の扱いで退化的に遅くなることがある。原因は特定していない）。wasm のビルドだけ
`f32_weights = false` にした。**重みの精度が変わるので、手が変わらないことを 64 盤面の golden
（`.auto/wasm-moves.golden`）と 1 局通しで確認した**: seed 1000 のスコアは 142,928 で native と同値。

**原因 2: 表の大きさが wasm だけ 1/64。** `ValueCache` / `NodeCache` の `capacity` は、かつてスタック
上の局所変数だった頃に「wasm ではスタックが溢れる」として 1<<10 / 1<<9 に縮めてあった。しかし今は
どちらも `threadlocal`（wasm では静的領域）なので、縮めた分は**当たらないだけ**（衝突はミスで、
誤った値は返らない）。3 手探索は 1 手あたり 1 万枚超の葉を評価するので、512 枠の節点表ではほぼ全再計算
だった。native と同じ 1<<16 / 1<<14 にして 5.4 倍。線形メモリは 3.56 MB（ページの実測）。

**実時間（Chromium、seed 1000、1 局 5,781 手）**: 33.5 ms/手、193.8 秒/局、スコア 142,928（変更前と
同一の軌跡）。固定盤面 24 枚では平均 31.5 ms（最小 3.5、最大 96.8）。node の V8 では 12.0 / 29.0 ms で、
Chromium の wasm は node より 2〜3 倍遅い。

**このキャンペーンの計測基盤**（`.auto/measure.sh` はスコアではなくこれを回す）: 盤面リストは
`.auto/gen-boards.mjs` が `nn2` で 1 局指して作った 670 枚を commit してあり（`.auto/wasm-boards.json`）、
`node .auto/wasm-bench.mjs` が 24 枚を**手数で等間隔に**選んで `solve(2, 0)` を 3 回ずつ挟む。作業量が
常に同じなので再現性は 0.03% 台（308.7 / 308.8）。正しさの門は 3 つ（`.auto/checks.sh`）:
64 盤面の golden の手、`scripts/wasm-smoke.mjs`、native の 1 手/2 手読みのスコア。

**残っている無駄**: 節点表の `clear()` は毎手 786 KB をゼロ埋めする（`bulk_memory` で数十 µs、無視可）。
最遅の 1 手は 96.8 ms で、4 手読みの帯（空き 2 以下）が平均 21 ms とまだ重い。ここを削るには探索の形を
変える（=手が変わる）しかなく、スコア側の実験で `phase_h4w` が −1,286 と負けているので触っていない。

## `#392` 到達可能な低空き checkpoint を混ぜる学習効率 screen

深い dump から全ゲームを開始する旧 `restart` は前半 V を壊した（5k×3、−16.6k / −18.7k /
−8.6k）ので、通常開始を残す `restart_percent` を追加した。最終候補は実対局から以下だけを採取し、
3 区画を同数にする `riskdump` で作った実盤面プール:

- 最大タイル 2048
- 最大タイル 4096
- 最大タイル 8192 以上
- 空き 1–6（0 または空き 7 以上は除外）

`riskdump` 1,000 ゲーム（学習率 0、出荷 net の方策をそのまま記録）は 3,025,603 moves / 66.5 秒で、
65,535 件を各区画 21,845 件ずつ収録した。空き分布は 1=3,035、2=8,681、3=14,133、4=15,893、
5=13,880、6=9,913。実データなので 16384 はまだ出ず、上位の組成は `8192` 単独 16,659、
`8192+2048` 5,186、`4096+2048` 8,687 だった。

比較は出荷 net から同じ 5,000 ゲーム・lr 0.0003・seed 1 で行った。通常開始の対照は
12,799,987 moves / 309.4 秒、`riskmix25`（通常 75%、危険 checkpoint 25%）は
10,795,169 moves / 238.6 秒。したがって同じ 5,000 ゲームで **moves −15.7%、wall −22.9%**。

20 ゲーム×seed 9000/9100、2-ply 評価:

| 対照 / 候補 | 9000 score | 9100 score | 合計 reach8192 |
| --- | ---: | ---: | ---: |
| resume control | 151,049.8 | 129,158.6 | 35/40 |
| riskmix25 | 146,015.0 | 153,148.6 | 37/40 |

同じ spawn テープの pairw（`diff = B - A`、A=候補、B=対照）は 9000 が −11,030.4±9,600.1、
9100 が +2,824.8±12,576.1。候補の pooled 優位は **+4,102.8±7,910.8** で有意差はなく、
強さ悪化の明確な証拠もない。中間移行も reach8192 は 35/40→37/40 と維持された。

**判定**: 危険 checkpoint の 25% 混合は、この screen では 16% の更新数と約 23% の wall を節約しつつ
paired score を実質中立に保った。100% restart の分布崩壊は再現せず、学習効率化の前進候補として残す。
ただし `+4.1k ± 7.9k` は採用証明ではない。また pool は「低空き」であり、実死亡まで N 手という
horizon や 16384 を含む構成まではまだ優先サンプルしていない。次に配分/品質を詰める場合は、
通常開始の到達率を同時に維持したまま、その 2 条件だけを追加する。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/risk-source.bin
zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0 1 riskdump 30 /tmp/risk-source.bin 1 - /tmp/risk.dmp
cp ai/solver/nn_weights.bin /tmp/riskmix25.bin
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 riskmix25 30 /tmp/riskmix25.bin 1 - /tmp/risk.dmp
zig build nn -Doptimize=ReleaseFast -- 0 20 9000 0 1 pairw 30 /tmp/riskmix25.bin 1 - /tmp/control.bin
```

## 2026-12-02: balanced risk checkpoint の mix 率 sweep（#395）

#392 の 25% だけでは折衷率が分からないため、pool・net・lr・games・seed は固定し、5/10/25/50% だけ
を変えた。CLI は `riskmix` に index 12 の 0–100 を受け取らせ、`riskmix25` は固定 25% の
compatibility alias として残した。入力 101 以上、非数は拒否し、0 は通常開始のみになる。

すべて 5,000 games、出荷 net、lr 0.0003、seed 1、`/tmp/issue392-risk.dmp`（2048 / 4096 /
8192+ を各 21,845、空き 1–6）から再開。対照は同じ recipe の通常開始 12,799,987 moves / 309.4 s。
wall は単一ホストの短い run なので参考値、moves は決定的な学習量として優先する。

| mix | moves | moves delta | wall | wall delta | paired score vs control | 2-ply reach8192 | 2-ply reach4096 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 12,368,958 | −3.4% | 241.6 s | −21.9% | **−7,848.5 ± 6,331.5** | 38/40 | 40/40 |
| 10% | 12,113,481 | −5.4% | 236.7 s | −23.5% | **−798.7 ± 5,386.8** | 38/40 | 40/40 |
| 25% | 10,795,169 | −15.7% | 238.6 s | −22.9% | **+4,102.8 ± 7,910.8** | 37/40 | 39/40 |
| 50% | 8,783,398 | −31.4% | 172.4 s | −44.3% | **+9,389.8 ± 3,985.9** | 37/40 | 38/40 |

paired は candidate A、control B、`candidate advantage = A-B` に直してある。5% は不利、10% は
実質中立、25% は弱い正、50% は sweep 内で最初に `t=2.36` を越えた。普通 2-ply 平均は control
140,104.2 に対し 5%=152,069.3、10%=141,639.4、25%=149,581.8、50%=148,855.5。1-ply の
`dead<2048` は control 0/40、5%=3/40、10%=4/40、25%=2/40、50%=3/40 で、浅い方策の guardrail
に小さな悪化が全率に見えたため、50% を無条件採用しない。

50% だけ clean holdout seed 9700/9800 と confirm seed 9900/10000 を追加した。

- screen 9000/9100: candidate **+9,389.8 ± 3,985.9**、26/14 wins
- holdout 9700/9800: candidate **+7,701.8 ± 6,622.2**、19/21 wins
- confirm 9900/10000: candidate **+16,182.8 ± 7,630.2**、25/15 wins
- pooled 120: candidate **+11,091.5 ± 3,605.4**、t=3.08、70/50 wins

通常開始 guardrail は 6 seed ×20 game で次の通り:

| policy | 1-ply reach4096 | 1-ply reach8192 | 1-ply dead<2048 | 2-ply reach4096 | 2-ply reach8192 | 2-ply reach16384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 80/120 | 13/120 | 8/120 | 120/120 | 101/120 | 1/120 |
| 50% | 89/120 | 23/120 | 7/120 | 116/120 | 110/120 | 1/120 |

平均 score と 8192 到達率は confirm でも再現した。1-ply の中間強さもすべて同等以上だった。
ただし 2-ply の 4096 到達だけ 120/120→116/120 で、終了前の安定遷移 guardrail に 4 局の
悪化が残った。2-ply 8192 は 9 局改善しているため単純な初期崩壊ではないが、故障がないとも
言えない。

**判定**: mix 率は単調に学習 moves を減らし、50% は 25% よりさらに 31.4% / 44.3% の効率改善を
示した。120 pair で score +11.1k (t=3.08) と強さも有意側になったため、単なる更新数の削減以上と
なる。とはいえ 2-ply 4096 transition の小さな退化が残るため、50% を既定へ変更する根拠にはしない。
`riskmix` ツールは残し、50% は「性能候補・guardrail 未達」、25% は「弱い正の前進候補」として
次の pool/ curriculum 改善の baseline に使う。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/riskmix50.bin
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/riskmix50.bin 1 - /tmp/risk.dmp 50
zig build nn -Doptimize=ReleaseFast -- 0 20 9000 0 1 pairw 30 /tmp/riskmix50.bin 1 - /tmp/control.bin
zig build nn -Doptimize=ReleaseFast -- 0 20 9100 0 1 pairw 30 /tmp/riskmix50.bin 1 - /tmp/control.bin
```

## 2026-12-02: 40% prepared starts と 4,000-game budget

mix-rate だけを増やすのではなく、まず 100 games で学習後 model の score を確認し、通った候補だけを
5,000-game confirmation へ進める screen を追加した。各 run は 40-game の新しい seed range を使い、
同じ range で score ratio と reach4096 / reach8192 を同時に gate した。40% は 9300..9309 の
100-game screen で moves 191,881→169,627（−11.6%）、score 144,108.4→147,585.2、reach4096
10/10、reach8192 9/10 のままだったため full run へ進めた。42% は moves が 169,627→171,901 で
改善せず、45% は 145,210 まで縮んだが学習後 score が 159,364.8→141,467.6（ratio 0.887697）へ
落ちたため confirm しなかった。

5,000-game の holdout（9700..9739）は次の通りで、40% は 25% と score / transition を維持したまま
学習量を減らした。

| policy | learning moves | wall | avg score | 2-ply reach4096 | 2-ply reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5k riskmix25 | 10,795,169 | 208.6 s | 144,344.4 ± 8,041.8 | 40/40 | 35/40 |
| 5k riskmix40 | 9,641,389 | 186.6 s | 144,580.1 ± 4,102.2 | 40/40 | 36/40 |

40% は fixed-5k 比で moves **−10.68%**、wall **−10.55%**。次に train-game budget を減らし、
10100..10139 の未使用 holdout で 5k / 25% control と比較した。

| recipe | learning moves | wall | avg score | ratio | 2-ply reach4096 | 2-ply reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5k riskmix25 | 10,795,169 | 208.6 s | 151,110.6 ± 1,574.6 | 1.000000 | 40/40 | 36/40 |
| 4k riskmix40 | 7,827,216 | 152.0 s | 149,944.1 ± 3,001.1 | 0.992283 | 39/40 | 36/40 |

4k / 40% は moves **−27.49%**、wall **−27.13%** で score 0.99、8192 到達率同数を保った。
さらに model を再学習せず、独立 holdout 10300..10339 で確認した。control 142,026.5±6,999.2
(reach4096 40/40, reach8192 34/40) に対し、候補は 150,684.0±4,939.7 (40/40, 38/40,
reach16384 1/40) だった。2 holdout を合わせると平均 score は 146,568.6→150,314.1（+2.56%）、
reach4096 は 80/80→79/80、reach8192 は 70/80→74/80 となり、4k candidate の score 非劣化は
selection holdout だけの効果ではない。

さらに 3,500 games を 2 つの独立 holdout で確認した。10500..10539 では control
141,280.9±3,342.3 (reach4096 40/40, reach8192 34/40) に対し候補 145,472.1±6,887.6
(40/40, 34/40)、10600..10639 では control 145,799.7±6,688.4 (38/40, 35/40) に対し候補
148,599.2±4,984.8 (40/40, 36/40) だった。80 games 平均は score 143,540.3→147,035.7
（+2.43%）、reach4096 78/80→80/80、reach8192 69/80→70/80 である。学習は 6,491,001 moves /
125.9 s で、5k / 25% control から moves **−39.88%**、wall **−39.65%**。

budget 下限を探す 3,250 games は score ratio 0.996123 でも reach8192 を 36/40→33/40 と 3 game
落とした。3,375 games は score ratio 0.938377 まで低下した。3,000 games も score 0.929055、
reach8192 37/40→32/40 で失敗したため、同じ trajectory をさらに短縮する route は閉じる。fresh
holdout を変えて 3,250 / 3,375 を探し直すことは benchmark mining になるので行わない。

mix rate も 100-game screen で確認した。41% は 40% control の 169,627 moves / 3.2 s に対し
177,736 / 3.4 s（+4.78% / +6.25%）で、quality は 146,866.8 vs 142,340.0、reach8192
18/20 vs 16/20 と通ったが efficiency が悪化した。42% は 171,901 moves、45% は score
159,364.8→141,467.6（ratio 0.887697）だったため、40% を採用する。

wall 専用の 8-game parallel `riskmix` も screen したが full budget で失敗した。100-game では
batch scale `sqrt(8)` が 169,627 moves / 3.3 s→216,177 / 1.3 s、screen score
131,747.8→144,251.0、reach8192 13/20→17/20 だった。しかし 3,500 games では 7,470,728 moves /
42.7 s まで速くなった一方、fresh holdout 11100..11139 で score 148,003.4→140,629.6
（ratio 0.950178）、reach8192 36/40→33/40 に落ちた。batch scale 4 の 100-game screen も
score 154,427.2→137,750.0（ratio 0.892006）で失敗した。短い screen の速さだけで full-model
quality を推定しない。

batch size 4 / scale 2 と 5 / scale `sqrt(5)` は 2 holdout で合格し、5 が 3,500 games を
7,347,584 moves / 54.3 s で走る boundary だった。5-batch を 3,250 games へ短縮すると、最初の
holdout だけは score ratio 1.045646 でも独立 holdout で 0.947452 に落ちた。

次の iteration では batch width ではなく merged update の大きさを調べ、batch size 6 の scale を
`sqrt(6)` から 2.0 へ下げた。100-game screen は 5 / `sqrt(5)` control より wall 1.3→1.4 s だったが
score 120,146.6→149,999.6、reach8192 13/20→19/20 で通過したため full へ進んだ。3,500 games は
5-batch control 7,347,584 moves / 54.0 s に対し 7,540,075 / 50.7 s（moves +2.62%、wall **−6.1%**）。
12500..12539 は score ratio 1.035753、reach4096 40/40→40/40、reach8192 36/40→37/40。再学習なしの
12600..12639 は ratio 0.980861、reach4096 39/40→40/40、reach8192 34/40→36/40。2 holdout の平均は
146,313.95→147,485.55（+0.80%）、reach4096 79/80→80/80、reach8192 70/80→73/80 だった。

同じ 6-batch / scale 2 を 3,250 games へ短縮した model は 7,009,245 moves / 49.8 s。3,500-game
control 7,540,075 / 50.3 s と比べ、moves は **−7.04%**、wall は −1.0% だった。12900..12939 は
score 149,469.1 vs 149,495.5（ratio 0.999823）、reach4096 40/40、reach8192 36/40 vs 37/40。
13000..13039 は score 150,591.9 vs 147,516.8（ratio 1.020846）、reach4096 40/40、reach8192
36/40 vs 34/40。80-game 平均は 148,506.15→150,030.5（+1.03%）、reach4096 80/80、reach8192
71/80→72/80 で、3,250 が 2 つの独立 holdout を通った。

batch size 7 / scale 2 は 100-game screen 1.4→1.3 s で進んだが、3,500-game full は 49.9→50.1 s
までわずかに遅く、moves 7,540,075→7,665,630 も増えた。score は 149,523.0→151,937.2 でも
efficiency 改善がないため採用しない。3,000 games は 6,485,087 / 46.3 s で最初の holdout
(score 148,982.3 vs 147,723.2、reach8192 37/40 vs 35/40) を通ったが、独立 13200..13239 では
score 139,489.1 vs 149,417.3（ratio 0.933554）、reach8192 33/40 vs 37/40 と失敗した。

その後、training の scalar `forward` に既存の `-Dnn-simd` first-layer / dot path を適用した。
100-game screen は同じ 205,660 moves のまま 1.4→0.7 s、3,250-game full も 7,009,245 moves のまま
scalar 46.2→SIMD 24.4 s（**−47.19%**）だった。14800..14839 は control / candidate とも
149,234.9、reach4096 40/40、reach8192 36/40 で完全一致した。独立 15200..15239 も両方
151,083.3、reach4096 40/40、reach8192 34/40 で一致した。SIMD の lane reduction は scalar と 1 ulp
程度の weight 差を生むが、この 80-game の policy / score / reach は変わらなかったため、training
build flag として採用する。SIMD 版の exact-float test は 1 ulp 許容にし、serial checksum は scalar と
SIMD を分けて固定した。

SIMD first layer の 16-row add にはまだ 1 accumulator 依存 chain が残る。`layer1Leaf` の 4
independent accumulator を SIMD training forward にも使い、dot product は SIMD のままにする hybrid
を screen した。100 games は 205,660 moves のまま 0.7→0.6 s、3,250 games は 7,009,245 moves のまま
accepted SIMD 22.2→20.5 s（**−7.66%**）だった。15500..15539 は control / candidate とも score
148,091.1、reach4096 39/40、reach8192 35/40、独立 15600..15639 も score 149,490.9、reach4096
39/40、reach8192 36/40 で一致した。したがって `-Dnn-simd` はこの 4-accumulator row sum を使う。
さらに uncapped SGD の h1-sized `da1` accumulation と `w2` update を f64x4 化した。100 games は
205,660 moves のまま 0.6→0.5 s、3,250 games は 7,009,245 moves のまま hybrid SIMD 20.3→15.7 s
（**−22.66%**）だった。15900..15939 は両方 score 145,926.1、reach4096 38/40、reach8192 34/40、
独立 16000..16039 は score 157,600.5、reach4096 40/40、reach8192 38/40 で完全一致した。
element-wise operation order が変わらないため SIMD training checksum も維持された。
続いて first layer の `b1` / `w1` / `wf` uncapped SGD update も dz1 step を先に scalar で計算して
f64x4 store へ変更した。1,000-game screen は 2,116,245 moves のまま 4.6→4.4 s、3,250 games は
7,009,245 moves のまま 15.4→14.6 s（**−5.19%**）だった。16400..16439 は両方 score 149,895.7、
reach4096 40/40、reach8192 37/40、独立 16500..16539 も score 146,279.9、reach4096 40/40、
reach8192 34/40 で完全一致した。SIMD build では forward / da1 / `w2` / `w1` / feature update を
vectorize し、step-clipped path は従来 scalar のままにする。
さらに h1 feature contribution と ReLU を f64x4 化した。1,000 games は 2,116,245 moves のまま
4.4→4.3 s、3,250 games は 7,009,245 moves のまま 14.5→14.3 s だった。16900..16939 は両方 score
136,213.7、reach4096 39/40、reach8192 30/40、独立 17000..17039 は score 153,222.0、reach4096
40/40、reach8192 37/40 で完全一致した。gain は小さいが vectorized path として再現する。

その後の exact kernel 整理では hidden/output dot を f64x8 にし、uncapped `w2` backprop と
weight update を同じ pass に融合した。1,000-game screen は 3.8→3.7 s、3,250-game full は
12.7→11.7 s（**−7.9%**）で、7,009,245 moves と trained weight は byte-for-byte 同一だった。
19400..19439 と独立 19500..19539 の 2 つの holdout も control と candidate の score / reach が
完全一致した。layer1 V8、activation fusion、`b1` update、`da1` 初期化、batch merge の初項初期化、
caller-side final chunk、hidden/output gradient V8、first-layer gradient-step V8 は 1,000-game
3.7 s と weight identity を維持する exact simplification だったが、それ単体の追加 speed-up は
再現しなかった。batch 6 scale 1.5 と mix 43% も 100-game screen で moves を改善できず、native
CPU code generation は 3.6→3.6 s で同着だった。fused SIMD 後に batch 8 / scale 1 は
20300 holdout を通って 10.9 s だったが、独立 20400..20439 では score 151,707.1→141,876.6
（ratio 0.935201）、reach8192 37/40→34/40 で失敗した。batch 7 / scale 1 も 20600 holdout を通った
後、20700..20739 では 157,437.5→147,670.2（ratio 0.937961）、reach8192 40/40→36/40 で失敗した。
両方とも single holdout の wall gain だけでは採用しない。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/riskmix40-3250.bin
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 /tmp/riskmix40-3250.bin 1 par /tmp/risk.dmp 2 40
```

**判定**: prepared-start の max-tile 別 parameter 分離は不要だった。通常 60% を保った 40%
balanced checkpoint starts、3,250-game budget、6-game parallel batch、merged scale 2、hybrid
`-Dnn-simd` first-layer accumulator を採用する。実学習済み model の score / reach は SIMD / scalar
および hybrid / fused kernel の 2 つずつの独立 holdout で同一だった。5k / 25% serial の
10,795,169 moves / 208.6 s に対して 7,009,245 / 11.7 s は moves **−35.07%**、wall
**−94.39%**。3,000-game boundary、batch 7 の wall 中立、batch 8、scale 4、mix 41% 以上は採用しない。

## 2026-12-02: max-tile 別 hidden layer の no-go

#395 の balanced risk starts を維持したまま、1 本の value net の代わりに最大 tile で分離した
6 net（`<=256`, `512`, `1024`, `2048`, `4096`, `8192+`）を試した。各 net は学習前に同じ
出荷 weight を clone し、75% は通常開始、25% は balanced 2048 / 4096 / 8192+ checkpoint から
開始した。序盤の層を deep-start から保護できる一方、stage 境界で bootstrap target の value scale が
ずれるリスクを試す比較である。

学習条件は共通で 5,000 games、lr 0.0003、train seed 1。評価は「実際に学習して生成された
weight file」を使い、通常開始の 2-ply を 4 ranges × 10 games（9000..9039）で比較した。
学習 moves だけでなく、その model の score と到達率を必須 gate にした。

| policy | learning moves | wall | avg score | 2-ply reach4096 | 2-ply reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| shared riskmix25 control | 10,795,169 | 211.6 s | 147,319.0 ± 5,034.2 | 38/40 | 35/40 |
| max-tile separated | 11,127,699 | 253.9 s | 135,254.7 ± 1,100.3 | 39/40 | 29/40 |

候補は moves が **3.08% 増加**、wall が **20.0% 増加**し、score ratio は **0.918108** まで
低下した。到達率も reach8192 が 35/40→29/40 へ退化し、0.97 の score gate を満たさなかった。
unit tests は通ったため実装不備ではなく、同じ初期値から始めても TD の stage 別更新だけでは境界を
またぐ評価の一貫性と性能を保てない、という実験結果である。候補 code は保持せず no-go とした。

**判定**: clone 初期化と 75% 通常開始を組み合わせても、6 stage の独立 parameter は学習効率も
score も改善しない。効率を判定するときは学習量だけでなく、生成された model の normal-start
score と 2048 / 4096 / 8192 transition を同じ評価に含める。後で stage 分離を再試行する場合も、
同一 value scale を保つ bootstrap 設計を先に作る必要がある。

## 2026-12-02: 8192 後だけ snake rerank しても再現性のある改善は出ない（#391）

#386–#389 の負結果は全局面プールの相関だったため、狭めた仮説を独立に検証した。`Rerank` に
`min_max_tile` を加え、最大タイルが 8192 未満なら rerank を渡さない。8192 以上の局面だけ
best/second の NN gap が 0.05 以内なら `solver.evaluate(board) / reward_scale` を weight 0.2 で
加えて上位 2 手を並べ替える。開始盤面から 8192 到達まで、A/B は完全に同じ方策・spawn tape。
これにより「形を全体で効かせる」のではなく「8192 以降の救済だけ」を比較した。

実装・観測:

- row 8: `nn phase h4 (#171)` = A
- row 57: `nn phase h4 + post-8192 snake rerank 0.2 (#391)` = B
- 8192 到達直後の score/moves を記録し、最終値との差を post-8192 score/moves とした
- `rerank_checks` / `rerank_changes` を root の直列・並列・iterative deepening の全経路で集計
- pre-8192 では `activeRerank` が null を返すため通常 `phase_h4` と bit-identical

clean seed 2 範囲、各 20 ペア（9000–9019, 9100–9119）。9000 の run は 18 局でツールの
30 分 timeout に達したため、9018–9019 の 2 局を同じ seed の別 run で補完した。各 seed の
候補/対照は同じ tape を使うため、20 枚の seed 集合は連続している。

| seed | A/B paired mean diff | better / worse / equal |
| --- | ---: | ---: |
| 9000–9019 | **+6,828.0 ± 3,573.0** | 11 / 7 / 2 |
| 9100–9119 | **+1,157.8 ± 7,349.6** | 9 / 10 / 1 |
| pooled 40 | **+3,992.9 ± 4,058.8** | 20 / 17 / 3 |

`diff = B.score - A.score`。pooled では 1.0σ 未満で、採用条件の `+1,500 かつ t >= 2` を満たさない。
9000 の +6.8k も t=1.91 で閾値未満、holdout の +1.2k は符号だけ同じだが分散内で消える。
16384 到達は A=0/40、B=1/40。1 局の巨大差（+107,776）は 1 本であり、40 ペア全体でも有意にならない。

| seed | side | reach8192 | post-8192 score | post-8192 moves |
| --- | --- | ---: | ---: | ---: |
| 9000–9019 | A | 19/20 | 63,859.2 | 2,939.5 |
| 9000–9019 | B | 19/20 | 71,046.5 | 3,225.8 |
| 9100–9119 | A | 19/20 | 66,032.8 | 3,016.1 |
| 9100–9119 | B | 19/20 | 67,251.6 | 3,030.6 |

8192 に到達した 38 局ずつの平均で、candidate は post-8192 score **+4,203.1**、moves **+150.2**。
ただしこれは最終 score と同じ ±4.1k のノイズで、再現範囲では十分な効果量を示さない。

rerank は 36,014 回の近接チェックで 6,237 回手を変えた（**17.32%**）。8192 後の総 118,873 moves
に対する変更は約 **5.25%**。手は実際に 5% 変わっており、「評価が届いていない」のではない。
コストは seed 9100 で A 5.85 / B 5.80 ms/move、9018–9019 で A 5.80 / B 5.86、すなわち
探索コストに比べて foreign evaluator の追加は測定限界。speed ではなく value の改善量が不足。

**判定: no-go。** 8192 以降に限定して snake 評価を効かせても、手は変えるが、score の改善は
clean range で再現する大きさにならない。#386–#389 の「形は結果ではなく空きの従属変数」という
解釈に、「max>=8192 の因果介入でも再現性のある救済はない」を加える。既定 policy は変えない。

再現:

```sh
zig build nn -Doptimize=ReleaseFast -- 0 20 9000 0 1 pairrow 30 ai/solver/nn_weights.bin 1 - 8 57
zig build nn -Doptimize=ReleaseFast -- 0 20 9100 0 1 pairrow 30 ai/solver/nn_weights.bin 1 - 8 57
```
## 2026-12-03: batch 8 の step 数補正と序盤 50% starts の no-go

fused SIMD kernel 後の 3,250 games / riskmix40 で、wall をさらに縮める 2 案を screen した。
gate は「実際に学習して生成された model」の 2-ply score と 4096 / 8192 到達率で、holdout は
1 案ごとに未使用の seed 帯を 4 ranges × 40 games で使った（ratio 0.97 未満または reach が
control −2 を超えて下回れば不採用）。

1. **batch 8 + merged scale 2.3**。batch 8 は merge 回数が batch 6 より 25% 少ないので、
   1 step を `sqrt(8/6) = 1.15` 倍にした scale 2.3 で補正した。1,000-game screen は
   batch 6 / scale 2 の 3.7 s に対して 3.4 s、moves 2,116,245→2,179,480 で通過し、
   3,250-game full も 12.4→11.6 s（moves 7,009,245→6,961,709）で 24700..24859 を通った。
   しかし独立 holdout 25100..25259 では score 150,680.2→142,190.0（ratio **0.943654**）、
   reach8192 144/160→136/160 へ落ちた。batch 8 / scale 1・2 と同じく、最初の holdout だけ
   では判定できない。**不採用**。
2. **序盤 50% → 後半 40% の risk starts**。前半だけ deep starts を 50% にすると、50% 固定で
   失われた終盤の consolidation を 40% 側で保てるという仮説。100-game screen は moves
   205,660→203,593（**−1.0%**）と小さく、160-game holdout 24300..24459 で score ratio は
   1.005373 だったが reach4096 が 160/160→157/160 となり gate に届かなかった。**不採用**
   （効果量が小さく、到達率の退化を正当化できない）。

**判定**: 3,250 games / riskmix40 / batch 6 / merged scale 2 / `-Dnn-simd` を維持する。
batch 幅を広げる方向は、scale を step 数に合わせて補正しても 2 つ目の独立 holdout で
reach8192 が落ちるため、wall だけの gain では採用しない。risk start 比率も 40% が上限である。

## 2026-12-03: 中間 depth (max 512/1024) start を deep starts に混ぜる

riskmix40 は 60% の通常開始と 40% の低空き 2048/4096/8192+ 開始で、max tile 512/1024 の
中間帯だけを学習分布から外している。この帯は通常開始から 200 moves 前後かけて通るので、
その区間を実 board から始めれば同じ calibration をはるかに安く得られる、という仮説。

- **pool**: `isShallowStart` = max tile 512..1024 かつ空き 9..13。greedy self-play の
  afterstate から 4,096 個を専用 file (`2048-SHW`) に保存する。risk pool とは別配列・別 file
  にしてあるので、risk 側の抽選順と内容は shallow を足しても変わらない。
  `GAME2048_SHALLOW_DUMP=... GAME2048_SHALLOW_RECORD=1` の 1 pass で両方作れる。
- **start 抽選**: 1 game につき `rng.uintLessThan(u8, 100)` を 1 回引き、
  `[0, restart_percent)` が risk、`[restart_percent, restart_percent + shallow_percent)` が
  shallow、残りが通常開始。shallow 0 のときは抽選自体をしないので、既存 variant の rng stream は
  従来と bit 単位で同じ（tests: `shallow starts are opt-in and the off path keeps the rng stream`,
  `mixed starts split one draw into risk then shallow then opening`）。

3,250 games / batch 6 / merged scale 2 / lr 0.0003 / seed 1 / `-Dnn-simd`、risk 40% 固定で
shallow を 20% 加えた比較（control と candidate は同一 run で学習、評価は生成された model）。

| arm | moves | wall (3 回交互の中央値) | score (160 games × 3 holdout) | reach4096 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| riskmix40 control | 7,131,307 | 16.0 s | 145,585.3 (avg) | 476/480 | 424/480 |
| + shallow 20% | 6,901,760 | 15.9 s | 147,193.8 (avg) | 478/480 | 425/480 |

holdout は 25600..25759 / 25800..25959 / 26000..26159 の 3 本で、それぞれ
ratio 0.985304 / 1.030091 / 1.018457。1 本目だけ reach8192 が 2 game 下がったが、2・3 本目で
上回り、480 games 合計では score +1.10%、reach4096 +2、reach8192 +1 といずれも control 以上。
100-game screen でも moves 220,725→211,771（−4.1%）だった。

**判定**: 学習 moves は **−3.22%**、生成 model の score と到達率は 480 games で control 以上なので
採用する。ただし wall は 16.0→15.9 s で **noise 内**であり、「学習時間が短くなった」とは
言えない。時間短縮を主張するには、mechanism 側（start 分布）ではなく kernel 側の改善が要る。
なお risk 比率は 40% のままで、non-opening の合計は 60% に増えている。risk を増やす方向は
45% で score cliff、50% で reach4096 退化だったが、shallow はその制約を受けない。

**shallow 比率の上限**: shallow を 35%（risk 40% 固定、non-opening 75%）にすると、100-game
screen の生成 model が holdout 26200..26239 で score 133,974.8 vs 139,216.8（ratio **0.962346**）
となり 0.97 gate に届かなかった（到達率は reach4096 38 vs 39、reach8192 34 vs 33 で同等）。
20% は通り 35% は落ちるので、shallow の採用値は 20% とする。境界をさらに 1% 刻みで詰めるのは
holdout ノイズに対する当てはめになるため行わない。

**mid-depth クラスの幅**: 512..1024 / 9..13 empties を 512..2048 / 7..13 empties に広げても、
100-game screen で 206,831 → 205,355 moves（−0.7%）しか減らなかった。4096 枠が先着順で埋まるため
広げた帯（max 1024..2048, 7..8 empties）はほとんど入らず、実際の started board は狭いクラスと
ほぼ同じになる。band ごとの層化抽出を入れない限り幅を広げる意味はないので、採用値は
512..1024 / 9..13 empties のまま据え置く（広い版は holdout 26600..26639 で ratio 1.054647、
reach4096 39 vs 40、reach8192 37 vs 34 と品質は問題なかったが、削減量が門檻に届かない）。

**mid-depth バンドを 2 段に**: 4096 枠を shallow（512..1024 / 9..13 empties）と deeper（512..2048 /
7..8 empties）に分けて両方を記録し、20% share のまま 2 段から一様に引くようにした。100-game screen で
206,501 → 197,065 moves（−4.6%）で、screen の生成 model も 128,669.0 → 141,810.9（reach8192 28 → 34/40）
と良化。3,250-game 本番は 6,843,314 → 6,611,524 moves（**−3.4%**）/ 13.5 s。

| holdout (160 games each) | control (shallow のみ) | 2 段バンド |
| --- | --- | --- |
| 27200..27359 | 143,342.9 / 4096 158 / 8192 139 | 144,257.6 / 157 / 139 |
| 27400..27559 | 142,989.9 / 157 / 141 | 147,884.6 / 157 / **145** |
| 合計 320 games | 143,166.4 / 315 / 280 | **146,071.1** / 314 / **286** |

press が無く score +2.0%（320 games 合計）で reach8192 も +6 なので採用。プールは
`/tmp/game2048-shallow-both-v1.dmp`（shallow 4096 + deeper 4096）。壁時計は 13.5 s でノイズ内。

**mid-depth の share と深さは 20% / 5:5 が上限**: share を 28% にすると moves 197,065 → 204,093
(+3.6%)、deeper 半分を 6/8 に寄せると 197,065 → 211,223 (+7.2%) と、どちらも moves が増えた。
品質側はむしろ良化した（screen model の score 1.10 / 1.04）ので、これは「深い開始 → 強い手 →
ゲームが長くなる」という**指標の交絡**であり、深さを足すほど moves は増える。よって
share 20%・2 段を 5:5 で引く現在値が moves の局所最適であり、これ以上は詰めない。
なお moves は「弱い方に転ぶ」危険のある代理指標なので、採用判定は必ず生成 model の holdout 品質
（score と reach4096/8192）とセットで行う。壁時計は 13–16 s で run 間ノイズが ±1–2 s あり、
moves の 1% 差では判別できない。

### batch 8 を新しい start mix で再試行 → no-go

start 分布が変わったので、過去に score で落ちた batch 8 を step 数補正した merge scale
2·√(8/6) = 2.3 で再試行した（start mix は採用値: riskmix 40 + mid-depth 20、lr 0.0003、seed 1、
`-Dnn-simd`、3,250 games）。

| arm | batch / scale | 学習 moves | 学習 s | 生成 model の評価 |
| --- | --- | --- | --- | --- |
| control | 6 / 2 | 6,611,524 | 12.9 | 28200..28359 で 146,856.2 / 4096 160 / 8192 145（96 s） |
| candidate | 8 / 2.3 | 6,840,528 (+3.5%) | **11.2** | 評価が終わらない（1 game > 10 min） |

壁時計は −13% だが moves は増え、さらに生成 model は探索が破綻して 1 game すら 10 分で
終わらない（control は 160 games を 96 s）。merge scale を 1、√8、2.3 のいずれにしても
batch 8 は「1 つ目の holdout は通るが深いところで壊れる」same mechanism を再現したので、
batch 8 は scale を変えても採用しない。batch 6 / scale 2 が上限。

## 2026-12-04: next-tile mission 別 hidden layer + 100% checkpoint start の no-go (#397)

出荷 net の hidden layer を最初から共有すると、すでに 2048 / 4096 / 8192 がある board を
100% start にして学習したとき、その更新が序盤の価値も壊す、という懸念を検証した。
通常開始を一切混ぜず checkpoint だけで学習量を減らしつつ、shared hidden を使う control と、
board から決めた next-tile mission ごとの 16 net に更新を閉じ込める候補を比較した。
候補は score や絶対 max tile ではなく、唯一の最大 tile を anchor として除外し、残る最も高い
support level とその個数から「次につくる target level」を選ぶ。たとえば `2048 + 1024` と
`4096 + 1024` はどちらも target 1024、support が 2 枚なら両方 target 2048 になる。
各 mission net は同じ出荷 f64 net の byte-identical clone から始める。

比較条件を固定した:

- base: `ai/solver/nn_weights.bin`
- pool: balanced low-space 2048 / 4096 / 8192+ の 65,535 boards、各 21,845
- 学習: serial、5,000 games、lr 0.0003、train seed 1、checkpoint start 100%
- control: 共有 1 net の `riskmix 100`
- candidate: 16 mission nets の `mission 100`
- 評価: 通常開始 2-ply、40 games、同じ spawn tape、f32、A=shared B=mission、B−A paired

pool 生成は 1,000 games / 2,829,974 policy moves / 54.4 s で、1,606,880 件を統制抽選で
落として各 bucket を等量にした。学習と paired evaluation の再現形は次の通り:

```sh
cp ai/solver/nn_weights.bin /tmp/issue397-risk-source.bin
zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0 1 riskdump 30 /tmp/issue397-risk-source.bin 1 - /tmp/issue397-risk.dmp

cp /tmp/issue397-risk-source.bin /tmp/issue397-shared100.bin
GAME2048_ROOT_THREADS=1 zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 diag riskmix 30 /tmp/issue397-shared100.bin 1 - /tmp/issue397-risk.dmp 100

GAME2048_MISSION_BASE=/tmp/issue397-risk-source.bin GAME2048_ROOT_THREADS=1 \
  zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 diag mission 30 /tmp/issue397-mission100.bin 1 - /tmp/issue397-risk.dmp 100

GAME2048_ROOT_THREADS=1 zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- \
  0 20 9000 0.003 2 missionpair 30 /tmp/issue397-mission100.bin 1 - /tmp/issue397-shared100.bin
```

| policy | learning moves | train wall | paired avg | reach4096 | reach8192 | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared100 | 5,327,695 | 104.2 s | 148,357.1 | 40/40 | 36/40 | 846.3 | 0.36 |
| mission100 | 4,906,362 | 115.6 s | 138,745.9 | 40/40 | 35/40 | 855.7 | 2.95 |

mission は learning moves を **7.9%** 減らし、通常開始の historical control
12,799,987 moves / 309.4 s に対しては moves **−61.7%**、wall **−62.6%** だった。
一方、shared100 自体が同じ通常開始 control 比で moves **−58.4%**、wall **−66.3%** なので、
mission の wall は route ごとの 16-net access と memory traffic の分だけ shared100 より
**10.9% 遅い**。16 net のうち missions 0, 1, 2, 14, 15 は出荷 base と byte-identical のまま
保護されたが、checkpoint board でも lower-support target を使うため missions 3..13 は更新された。

40-game paired result は B−A **−9,611.2 ± 6,326.7**（12 better / 28 worse）、
`mean - 2 * stderr = -22,264.6` で paired quality gate を満たさない。reach8192 は 36/40→35/40、
score は −6.5%、ms/move は **8.19 倍**で、quality・reach・latency の gate をすべて外した。
parameter 分離自体は成立し、観測されなかった mission の net は実際に保護されたが、full hidden
16 本という形では更新の局所化より動的 routing / working set と 16 f32 net conversion の cost が大きく、
normal-start の価値も改善しなかった。

**判定**: 不採用。通常 policy の default や出荷 weight は変更しない。次に分離を試す場合は 16 full net の
全探索 leaf 切替ではなく、shared feature を保った安い mission adapter / head に限定し、現在の paired gate と
`ms/move` gate を最初から通す設計から始める。

**この記録について**: 上の数値と再現コマンドは `mission` / `missionpair` variant を実装した PR #398 の
ブランチで測ったもの。#397 は no-go で close 済みで、PR #398 もコードを main に入れずに close したので、
main にはこの記録だけが残る（`mission` variant も `GAME2048_MISSION_BASE` も main には無い）。main はその後
variant を spec テーブルに、pair 比較を `runPairPhase` に整理し、同じ拡張点には `tailhead`（#403）が入っている。

## 2026-12-04: 8192 / 空き 1 terminal checkpoint だけの学習効率（#399）

#397 の balanced 2048/4096/8192+ を 100% start にすると 5,000 games は
12,799,987→5,327,695 moves / 309.4→104.2 s となったが、wall の削減は 66.3% に止まり、
依頼された「score −10% 以内で wall −80%」には届かなかった。次に architecture や update は
変えず、実対局で採れた 8192 / 8192+ checkpoint のうち、空き 1 の terminal subset だけを
start 分布として使う route を測った。`riskmix 100` に渡す dump は通常の `2048-DMP` なので、
load / draw / spawn / TD の経路は balanced riskmix と同じである。

source pool は #397 と同じ 1,000-game `riskdump`（2048/4096/8192+ を各 21,845、空き 1–6）。
`max >= 8192` かつ空き 1 だけを選ぶと 65,535 件から **1,393** 件である。開始前の
lr=0 horizon screen では 100 games が 53,843 moves（538.4 moves/game）。空き 1–3 の 10,695 件は
69,614 moves（696.1/game）だったため、90% terminal + 10% opening では 80% 削減に届かない。
効率目標を優先する候補を **100% terminal / 空き 1** に確定した。

lr 0.0003 / seed 1 の 100-game screen は 44,313 moves / 0.8 s で、同じ historical serial
screen の 191,881 moves / 3.2 s から moves **−76.9%**、wall **−75%**。生成 model を
shipped base と 20 games paired した score は candidate 139,931.4、base 136,135.8 で
candidate +3,795.6 だった（`pairw` 表示 B−A = −3,795.6±6,816.1、9 better / 11 worse だが
screen に崩壊はない）。

5,000-game full は次の通り。control は 2026-12-02 の同じ出荷 net / lr 0.0003 / seed 1 /
通常開始 5,000-game result、candidate は 1,393 件の terminal pool から 100% start した。

| arm | learning moves | wall | delta |
| --- | ---: | ---: | ---: |
| ordinary-start control | 12,799,987 | 309.4 s | — |
| 8192 / empty1 100% | **2,816,682** | **52.2 s** | moves **−78.0%** / wall **−83.1%** |

通常開始 9000..9039 の 2-ply same-spawn paired 40 games では candidate score 137,103.9、
shipped base 127,222.0、candidate advantage **+9,881.9±6,520.0**（20 better / 20 worse）。
同じ seed の non-paired 40 games では次の通りで、score は target の 90% floor を超えた。

| policy | avg score | reach4096 | reach8192 | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: |
| shipped base | 145,775.8 | 40/40 | 37/40 | 829.6 | 0.08 |
| terminal-only trained | **143,146.0** | **39/40** | **33/40** | 829.3 | 0.08 |

non-paired score ratio は **0.981960**（−1.8%）、inference cost は同じ net layout なので変わらず、
paired quality と score floor は通った。ただし reach4096 が 1、reach8192 が 4 退化しており、
moves 削減も user の 80% wall target とは別指標で 78.0% に留まる。`docs/measurement.md` の
reach 非退化 gate を外すため、default / shipped policy には採用しない。

**判定**: 実対局の terminal checkpoint だけへの start 分布変更でも、wall を 83% 減らしながら
score をほぼ維持できることは確認した。序盤崩壊は起きず、探索速度も変わらない。一方で
8192 到達を 37/40→33/40 失ったため、これは「強さを保った採用 recipe」ではなく、
**10% score budget の中で wall 80% を狙う opt-in fast-training 証拠**として残す。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue399-risk-source.bin
zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0 1 riskdump 30 /tmp/issue399-risk-source.bin 1 - /tmp/issue399-risk.dmp
python3 scripts/filter_nn_dump.py /tmp/issue399-risk.dmp /tmp/issue399-terminal.dmp \
  --min-tile 8192 --min-empties 1 --max-empties 1
cp ai/solver/nn_weights.bin /tmp/issue399-terminal5000.bin
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue399-terminal5000.bin 1 - /tmp/issue399-terminal.dmp 100
zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- 0 20 9000 0 2 pairw 30 /tmp/issue399-terminal5000.bin 1 - ai/solver/nn_weights.bin
```

抽出 script は `scripts/filter_nn_dump.py`、binary size / magic / class filter は
`scripts/filter_nn_dump_test.py` で固定する。

生成 model は `ai/solver/models/nn_terminal8192_e1_g5000_s1.bin` として `#399` から分離保存した
（296,472 B、SHA-256 `6a3271df87407703a900a8e6add67200ff03dda2d6d0c878a48529007e337c55`）。
metadata は同名 `.json`。これは experimental artifact で、同梱既定の `nn_weights.bin` には
上書きしない。`scripts/deploy-pages.sh` は両ファイルを `models/` に配布するので、browser の既定
solver と実験 net を名前で区別して download できる。

## 2026-12-04: phase 別の same-state policy guard（#404）

`max tile` だけで opening（1024 未満）、middle（1024–4096）、terminal（8192+）に分け、通常の
pair score とは別に「A が訪れた exact board で B が同じ move を選ぶか」を記録する opt-in
`phasepair` を追加した。score は分類へ使わない。これは #399/#402 のように start 分布だけを
変えた run で hidden layer まで局所更新から保護されているかを判定する guard である。

同じ shipped net を A/B にした smoke では、opening 487 compared / 0 disagree、middle 3,244 / 0、
terminal 1,693 / 0 で、同一 policy として 0.000% になった。これにより classifier と probe が
同じ state から同じ decision を見ていることを固定した。

#402 の terminal98 candidate を A、shipped base を B にした 1-game smoke は次の通り。

| phase | compared | disagree |
| --- | ---: | ---: |
| opening | 521 | 248（47.601%） |
| middle | 3,214 | 875（27.225%） |
| terminal | 2,994 | 753（25.150%） |

terminal start から学習しても **opening の 47.6% で policy が変化している**。したがって #399 /
#402 は「terminal だけを見せた 1-net fine-tune」であり、parameter isolation ではない。次の
#403 では shared trunk と terminal output head を分離し、この table の opening disagreement が
0 になることを別の success condition にする。

再現:

```sh
GAME2048_ROOT_THREADS=1 zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- \
  0 1 9000 0.003 1 phasepair 30 /tmp/issue402-terminal98.bin 1 - \
  ai/solver/nn_weights.bin
```

## 2026-12-04: terminal 98% + opening 2% の reach 回復（#402）

#399 は `8192+ / empties=1` へ 100% start すると wall を 83.1% 削減し score は 98.2% 保ったが、
reach8192 を 37/40→33/40 に下げた。共有 hidden parameter の opening calibration を完全に失わない
よう、同じ terminal pool を 98%、通常 start を 2% の game-level mixture へ下げるだけを試した。
architecture / reward / spawn / search / lr / seed は変えない。

100-game screen は 42,229 learning moves / 0.8 s で有限かつ score cliff の兆候はなかった。full
5,000 games は次の通り。

| arm | learning moves | wall | delta |
| --- | ---: | ---: | ---: |
| ordinary-start control | 12,799,987 | 309.4 s | — |
| terminal98 + opening2 | **2,861,979** | **53.6 s** | moves **−77.641%** / wall **−82.677%** |

candidate は 296,472 B、SHA-256 `f622e69ccfc990ce1db14a44edbcf433bcc51fed0f8605fcdcce8089ea5c365b`。
通常開始の same-spawn paired 40 games で A=terminal98、B=shipped base とすると B−A は
**−1,881.5 ± 7,532.7**（B better 17 / worse 22 / tie 1）。candidate と base の差は parity で、
terminal100 に見られた paired advantage を再現するほどの大きさではない。

同じ通常開始 seed 9000..9039 の 2-ply non-paired 結果は次の通り。

| policy | avg score | reach4096 | reach8192 | leaves/move | ms/move | dead<2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped base | 145,775.8 | 40/40 | 37/40 | 829.6 | 0.08 | 0/40 |
| terminal98 | **148,402.1** | **39/40** | **36/40** | 826.5 | 0.08 | 0/40 |

score ratio は **1.018016（+1.80%）**で、user の -10% floor と wall -80% target は両方通過した。
terminal100 の reach8192=33/40 に対しては 3 game 回復したが、shipped base の 37/40 には 1 game
届かない。`docs/measurement.md` の標準 no-reach-regression gate を外すため default には採用しない。
また moves 削減は 77.641% で、user の 80% 指標は wall についてのみ達成である。

**判定**: 2% opening を残すだけで score は base を上回り reach を terminal100 より改善できた。
wall -80% と score -10% の user tradeoff には合うが、reach を完全回復する architecture-level
isolation ではない。#404 phase probe はこの candidate でも opening 47.601%、middle 27.225%、terminal
25.150% で policy が変わることを示しており、全層を共有する start-distribution tune である。
endgame-only retraining の性質は #403 の frozen-trunk output head で別に検証する。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue402-terminal98.bin
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 riskmix 30 \
  /tmp/issue402-terminal98.bin 1 - /tmp/issue402-terminal-e1.dmp 98
zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- \
  0 20 9000 0 2 pairw 30 /tmp/issue402-terminal98.bin 1 - \
  ai/solver/nn_weights.bin
```

## 2026-12-04: frozen trunk + terminal output head only（#403）

#399/#402 は terminal checkpoint の start 分布を偏らせただけで、`w1/b1/w2/b2/w3/b3` を
全て更新する 1-net fine-tune だった。#404 の #402 probe でも opening phase の 47.601% で move
が変わった。endgame のみを後から再学習したいという #403 の要件に対しては、次の構成を試した。

- `w1/b1/w2/b2` と通常 `w3/b3` は base `Net` に byte-for-byte freeze
- 8192+ board だけ、clone 初期化した 32-wide `terminal_w3` と `terminal_b3` を使う
- terminal TD update はその 33 f64 parameter だけを更新
- opening / middle は base output をそのまま使う（terminal を見越す search boundary を除く）
- file は distinct magic `2048-TH\x00`。plain `2048-NN\x00` との誤読みを拒否
- eval は同じ selector を使う f32 twin。search loop は増やさず `Value.tail_head32` で route

同じ base / lr 0.0003 / train seed 1 / `8192+ / empties=1` 100% start で 100-game smoke は
48,036 moves / 0.9 s。2-game `tailpair` の policy 差分は opening 0/974、middle 1/6,509、
terminal 292/6,144 だった。middle の 1 件は 4096 から 8192 への move を terminal head で
評価した boundary case である。

full 5,000-game run は **2,404,992 learning moves / 44.1 s**。通常開始 control の
12,799,987 / 309.4 s に対し moves **-81.2%**、wall **-85.7%**。candidate は 296,736 B、
SHA-256 `939649172f8f88794803f0795870ea92793784356b8caf97b84f53749f905c28`。
file header 後の `base: Net` payload は source `ai/solver/nn_weights.bin` と byte-for-byte 一致し、
差分は 33 parameter の terminal head だけだった。#403 の user targetである
80% wall削減を、opening parameter を固定したまま通過した。

40-game 2-ply same-spawn `tailpair`（A=tailhead, B=shipped base）の B−A は
**+5,583.8 ± 4,435.3**（base better 23 / tail better 12 / tie 5）。paired avg は tailhead
140,601.6、base 146,185.4。phase report は次の通り。

| phase | compared | disagree |
| --- | ---: | ---: |
| opening | 19,678 | **0（0.000%）** |
| middle | 127,661 | 243（0.190%） |
| terminal | 87,623 | 8,413（9.601%） |

middle の差は 4096→8192 boundary への lookahead で terminal head を使った状態を含む。
opening board での value / selected move は base と完全一致した。これは #399 の start 分布変更と
異なり、**後から terminal だけを再学習して opening を壊さない parameter isolation** を実証する。

通常開始 2×20 games の 2-ply non-paired eval は次の通り。

| model | avg score | reach4096 | reach8192 | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: |
| tail-head candidate | 136,283.7 ± 3,572.9 | 39/40 | 34/40 | 862.6 | 0.09 |
| shipped base | 145,775.8 | 40/40 | 37/40 | 829.6 | 0.08 |

score ratio は **0.93489（-6.51%）**なので、user の約 -10% budget と 80% time 削減は通過した。
一方、paired quality、reach4096、reach8192 の標準 adoption gate は外すため default へは採用しない。
terminal only の 33-parameter head は isolation を達成したが、今回の terminal quality を base 以上へ
押し上げる capacity ではなかった。次の候補は output head の拡張、terminal boundary の別 head、または
head-only の lr / start mixture であるが、本 issue では同時に変えない。

再現:

```sh
GAME2048_TAIL_BASE=ai/solver/nn_weights.bin \
zig build nn -Doptimize=ReleaseFast -- 5000 0 9000 0.0003 1 tailhead 30 \
  /tmp/issue403-tailhead5000.bin 1 - /tmp/issue402-terminal-e1.dmp 100

zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- \
  0 20 9000 0 2 tailpair 30 /tmp/issue403-tailhead5000.bin 1 - \
  ai/solver/nn_weights.bin

zig build nn -Doptimize=ReleaseFast -Dnn-f32=true -- \
  0 20 9000 0 2 tailhead 30 /tmp/issue403-tailhead5000.bin 1 - \
  - 25 2
```

## 2026-12-05: 深い start を厚くすると同じ予算で強くなる（#455–#456）— 併せて seed 交絡の撤回（#446–#450）

### まず撤回: 「mid-depth share 30 → 50 で +2.3k」は seed 1 の引きだった

share を 30 / 40 / 50 に振った 320-game holdout は seed 1 では単調増加だった（146,612.4 /
148,003.5 / 148,786.5、reach8192 286 / 294 / 299）が、train seed 2 3 4 の平均に変えると順序が
反転した。

| share | seed 1（旧） | seed 2 3 4 平均（新） | 平均のばらつき |
| --- | --- | --- | --- |
| 30 | 146,612.4 / 286 | **147,038.8 / 291** | ±0.4k（安定） |
| 40 | 148,003.5 / 294 | 144,775.2 / 284 | — |
| 50 | 148,786.5 / 299 | 144,380.2 / 287 | ±4.4k（当たり外れ） |

share 50 は「平均は下がり、分散だけ増える」ので撤回し、既定を 30 に戻した。教訓は 2 つ:
**80-game holdout の ±5k では 3–9k の差は判定できない**こと、そして
**eval tape を替えるだけの追試は train seed 交絡を消さない**こと（前回「再現した」と書いたのは
tape を替えただけで、seed は 1 のままだった）。以降の A/B は train seed 2 3 4 の平均で行う。

### 本題: deep start を 70% にすると同じ 3,250 games で +2k、5,000 games で +3.2k

| arm | 構成 | score（320 games, seed 2 3 4 平均） | reach8192 | 学習 moves | 学習 s |
| --- | --- | --- | --- | --- | --- |
| 旧採用 | riskmix 40 + mid 30, 3,250 games | 147,038.8 | 291 | 6,597,172 | 14.9 |
| deep 70 | riskmix 70 + mid 30, 3,250 games | 149,291.6 | 286 | 4,830,091 | 12.0 |
| **新採用** | riskmix 70 + mid 30, **5,000 games** | **150,274.1** | **295** | 7,647,029 | 18.9 |
| 予算超過 | 同上 7,000 games | 147,125.1 | 278 | — | — |

深い開始は 1 game が短い（70% の開始が既に深い）ので、同じゲーム数で moves が 25% 減り、
その分だけ別の盤面を見られる。旧 3,250 games の「山」は 40% mix の壁時計に対する最適点で
あって、データ量の最適点ではなかった。5,000 games は 3 ノード（3,250 / 5,000 / 7,000）で挟んでも
鋭い山なので、ここが新しい予算の山。unseen holdout（seeds 29320..29639）でも
**150,319.2 ± 1,390.5 / 289** と再現した。

同時に閉じた軸（すべて seed 2 3 4 平均、320-game holdout）:

| 軸 | 結果 | 機構 |
| --- | --- | --- |
| mid share 20 vs 30（deep 70 固定） | 147,951.4 vs 147,038.8 | 20–30 は飽和、差はノイズ |
| deep 90 + mid 10 | 150,251.1 / 290 | score は同点、reach8192 が −5 で 30% の中間帯は必要 |
| 平坦 mix 無し（plain resume） | 141,767.4 | deep start + mid 帯で **+5.3k**（この recipe の本体） |
| lr 1.5e-4 / 3e-4 / 6e-4 | 144,302.4 / **150,274.1** / 147,987.9 | 両側が落ちる綺麗な局所最適 |
| lr floor 0.2（`GAME2048_LR_END`） | 149,719.9 / 299 | score は tie、reach は +4。metric は score なので不採用 |
| batch 10 | 146,168.1 | batch 6 が上限 |
| 新しい deep pool（現行 model で再録、6.0M 捨て） | 150,224.8 / 289 | pool の出所は無関係、deep 盤面は汎用 |
| 3-seed soup に同梱 net を混ぜる | 145,435.7 | 弱い basin を混ぜると落ちる（旧 recipe の +1k はノイズ） |
| start mix のスケジュール（70→90、70→50） | 148,218.5 / 146,846.0 | 割合は最後まで一定が良い（ランプの env ノブは #449 で削除） |
| expected-spawn target（spawn 全平均） | 142,833.7 / 284、5 倍の時間 | 引いた spawn は**役に立つノイズ**。n-step と同じ理由で除去は逆効果 |
| 2-pass expert iteration（pool 再録 → 再学習） | 146,438.7 / 290 | pool v2 の価値は 3,250 games で使い切る |

ランプ（deep share を走行中に動かす、`restart+shallow` は一定）と
`GAME2048_EXPSPAWN`（mix 経路でも expected-spawn を使う）は実装・テスト済みで既定は無効。
ramp は base と同じ値を渡すと重みが bit 一致するので、mechanism の検証は取れている。

### 現行の採用 recipe

`ai/solver/nn_weights.bin`（同梱 net）から、`riskmix` 70% + mid 30% を 5,000 games、
batch 6、lr 3e-4 → 10% まで線形減衰、deep pool `/tmp/game2048-risk-v2.dmp`、
mid pool `/tmp/game2048-shallow-both-v1.dmp`、seed 2 3 4 の平均。**320-game holdout で
150,274.1 / reach8192 295**（同じ tape で同梱 net は 137,078.3 / 273）。
3,250 games 版（149.3k / 12 s）は壁時計が厳しいときの代替。

## 2026-12-05: 学習効率の測定（#492）— 同じ点数に到達するまで mix は resume の 1/7 の計算量

評価は「強さ」ではなく「強さ / 学習コスト」で測った。起点は同梱 net（`ai/solver/nn_weights.bin`）、
budget は 1,000 / 2,000 / 5,000 games、各点を 160 games（8 ranges × 20、seed 29960、paired）で評価、
2,000 と 5,000 は train seed 2 3 4 の平均（1,000 は seed 2 のみ）。160-game の stderr は 1.1–2.9k なので
点数の差は ±2k 程度までしか読めないが、コスト側（秒・moves）は正確。

| arm | games | score（3 seed 平均） | 秒 | moves | pt/s | pt/百万 moves |
| --- | --- | --- | --- | --- | --- | --- |
| 起点 | 0 | 137,544.7 | 0 | 0 | — | — |
| mix 70/30 | 1,000 | 141,217.6 | 3.6 | 1.44M | 1,020 | 2,558 |
| mix 70/30 | 2,000 | 143,690.2 ± 1,010 | 7.0 | 2.96M | 882 | 2,077 |
| mix 70/30 | 5,000 | **149,507.1 ± 975** | **18.8** | 7.56M | **636** | **1,582** |
| resume | 1,000 | 137,121.6 | 12.6 | 2.58M | −34 | −164 |
| resume | 2,000 | 141,618.0 ± 1,401 | 25.6 | 5.23M | 159 | 780 |
| resume | 5,000 | 142,479.8 ± 2,347 | 63.4 | 13.03M | 78 | 379 |

- 5,000 games での効率比は **点数/秒 8.2 倍、点数/百万 moves 4.2 倍、点数/1,000 games 2.4 倍**。
- ゲーム単価: mix 1,513 moves / 3.8 ms、resume 2,606 moves / 12.7 ms。deep start（70%）が game を短くするので、
  同じ予算で 1.7 倍の moves、3.5 倍のゲームを踏める。80 ゲーム/秒 程度の割合で start 状態を訪問できる。
- resume は 2,000 → 5,000 games で +861（3 倍の計算量で noise 内）、mix は +5,817。**mix は予算を増やすと伸び、
  resume は 2,000 games で飽和する**。
- marginal 効率は mix でも 1,020 → 636 pt/s と逓減する（易しい利得から取るため）。それでも resume の
  159 → 78 pt/s より一桁上。
- 実務的な読み: 60 秒の学習予算なら mix は約 149.5k、resume は約 142.5k。1,000 games（3.6 秒）で既に
  同梱 net を +3.7k 上回る。resume は 1,000 games 時点で同梱 net より −0.4k（早期は悪化する）。

## 2026-12-05: 同梱 net を差し替え（#493）— pairw 200 局で +12,628 ± 3,206

`/tmp/kept-150k.bin`（riskmix 70/30 を 5,000 games、batch 6、lr 3e-4→10%、seed 2 3 4 の平均）を
`ai/solver/nn_weights.bin` に採用した。差し替え前の同梱 net は `/tmp/shipped-prev.bin`
（sha256 先頭 `7e07f1d0c8072dff`）、新しい同梱 net は `fc7655f55a9e2069`。判定は docs/measurement.md の 3 条件:

| 条件 | 測定 | 結果 |
| --- | --- | --- |
| 1. `pairw` で `mean − 2σ > 0` | 200 局 seed 9000（40 局では +14,450 ± 8,301 で判定不能だったので、結果を見る前に 200 局と決めた） | **+12,627.9 ± 3,205.8**（129 勝 71 敗）→ margin **+6,216.3** |
| 2. 非ペア表で悪化しない | seed 9000 / 9100 の 40 局表は ±10,000 で読めない（9000 は −5,931、9100 は +19,727） | 未使用の 4 tape（seeds 29960..30279、320 局）で +12,775（stderr 1,595）= 8.5σ を根拠に採る |
| 3. ms/move が悪化しない | 同じ tape で交互に測り直し（先に候補、後に旧 net） | 0.08 / 0.08 ms/move。最初の表の 0.10 は実行順のノイズだった |

差し替え後の確認: `zig build wasm -Doptimize=ReleaseFast` → `game2048.wasm` 2,426,845 B、
`node scripts/wasm-smoke.mjs` → `OK: 3 policies (nn2, nn3, nn3e), 10 applied moves, slowest solve 4 ms`、
`node scripts/wasm-root.test.mjs` / `scripts/search-workers.test.mjs` 通過、`bash scripts/gate.sh fast` 通過。
ブラウザの強さの表（README の `nn2` / `nn3` 行）は新しい同梱 net で取り直した。

## 2026-12-06: 二度目の anneal は効かない（#492）— レシピは不動点にいる

| arm | tail_score_320（2 tape） | 学習 | stint |
| --- | ---: | ---: | ---: |
| 1 stint x 5,000 局（kept） | **125,816.5** | 15.3 s / 7.48M moves | 1 |
| 2 stint x 5,000 局（`PIPELINE=restart`） | 124,975.1 | 34.5 s / 15.1M moves | 2 |

- 5,000 局の最適点が anneal の形の産物なら、schedule を張り直す二度目の焼きで伸びるはずだったが、
  2 倍の計算量で −0.7%。7,000 局連続（#457、147,125.1）、6 seed soup（#478）、soup start（#464）、
  pool の再録（#463）と同じ結論で、このレシピは自分の出力に対して不動点。
- 計測の修正: 2 stint の run はコスト指標が最後の stint しか数えておらず、`PIPELINE=restart` が
  実際の半分（17.4 s vs 34.5 s）に見えていた。`training_stints_<arm>` を追加し、
  `training_seconds` / `training_moves` は全 stint の合計にした。

## 2026-12-06: 幅を広げて初期化する（net2wider）は効かない（#498）

`GAME2048_WIDEN_FROM=<narrow.bin>`（既定の源は 128/32、`GAME2048_WIDEN_H1` / `_H2` で指定）を足し、
狭い重みファイルを **関数を変えずに** 広い net へ展開できるようにした（`nn.widen` / `nn.loadWidened`）。
余った hidden を既存 unit のコピーにし、その出力重みを 0.5 倍、元の unit 側も 0.5 倍にする。
ReLU は正の同次性があるので `0.5*(w·h) + 0.5*(w·h) == w·h`、つまり展開直後の V は元の V と一致する
（幅 128→192 で実測: 40 局 149,230.3 vs 149,338.1、leaves/move は 865.9 で同一、差は浮動小数の
足し合わせ順だけ）。

| arm | tail_score_320（2 tape） | 学習（3 seed 合計） | パラメータ |
| --- | ---: | ---: | ---: |
| 128x32（kept） | **125,816.5** | 47.8 s / 22.8M moves | 37,057 |
| 192x48（widen して 5,000 局） | 123,307.3 | 112.4 s / 23.1M moves | 88,705 |
| 192x48（widen して 20,000 局） | 123,409.3 | 463.0 s / 92.9M moves | 88,705 |

- 同じ 5,000 局で 2.25 倍のパラメータを持つ net は −2.0%（reach8192 290 vs 295）。ゲーム数を 4 倍の
  20,000 局にしても 123,409.3（5,000 局との差は 100 点 = ノイズ）で、**容量を増やしても同じ壁**に当たる。
- 幅を上げるとゲーム数を増やしても回復しない（5,000 局と 20,000 局で差は 100 点）。`#452` の
  「from scratch で capacity が +12%」は 100,000 局・生の重みでの話で、温かい start からの
  微調整では容量は資源になっていない。レシピの飽和（3,250→5,000 で +1k、7,000 で −3k、
  2 stint で −0.7%）と同じ「データとレシピが律速」という結論。
- 展開コードは残した（既定は無効、`GAME2048_WIDEN_FROM` 未設定なら従来どおり厳密一致のロード）。
  容量の軸はここで閉じる: 幅を上げても点数は 123.3-123.4k で頭打ち。

## `pairw` / `pairrow` のペアを並列化する（#423）

`pairw` は 20 ペアを 1 スレッドで回していた。各ペアは「A が spawn tape を記録 → B が同じ tape を
replay」で閉じているので、ペア同士を並列化できる。邪魔していたのは 2 つだけで、どちらも共有状態:

1. `pair_rng` 1 本。A の消費量が手数で変わるので、ペア i の seed は 0..i-1 を回し終えないと決まらない。
2. `spawns` の共有 buffer（20,000 件）を全ペアが使い回していた。

seed は `pairSeed(eval_seed, pair, side)` = splitmix64 に `(seed, ペア index, 側)` を入れたものへ変え、
ペアごとに tape 用の slice（`pairs * 20,000`）と結果 slot を持たせた。A→B の依存は 1 ワーカー内で
完結する。集計は index 順に後から行うので、stderr の並びもスレッド数に依存しない。

旧 stream は順序依存なので `GAME2048_PAIR_LEGACY=1` のときだけ 1 スレッドで再現する（旧 trace の追試用）。
`GAME2048_PAIR_THREADS` は 1 コマンドラインで 1 本 / 8 本を測るためのノブで、既定は
`GAME2048_THREADS`（未設定なら 8）。

短検証（rung 2048、`/tmp/game2048-risk-v2.dmp`）:

| ケース | 1 thread | 8 threads | 結果 |
|---|---|---|---|
| `pairw` 4 ペア（`0 2 29960 0 2 pairw ... /tmp/es-a.bin`） | 19.1 s | 6.2 s | ペア行・集計とも byte 一致 |
| `pairw` 8 ペア（`0 4 ...`） | 36 s | 8.3 s | byte 一致、wall **0.23 倍** |
| `pairrow` 4 ペア（`... - 0 2`） | 10 s | 2.9 s | スコア・moves・到達数が一致（ms/move は計時なので除く） |
| `GAME2048_PAIR_LEGACY=1` vs 変更前の main | 17.7 s | 17.9 s | **ペア行が完全一致**（旧 seed stream の再現を確認） |

`pairrow` の node TT は `threadlocal` なのでペアごとに別の表になり、値は表の内容に依存しない
（memo の当たり外れだけが変わる）ので安全だった。判断は「行を絞る」ではなく「ペア単位に割る」で足りた。

再現:

```sh
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp GAME2048_PAIR_THREADS=8 \
  zig build nn -Doptimize=ReleaseFast -- 0 4 29960 0 2 pairw 30 ai/solver/nn_weights.bin 1 - /tmp/es-a.bin
```

## 2026-12-10: 2行盤面（a c e f / b d g h）は蛇行に勝てない（#477）

人間の高得点盤面でよく見る「上位2行だけを降順に並べ、残りを自由マスにする」形を `Layout.two_row` として
足し、`ordered` で 4（`a c` / `b d` の 2×2 だけ）〜8 を掃引した。数字は docs/evalab.md の「2行盤面」節。

- holdout（seed 7000・10×40・depth 2）で baseline 34,116.9 に対し `two_row,ordered=7` 27,908.3 /
  `ordered=4` 25,653.8。−18〜−25% で、400 局の baseline は #114 の holdout と 1 点も違わないので誤差ではない。
- 効いているのは「2行に絞ること」ではない。同じ 8 マスを蛇行順で拘束した `snake,ordered=8`（30,774.8）と
  2×2 ブロック順の `block2,ordered=8`（31,548.5）は、seed 4000・5×40 の baseline 31,956.2 と並ぶ
  （`block2,ordered=8` は seed 7000 の holdout でも 30,912.0）。
  つまり **2行の中の順序** が負けている。
- 順序ペナルティを弱めると `order=0`（30,361.3）に近づく。2行形の順序は「無いほうが良い」側に働く。
- probe（`zig build probe`、同じ 10 枚を同じ 10 マスに置く）でも、NN はどちらの向きでも snake 盤を
  2行盤より 14〜15 高く評価する（1000 点単位）。手工評価と探索だけでなく、学習した価値関数からも同じ。
- 既存の「順序マスを減らすほど単調に悪い」（#112/#113）は monotonic=0 の時代の話。`monotonic=32` の今は
  `snake,ordered=8` が 11,357 → 30,775 と baseline 並みに戻る。

未検証で残るのは、経路（全順序）ではなく **辺の集合（部分順序）** で書く形。L 字の 2 本の腕や
「上2行を各行・各列で降順」（`a≥c≥e≥f` / `b≥d≥g≥h` / `a≥b` / `c≥d` / `e≥g` / `f≥h` の 10 辺）は
1 本の鎖では書けない。

## 2026-12-10: 順序を辺の集合で書いても2行形は戻らない（#480）

#477 の `two_row`（8 マスの全順序）が −18〜−25% だった原因を、斜めの 3 辺（`b>=c` / `d>=e` / `f>=g`）と
仮定し、順序を経路ではなく辺の集合で課けるようにした（`Weights.edges` / `edge_penalty`、`evalab` の
`edges=` / `edge=`）。数字は docs/evalab.md の「辺の集合の順序」節。

- 同じ 8 マスで経路版 27,648.3 に対し辺版 27,783.4（seed 4000・5×40）。**差は誤差の中**で、仮説は棄却。
- 辺版は経路版よりは良い（holdout seed 7000・10×40 で 27,336.6 → 29,158.9、+6.7%）が、baseline
  34,116.9 との差は埋まらない。
- 角の L 字 2 本（`l_arms`、重み 15）は 32,702.4 で `snake,ordered=8`（32,797.1）と並ぶ。2×2 の 4 辺
  （`core2x2`）も seed 4000 で 30,949.4 と snake 8 マス（30,774.8）に並ぶ。部分順序を減らしても下限は
  変わらない。
- 2行形の研究方向は閉じる。辺の集合を書けるようにしたこと自体は残す（別の部分順序は 1 行で試せる）。


## 2026-12-10: 8192 以降の隅離れは回避可能だが、隅を強制すると短くなる（#426）

#379 は「V は隅という座標を値付けていない」と結論したが、ユーザーの観察（「最大タイルが終局前に隅を
離れ、それが負けの原因」）の **手のレベル** の裏付けは取っていなかった。ここでは出荷 net で 20 局を
`deep`（2 手読み）で打ち、`max` が一意に隅へあり、手が同じレベルで隅を離れるイベントを全部拾い、
各イベントを **同じ乱数列の複製** から 2 分岐で再生した（`ai/solver/corner_exit.zig`）。

- イベント判定は spawn 無しの slide のみ（spawn は最大タイルを動かさない）。`forced` は
  「4 方向すべてが隅を壊す」— つまり隅に箱詰めされている場合だけ。
- 分岐は「実際の手」と「隅を保つ手のうち 1 手評価が最良のもの」。以後は両方とも同じ `deep` 探索で
  死ぬまで打つ（上限 512 手）。探索は乱数を使わないので、2 分岐は 1 手だけが違う厳密な対になる。

seed 30000–30019、20 局（`min-level=13` = 8192 以上だけを対にする）:

| | 実際の手 | 隅を保つ手 |
| --- | ---: | ---: |
| イベント（8192 以上） | 132（forced 8 / avoidable 124） | — |
| 8192 未満の同型イベント（数えるだけ） | 232 | — |
| `max` が隅へ戻る | 108 / 124（平均 27.8 手） | 119 / 124（平均 0.8 手） |
| functional（128 手生存 + 空き・マージ数が戻る） | 26 | 12 |
| 128 / 256 手生存 | 119 / 117 | 118 / 117 |
| 512 手以内に死ぬ | 11 | 19 |
| 生存差（keep − actual） | −9.20 ± 4.21 手 | |
| 最終スコア差 | −273.5 ± 135.3 | |
| 長く生きた回数 | 4 | 12 |

**読み**: 8192 以上の隅離れは 94%（124/132）が回避可能なのに実際に起きる。しかし **8 割は 28 手
ほどで隅に戻り、死ぬのは 9%** で、離れること自体は負けではない。むしろ隅を強制した分岐は
生存が平均 9 手短く、スコアも低い — 隅を守る手はマージを 1 手遅らせるので、探索は空間とスコアの
ために隅を意図的に払っている。#379 の「V は座標ではなく構造を値付けている」と整合し、終盤の
改善対象は「隅を離れた後の修復」ではなく「なぜ空間が足りなくなるか」側にある。

注意: 隅を保つ分岐の初手は 1 手評価（afterstate の `nn.forward`）で選んでおり、探索に拘束を
かける API が無いための近似。差の一部は選び手の弱さを含む（分岐内の手は両方とも同じ探索）。

再現: `zig build corner-exit -Doptimize=ReleaseFast -- 20 30000 ai/solver/nn_weights.bin 13`
（`METRIC corner_exit_*` 行を stderr に出す）。

## 2026-12-10: 4-ply 終盤に chance 質量カット 0.05 は効かない（#433）

`deep3_mass`（#373）は 3-ply の葉を 30% 削って強さを落とさなかった。同じカットを出荷既定の
`phase_h4` の両行（3-ply の中盤と 4-ply の終盤）に入れた `phase_h4_mass` を eval row 58 として足し、
同じ net・同じ spawn tape で row 8（`phase_h4`）と pairrow した（seed 29000・40 局・rung 無し、
`zig build nn -Doptimize=ReleaseFast -- 0 40 29000 0 1 pairrow 30 ai/solver/nn_weights.bin 1 - 8 58`）。

| 行 | avg score | reach8192 | reach16384 | leaves/move | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 = `phase_h4` | 168,690.8 | 40/40 | 1/40 | 14,246.8 | 12.84 |
| 58 = `phase_h4_mass`（0.05） | 152,474.9 | 36/40 | 0/40 | 9,779.9 | 8.69 |
| 比 | −9.6% | −4 局 | −1 局 | **−31%** | **−32%** |

paired diff（A − B）は平均 −16,215.9 ± 6,970.4（stderr）、better=15 worse=24 で、**A が有意に強い**。
時間は −32% 取れるが、これは `phase_h4` が 1 手 12.8 ms かかる終盤の 4-ply を削っているためで、
削った枝に強さの源がある（`deep3` で中立だった 3-ply 側だけでは説明できない差）。

採用判定の門（paired の 95% 下限が −1% を上回る）を 1 seed で 2σ 超えて外したので、4 シードのゲートは
回さない（`#433` の Do の「劣化しない」が 40 局で既に否定）。行 58 は残す — 別のカット値や 4-ply 行だけに
絞った版を同じ row 機構で試せる。

## 2026-12-14: start-mix レシピに優先度付き replay を足しても効かない（#438）

`riskmix` + `GAME2048_SHALLOW_PERCENT` の mix trainer は `replay_k` も `priority` も読まない（`buildRiskMix`
が返す `Options` に両方が無い）ので、mix レシピでは replay が完全に無効だった。`trainGamePerMove` は
`opts.priority` を受け取れるので、`GAME2048_PRIORITY_REPLAY=1|midgame|midmix` で mix trainer に cross-game の
|TD error| buffer（cap 1024、1 局あたり 32 更新、alpha 0.5、uniform 50%）を配線した。`par` は buffer を
拒否するので、比較は直列で回した。

**pool の注意**: `/tmp` が消えていて学習 pool が無かったので、同日、次の recipe で録り直した（どちらも
shipped net、lr 0、train seed 1）。絶対値は以前の screen と比較できない。

**計装の注意**: この screen の評価 pool は学習 dump（`GAME2048_EVAL_POOL=$DUMP`）で、#408 の評価専用 pool
ではない。効果の方向はどちらの計装でも同じだが、絶対値と効果量は pool で動く（#504 の節を参照）。

- deep: `zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0 1 riskdump 30 /tmp/risk-source.bin 1 - /tmp/game2048-risk-v2.dmp`（3 バケット各 21,845）
- mid: `GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_RECORD=1 GAME2048_SHALLOW_PERCENT=30 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0 1 dump 30 /tmp/risk-source.bin 1 - /tmp/game2048-deep-scratch.dmp`（shallow 4,096 + mid 4,096）

ショート検証（5,000 games、seed 1、riskmix 70 + mid 30、lr 3e-4、直列、40 局 holdout は rung 2048）:

| | moves | wall | 40 局 holdout |
| --- | ---: | ---: | ---: |
| off | 12,148,248 | 65.1 s | 124,080.6（8192 35/40） |
| on | 11,894,910 | 64.8 s | 122,207.0（8192 35/40） |

本検証（5,000 games × seed 2/3/4、3 本の重み平均、320 局 × 2 tape、rung 2048 の tail score）:

| tape | off | on |
| --- | ---: | ---: |
| 29000 | 120,240.9（8192 282/320） | 118,451.0（281/320） |
| 29320 | 119,336.4（282/320） | 121,264.6（286/320） |
| 平均 | **119,788.7**（564/640） | **119,857.8**（567/640） |

差 +69.1（+0.06%）で、tape ごとに符号が逆（−1,789.9 / +1,928.2）。3 seed × 2 tape の分解能は ±0.9k なので
**効果は無い**。学習も moves −1.9%（12,189,235 / 12,116,053 / 12,047,767 → 11,932,945 / 11,887,226 /
11,852,645）、wall +0.3%（193.1 s → 193.6 s）で同じ。`diag` の mean |err| も変わらない（空き 0..3 earlier
0.2835 → 0.2947、空き 4..7 earlier 0.1381 → 0.1447、max tile 2048 0.2119 → 0.2177）。`diag` 付きで
再実行した 5,000 games は weights を bit 単位で再現した（sha256 `9c32a10c…` / `0970da33…`）。

**判定**: 不採用。mix レシピでも replay は効かない（plain opening での #33 / #34 / #56 の全敗と同じ向き）。
knob とテストだけ残す。`midgame` / `midmix` の 2 sampler は plain で差が無いため回していない。

## 2026-12-15: temporal coherence は MLP でも効くが、lr を下げるだけで 6 割方が再現する（#439）

n-tuple 側の `TemporalCoherence`（#288 で「1-ply を 18% 落とし depth 2 の伸びも seed 変動内」で closed）を
128/32 の MLP に掛けた。`GAME2048_TEMPORAL_COHERENCE=1` で、1 手ごとの TD step の各重みを、その重み自身の
更新方向の一貫性 `|E| / A`（`E` = 符号付き累積、`A` = 絶対値累積、減衰なし）で scale する。`A == 0`（まだ
動いていない重み）は 0 倍。統計は cross-game なので `par` は拒否し、比較は直列で回した。

**pool の注意**: #438 と同じ（2026-12-14 に録り直した pool。絶対値は以前の screen と比較できない）。

**計装の注意**: この screen の評価 pool は学習 dump（`GAME2048_EVAL_POOL=$DUMP`）で、#408 の評価専用 pool
ではない。効果の方向はどちらの計装でも同じだが、絶対値と効果量は pool で動く（#504 の節を参照）。

本検証（5,000 games × seed 2/3/4、riskmix 70 + mid 30、lr 3e-4、直列、3 本の重み平均、320 局 × 2 tape、
rung 2048 の tail score）:

| arm | tape 29000 | tape 29320 | 平均 | reach8192 |
| --- | ---: | ---: | ---: | ---: |
| off（lr 3e-4） | 120,240.9 | 119,336.4 | **119,788.7** | 564/640 |
| TC on（lr 3e-4） | 125,903.1 | 125,056.5 | **125,479.8** | 594/640 |
| lr 1e-4（TC なし） | 120,418.7 | 125,805.6 | **123,112.2** | 579/640 |
| lr 3e-5（TC なし） | 124,235.3 | 122,511.2 | **123,373.3** | 560/640 |

- TC は **+5,691.1（+4.75%）**、両 tape とも同じ符号（+5,662.2 / +5,720.1）、reach8192 は +30。3 seed × 2 tape の
  分解能 ±0.9k に対して 6σ 相当で、**効果は本物**
- ただし **lr を下げるだけの対照が 6 割方を再現する**: lr 1e-4 で +3,323.5、lr 3e-5 で +3,584.6。TC はこの
  対照より +2.1〜2.4k 高いが、±0.9k に対して 2.3〜2.6σ で、lr の差を消した上でも TC が勝るとは言い切れない
- 学習コスト: off は 12,189,235 / 12,116,053 / 12,047,767 moves を 57.7 / 57.4 / 56.9 s（計 172.0 s）、TC は
  14,528,748 / 14,374,265 / 14,451,600 moves を 810.9 / 801.9 / 807.0 s（計 2,419.8 s）。**wall は 14.1 倍**、
  moves は +19.3%（方策が強くなってゲームが長くなる）。lr 1e-4 は 63.8 / 63.9 / 63.0 s、lr 3e-5 は
  68.6 / 67.2 / 66.1 s で 1 倍のまま
- 14 倍の正体は実装にある: 1 更新ごとに全 37,057 重みを退避して走査している（`trainCappedTc` の
  `const before = net.*` と `TemporalCoherence.apply` の全走査）。触れた重みだけを見る版にすれば 4〜5 倍程度まで
  下がる見込みだが、測り直していない

**判定**: 効果は本物だが、この形では採用しない。14 倍の wall を払ってまで lr を 3e-4 から下げるだけの対照
（+3.3〜3.6k、wall 1 倍）を上回るとは言い切れないため。knob とテストだけ残し、既定は off のまま。
「TC は MLP の共有重みでは効かない」という #288 由来の予想は**外れた**（効く）。ただし今回の pool は
2026-12-14 に録り直したもので、lr 3e-4 が最適でなくなっている可能性があり、lr の最適値が pool で動くなら
TC の見かけの効果はさらに小さくなる。採用を詰めるなら (1) 走査を触れた重みだけにすること、(2) lr を揃えた
対照と未使用 tape で paired 判定すること、が要る。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue438-off-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue438-off-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
cp ai/solver/nn_weights.bin /tmp/issue438-on-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 GAME2048_PRIORITY_REPLAY=1 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue438-on-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
# seed 3 / 4 も同様、arm ごとに平均して 320 局 × 2 tape で評価する
python3 scripts/nn_avg.py /tmp/issue438-screen-off.bin /tmp/issue438-screen-off-seed2.bin /tmp/issue438-screen-off-seed3.bin /tmp/issue438-screen-off-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29000 0 8 riskmix 30 /tmp/issue438-screen-off.bin 1 - /tmp/game2048-risk-v2.dmp 40 2

cp ai/solver/nn_weights.bin /tmp/issue439-screen-on-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 GAME2048_TEMPORAL_COHERENCE=1 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue439-screen-on-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
# off は同じコマンドから GAME2048_TEMPORAL_COHERENCE を外したもの、lr 対照は 0.0003 を 1e-4 / 3e-5 にする
python3 scripts/nn_avg.py /tmp/issue439-screen-on.bin /tmp/issue439-screen-on-seed2.bin /tmp/issue439-screen-on-seed3.bin /tmp/issue439-screen-on-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29000 0 8 riskmix 30 /tmp/issue439-screen-on.bin 1 - /tmp/game2048-risk-v2.dmp 40 2
```

## 2026-12-15: search2 target は冻结 bootstrap で発散が止まるが、効果は 1-ply の冻结でも同じ（#437）

`GAME2048_TARGET=search2`（2-ply の探索値で bootstrap する target）は #485 で発散し、`GAME2048_TARGET_EVERY=N`
（#489 / #490）も seed 2 で両 lr とも `error: Diverged` だった。3 つの道具を search2 に通した:

- (a) `GAME2048_TARGET_NET=<path>`: warm start の重みを最初から最後まで冻结した bootstrap net（`tnet` や
  `GAME2048_TARGET_EVERY` と違って一度も更新しない）
- (b) `GAME2048_TARGET_CLAMP=<上限>`: TD target の上限（`clamp` variant と同じ `Options.clamp` を env にした）
- (c) `popartIsPlainTd1` の search2 禁止を外して PopArt + search2 を許す

**pool の注意**: #438 / #439 と同じ（2026-12-14 に録り直した pool）。ただし本節の 5,000 games は `par`
で回した（#438 / #439 は直列）。`par` は 8 局の delta を 1 step にまとめるので control の絶対値も
12,189,235 moves（直列）ではなく 7,711,643 moves になる。腕の比較は `par` 同士で揃えている。

**計装の注意**: この screen の評価 pool は学習 dump（`GAME2048_EVAL_POOL=$DUMP`）で、#408 の評価専用 pool
ではない。効果の方向はどちらの計装でも同じだが、絶対値と効果量は pool で動く（#504 の節を参照）。

ショート検証（200 games、lr 3e-4、train seed 1/2/3、`GAME2048_CKPT_EVERY=50` で max|w| を 50/100/150/200 局で
読む。1-ply score は 20 局の別 run）:

| arm | 発散 | moves（seed 1/2/3） | wall | 1-ply score（seed 1/2/3） | max|w| |
| --- | --- | --- | ---: | --- | --- |
| td1（対照） | なし | 334,814 / 342,010 / 307,126 | 0.5-0.6 s | 60,787.0 / 55,541.6 / 70,256.8 | 28.6 |
| search2（ブレーキなし） | **2/3**（112/200、152/200） | 81,623 / — / — | 1.6 s | 7,227.0 / — / — | 29 |
| (a) search2 + 冻结 net | なし | 316,473 / 322,042 / 333,736 | 8.0-8.7 s | 69,499.2 / 61,992.6 / 57,292.4 | 28.6 |
| (b) search2 + clamp 200 | なし | 122,783 / 122,738 / 116,635 | 2.6-2.8 s | 13,216.0 / 17,090.0 / 19,029.6 | 29 |
| (c) search2 + PopArt | なし | 34,835 / 33,403 / 40,474 | 2.7-3.2 s | 1,972.4 / 2,537.2 / 2,877.2 | 2.41 / 2 / 9.83 |

- ブレーキなしの search2 は **3 seed 中 2 seed で 112 / 152 局目に発散**し、生き残った seed 1 も 1-ply が
  7,227（td1 は 60,787）に落ちる。#485 の記録（3e-4 で 112/200）と同じ
- (a) 冻结 net は **3 seed とも発散せず**、1-ply score も td1 と同等（平均 62,261 対 62,195）。moves も
  td1 と同じ（316k-334k 対 307k-342k）
- (b) clamp 200 は発散を止めるが **1-ply が 13k-19k に落ちる**。search2 の target scale には 200 が狭すぎる
- (c) PopArt + search2 は発散しないが **1-ply が 2-3k、max|w| が 2-10** で壊れている（この腕だけ start mix を
  持てない: `popartIsPlainTd1` が `shallow_percent` を拒否するので opening 開始）

本検証: 生き残った (a) を 5,000 games × seed 2/3/4（`par`）、3 本の重み平均、320 局 × 2 tape、rung 2048 で
td1 対照と比べる。**交絡チェックとして 1-ply target + 冻结 net（search2 なし）も同じ recipe で測った**:

| arm | tape 29000 | tape 29320 | 平均 | reach8192 |
| --- | ---: | ---: | ---: | ---: |
| ctl（td1、live bootstrap） | 122,388.9 | 120,240.2 | **121,314.6** | 562/640 |
| (a) search2 + 冻结 net | 125,654.9 | 125,512.7 | **125,583.8** | 580/640 |
| 1-ply + 冻结 net（交絡チェック） | 124,973.6 | 126,954.2 | **125,963.9** | 583/640 |

- (a) は **+4,269.2（+3.52%）**、両 tape とも同じ符号（+3,266.0 / +5,272.5）、reach8192 +18
- だが **1-ply + 冻结 net も同じだけ上がる（+4,649.3、+3.83%）**。つまり効いているのは 2-ply の探索ではなく
  「bootstrap が動かない」こと itself で、search2 はそこに何も足していない
- コスト: (a) は 5,000 games あたり 206.4 / 217.3 / 219.9 s（計 643.6 s）、ctl は 12.3 / 15.2 / 15.3 s
  （計 42.8 s）で **15.0 倍**。1-ply + 冻结 net は 14.9 / 16.6 / 17.2 s（計 48.7 s）で 1.1 倍

**判定**: search2 は target を固定しても届かない。冻结 bootstrap は発散を止めるが、その効果は 1-ply の
冻结でも同じで、2-ply 化は 15 倍の wall を払うだけ。clamp 200 と PopArt は発散を止めても 1-ply 方策を壊す。
3 つの knob は opt-in のまま残し、既定（td1）は不変。「1-ply + 冻结 bootstrap が +4.6k」は本 issue の
範囲外の新しい軸なので follow-up に回す。

## 2026-12-15: 1 手 1 ステップの Adam（lazy / SparseAdam）は SGD に届かない（#430）

#231 のバッチ Adam（`par` の 1 バッチ 1 ステップ）は 100k ゲームで 12,500 ステップしかなく、SGD に −10,036 で
負けた。敗因を「更新回数」と見て、1 手 1 ステップの Adam を実装して確かめた。`GAME2048_PER_MOVE_ADAM=1` で
`trainStep` の plain SGD step を、触れた重みだけの lazy Adam step に置き換える（`m` / `v` は全重み、`last` は
重みごとの最終更新 step。勾配 0 の重みは skip し、次の更新で `beta^gap` をまとめて掛けるので、moments は密な
Adam と一致する）。moments は cross-game なので `par` は拒否し、比較は直列で回した。

20,000 games、64/32、scratch（`base`）、lr 0.003、train seed 1、`-Dnn-simd`、20 局 2-ply holdout（seed 9000）:

| arm | moves | wall | 2-ply avg | reach8192 |
| --- | ---: | ---: | ---: | ---: |
| SGD（対照） | 13,346,693 | 34.7 s | **48,279.2** | 0/20 |
| per-move Adam 1e-5 | 6,848,395 | 167.9 s | 13,452.2 | 0/20 |
| per-move Adam 1e-4 | 4,521,484 | 114.6 s | 17,890.8 | 0/20 |
| per-move Adam 1e-3 | 3,996,505 | 77.5 s | 18,218.6 | 0/20 |

- SGD 対照は 48,279.2 で、記録された 20k の対照（48,279）を再現した
- 3 点とも SGD の 20k 帯（±seed 差）に届かず、1e-3 が 3 点の中で最も良いがそれでも −30,060。発散はしていない
  （`|w| > 1e6` なし）
- 1 手 1 ステップなので更新回数は SGD と同じ（約 1,300 万回）なのに score は SGD の 1/3〜1/4。**#231 の敗因は
  更新回数ではなかった**。残る敗因説明は「パラメータごとの移動量を lr に固定して序盤 V≈5 / 終盤 V≈150 の
  スケール差を捨てる」側
- コスト: 触れた重み（`w1` の 16 行 + 密な block、6,337 重み）だけを見る実装でも 1 手あたり 2.6 µs → 24.5 µs
  （1e-5 の腕）で 9 倍。20k games の wall は 34.7 s → 77.5〜167.9 s

**落とし穴**: moments の state を `readOptsEnv` より前に初期化すると、`GAME2048_PER_MOVE_ADAM_LR` を読む前に
既定の 0.01 で初期化され、lr を変えても全腕が同じ結果になる（3 腕とも 5,211,411 moves / 19,273.8 で一致した
ので気づいた）。state は env を読んだ後に作ること。

**判定**: 不採用。knob とテストだけ残す。100k への延長は「ショートで SGD の 20k 帯を超えた点だけ」なので回さない。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue437-base.bin
cp ai/solver/nn_weights.bin /tmp/issue437-screen-frozen-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 \
  GAME2048_TARGET=search2 GAME2048_TARGET_NET=/tmp/issue437-base.bin \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue437-screen-frozen-seed2.bin 2 par /tmp/game2048-risk-v2.dmp 2 70
# 1-ply + 冻结 net は GAME2048_TARGET=search2 を外すだけ、ctl は GAME2048_TARGET_NET も外す
python3 scripts/nn_avg.py /tmp/issue437-screen-frozen.bin /tmp/issue437-screen-frozen-seed2.bin /tmp/issue437-screen-frozen-seed3.bin /tmp/issue437-screen-frozen-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29000 0 8 riskmix 30 /tmp/issue437-screen-frozen.bin 1 - /tmp/game2048-risk-v2.dmp 40 2

cp ai/solver/nn_weights.bin /tmp/issue430-sgd-seed1.bin   # base は random init なので実ファイルは要らない
zig build nn -Doptimize=ReleaseFast -Dnn-simd -Dh1=64 -Dh2=32 -- 20000 20 9000 0.003 1 base 30 /tmp/issue430-sgd-seed1.bin 1 - - 2 0,2
GAME2048_PER_MOVE_ADAM=1 GAME2048_PER_MOVE_ADAM_LR=1e-3 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -Dh1=64 -Dh2=32 -- 20000 20 9000 0.003 1 base 30 /tmp/issue430-adam1e-3-seed1.bin 1 - - 2 0,2
```

## 2026-12-15: 記録したゲームの最終得点を途中盤面の Monte-Carlo target に混ぜても効かない（#417）

`restart`（`riskmix` の 70%）は途中盤面を「開始盤面」としてしか使っておらず、その盤面の V は「そこから先の
tail 得点」だけを TD で学ぶ。記録済みの盤面は「そのゲームの最終得点」を知っているのに捨てていた（`Dump` は
16 B の盤面のみ）。そこで 1 局の終わりに、その局が記録した各 entry へ最終得点を書き戻す sidecar
（`<pool>.final`、`2048-FNL`、banked と同じ layout）を足し、`GAME2048_MC_MIX=<0..100>` で draw した盤面の V を
`(final - banked) / reward_scale` へ 1 回だけ回帰させる（λ=1 の TD(λ) を 1 step だけ当てるイメージ）。既定 0 は
rng を消費しないので bit-identical。`par` でも動く（sidecar は読み取り専用、判定の draw は game の rng）。

**pool**: 2026-12-14 に録り直した pool を final sidecar 付きで録り直した（deep = `riskdump` 1,000 games、
mid = `dump` 3,250 games + `GAME2048_SHALLOW_RECORD=1`。`.dmp` 自体は sha256 `f0801cb1…` / `33d68dc9…` で
同じ）。deep 65,535 entry すべてに最終得点が入った（平均 94,445）。

3,250 games × seed 2/3/4（riskmix 70 + mid 30、lr 3e-4、`par`）、3 本の重み平均、320 局 × 2 tape、rung 2048
（#408 の評価専用 pool）の tail score:

| arm | moves（seed 2/3/4） | wall | tape 29000 | tape 29320 | 平均 | reach8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| mix 0 | 4,893,475 / 4,907,092 / 4,912,154 | 27.6 s | 125,176.9 | 124,697.0 | **124,936.9** | 587/640 |
| mix 50 | 4,705,625 / 4,783,313 / 4,681,352 | 31.1 s | 118,074.1 | 121,259.0 | **119,666.6** | 568/640 |

- **−5,270.3（−4.2%）**、両 tape とも負（−7,102.8 / −3,438.0）、reach8192 −19。`scripts/stage-eval.sh` の arc も
  fail（`arc_verdict=1`）
- moves −3.7%、wall +13%（1 局あたり 1 回の追加更新）

**判定**: 不採用。「オフライン MC はノイズで、restart の TD で十分」を数値で固定して閉じる。sidecar と knob、
テストは残す（既定 off）。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/risk-source.bin
zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0 1 riskdump 30 /tmp/risk-source.bin 1 - /tmp/game2048-risk-v2.dmp
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_RECORD=1 GAME2048_SHALLOW_PERCENT=30 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0 1 dump 30 /tmp/risk-source.bin 1 - /tmp/game2048-deep-scratch.dmp
GAMES=3250 ARM=all CANDIDATE_ENV=GAME2048_MC_MIX=50 bash .auto/measure.sh
```

## 2026-12-15: #427 / #428 は #426 の実測で前提が崩れたので回さない

#427（角離脱後の修復を multi-step target にする）と #428（potential-based shaping で修復 credit を返す）は、
どちらも「8192 以降で隅を離れ、修復に失敗して負ける」ことを前提にしている。#426 の実測（出荷 net、20 局、
8192 以上の隅離れ 132 イベント = forced 8 / avoidable 124、各イベントを同じ乱数列から 2 分岐で再生）はその
前提を否定している:

| | 実際の手（隅を離れる） | 隅を保つ手 |
| --- | --- | --- |
| `max` が隅へ戻る | 108 / 124（平均 27.8 手） | 119 / 124（平均 0.8 手） |
| functional（128 手生存 + 空き・マージ数が戻る） | 26 | 12 |
| 512 手以内に死ぬ | 11（9%） | 19 |

生存差は keep − actual = **−9.20 ± 4.21 手**、最終スコア差は **−273.5 ± 135.3** で、**隅を保つ方が悪い**。
修復に失敗するイベントは 124 中 11 に過ぎず、修復の成功率も生存もスコアも実際の手が上回る。

したがって「修復の credit を学習する」方向に測る欠陥が無く、修復 pool を作っての長時間学習も、修復を報酬に
埋め込む shaping も回さない（#427 の Do の前提「#426 で recoverable な avoidable corner_exit が確認できた
場合だけ進める」と Not doing の「修復可能なイベントが見つからないまま長時間学習を始めること」、#428 の
Done when の「効果がない場合は…仮説も結果として閉じる」に従う）。固定 snake bonus（#153 / #381 / #391）が
全敗したのと同じ向きで、終盤の弱さは形の報酬ではなく空間の不足側にある（#426 の結論）。再開するのは
「なぜ空間が足りなくなるか」を対象にした仮説として立て直した場合だけ。

## 2026-12-15: 冻结 bootstrap の +4.6k は学習 pool で評価したときの数字で、評価専用 pool では消える（#504）

#437 の交絡チェックで「1-ply target + 冻结 bootstrap（`GAME2048_TARGET_NET`）」が +4,649.3 を出し、#504 として
recipe 候補を測り直した。#437 の screen は `GAME2048_EVAL_POOL=$DUMP`（**学習に使う pool そのもの**）で評価して
いたが、#408 以降のハーネスは評価専用 pool を使う。同じ recipe を評価専用 pool の 3 tape（29000 / 29320 /
29960、各 320 局、rung 2048）で測り直した（5,000 games × seed 2/3/4、`par`、3 本の重み平均）:

| arm | 29000 | 29320 | 29960 | 平均 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ctl（5,000 games） | 123,022.9 | 122,969.6 | 121,633.8 | **122,542.1** | 848/960 |
| 冻结 1-ply（5,000） | 125,123.7 | 121,429.1 | 119,368.7 | **121,973.8** | 856/960 |
| 冻结 1-ply（冻结 net = #437 の control 成果物） | 124,902.5 | 121,083.9 | 124,919.6 | **123,635.3** | 874/960 |
| ctl（3,250 games） | 122,291.2 | 122,257.5 | 123,532.3 | **122,693.7** | 859/960 |
| 冻结 1-ply（3,250） | 120,778.5 | 123,448.2 | 119,773.1 | **121,333.3** | 855/960 |

- 冻结 1-ply は ctl 比 **−568.3（−0.46%）**、tape ごとに符号が逆（+2,100.8 / −1,540.5 / −2,265.1）。冻结 net を
  別の成果物にした腕も +1,093.2 で同じ。3,250 games 版は −1,360.4
- つまり #437 で見えた +4.6k は **学習 pool で評価したときの数字**で、評価専用 pool では消える。warm start の
  重みを冻结する方法は recipe 候補にならない

**判定**: 不採用。#504 を閉じる。TC（#439）の +5,691.1 も同じ計装（学習 pool）での数字なので、採否は #502 で
評価専用 pool の未使用 tape に取り直す。

## 2026-12-15: temporal coherence の走査を触れた重みだけにすると 4.8 倍で済み、効果は評価専用 pool でも残るが lr に劣る（#502）

#439 の TC は 1 更新ごとに全 37,057 重みを退避して走査していて、5,000 games に 810.9 s（ctl 57.7 s の 14.1 倍）
かかっていた。`w1` の 256 行のうち盤面のタイルが触るのは 16 行なので、触れた重み（`w1` の 16 行 + 密な block、
6,337 重み）だけを退避して走査する版に変えた（`fillTouched` を per-move Adam と共有）。全走査版と bit-identical で
あることをテストで固定し、実 run でも moves が全桁一致した（14,528,748 / 14,374,265 / 14,451,600）。

| | 5,000 games の wall（seed 2/3/4） | ctl 比 |
| --- | --- | --- |
| 全走査（#439） | 810.9 / 801.9 / 807.0 s | 14.1 倍 |
| 触れた重みだけ（本節） | 310.0 / 305.5 / 311.6 s | 4.8 倍 |

採否の判定は #408 の評価専用 pool の 3 tape（29000 / 29320 / 29960、各 320 局、rung 2048）で行った
（5,000 games × seed 2/3/4、直列、3 本の重み平均）:

| arm | 29000 | 29320 | 29960 | 平均 | ctl 比 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ctl（lr 3e-4） | 119,621.4 | 117,585.9 | 116,160.2 | **117,789.2** | — | 847/960 |
| TC | 121,213.6 | 120,185.5 | 118,774.8 | **120,058.0** | **+2,268.8** | 847/960 |
| lr 1e-4 | 120,199.1 | 121,363.1 | 120,262.3 | **120,608.2** | +2,819.0 | 862/960 |
| lr 3e-5 | 122,472.9 | 123,493.6 | 125,670.4 | **123,879.0** | **+6,089.8** | 863/960 |

- TC の効果は計装を変えても残る（#439 の学習 pool では +5,691.1 → 評価専用 pool では +2,268.8、3 tape とも同符号）。
  ただし同じ直列 recipe では lr を下げるだけの腕が上（1e-4 で +2,819.0、3e-5 で +6,089.8）で、TC は 4.8 倍の wall を
  払うだけ
- ところが `par`（ハーネスの実行経路。TC は拒否される）では lr を下げると**悪化する**:

| arm（`par`） | 29000 | 29320 | 29960 | 平均 | ctl 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ctl（lr 3e-4、#504 の腕） | 123,022.9 | 122,969.6 | 121,633.8 | **122,542.1** | — |
| lr 1e-4 | 121,821.2 | 121,360.4 | 121,670.6 | **121,617.4** | −924.7 |
| lr 3e-5 | 118,651.2 | 119,673.0 | 123,254.2 | **120,526.1** | −2,016.0 |

  `par` は 8 局の delta を 1 step にまとめる（5,000 games で約 833 step）ので step 数が桁違いに少なく、lr を下げる
  と更新が足りなくなる。lr の最適値は実行経路で動く

**判定**: TC は採用しない（既定 off、knob と触れた重みだけの走査は残す）。「lr を下げると直列では +6,089.8、par では
−2,016.0」は本 issue の範囲外の新しい軸なので follow-up に回す。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue504-base.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 GAME2048_TARGET_NET=/tmp/issue504-base.bin \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue504-frozen1ply-seed2.bin 2 par /tmp/game2048-risk-v2.dmp 2 70
python3 scripts/nn_avg.py /tmp/issue504-frozen1ply.bin /tmp/issue504-frozen1ply-seed2.bin /tmp/issue504-frozen1ply-seed3.bin /tmp/issue504-frozen1ply-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=$(scripts/eval-pool.sh) \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29960 0 8 riskmix 30 /tmp/issue504-frozen1ply.bin 1 - /tmp/game2048-risk-v2.dmp 40 2

cp ai/solver/nn_weights.bin /tmp/issue502-tc-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 GAME2048_TEMPORAL_COHERENCE=1 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 0.0003 1 riskmix 30 /tmp/issue502-tc-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
python3 scripts/nn_avg.py /tmp/issue502-tc.bin /tmp/issue502-tc-seed2.bin /tmp/issue502-tc-seed3.bin /tmp/issue502-tc-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=$(scripts/eval-pool.sh) \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29960 0 8 riskmix 30 /tmp/issue502-tc.bin 1 - /tmp/game2048-risk-v2.dmp 40 2
```

## 2026-12-15: warm-start recipe の lr は実行経路で動く（#508）

#502 の screen で「lr を下げると直列では +6,089.8、par では −2,016.0」と逆符号になったので、warm-start recipe
（riskmix 70 + mid 30、5,000 games × seed 2/3/4、3 本の重み平均、#408 の評価専用 pool の 3 tape = 29000 / 29320 /
29960、各 320 局、rung 2048 の tail score）で grid を埋めた。

直列（`par` 拒否の knob を使う比較と同じ実行）:

| lr | 29000 | 29320 | 29960 | 平均 | 3e-4 比 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3e-4 | 119,621.4 | 117,585.9 | 116,160.2 | **117,789.2** | — | 847/960 |
| 1e-4 | 120,199.1 | 121,363.1 | 120,262.3 | 120,608.2 | +2,819.0 | 862/960 |
| 3e-5 | 122,472.9 | 123,493.6 | 125,670.4 | **123,879.0** | **+6,089.8** | 863/960 |
| 1e-5 | 125,302.7 | 122,833.5 | 123,176.2 | 123,770.8 | +5,981.6 | 868/960 |

`par`（ハーネス `.auto/measure.sh` の実行。`batch_scale` は arg 12）:

| lr / scale | 29000 | 29320 | 29960 | 平均 | 既定比 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3e-4 / 2（既定） | 123,022.9 | 122,969.6 | 121,633.8 | **122,542.1** | — | 848/960 |
| 1e-4 / 2 | 121,821.2 | 121,360.4 | 121,670.6 | 121,617.4 | −924.7 | 861/960 |
| 3e-5 / 2 | 118,651.2 | 119,673.0 | 123,254.2 | 120,526.1 | −2,016.0 | 836/960 |
| 1e-5 / 2 | 122,734.8 | 121,396.8 | 121,595.5 | 121,909.0 | −633.1 | 851/960 |
| 1e-3 / 2 | 124,615.5 | 126,413.7 | 120,439.6 | 123,822.9 | +1,280.8 | 873/960 |
| 3e-4 / 3 | 124,159.8 | 123,364.1 | 122,439.7 | 123,321.2 | +779.1 | 868/960 |
| 3e-4 / 4 | 124,402.4 | 124,070.1 | 124,738.8 | **124,403.8** | **+1,861.7** | 881/960 |
| 3e-5 / 3 | 121,262.0 | 123,496.3 | 122,847.0 | 122,535.1 | −7.0 | 863/960 |

- **直列は lr 3e-4 が明確に不利**で、3e-5 と 1e-5 がどちらも +6k 前後（3 tape とも正）の高原。直列の control は
  3e-5 を使うべき
- **`par` は既定（3e-4 / scale 2）がほぼ最適**: lr を下げると −0.6k〜−2.0k、上げた側（scale 3 / 4、lr 1e-3）は
  +0.8k〜+1.9k だが、3 tape × 320 局の分解能（±0.8k 程度）に対して 1〜2σ で、決め手にならない
- 念のため一番伸びた `3e-4 / scale 4` を採用ゲート（`scripts/stage-eval.sh`、既定の 2048:40 / 4096:160 /
  8192:160、pool は評価専用、seed 29960、8 ranges）にかけた:

  | stage | cand | ctrl | diff | p | score-to-target（better / worse） |
  | --- | ---: | ---: | ---: | ---: | --- |
  | 2048->4096 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | +17.5（22 / 13、p 0.1755）flat |
  | 4096->8192 | 0.8875 | 0.8812 | +0.0063 | 1.0000 | +2.2（71 / 71、p 1.0000）pass |
  | 8192->16384 | 0.0063 | 0.0000 | +0.0063 | 1.0000 | −111.0（80 / 80、p 1.0000）pass |

  どの stage も差が有意ではなく、採用条件（paired の 95% 下限が正）を満たさない

**判定**: 既定（lr 3e-4 / `batch_scale` 2）は変えない。**lr の最適値は実行経路で動き、既定 3e-4 は `par` 経路の値である**
ことを数値で固定する。`par` は 8 局の delta を 1 step にまとめる（5,000 games で約 833 step、直列は 5,000 step）ので、
同じ lr でも実効的な更新量と回数が違う。直列の screen（priority replay / TC / per-move Adam の control）では
lr 3e-5 を使うこと。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue508-ser1e-5-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 1e-5 1 riskmix 30 /tmp/issue508-ser1e-5-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
python3 scripts/nn_avg.py /tmp/issue508-ser1e-5.bin /tmp/issue508-ser1e-5-seed2.bin /tmp/issue508-ser1e-5-seed3.bin /tmp/issue508-ser1e-5-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=$(scripts/eval-pool.sh) \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29960 0 8 riskmix 30 /tmp/issue508-ser1e-5.bin 1 - /tmp/game2048-risk-v2.dmp 40 2
```

## 2026-12-15: 直列の knob の verdict は lr 3e-5 の control でも変わらない（#509）

#508 で直列 recipe の control は lr 3e-5 が最適（3e-4 より +6,089.8）と分かったので、lr 3e-4 の control で
不採用にした 2 つの knob を lr 3e-5 の control と並べ直した（5,000 games × seed 2/3/4、直列、3 本の重み平均、
#408 の評価専用 pool の 3 tape = 29000 / 29320 / 29960、各 320 局、rung 2048）:

| arm | 29000 | 29320 | 29960 | 平均 | control 比 | reach8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control（lr 3e-5） | 122,472.9 | 123,493.6 | 125,670.4 | **123,879.0** | — | 863/960 |
| priority replay（lr 3e-5） | 124,595.1 | 123,621.0 | 120,990.1 | 123,068.7 | −810.2 | 878/960 |
| temporal coherence（lr 3e-5） | 119,735.7 | 120,126.4 | 121,053.0 | 120,305.0 | **−3,573.9** | 850/960 |

- priority replay は control と同等（−810.2、tape ごとに符号が逆: +2,122.2 / +127.4 / −4,680.3）。#438 の
  「効かない」はベースラインの lr に依らない
- TC は **−3,573.9、3 tape とも負**（−2,737.2 / −3,367.2 / −4,617.4）。lr 3e-4 の control では +2,268.8 だった
  ので、TC の効果は「lr を下げたこと」そのものの代理でしかなく、実際に lr を下げた control には劣る。#439 /
  #502 の不採用はベースラインの lr に依らないどころか、lr を揃えると負けが明確になる

**判定**: 2 つの knob とも不採用のまま。直列の screen は lr 3e-5 の control を使う（#508）。

再現:

```sh
cp ai/solver/nn_weights.bin /tmp/issue509-tc325-seed2.bin
GAME2048_SHALLOW_DUMP=/tmp/game2048-shallow-both-v1.dmp GAME2048_SHALLOW_PERCENT=30 GAME2048_TEMPORAL_COHERENCE=1 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 5000 0 9000 3e-5 1 riskmix 30 /tmp/issue509-tc325-seed2.bin 2 - /tmp/game2048-risk-v2.dmp 2 70
python3 scripts/nn_avg.py /tmp/issue509-tc325.bin /tmp/issue509-tc325-seed2.bin /tmp/issue509-tc325-seed3.bin /tmp/issue509-tc325-seed4.bin
GAME2048_EVAL_RUNG=2048 GAME2048_EVAL_POOL=$(scripts/eval-pool.sh) \
  zig build nn -Doptimize=ReleaseFast -- 0 40 29960 0 8 riskmix 30 /tmp/issue509-tc325.bin 1 - /tmp/game2048-risk-v2.dmp 40 2
```

## 2026-12-16: V の規約（自分の手の報酬を二重に数えない）と、計器の分解能（#499）

TD の目標は `p.reward + V(next.after)` なので、**`V(afterstate)` は「その afterstate を作った手の報酬」を
すでに含んでいる**（`V(a_t) = r_t + r_{t+1} + ...`）。ところが方策（`pickMoveValue`）も探索の各層
（`valueResultChildren` / `rootMoveScore`）も `reward + V(after)` で順位を付けるので、**直前のマージ報酬が
2 回数えられていた**（葉の 1 手前では `2r + future`）。

`Options.value_exclusive`（既定 off、`GAME2048_VALUE_EXCLUSIVE=1`）は V を「その手の**後**に得られる
スコア」として学習する: 目標は `next.reward + V(next.after)`、終端は `0`。探索のコードは 1 行も変えない
（`reward + V(after)` がそのまま正しい期待スコアになる）。既定 off は 30 局の重み sha が
`448b0580...` で bit-identical。`Options.future_weight`（`GAME2048_FUTURE_WEIGHT`、`value_exclusive` を
暗黙に on）は未来の重みを w 倍にして、山の形を測るためのノブ。

**計器の分解能が結論を変えた。** 12 seed soup × 4 tape（`EVAL_SEEDS='29000 29320 29640 29960'`、
rung 2048 開始、`tail_score_320`）は artifact ノイズ ±0.8k、tape ノイズ ±0.5k で、
3 seed soup × 2 tape（±1.5k / ±0.7k）より情報量/分で 1.5 倍良い。

| 読み | 差 |
| --- | ---: |
| 3 seed × 2 tape、6 artifact（inclusive vs exclusive） | +887 ± 637（1.4σ） |
| 12 seed × 4 tape、2 soup（同上） | **+3,281 ± 700 / +2,196 ± 904** |
| 規約単独（7,000 局同士、未使用 seed） | +818 |
| 合計（元レシピ vs 排他 + 7,000 局、未使用 seed 2 組） | **+3,426 / +3,483** |

future weight の山（12 seed × 4 tape）: 0.8 → −3,590、**1.0 → 0（山頂）**、1.5 → −16（reach −21）。
予算の山（排他規約の下）: 5,000 127.5k / 7,000 128.7k / 8,500 129.9k / 10,000 127.1k（標準 seed 集合）だが、
8,500 は未使用 seed で −1,705 と再現しなかったので **7,000 局が採用**。

落ちたもの（すべて 12 seed × 4 tape か、その前段の計器）: 終盤だけ 2-ply 自己対戦（p2:3、1 seed 判定で
−5,049）、soup からの 2 周目（−1,846）、凍結 bootstrap target（`GAME2048_TARGET_EVERY=50`、−27,843）、
∫lr 固定でのデータとステップ幅の入れ替え（10,000@1.5e-4 −949 / 2,500@6e-4 −989）、batch 4（−806）、
lr floor 0.2（−390）、lr hold 0.8（+297、reach −6）、死にリワインド（−3,148）、
取らなかった手の afterstate 学習（ゲームが 1,470 → 205 手/局に崩壊）、future weight 0.8 / 1.5。

**教訓**: 1〜2k の効果を 3 seed soup 1 本で判定すると、±1.5k の artifact ノイズが判定を決めてしまう
（このセッションで keep になった 1 件と、tie 扱いだった複数件がこれに当たる）。同じ計器でも
artifact を増やす（soup を大きくする）か tape を増やすと、効果は見えるようになる。

**フルゲームでの確認**（320 局、tape 29000、`EVAL_RUNG=0`）: 3 つの 12 seed soup を測った
（キャッシュ entry のラベルを 1 度取り違えたので、下表は sha で確定したもの）:

| レシピ | 12 seed soup sha | full-game 平均 |
| --- | --- | ---: |
| 元のレシピ（inclusive、5,000 局） | `91cff238…` | 149,287.9 |
| exclusive、5,000 局 | `bc5dadef…` | **153,485.6** |
| exclusive、7,000 局 | `b80add8d…` | 153,038.6 |
| 同梱 net | `fc7655f5…` | 150,274.1 |

**規約の利得はフルゲームでも出る: +4,198**（同じ 5,000 局どうし、1 tape、4 tape 平均では +1,761）。
tail の +3,483 と整合。予算 5,000→7,000 はフルゲーム 6 tape で **+718 ± 670**（tail は +848 ± 650）で、
両計器で正だが有意ではない（計器の分解能の内側）。

**合計のフルゲーム検証（未使用 seed 2 組、2 tape）**: seed 53..64 で 148,825.4 → 153,640.2（+4,815）、
seed 77..88 で 148,819.5 → 153,539.6（+4,720）。選択 seed 29..40 の +2,993（4 tape）と合わせ、
**採用レシピの利得は seed 集合を変えても +3k〜+4.8k** で再現する。

## 2026-12-18: 同梱 net を差し替え — 排他的な価値規約 + 7,000 局（#499）

同梱の `ai/solver/nn_weights.bin` を、**排他的な価値規約**（`GAME2048_VALUE_EXCLUSIVE=1`）で 7,000 局
微調整した 12 seed soup（seed 29〜40、batch 6、lr 3e-4→10%、riskmix 70 deep / 30 mid、`par` +
batch_scale 2）に差し替えた。sha256 `b80add8db...`、`ai/solver/nn_weights.f32.bin` も再生成
（`zig build nn-f32`、round trip 0 不一致、62465 盤面で f32 と f64 の手の食い違い 0）。

**何が変わったか**: TD の目標は `p.reward + V(next.after)` なので `V(afterstate)` はその盤面を作った手の
報酬をすでに含む。ところが方策と探索は `reward + V(after)` で順位を付けるので、直前のマージ報酬を
2 回数えていた。排他規約は目標を `next.reward + V(next.after)`、終端を 0 にして、V を「その手の後に
得られるスコア」にする。探索のコードは 1 行も変えずに `reward + V(after)` が正しい期待スコアになる。
規約の山（future weight w_r: 0.8 → −3,590 / 1.0 → 0 / 1.5 → −16・reach −21）も 12 seed で確認。

**フルゲームでの比較**（320 局 × tape、2-ply、`EVAL_RUNG=0`）:

| net | 29000 | 29320 | 29640 | 29960 | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧同梱 net（70/30 mix、`fc7655f5…`） | 150,274.1 | 150,319.2 | 148,379.2 | 149,230.3 | 149,550.7 |
| 新同梱 soup（排他規約、7,000 局、`b80add8d…`） | 153,038.6 | 153,580.1 | 152,369.0 | 150,703.0 | **152,422.7** |

**+2,872（4 tape、すべての tape で正）**。元のレシピ（inclusive、5,000 局）の soup に対しては
同一 seed で +2,993（4 tape）、未使用 seed 53〜64 で +4,815、77〜88 で +4,720 と再現した。
tail 計器（rung 2048 開始）でも +3,483 と整合。予算は 5,000 → 7,000 が両計器で +700〜1,250、
8,500 は未使用 seed で −1,705、10,000 は −2,756 で 7,000 が山。

**golden の再記録**: `solver.zig` の nn / nn2 の golden（seed 20240601）を新 net で取り直した
（nn: 158,840 / 8192 / 6,633 手 / checksum 7782616980775768952、nn2: 165,492 / 8192 / 6,798 手 /
checksum 8161605060409306280）。決定性のピンであり強さのピンではない。`zig build test
-Dslow-tests=false`、`zig build test-slow`、`scripts/gate.sh fast`、`scripts/gate.sh test-node`、
`zig build wasm -Doptimize=ReleaseFast` はすべて緑。

**残した注意**: `src/web/ranking.json` と README の表は旧 net の数字のまま（nn3 の 3-ply 行は
再取得に 1 時間以上かかる）。再取得は `zig build ranking -Doptimize=ReleaseFast -- 1 40 1000
nn,nn2,nn3,expectimax_tt,expectimax,mcts,nnbeam,ga,beam,nnmcts,greedy,random`。

### このセッションで測って落ちたもの（フルゲーム計器、12 seed × 4 tape、±0.7〜0.9k）

batch 4（−806）、lr floor 0.2（−390）、lr hold 0.8（+297・reach −6）、deep tier を 4096 以上に
絞る（選択 seed +543 → 未使用 seed −2,723）、重みの EMA（−1,256）、ステップの momentum（−2,582）、
future weight 0.8 / 1.5（−3,590 / −16・reach −21）、24 seed soup（−1,067）、mid share 35% / 25%
（−670 / −1,684）、opening 10%（−4,557）、1 手ごとの定数報酬 `-Dstep=0.002`（−1,369）、
reservoir pool（−523）、2 周目（−1,846）、凍結 bootstrap target（−27,843）、∫lr 固定での
データとステップの入れ替え（10,000@1.5e-4 −949 / 2,500@6e-4 −989）、死にリワインド（−3,148）、
終盤だけ 2-ply 自己対戦（−5,049）、取らなかった手の afterstate 学習（ゲーム崩壊）、
探索側だけの二重計上除去（`pairleaf`、−1,588 ± 2,290）。

## 2026-12-18: 終盤スタート盤面の形サーベイ（`zig build endgame`、#501）

ユーザーの観察「終盤は盤面の効率が悪い（使える場所が少ない）」を、途中スタート検証の側から測る
道具を足した: `ai/solver/endgame.zig`（`zig build endgame -- <pool> <tier> <samples> <seed> <weights>`）。
プール（`/tmp/game2048-risk-v2.dmp`、2048 / 4096 / 8192+ の各 21,845 盤面、空き 1〜6）から tier ごとに
N 盤面を等間隔で抜き、**その盤面を開始点として**同梱 net の 2-ply で打ち切る。各盤面について
形の特徴と結果（score = その盤面からの tail、moves、final_max、net の V）を CSV に出す。
400 盤面 × 3 tier を計測（各 0.58 s/局、8 スレッド）。

形の特徴: `corner`（最大タイルが角）、`chain`（最大タイルが同値か半分の隣接）、`merges`（隣接同値ペア数）、
`legal`（滑る方向数）、`snake_breaks`（蛇行順の上り段数）、`sorted_pairs`（行・列の昇り隣接）、
`sum_level`（レベルの総和 = 盤面の質量）、`roughness`（隣接 24 ペアの |レベル差| の和）、
`second_level`（2 番目のタイルのレベル）。

### 結果（tier 4096、n=400、実測 tail 平均 89,752・sd 35,010）

| 特徴 | ρ(score, 特徴) 全体 | 空き帯の内側で ρ | 空きと sum_level を除いた偏 ρ |
| --- | ---: | ---: | ---: |
| `corner` | +0.21 | **+0.29** | **+0.28** |
| `roughness` | −0.27 | −0.29 | **−0.28** |
| `second_level` | **−0.47** | −0.32 | −0.19 |
| `sum_level` | **−0.39** | −0.29 | — |
| `chain` | −0.23 | −0.21 | −0.10 |
| `merges` / `legal` | 0.0 | 0.0 | 0.0 |
| `snake_breaks` | 0.0 | +0.05 | +0.09 |
| `empties` | +0.21 | — | — |

- **角の最大タイル**: 空き 3 の盤面で corner 平均 94,495 vs 非 corner 76,877。4096 tier では
  corner を失った盤面がまだ 17%（空き 3）あり、そこで 17k 落ちる。tier 2048 では 8% で、
  差も小さい（空き 4 で 125.5k vs 120.7k）。
- **滑らかさ（roughness）**: 空き 4〜6 の四分位で 99.3k / 92.8k / 100.3k / 78.5k と、
  最も粗い四分位が 2 万点低い。
- **質量（sum_level / second_level）**: 同じ最大タイル・同じ空きでも、他の大きいタイルを
  抱えた「詰まった」盤面は残りスコアが少ない。最大タイルに半分のタイルを隣接させる（`chain`）のも
  質量の従属変数で、単独の効果は小さい。
- **蛇行順・マージ可能数・合法手数は無情報**（|ρ| ≤ 0.1）。#386–#389 の「形は空きの従属変数」の
  結論は、スタート盤面を固定したこの設計でも同じだった。ただし **corner と roughness は空き・質量を
  除いても残る**（偏 ρ ±0.28）。tier 2048・8192 でも roughness は −0.17 / −0.33。

### net の V との比較

| tier | 実測 tail 平均 | net の V 平均 | ρ(V, score) |
| --- | ---: | ---: | ---: |
| 2048 | 123,304 | 42.1（=42,100 点） | +0.28 |
| 4096 | 89,752 | 26.6（=26,600 点） | +0.45 |
| 8192+ | 43,780 | 20.4（=20,400 点） | +0.54 |

V は形を**正しい向き**に価値付けるが（ρ(V, corner)=+0.33、ρ(V, roughness)=−0.44、
ρ(V, second_level)=−0.74 と、実測の ρ より急峻）、絶対値は実測の **1/2.1〜1/3.4** と過小。
#356/#379 の「V は残りスコアを 2 倍過小評価」が、盤面を固定した設計でも再現した。
（プール盤面から 50 手以内に死ぬのは 0.5〜1.2%、16384 に届くのは 3/400（2048・4096）、0/400（8192+）。）

### 終盤の「戦略」ルールは 2-ply に勝てない（`--strategy`、同じ 400 盤面）

`endgame` に first-move 固定ルールを足した: 開始盤面の **最初の 1 手だけ** を
`corner`（afterstate の最大タイルが角 → 粗さが小さい → 2 番目タイルが小さい、の辞書順）、
`smooth`（粗さ最小 → 角 → 2 番目）、`young`（2 番目のタイル最小 → 粗さ → 角）で選び、
あとは同梱 net の 2-ply で打ち切る（同じ seed）。baseline と比べると、ルールが 2-ply と違う手を
選ぶのは 400 盤面中 32〜35（8%）だけ（92% は同じ手を選ぶ）。paired の差:

| ルール | 平均差 | 標準誤差 | 勝 / 敗 | 違う手の盤面 |
| --- | ---: | ---: | ---: | ---: |
| `corner` | −1,138 | 917 | 16 / 19 | 35 |
| `smooth` | −982 | 883 | 15 / 17 | 32 |
| `young` | −940 | 884 | 16 / 17 | 33 |

いずれも −0.9k〜−1.1k（1σ 強）で、**2-ply の選択を置き換える価値はない**。2-ply は形の辞書順
ルールが選ぶ手を 92% では同じに選び、残り 8% ではわずかに良い。つまり「良い形」の情報は既に
探索が使っている（V が同じ向きに価値付けているため）。

### 葉の V スケール（V の 2〜3 倍過小の補正）は逆効果

サーベイで V が残りスコアを実測の 1/2.1〜1/3.4 しか予測しないことが分かったので、探索の葉の
V を s 倍する (`Options.leaf_scale` = `GAME2048_LEAF_SCALE`) を足して試した
（`reward + s * V(after)` の即時報酬と未来の重みを戻す意図）。tier 4096・400 盤面の paired 差:

| s | 平均差 | se | 勝 / 敗 | 平均 tail |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | −2,844 | 1,896 | 174 / 211 | 86,908 |
| 2 | −5,853 | 2,045 | 167 / 219 | 83,899 |
| 3 | −6,758 | 2,097 | 166 / 223 | 82,993 |

（基準 s=1 は 89,752。）**V を大きくすると悪化する**。V の絶対的な過小は探索の順位付けには
スケール不変に効いているだけで、`reward + V` の即時報酬の重みはすでに適正（むしろ s>1 は
未来を過大評価する方向）。`leaf_scale` は既定 1 の opt-in として残す。

### 終盤スタート盤面での深さの headroom: 2-ply → 3-ply で +16.1k、phase_h4 で +18.7k

`endgame` に検索モード引数を足し（`deep` / `deep3` / `phase_h4` ...）、同じ tier 4096 の
100 盤面（seed 1、paired）で深さを比べた:

| mode | 平均 tail | moves | final_max | 16384 |
| --- | ---: | ---: | ---: | ---: |
| `deep`（2-ply） | 86,556 | 3,440 | 7,537 | 0/100 |
| `deep3`（3-ply） | 102,683（**+16,128 ± 3,990**、66W/32L） | 4,038 | 8,274 | 4/100 |
| `phase_h4`（3-ply、空き ≤2 で 4-ply） | 105,286（**+18,730 ± 4,743**、60W/39L） | 4,134 | 8,479 | 6/100 |

空き帯ごとの `deep` → `phase_h4`: 空き 2 で 48,459 → 99,629（+51k）、空き 3 で 84,767 → 101,794、
空き 6 でも 95,489 → 126,067。**終盤は深さの headroom が大きい**（full game の 2-ply→3-ply の
gain と同方向だが、4096 スタートでは相対的に大きい）。一方、値関数の形の情報は既に 2-ply が
使い切っている（前節の戦略ルールが勝てないこと）ので、終盤の改善は「深さ」か「評価関数そのもの」。

### 「角の 4 マスに高いタイルを集める」形・戦略は効かない

ユーザーの提案「角の 4 マス（2×2 ブロック）に大きいタイルを集める打ち方」を、サーベイの盤面と
first-move ルールで測った。

- **静的な形**: 4 つの角 2×2 ブロックのうち最大のレベル和 (`corner4`) と、その総質量に対する
  比率 (`corner4share`) を計算。空きと sum_level を除いた偏相関は `corner4` −0.05/−0.08/−0.08、
  `corner4share` −0.04/−0.04/−0.04（tier 4096/2048/8192+）。角 2×2 内の粗さの偏相関も
  −0.15 / −0.03 / −0.07 と弱く、方向も揃わない。スコア上位の盤面（角ブロック 30〜38）も
  下位の盤面（31〜39）も角ブロックは同程度に大きい（角に集めるのは普通の形）。
- **戦略**: `endgame --strategy corner4`（afterstate の角 2×2 レベル和が最大 → 粗さが小さい順）と
  `corner4share`（角ブロックの質量比が最大）を tier 4096・400 盤面で baseline（2-ply）と paired:

| ルール | 平均差 | se | 勝/敗 | 2-ply と違う手の盤面 |
| --- | ---: | ---: | ---: | ---: |
| `corner4` | −1,060 | 844 | 13/15 | 28/400 |
| `corner4share` | −740 | 782 | 14/15 | 29/400 |

2-ply は 93% で同じ手を選び、差の出た 7% でもわずかに上。**角 2×2 への集中は 2-ply が既に
選んでいる**。有意な形の特徴は依然として「最大タイルが角（1 セル）」「全体の滑らかさ」
「質量の少なさ」で、角 2×2 の質量そのものではない。

## 2026-12-20: フルゲーム計器の総当たり — 採用レシピ（排他規約 + 7,000 局 × 12 seed soup）は全軸の山（#499）

出荷後（2026-12-18）に full-game 計器（12 seed soup、`EVAL_RUNG=0`、2 tape 29000/29320、320 局/tape、
control 153,309.4）で残っていたノブを総当たりした。**採用レシピが変わっていない**ことと、両側を
挟んで閉じた軸の一覧が結論。

| 軸 | 変更 | 結果（control 153,309.4） |
| --- | --- | ---: |
| deep 段の重み | 2048 寄り `2,1,1`（`GAME2048_RISK_WEIGHTS`、attempt `ae99fc6`） | −1,966（reach8192 −13、gate 失敗） |
| deep 段 | 4096+ のみに絞る（既報 #537、未使用 seed） | −2,723 |
| mid 半分 | deeper のみ `0,1`（選択 seed +503）→ fresh seed 53..64 | **−3,856** / −2,161（shallow のみ） |
| mid バンド | 6..8 空きで再録（`GAME2048_MID_EMPTIES=6`） | −1,613（reach −12） |
| mid バンド | max tile 4096 に拡大（`GAME2048_MID_TILE=4096`） | −3,303（reach −12） |
| lr スケジュール | 床 0 / 5% / 20%（`GAME2048_LR_END=0` / `=0.05` / `=0.2`） | −2,068（reach −12）/ −1,122 / −1,554 |
| 層別 lr | 第 1 層のみ ×2 / ×0.5（`GAME2048_W1_LR_MULT`、attempt `0611931`） | −631 / **−2,244** |
| batch | `par` batch 4 / 8（`CANDIDATE_BATCH`、scale 2） | −347（reach −12）/ −978 |
| batch 汎化 | `par` の merged scale 4（`CANDIDATE_SCALE=4`） | −1,135（reach −14） |
| 学習経路 | serial 最適 lr 3e-5（`measure.sh` の `*_PAR=0`、2 tape・fresh seed で再確認） | 選択 +19 → **−1,947**（fresh） |
| 空き重み | `GAME2048_TAIL_ALPHA=1`（+133）→ fresh 検証 | **−2,125** |
| 空き重み | 等ステップ質量 α=2 + lr 1.16e-4 | −1,105 |
| tile 重み | 等ステップ質量 `GAME2048_TILE_ALPHA=0.5` + lr 1.955e-4（+666）→ fresh 検証 | **−1,907**（commit `f459fa1`、既定 0） |
| 損失形状 | Huber δ=1（`GAME2048_HUBER_DELTA`、attempt `b81d6ec`） | **42,345**（reach4096 421/640 崩壊） |
| target | 修正版・排他の期待 spawn（env 未配線バグ + 報酬二重計上を修正、attempt `ba0238a`） | −2,809（5.4 倍コスト） |
| target | MC mix 50%（`GAME2048_MC_MIX`、attempt `f32556d`） | 18,708（崩壊、#417 も close） |
| target | off-policy afterstate 更新・等ステップ質量（`GAME2048_OFFPOLICY=0.5` + lr 1.2e-4） | 52,662（崩壊） |
| soup 設計 | 16 seed × 5,250 局（総 84,000 局固定） | −2,315 |
| soup 設計 | 同梱 soup からの低 lr ポリッシュ（12 seed × 1,000 局 @ 3e-5） | −919（reach −14） |
| pool 方策 | deep pool を同梱 soup（`b80add8d`）から再録（sha `73354ea5…`） | −68、fresh −52（tie、分布は動くが性能は不変） |

- **関数アンサンブル vs 重み soup（診断）**: 同梱 soup の 12 メンバーの f32 値平均を eval 専用の
  `GAME2048_ENSEMBLE` で tape 29000・320 局で測ると **153,583.9 ± 1,602.6**（重み soup 153,038.6、
  reach4096 は 315/320 vs 320/320）。差 +545 はノイズ内で、**weight soup はメンバー・アンサンブルを
  ほぼ回収済み**。蒸留で取り出せる余地は ≤1k 程度と分かり、アンサンブル蒸留路線は閉じた。
- **fresh seed での検証を必須にした**: 選択 seed 29..40 の ±500 級の正読みは 6 連続で fresh seed
  53..64 で負に反転した（+133→−2,125、+503→−3,856、+19→−1,947、+666→−1,907 など）。
  2-tape の stderr ±1.3k では +700 は判定不能。
- **レプリケーション**: 採用レシピ（排他 + 7,000 局）のオリジナル（inclusive 5,000 局）に対する
  利得は、未使用 seed 3 組で +4,815（53..64）/ +4,720（77..88）/ **+4,085（89..100、未使用 tape
  29640/29960）** と一貫。出荷 soup の control 出力は同梱 net `b80add8d…` とバイト一致。
- **pool の運用**: macOS の `/tmp` 掃除で `/tmp/game2048-risk-v2.dmp` が消えた。control cache の
  `material` の `dump_sha256` を手掛かりに、pre-ship net `fc7655f5` からの
  `riskdump 1,000 局 / lr 0 / seed 1` で**完全一致（f0801cb1…）で復元可能**と確認。
  両 pool のバックアップは `.auto/pools/`（gitignored）に置いた。
- **残した opt-in ノブ**（既定で bit-identical）: `GAME2048_TAIL_ALPHA`（commit `4ff9d25`）、
  `GAME2048_TILE_ALPHA` / `tileLevel`（commit `f459fa1`）。harness 側は `measure.sh` に
  `CONTROL_SCALE` / `CANDIDATE_SCALE` / `CONTROL_PAR` / `CANDIDATE_PAR`（既定は `par` / 2、既存
  control cache の argv 不変）。serial の argv は `- <dump> <restart>`（arg 12 は restart であって
  batch_scale ではない）。

## 2026-12-20: 探索側 — 2-ply のまま終盤だけ深く読む `phase_e3` / `phase_e4`（+3.9% / +12%、#501）

既存の phase 行はどれも「2-ply の後に 3-ply を中盤（空き 5〜10 以下）から」で、
**2-ply を維持したまま最後の空き ≤2 だけ 3-ply / 4-ply に上げる**行が無かった。深盤面サーベイ
（#501: 空き 2 で 2-ply 48.5k → h4 99.6k）に基づき `Mode.phase_e3` / `phase_e4` を追加
（空き ≥3: 2-ply full width、空き ≤2: 3-ply / 4-ply、cutoff 1e-2、node TT は深さ≥3 で既定 on）。
eval 行 59/60、`measure.sh` に `CANDIDATE_EVAL_ROW` / `CANDIDATE_EVAL_ENV` を追加（commit `cb4f805`）。

全ゲーム・同梱 net・同 seed の評価（40 局プローブは seed 29000..29039、本計測は 320 局または
160 局）：

| mode | 40 局プローブ | 本計測（seeds 29..40） | fresh seed 53..64 | 葉/手 | 時間/手 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deep`（2-ply、現行） | 149,491.0 | 150,973.6（160 局） | 150,826.7（160 局） | 823 | 1x |
| `phase_e3`（≤2 空きで 3-ply） | 158,699.0 | **159,117.4**（640 局、+5,808） | **159,649.9**（+6,009） | 1,951（2.4x） | 2.6x |
| `phase_e4`（≤2 空きで 4-ply） | 173,518.8 | **169,233.0**（160 局、+18,259） | **168,293.1**（+17,466） | 9,819（11.9x） | ~15x |

- **`phase_e3` は 2 つの seed 集合で +5.8k / +6.0k（+3.9%）**、`phase_e4` は **+18.3k / +17.5k（+12%）**。
  同じ trained net・同じゲームなので探索だけの差（学習は不変）。
- 費用対効果の階段: `deep` → `e3`（+3.9%、2.6 倍）→ `e4`（+12%、15 倍）。既存の `nn3`（deep3、
  葉 ~22 倍・+13% 前後）や `nn3e`（phase_h4、3-ply 全面 + 4-ply 終盤）と比べ、`phase_e4` は
  同等以上の点を安く取る候補。製品の既定ポリシー（`nn2` = deep 等）は変更せず、eval 行として opt-in。
- 同様に `GAME2048_LEAF_SCALE` を eval 行へ配線して s=0.8 を screen したが、選択 seed +1,671 →
  fresh seed −2,148 で不採用（s=1 が山）。

## 2026-12-21: 探索側の終盤限定深さを詰めて wasm に `nn2e3` / `nn2e4` を追加（#501）

2026-12-20 の `phase_e3` / `phase_e4`（2-ply のまま空き ≤2 だけ 3-ply / 4-ply）を閾値・
コストまで詰め、同梱 wasm に新しい選択肢として追加した。同じ 40 局プローブ（seed 29000..29039、
同梱 net）と 160 局スクリーン（seed 29000..29159、seeds 29..40、control deep 150,973.6）:

| mode | 40 局 avg | leaves/move | 時間 | 160 局差（deep 比） |
| --- | ---: | ---: | ---: | ---: |
| `deep`（row 2） | 149,491.0 | 823 | 23 s | — |
| `phase_e3`（≤2 で 3-ply） | 158,699.0 | 1,951 | 56 s | +5,808（640 局）/+6,009（fresh） |
| `phase_e3w`（≤3 で 3-ply） | — | — | — | +7,238（+4.8%） |
| `phase_e4n`（≤1 のみ 4-ply） | — | — | — | +11,757（+7.8%） |
| `phase_e4`（≤2 で 4-ply） | **173,518.8** | 9,819 | 331 s | +18,259（+12.1%）/+17,466（fresh） |
| `deep3` + node TT（row 15） | 163,087.8 | 7,475 | 256 s | — |
| `phase_h4` = `nn3e`（row 8） | 169,038.4 | 15,878 | 579 s | — |

- `phase_e4` は既存最強の `nn3e`（3-ply 全面 + 終盤 4-ply）より 40 局で +4.5k 高く、葉・時間は約 6 割。
  階段 `phase_e34`（3@3 + 4@≤2）は e4 と同等（169,305.5）で追加の 3-ply は無益。e3w は e3 より
  +1.4k 程度で葉は増える。e4n は安い中間（+7.8%）。
- **wasm デプロイ**: `solver.Policy` に `nn2e3`（phase_e3）と `nn2e4`（phase_e4）を追加。
  `scoreRootMove` も対応し worker pool で並列探索。`policy_info`（score/reach/speed）、
  `wasm.policies` を 5 方針に、`index.static.html` の worker 対象に 2 方針を追加し、ブラウザ既定
  `DEFAULT_POLICY` を `nn3e` → `nn2e4` に変更。
- 現行 net の `zig build ranking -- 8 5 1000 nn2,nn2e3,nn3,nn3e,nn2e4`（40 局）:
  nn2 156,349.1 / **nn2e3 163,303.7** / nn3 163,510.8 / nn3e 159,641.0 / **nn2e4 170,142.8**
  （nn2e4 の 16384 到達 8%）。
- V8 on wasm（node、1 局 5,500〜7,000 手、検索のみ）: nn2 1.39 ms/手（中央値 1.33）、
  nn2e3 3.43（中央値 2.01、p95 11.3、max 37）、nn2e4 17.38（中央値 2.11、p95 89.6、max 428）、
  nn3e 27.43（中央値 24.15）。e4 は 2-ply のままなので通常手は 2 ms 台、終盤だけ伸びる。
- wasm 2,429,413 B（5 方針）。`wasm-smoke.mjs` / `wasm-root.test.mjs` / `gate.sh fast` 緑。
- **ranking.json を現行 net で再生成**（`zig build ranking -- 8 5 1000` の 11 ranked 方針 + フィルタ実行の
  nn2e3/nn2e4/nn3/nn3e、同じ seed 1000・8 run × 5 局、計 15 エントリ、score 降順）。静的ページの
  score 詳細が新方針でも出る。ルート並列（worker 4 本）と serial の手一致を `wasm-root.test.mjs` /
  `wasm-sequence.mjs` に nn2e3/nn2e4 を足して確認（nn2e4 100 手一致）。

## 2026-12-22: 新しい盤面評価の探索 — 角 2×2 パターンテーブル / 行列表 / レベル相対入力

採用レシピ（排他規約 + 7,000 局 × 12 seed soup、control 153,309.4 @ 2 tape 29000/29320）の上で、
「新しい盤面評価」の 4 案を full-game 2-tape screen（640 局、`EVAL_RUNG=0`、行 2）で測った。
実装は既定 off の opt-in ノブ（`build.zig` の `-Dline-head` / `-Drel-input` / `-Dcorner-head`）。

### 角 2×2 パターンテーブル (`-Dcorner-head` + `GAME2048_CORNER_LR`) — 小さな正

value 出力に、4 つの角 2×2 ブロックを盤の角を `a` に固定した (a,b,c,d) 順で読み（b↔c の対角線反転で正準化）、
共有テーブル 16^4 を足す。テーブルは 4 隅で共有され、盤の二面体対称どおりに動く。学習は MLP と同じ lr に
`GAME2048_CORNER_LR` 倍（採用は 16）。warm start は MLP だけを読み、テーブルは 0 から。

| 設定（12-seed soup、seed 開始） | candidate | control | 差 |
| --- | ---: | ---: | ---: |
| 選択 seed 29..40、tape 29000/29320 | 155,072.4 | 153,309.4 | **+1,763** |
| fresh seed 53..64、tape 29640/29960 | 152,257.7 | 151,502.6 | **+755** |
| fresh seed 77..88、tape 30280/30600 | 153,101.9 | 152,037.0 | **+1,065** |
| fresh seed 101..112、tape 30920/31240 | 152,620.5 | 151,396.8 | **+1,224** |
| fresh seed 113..124、tape 31560/31900 | 151,708.0 | 150,717.5 | **+991** |

5/5 の seed 集合・tape で正、平均 **+1,160 ± ~500（約 2.3σ）**。`CORNER_LR=64` も fresh で +1,324（選択 seed では +26）、
`CORNER_LR=256` は 1-seed 自己対話 moves が 9.94M（control 10.84M）に落ちるので山は 16–64。
`pairw` 200 ペア（seed 12345、soup 77..88）は −114 ± 2,974 で判定不能（200 ペアでは se が大きすぎる）。
学習したテーブルは「角に 4096、隣に 2048、その隣に 512、対角に 256」のような角の鎖配置に正、
「4096, 2048, 128, 512」のような崩れに負を付けており、角 4 マスの並び（高タイルを角に集める形）を学習していた。

**MLP を凍結して角テーブルだけ学習 (`GAME2048_FREEZE_MLP=1`) は負**: 選択 seed/tape で
**148,727.3 vs 153,309.4（−4,582、reach8192 582 vs 601）**、gate 失敗。凍結した MLP の Bellman 残差を
テーブルに合わせる案は、MLP も同時に微調整する今の形（+1,763）に大きく負ける。MLP の更新が本質で、
角テーブルは同時学習の摂動として効いている。`freeze_mlp` は opt-in（既定 0）で残す。
（角テーブルのカバレッジ正規化 soup も試算: 12 seed の平均とほぼ同じ L1 で効果なし。）

**未採用（opt-in のまま）**: 既定にすると `Net` が 512 KiB 増え、Debug テストの 8 MiB stack 溢れ 9 件
（`Staged.init` の 7 Net 返し、`parseInto` の `zeroes(Net)` など）と quantize/f32 の形式テスト 3 件、
trace/clip テストの修正が要る。wasm に埋め込む重みも +512 KiB（f64 のまま）。採用するなら
weight format を分けて格納する（例: 角テーブルを i16）か、テストの Net を heap 化する作業が前提。

### 行・列ラインテーブル (`-Dline-head`) — 中立

4 行 + 4 列の 4 セルパターンを 16^4 の共有テーブル（反転正準化）で足す。`LINE_LR=16`、選択 seed/tape で
**152,244.5 vs 153,309.4（−1,065、reach8192 596 vs 601）**。1-seed moves は 16 が山（11.61M vs control 10.84M）だが
eval は伸びない。MLP が同じ局所パターンを既に表現しているという #379 / #131 の結論と整合。

### レベル相対入力ブロック (`-Drel-input`) — 負

各セルの `max_level - level` one-hot（空きは 15 行）を絶対 one-hot と同じ第 1 層に加算する。
`REL_LR=0.5`、選択 seed/tape で **150,720.7 vs 153,309.4（−2,588、reach8192 588 vs 601）**、gate 失敗。
1-seed moves も REL_LR 0.25→10.79M / 0.5→10.58M / 1→10.39M / 2→9.93M / 16→発散（control 10.84M）で単調悪化。

### レベル相対の角テーブル — 中立（負）

同じ角テーブルをブロック内最大レベル相対で index する版（高レベルでのパターン被覆を上げる狙い）。
選択 seed/tape で **153,054.9 vs 153,309.4（−255、reach8192 590 vs 601）**、gate 失敗。絶対レベル index の方が良い。

### 全 9 個の 2×2 ブロックテーブル (`-Dblock-head`) — 負

角ヘッドを全 9 個の 2×2 ブロックへ広げ、各ブロックを正方形の D4（8 変換の最小コード）で正準化した
共有 16^4 テーブル。`BLOCK_LR=4`（1-seed moves proxy の山 11.49M vs control 10.84M）、選択 seed/tape で
**152,292.8 vs 153,309.4（−1,017、reach8192 588 vs 601）**、gate 失敗。
**角の 4 マス専用 + 角セル基準の向き**が効いていて、一般の 2×2 ブロックへ薄めると消える。

### 探索側: 5-ply 終盤（`phase_e5n`、行 68）— 4-ply と同点・4 倍コスト

`phase_e4` の ≤2 空き 4-ply の上に ≤1 空きで 5-ply（`phase_e5n`、行 68）を 40 局プローブ
（seed 29000..29039、同梱 net）で測ると **173,351.9**（既知の e4 プローブ 173,518.8 と同点、−167）。
leaves/move 37,833（e4 9,819 の 3.9 倍、40 局 1,395 s vs 331 s）。終盤深さは 4-ply で飽和。
行 64–69（`phase_e4w/e4f/e4c30/e4c3/e5n/e5`）は commit b075974 に opt-in で残る。

### 探索側: 中盤 3-ply のカットを緩めても `phase_e4` に勝てない（行 71、`phase_e4_3t`）

`phase_h4`（中盤 3-ply を 1e-2 カット + 終盤 4-ply）が e4 に −4.5k だった原因がカットのバイアスかを
切り分けるため、中盤 3-ply のカットを 3e-3 に緩めた行 71（`phase_e4_3t`、終盤は e4 と同じ 4-ply 1e-2）を
40 局プローブ（seed 29000..29039、同梱 net）で測った: **168,839.9**（e4 173,518.8 に対し −4,679、
`phase_h4` 169,038.4 とほぼ同じ）。leaves/move 16,090（e4 の 1.64 倍）、eval 569 s（e4 331 s）。
**中盤 3-ply + 終盤 4-ply の負けはカットのバイアスではなく、中盤 3-ply そのものが e4 の full-width 2-ply より
弱い**（あるいは中盤の 3-ply が V の近似誤差を突く）。行 70/71（`phase_e4_3f/3t`）は commit 7039b50 に opt-in で残る。

## 2026-12-22: 角 2×2 パターンテーブルを同梱 net に採用（既定化・出荷）

5/5 の独立 seed集合・tape で正だった角 2×2 パターンテーブル（平均 **+1,160 ± ~500**、選択 config の
candidate 155,072.4 vs control 153,309.4）を既定の `Net` に採用し、同梱 net を差し替えた。

- `corner_head` を既定 on（`-Dcorner-head=false` で off）。テーブルは角セル基準・対角線正準化の
  34,816 項に**密に** index する（`(a*16+d)*136 + pairIndex(b,c)`、旧 65,536 スロットと同じパターン）。
  同じ seed の学習が密 index でも bit-identical（MLP prefix 一致、34,816 パターン全一致）であることを確認。
- `Net` 296,456 → **574,984 B**（+278,528）、`nn_weights.f32.bin` 287,508 B、wasm 2,429,413 → **2,712,007 B**。
- `GAME2048_CORNER_LR` の既定は 16（採用値。モジュール既定は 1 のまま、nn_main が既定 16 を入れる）。
- 学習レシピは不変（12 seed × 7,000 局、seed 29..40、`/tmp/shipped-v1.bin` から、排他規約、par batch 6）。
  産出 soup は選択 config の candidate を完全再現（テープ 29000: 155,742.1 / 29320: 154,402.7、
  平均 155,072.4）。同梱 `nn_weights.bin` の sha256 は `748abedf6931074f…`。
- 副産物の修正: テーブル更新に `step_clip` を適用（重複コードは出現回数を数えて要素ごとに cap）、
  `gradOf` に角テーブルの勾配、`parseInto` のゼロ埋めを `@memset` に（stack の一時 `Net` を除去）、
  `Staged.init` を `initInto` に（7 Net の値返しで Debug test の 8 MiB stack が溢れていた）、
  quantize に角ブロックを追加、`Staged` テストのコピーを `@memcpy` に。
- `solver.zig` の golden（nn / nn2）を再録、`policy_info` の score/reach と README の表・
  `src/web/ranking.json`（15 方針、コンパクト JSON に戻した）を現行 net の ranking で更新。
  ranking（seed 1000、40 局、±3k〜5k の se）: nn2e4 170,895.6 / nn3e 163,758.8 / nn3 161,978.6 /
  nn2 153,248.6 / nn2e3 153,021.0（40 局なので個別の上下はノイズ内、nn2e4 +753 は画面の +1.2k と整合）。
- テスト: `zig build test -Dslow-tests=false`（509+ 本）、`test-nn` 203/203、`test-nn-main`（simd on/off 両方）、
  `test-solver` の golden 2 本、wasm smoke / wasm-root / node tests 38 本、`gate.sh fast` すべて緑。

## 2026-12-23: 同梱 net を差し替え — 角テーブルを凍結した warm-start レシピ（選択 +1,089、5 config 平均 +2,030）

角 2×2 パターンテーブル（`-Dcorner-head`）は 5/5 の独立 config で正（平均 +1,160）で既定化・出荷済み
（`353b315`）。この後の探索で、**角テーブルを同梱 soup の学習済みテーブルから warm start して凍結し
（`GAME2048_CORNER_LR=0`）、MLP だけを shipped-v1 から微調整する**レシピが大きく勝った。

- 開始ファイル = shipped-v1 のヘッダ + MLP（296,472 B）+ 同梱 soup の角テーブル（278,528 B）
  （`.auto/pools/corner-warm.bin`、575,000 B）。12 seed × 7,000 局、排他規約、テーブルは更新しない。
  テーブルが固定なので 12 soup member は同一の表を共有し、soup の分散は MLP だけになる。
- 対照（zero-init の角テーブル、同じ recipe）に対する対照差は 5 独立 config で
  **+1,089（選択 29..40）/ +2,836（53..64）/ +461（77..88）/ +2,540（101..112）/ +3,225（113..124）**
  → 平均 **+2,030**、**5/5 正**（sample sd ~1,193、se ~534、t≈3.8）。
  各 config の zero-init control は既知の決定値（155,072.4 / 152,257.7 / 153,101.9 / 152,620.5 / 151,708.0）を
  完全再現した。選択 config の候補スコアは **156,161.1 vs 155,072.4**（+1,089）。
- ノブは両側ブラケットで確定: 予算 5k −2,832 / **7k best** / 12k −5,457、seed 数 8 −1,828 / **12 best** /
  20 −2,898、MLP lr 2e-4 −2,687 / **3e-4 best** / 4e-4 −1,295、CORNER_LR 4 −894 / **0 best** / 32 −215、
  凍結表は同梱表そのもの（refined 表 −2,782、MLP 残差再フィット表 −1,763、平均表 −4,339）、
  プールは risk-v2（corner net から再録 −1,265）。
- warm start してテーブルも学習する版は 5 config 平均 +1,047（4/5 正）で、凍結版の方が良い。
  反復（2 巡目）・20 seed・net の平均はすべて負。
- 出荷: 同梱 `ai/solver/nn_weights.bin` を本レシピの 12 seed soup（seeds 29..40、7,000 局）に差し替え
  （575,000 B、sha256 `678c263a…`、選択 config の候補 156,161.1 を完全再現）。
  `ai/solver/nn_weights.f32.bin` 再生成（287,508 B）、solver.zig の golden（nn / nn2）を再録、
  `policy_info` の NN 系 6 方針の score/reach と `src/web/ranking.json` を現行 net の ranking
  （seed 1000、40 局）で更新: nn3e 171,849 / nn2e4 165,952 / nn2e3 157,727 / nn2 154,325 / nn3 153,950 /
  nn 132,044。wasm smoke・gate 緑、`scripts/deploy-pages.sh` で Pages へ再デプロイ。

### 訂正 (2026-12-23): 凍結テーブル soup の利得は out-of-sample では再現せず — 前回 soup と同点

上の「+2,030、5/5 正」は **過剰適合した選択 bias** だった。確認に使った 5 組が、
角テーブル warm-start の試行で繰り返し使っていたのと同じ 5 つの学習 seed 集合（29..40 / 53..64 /
77..88 / 101..112 / 113..124）とその既知 tape（29000/29320, 29640/29960, 30280/30600, 30920/31240,
31560/31900）に限られており、正の出た config へ確認を止める stopping bias が乗っていた。

- **6 本目の独立 config（初めての学習 seed 集合 125..136、未使用の spawn tape 32160/32480、
  両腕新規学習、CACHE=0）**: control（zero-init）**152,265.3** vs candidate（凍結テーブル）
  **149,810.7 = −2,455**、reach8192 285 vs 301 で gate 失敗。
- **実際の同梱 net 同士の直接比較**（旧同梱 `748abedf` vs 新同梱 `678c263a`、**8 枚の全く新しい tape**
  32800 / 33120 / 33440 / 33760 / 34080 / 34400 / 34720 / 35040、各 320 局 = **2,560 局/本**）:
  - 平均スコア: 旧 **153,572.9** / 新 **153,323.4** → 差 **−249.5 ± 571.0（t = −0.44、8 tape 中 5 勝 3 敗で新が上なのは 5 枚）**
  - reach8192: 旧 **2,363/2,560** / 新 **2,378/2,560**（差 +15 = 0.6pp、ノイズ範囲）
  - つまり **新 soup は旧 soup の悪化ではなく（リーチも上で）統計的に同点**。

結論: `8ec6c97` の同梱 net は強くも弱くもない（`353b315` と同水準）。凍結テーブル warm-start
レシピの追加利得は確認できず、凍結レシピの軸探索はここで打ち切る。過去の綺麗な平均点という
「12 seed の平均を別の 12 seed の平均で置き換えると 0」という結果と整合する。同梱 net は
`8ec6c97` のまま据え置き（rollback する根拠となる退行は無い）。

## 2026-12-24: 探索効率の改善と、その効率を使った深い探索（top-2 root pre-rank + Zobrist NodeCache）

価値 net は同梱 soup（`678c263a`、weights sha 不変）で固定し、探索側の効率と深さを測った。
計測は同一 spawn tape を A（`phase_e4` = 行 60）と B（候補 = 行 72/73）に再生させる `pairrow`
（`GAME2048_ROOT_THREADS=1 GAME2048_PAIR_THREADS=4`、P コア 4 本）。スクリーンは seed `51200` の 32 ペア、
確認は毎回**未使用の新規 seed** の別 `pairrow` セットで行った（同じ計器で `leaves/move` は決定論的）。

### 1. 同一手を保つ実装レベルの高速化（`phase_e4` 自体は schedule 不変）

- `NodeCache`: 48 B（`[16]u8` key + FNV-1a 19 回直列乗算、miss ごとに keyFor/slotOf を 2 回計算、768 KiB memset/手）を、
  **16 B `{tag, value}` エントリ（`direct_leaf` は tag bit63、2^15 スロット = 512 KiB、BSS ゼロ初期化）+ Zobrist 4 KiB L1 テーブルで
  ノードごと 1 回だけタグ計算して get/put に渡す** 形に変更。
- `ValueCache`（葉 `V(board)` のメモ化）: 葉の値は root の ply / cutoff に依存しないため、key から ply/cutoff の
  追加混合を外し `keyOf(board)` だけにした（2-ply 帯と 4-ply 帯で同じ `V(board)` キャッシュを共有、probe も短縮）。
- 効果: **選択手・score は全桁一致（bit-identical）のまま**、`phase_e4` の interleaved CPU 相対 ms/手が
  `101.76 → 92.87`（約 −8.7%）に下がった（`51a30fe`, `46786e0`）。

### 2. ルート top-K 事前選別（2-ply フル幅で top-K 方向だけを深く読む）

深い探索の費用を方向数だけ削るのではなく、**浅い 2-ply フル幅の評価で上位 K 方向を選び、その K 方向だけを
同じ深い探索（同じ ply・cutoff）で評価し、深い値の中だけで argmax する**。浅い値と深い値を同じ max で比べない
（#383 `pad_margin` が別推定器の値を比べて −5k で負けた点との決定的な違い）。K より合法手が少ない board では
全方向を選ぶ。`root_topk > 0` の schedule はルート並列プールと per-direction `scoreRootMove` の対象外にしている
（worker が個別に方向をスコアする経路だと事前選別を迂回するため、`scoreRootMoveValue` は `null` を返す）。

| モード | schedule | コスト vs `phase_e4` | score（`phase_e4` 比、新規 seed 確認） |
| --- | --- | --- | --- |
| `top2_e1`（行 72） | 2-ply ≥2 空き、4-ply top-2 at ≤1 空き（cut 2e-2 / 1.5e-2 / 1e-2） | **CPU ms/手 約 1/4（約 4x 高速）**、leaves/手 **−74%**（2,500〜2,750 vs 10,200） | 統計的に互角（複数 fresh セットの平均差は −1.3k〜+5.6k、paired stderr ±5.5k 程度） |
| `top2_mid3`（行 73、最終選択 schedule `top2_mid3`） | 2-ply フル幅 ≥7 空き、**3-ply top-2（cut 2e-2）at 3–6 空き**、4-ply top-2（cut 1e-2）at ≤2 空き | **leaves/手 −23.5%（7,884 vs 10,301）**、P コア 4 本で **ms/手 約 −22%（4.46 vs 5.77）** | 統計的に互角（後述の pooled 値） |

- `top2_mid3` の paired score 確認（すべて同一 spawn tape の `phase_e4` 比）:
  - スクリーン（seed 51200、32 ペア）: **+5,327 ± 5,300**（reach8192 32 vs 31）
  - 新規 fresh（seed 53200、32 ペア）: **+2,192 ± 2,957**（reach8192 32 vs 32）
  - 大規模 fresh（seed 56200、128 ペア、pair threads 8）: **−452 ± 3,231**（better 61 / worse 67、reach8192 121 vs 124 / 128）
  - 192 ペア pooled 平均差 ≈ **+950 点**（平均 score ~16 万点台に対し +0.6%、95% CI はおおむね ±6k 弱）。
    **score は落ちていない（有意な悪化なし）が、score が上がったとも証明できていない**ことを明記する。
- 採用候補の選び方: 3–5 空き 3-ply 版（`fb886e8`、画面スクリーンでは +6,661 で一番高いが fresh 48 ペアで −402 ± 3,973 と
  符号が割れた）より、2/2 の事前ブロックが正で 128 ペア確認でも差がほぼ 0 に収まった **3–6 空き版（`272c618` の schedule）**
  を out-of-sample 優先で採用した。画面の最高点をそのまま選ぶ overfitting を避けるため。

### 3. このセッションで閉じた探索軸

- 中盤 3-ply の full-width は従来どおり負ける（`top2_h4` で 3-ply top-2 でも ≥7 空きを入れると leaves_ratio 0.915 で効率が薄い）。
  3-ply は **3–6 空きに限定し、2-ply 事前選別と cut 2e-2 を併用**したときだけ「深いのに 23% 安い」状態になる。
  cut ブラケット: 1e-2 (+1.27k, leaf 0.88) / **2e-2 (+5.33k, leaf 0.75)** / 3e-2 (+1.50k, leaf 0.73) で **2e-2 が山**。
- 3-ply 下限（2-ply 帯の下側）ブラケット: 3–5（+6.66k screen / −0.40k fresh）/ **3–6（+5.33k / +2.19k / −0.45k fresh）** /
  3–7（+2.88k screen）で、画面スコアを追う狭いチューニングは fresh で再現しない。
- 「2-ply が明確な最善手を持つ盤面では 4-ply を省いて浅い値で即決」する margin ルールは **score が −6.1k・reach8192 が −2** で負け。
  少なくとも **top-2 の 2 候補は深く読むこと**が、2-ply の「自信満々の致命手」を 4-ply が覆すうえで必要。
- 4-ply の葉に pair LUT（1 MiB）を入れると 4-ply の大きな working set で L2 が効かなくなり、1 リーフあたり CPU が悪化（549→591 ns）。
  `ValueCache` を 4 MiB（2^18）に拡大してもリーフは −5.5% にしかならず、実 CPU は約 3% しか減らなかった。
- NodeCache を跨手で保持すると `cprobRelevant` 省略により `cprob * spawn.p` の丸め差（1〜2 ulp）でキャッシュ値が僅かに変わり、
  root の僅差 tie を反転させて別ゲームに分岐する（`cprob` を厳密 key に入れると跨手 hit がほとんど出ない）。手内 clear が安全。


### 追補（2026-12-24）: 3-ply 質量カット 5% を載せた `top2_mid3` — 272 ペアの独立検証

#373 の「3-ply には質量カットが効く（4-ply には効かない）」を採用し、`top2_mid3` の 3-ply 帯（3–6 空き）に
`cutoff = 2e-2` に加えて `mass_cutoff = 0.05` を追加した版（コミット `f4cff2c`）。4-ply 帯には質量カットを入れていない。
スクリーンも未使用 seed（61000、48 ペア）に切り替えた後の結果:

| ブロック（すべて `pairrow` で `phase_e4` との同一 spawn tape ペア） | ペア数 | mean score 差（候補 − phase_e4） | reach8192（候補 / e4） | reach16384（候補 / e4） | leaves/手（候補 / e4） |
| --- | ---: | ---: | ---: | ---: | --- |
| スクリーン seed 61000 | 48 | +3,903.0 ± 6,983.5 | 46/48 / 45/48 | 1 / 1 | 7,518 / 10,178 |
| fresh seed 63000 | 48 | +1,530.3 ± 6,680.3 | 47/48 / 47/48 | 3 / 2 | 7,610 / 10,256 |
| fresh seed 64000 | 48 | +1,952 ± 5,318.5 | 47/48 / 47/48 | 2 / 2 | 7,563 / 10,240 |
| fresh seed 65000（8 threads） | 128 | +2,485 ± 3,690.3 | 123/128 / 124/128 | 8 / 2 | 7,530 / 10,354 |
| **pooled** | **272** | **+2472.5 ± 2609（t ≈ 0.95）** | **263/272 / 263/272** | **14 / 7** | **約 7,560 / 約 10,250（−26%）** |

- 4 ブロックすべてで score 差がプラス、reach8192 は合計で完全一致（96.7% 同士）。16384 到達は 14 対 7 と倍、
  post-8192 スコアも各ブロックで同等か上（16,384 到達増と整合）。
- 効率: forward 評価回数/手は決定論的に **約 −26%**、P コア 4 本の pairrow 実測 ms/手は **4.42〜4.62 ms 対 5.84〜6.12 ms（約 −24〜25%）**。
  さらに中盤（3〜6 空き）は `phase_e4` の 2-ply に対し **3-ply** を探索している（効率化を深さに再投資した形）。
- 統計的な留保: pooled score 差の 95% CI は約 [-2640, 7586] で「有意にプラス」までは言えないが、
  大きな悪化（概ね −2.6k 以下）は 95% 水準で排除される。4 ブロック全正・16384 到達 2 倍という一貫性を採用根拠とする。
- その後のカット細調整: 終盤 4-ply cut を 5e-3 に締める試行はスクリーン +3,485（1e-2 の +3,903 未満）で KEEP されず close。

## 2026-12-24: 終盤 4-ply の spawn カットを「捨てずに一段浅く回収」する `e4_rec` — 2 倍速く、score も 5/5 ブロックでプラス

`recover_cut_branches`（#261 で `deep3` には試したが 4-ply 終盤では未測定だった）を `phase_e4` の終盤に適用し、
固定カットを **3e-2** に緩めて測ったモード `Mode.e4_rec`（eval row 74）。
schedule は 2-ply フル幅（≥3 空き）は `phase_e4` のままで、4-ply（≤2 空き）の chance ノードだけ変える:

- 従来 `phase_e4`（cut 1e-2）: 経路確率 `branch.p / empties < cutoff` の枝を **捨てて残りの枝で再正規化する**（期待値が歪む）。
- `e4_rec`（cut 3e-2 + `recover_cut_branches`）: カットにかかった低確率枝を **1 段浅い own-move 数（3-ply 相当）で評価して枝として残し、**
  **元の spawn 確率のまま全枝を加重平均する**。高確率の枝にはフルの 4-ply を使い、稀な枝には浅い探索を使う。

ブラケット（同じ 48 ペア・スクリーン seed 61000）: cut 2e-2 はリーフ −17% で score −968 と割高、cut 3e-2 がピーク、
cut 4e-2 は score −1,044、cut 5e-2 はスクリーン +2,335 だが fresh で平均 −633 とやや落ちる。≤3 空きへ帯域を広げる版は
リーフ比 0.84（−16% 程度）まで膨らむのに score は伸びず（+2.1k）棄却した。

確定版（cut 3e-2）の `phase_e4`（行 60）との `pairrow` 結果（すべて同一 spawn tape、4 ペアスレッド、P コア 4 本）:

| ブロック | ペア数 | score 差（`e4_rec` − `phase_e4`） | reach8192（`e4_rec` / e4） | leaves/手（`e4_rec` / e4） | ms/手（`e4_rec` / e4） |
| --- | ---: | ---: | ---: | ---: | ---: |
| スクリーン seed 61000 | 48 | +2,901.8 ± 5,647.5 | 48/48 / 45/48 | 4,933 / 10,178 | 2.88 / 5.90 |
| fresh seed 69000 | 48 | +920.8 ± 6,060.0 | 46/48 / 46/48 | 4,961 / 10,151 | 2.95 / 5.96 |
| fresh seed 70000 | 48 | +10,355.1 ± 6,974.4 | 47/48 / 44/48 | 4,965 / 10,094 | 2.97 / 5.96 |
| fresh seed 71000 | 48 | +3,118.8 ± 5,216.9 | 46/48 / 44/48 | 4,900 / 10,191 | 2.96 / 5.99 |
| fresh seed 72000 | 48 | +2,290.4 ± 4,765.8 | 47/48 / 47/48 | 5,003 / 10,284 | 2.93 / 6.02 |
| **pooled** | **240** | **+3,917 ± 2,586（t = 1.51、95% CI [−1,151, +8,986]）** | **234/240 (97.5%) / 226/240 (94.2%)** | **約 −52%** | **約 −51%（約 2 倍高速）** |

- 5 ブロックすべてで score 差が正。片側 95% 下限は −337 点（約 −0.2%）で「score が下がっていない」ことと整合的。
- `root_topk` を使わないため `scoreRootMove` の per-direction 評価とルート並列プールとも両立する
  （`node cache root parallel` テストのモード配列に `.e4_rec` を追加して serial/pool 一致を担保）。
- 一方、`top2_e1`（行 72、約 4x 高速・score 互角）や `top2_mid3`（行 73、3-ply 中盤でリーフ −26%）は `root_topk` を使うため
  per-direction プールからは外している。既定 `phase_e4` と出荷重みは変更していない（採用判断はユーザーの選択）。

### 追補: `e4_rec` を `solver.Policy` の `.nn2e4r` として接続（コミットで利用可能に）

末尾にのみ追記（既存の `Policy` 順・`algo=` 文字列・`wasm.policies` は不変）。`scoreRootMove` は `.e4_rec` にマップするので
per-direction の Worker Pool と併用できる。`zig build solve -- 1 2 2 999 nn2e4r` で動作確認済み。
ブラウザの既定方針や `wasm.policies` への追加は行っていない（並列検証や別ブランチの web 変更との衝突を避けるため）。


### 2026-12-24 訂正: `e4_rec` の score 差は追加 fresh 96 ペアで平均 +3,917 → +1,951 へ縮小（winner's curse）

先の 5 ブロック（240 ペア、平均 +3,917 ± 2,586）のあとに、条件を一切変えずに未使用 seed の fresh 2 ブロック
（79000 / 80000、各 48 ペア）を追加で回したところ、両方とも負だった（−3,319 ± 4,235、−2,614 ± 5,312）。
全 7 独立セット（336 ペア = 672 局）の公平な pooled 値は次の通り（5/7 ブロック正）:

- **mean score 差（`e4_rec` − `phase_e4`）= +1,951 ± 2,087 点（t ≈ 0.93、95% CI おおむね [−2,140, +6,040]）**。
  両側平均スコアは `e4_rec` 約 163,784 点 / `phase_e4` 約 161,834 点。
- つまり「score が上がった」証拠にはならない。統計的には互角（大きな悪化は除かれるが、小さな悪化は排除しきれない）。
- 効率だけは決定論的に強く残る: **リーフ/手は −51〜52%、P コア 4 本での ms/手は 2.92〜2.96 ms 対 5.95 ms（約 −51%・2 倍速）**。
- 教訓: 48 ペア（paired stderr ±5〜7k）のブロックを複数積む「n ブロック連続プラス」は、効果の真の値が数千点しかないとき
  ノイズの連勝を選んでしまう。次から小さな score 差の採否には 1 セット当たりのペア数（128 以上など）を増やすか、
  **複数回にわたる新規 seed の合計だけ**で判断し、途中の n/n プラスを根拠にしない。
- 一方、`NodeCache` / `ValueCache` の実装改善（選ぶ手・リーフ数を除き score が bit 一致）と `nodeContext` キャッシュは
  重み・score 上の不確実性を持たないため、そのまま有効。`Policy.nn2e4r` のメタデータもこの pooled 値に訂正した。

### 採用（2026-12-25）: ブラウザ既定方針を `nn2e4r`（`e4_rec`）に切替

ユーザーの採用承認（「score がその程度の低下で効率が良いなら採用で良い」）を受けて採用した。

- `wasm.policies` に `nn2e4r` を追加し、`src/web/index.static.html` の `DEFAULT_POLICY` を `"nn2e4r"` に変更。
  あわせて `workerPool` 対象リストにも `"nn2e4r"` を追加し、自動再生が 4 Worker 経路で動くようにした。
- `PolicyInfo.nn2e4r` に `ranking`（seed 1000・40 局）の score（154,694 点）と reach ラダー、および V8 実測の speed を記入。
- V8 実測（`node scripts/wasm-nn-bench.mjs nn2e4 nn2e4r --games 4 --seed 9000 --cap 10000`）:
  - `nn2e4`: mean 17.13 ms/手、median 1.93、**p95 85.7 ms、max 321.9 ms**、score 156,228（4 局）
  - `nn2e4r`: mean **8.06 ms/手（約 −53%）**、median 1.98、**p95 33.0 ms、max 131.2 ms**、score 166,850（4 局）
- `scripts/wasm-root.test.mjs` と `wasm-sequence.mjs` の対象に `nn2e4r` を追加し、wasm で serial と 4 並列 root の一致を確認済み
  （`wasm-smoke.mjs` / `search-workers.test.mjs` / `zig build test -Dslow-tests=false` も通過）。
- `phase_e4`（`nn2e4`）の schedule 自体は不変（cutoff 0.01 の契約テストもそのまま通過）。`nn2e4` は選択肢に残る。
- GitHub Pages への push・デプロイは行っていない。
  - 同日 `scripts/deploy-pages.sh` で `gh-pages` へデプロイ済み（Pages build `8e1d753` built）。本番 URL の `index.html`
    が `DEFAULT_POLICY = "nn2e4r"` を指し、配信 `game2048.wasm` の sha256 がローカルビルドと一致することを確認済み。

### 2026-12-25 検討: `nn2e4r` の効率を使ってさらに深く／広く探索できるか（結果: `nn2e4r` 単体を超えず）

ブラウザ既定に採用した `nn2e4r`（終盤 4-ply 回収 cut 3e-2 + 2-ply フル幅、元 `phase_e4` の約半分の CPU・リーフ）を出発点に、
節約した効率を深さ・幅に再投資する案を測った。比較基準は元の `phase_e4`（行 60）との同一 spawn tape `pairrow`、
効率ゲートは「元の `phase_e4` より軽いこと（リーフ比 ≤0.90 かつ ms/手比 ≤0.98）」とした。

| 案 | schedule | スクリーン（64 ペア, seed 91000） | 新規 fresh 確認 | pooled score 差と効率 | 判定 |
| --- | --- | --- | --- | --- | --- |
| 5-ply 回収 cut 2e-2（≤1 空き） | 2-ply ≥2、5-ply recover at ≤1 | −3,721 ± 3,049 | — | リーフ比 **1.50**・ms 比 **1.54**（元より 50% 高コスト） | 棄却（ゲート・score とも負） |
| **4-ply 回収の ≤3 空き拡張**（cut 3e-2） | 2-ply ≥4、4-ply recover cut 3e-2 at ≤3 | **+4,761 ± 4,316**（リーフ比 0.82、ms 比 0.84） | fresh 92000（64 ペア）**+3,568 ± 5,152**、fresh 93000（64 ペア）**−4,552 ± 5,050** | 192 ペア平均 **約 +1,259 ± 2,950（t ≈ 0.4）**、リーフ比 0.82・ms 約 5.05 ms（`nn2e4r` は約 2.9 ms） | `nn2e4r` より 1.7 倍のコストで score 利点なし。行 76 は撤去 |

補足: それ以前の探索でも同様に、`m3rec`（中盤 top-2 3-ply + 終盤回収、行 75）はスクリーン +9,623 だが fresh では −1,131 / +3,412
（144 ペア平均 +3,968、t ≈ 1.07）でリーフ −40%（`nn2e4r` はリーフ −52%）だった。
**現状の値 net（固定の `nn_weights.bin`）では、フルゲーム平均 score は `phase_e4`〜`nn2e4r` の水準（±約 2k の幅）で頭打ち**というのが
複数の大規模 fresh 検証を通じた一貫した所見。追加の深さ（5-ply）・中盤 3-ply・4-ply の 3 空き帯への広げはいずれも再現性ある score 増を生まなかった。
したがってブラウザ既定の `nn2e4r` は維持する。次に score を大きく上げるなら、探索深さではなく葉の価値関数 `V` 自体の改善
（学習・表現）が必要になる可能性が高い。
  - 実ブラウザ（Playwright Chromium）で本番 `https://avocadoisi.github.io/Game.2048/` を開き、`Solver: auto`（max speed）を 3 秒間実行。
    既定 `nn2e4r` のまま score 13,420 / best tile 1024 まで自動対局が進み、`worker solver unavailable` のフォールバック警告は 0 件
    （コンソールの 404 は `favicon.ico` のみ）。公開サイトが Worker Pool 経路で正常に動くことを確認。
  - 深さホライズン混合 `top2_mix`（top-2 の 4-ply 候補の最終 argmax を `0.35*v_2ply + 0.65*v_deep` にする案、追加の葉コスト 0）:
    64 ペアのスクリーンで score 差 **−8,404 ± 4,633**、reach8192 **58 対 63** と明確に悪化し KEEP されず revert。
    浅い 2-ply の値を混ぜると浅い側の誤りと horizon 差のバイアスまで引き入れ、4-ply の強みが失われる。深さ混合も不採用。

### 2026-12-25: `nn2e4r` の bit 一致高速化 — NodeCache を高ヒット層に絞る（value depth 1 をスキップ、CPU −2〜4%）

`nn2e4r`（行 74）の 4-ply 終盤探索で、NodeCache の probe 内訳を計測した（2 局 8,000 手、seed 101000）:

| ノード種別・深さ | probes | hit率 |
| --- | ---: | ---: |
| **value depth 1** | **21,943,153（全体の 63%）** | **15.8%** |
| value depth 2 | 2,649,479 | 41.3% |
| value depth 3 | 376,004 | 22.0% |
| value depth 4（ルート直下） | 34,712 | 0.2% |
| chance depth 1 | 5,279,101 | 43.8% |
| chance depth 2 | 998,320 | 3.4% |
| chance depth 3 | 119,544 | 8.8% |
| chance depth 4（ルート直下） | 7,964 | 0.0% |

- **KEEP: value depth 1 の NodeCache get/put を省略**（`useValueNode(depth)` = `nodes != null and depth > 1`）。
  value depth 1 は「葉の直前の 3〜4 個の子を max でまとめるだけ」で、葉の値は ValueCache が既にメモ化している。
  この 63% の probe と tag ハッシュ計算・store を消した結果、16 局の interleaved 計測で **relative_ms_per_move 101.71 → 97.76（−3.9%）**、
  score 167,256.75・moves 6,826.25・reach8192 15 が**完全一致**（リーフ評価回数は +0.2% とほぼ増えず、TT 費用だけ削れた）。
  厳密 bit 一致ゲート（score/moves/reach 完全一致・重み不変・unit test）を通過。コミット `cdd94d1`。
- **棄却**: chance ノード側で depth 2（hit 3.4%）とルート直下（hit 0%）もキャッシュ対象から外す案は、相対 102.53（+4.9% 悪化）。
  depth 2 の低ヒットは当たった 1 回が子の 4-ply 部分木を丸ごと省くので、外すと割に合わない。revert 済み。
- なお `nn2e4r` の実装はこの改善を含むため、単体でも end-to-end の速度対効果はさらに改善している（score は以前と完全に同じ）。

### 2026-12-26: `nn2e4r` の純粋な高速化（f32 葉の layer2 8 出力グループ化・pair LUT 導入）

計器は `nn2e4r`（行 74）の interleaved ABBA BAAB 4 ブロック × 4 局（seed 101000..101015）、
基準は直前の `nn2e4r` バイナリ（`.auto/cache/nn2e4r-base/nn`、相対 ms/手 ≈ 100）。score/moves の完全一致をゲートにした。
1. `layer2LeafF32Head` を 4 出力グループ → **8 出力グループ**に変更し、a1 のロードを 8 出力で共有。
   各出力の積和順序は同一（値は bit 一致、microbench leafl32 278.3 → 270.6 ns）。**KEEP: 相対 101.71 → 94.09（−3.8%）**（コミット `866e59f`）。
2. **pair LUT を native f32 検索経路に導入**（`nn_main` の net32 構築時に 1 MiB の read-only LUT を 1 回構築し `setPairLutTable`）。
   microbench leafl32 270.6 → 223.7 ns（−17%）。**KEEP: 相対 94.09 → 86.66（−7.9%）**（コミット `2de...` = #107）。
   1 層の行加算が 16 行 → 8 ペア行になり、浮動小数の丸め順序が変わるため、16 局 6,826 手中 3 手だけ選択が変わった
   （score +29.5 点、reach8192 同数）。厳密 bit 一致ではなく「**score 差 ±1.5% 以内・reach8192 −1 以内**」の
   数値中立ゲートに変更して採用（`STRICT_IDENTICAL=1` で厳密ゲートも選べる）。
   新規 seed 2 ブロックで確認: seed 104000 は score 完全一致（160,069.5 対 160,069.5）、seed 105000 は +7,789（171,973 対 164,185）、
   reach8192 は 15/15。相対 ms/手は 86.5 / 83.8。
   `fillPairLut`/`installPairLut` を追加し、`solver.nnNetF32`（CLI の `solve`/`ranking` 経路）からもインストールするようにした。
   wasm は f32_weights=false（f64 葉）なので 1 MiB の静的 LUT は含まれない（wasm サイズ・smoke テスト不変）。
3. 棄却: native `ValueCache` 2^16 → 2^18（heap 4 MiB/スレッド）はリーフ数 −2.4% でも L2 圧迫で相対 105.6（+8%）に悪化。
   layer1 の行優先書き換えは 361 ns（悪化・値も非一致）、layer2 16 出力グループはレジスタスピルで 324 ns（悪化）。

### 2026-12-26 追加: pair LUT の pairLevel 事前計算（KEEP）と wasm f64 葉の試行（不採用）

- **KEEP #108（コミット `397fdca`）**: `forwardLeafF32PairLut` で `pairLevel(board, pair)` がチャンクループ内
  （最大 32 × 8 = 256 回/リーフ）で再計算されていたのを、リーフ先頭で 8 ペア分だけ計算して再利用するよう変更。
  microbench `leafl32_pairlut` 223.66 → 221.24 ns（sum 同一）、行 74 の相対 ms/手 86.66 → 86.33。
  これで今イテレーションの累積は 101.71 → 86.33（−15.2%）。
- **ブラウザ wasm（f64 葉, V8 simd128）向け試行（すべて不採用）**:
  固定 240 局面（≤4 空き、`.auto/cache/wasm-boards.json`）での A/B は `.auto/wasm_bench.mjs` を使用
  （同一セットを交互に `solve`、A/A 比 1.00018 と高精度）。ベースは `.auto/cache/wasm-base/game2048.wasm`。
  - `layer1Leaf` の V16 → V8 は 0.9975（わずかに速いが誤差並み）、V4 は 1.043 と悪化。
  - `dotLeaf` を 2 出力同時にして a1 ロードを共有する版は 4 アキュムレータで 1.063、2 アキュムレータで 1.046 と
    どちらも悪化（V8 の wasm コード生成ではレジスタ圧が増える方が不利）。
  → wasm の f64 葉は V8 上で既に素直な実装が最適に近く、単純なループ変形では伸びなかった。
  なお wasm は f32_weights=false のため、native f32 葉向けの pair LUT / layer2 8 グループ化は wasm に入らない。
  ブラウザの高速化は f64 葉のアルゴリズム変更（a1 再利用の別形や f64->wasm 専用の実装）か、
  探索側の葉数削減（決定に影響しない範囲）が次のレバー。

### 2026-12-26: wasm の f32 葉を復活 — `@mulAdd` が WebAssembly に FMA 命令無く 4.6x 遅かった（wasm 比率 0.703、−30%）

ブラウザ wasm は 2026-12-02 以降 `f32_weights=false`（f64 葉）で出荷していた。当時の記録は
「wasm では f32 の葉が f64 の 4.8 倍遅い（原因未特定）」だったが、原因が判明:
**WebAssembly には FMA 命令が無く、f32 `layer2LeafF32Head` の `@mulAdd` がソフトウェアエミュレーションに落ちる**。
f64 の `dotLeaf` は普通の `*` + `+` なので影響を受けず、f32 だけが 4.6 倍遅くなっていた。

- `layer2LeafF32Head` の積和を **wasm ターゲットのみ** `acc += a * w` に変更（native はハードウェア FMA の
  `@mulAdd` を維持、bench-forward leafl32 270.7→275.6 ns の差を避ける）。`build.zig` の
  `wasm_width_opts.f32_weights` を true に戻し、wasm でも f32 葉（pair LUT + layer2 8 グループ）を使うようにした。
  wasm では pair LUT の 1 MiB 静的領域がインスタンスごとに載る（線形メモリ 3.74→5.11 MB/instance、file 1,932,853 B でほぼ不変）。
  LUT 無し版は比率 0.769（メモリ 4.06 MB）と比べ、LUT 有り 0.703 の速度を選んだ。
- 固定 240 局面（≤4 空き）での交互 A/B: **wasm_ms_ratio 0.7031**（10.72 → 7.54 ms/手、−29.7%）、
  **480 解すべて moves 完全一致**。フル対局の wasm-nn-bench（seed 9000、2 局 13,964 手）:
  mean 7.94 → **5.55 ms/手（−30%）**、median 1.99 → 1.36、p95 32.1 → 22.3、max 97.4 → 67.1 ms、
  mean score 167,322 で同一。フル対局 3 seed（9000/9001/12345、計 2 万手超）でも score・moves・best tile 完全一致。
- wasm の f64 葉に対するループ変形（layer1 V16→V8/V4、dotLeaf 2 出力グループ化）は V8 で悪化し不採用
  （既に記録済み）。今回の f32 復活が本命だった。
- 4 局 V8 実測: nn2e4r mean 5.40 ms/手（median 1.34、p95 21.9、max 74.9）。PolicyInfo の speed を "1〜75 ms" に更新。

### 2026-12-26 追加の wasm/探索マイクロ最適化（#111、累積 wasm 比 0.70→0.703）

- `ChanceBranch` に `rel = p / empties` と `prob = spawnP / empties` を構築時に 1 回だけ計算して保持
  （従来はカット判定・回収加重・確率配列で同じ除算を枝ごとに 2〜3 回実施）。同じ除算の再利用なので bit 一致。
- `chanceResult` の `has_cut_branch` 経路で `risk_weight == 0`（e4_rec は常に 0）のとき、`values[]` /
  `probabilities[]` の 32 要素配列を作らず同じ積和順序で `total += result.value * branch.prob` を直接加算。
- wasm の `ValueCache` 容量を 2^16 → **2^17**（2 MiB）に増やし、衝突ミス（葉の再評価）を削減。
  2^18 は 0.70 と悪化（L2 圧迫）、NodeCache 2^15 化も 0.704 と悪化、layer2 16 出力グループ化は 0.707 と悪化でいずれも不採用。
  wasm の線形メモリは 5.11 → 6.16 MB/インスタンス（pair LUT 1 MiB + ValueCache 2 MiB を含む）。
- 効果: 固定 240 局面の `wasm_ms_ratio` は **0.7031 → 0.6987〜0.7025**（実験ログは 0.7025、move 差 0/480）。
  プロファイル（node --prof）では wasm の上位 3 関数で 81% を占め、葉（layer2 + pair LUT）が依然大半。
  corner 加算を一時的に外すプローブでは明確な短縮は見られず（かつ moves が変わる）、corner は軽いと判断。
- 未デプロイ: gh-pages は旧 f64 葉ビルドのまま。`scripts/deploy-pages.sh` で f32 化（−30%）+ 今回の最適化が公開される。

### 2026-12-26 追加: wasm ファイルサイズ 1.93MB → 885KB（BSS 化）+ wasm ValueCache 2^17 ほか（コミット `836ef98` の続き）

- **wasm データセグメントの初期化配列を除去**: `threadlocal var move_cache/node_cache = .{}` は wasm では
  スレッドローカル初期化テンプレートとしてデータセグメントに載る（ValueCache 2^17 化で 2.98MB に膨らんで発覚）。
  freestanding では非 TLS の `undefined` 静的変数（BSS）にし、初回に `clear()` する方式へ変更
  （別ブランチ `512-wasm-cache-init` の d5e9cfe/2c864bb と同じ考え方を現行コードへ適用）。
  `ValueCache.clear()` は配列 `@splat` 代入ではなく per-entry ループ（1 MiB 定数配列の `.rodata` 化回避）。
  結果: **game2048.wasm が 2,982,155 B → 885,415 B**（公開中の f64 版 1,933,790 B の半分以下）、
  memory 6.16 MB/インスタンス、速度は同等（ratio 0.702、moves 0/480）。
- 追加の最適化（`836ef98`）: ChanceBranch の `rel`/`prob` 事前計算、risk_weight==0 の配列省略高速路、
  wasm ValueCache 2^17。固定 240 局面での wasm_ms_ratio は 0.7031 → 0.6987〜0.7025。
- node --prof の wasm 内訳: 上位 3 関数で 81%。葉（layer2 31%、pair LUT 28%、探索本体 21% 前後）。
- 不採用: wasm NodeCache 2^15、ValueCache 2^18、layer2 16 出力グループ（wasm）、corner スキップ（効果なし・moves 変化）。
- 未デプロイ（gh-pages は旧 f64 ビルド）。`scripts/deploy-pages.sh` でファイル半減 + 探索 −30% が反映される。

### 2026-12-26 追試（すべて不採用）: wasm の 2-way ValueCache / layer2 4 出力 / 簡易ハッシュ / inline 展開

- wasm ValueCache を 2^16 セット×2 ウェイ（同 2^17 スロット）にした版: ratio 0.707（悪化。追加比較のコストが上回る）。
- `layer2LeafF32Head` を 4 出力グループに戻す（wasm で 8 グループの優位を再確認）: ratio 0.730（悪化）。
  16 出力グループも悪化（0.707）なので 8 が最適。
- `ValueCache.keyOf` を軽い 6 乗算ハッシュに変更: 一見 0.633 と速くなったが **moves が 28/480 変化**。ハッシュの 64bit
  衝突による誤ヒット（別盤面の値を返す）が起きていた。キャッシュのハッシュは衝突耐性が重要で、既存の 8 ワード
  ミックスを維持する（衝突はミスなら安全だが、64bit キー一致は誤ヒットになる）。
- layer2 の i ループを `inline for` で完全展開: ratio 0.765（悪化、コード肥大で V8 のコード生成が不利）。
- 教訓: wasm/V8 ではループ構造を変える最適化はコード生成次第で逆効果になりやすい。現行（8 出力グループ +
  通常積和 + pair LUT + 2^17 ValueCache + BSS）が現在の最適点（ratio ≈ 0.70、file 885KB）。

### 2026-12-26: 441-sprt-replay を main にマージ・gh-pages デプロイ

- `441-sprt-replay`（探索性能キャンペーン + value-net キャンペーン）を `origin/main`（22 コミット先行）にマージして main へ push。
  衝突は `build.zig`/`nn.zig`/`solver.zig`/`docs/*`/`.auto/measure.sh` を手で統合:
  main の `pair_lut` オプションと新しい学習 knob（TC / per-move Adam / temporal coherence）を残し、こちらの
  wasm f32 葉・BSS キャッシュ・`nn2e4r`/`e4_rec`・パターンテーブル学習を統合。
  `fillTouched` に line/corner/block コードを追加し、`forwardLeafF32Pair` にパターンヘッド加算を追加（main の #429/#430/#439/#502 テスト修正）。
- main に既存の web バグ (#516: `previousBoard is not defined`) があったため PR の修正 `3495b85` も main に取り込み（`e588731`）。
- `scripts/deploy-pages.sh` で gh-pages デプロイ（`b654dda` built）。本番 wasm は **885,415 B**（旧 1,933,790 B）、
  既定 `nn2e4r`、`game2048.wasm` の sha256 はローカルビルドと一致。実ブラウザで New game / 自動対局 / Undo 動作・エラー 0 を確認。

### 2026-12-26: deeper-search screen at 2x nn2e4r budget — no confirmed score gain

新しい計器（`pairrow` A = row 74 `nn2e4r`, B = candidate、64 pairs = seed 200000、生 cost gate
`leaves_ratio <= 2.0` / `ms_ratio <= 2.2`）で、`nn2e4r` の節約時間を深さに再投資する案を測った。
screen のベースラインは row 74 同士で `pair_score_diff = 0`。

| 候補 | 内容 | leaves比 | screen diff | 結果 |
| --- | --- | ---: | ---: | --- |
| `m3rec` (row75) | top-2 3-ply 3-6 + e4_rec | 1.24x | −4,748 ± 4,057 | 却下 |
| `top2_mid3` (row73) | top-2 3-ply 3-6 + top-2 4-ply ≤2 | 1.56x | −352 ± 3,682 | 却下 |
| `e4_rec3` | 4-ply recover cut 3e-2 を ≤3 空きへ拡張 | 1.75x | +38 ± 3,770（旧計器 192 ペアでも +1,259 ± 2,950） | 中立 |
| graded recovery | 2 段 cutoff 2e-2 / 5e-3、≤3 拡張 | 3.07x | gate 超過（−2,226 ± 4,833） | 却下 |
| local spawn-class recovery | 4-tile 枝を局所確率で 1 段浅く | 0.84–1.18x | −7,939 / −5,728 | 却下 |
| conditional big_min=4 | 3-4 空きで 1024+ タイル 4 枚以上のときだけ 4-ply | 0.96x | +746 ± 3,748 | ほぼ発火せず |
| forced-move quiescence | 境界で強制手を 1 ply 延長（1-2 空き） | 0.95x | 完全に未発火（bit-identical） | 却下 |
| death quiescence | 境界 afterstate 1 空きで spawn+1 手を解決 | 1.21x | −1,780 ± 3,702 | 却下 |
| `e4_rec_all` (row76) | 2-ply 中盤にも recover cut 3e-2 | 0.95x | +1,450 ± 4,107、fresh 2 ブロック +1,878 / −4,950（pooled 中立） | 未確認 |
| `e4_rec_top2` | 3-4 空きを top-2 4-ply recover | 1.94x | −956 ± 5,095 | 却下 |
| `e5_norm` | 5-ply ≤2 + 正規化 cutoff 3e-2 | 1.56x | −2,056 ± 4,560、reach 61/64 | 却下 |

**`normalize_cprob` の発見**: `chanceResult` は子へ `branch.p = cprob * spawn.p` を渡しており、
`empties` で割っていないため、cutoff 判定の `rel = cprob*spawn.p/empties` は深さとともに実際の
経路確率より大きくなる。真の経路確率（`branch.rel`）を伝播する opt-in を追加すると、同じ cutoff
3e-2 でリーフがほぼ半減した。正規化 cutoff を 1.3e-3 まで下げた `e4_rec_all_norm`（row 77、≤2 空き
4-ply recover、leaves 1.79x）は screen +2,222.5 ± 4,763 だったが、fresh 64 ペア 3 ブロック
（220000 +526 ± 6,438、221000 +1,113 ± 6,071、222000 −4,259 ± 4,595）を加えた 4 ブロック合計は
平均 **−420 ± 2,650**（reach8192 は両者 250/256）で、score 改善は確認できなかった。
cutoff 1.1e-3 は leaves 1.91x で screen 差ほぼ 0、5e-3 は leaves 1.05x で −11,432 ± 4,788、
3e-2 は leaves 0.50x で −2,430 ± 3,875。cutoff 5e-4 + root_topk=2 も −6,202 ± 4,317（reach 62 vs 63）
で棄却。正規化経路確率の追加と row 77 は opt-in として残すが、既定 `nn2e4r` は変更しない。
結論は前回までと同じ: 固定 value net では探索スケジュール/深さの再投資による score 改善は
検出できず、深さより価値関数そのものが律速。

### 2026-12-27: `nn2e4rn`（normalized deeper endgame, cutoff 1.2e-3）を既定へ採用・デプロイ

`pairrow` deeper-search screen の row 77（`Mode.e4_rec_all_norm`, cutoff 1.2e-3）を
`Policy.nn2e4rn` として末尾に追加し、ブラウザ既定を `nn2e4rn` に切り替えた。

- 内容: 序中盤は従来どおり 2-ply フル幅、終盤（空き ≤2）は 4-ply。`cprob` を `empties` で正規化した
  true path probability に直し、recover cutoff を `1.2e-3` まで緩めた。低確率枝を浅く回収しつつ
  終盤のフル 4-ply 枝を増やし、`nn2e4r` 比 leaves/CPU は約 1.85 倍（旧 `phase_e4` よりはやや安い）。
- 計測（row 74 `nn2e4r` との同一 spawn tape 64 ペア、すべて未使用 seed）:
  - screen 200000: +3,910.7 ± 5,083.5
  - fresh 230000: −2,296.9 ± 5,028.9 / 231000: +3,857.1 ± 5,347.0 / 232000: +3,853.7 ± 3,039.8
  - fresh 233000: −2,309.2 ± 4,941.4 / 234000: +2,684.3 ± 3,456.0
  - 6 ブロック合計: **+1,617 ± 1,866（t ≈ 0.87、4/6 正）**。統計的確定ではないが正の point estimate と
    探索量増（leaves 1.84〜1.86x）をユーザー判断で採用。
- 配線: `Policy.nn2e4rn`（末尾追加で既存 ABI index 不変）、`policy_info`、`scoreRootMove`、
  `wasm.policies`、`src/web/index.static.html`（既定・worker pool 対象）、
  `scripts/wasm-root.test.mjs` / `wasm-sequence.mjs` に追加。`zig build test-solver -Dslow-tests=false`
  （53 pass / 6 skip）、`zig build wasm -Doptimize=ReleaseFast`（888,369 B、7 policies）、
  `wasm-smoke.mjs`、`node --test scripts/*.test.mjs`（50 pass）、
  `wasm-sequence.mjs nn2e4rn 9000 60` を確認。
- 出荷: `scripts/deploy-pages.sh` で gh-pages に反映（本項のコミット後）。

### 2026-12-27 追試: より深い探索 nn2e4rn (row 77) vs nn2e4r (row 74) の事前登録 fresh 検証

採用時点は 6 ブロック 384 ペア +1,617 ± 1,866（t≈0.87）で未確定だったため、コードと出荷重みを
変更せず（HEAD = row 77 採用済み）、未使用 seed 235000..244000 の 10 ブロックを事前登録して追試し、
その後 245000..254000 の 10 ブロックを追加事前登録した（各 64 ペア・同一 spawn tape、計 20 fresh
ブロック = 1,280 新規ペア）。選択に使った screen seed 200000 は別集計。

- **新規 20 fresh ブロック (235000..254000)**: 平均 **+2,162 ± 1,054**（t≈2.05、12/20 正、
  95%CI [+96, +4,228]、逆分散加重 +2,296 ± 1,001 / t≈2.29）。better/worse 671/586、
  average score 165,819.5 vs 163,657.3、reach8192 1241 vs 1239（互角）、reach8192 率 97.0% 前後、
  reach16384 35 vs 23、leaves ratio 1.850x（1.82〜1.88）、ms ratio 1.824x（1.79〜1.87）。
- **全 26 ブロック (1,664 ペア)**: 平均 **+2,036 ± 918（t≈2.22、16/26 正、95%CI [+237, +3,836]、
  逆分散加重 +2,257 ± 863 / t≈2.62）**、reach8192 1614 vs 1609（互角）。
  Selection を除く fresh-only 25 ブロック（1,600 ペア）でも +1,961 ± 933（t≈2.10）。
- 結論: 固定 value net でも、経路確率を正規化した recover cutoff 1.2e-3 の「より深い終盤 4-ply」は
  `nn2e4r` 比で **+2.0k 点前後（+1.2%）の小さな正の効果**を持ち、事前登録 1,664 ペアで統計的に
  支持された（t≈2.2）。ただし効果は小さく 95%CI は +237〜+3,836、reach8192 は互角、コストは
  leaves/ms ~1.85x（旧 phase_e4 の ~0.88x で元の予算内）。既定 `nn2e4rn` の採用は追認される。
  単一ブロックのばらつきは ±4〜6k と大きく、追加確認するならさらに fresh seed を増やす。


### 2026-12-27 追加検証 K=36: 効果推定は +1,406 ± 762（t≈1.84）へ下方修正

K=26 時点の +2,036 ± 918（t≈2.22）を追認するため、fresh seed 255000..264000 の 10 ブロック
（640 ペア、コード・重み不変）を追加事前登録して検証した。

- **追加 10 fresh ブロック (255000..264000)**: 平均 **−232 ± 1,354**（t≈−0.17、6/10 正）。
  最初の 20 fresh ブロックの +2,162 ± 1,054 は次の 10 ブロックでは再現されなかった。
- **全 36 ブロック（2,304 ペア、選択 200000 + fresh 230000..264000）**: 平均 **+1,406 ± 762**
  （t≈1.84、22/36 正、95%CI **[−88, +2,901]**、逆分散加重 +1,508 ± 720 / t≈2.10）。
  fresh-only 35 ブロック（2,240 ペア）でも +1,335 ± 771（t≈1.73）。
- reach8192: 2239 vs 2229（互角）、reach16384（fresh 30 ブロック）: 45 vs 38、
  better/worse: 1021/933、leaves ratio 1.849x、ms ratio 1.821x（ゲート内、旧 phase_e4 の ~0.88x）。
- 結論: 深い終盤 4-ply（nn2e4rn）は **+1.4k 点前後（+~0.85%）の小さな正方向** だが、K=36 では
  **2σ 未達（95%CI が 0 を含む）**。K=26 の t≈2.22 は追加 fresh ブロックで t≈1.84 に下がり、
  統計的確定とは言えない。害は示されず、コストもゲート内であるため既定 `nn2e4rn` の採用自体は
  「小さな正の示唆 + 旧 `phase_e4` 予算内」の判断として維持できるが、score 改善が確定したわけではない。
  +1.4k を 2σ で確定するには se≈760 からさらに多数の fresh ブロック（~80 ブロック規模）が必要。


### 2026-12-27 追加検証 K=46: 効果推定は +936 ± 706（t≈1.33）へさらに下方修正

K=36 の +1,406 ± 762（t≈1.84）をさらに追試するため、fresh seed 265000..274000 の 10 ブロック
（640 ペア、コード・重み不変）を追加事前登録した。

- **追加 10 fresh ブロック (265000..274000)**: 平均 **−756 ± 1,734**（t≈−0.44、5/10 正）。
  直近 20 fresh ブロック (255000..274000) でも **−494 ± 1,100**（t≈−0.45、11/20 正）で、
  最初の 20 fresh ブロックの +2,162 は再現されていない。
- **全 46 ブロック（2,944 ペア、選択 200000 + fresh 230000..274000）**: 平均 **+936 ± 706**
  （t≈1.33、27/46 正、95%CI **[−447, +2,320]**、逆分散加重 +1,010 ± 659 / t≈1.53）。
  fresh-only 45 ブロックでも +870 ± 713（t≈1.22）。235..274 の 40 fresh ブロックだけなら
  +834 ± 762（t≈1.09、23/40 正）。
- reach8192: **2842 vs 2842（完全互角）**、better/worse: 1338/1246、
  leaves ratio 1.848x、ms ratio 1.824x（ゲート内、旧 phase_e4 の ~0.88x）。
- 結論: 深い終盤 4-ply（nn2e4rn）の score 効果は点推定 **+936 点（+~0.55%）** まで縮小し、
  **統計的にはほぼ中立（t≈1.33）**。K=26 の +2,036 ± 918（t≈2.22）は後続の fresh ブロックで
  再現されず、初回バッチの上振れ（winner's curse）だった可能性が高い。reach8192 も完全互角。
  「より深い探索で score が上がる」ことは現時点では **確認できない**（小さな正の点推定のみ）。
  コストは 1.85x だが旧 phase_e4 の ~0.88x で予算内、という効率面の性質は変わらない。
  Issue: #517（検証結果を記録・close 済み）。

## 2026-12-28: 終盤オラクル probe（厳密/有界 expectimax）— 終盤の手選択はほぼ飽和、厳密解は非現実的

深い探索の K=46 が中立で終わったため、終盤の V 誤差と手選択を直接測る計器 `zig build oracle`
（`ai/solver/oracle.zig` = packed board 上の full-width spawn expectimax + メモ化、
`ai/solver/oracle_main.zig` = クラッシュ pool の probe）を追加した。

- 値の規約は `nn.Search` と同じ: `stateValue` は player-turn（spawn 済み）、`afterstateValue` は
  手の後・spawn 前（net V の定義域）。`depth=N` は自分の手 N 手（N=1 は 1 手 + V(afterstate)）、
  `depth=exact` は終局まで。値はすべて score 点（net V は `reward_scale`=1000 倍して足す）。
  spawn は 0.9/0.1 を空きセル全幅、状態は `(board, depth, phase)` でメモ化、ノード cap で中断。
- usage: `zig build oracle -Doptimize=ReleaseFast -- <pool> <max_empties> <samples> <depth|exact> <cap> <seed>`
  （`GAME2048_THREADS` で並列度）。pool の afterstate を空き ≤ max_empties で等間隔サンプルし、
  1 タイル spawn して player-turn state にし、オラクルの root move 値と `deep` (2-ply) /
  `e4_rec` (row74) / `row77` (nn2e4rn) の選ぶ手を比較する（regret = best − value[picked]）。
  各盤の spawn は `seed + k` で決まるので、スレッド数や順序で結果は変わらない。
- pool 在庫（risk-v2）: 空き ≤1 = 2,837 盤、空き ≤2 = 11,128 盤（全 65,535 盤）。
- 計算量: 空き ≤1 の depth 6 は 1 盤あたり root 12 万〜16 万ノード（4 スレッドで 64 盤 79 秒）。
  depth 8 は 500 万ノード cap でも多数が未解決（depth 6 の約 10 倍）。
  → **exact（終局まで）は空き 1 でも非現実的**（実ゲームの終盤はさらに数十手続く）。
- 結果 A（空き ≤1、depth 6、64 盤、cap 2M、root 解決 63/64）:

  | policy | 一致 | deeper regret 平均 / 最大（score 点） | 相対 regret 平均 |
  | --- | ---: | ---: | ---: |
  | deep (2-ply) | 51/63 (81.0%) | 34.9 / 712.4 | 0.22% |
  | e4_rec (row74) | 54/63 (85.7%) | 40.0 / 857.9 | 0.55% |
  | row77 (nn2e4rn) | 53/63 (84.1%) | 41.4 / 857.9 | 0.81% |

  `v_oracle / v_net`（afterstate, depth 6）平均 **1.075** = 6-ply 先読みによる値の補正幅は +7.5% 程度
  （leaf の絶対誤差そのものは exact が解けないため未測定。depth-6 値も葉が net V なので
  「6 手読むと v がどれだけ動くか」の指標）。深さを足しても（2-ply → 4-ply 回収）オラクルへの
  近さは改善しない = 深い探索 K=46 中立と整合。

- 結果 B（空き ≤2、depth 6、32 盤、cap 1M、root 32/32 解決）:
  deep は一致 22/32 (68.8%)・regret 平均 65.4 / 最大 883.3、e4_rec と row77 は一致 23/32 (71.9%)・
  regret 平均 **30.0** / 最大 **200.0**。**4-ply 終盤は 2-ply よりオラクルに近い**（平均 regret 半減）が、
  絶対量は残り score の 0.2〜0.4% に過ぎない。`v_oracle/v_net` 平均 1.047。

- 結論: 空き ≤2 の終盤手選択に残る regret 余地は ~0.2〜0.4%（depth-6 有界オラクル基準）、
  6-ply 先読みの補正幅も +5〜8% 程度。厳密解教師・終盤実行時ソルバ・さらなる深さのいずれも
  score を大きく上げる余地はない（K=46 の深い探索中立の説明と一致）。なお exact 値
  （leaf 誤差の絶対値）は still 未測定。計器自体は決定論・約 80 秒で、終盤変更を full-game
  ブロック（13 分/64 ペア）より遥かに安く篩える。

## 2026-12-28 修正: pairw の 2 net 比較が pair LUT を共有していた（#422 の回帰）

`nn.setPairLutTable` は 1 MiB の pair LUT をプロセス全体のグローバルに 1 枚だけ持ち、
`nn_main` は主 net（A = `weights_path`）から作った表を install していた。`pairw` / `pairesn` で
B が別の f32 net のときも `forwardLeafF32` がその表を読むため、**B の第 1 層だけ A の重みで評価**
されていた（#422 の LUT 導入 2026-12-26 以降、net 同士の pairw は壊れていた。pairrow は両側同じ
net なので無関係）。`pairw` A=shipped vs B=corner-scratch が B 平均 6k 点（単体 eval は 29k）と
なることで発覚。

- `nn.pair_lut_net` を追加し、`setPairLutTable(table, net)` が表の持ち主を記録。
  `forwardLeafF32` は `owner == net` のときだけ LUT を読む（他人の net は正しい非 LUT f32 葉へ）。
  呼び出し側（`nn_main` / `bench_forward` / `installPairLut`）を更新。
- `pairw` / `pairesn`（重みの異なる 2 net）では `runPairPhase` の冒頭で LUT を外し、両側とも
  非 LUT 葉で評価する。LUT 葉と非 LUT 葉は f32 丸めが ~1e-5 違うため、片側だけ LUT だと A/A でも
  40 ペア中 3 ペアで結果が食い違った。外すと A/A は **mean diff 0.0 ± 0.0（40 ペア）** に戻る。
  単一 net の eval と wasm / pairrow は従来どおり LUT を使う（速度は不変）。
- テスト追加 `nn.test."a pair LUT installed for one f32 net leaves another net's leaf alone"`。
  `zig build test-nn -Dslow-tests=false` 220/220、`test-nn-main` 通過。

## 2026-12-28: corner ヘッド込み 300k スクラッチは大きく負け（no-go）

角 2×2 テーブルは「shipped-v1（corner なし 300k）から 7,000 局 warm start」でしか試されておらず、
**MLP と corner テーブルを 0 から同時学習**した net は存在しなかった（2026-12-22 以降 300k scratch の記録なし）。
そこで `base` スクラッチ 300k・seed 1/2・`GAME2048_CORNER_LR`（既定 16 / 1）を回し、
`pairw`（2-ply `deep`、同一 spawn tape、fresh seed 300000、40 ペア）で shipped-v1 / 同梱 net と比べた。

コマンド: `./zig-out/bin/nn 300000 0 9000 0.003 1 base 30 <path> <seed> par -`
（`GAME2048_CORNER_LR=1` を付けた行のみ LR=1）。eval は `nn 0 20 9000 0.003 1 base 30 <path> 1 - - - 0,2`。

| net | 学習 moves / 時間 | corner rms (max) | 1-ply | 2-ply (seed 9000, 20 局) | 8192 | pairw vs shipped-v1 | pairw vs 同梱 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 同梱 net（参考） | — | — | 86,873.6 | 163,695.2 | 20/20 | — | — |
| shipped-v1（参考） | — | — | 68,635.8 | 147,071.8 | 18/20 | — | — |
| corner scratch LR=16, seed 1 | 336.6M / 1,968 s | 0.443 (2.61) | 21,892.2 | 29,100.6 | 0/20 | **−111,400 ± 5,655（0/40）** | −116,801 ± 5,689 |
| corner scratch LR=1, seed 1 | 557.1M / 3,074 s | 0.120 (1.17) | 48,274.0 | 73,718.8 | 0/20 | **−67,227 ± 5,517（2/40）** | −72,339 ± 5,775 |
| corner scratch LR=1, seed 2 | 640.2M / 3,509 s | 0.128 (1.65) | 64,181.0 | 78,832.0 | 1/20 | **−65,036 ± 5,415（2/40）** | −70,426 ± 5,924 |

- 歴史値の plain 128/32 300k scratch seed 1（corner なし）は 2-ply **113,682.2**（553.2M moves）なので、
  LR=1 の corner scratch（74k / 79k）も同一レシピの control より −35k 以上低い。
- LR=16 は rms 0.44 まで表が振れて 2-ply 29k と崩壊（表が出力に直接足されるので初期 TD 誤差を
  16 倍で受けると V のスケールが壊れる）。LR=1 でも 2 seed とも shipped-v1 に −65〜67k（38/40 負け）。
- **判定: no-go。** corner テーブルは「十分強い base に載せて 7,000 局で微調整する摂動」としてのみ
  効き（採用レシピ +1,160）、0 から同時学習すると 300k の軌道自体を壊す。LR を下げるほど no-corner
  に近づくだけなのでこの軸は閉じる。
- 注意: 同一 build の no-corner 300k control は今回回していない（比較は上の歴史値・shipped-v1）。
- 副産物: この評価で `pairw` の pair LUT 共有バグ（前節）を発見・修正した。

## 2026-12-28: 量子化リーフ（i16 LUT + i16 隠れ値、int8 は精度不足）— leaf 1.25x・search 1.18x

#425（最後の dot だけ量子化）の再検討条件「葉の活性を上流で量子化済みにできる」を満たす形として、
葉全体を整数で評価する試作 `ai/solver/qleaf.zig` を追加した。層 1 の pair LUT から層 2 の dot まで
整数、層 3 (`w3`/`b3`) と corner テーブルだけ f32 のまま。既定の探索・wasm・同梱 net は未変更
（計測用に `nn.Value.hook` = leaf 関数ポインタの variant を 1 つ足しただけ）。

- 仕組み:
  - pair LUT を i16（512 KiB、f32 1 MiB の半分）。エントリは `round((w1[lo]+w1[hi]) / s_a1)`。
  - `a1` は ReLU 後 i16（0..a_top）。scale は層 1 の最悪値の bound（`b1 + Σ_cell max_lvl max(w1,0)` と
    負側の最大 = 66.66）から。f32 を経由せず LUT 8 行の i16 加算だけで `a1` が得られる。
  - `w2` は行ごとの scale で量子化。128 項の積和は i32 レーンに蓄積し、和が i32 を超える設定は
    8 レーンを i64 に広げて水平加算（`wide_reduce`、`@Vector(8, i32)` → `@Vector(8, i64)`）。
  - b1/b2/w3/b3 と corner はそのまま f32。`nn.Value.hook` で探索から呼べる。
- `bench-int8` の実測（1024 盤の greedy ゲーム盤面、1024 盤を巡回する 40 万回の leaf。spread は
  添字を混合して LUT をキャッシュに載せない条件の ns/call）:

| mode | a bits / w2 bits | mean \|dV\| | max \|dV\| | greedy 一致 | spread ns/call |
| --- | ---: | ---: | ---: | ---: | ---: |
| f32 pair LUT（現行） | — | — | — | — | 236 |
| a15_w9 | 15/9 | 0.0202 | 0.084 | 96.5% | 168 (1.41x) |
| a15_w11 | 15/11 | 0.0046 | 0.051 | 98.3% | 186 (1.27x) |
| a14_w12 | 14/12 | 0.0078 | 0.119 | 96.7% | 200 |
| a13_w13 | 13/13 | 0.0155 | 0.152 | 92.7% | 186 |
| a11_w13 | 11/13 | 0.0477 | 0.401 | 80.6% | 171 |
| a8_w16 | 8/16 | 1.328 | 7.38 | 50.8% | 168 |
| a8_w8 | 8/8 | 1.384 | 7.31 | 51.2% | 168 |

  - **pure int8（a1 8 bit）は不採用**: 実測 a1 の最大は 6.6 だが bound 66.7 を scale に使う global 量子化では
    刻み 0.52 で粗すぎ、V 誤差平均 1.3（1-ply の手が半分変わる）。`#425` の結論と同じ。
  - 16 bit は `a15_w11` が最良: 平均 0.0046・最大 0.051（V は数十の桁）で 1.27x。
- 探索への効き（`a15_w11`、同梱 net、`root_pool_enabled=false`、ValueCache を毎回 clear、1024 states =
  f32 の 2-ply 実ゲームから 5 手ごとに採取）:
  - 手の一致: `deep` **1000/1024 (97.66%)**（空き ≤2 の tail 292/295 = 98.98%）、
    `e4_rec_all_norm` **1001/1024 (97.75%)**（tail 293/295 = 99.32%）。
  - move 時間比 quant/f32: `deep` **0.847**（286.3 vs 338.1 ms）、`e4_rec_all_norm` **0.822**
    （2439.7 vs 2969.6 ms）。leaf 数は両側同一（970,998 / 9,209,354）で、
    1 leaf あたり 294.8 vs 348.1 ns / 264.9 vs 322.5 ns。
  - 注意: ValueCache をクリアせずに測ると quant 側が f32 のキャッシュ値を引き、root pool は
    worker ごとの cache を持つので同じく汚染される → 「3x 速い・99.9% 一致」という嘘の数字が出た。
    測る時は root pool off + 毎回 clear。
- 判定: **int8 は不採用、i16 量子化リーフは計測上は有効（leaf 1.27x、search 1.15〜1.18x、近似精度
  0.005）だが採用は保留**。2.3% の手が変わるため、既定へ入れるには (1) solver / wasm の f32 leaf を
  置き換える（pair LUT 1 MiB → i16 LUT 512 KiB で wasm 線形メモリも約 -0.5 MiB）、(2) pairrow での
  full-game 非劣化確認が必要。今回は bench と試作モジュールのみ残す（既定経路・同梱 net は不変）。

### 2026-12-28（採用）: 量子化 i16 リーフを既定に — `-Dnn-qleaf`（既定 true）

前節の試作を出荷経路へ入れた。`build.zig` の `-Dnn-qleaf`（既定 **true**）で、f32 探索の葉が
`qleaf` の量子化リーフ（i16 pair LUT + i16/i16→i32 dot、a15_w11）になる。

- 接続:
  - `solver.nnValue()`（native CLI / HTTP / wasm）: `-Dnn-f32` かつ `qleaf.enabled` のとき
    `.hook`（`qleaf.QuantLeaf` の関数ポインタ variant）を返す。スレッドごとに `QuantLeaf` の
    小さい構造体を持ち、512 KiB の i16 LUT は `installStatic` がアトミックに 1 度だけ埋めて共有。
    qleaf 有効時は f32 の pair LUT（1 MiB）を install しない。
  - `nn_main`: eval 行（`eval_value`）も `qleaf.enabled` で `.hook` になる（`GAME2048_EVAL_QLEAF=0`
    で従来の f32 葉に固定）。`pairw` の B 側も qleaf 有効時は同じ量子化葉を組む（`pairesn` は両側 f32 のまま）。
  - 新 variant `pairq`: A = f32 pair-LUT 葉、B = 量子化葉、同じ net・同じ spawn tape、arg 11 に
    任意の `nn.Mode` 名（既定 `deep`）。葉の A/B 検証用。
- 検証: `pairq`（同一 net・同一 spawn tape、B−A の score 差、未使用 seed）:
  - `deep`: seed 400000、**400 ペアで −1,036 ± 1,866**（better 195 / worse 193）。
  - `e4_rec_all_norm`（同梱既定）: seed 401000 64 ペア **+1,239 ± 5,434**（31/33）、
    seed 402000 256 ペア **−605 ± 2,660**（125/127）、pooled 320 ペア **−237 ± 2,389**。
  - いずれも統計的に中立（95%CI はおおむね ±4〜5k 以内）。
- eval 行（同梱 net、seed 9000、20 局）: qleaf 1-ply **84,664.8** / 2-ply **163,138.0**
  （reach8192 20/20）、f32 は 86,873.6 / 163,695.2（前日）。2-ply eval の wall は 12.7 → 8.7 s
  （ホスト負荷込みの参考値）。
- wasm（同日、ReleaseFast、V8）:
  - `game2048.wasm` **891,915 B**（f32: 888,440 B、+3.5 KiB）。起動時線形メモリ
    **5,636,096 B**（f32: 6,160,384 B、**−524,288 B = −0.5 MiB**：pair LUT 1 MiB が i16 LUT 512 KiB に置換）。
  - `wasm-nn-bench.mjs nn2e4r --games 2 --seed 9000 --cap 12000`: **3.41 ms/move mean**
    （median 0.91, p95 14.2, max 37.9）、f32 は 5.45 ms/move（1.35 / 21.9 / 60.8）。
    遊んだ手数は 12,452 vs 13,964（手が ~2% 変わるため）。
- golden 再録（`zig build test-solver` slow、`goldenPlay` 20240601）:
  - `nn`: score 80,372 / 4096 / 3,709 moves / checksum 16448821382442986504（旧 164,972 / 8192 / 6,917）。
  - `nn2`: score 158,412 / 8192 / 6,605 moves / checksum 17842262152338720440（旧 144,252 / 8192 / 5,835）。
    どちらも determinism pin で強さの pin ではない。
- テスト: `test-nn` 220/220、`test-nn-main` 93/93、`test-solver`（fast + slow golden）、`test-int8`、
  wasm-smoke / wasm-root.test / wasm-sequence (nn2e4rn) / search-workers.test 通過。
- 戻し方: `-Dnn-qleaf=false`（solver / wasm / nn_main が f32 pair-LUT 葉に戻る）。

### 2027-01-01: 2026-12-28 の 5 コミットを main に push・gh-pages デプロイ

- `deeper-search` に積んだ 5 コミット（`816dd73` pair LUT owner 修正、`cba0bfc` oracle probe、
  `4b3766a` qleaf 既定化、`d5350fd` docs、`c1ab082` autoresearch notes）を `origin/main`
  （`69f3165`）へ fast-forward push（`c1ab082`）。
- `scripts/deploy-pages.sh` で gh-pages デプロイ: `game2048.wasm` **891,915 B**（前回 885,415 B）、
  同梱方針 7 つ（nn2 nn3 nn3e nn2e3 nn2e4 nn2e4r nn2e4rn）。本番 `game2048.wasm` の sha256
  `ee20be75f05183e53d459657cce7d670499e27e1555c605f20ec5dd9d2069160` がローカルビルドと一致、
  Pages status `built`、`index.html` の `DEFAULT_POLICY = "nn2e4rn"`。
- 起動時線形メモリ **5.64 MB**（f32 葉の 6.16 MB から −0.5 MiB）、V8 `nn2e4r` 3.41 ms/move
  （同日の f32 葉 5.45 ms/move）。
- 追記: row 78 追加後（`092fb7c`）にも再デプロイ。wasm **892,013 B**、sha256
  `05a1cd52b3b7e566765e6f92e86c7f6b0178775eec6fc5494594978d28fa2950` が本番と一致。

## 2027-01-01: 途中盤面からの paired 評価（`pairrow` の pool 開始）

- 動機: full-game の paired 評価は 64 ペアで約 13 分・se ±4〜7k で、±1k 級の差を測るには何十ブロックも要る。
  リポジトリに置いてある pool（`.auto/pools/risk-v2.dmp` など、2048/4096/8192 級の途中盤面の dump）から
  A/B を同じ盤面・同じ spawn tape で打てば、ゲームが短く分散も小さいので安く測れるはず。
- 実装:
  - `nn.playTapedWithStatsValueOpts` が `Options.start_board` / `start_score` を尊重するようにした
    （`start_board` のときは開幕 2 spawn を tape から引かず、その盤面から tail を打つ）。
  - `pairrow` に任意引数 13/14 = pool パス と rung tile を追加（`maxArgs(pairrow)=15`）。
    ペア `i` は `boards[i % found]` から開始し、A/B は同一盤面・同一 tape。
    使い方: `nn 0 <per_range> <seed> 0 <ranges> pairrow 30 <weights> 1 - <rowA> <rowB> <pool.dmp> <rung>`
  - `Options.start_board` の開幕 spawn なしの tape 記録/再生が一致するテストを nn.zig に追加。
- 実測（同梱 net、`GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4 GAME2048_PAIR_THREADS=4`）:
  - A/A 対照（row 2 vs row 2、rung 4096、4 ペア、seed 500000）: **diff 0.0 ± 0.0**（2.1 s）。
  - row 2 (`deep`) vs row 77 (`e4_rec_all_norm`)、rung 4096、32 ペア、seed 500000:
    **+17,384 ± 5,829**（better 25 / worse 7、154 s）。tail avg 109,501 vs 126,885、
    reach8192 30/32 vs 32/32、leaves/move 723 vs 10,334。1 ペア ~4.8 s wall（4 並列）で full-game の 3〜4 倍安い。
  - row 60 (`phase_e4`) vs row 74 (`e4_rec`)、rung 4096、32 ペア、seed 501000: **+5,051 ± 9,199**
    （better 17 / worse 15、217 s）。leaves/move 11,498 vs 5,481、ms/move 3.56 vs 1.75 —
    full-game で言う「e4_rec は phase_e4 と互角で約 2 倍速い」が tail の pool でもそのまま出る。
  - 判定: 計器として機能。full-game の代替ではない（pool 依存の交互作用は残る）が、探索/V の差の screening と
    端末 tail の検証を短時間で回せる。

### 2027-01-01: pool-start screen — 4-ply 帯を 3 空きまで広げた row 78（`e4_rec_all_norm3`）

- 題材: 既定 row 77（`e4_rec_all_norm`: 2-ply ≥3 空き + 4-ply ≤2 空き、cutoff 1.2e-3・recover・
  normalize）の 4-ply 帯を ≤3 空きに広げた `Mode.e4_rec_all_norm3` を eval row 78 として追加
  （2-ply は ≥4 空き）。旧 row 76 の「3 空きにも 4-ply 回収」の正規化版で、qleaf で空いた予算を
  深さに再投資できるかの確認。
- 実測（同梱 net、`risk-v2.dmp` rung 4096、32 ペア、seed 502000、4 pair threads、row 77 vs row 78）:
  - **+4,883 ± 9,210**（better 18 / worse 13、elapsed 402 s）。
  - tail avg 121,118.5 → 126,001.0、reach8192 31/32 → 31/32（16384 1/32 → 2/32）、
    leaves/move 10,337.5 → 17,317.8（**1.68x**）、ms/move 3.62 → 6.00（1.66x）。
- 判定: 点推定は正だが 32 ペアでは有意でない（t≈0.53）。コスト 1.68x は旧予算（row74 比 ≤2.0x）を
  超え（row77 の 1.85x × 1.68 ≈ 3.1x）、qleaf で速くなった wasm でも nn2e4r 換算 ~5.7 ms/move で
  旧 f32 既定並みの体感に戻る。**採用しない**（row 78 は opt-in の計測用に残す）。
- 所感: pool-start 計器なら 32 ペア 6.7 分でこの規模の候補を測れる（full-game 64 ペア 13 分比）。
  ただし 3 空き帯の差は小さく、確定にはまだ数十ブロック相当が要る。

### 2027-01-01（追試）: pool-start で row 74 vs row 77

- `risk-v2.dmp` rung 4096、16 ペア、seed 505000、row 74 (`e4_rec`) vs row 77 (`e4_rec_all_norm`):
  **−278.5 ± 2,496.7**（better 8 / worse 8、elapsed 777 s）。tail avg 124,948.0 vs 124,669.5、
  reach8192 16/16 同数、leaves/move 5,507.6 vs 10,229.1（1.86x）、ms/move 12.82 vs 23.88。
- full-game K=46 pooled の +936 ± 706（中立）と同じく pool-start でも検出できる差はなく、row 77 の
  正規化 cutoff は tail pool でも中立という整合的な結果。
- 注: 同日ホスト負荷が高く（load 6〜8）、この 16 ペアは 12.9 分かかった（通常なら 2 分前後）。
- 中断メモ: 3 空き帯だけ cutoff 1e-2 に緩めた `e4_rec_all_norm3c10`（row 79）を試そうとしたが、
  3 段の Phase 表 + Mode/row 追加で ReleaseFast のコンパイルが 9 分超に膨張したため中断・撤回
  （Mode 追加は 2m 台に収まっていた）。3 空き帯の候補は row 78 の 1 本だけを残す。
