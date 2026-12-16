# Ideas backlog

**Live campaign (2026-12-02 14:00+): the browser's per-move wall clock** — metric `wasm_ms_per_move`
(lower), measured by `.auto/measure.sh`. Target: the ~100 ms autoplay budget. Status: **met with room**
(431.6 -> 12.0 ms/move on the fixed board list under node; 33.5 ms/move for a whole game in Chromium,
score identical at 142,928). Details and the reproduction recipe: docs/solver-history.md
"同梱 wasm の nn3e を 431.6 → 33.5 ms/手にした".
- The four wins, in order of size: f64 leaves in the wasm build instead of f32 (4.8x),
  native-sized value/node caches (5.4x), simd128 + bulk_memory target features (5%).
- The cache frontier is measured, do not re-walk it blindly: 1<<17/1<<15 = 14.0 ms, 1<<16/1<<14 = 12.0,
  1<<15/1<<13 = 18.2. Bigger tables lose because the node table is cleared every move (786 KB at
  1<<14) and stops fitting L2. A lazy epoch instead of `clear()` is worth ~0.7% — not worth the code.
- Noise protocol: the metric is load-sensitive (unlike the score). Same code, same box, measured
  12.0 quiet and 13.7 with a `zig build` running alongside. Check `uptime` first; treat <2 ms as noise;
  `METRIC wasm_min_ms` (min per board) is the load-robust twin.
- Left, if someone wants the last 20%: the <=2-empty band is 21 ms of the 12 ms mean (4-ply), and moving
  it means changing the move (blocked by the 64-board golden and by #135's phase_h4w -1,286). A cheaper
  leaf eval (int8 dots with simd128) is the only untouched axis, and it changes the net's values too.

## Previous campaign (score), closed 2026-12-02: 161.4k shipped, no lever left

Campaign objective: raise the *average score* of the shipped policy. Shipped = `nn3e` = `nn.Mode.phase_h4`
(solver.zig:233), eval row 8. Reference rows: 15 = deep3 (157,198.6 on blocks 5000..5220), 8 = h4
(161,150.8 there, 159,953.3 on 6000..6220, 161.9k on the 9000/9700 holdout, 14,065 leaves/move, ~3.2 ms/move).

## What the noise floor allows
- 100 games -> se 2.1k; 240 games (12 blocks) -> se ~1.5k; paired per-block diffs -> honest t.
  Adoption bar >= 4% (h4's own +2.5% never cleared it; it ships as a product trade, not a measured win).
- 5 blocks 9000..9080 are CONTAMINATED for depth comparisons (block 9060 = h4 142,877.8, an outlier):
  deeper policies look +3-4k better there and it does not reproduce. Screen on 12 blocks, 5000+/6000+.
- Scores are deterministic and load-immune; only ms/move depends on load. Build once before a wave
  (concurrent `zig build` serializes on the cache lock). Never run two suites at once (suite.sh now
  uses per-run log dirs because an `rm -rf` deleted 5 h of logs).
- h4 per-block sd is 11,057 (deep3 4,707): +3k from 4-ply would need 54 blocks at t=2.

## No score lever is left open — the rerank lead is closed too
**Tail rerank / survival predictor: closed by measurement (#380, 2026-12-02).** The endgame probe
(`skill` mode, 36 positions on seeds 9000-9005, 6 shared spawn tapes per position, <=4 empties, max 8192)
puts a hard ceiling on any direction ranker: pick == measured best 7/36 (chance 0.28), unbiased split-half
oracle gain -757 +- 1,750, and V's own rank agrees with the measured rank at only +0.094. The 11,231
spread across directions is tape noise, not signal (per-position sample se 6,656; in 3 of 6 tapes all four
directions converged to the same final score). A learned tail predictor cannot beat an oracle that is
worth 0, so do not spend the 5-6 h of label generation. Details: docs/solver-history.md
"終盤の上界".

Unrelated observation, deliberately not chased: `v_after` at move 0 is ~66.8 for every game while those
games finish at 132k-177k, so the net's absolute scale is ~2.2x small (reward_scale is 1000 at
nn.zig:33). TD(0) forces V(s)=E[r+V(s')], so this is value lag behind a moving behavior policy, and it
costs nothing in search: the reward terms are 10-100 points against 1-4k V differences.

## Wasm latency campaign — two dead ends found after the 12.0 ms result
**NodeCache epoch instead of a memset: no gain (do not retry).** `clear()` memsets 786 KB per move at
1<<14, so I replaced it with a per-slot `stamp: [capacity]u8` + `epoch: u8` and an increment in `clear`
(identical results: the 64-board goldens still pass). A/B on the same box, alternating builds:
epoch 14.4 / 13.9 ms, base 14.0 / 14.3 ms. The stamp lookup costs as much as the memset saved — the
table is written once per move and the memset runs on memory that is about to be paged in anyway.
**f32 leaves in the wasm were already the tuned path.** The 4.8x f32 penalty is NOT an untuned
accumulator: `forwardLeafF32` is `layer1LeafF32` + `layer2LeafF32` (four independent accumulators,
batched second layer), the same shape as the f64 leaf. So `-Dnn-f32` staying slow in V8 is a codegen or
denormal-handling property of wasm f32, not a fixable loop. Do not spend another build on it.

Remaining levers all need a redesign, in order of expected value:
1. **Batched leaves** — the search never evaluates two boards at once; packing two leaves into the four
   f64 lanes (two boards x two columns) is the classic NNUE batch and is the only path to ~2x on the
   leaf, which is most of the remaining time. Multi-hour change to the leaf/cache layout.
2. **int8 weights with the simd128 dot** — 4x narrower than f64, but every value moves, so it needs the
   full 240-game score gate and a re-tune, not a speed-only experiment.
3. The <=2-empty band (23 ms/move, the most expensive band) can only be cut by changing moves, and
   #135's `phase_h4w` (-1,286) says the cheap variants lose strength.

## Closed by measurement — do not retry without a changed assumption
- Depth: h4 is the peak. h5z -1,167 vs h4, h5n +693 (9 blk) at 2.5x cost, h5 (5-ply <=2) only won on the
  contaminated block, h4w -1,286, h4b +575.7 (t=0.25, 1.80x), h4f -3,361, h3 -2,907, h2/h1, cut
  1e-3/0.02/0.05, recover-1-ply, deep4 whole tree, spawn sampling K=2/3/4/6, stratified cells, iterative
  deepening, rerank, risk weight, pad_margin tie deepening (run 161: -4,991.9, t=-2.78 — the margin fires
  every move, it is not a filter).
- Measurement rule learned from #356 (docs/solver-history.md:2608): at a fixed move count the search
  value ranks the realized outcome at 130/230 = 0.57 and depth changes values by 0.002, i.e. V is nearly a
  function of move count. Any "more depth" or "small leaf term" change is structurally inside the noise.
- Corner discipline (#379): **closed by a counterfactual probe, without the sweep.** On the same board,
  with the largest tile NOT in a corner, moving it into a corner costs -4.0 units = -1,000 points and
  moving it to an edge costs -4.2; corner-vs-edge is -1,026 points at 27/51 = a coin flip. V prices the
  max tile staying where its ladder expects it, not the corner itself, so `corner_weight` would
  double-count. Rows 33/34 and 38-40 stay unmeasured on purpose. Details: docs/solver-history.md
  "V は隅ではなく構造を評価している".
- Net representation: conv 50k = 35,999 vs MLP control 96,820.4; transpose leaf -39.6k; `td1t` -4,515;
  2-net leaf mean -14,888.1; warm growth 128/32 -> 160/40 `--dup` + 30k polish = -4,165.6; fresh `h1=160`
  diverged. Note: zero-padded units are permanently dead under plain ReLU (act'(0)=0, nn.zig:44-47/58).
- Reward: `expspawn` (expected-value spawn target) 300k diverges at lr 0.001 and at 0.0005 finishes
  stable but -71,597.8 with polish; shaping/potential (#148 irrelevant, #150 correction -5,332), step
  bonus +2,098 n.s.
- Recipe (13 rounds pinned): lr 0.003 peak, 300k games, seed 1, `par` sqrt(8), 60k polish at 3e-4 ->
  4-seed sum 584,697.0 / benchmark 150,747.2. More games, stretched/fixed lr, seed lotteries, longer
  polish, anneal tails, `adam`, `tnet`, `nstep`, `lam`/`rlam`, `mstd`, `oi`, buffers — all lost.
- Global features `-Dfeat` 0/1/6; `sym`/`symbatch`/`sym_leaf`; SWA and weight averaging; distillation
  (`d2`/`d3`/`dson`/`dist`).

## Open, cheap, non-score
- `ranking.json` regeneration: **dropped, not deferred.** `nn3e` is deliberately `ranked = false`
  (solver.zig:155) because a 4-ply row is too heavy for the UI table, and the hand-written
  `score = "平均 161,000 点"` there agrees with the four measured suites (≈161.4k), so there is nothing
  stale to fix. The other rows were regenerated (`zig build ranking -Doptimize=ReleaseFast -- 5 20 1000`,
  seed 1000, ~5 min per the last doc entry at solver-history.md:649) and their numbers are not the
  campaign's business.
- Product time budget: h4 endgame 4-ply is 10.03 ms/move native on a loaded box, ~3.2 ms/move quiet.
  `wasm.policies` ships nn2/nn3/nn3e; nn3e is the only one with an EMPTY `policy_info.speed`, so the page
  shows its score and no time. Measured on the shipped wasm under node's V8 (another engine than the
  page's, and ~2x slower for nn2: 20 ms here vs 9-14 ms in the doc): **~480-490 ms/move through the
  midgame**, i.e. the web endgame is ~0.4-0.5 s per move, which is the number the page should carry.
- `docs/solver-history.md` still lacks the #137-#150 append and an nn3e correction on the old +4,945 note.

## Training-efficiency campaign (2026-12): plateau notes
- Accepted: 3,250 games, riskmix40, batch 6, merged scale 2, `-Dnn-simd`, 7,009,245 moves / ~12 s,
  produced model equal to the serial 3.5k/40% model on two independent 160-game holdouts.
- Closed (do not retry without a changed bootstrap/merge design): batch 7/8 at any scale (1, 2,
  2.3 step-compensated) — first holdout passes, second independent holdout loses reach8192 by
  8-11 games; riskmix 41-50% (score or reach4096 cliff); 3,000/3,125-game budgets; scale 1.5/1.8/4;
  lr 0.00025/0.00035/0.0004; train seed 2; deeper-empty filters on risk draws; risk bucket weights.
- Untried and plausible only with a new mechanism: shallow (pre-2048) reachable checkpoints as a
  minority start class (needs a dump class below the current `dump_min_tile = 4096`); merging a
  batch in two half-steps so staleness never exceeds ~3 games while threads still run 6-8 games.

## Batch 8 は scale を変えても不可 (2026-12-03 決定)

- start mix 変更後に step 数補正 scale 2.3 で再試行 → wall 11.2 s vs 12.9 s だが moves +3.5%、
  かつ生成 model が探索破綻（1 game > 10 min、control は 160 games 96 s）。
- batch 6 / scale 2 が上限。batch 7/8 は scale 1, √8, 2.3 のいずれでも同じ機構で壊れるので、
  「もっと並列」は closed。残るのは merge 設計自体を変える（半分割・非同期）案だけだが、
  等重み merge は半分割と代数的に同一なので、実際には closed。
- moves は交絡指標: 深い開始を増やすと quality は上がるが moves も増える。効率の主張は必ず
  holdout の score / reach4096 / reach8192 とセットで出す。

## Mission split (#408) — 2026-12-04, closed: does not help
Six paired control/candidate screens, candidate = 2 value nets split by "tile being built"
(`missionOf` = one level above the highest level with two copies, boundary 32), control = the same
recipe on the shared net. Same pool, same 3,250/6,500/13,000-game budget per run, same 80-game 2-ply eval:
| pool | games | tape | shared | mission | delta |
| v1 (shipped-weight dump) | 3,250 | 29000 | 144,012.5 | 143,435.5 | -577 |
| v1 | 6,500 | 29000 | 148,024.7 | 154,459.5 | +6,435 |
| v1 | 13,000 | 29000 | 143,457.6 | 147,867.9 | +4,410 |
| v1 | 6,500 | 29500 | 147,115.9 | 146,127.3 | -989 |
| v2 (6,500-game model dump) | 3,250 | 29000 | 150,598.9 | 140,508.9 | -10,090 |
| v3 (150.6k model dump) | 3,250 | 29000 | 149,485.3 | 141,560.5 | -7,925 |
| v2 | 3,250 | 29500 | 152,531.2 | 147,145.9 | -5,385 |
Lesson: with a good start pool the split loses 5-10k and `reach8192` drops (72/80 vs 75-80/80) on both
tapes — the shared net uses the cross-mission value signal that the split throws away. The v1-pool gains
at 6,500/13,000 games did not reproduce on an unseen tape, so they were tape noise. Also costs 2x eval
(0.22-0.23 vs 0.10-0.12 ms/move: the mission selector scans the board once per leaf). Keep the code as an
opt-in variant only.

## Expert iteration on the start pool — the real lever found today
The dumps had been lost; regenerating them from the shipped weights reproduced only 144.0k where the same
3,250-game recipe had recorded 154,711.6 in the earlier session, i.e. the recorded best is not reproducible
from shipped weights. Rebuilding the deep afterstate pool from a trained model instead:
- round 1 (dump from the 6,500-game shared net): shared 150,598.9 (+6.6k), fresh tape 29500: 152,531.2
- round 2 (dump from the 150.6k model): 149,485.3 (-1.1k) — saturates after one round
Reliable gain in one round, then flat; the follow-on shallow pool rebuilt from the same model was neutral.

## Difficulty split (#412, second axis) — closed: much worse
Same code, `GAME2048_SPLIT=depth GAME2048_SPLIT_LEVEL=4096` (max tile >= 4096 ⇒ net 1). Steps 46.7%/53.3%,
mean |err| 0.164 vs 0.236, crossings monotone (0->1 = 115 per 200 games, 1->0 = 0).
Paired screen, pool v2, 3,250 games, tape 29000: shared 150,598.9 vs depth split 127,530.8 (-23k),
reach4096 79/80 -> 75/80, reach8192 75/80 -> 65/80.
Lesson: an absolute-depth split breaks value continuity along one game (the deep net never sees the
approach, and each net's TD target is bootstrapped into the other's value scale) — the same failure the
6-way max-tile split showed, now reproduced with 2 nets and a balanced step split. Splitting the value
function is not where the strength is at this budget; both axes are negative, the build axis only mildly
(-5..-10k) because its nets stay near the same value scale.

## Additive residual deep expert (#413) — closed: diverges
`GAME2048_SPLIT=residual`, same 3,250-game screen: holdout 5,079.4 vs shared 144,012.5, reach 0/80 both,
dead<2048 79/80 — the value function explodes. Isolated: the seeded state is correct (1-game training run
still scores 137,144 vs the shipped net's 137,266, reach8192 33/40 vs 36/40), so it is the training that
diverges, not the init or the eval path.
Mechanism: the residual net starts at output exactly zero (only w3/b3 zeroed — zeroing the whole net kills
the ReLU hidden units, whose gradient is `w3 * delta`). That net's h2 activations are the mature net's,
so its output-layer step is `lr * h2 * delta` with a large h2; the bootstrap `target = reward + V(next)`
contains the residual itself, so the term grows monotonically (all-positive weights) instead of settling.
An unconstrained additive head on a TD target that references its own output is a positive feedback loop.
Cost too: 0.30-0.34 ms/move vs 0.09 (3.7x, not 2x) because every deep leaf loads and evaluates both nets.

## Gated mixture (#414) — closed: stable, still worse
`GAME2048_SPLIT=mixture`, alpha 0.5, same 3,250-game screen, v1 pool: holdout 128,017.2 vs control
144,012.5 (-16k), reach4096 69/80 vs 79/80, dead<2048 7/80, 0.19 ms/move.
The convex blend does not diverge (bounded by the two nets), but the deep expert sees only the deep half
while the base net's deep output is only weighted 0.5, so the deep half is worse than either a shared net
or a hard split. Code on branch `experiment/value-split`.

## Soup of two fine-tunes (#415) — closed: worse
`pairesn`: A = riskmix 3,250 games on pool v2 (150,598.9), B = the mean of A and A's sibling trained with
train_seed 2 (148,744.2 on its own). Paired 80 games: **mean diff -8,329.0 +- 4,935.5** (better 35, worse 45).
Two runs that fine-tune the same shipped weights along different data paths do not average into a better
value function (the net is piecewise linear; the mean of two nets is not the mean of two policies).

## Where the strength actually is
1. Pool bootstrap (expert iteration): dump the deep afterstates from the *current best* model instead of
   the shipped weights -> +6.6k on one tape, +5.4k on a fresh tape (150,598.9 / 152,531.2 vs 144,012.5 /
   147,115.9). Saturated by round 2.
2. Not splitting the value function: three split designs (build axis, depth axis, mixture) all lose by
   5-23k on the same budget. The shared net exploits the cross-region value signal the split discards.
Reproducible best today: **150,598.9** on the 80-game tape 29000 (the recorded 154,711.6 of #407 cannot be
reproduced: its dumps are gone and a fresh shipped-weight dump only reaches 144.0k).

## #415: the pool's concentration is the lever, not its diversity (closed)
Recording the deep pool with `GAME2048_DUMP_STRIDE=32` (one afterstate in 32, so the 49,367 slots span
all 1,000 games instead of the first ~500) scored 142,320.6 against 150,598.9 at the same budget:
reach8192 69/80 vs 75/80. Do not chase pool diversity — the adopted pool's value comes from covering a
narrow, consistent region of board space, and spreading the sample over the run's full play adds
variance and pulls the start distribution away from that region. Also: a 13,000-game teacher (#414)
gave a narrower-but-worse pool (148,113.9 on the v1 pool, still below the v2 baseline), so the pool
bootstrap has exactly one useful round: from the current best model, first-`dump_cap` in training order.
`GAME2048_DUMP_STRIDE` was removed with the revert; the finding is what matters.

## #419: the pool's play distribution is not the lever either (closed)
A balanced pool recorded under 2-ply self-play (`riskdump2`, 100 games / 593,649 moves, 65,535 kept,
345,022 dropped so all three buckets filled) scored 147,547.8 vs 150,598.9, reach8192 72/80 vs 75/80.
Warm starts want deep afterstates from 1-ply greedy play — the same distribution the adopted v2 pool has —
not the boards the 2-ply evaluation visits. `riskdump2` stays in the tree as a cheap pool recorder (4.7 s
per game at `-Dnn-simd`) for anyone who wants to retest it with a different recipe.

## #420: the 3,250-game budget is the curve's peak, not a stepping stone (closed)
Same recipe and pool at 6,500 games scored 143,287.3 vs 150,598.9 at 3,250 (reach8192 71/80 vs 75/80,
13,185,905 moves / 27.7 s). With the v1 pool the budget curve was rising (144.0k -> 148.0k), so this
is a property of the *good* pool: from v2 the online phase is finished at 3,250 games and the extra
games move the net away from it. Do not raise the budget on it; the lr schedule (linear to 0.1x over
the run) is what makes the extra region destructive.

## #422: an 80-game holdout cannot resolve this recipe (methodology, adopted)
The score-vs-games curve of one run on one tape: shipped 136,562.3, 750 games 135,097.1, 1,500 143,286.5,
2,250 145,969.8, 3,000 141,033.3, 3,250 150,598.9 (80 games, tape 29000). Neighbouring checkpoints of the
same trajectory differ by ~5k, so every 3-9k A/B verdict recorded on 80 games was inside the noise band.
Re-measured at 320 games (seeds 29000..29319, stderr ~1.9k) the mid-depth 30-vs-40 verdict FLIPPED:
30% 146,612.4 vs 40% 148,615.2 (80 games had said 150,598.9 vs 144,266.9). The screen now defaults to
`EVAL_RANGES=8` (320 games, ~205 s per arm) and per-arm knobs (`CONTROL_SHARE` etc.).
Also: the tape prefix matters — the first 80 games read ~4k higher than the full 320, so absolute scores
from different holdout widths are not comparable.

## Decision-grade state (320-game holdout, seeds 29000..29319, stderr ~1.4-2.1k)
- shipped `ai/solver/nn_weights.bin`: **137,078.3**, reach8192 273/320
- adopted recipe (3,250 games, batch 6, SHARE 30, lr 3e-4, seed 1, pool v2): **146,612.4**, reach8192 286/320
  => fine-tuning is worth +9.5k / +13 games, the only change in this campaign that is real at power.
- pool v1 instead of v2: 148,003.5 (the "pool bootstrap" gain was noise)
- four-seed weight soup: 148,342.0 on tape 29000 but 146,205.9 vs 146,308.3 on tape 29320 = tie at 4x cost
- SHARE 40: 148,615.2 vs 146,612.4 = tie, ~2% fewer moves
- lr annealed to zero (`GAME2048_LR_END=0`): 142,618.5, reach8192 272/320 => the residual tail lr is load-bearing, do not anneal out
- everything else measured this session (pool from 13k teacher, 2-ply pool, stride-thinned pool, Adam 1e-4/3e-4,
  6,500 games, hard split build/depth, additive residual, gated mixture, SWA) is a real loss or a tie.
## Open directions with a plausible >4k effect
- none identified in the fine-tune axis; all remaining knobs move the score by less than two standard errors.
  A genuinely larger lever would have to change the target (n-step / lambda), the search used to generate the
  training games, or the network capacity — all three are closed in docs/solver-history.md for other reasons.

## #430: mid-depth start share 50% is the first replicated gain (adopted)
320-game holdout, both arms identical except the share: 30% 146,612.4 (reach8192 286/320, 6,565,392 moves)
vs 50% **148,786.5** (reach8192 **299/320**, 6,290,155 moves, -4.2% moves). Replicated on a fresh tape
(seeds 29320..29639): 146,308.3 / 281 vs **148,569.6** / 295, i.e. +2.26k and +14 games of reach8192.
The 30-vs-40 comparison had been a tie (146,612 vs 148,615) because 40% is on the way to 50%, not a peak.
Control for future screens is now share 50; probe 60/70 before assuming 50 is the peak.

## #431: share 60% turns over — 50% is the peak
60%: 147,153.0 with reach8192 282/320, against 50%'s 148,786.5 / 299 at the same 3,250 games and 4% fewer
moves still. The onset of the deep tail is what the recipe needs, but only half of it; do not push further
without a new reason (the peak is inside 45-55%, and the reach drop at 60 is decisive, not a noise flip).

## #433: at share 50 the risk restart share must not be lowered
Risk 30% (openings back to 20% of games): 145,168.2, reach8192 286/320 vs 299 for risk 40%. The trend is
the same as the share sweep — the batch wants *more* deep starts, not more openings — so probe 50%, not 30%.

## #434: risk restart 50% is a compute-cheaper tie, not a strength gain
148,231.2 with reach8192 288/320 and 5,509,767 moves (-12.4%) vs 148,786.5 / 299 / 6,290,155 at 40%.
Score is inside noise and the reach guardrail fails, so 40% stays; useful only if wall-clock becomes the
hard constraint, where it buys ~12% of the training budget for one game of reach.

## #432-435: re-tuning the recipe around the new share-50 mix
| knob | result (320-game holdout) | verdict |
| games 4,000 vs 3,250 | 146,125.9, reach8192 290 vs 299 | closed, budget peak stays 3,250 |
| risk restart 30% | 145,168.2, 286 | closed, more deep starts wanted |
| risk restart 50% | 148,231.2, 288, -12.4% moves | tie in score, loses reach -> 40% stays |
| lr 4e-4 | 144,775.4, 291 | closed |
The whole neighbourhood of the adopted point is now measured at decision power; only the mid-depth share
(moved 30 -> 50) is a real gain, so further tuning must change a mechanism, not a knob.

## #436: the share gain is quantity of mid-depth starts, not their depth
Widened band (512..4096 / 6..8 empties, pool re-dumped from the shipped model): 147,404.7, reach8192
288 vs 299, and slower (14.3 s vs 12.2 s) because a deeper start makes a longer game. So the 512..2048 /
9..13-empties class is the *cheap* part of the shortcut: what share 50 buys is more of those starts, and
every step deeper pays compute without paying score. The `GAME2048_MID_TILE`/`MID_EMPTIES` knobs stay as
a documented experiment surface with the measured defaults.

## #437: arg 7 (replay_k) is a dead knob under the restart mix
replay_k 50 vs 30 produced a bit-identical result (148,786.5, 6,290,155 moves, 1 fewer dead game aside).
So the restart-stepped trainer ignores replay entirely — do not spend runs on it, and do not trust argv
slots to be honoured by every variant family (same trap as train_seed in arg 5, #424).

## Next mechanism (needs a refactor, not a knob)
`trainGameStepped` (the only path with replay) starts every game from `GameState.gameStart`, so replay is
invisible to the mix family; `trainGameNStep` is the only n-step path and it ignores the mix as well.
The next real step for credit assignment is an n-step window *inside* `trainGamePerMove` (which owns
`trainingStartState`), i.e. reuse `NStepWindow` there — a refactor of the pending-update cadence, with the
`trainGameStepped` invariants (bit-identical TD(0) when n=1) as the test contract.

## #438: n-step inside the mix trainer loses reach badly
n=4 in `trainGamePerMove`: 138,073.2, reach8192 266/320, avg moves 5,762 (control 6,194), 8.6 s vs 11.8 s.
The reward here is a merge delta, i.e. dense, so a longer return does not fix credit assignment — it only
makes each update bootstrap from a state 4 moves ahead, and the policy it learns dies sooner even though it
trains 27% faster. TD(0) is the right estimator for this reward; the `nstep` variant keeps the code for #84; the env knob is gone (#449).

## #439: the warm start pins the architecture — activation swaps included
-Dleaky=0.05 on the same warm start: 115,041.6, reach8192 211/320 (-22.7%). The file loads (shapes match) but
the *function* does not: negative preactivations stop being zero, so every layer's output — and the learned
V scale — shifts under the weights the recipe is fine-tuning. Same argument applies to `-Dh1/-Dh2` and
`-Dfeat`: weight-incompatible, so they can only be measured from scratch, and a from-scratch 13,000-game
run costs ~4x the clock for a model that historically peaks near 130k, i.e. it cannot beat the warm-started
148.8k under score-per-training-second.
=> Capacity is not reachable under this objective. If capacity ever matters, change the objective first.

## #440: the mix recipe cannot train from scratch at all
Both from-scratch arms collapsed: 6,551.5 (128/32) and 7,008.7 (192/48), 320/320 dead<2048, 57 moves per
game. A random net thrown into 40% near-full risk starts and 50% mid-depth starts dies in ~57 moves, and
lr 3e-4 is a fine-tuning step: there is no signal to learn from. So a capacity sweep needs its own recipe
(lr ~1e-2, plain openings, no deep pool, tens of thousands of games) — this is the historical
from-scratch programme, not a knob in this one. Capacity is unmeasured, not disproven.

## #441: from-scratch at 13,000 games is 16x below the warm start; wider is only +10%
plain `base`, lr 1e-2, 13,000 games, random init: 128/32 -> 8,494.4 (591 moves/game, 319/320 dead<2048),
192/48 -> 9,354.2 (+10% for 1.7x the parameters and 1.7x the seconds). The shipped warm start plus 3,250
mix games reaches 148,786.5, so the warm start is worth far more than any capacity change at this budget;
the historical from-scratch models needed 100k+ games. Capacity is unmeasured and can only be closed by a
long from-scratch programme with its own lr schedule and curriculum, i.e. a different objective.

## #445: one round of expert iteration does not pay
3,250 (pool v2) -> re-record the shallow class from that model (dump family, serial, 3,250 games) ->
3,250 more from it: 146,438.7 / reach8192 290 vs control 148,786.5 / 299. Two passes beat naive 6,500
games (143.3k) but still lose to one pass, so the value in pool v2 is spent after 3,250 games and a
refreshed shallow pool shifts starts deeper (longer games, fewer 8192). Do not chase a third pass.

## #446: the lr tail floor is a narrow optimum, which is a warning
lr_end 0.1 -> 148,786.5 / 299; 0.3 -> 141,876.4 / 272; 0 -> 142,618.5 / 272. Neighbours on both sides
fall 5-7k, far outside a 1.5-2.1k stderr, so the headline number may be a lucky training realization
rather than the recipe's mean. Before any further knob work, measure the spread over training seeds.

## #447: the headline is a lucky draw; seeds 2-4 average 144,380
train seeds 2 3 4 averaged: 144,380.2 / reach8192 287 vs seed 1 alone 148,786.5 / 299. So the seed-1
realization sits ~4.4k above the three-seed mean and the screen's true decision power is ~±4k across
seeds, not ±2k. Paired same-seed A/Bs stay valid; absolute headlines do not. Nothing adopted so far was
justified by a <4k absolute margin except the share 30->50 gain, which has to be re-checked seed-paired.

## #448-#450: the mid-depth share axis is seed noise; 30% is the mean-best and 50% was overfit
Seed-paired, 320 games, same tape, train seeds 2 3 4 averaged:
  share 30 -> 147,038.8, reach8192 291/320, 6,597,172 moves
  share 40 -> 144,775.2, reach8192 284/320, 6,377,317 moves
  share 50 -> 144,380.2, reach8192 287/320, 6,209,486 moves
Seed 1 alone gave the opposite order (146.6 / 148.0 / 148.8). So the +2.3k "replicated" gain for share 50
was a seed-1 artifact: my "replication" changed the eval tape, not the training seed. Reverted the
harness default to SHARE=30. The spread is itself the finding: share 30 is stable across seeds
(146,612.4 on seed 1 vs 147,038.8 on the 2-3-4 average, +0.4k) while share 50 swings (148,786.5 vs
144,380.2, +4.4k), i.e. a larger mid-depth share buys a lottery ticket, not strength.
Consequence for the screen: a 320-game single-seed arm resolves effects above ~5k, so every smaller
verdict in this campaign's history (all the 80-game ones) needs a seed-paired re-check before it counts.

Seed-paired check of the deep starts (#451), seeds 2 3 4, share 30 both arms:
  restart 40 -> 147,038.8, reach8192 291/320, 6,597,172 moves, 15.3 s
  restart 0  -> 144,146.3, reach8192 ?, 8,852,599 moves, 17.8 s
i.e. the deep starts are worth ~+2.9k and -25% moves; the sign matches the mechanism (a near-full start
is a short game, so the same 3,250 games cover more board states per second) and it is the largest
pairwise effect measured since the share retraction.

## #452: capacity is +12% at equal games at every scale, but from scratch is hopeless in this harness
100,000 from-scratch games (lr 1e-2): 128x32 -> 25,154.5, 192x48 -> 28,249.4 (+12.3%), 34M moves,
340 moves per game, best tile 4096. Same +10..12% relative gain as at 13,000 games, so capacity scales
but the from-scratch path is 5x below the warm start even at 100k games; closing it needs 1M+ games and a
different lr schedule. Axis closed.

## #453: the start-mix apparatus is worth +5.3k and is the first effect above seed noise
Seed-paired (2 3 4), 3,250 games, plain `resume` vs the recipe: 141,767.4 / reach8192 275 vs 147,038.8 /
291 (and 9.4M vs 6.6M moves, 19.3 vs 14.9 s). So the deep restarts plus the mid-depth band are the real
machinery, not decoration. Since the share curve on independent seeds is monotone decreasing
(20 > 30 > 40 > 50 untested at 20), the next test is a lower share.

## Manual probe: soup of the shipped file into the fine-tuned average
3 seeds at share 30 -> mean 147,038.8 / reach8192 291 (identical to the harness control, which is a good
determinism check). Mean of those three *plus* ai/solver/nn_weights.bin -> 148,085.4 / 293, reach4096
319/320, reach16384 2/320, 0 dead. +1k is inside noise, but mixing the start file in never hurts and gives
the most stable model measured (lowest stderr, no dead games). Worth folding into the recipe only as
variance control, not as a strength claim.

## #455: 70% deep starts is the best arm measured so far, and 23% cheaper
Seed-paired (2 3 4): restart 70 -> **149,291.6**, reach8192 286/320, 4,830,091 moves, 12.0 s vs restart 40 ->
147,038.8, 291, 6,597,172 moves, 14.9 s. Free of the seed-1 lottery (this is a three-seed average) and it
beats the old headline. The reach check failed by 5 games (286 vs 291), which is inside the ±4k score
noise but blocks a keep; the monotone trend 0 (144.1) -> 40 (147.0) -> 70 (149.3) says to push further, and
the 18% cheaper rate says the 3,250-game budget was tuned for the expensive 40% mix, so re-open the games
budget at restart 70.

## #456 KEEP: the budget peak moved with the mix - 5,000 games at 70% deep starts
Seed-paired (2 3 4), both arms restart 70: 5,000 games -> **150,274.1**, reach8192 295/320, 7,647,029 moves,
18.9 s vs 3,250 games -> 149,291.6, 286, 4,830,091 moves, 11.6 s. So the old 3,250 peak was a clock
optimum of the 40% mix, not a data optimum: cheap deep games buy more of both. Harness defaults moved to
GAMES=5000 and RESTART=70. Next: push the budget again (7,000) and the restart share (90) at the new
baseline; both directions are still monotone in the measurements so far.

## #457: the budget peak is 5,000 at 70% deep starts, and it is sharp
7,000 games -> 147,125.1 / reach8192 278 vs 5,000 -> 150,274.1 / 295 (same seeds, same mix). So the
budget curve at restart 70 is 3,250 (149.3) -> 5,000 (150.3) -> 7,000 (147.1): a peak, not a plateau.
Budget axis closed. Note the shape matches the old 3,250 peak at restart 40, just scaled by the cheaper
mix - fewer, better-placed games beat more games, which is the same lesson as the pool-concentration test.

## #459: the mix composition is at a plateau, and the mid class earns its 30%
90% deep with the mid class cut to 10% (same cost, 6.5M moves): 150,251.1 / reach8192 290 vs 70/30 ->
150,274.1 / 295. Score ties, reach falls 5, so the 512-2048 mid starts are still pulling their weight even
when deep starts dominate. The composition axis is closed at 70/30 (restart + share cannot exceed 100, so
that point leaves no plain openings at all).
Next: the batch and lr were tuned at the old 40% mix over 3,250 games; at 5,000 deep games they are the
open knobs.

## #460/#461: the learning rate is a clean local optimum at 3e-4 on the new recipe
1.5e-4 -> 144,302.4 / reach8192 281; 3e-4 -> 150,274.1 / 295; 6e-4 -> 147,987.9 / 292 (all seed-paired
2 3 4, 5,000 games, 70/30). Both sides fall, so the annealing schedule plus rate is already tuned and the
knob is closed - the first knob in this campaign whose optimum survived the seed-paired screen unchanged.

## #462-#464: batch, pool provenance and the shipped-in-soup are all closed
batch 10 -> 146,168.1 / 289 (vs 6: 150,274.1 / 295). Fresh deep pool v8 (recorded from the kept model,
6.0M dropped states vs 1.6M) -> 150,224.8 / 289: score ties, reach -6, so the deep class is generic.
Averaging the shipped net into the three-seed soup -> 145,435.7: the +1k seen in the manual probe was
noise and mixing a weaker basin in does cost strength. Kept point unchanged: 150,274.1 at 5,000 games,
70/30 deep-to-mid, batch 6, lr 3e-4, pool v2, shallow v1.

## #466: no schedule helps - the flat 70/30 mix is the point
Ramp 70 -> 90 deep (composition held at 100 so only the split moves): 148,218.5 / 285 vs flat 150,274.1 /
295 at 6,889,587 moves (vs 7,647,029). Every ramp variant tested loses, so the mix is not a curriculum
question at this budget: both classes are needed in the same proportion for the whole run.

## #467/#468: the start-mix schedule is closed from both directions
None of the schedule variants beat flat: 70->90 gives 148,218.5 / 285; 70->50 gives 146,846.0 / 290
(8.13M moves, longer games); ramp == base is bit-identical, so the mechanism is sound and the finding is
real. Both classes have to be present in the same proportion the whole way. The ramp knob
knob stays as an inert, tested surface (default 0).

## #470: the sampled spawn is load-bearing
Expected-spawn target (average over every spawn outcome) with the mix recipe: 142,833.7 / 284 at 5x the
training time (89 s vs 18 s), so the target loses 7.5k. The drawn spawn acts as useful target noise for a
1-ply greedy policy: removing it makes the bootstrap smoother than the search the net feeds. Do not revisit
target-noise removal (n-step #438 failed the same way for the same reason).

## #471: tail weighting is closed too
2x step on near-full boards: 147,623.2 / 283 vs 150,274.1 / 295. With 70% deep starts the budget is
already spent late, so re-weighting only starves the mid boards the mix deliberately includes. The
the `tailw` variant keeps the weight for #232; the env knob is gone (#449).

## #472: batch 6 confirmed from below as well
batch 4 -> 148,913.7 / 288 at 21.3 s (more steps, same data, slower). 6 is the local optimum with
10 closed above and 4 below, so the merged batch is fully mapped at this recipe.

## #473: the uniform deep-bucket draw is not a lever
2048 : 4096 : 8192+ = 1 : 1 : 2 -> 147,996.0 / 287 (7.05M moves) vs 150,274.1 / 295. Leaning the
draw on the 8192+ bucket shortens games but starves the 4096 class, so the three bucket shares are at
their optimum; the weighted draw was dead and is gone (#449).

## #474: the deep bucket balance is a peak, not a slope
2048 : 4096 : 8192+ = 2 : 1 : 1 -> 147,688.6 / 292 (8.06M moves, longer games). With #473 that closes
both directions, so 1:1:1 is the optimum and every input of the mix (share, restart, bucket balance,
pool provenance, band) is now measured.

## #476: the three-seed average still has ~2.3k of seed luck
Seeds 5 6 7 on the identical kept recipe: 147,955.1 / 286 reach8192 vs seeds 2 3 4: 150,274.1 / 295
(same tape, same move counts within 0.5%). So the headline is a favourable draw of the seeds, not a
level; the fix is a wider soup, not another knob. Next: 6 seeds (2..7) in one arm.

## Trap: `nn 200` trains the shipped weights
A bare `nn <games>` (or any partial argument list) trains with the default variant and the default
`weights_path`, which is `ai/solver/nn_weights.bin` — the shipped net. That is what killed control in
#479 (both arms dead at 8.1k / 8.65k, last game score 12). Restored with `git checkout --
ai/solver/nn_weights.bin`; verified 137,266.8 on one 40-game range, which is the historical number.
Never hand a short command line to the binary; the full list or nothing.

## #481: distillation into a wider net does not transfer
A 3-ply teacher priced all 65,535 deep pool boards in 42 s, and 11.7M regression steps fit a 192x48 net
to those labels in 127 s (`dson`, teacher file = `<dump>.tch`, `distill_every 1`), yet play stays at
15.0k at 0.5M and 12M steps: only deep boards are labelled, so the early game is arbitrary and the fit
never gets rank-accurate enough for 1-ply play. Fine-tuning that net with the mix collapsed to 2.4k
(237k moves). Closed until someone writes a distillation loss schedule; the from-scratch capacity
measurement (+12% at equal games, #452) stands unbuilt.

## #482: one 320-game tape is not the instrument
The six-seed soup scored 150,813.7 on tape 29000 and 144,701.7 on tape 29320 (same artifact, same
board), while the three-seed soup scored 150,274.1 / 150,319.2. A single-tape metric therefore rewards
tape luck, which is exactly what "do not overfit the benchmark" forbids. `.auto/measure.sh` now takes
`EVAL_SEEDS` (space-separated) and reports the mean over the tapes as `score_320g`.

## #482 result: the instrument catches the tape-lucky keep
Two-tape mean, identical recipe: three seeds **150,296.7** (150,274.1 / 150,319.2) vs six seeds
**147,757.7** (150,813.7 / 144,701.7). So #477's 150,813.7 was tape luck and the honest level of the
recipe is **150.3k**, unchanged since #456. The runner's best pointer still reads 150,813.7 and will
stay until an arm beats it on the mean; future arms should be read against 150,296.7.

## Search targets need a brake (#484, #485, 2026-12-05)
- `GAME2048_SELFPLAY=p2` (train on the boards the served 2-ply policy visits): 128,150.7 vs 148,097.1, 2,358 s vs 17 s. The play
  distribution is not the gap; 2-ply play also costs ~140x the wall clock for 2x the moves.
- `GAME2048_TARGET=search2` (bootstrap from the 2-ply value): stable at 200 games, `error: Diverged` at 5,000 with lr 1e-4
  (and at 112/200 with 3e-4). The target scale grows with the net, so the loop has positive feedback and no brake.
  Reopening this needs a target network (`Options.target_net` exists, no env knob) plus a stability study — a project, not an arm.

## The start distribution is closed in every direction (#483, #486, #487, #488, 2026-12-05)
- band halves `1,0` → 149,359.0 (-938, reach 290 vs 295); the 1:1 default is right.
- deep starts filtered to >= 8192 → 144,867.9 (-5.4k, reach 286): the 4096 tier is load-bearing, the deep class is
  a chain of transitions, not just the tail.
- deep pool widened down to the 2048 tier (`GAME2048_DUMP_MIN_TILE=2048`, `/tmp/game2048-risk-v9.dmp`, 2.26M dropped
  boards in 1,200 games) → 150,143.6, a score tie with -6 reach: the tier boundary is a plateau, 4096 is right.
- verification of the kept recipe (#488): 150,274.1 / 150,319.2, bit-identical to the earlier measurement, so the
  two-tape instrument is reproducible to the point. The runner's best pointer (150,813.7, #477) is retracted; the
  honest level is 150,296.7 and the log now says so twice.

## Learn-from-search is closed: the target is seed-fragile even with a brake (#489, #490)
- `GAME2048_TARGET_EVERY=N` freezes a copy of the net every N merged batches and prices `search2` leaves with it
  (`tdBootstrap`'s search arm now uses `opts.target_net orelse net`).
- seed 1 at lr 3e-4 and 1e-4 trained 5,000 games clean (200-229 s, 6.2-7.1M moves) in a manual probe, but in the
  harness seed 2 hit `error: Diverged` at **both** 3e-4 and 1e-4. So the divergence is not only the moving target
  and not only the step size: the 2-ply target's scale exceeds what the warm start expects, and one seed in three
  blows past |w| > 1e6 inside the budget.
- A trustworthy version needs value normalisation or a hard target clamp (`opts.clamp` exists, no env knob), not a
  sync interval. Until then: train on the one-ply value (TD(0)), which is measured best anyway (#438/#470).

## Fourth tape, never used for any decision (#491, 2026-12-05)
Clean 320-board tape seeds 29960..30279, both artifacts measured once, 2-ply, 40 games x 8 ranges:
- kept soup `/tmp/kept-150k.bin`: 149,230.3 +- 1497.7, reach4096 319, reach8192 290, reach16384 3, 6,217 moves
- shipped `ai/solver/nn_weights.bin`: 136,455.7 +- 1594.9, reach4096 318, reach8192 266, reach16384 0, 5,735 moves
+12,775 score and +24 reach8192 = 8.5 stderr. Four disjoint tapes now agree that the recipe is worth +12.8k to +13.2k,
so the ship case does not depend on the tuning tapes.

## #492 二度目の anneal（PIPELINE=restart）は効かない — レシピは自分の出力で不動点

- 仮説: 5,000 局の最適点は anneal の形の産物なので、もう一度 3e-4→10% を張り直せば 7,000 局連続
  （#457 で悪化）より効くはず。
- 結果: 2 stint x 5,000 局（seed 2 3 4）で `tail_score_320` 124,975.1 vs 125,816.5（−0.7%）。
  10,000 局ぶん払って何も得ていない。
- 学び: 同じ pool・同じレシピで自分の出力をもう一度焼いても動かない。7,000 局（#457）、
  6 seed（#478）、soup start（#464）、pool の再録（#463）と同じ「不動点」の証拠が 5 つそろった。
  ここから先はレシピの調整ではなく仕組みの変更（より大きい net / 別の target / 蒸留）が要る。
- 副産物: `PIPELINE` 系は stint が 2 つになるのに、コスト指標が最後の stint しか数えていなかった
  （#492 の candidate が 17.4 s と出ていたが実際は 34.5 s）。`training_stints_<arm>` を足して合計に直した。

## #498 net2wider（関数を保ったまま 192x48 へ広げる）は 5,000 局では効かない

- 仕組み: 余った hidden を既存 unit のコピーにし、出力重みを 0.5 倍ずつに割る。ReLU が正の同次なので
  展開直後の V は元と一致（実測 149,230.3 vs 149,338.1、leaves/move 同一）。
- 結果: 192x48 で 5,000 局 → 123,307.3 vs 125,816.5（−2.0%）。2.25 倍の容量に 5,000 局は足りない。
- 次に試すなら 192x48 で 20,000 局以上（容量とデータを比例させる）。5,000 局での幅上げは棄却。
- 追試: データを比例させた 20,000 局でも 123,409.3（5,000 局と同水準）。**容量の軸は閉じた**
  — 温かい start からの微調整ではパラメータ数を増やしても点数は 123.3k で頭打ち。

## #499 anneal の形（lr hold）は 5,000 局では効かない — かつ baseline は build ごとに動く

- 仕組み: `GAME2048_LR_HOLD=<h>`（`ai/solver/nn_main.zig`）。最初の h の間は開始 lr のまま、残り (1-h) で
  従来と同じ 10% まで線形に落とす。`h = 0` は従来の `lr * (1 - 0.9 * frac)` と bit-identical
  （30 局の重み sha が一致）。lr の総量（∫lr）は h=0.8 で 0.55 → 0.91 に増える。
- 仮説: 300k の base レシピは「最後の 10% で anneal」で、400k のstraight decay（85.4k）に大差で勝っていた
  （134.9k）。同じ形を 5,000 局の微調整にも持ち込めるはず。
- 結果: h=0.8、seed 2 3 4、5,000 局 → `tail_score_320` **125,952.6** vs 同じ build の control **125,655.0**
  （+297、+0.24%）。tape 別では 29000 が −966 / 29320 が +1,562 で符号が逆、reach8192 は 291 → 285
  （checks の −4 枠を割って checks_failed）。学習手数は 22.78M → 21.84M と減った（方策が早く死ぬ）。
  **lr の形は 5,000 局の微調整では効かない**（#457 の 7,000 局・#492 の restart と同じ「不動点」側）。
- 副産物 1（重要）: **control の数字は build ごとに動く**。#491 の baseline 125,816.5 は当時の build の
  評価で、現在の tree（2-cell LUT などの後続 commit 込み）の control は **125,655.0**。候補は「同じ build の
  control」と比べる必要があり、runner の best（125,816.5）と直接比べると 0.1% の build 差を拾う。
- 副産物 2: `.auto/measure.sh` の eval に `GAME2048_ROOT_THREADS=1` を追加（#92 と同じ理由）。root pool は
  1 手の 4 方向をスレッドに割るだけで、取ったスレッドは逐次ループに落ちるため **手・score・moves・leaves は
  bit-identical**（40 局 1 range: 123,737.9 / 5012.9 / 164,526,446 が両方で一致、143.6 s → 49.4 s）。
- 副産物 3: 低電力モード（`pmset` の lowpowermode 1）で machine が 5〜6 倍遅くなることがある。学習 15.8 s/seed
  （通常）と 95 s/seed（低電力）の両方を実測。スコアは決定的なので数字は動くが、timeout に注意。

## #499 終盤だけ 2-ply で打つ自己対戦（`GAME2048_SELFPLAY=p2:<empties>`）は 1 seed の一次判定で負け

- 仕組み: `ai/solver/nn.zig` の `selfplayPick` に閾値を足し、`Options.selfplay_tail_empties`（既定 0 = #484 の
  全盤面 2-ply）。`p2:3` は空き 3 以下だけ 2-ply の手を使い、それ以外は従来の 1-ply。どちらも rng を引かないので
  spawn tape は同じ。
- コスト: seed 2 の 5,000 局が **2,020.6 s**（greedy は 15.8 s、128 倍）。手数は 7.6M → 14.3M（1.9 倍）。
  1 手ごとに 1 MiB の ValueCache を clear する分も効いている。3 seed だと 100 分を超え、1 時間の timeout で
  seed 3 の途中で落ちた（run #488 は crash）。
- 一次判定（seed 2 単体、tape 29000、320 局、control の seed 2 単体とペア）:
  control 120,328.0 ± 1,118.9（reach8192 284、16384 0）→ p2:3 **115,279.3 ± 2,801.6**（reach8192 259、16384 5）。
  **−5,049、reach8192 −25**。#484（全盤面 p2 で −19.9k）と #419（2-ply で録った pool で −1.5k）と同じ向きで、
  **2-ply が歩く分布は学習に効かない**。16384 到達だけ 0 → 5 と増えたのは気になるが、8192 到達を 25 局失って
  いるので採用しない。3 seed の本検証は回さない（100 分かけて −5k を確認するだけになる）。

## #499 価値関数の規約（二重計上）を直すと +1.4k — 最初の採用（run #493）

- 発見: TD 目標は `p.reward + V(next.after)`。つまり **V(afterstate) は「その afterstate を作った手の報酬」を
  すでに含んでいる**（`V(a_t) = r_t + r_{t+1} + …`）。ところが方策も探索も `reward + V(after)` で順位を付けるので、
  **直前のマージ報酬が 2 回数えられている**（探索の葉の 1 手前では `2r + future`）。
- 仕組み: `Options.value_exclusive`（`GAME2048_VALUE_EXCLUSIVE=1`）。目標を `next.reward + V(next.after)`、
  終端を `0` にして、V を「その手の **後** に得られるスコア」にする。探索コードは触らない（`reward + V(after)` が
  そのまま正しい期待スコアになる）。既定は off で、30 局の重み sha が bit-identical（`448b0580…`）。
- 結果: 同じレシピ・同じ seed 2 3 4・同じ 2 tape で `tail_score_320` **127,099.9** vs control **125,655.0**
  （**+1,445、+1.15%**）。学習手数も 22.78M → 23.35M（方策が長く生きる）。arc8192 0.90 → 0.95、arc16384 0 → 0.01。
  checks は緑（reach の後退なし）。**採用**（commit 56b1911）。ただし runner の判定は「noise floor の 1.5 倍」で
  marginal なので、別 tape / 別 seed での追試が要る。
- 追試の注意: runner は絶対値で best と比べる。別 tape・別 seed の追試は control の数字も動くので、
  **同じ run の control との差**で読むこと（絶対値の discard は「効果なし」ではない）。
- 同時に試して落ちたもの: `Options.offpolicy_scale`（`GAME2048_OFFPOLICY`、取らなかった手の afterstate にも
  1 手 1 更新）。scale 0.25 でも 0.02 でも学習ゲームが 1,470 → 205〜683 手/局に崩壊する（300 局で 459,727 →
  61,512 手）。取らなかった盤面の **継続先**も方策が訪れない盤面なので、その V が未較正でノイズを注入する。
  「探索が見る盤面を全部訓練する」ideas はこの形では有害。**closed**。

## #499 予算とステップ幅の tradeoff はプラトーではなく山頂（run #491, #492）

∫lr を固定（0.55 × 5,000 × 3e-4 = 0.825）してデータ量とピーク lr を入れ替えると:

| 構成 | tail_score_320 | reach8192 |
| --- | ---: | ---: |
| 5,000 局 @ 3e-4（control） | **125,655.0** | 291 |
| 10,000 局 @ 1.5e-4 | 124,705.6（−949） | 285 |
| 2,500 局 @ 6e-4 | 124,665.8（−989） | 286 |

両側とも −1k で、**5,000 局 @ 3e-4 が山頂**。#457（7,000 局 @ 3e-4、−3.1k）と合わせると、データ量は
「anneal が覆うデータ量」としても効かない（#494 の「最後の未束縛ノブ」は閉じた）。

## #499 排他的な価値規約の追試: seed 3 組では再現せず（run #497）— 効果は未確定

| 構成 | seed 2 3 4 | seed 5 6 7 |
| --- | ---: | ---: |
| 従来（inclusive） | 125,585.3 | 125,789.2 |
| 排他（exclusive） | **128,257.1** | 125,308.9 |
| 差 | **+2,672** | **−480** |

（tape はどちらも 29640/29960。seed 2 3 4 の tape 29000/29320 では +1,445。）

- つまり 4 tape で見た artifact（seed 2 3 4）は +2.1k で 확실に良いが、**同じRecipesを別の seed 3 組で回すと
  −0.5k**。artifact 単位のばらつき（#476 の「3 seed soup の seed 運は ±2.3k」）と同桁で、**効果は未確定**。
  2 組の平均は +1,096 ± 1,600 程度。
- 機構としては正しい（V の定義と順位付けの規則が一致するようになる）が、**二重計上が実は「即マージ重視」の
  ヒューリスティックとして効いていた**可能性が残る。#32 の教训（fresh seed で確認）どおり、seed 2 3 4 の
  +2.1k は seed 運と見るべきで、採用判断には追試が要る。
- なお arc（4096→8192 の条件付き到達）は両 seed 組で排他が上（0.90→0.95、0.91→0.93）。
- runner の best は 128,257.1（seed 2 3 4 の排他）のまま。**この数字は seed 運込み**なので、以後の比較では
  「同じ run の control との差」を読むこと。コード（`Options.value_exclusive`、既定 off）は 56b1911 に残る。

## #499 排他的な価値規約: 4 artifact の結論は「未確定」（run #493–#500）

同じ 2 tape（29640/29960）で、inclusive（従来）と exclusive（排他）を **同じ seed 組** で回したpaired 比較:

| 学習 seed | inclusive | exclusive | 差 |
| --- | ---: | ---: | ---: |
| 2 3 4（3 局） | 125,585.3 | **128,257.1** | **+2,672** |
| 5 6 7（3 局） | 125,789.2 | 125,308.9 | −480 |
| 8 9 10（3 局） | 125,403.2 | 127,039.7 | +1,637 |
| 11〜16（6 局） | 125,906.2 | 124,723.4 | −1,183 |

（seed 2 3 4 は別の 2 tape（29000/29320）でも +1,445。4 tape 平均は +2,058。）

- **平均 +662 ± 825（0.8σ）**。4 artifact のうち 2 つは正、2 つは負。**効果は未確定**。
  run #493/#494 の KEEP は seed 2 3 4 の seed 運（#476 の「3 seed soup の運は ±2.3k」と同桁）。
  #32 の「fresh seed で確認」規則が正しく捕まえた。**採用判断は保留**。
- 形は正しい: 同じ artifact（seed 2 3 4）で future weight 1.5 は 125,803.6（−2,454、reach8192 276 vs 297）、
  従来の二重計上は 125,585.3（−2,672）。つまり **w_r = 1（整合的な規約）が山頂** で、両隣が 2.5k 低い。
  ただしこの山の高さも seed 運を含む。
- **重要な副産物: 分散が違う。** inclusive の 4 artifact は 125,403〜125,906（幅 503）、exclusive は
  124,723〜128,257（幅 3,534）。排他は seed ごとのばらつきが約 7 倍大きい。二重計上の「即マージを 2 倍に
  重く見る」は、V の誤差に依らず **正確な即時報酬に方策を錨を下ろす** ので安定側に効いていた可能性がある。
  つまり「規約として正しい」ことと「スコアが出る」ことは別で、**安定性を買うなら w_r を 1 より少し上げる**
  （future weight 0.8 前後）のが筋だが、±1.6k の artifact ノイズでは分解できない。
- **計器の問題**: 3 seed soup の artifact ノイズ（±1.6k）が、このキャンペーンが追っている効果（1〜2k）より
  大きい。6 seed soup でも ±1.1k。1k の効果を 2σ で出すには 6 artifact 以上が要る。
  これまでの「tie」の多くは分解できていなかっただけで、#477/#482 と今回の #493/#497/#500 は
  いずれも「best が seed 運だった」例。**1〜2k の効果を追うなら soup を大きくするか tape を増やすしかない**。
- コード: `Options.value_exclusive`（既定 off）と `Options.future_weight`（`GAME2048_FUTURE_WEIGHT`、
  `value_exclusive` を imply）は opt-in のまま。既定は 30 局の重み sha が bit-identical（`448b0580…`）。
  `offpolicy_scale`（`GAME2048_OFFPOLICY`）は有害なので closed（上の節）。

## #499 artifact（seed 2 3 4 の soup 対）は 6 tape で +2.3k — ただし recipes としては未確定（run #501）

未使用の 2 tape（30280/30600）で同じ artifact 対（inclusive vs exclusive、seed 2 3 4）を測った:

| tape | inclusive | exclusive | 差 |
| --- | ---: | ---: | ---: |
| 29000/29320 | 125,655.0 | 127,099.9 | +1,445 |
| 29640/29960 | 125,585.3 | 128,257.1 | +2,672 |
| 30280/30600 | 122,823.6 | 125,558.2 | **+2,735** |

- **artifact 対の差は +2,284 ± 430（3 tape 対、5σ）**。つまり「seed 2 3 4 の exclusive soup」は
  同じ seed の inclusive soup より確かに 2.3k 強い。出荷するならこの artifact。
- ただし **recipes（規約）の平均効果は +662 ± 825（4 artifact）で未確定**。上の +2.3k は
  「seed 2 3 4 が exclusive 側で当たりを引いた」分を含む（exclusive の 4 artifact は 124.7k〜128.3k、
  inclusive は 125.4k〜125.9k）。**規約を既定にする判断と、この artifact を出荷する判断は別**。
- tape の効果は大きい: 同じ artifact（inclusive seed 2 3 4）が tape 対ごとに 122,824 / 125,585 / 125,655。
  差（paired）は安定しているので、**artifact の強さは tape ではなく net の性質**。

## #499 探索側の等価な修正（pairleaf）は出荷 net では効かない — 効いているのは学習側

二重計上の「探索側」だけの修正を、**出荷 net（inclusive のまま）** で `pairleaf` により測った
（tape 29640、rung 2048 開始、320 局、`A` = 通常の `deep`、`B` = 葉の直前報酬を省く `deep`）:

- `pair A vs B: games=320 mean diff = −1,588.2 ± 2,290.0 (stderr) better=157 worse=161`
  → **B は A より 1.6k 低く、有意差なし**（0.7σ）。

つまり **探索の二重計上だけを直しても点は動かない**。排他的規約の +1.1k は探索側ではなく
**学習側**（1-ply 方策の順位付けと V の目標が整合する）から来ている。
`#260` の `omit_leaf_reward` は「inclusive な V なら葉の直前は V だけで順位を付ける」という
探索側の整合化で、retrain なしで出荷 net に効くはずだったが、実測では効かなかった。

## #499 セッションの最終状態（2026-12-16）

- 採否: `Options.value_exclusive` は **recipes としては未確定**（5 artifact で +1,062 ± 756、3/5 が正）。
  ただし **seed 2 3 4 の soup 対は 6 tape で +2,284 ± 430** で、artifact としては採用可。
  形は「w_r = 1 が山頂」で、1.25 倍（future weight 0.8）は −2,351、0.67 倍（1.5）は −2,454、
  従来の二重計上（2 倍）は −2,672。**整合的な規約だけが良く、ずれは両側に 2.4k の谷を作る**。
- 次のセッションの既定（`.auto/screen.env` に書いた）: control = `GAME2048_VALUE_EXCLUSIVE=1`、
  tape = 29640/29960（この構成の control が 128,257.1 = runner の best）。
  **注意**: runner の best は seed 2 3 4 の seed 運を含むので、候補は「同じ run の control との差」で読む。
- 計器: 3 seed soup の artifact ノイズは ±1.6k、6 seed soup でも ±1.1k。1k の効果を 2σ で出すには
  6 artifact 以上が要る。**1〜2k の効果を追うなら soup を大きくするか tape を増やす**（4 tape で
  tape ノイズは ±0.7k）。今回の #493/#497/#500 と #477/#482 はいずれも「best が seed 運だった」例。
- 閉じたもの（このセッションで数値つき）: lr hold 0.8（+297、reach −6）、終盤だけ 2-ply 自己対戦
  （1 seed 判定で −5,049、128 倍のコスト）、soup からの 2 周目（−1,846 / 排他でも −857）、
  凍結 target（−27,843）、∫lr 固定の data/step 入れ替え（10,000@1.5e-4 −949、2,500@6e-4 −989）、
  取らなかった手の afterstate 学習（ゲームが 1,470 → 205 手/局に崩壊）、探索側の leaf 報酬省略（−1,588 ± 2,290）。

## #499 6 artifact の最終集計（run #504）

| 学習 seed | inclusive | exclusive | 差 |
| --- | ---: | ---: | ---: |
| 2 3 4 | 125,585.3 | 128,257.1 | +2,672 |
| 5 6 7 | 125,789.2 | 125,308.9 | −480 |
| 8 9 10 | 125,403.2 | 127,039.7 | +1,637 |
| 11〜16（6 局） | 125,906.2 | 124,723.4 | −1,183 |
| 17〜22（6 局） | 123,681.1 | 126,346.4 | +2,665 |
| 23〜28（6 局） | 124,899.6 | 124,912.5 | +13 |

- **平均 +887 ± 637（1.4σ）**、正 3 / 負 2 / 同点 1。点推定は 6 artifact を通して +0.9〜1.1k で安定。
  2σ には 9 artifact ほど要る（1 回 20 分）。**recipes としての採否は「期待値 +1k、下振れ 0」の
  判断で足りる**が、campaign の規律（fresh seed で確認）は通っていない。
- **出荷できる artifact は seed 2 3 4 の exclusive soup**: 同じ seed の inclusive soup より
  **+2,284 ± 430（6 tape、5σ）**。これは artifact 固有の性質で、recipes の平均効果とは別。

## 未試の残り（次のセッション向け、優先順）

1. **deep start の空き数フィルタ**（`risk_min_empties`、空き 0〜1 の開始盤面を除く）。census では
   deep start の 15% が空き 0〜1 で、数手で死ぬ。#357/#358 の「4 空きに限定」は 100 局の screen だけで
   本検証していない。期待効果は +0.2k 程度（5,000 局が山頂なので）。
2. **priority replay**（`Options.priority`）。`par` ではバッファが game 間で競合するので、game ごと
   バッファにする実装が要る。#438 の run-queue 項目。
3. **方策と整合した potential shaping**（`shape_c`）。#278 の実装は方策の順位付けに Φ を足していないので
   「空きマスを嫌う」逆効果になっていた（学習ゲームが短くなった）。`reward + Φ(after) + V_Φ(after)` で
   順位を付ける版は未試。ただし #499 の形（w_r = 1 の山頂、両側 −2.4k）を見ると、規約をずらす
   方向はどれも効かない。
4. MC target mix（#417）、quota（#415）、temporal coherence（#439）、per-move Adam（#430）。
   いずれも 1〜2k の効果で、**今の計器（artifact ノイズ ±1.1〜1.6k）では分解できない**。
   先に soup を大きくする（6 seed 以上）か tape を 4 枚に増やすこと。

## #499 形の追試: 山頂は artifact 固有だった（run #505）

seed 8 9 10（排他が inclusive より +1,637 の artifact）で future weight 1.5 を測った:
**127,550.9 vs 排他 127,039.7（+511）**。seed 2 3 4 では −2,454 だったので、**「w_r = 1 の狭い山頂」は
seed 2 3 4 の運**であり、規約の効果が形として再現するわけではなかった。
つまり future weight も排他規約も **artifact ノイズ（±1.5k）の内側**で、計器では分解できない。

## #499 学習ゲームは評価ゲームより 4 倍短く死ぬ（構造的な分布のずれ）

200 局ずつ測った 1 ゲームあたりの手数（1-ply 学習方策、exclusive）:

| 構成 | 手/局 |
| --- | ---: |
| deep のみ（restart 100） | 1,207 |
| mid のみ（restart 0, share 100） | 2,392 |
| レシピ 70/30 | 1,615 |

評価（2-ply、**同じ deep pool の盤面から開始**）は **5,002 手/局**。つまり学習の deep ゲームは
評価ゲームの 1/4 の長さで死に、**評価が歩く 5,000 手のうち最初の 1,200 手しか学習していない**。
V の順位付けは差で効くので影響は二次的と見るが、p2 自己対戦（#484 で −19.9k、p2:3 で −5,049）が
試みたのはこの穴を塞ぐためで、**「2-ply の分布は狭すぎる」のが負けの原因**なら、
穴を塞ぐ手段は p2 以外（例: 死にそうな手だけ別の方策で避ける）しかない。この線は未解決。

## #499 12 seed soup × 4 tape では排他規約が +3,281（run #506）— 計器を上げると効果が見える

3 seed soup × 2 tape（artifact ノイズ ±1.5k）では 6 artifact の平均が +887 ± 637 だったが、
**12 seed soup × 4 tape**（artifact ノイズ ±0.8k、tape ノイズ ±0.5k）で同じ対比較を回すと:

| tape | inclusive | exclusive | 差 | reach8192 |
| --- | ---: | ---: | ---: | --- |
| 29000 | 125,275.5 | 127,241.1 | +1,966 | 291 → 300 |
| 29320 | 123,567.1 | 128,814.8 | +5,248 | 281 → 300 |
| 29640 | 125,266.4 | 128,404.1 | +3,138 | 290 → 297 |
| 29960 | 122,900.5 | 125,673.5 | +2,773 | 287 → 292 |
| 平均 | 124,252.4 | **127,533.4** | **+3,281 ± 700** | 287 → 297 |

- **4 tape すべてで正**、reach8192 も 4 tape すべてで上（+10/320）。7 artifact の逆分散加重平均は
  **+1,590 ± 514（3.1σ）**。**排他規約は本物の改善**。3 seed × 2 tape の 6 点は計器のノイズに
  埋もれていただけ。
- 同じ 4 tape で 3 seed（2 3 4）の exclusive soup は 127,678、12 seed（29〜40）は 127,533 で **同点**。
  つまり 128,257.1（2 tape）は tape 運込みの数字で、**出荷するなら 12 seed のほうが安定**。
- 12 seed の inclusive soup は 124,252（4 tape）で、3 seed の inclusive（約 125.6k、2 tape）より **1.4k 低い**。
  soup を大きくすると inclusive は下がる（#477/#482 と同じ向き）が、exclusive は下がらない。
- **計器の結論: 1〜2k の効果を追うなら 12 seed soup × 4 tape（35 分/run、±0.95k）**。
  3 seed × 2 tape（19 分、±1.6k）より情報量/分で 1.5 倍。過去の「tie」の一部は本物かもしれない。

## #499 12 seed soup の追試（run #507）: +2,196、2 つの 12 seed soup で +2,739 ± 670

| tape | inclusive | exclusive | 差 |
| --- | ---: | ---: | ---: |
| 29000 | 125,274.1 | 127,292.1 | +2,018 |
| 29320 | 127,549.5 | 128,329.4 | +780 |
| 29640 | 123,555.3 | 128,350.8 | +4,796 |
| 29960 | 126,487.4 | 127,677.1 | +1,190 |

（seed 41〜52、4 tape 平均: inclusive 125,716.6 / exclusive **127,912.4** / 差 **+2,196 ± 904**）

- 2 つの 12 seed soup（seed 29〜40 と 41〜52）で **+3,281 / +2,196 → 平均 +2,739 ± 670（4.1σ）**。
  3 seed × 2 tape の 6 点（+887 ± 637）を合わせた逆分散加重平均は **+1,729 ± 453（3.8σ）**。
  **排他規約は本物の改善で、3 seed × 2 tape の 6 点は計器に埋もれていただけ。**
- 出荷用の artifact: 4 tape で 12 seed（41〜52）127,912、12 seed（29〜40）127,533、
  3 seed（2 3 4）127,678 — いずれも同点。**12 seed のほうが安定なので既定にする**。
- **計器を 12 seed soup × 4 tape に切り替える**（warm control なら 21 分/run、±0.95k。
  3 seed × 2 tape の 19 分・±1.6k より情報量/分で 1.5 倍）。過去の「tie」の一部は本物かもしれないので、
  閉じたノブをこの計器で読み直す。**ただし deep share は mid ゲームを削るので tail 計器で読むと
  ベンチマーク過適合になる**（full game で測った #459 の 70/30 を動かすな）。

## #499 死にリワインド（death rewind）は有害 — 死に盤面の再サンプルは効かない（run #509）

- 仕組み: `Options.rewind_moves` / `rewind_limit`（`GAME2048_REWIND_MOVES=8 GAME2048_REWIND_LIMIT=2`）。
  ゲームが終わったら 8 手前に戻って 2 回まで打ち直す。死んだ盤面を別の継続で学び直し、
  生き延びたぶんゲームが長くなる（200 局で 1,615 → 2,222 手/局、+38%）。
- 結果（12 seed soup × 4 tape、手数を合わせた 3,700 局）: **124,385.4 vs control 127,533.4（−3,148）**、
  reach8192 287 vs 300。**closed**。
- 学び: 「死んだ盤面をもう一回学ぶ」方向は p2 と同じ向きで負ける。死に盤面は「1-ply 方策が死ぬ盤面」で
  あって **評価の 2-ply が歩く盤面ではない**ので、そこを厚くしても評価には効かない。
  データの分布を死にゾーンへ寄せること自体が害（+38% の手数は budget 効果、3,700 局はデータ減）。
- 同じ理屈で `GAME2048_RISK_MIN_EMPTIES`（空き 3 以上の deep start だけ）は **ゲーム長を全く変えない**
  （200 局で 1,615 → 1,615、空き 4 以上でも 1,688）。ゲーム長は開始盤面ではなく方策で決まる。
  実装とテストは残す（既定 off、30 局の重み sha は `448b0580…` のまま）。

## #499 予算 7,000 局は排他規約の下で +1,201（run #510）— ただし 1.3σ、追試が要る

12 seed soup × 4 tape、exclusive 規約:

| tape | 5,000 局 | 7,000 局 | 差 | reach8192 |
| --- | ---: | ---: | ---: | ---: |
| 29000 | 127,241.1 | 129,059.4 | +1,818 | 300 → 291 |
| 29320 | 128,814.8 | 128,082.9 | −732 | 300 → 300 |
| 29640 | 128,404.1 | 128,615.7 | +212 | 297 → 297 |
| 29960 | 125,673.5 | 129,180.6 | +3,507 | 292 → 300 |
| 平均 | 127,533.4 | **128,734.6** | **+1,201 ± 932** | 1,189 → 1,188 |

- 4 tape 合計の reach8192 は 1,189 → 1,188、reach4096 は 1,270 → 1,274 で **後退なし**。
  旧 checks は **tape 1 だけ**を読んで ±4 で判定していたので、tape 1 の −9 で落ちた。
  計器を 4 tape にした以上、gate も 4 tape 合計で読む必要がある（`checks.sh` を直した:
  全 tape の合計、許容は 320 局 1 tape あたり 4 のまま換算）。
- キャンペーンの 7,000 局（#457、inclusive、full game）は −3.1k だったので、
  **規約を変えると予算の山が動く**ことになる。機構としては「方策が良くなったのでデータを多く吸収できる」。
  ただし +1,201 ± 932 は 1.3σ で、**追試（別 seed の 12 seed soup）で再現するかを見てから採否を決める**。

## #499 予算 7,000 局の追試（run #511）: +494、2 soup で +848 ± 650

| seed | 5,000 局 | 7,000 局 | 差 |
| --- | ---: | ---: | ---: |
| 29〜40 | 127,533.4 | 128,734.6 | +1,201 ± 932 |
| 41〜52 | 127,912.4 | **128,406.8** | +494 |
| 平均 | | | **+848 ± 650（1.3σ）** |

- 2 soup とも正、4 tape 合計の reach も同水準（run #510 は 1,189 → 1,188）。
  キャンペーンの「fresh seed で 2 回とも下回らない」規則は通るが、**1.3σ なので「山が動いた」と言い切るには弱い**。
  ただし 7,000 局は学習コスト +40% だけで、期待値 +0.85k・下振れ 0 なので採用してよい（runner の best は 128,406.8）。
- 規約を変えると予算の山が動く: inclusive では 7,000 局が −3.1k（#457）だった。∫lr で 보면
  5,000@3e-4 = 0.825、7,000@3e-4 = 1.155、10,000@3e-4 = 1.65（排他で −0.7k、旧計器）。
  **排他規約の下では質量の最適点が 1.4 倍に上がり**、8,500 局前後が次の候補だが、差が 0.3k 程度で計器に埋もれる。
- 次の 1 手は「inclusive 5,000 局（元のレシピ）vs exclusive 7,000 局（今回のレシピ）」を
  **未使用の 12 seed soup** で測るCombined 検証（期待 +2.5k、±0.9k）。

## #499 合計の検証（run #512）: 元のレシピ比 +3,426（+2.7%）、未使用の 12 seed soup で

| 腕 | 4 tape 平均 | reach8192 合計 |
| --- | ---: | ---: |
| 元のレシピ（inclusive、5,000 局） | 124,636.2 | — |
| 今回のレシピ（exclusive、7,000 局） | **128,061.8** | gate 通過 |

- **+3,426**（内訳の期待値: 規約 +2,739、予算 +848 = +3.6k と整合）。checks（4 tape 合計の reach）は緑。
- 3 soup ずつの平均でも **128,401 vs 124,868 = +3,533（+2.8%）**。セッションの結論は
  「**排他的な価値規約 + 7,000 局**」で、tail 計器（4 tape、12 seed soup）での従来のレシピ比は +2.8%。
- ただし runner の best（128,406.8、seed 41〜52）は seed 運を含む絶対値なので、
  **以後の判定は「同じ run の control との差」で読む**。計器の標準形は **seed 集合を固定**（29〜40）して
  絶対値を比較可能にし、検証だけを別 seed で回す形にする。
- 残るノブ（予算 8,500、lr floor、batch、mix）はどれも期待効果 0.3〜0.8k で、計器（±0.7〜0.9k）に埋もれる。

## #499 予算の山は 8,500 局（run #513, #514）

標準の seed 集合（29〜40）× 4 tape、exclusive 規約:

| 予算 | tail_score_320 | reach8192 合計 |
| --- | ---: | ---: |
| 5,000 | 127,533.4 | 1,189 |
| 7,000 | 128,734.6 | 1,188 |
| 8,500 | **129,894.0** | 1,188 |
| 10,000 | 127,138.2 | 1,195 |

- 7,000 → 8,500 は +1,159 ± 395（4 tape すべて正）、8,500 → 10,000 は −2,756 ± 1,342（3/4 tape で負）。
  **山は 8,500 局**（∫lr = 1.40）。10,000 は reach8192 が +7 でも score は −2.8k。
- ただし 8,500 の選択は seed 29〜40 上で行ったので、**未使用 seed での確認が要る**（次の run）。
  確認が失敗したら 7,000 局に戻す。

## #499 8,500 局は未使用 seed で再現しない（run #515）— 予算は 7,000 局に戻す

12 seed soup（65〜76、未使用）× 4 tape、exclusive 規約: 7,000 局 128,958.8 vs 8,500 局 **127,253.8（−1,705）**、
reach8192 合計も 1,200 → 1,182。選択 seed（29〜40）の +1,159 は **seed 運**で、
2 soup の平均は −273。**採用予算は 7,000 局**（5,000→7,000 の +848 は別 seed 41〜52 でも +494 で再現済み）。
runner の best 129,894 は選択 seed 上の数字なので、以後の比較は同じ run の control との差で読む。

## #499 合計の第 2 回検証（run #516）: 未使用 seed 77〜88 で +3,483

元のレシピ（inclusive、5,000 局）124,997.9 vs 採用レシピ（exclusive、7,000 局）**128,481.1**。
seed 53〜64 の +3,426 とほぼ同値で、**合計の効果は seed 運ではなくレシピの性質**と確定した。
artifact は `/tmp/exclusive7000-seeds77-88.bin` に保存した。

## #499 規約単独（7,000 局同士、未使用 seed 89〜100）: +818（run #517）

inclusive 126,514.4 vs exclusive **127,332.6**。5,000 局での +2,739 より小さいが正で、
合計（+3,426 / +3,483 の 2 回の検証）と合わせると効果の内訳は
「規約 +0.8〜2.7k、予算 5,000→7,000 +0.8k、残りは seed 集合間の差（±0.9k）」と読むのが正直。
内訳の分解そのものが計器ノイズの内側にあるので、**採用判断は合計の 2 回の検証（+3.4k × 2）で行う**。

## #499 セッション最終状態（2026-12-16、run #486〜#517）

- **採用レシピ: 排他的な価値規約（`GAME2048_VALUE_EXCLUSIVE=1`）+ 7,000 局**（batch 6、lr 3e-4、
  restart 70、mid share 30、3 seed soup → 12 seed soup）。
  元のレシピ比 **+3,426 / +3,483**（未使用の 12 seed soup 2 組、4 tape、reach gate 緑）。
- 棄却したもの: 予算 8,500（選択 seed 上 +1,159 → 未使用 seed で −1,705）、lr hold 0.8、終盤だけ
  2-ply 自己対戦、soup からの 2 周目、凍結 bootstrap target（−27.8k）、∫lr 固定の入替え、
  取らなかった手の afterstate 学習、死にリワインド（−3,148）、deep start の空き数フィルタ（中立）、
  future weight 1.5 / 0.8（山頂は artifact 固有）、lr floor 0.2（−59）。
- **出荷ネット（`ai/solver/nn_weights.bin`）は未変更。** 採用するなら
  `/tmp/exclusive7000-seeds77-88.bin`（sha256 `2d8e986c…`）相当の soup を生成して
  golden と f32 を再生成する製品判断が要る。
- 標準画面（`.auto/screen.env`）: seed 29〜40 を固定し、control は採用レシピ。
  runner の best 129,894 は選択 seed 上の 8,500 局の数字なので、判定は同じ run の control との差で行う。
- 残る未試: priority replay（par の実装が要る）、MC target mix、per-move Adam。
  いずれも期待効果 1k 前後で、12 seed × 4 tape の計器（±0.9k）でも 2 回の検証が要る。

## #499 残課題の精査（2026-12-16）

- **priority replay**: #56 で 5 seed の平均 +525 ± 1,224（t=0.4、勝敗 2/5）。par では
  cross-game バッファが競合するため threadlocal 化が必要で、スレッド生成のたびに消える。
  事前確率が低く実装リスクが高いので見送り。
- **MC target mix**: n-step（有限版）が −12k（#438）。無限版も同方向と予想され、事前確率が低い。
- **temporal coherence**: #288 で 1-ply を −18%。run-queue の項目は古い。
- **batch 4**: #472 は 3 seed × 1 tape で −1,361（計器ノイズ ±1.4k の内側）で「閉じた」とされたが
  実際は未解決。12 seed × 4 tape（±0.9k）で再読する価値がある。

## #499 batch 4 は 12 seed × 4 tape でも負け（run #518）

127,929.1 vs control 128,734.6（−806）。#472 の −1,361 と同じ向きで、学習手数も 124.9M vs 129.7M。
**batch 6 は確定**（4 と 10 が下、6 が山）。

## #499 future weight 1.5 は 12 seed × 4 tape で同点・reach 減（run #519）

128,719.0 vs control 128,734.6（−16、同点）だが reach8192 は 1,167 vs 1,188（−21、許容 16 を超える）。
学習手数も 122.8M vs 129.7M。**w_r = 1（整合的な規約）が山頂**であることがこれで 12 seed の計器で確定。

## 罠: 非 keep の後は tree が採用コードに戻り、未採用コードの env ノブは黙って無視される

run #520（future weight 0.8）は control と **完全に同じ数値**（128,734.6、学習手数も同一）になった。
理由: #519 が checks_failed で tree が採用コード（future_weight 無し）に戻り、`GAME2048_FUTURE_WEIGHT` は
読み手が居ないので無視された。**env ノブを使う実験は、そのノブが今の tree にあることを run の直前に確かめる**
（`grep` するか、code を checkout し直す）。measure.sh の control cache は候補の env を見ないので、
この無効な run は control と同じ数字が出ることで分かる。

## #499 future weight の山は 12 seed 計器で確定（run #521）

| future weight | tail_score_320 | control との差 |
| --- | ---: | ---: |
| 0.8（即時マージ 1.25 倍） | 125,144.6 | **−3,590** |
| 1.0（整合的な規約、採用） | 128,734.6 | 0 |
| 1.5 | 128,719.0 | −16（reach8192 は −21） |

**w_r = 1 が山頂で両側が下る**。以前の単一 artifact の読み（+511 / −2,454）は両方とも seed 運だった。
理論（V の定義と `reward + V(after)` の順位付けが一致する点が最良）と実測が一致した。

## #499 replay は riskmix のノブではない（run #522 は即 crash）

`riskmix` は arg 7（replay_k）を読まない（`unreadSlot` が拒否、既定 30 のまま）。replay の再読は不要。

## #499 lr floor 0.2 は 12 seed 計器でも中立（run #524）

128,344.6 vs control 128,734.6（−390）。3 seed の −59 と同じで、**floor は 0.1 のまま**（山の形は平ら）。

## #499 採用レシピの artifact を保存した（2026-12-16 最終）

- `/tmp/kept-exclusive-7000-seeds29-40.bin`（sha256 `b80add8dbc5c34a430ddc0dbd3008c149da7f8a26506dd9b08f5ced38d3dec7d`）:
  排他規約・7,000 局・batch 6・seed 29〜40 の 12 seed soup。標準の 4 tape で 128,734.6。
- `/tmp/exclusive7000-seeds77-88.bin`（sha256 `2d8e986cb9100eb1…`）: seed 77〜88。4 tape で 128,481.1、
  元レシピ（inclusive、5,000 局）の 124,997.9 に対して +3,483。
- 出荷するには soup を `ai/solver/nn_weights.bin` に置き、golden と f32 artifact を再生成する（製品判断）。

## #499 deep start を 4096 以上に絞るのは中立（run #525: −359）

128,375.4 vs control 128,734.6。2048 tier の開始盤面は 27% あったが、抜いても点数は動かない
（学習手数は 129.7M → 114.6M と減る）。#487 の「下へ広げても同じ」と合わせて、**2048 tier は中立**。
コストが下がる分だけ絞る価値はあるが、計器の内側なので既定は変えない。

## #499 重みの EMA（Polyak averaging）は 12 seed 計器で −1,256（run #526）

- 仕組み: `GAME2048_EMA=<decay>`（`ai/solver/nn_main.zig` の `emaBlend`）。par の 1 バッチごとに
  `ema = decay*ema + (1-decay)*net` を更新し、最後に ema を保存する。既定 0 は bit-identical
  （30 局の重み sha `448b0580…`）。
- 結果: decay 0.995（直近 ~200 バッチ = 7,000 局の最後の 17%）で **127,479.1 vs control 128,734.6（−1,256）**。
  学習手数は同一なので、差は平均化そのもの。**closed**（このレシピでは net は最後まで改善しており、
  尾を平均すると情報を捨てる。lr が 10% で止まるから尾がノイジー、という仮説は外れ）。
- コードは未採用で、run #526 の試行（`git cherry-pick -n 914ceb6`）に保存されている。

## #499 収束: この計器で読めるノブはもう無い（2026-12-16）

12 seed soup × 4 tape（±0.7〜0.9k）で読んだ残りのノブはすべて 0 か負:
batch 4（−806）、lr floor 0.2（−390）、lr hold 0.8（+297, reach −6）、deep start の tier 絞り（−359）、
EMA（−1,256）、future weight 0.8/1.5（−3,590 / −16）。
規約と予算（5,000 → 7,000）だけが正で、どちらも未使用 seed の検証を通った。
これ以上は 1) 新しい機構（priority replay、MC mix、per-move Adam: 実装が重く事前確率が低い）、
2) net の形（容量は 2 回閉じた）、3) 出荷判断、のいずれかで、同じ計器でのノブ探索は終わり。

## #499 momentum（β 0.5、スケール正規化）も 12 seed 計器で −2,582（run #527）

- 仕組み: `GAME2048_MOMENTUM=<beta>`（`ai/solver/nn_main.zig` の `momentumStep`）。
  `vel = β·vel + (1−β)·Δ`、`net = before + vel`（(1−β) で定常状態のスケールを SGD と同じに保つ）。
  既定 0 は bit-identical（30 局の重み sha `448b0580…`）。
- 結果: β=0.5 で **126,152.2 vs control 128,734.6（−2,582）**。**closed**。
- まとめ: 最適化器の軸（batch サイズ、Adam、重みの EMA、ステップの momentum）はすべて SGD batch 6 に負ける。
  このレシピでは「1 バッチ 1 ステップの素の SGD」が最良で、方向の平滑化も位置の平滑化も効かない。
  コードは run #527 の試行（`git cherry-pick -n 650d47a`）に保存。

## #499 フルゲームでは規約の利得は消える（過適合チェック、320 局、tape 29000）

すべての判定を rung 2048 開始の tail 計器で行ってきたので、フルゲーム（`EVAL_RUNG` なし、320 局、
同じ tape）で確かめた:

| net | full-game avg | reach8192 | 同梱 net との差 |
| --- | ---: | ---: | ---: |
| 同梱 net | 150,274.1 ± 1,314.7 | 295/320 | — |
| 12 seed soup、inclusive 5,000 局 | 153,485.6 ± 1,494.8 | 300/320 | +3,212 |
| 12 seed soup、exclusive 7,000 局 | 153,038.6 ± 1,100.2 | 302/320 | +2,765 |

- **2 つの soup の差は −447 ± 約 1,850**。tail 計器の +3,483 はフルゲームに移らない。
  −447 は 0.24σ なので +3.4k を強く否定はしないが（95% CI は約 −4.1k〜+3.2k）、確認もできない。
- 一方、**どちらの soup も同梱 net より +2.8〜3.2k（各 1.7〜2.2σ）**。つまり start-mix 微調整
  （12 seed soup、5,000〜7,000 局）自体はフルゲームでも効いている。
- 読み: tail 計器は「2048 以降の立ち回り」だけを測るので、**終盤の粘りを買って前半を犠牲にする
  レシピを有利に見せやすい**（規約はまさに終盤の忍耐を強める）。フルゲームの reach8192 は 302 vs 300 と
  ほぼ同じで、違いは score の分布に出ている。
- **プロセスの教訓: tail 計器で keep を宣言する前に 1 tape のフルゲーム確認を挟む**（320 局 ≈ 3.5 分/腕）。
  今後は `checks.sh` にフルゲームの A/B を足すのが筋だが、1 腕 3.5 分の追加なので標準画面に組み込める。
