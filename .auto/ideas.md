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
