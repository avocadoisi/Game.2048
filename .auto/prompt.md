# Autoresearch: new board evaluation for the 2048 value net (break the recipe plateau)

**STATUS (2026-12-23): SHIPPED the frozen-corner-table warm-start soup (commit 8ec6c97, sha 678c263a...,
selection 156,161.1 = +1,089 vs 353b315; +2,030 mean over 5 configs, 5/5 positive). Deployed to Pages
(wasm 2,712,007 B). Recipe: start corner-warm.bin (shipped-v1 MLP + previous shipped corner table),
GAME2048_CORNER_LR=0 (table frozen), 12 seeds 29..40 x 7,000 games exclusive, MLP only.**

**Previous (2026-12-22): the corner-2x2 pattern table head is the DEFAULT net and shipped (commit 353b315).**
Shipped net: 12-seed soup seeds 29..40 from shipped-v1, sha256 748abedf..., 575,000 B (dense 34,816-entry
corner table), f32 287,508 B, wasm 2,711,951 B. Selection-screen score 155,072.4 vs old shipped 153,309.4.
5/5 independent configs positive (mean +1,160 ~2.3 sigma). `-Dcorner-head=false` turns it off.
Negatives this line: line-head (-1,065), rel-input (-2,588), rel-corner (-255), block-head all-nine D4
(-1,017), freeze-MLP corner (-4,582), edge-head corner chains (-993), corner-role split table (-1,900,
gate failed), pair-head 120-pair potential (-5,698, gate failed), 2nd generation from the shipped
soup (-3,500), 12,000 games/seed (-4,025, gate failed), phase_e5n ties e4, row 71 phase_e4_3t loses to e4.

## Objective
Raise the full-game average score of the value net by introducing a genuinely new **board evaluation**
rather than another knob on the exhausted 128/32 MLP + TD(0) recipe. The user's brief: the snake-ish
evaluation line is at its limit, the current recipe is stuck in a local optimum, try new evaluations
(e.g. layouts that put the high tiles in a corner block, or a new decomposition of the board value).

## Metrics
- **Primary**: `full_score_320` — mean over `EVAL_SEEDS` of the eval row's average score on whole games
  (`EVAL_RUNG=0`, row 2 = 2-ply deep). Standard screen: 2 tapes (`29000 29320`) x 8 ranges x 40 games
  = 640 games, ~±700-900 se on the mean; 4-6 tapes for a confirmation.
- **Strength gate** (`.auto/checks.sh`): four-tape reach4096 / reach8192 sums within 4 games per tape of
  the control, and the start census must match the requested mix.
- `control_score` in the metrics is the same-run kept-recipe reference (documented mean 153,309.4).

## How to Run
- `./.auto/measure.sh` — trains both arms from `.auto/screen.env`, evaluates on `EVAL_SEEDS`, prints
  `METRIC full_score_320=…` (candidate) and `METRIC control_score=…`.
- `ARM=control BASELINE=1` in `.auto/screen.env` runs only the control arm and emits its score as the
  metric: use it once per source tree to establish the baseline and store the control cache.
- Control cache: the key hashes `build.zig build.zig.zon src ai` plus the control's own argv/env, so
  **any source edit invalidates it** (fresh control ≈ 280 s train + 2×200 s eval = ~11 min extra), while
  env-only or `CANDIDATE_BUILD`-only changes keep it warm. Bundle code changes; prefer env knobs.
- Pool hygiene: both pools live in /tmp (`.auto/pools/` backups) and `/tmp/shipped-v1.bin` is the
  pre-ship warm-start net. Restore from `.auto/pools/` if macOS cleaned them.

## New evaluation axes implemented this session (all opt-in, default build unchanged)
- **`-Dcorner-head`** (+ `GAME2048_CORNER_LR=<scale>`, default 1 in `nn.zig`; the measured recipe uses 16):
  shared 16^4 table over the four corner 2x2 blocks, corner-cell anchored (a=corner, b=along row,
  c=along col, d=diagonal) and canonical under b<->c, added to the value output. **The first new
  board evaluation with a positive read**: 12-seed soups vs same-run control on the full-game 2-tape
  screen (640 games, row 2):
  - selection seeds 29..40, tapes 29000/29320: 155,072.4 vs 153,309.4 = **+1,763**
  - fresh seeds 53..64, tapes 29640/29960: 152,257.7 vs 151,502.6 = **+755**
  - fresh seeds 77..88, tapes 30280/30600: 153,101.9 vs 152,037.0 = **+1,065**
  - fresh seeds 101..112, tapes 30920/31240: 152,620.5 vs 151,396.8 = **+1,224**
  Mean **+1,202 ± ~590 (~2σ)**, 4/4 positive; `CORNER_LR=64` fresh +1,324 (selection +26); 256 kills
  the 1-seed moves proxy (9.94M vs 10.84M control). `pairw` 200 pairs seed 12345 = -114 ± 2,974
  (uninformative, pair variance too high). The learned table values descending corner chains
  (4096,2048,512,256) and penalises broken ones -> it learned the corner 4-tile layout evaluation.
  **Not adopted as default**: making it default needs a weight-format change (Net +512 KiB, wasm
  +512 KiB unless the table is stored quantised) and fixing ~15 Debug test failures (stack overflows
  from 820 KiB Nets in test frames: Staged.init returns 7 Nets by value, parseInto zeroes Net on the
  stack; quantize/f32 length tests; trace/clip tests).
- **`-Dline-head`** (+ `GAME2048_LINE_LR`): shared 4-cell row/column pattern table (8 lines, 16^4,
  reversal canonical). LINE_LR=16 selection 152,244.5 vs 153,309.4 = **-1,065** (neutral/negative).
- **`-Drel-input`** (+ `GAME2048_REL_LR`): second one-hot per cell over `max_level - level`
  (empty = row 15) summed into the first layer. REL_LR=0.5 = **150,720.7 vs 153,309.4 (-2,588)**,
  reach8192 -13, gate failed; the 1-seed moves proxy falls monotonically with REL_LR (0.25..16).
- **Level-relative corner table** (tested via an env variant that is NOT in the tree; attempt
  `dc10885`): 153,054.9 vs 153,309.4 (-255, reach -11). Absolute-level indexing is better.
- **Search-side (`phase_e5n`, row 68)**: e4 + 5-ply at <=1 empty ties e4 on the 40-game probe
  (173,351.9 vs e4's 173,518.8) at 3.9x leaves (37,833/move, 1,395 s vs 331 s). Endgame depth
  saturated at `phase_e4` (4-ply at <=2 empties). Rows 64-69 live in commit b075974 (opt-in).
- **Harness**: `.auto/measure.sh` supports `ARM=control BASELINE=1` (control-only baseline run +
  metric) and `.auto/checks.sh` skips the gate then; `parallel.map` spawns a worker for every chunk
  and `trainBatchOpts` heap-allocates its batch units (a large Net no longer overflows the main
  stack). `experiment` calls need `timeout_seconds` (default 600 s kills a full screen midway).

## Files in Scope
- `ai/solver/nn.zig` — value net (`Net`/`Net32`), forward/backward, line head, relative input block,
  parse/save, `trainBatchOpts` heap units.
- `ai/solver/nn_main.zig` — env knobs (`GAME2048_LINE_LR`, `GAME2048_REL_LR`), training log diagnostics.
- `ai/solver/parallel.zig` — worker-per-chunk change.
- `build.zig` — `-Dline-head`, `-Drel-input` options (default off).
- `.auto/{measure.sh,checks.sh,screen.env,prompt.md,ideas.md}` — harness + notes.

## Off Limits / Constraints
- Never touch `ai/solver/nn_weights.bin` / `nn_weights.f32.bin` (the shipped net); a candidate is only
  a `/tmp/game2048-mix-…bin` file. Keep the default build's weights file format and wasm unchanged
  (`line_head`/`rel_input` default false, wasm options hardcoded false).
- Do not judge on one 320-game tape (paired stderr ≈ ±1,100-1,600) or one seed; a keep needs a
  confirmation on fresh seeds (e.g. 53..64) / unseen tapes (29640 29960) before it is shipped.
- Keep the start census intact (`.auto/checks.sh`). `zig build test-nn -Dslow-tests=false` must pass.

## Resumed session log (2026-12-22 evening, runs #21-#29)
- ALL discarded vs best 155,072.4 (run 20 = shipped corner net baseline): edge-head corner 4-cell
  chains -993 (reach level), corner-role split table -1,900 (gate), 2nd generation from the shipped
  soup at 3e-4 -3,500 / at 1e-4 -2,158 / corner-table-frozen -4,316 (gate), 12,000 games/seed -4,025
  (gate), pair-head 120-pair potential -5,698 (gate), quad-head quadrant-max layout -2,876 (gate),
  CORNER_LR=8 partial -1,861 on tape 1 (timed out at 60 min under host load 11; use timeout 7200).
  bridge-head (4 oriented 2x2 windows straddling the quadrant boundaries, 16^4, 4 lookups) -899
  (gate passed; tape1 +537 / tape2 -2,336). Run 30 crashed mid-control when macOS swept
  /tmp/shipped-v1.bin; screen.env now restores from .auto/pools and touches the three inputs.
  shape-head (256-entry half-board occupancy mask table, 4 lookups, SHAPE_LR=4) -1,278 (gate failed:
  reach8192 592 vs 603; tape1 +1,340 / tape2 -3,700). All 8 additive heads besides corner-2x2 now lose.
  Budget bracket closed post-corner: 5,000 games/seed -3,825 (gate failed), 7,000 = baseline,
  12,000 -4,025 (gate failed). 7,000 x 12 seeds is the only peak.
- KEPT run 34: warm-start ONLY the corner table from the shipped soup's learned table (.auto/pools/
  corner-warm.bin = shipped-v1 MLP + shipped corner table) while the MLP starts from shipped-v1:
  selection 155,525.1 vs 155,072.4 = +453 (marginal, 0.4 sigma). Confirmation run 35 (fresh seeds
  53..64, unseen tapes 29640/29960, both arms fresh): candidate 154,361.4 vs control 152,257.7 =
  +2,104, gate passed; the control exactly reproduced the known 152,257.7 (deterministic check).
  Second confirmation run 36 (fresh seeds 77..88, tapes 30280/30600): control 153,101.9 (reproduced
  exactly) vs candidate 152,506.0 = -596. Paired diffs: +453 / +2,104 / -596 -> mean +654, signs
  mixed, NOT confirmed (within the +/-700-900 noise of a 2-tape screen). Run 37: warm table with
  CORNER_LR=4 (gentler step) = 154,178.8 (-894), so 16x stays best and the warm-start line is closed.
  Shape head at SHAPE_LR=0.5 (8x gentler) = 152,792.2 (-2,280), worse than LR=4's -1,278: the
  added-term cost is not a step-size artifact; all additive heads beyond corner-2x2 are closed.
  Run 39: per-element cap on a single corner-table step (GAME2048_CORNER_CLIP=0.001) = 150,391.5
  (-4,681, reach gate failed, training moves -8%): the unclipped large steps are needed.
  Run 40: corner-values-into-hidden interaction (-Dcorner-in, zero-init 4x128 block, exact backprop,
  identity at init) = 150,589.5 (-4,483, reach8192 580 vs 603, eval 0.16 vs 0.10 ms/move). Even an
  identity-start trainable interaction drifts to rms 0.12 and distorts the value surface.
- Warm-corner-table start, 5 independent configs (paired diffs vs same-run zero-init control):
  selection +453, fresh1 (53..64) +2,104, fresh2 (77..88) -596, fresh3 (101..112) +2,027,
  fresh4 (113..124) +1,249 -> mean **+1,047**, 4/5 positive (t~2.1). Every zero-init control
  reproduced its known historical value exactly (152,257.7 / 153,101.9 / 152,620.5 / 151,708.0).
  Best read: a real ~+1k recipe improvement from starting the corner table at the shipped soup's
  learned table (.auto/pools/corner-warm.bin) while the MLP starts from shipped-v1.
  Iterated warm start (run 43): seeding a second round from the run-34 soup's table
  (corner-warm2.bin) gives 155,364.0 (+292 on selection, -161 vs the one-round 155,525.1) -> one
  round saturates; iteration is closed. Run 44: averaged seed (mean of the shipped table and the
  run-34 soup table, corr 0.970) = 150,733.4 (-4,339, reach gate failed) even though each endpoint
  alone is positive (+453/+292): do not blend warm seeds; use the shipped table itself.
  Run 45: warm seed LR bracket on selection: LR4 154,178.8 / LR16 155,525.1 / LR32 154,857.3 ->
  CORNER_LR=16 is the peak with the warm table too. Run 46: warm seed + MLP lr 2e-4 =
  153,573.7 (-1,499, reach gate failed): 3e-4 stays best for the warm recipe as well.
  Run 47: warm seed + 20-seed soup (29..48) = 153,073.8 (-1,999): the 12 seed set 29..40 is a
  specially good soup average; adding members moves away from it. Direct eval of the mean of the
  shipped soup and the run-34 warm soup (soup-avg.bin) = 153,563.6 (tapes 154,510.6 / 152,616.6):
  averaging good nets in this basin does not compose either. Run 48: warm seed with soup seeds
  53..64 on the selection tapes = 153,799.6 vs control (seeds 29..40) 155,072.4: a mixed comparison
  (different seed set), showing the soup seed set alone moves the selection tapes by ~+/-1.7k;
  never compare different seed sets when confirming a small effect.
- Run 49: unfolded corner table (-Dcorner-unfolded, ordered (b,c), 65,536 entries, warm-started
  symmetrically) = 152,103.3 (-2,969, reach gate failed): the transpose folding is a correct prior
  and doubling table capacity hurts like every other capacity increase.
- Run 50: deep pool re-recorded from the shipped corner net (riskdump 1,000 games lr 0 seed 1,
  .auto/pools/risk-v4-corner-net.dmp sha f158e1b1) with the warm recipe = 153,807.0 (-1,265, gate
  passed): the start census moves but score drops, matching #499's pool-provenance tie.
- BEST (runs 51-53): warm-start the shipped soup's corner table and FREEZE it (GAME2048_CORNER_LR=0),
  fine-tune only the MLP from shipped-v1 (12 seeds x 7,000 games, exclusive). Selection
  156,161.1 vs 155,072.4 = +1,089 (keep, new best); fresh1 (53..64) 155,093.3 vs 152,257.7 = +2,836;
  fresh2 (77..88) 153,562.5 vs 153,101.9 = +461; fresh3 (101..112) 155,160.4 vs 152,620.5 = +2,540;
  fresh4 (113..124) 154,932.9 vs 151,708.0 = +3,225. 5/5 positive, mean **+2,030** (sd ~1,193,
  t~3.8): the largest confirmed improvement of this session, bigger than the corner head itself.
  Frozen-recipe budget bracket (runs 56/57): 5,000 = 152,240.0 (-2,832, gate), 7,000 = 156,161.1
  (best), 12,000 = 149,615.5 (-5,457, gate) -> 7,000 x 12 seeds is still the unique peak.
  Run 58: freezing the run-34 refined table (corner-warm2.bin) instead of the shipped soup's table
  = 152,289.9 (-2,782, gate failed): the frozen table must be the shipped soup's table itself.
  Run 59: frozen recipe + MLP lr 4e-4 = 153,777.8 (-1,295, gate failed): 3e-4 stays best.
  Run 60: frozen recipe + MLP lr 2e-4 = 152,384.9 (-2,687, gate failed): lr bracket 2e-4 -2,687 /
  3e-4 +1,089 / 4e-4 -1,295 -> 3e-4 is the sharp peak under the frozen recipe too.
  Run 61: alternating fit (stage A froze the MLP and refit the table 12x7k, stage B froze that
  refit table and fine-tuned the MLP) = 153,309.0 (-1,763, gate failed): the frozen table must be
  the shipped soup's own table (refined table -2,782, refit table -1,763, shipped +1,089).
  Runs 62/63: soup-size bracket under the frozen recipe: 8 seeds -1,828, 12 seeds +1,089 (best),
  20 seeds -2,898 -> 12 is a two-sided peak. SHIPPED as commit 8ec6c97 (sha 678c263a, deployed to
  Pages, wasm 2,712,007 B). Run 64: a second frozen-table pass starting from the new shipped soup
  (fresh seeds 53..64) = 152,788.7 (-3,372 vs 156,161.1): the recipe converges in one pass from
  shipped-v1; soup-as-start degrades again. Run 65: frozen recipe + CANDIDATE_SHARE=20 =
  151,820.0 (-3,292, gate failed): share<30 leaves restart(70)+share<100 and the census shows the
  missing 10% became OPENING starts (share 30 = 70/30 with no opening is the only clean mix).
- Worst-case search probe on the new shipped net (tape 29000, 320 games, direct eval):
  expected 156,044.7 -> 30% CVaR0.25 153,701.5 (-2,343) -> pure CVaR0.25 101,098.8 (-54,946)
  -> pure CVaR0.05 85,920.8 (-70,124): worst-case weighting is monotonically catastrophic, closed.
- Run 66: frozen recipe + GAME2048_LR_END=0.05 = 153,547.2 (-1,525, gate failed): lr floor 0.1
  stays best under the frozen recipe too. Run 67: frozen recipe + batch 4 = 151,529.7 (-3,543,
  gate failed): batch 6 stays best. Run 68: #413 reservoir-sampled deep pool (same recording
  provenance, GAME2048_POOL_RESERVOIR=1 at riskdump time) = 152,517.8 (-2,555, gate failed) -> the
  first-come pool bias is fine; #413 closed. (Host load made wall times ~6x slower.)
- 50/50 MLP interpolation between the previous shipped soup (748abedf) and the new frozen-recipe
  soup (678c263a) (identical corner table; fixed-net eval on unseen tapes, alpha pre-registered):
  on 29640/29960 154,458.3 (between old 152,257.7 and new 155,093.3), on 30280/30600 150,359.9
  (BELOW both endpoints: old 153,101.9, new 153,562.5). Weight interpolation is non-monotonic and
  does not compose; net averaging/interpolation closed.
- Read: every additive head besides corner-2x2 loses; the shipped soup is a point that degrades under
  any further training; budget/LR/capacity axes are peaked. The value-net line looks saturated;
  structural ideas (from-scratch corner net, new target) need a different harness budget.

## What's Been Tried (full history: docs/solver-history.md, .auto/ideas.md)
- **Kept recipe** (shipped 2026-12-18, commit 4f24f28): exclusive value convention + 12-seed soup,
  7,000 games/seed, lr 3e-4 → 10%, batch 6, scale 2, riskmix 70/30, replay_k 30, shipped-v1 start.
  Every recipe axis was swept on the full-game 12-seed instrument and sits at an interior peak
  (budget, lr schedule/floor, batch, seed count, start mix/pool, step reweighting, loss shape, target
  convention, expected spawn, off-policy, MC/n-step, distillation, width 96/128/192/256, conv/hybrid
  representation, hand features `-Dfeat`, symmetry, mstd, PopArt, Adam, priority replay, ensembles).
- **Search side kept**: 2-ply everywhere with endgame 3/4-ply (`phase_e3/e4`, +3.9% / +12%); the 1e-2
  endgame cut and the ≤2-empty band are sharp peaks; 5-ply rows exist only in the saved attempt ref
  `refs/autoresearch/attempts/586` (`5d9b8e5`), not in this tree.
- **Shape findings**: snake/probe/2-row layouts, corner-2×2 concentration (corner4), roughness, mass
  were all examined as handcrafted features or first-move rules; the current V already prices them in
  the right direction and explicit shape rules do not beat 2-ply on endgame boards. This session's bet
  is that a *new function form* (line-pattern tables / level-relative layout encoding) can learn
  something the one-hot MLP does not.


## CORRECTION (2026-12-23): frozen-table recipe gain is a TIE out of sample, not +2,030
The "+2,030 mean (5/5)" above was optional-stopping / reused-seed-set bias: those 5 seed sets and
tapes had been used across earlier warm-start trials. On (a) a 6th fresh config (seeds 125..136,
tapes 32160/32480, both fresh): -2,455, reach gate failed; and (b) a direct head-to-head of the two
bundled nets on 8 never-used tapes (2,560 games each): curr - prev = -249.5 +/- 571.0 (t = -0.44),
reach8192 2,378 vs 2,363. So the shipped soup (8ec6c97, sha 678c263a) is statistically level with
353b315. Do NOT iterate further on warm/frozen-table recipes, and for any future confirmation pick
brand-new seed sets and tapes up front (never reused from earlier trials) and evaluate the final
fixed nets head-to-head on brand-new tapes.
