# Ideas backlog (pruned 2026-11-26, score campaign)

Campaign objective: raise the *average score* of the shipped policy (deep3 = eval row 15, node TT).
Baseline 158,323.5 over 100 games (5 seeds x 20), se 2,105. Closed out: the latency campaign
(4.06 -> 0.404 ms/move CPU, 23.7x wall; see `.auto/prompt.md` and the log for every refused edit).

Measurement rules learned here:
- 100 games (5 seed blocks x 20) -> se ~2.1k on deep3; paired per-seed se ~3.8k. `phase_h4` looked
  like +2,997 and `phase_h3` like -2,907 on the same suite; neither is distinguishable from 0.
  Anything below ~4% needs 400+ games. Do not spend a 30-min run on a 2% claim.
- 2-ply (row 2) is a 1-minute screen for a *net* (shipped 142,740.2 on the 5-seed suite). A net that
  loses at 2-ply is dead; a net that wins at 2-ply still has to be confirmed at row 15.
- The box regularly runs at load-average 60-90 with 60% idle CPU (memory pressure), so wall time
  swings 2-3x; the score itself is deterministic and load-immune. Launch long evals in the
  background (`&` in a subshell survives the tool call) and poll the log.

## Open, with a mechanism
- **Warm capacity growth** (in progress, #128-era): `scripts/widen-net.py --dup` grows 128/32 ->
  160/40 keeping the value bit-identical while the new units are *alive* (zero-padded units are
  permanently dead under plain ReLU: act'(0) = 0, so w1_new never leaves 0). Then a 30k polish at
  lr 3e-4. 2-ply screen after 30k: 146,456.6 vs 142,740.2 (+2.6%), 8192 91/100 vs 87/100. Needs the
  row-15 number, then a second 30k pass, then a holdout check on seeds 9700/9720.
- **Global features under `par`** (`-Dfeat`): the author's own verdict (docs/solver-history.md:1595)
  is that only the input representation or the reward system can still move the net, and `-Dfeat`
  is the representation half -- but `parSupported` (ai/solver/nn_main.zig:779-793) refuses feature
  builds because "feat 1, 100k games, sqrt rule: 27,433 under `par` vs 81,959 serial". That is a
  bug report, not an explanation: the batch merge in `trainBatchOpts` flattens the whole `Net`
  struct (ai/solver/nn.zig:3735-3750), so `wf` *is* merged. Find the real cause and `-Dfeat=6` at
  300k+60k under `par` (1.6 h) becomes testable. Serial is 6x slower and not affordable.
- **`phase_h4` at 400 games**: the only schedule with a positive point estimate (+2,997, 4/5 seeds).
  A 400-game paired run (8 seeds x 50 games, ~50 min at today's load) would settle it. Worth doing
  if a quiet window appears or if another change needs the same long run.
- **CNN / residual MLP representation**: needs a new weight magic, a wasm build, an f32 converter
  and a full retrain. Expected +0-8%, unknown. The docs' `downmix` best was 90,792 (-14%) and `sym`
  collapsed, but neither was a learned conv. Only with a user decision.
- **Rotation-canonical eval**: rotate the board so the max tile sits in a fixed corner, rotate the
  move back. No format change, ~free, but the net is near-equivariant so expected ~0. Untested.
- **Product time budget**: endgame 4-ply is 10.03 ms/move native with 12/12 8192 (12 games, 9200).
  Only shippable if the app accepts ~3-10 ms/move in the browser -- user decision, and the browser
  wasm build is ~3-5x slower than native.

## Refused, do not retry without a changed assumption
- Sharpening/distribution changes: `explore` 5% (21,224.4 at 100k, 12,614.2 at 400k), `open8`
  (30,916.6), `sym`/`symbatch`/`sym_leaf` (29,308.6, "symmetry is information destruction here"),
  SWA, weight averaging, distillation (`d2`/`d3`/`dson`/`dist` best +1,184 +- 9,370), `tnet`
  (7,213-7,784 vs 66,186 control), `adam` (67,764 vs 77,798.8 SGD; fix is per-move Adam, untested
  and 93M steps), `priority`/`midgame`/`midmix` buffers, `nstep`, `lam`/`rlam`, `mstd`, `oi`/`oi16`.
- Search: spawn-count cutoffs, iterative deepening, spawn sampling, rerank, risk weight, deep4
  whole-tree, tile-gated depth, TT associativity. Leaves and score are decoupled in both directions.
- Net recipe (13 rounds): games beyond 300k, stretched or fixed lr, seed 2/3 lotteries, capacity
  from scratch (`h1=160` diverged), longer constant-lr polish (90k = 578,303 < 584,697), anneal tail
  at 1e-4, seed-2 polish (won the 4-seed aggregate, lost both fresh seeds).
