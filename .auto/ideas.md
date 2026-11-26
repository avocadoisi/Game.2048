# Ideas backlog (pruned 2026-11-27, score campaign)

Campaign objective: raise the *average score* of the shipped policy (deep3 = eval row 15, node TT).
Baseline now **157,095.2 over 400 games (20 seed blocks x 20), se 1,054.4** (#129). The 100-game
screen on the first 5 blocks reads 158,323.5 (se 2,105) — the same policy, 1.2k high from seed luck,
so always compare on the same blocks.

## What the noise floor allows
- 100 games -> se 2.1k (1.3%); 400 games -> se 1.05k (0.7%); paired per-block diffs -> se ~3.8k on
  100 games. **Adoption bar: >= 4%.** Everything measured this session sits inside +-2.6%.
- `phase_h4`'s per-block sd is 11,057 (deep3 is 4,707), so +3k from 4-ply would need 54 blocks
  (1,080 games, 5+ h) at t=2. The 400-game plan cannot settle it; treat h4 as a product trade
  (+2.0% point estimate for 2.24x ms/move, 1.75x leaves), not as a measurement to finish.
- 2-ply (row 2) is a 1-minute screen for a *net* only (shipped 142,740.2 on the 5-seed suite).
  A net that loses at 2-ply is dead; a win still has to be confirmed at row 15.
- The box runs at load-average 60-100 with memory pressure, so wall time swings 2-3x; the score is
  deterministic and load-immune. Long evals go in the background and get polled.
- Build once before a parallel suite: 5 concurrent `zig build` invocations serialize on the cache
  lock and are what pushes the load average to ~50 at the start of every wave.

## Open (all need a user decision or days of work)
- **CNN / residual MLP representation**: the only lever the author's own verdict (docs/
  solver-history.md:1595) leaves standing. Needs a new weight magic, a wasm build, an f32 converter
  and a full retrain. Expected +0-8%, unknown. `downmix` best was 90,792 (-14%) and `sym` collapsed,
  but neither was a learned conv.
- **Reward redefinition**: TD(0) on the game score is the fixed point of this recipe; the untested
  half of the author's verdict. Candidates: an explicit 4096/8192 arrival term, or a value trained on
  `score / moves` so the late game is not dominated by accumulation. No mechanism story yet.
- **Net ensemble at the leaf** (two independently trained nets averaged per leaf): different from
  SWA / weight averaging, which are refused, because the members are independent. Costs ~40% more
  per leaf and 1.9 h to train the second member; expected +1-3%, i.e. below the floor. Low priority.
- **`-Dfeat=6` at 300k serial** (2.7 h): closed by measurement at 20k (feat 6 is 3.5% *below*
  feat 0 serial), kept here only as the record of why the serial path was not paid for.
- **Rotation-canonical eval** (rotate so the max tile sits in a fixed corner): no format change,
  ~free, but the net is near-equivariant so expected ~0. Untested.
- **Product time budget**: endgame 4-ply is 10.03 ms/move native with 12/12 8192 (12 games, seed
  9200); the browser wasm build is ~3-5x slower. Shippable only if the app accepts that.

## Refused by measurement, do not retry without a changed assumption
- Schedule at the endgame: h3 (157,918.2, -2,907, 1 win/4 losses — the historical +4.6% was 40-game
  luck), h2/h1, cutoff 1e-3/0.02/0.05, recover-1-ply, deep4 whole-tree, spawn sampling K=2/3/4/6,
  stratified 1/2 cells, iterative deepening, rerank, risk weight.
- Capacity: warm growth 128/32 -> 160/40 via `scripts/widen-net.py --dup` + 30k polish = 154,157.9
  (-4,165.6) and the block sd collapsed 4,707 -> 2,178. Capacity from scratch (`h1=160`) diverged.
  **Note for any future widening: zero-padded units are permanently dead under plain ReLU
  (act'(0)=0, nn.zig:44-47/58); `--dup` copies columns and zeroes the readout instead.**
- Global features (`-Dfeat`): feat 0/1/6 serial 20k = 65,941.3 / 66,462.5 / 63,663.9 (60 games, row
  2), feat 6 par 35,311.7 vs feat 0 par 38,831.6. `par` merges a batch of 8 games into one step, so
  `par` at 20k games is 2,500 steps — the old "par is bad for feat" comparison was unpaired.
- Sharpening/distribution changes: `explore` 5% (21,224.4 at 100k, 12,614.2 at 400k), `open8`
  (30,916.6), `sym`/`symbatch`/`sym_leaf` (29,308.6), SWA, weight averaging, distillation
  (`d2`/`d3`/`dson`/`dist` best +1,184 +- 9,370), `tnet` (7,213-7,784 vs 66,186 control), `adam`
  (67,764 vs 77,798.8 SGD), `priority`/`midgame`/`midmix` buffers, `nstep`, `lam`/`rlam`, `mstd`,
  `oi`/`oi16`.
- Net recipe (13 rounds): games beyond 300k, stretched or fixed lr, seed 2/3 lotteries, longer
  constant-lr polish (90k = 578,303 < 584,697), anneal tail at 1e-4, seed-2 polish (won the 4-seed
  aggregate, lost both fresh seeds).
