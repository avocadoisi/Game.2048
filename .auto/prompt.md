# Autoresearch: raise the 2048 value net's full-game score (twelve-seed soups, full-game instrument)

## Objective
Improve the playing strength of the shipped value net (128/32 MLP, TD(0) + risk-start fine-tuning) as
measured by **whole-game score**, without overfitting to any one seed set or spawn tape.

## Metrics
- **Primary**: `full_score_320` — the mean over `EVAL_SEEDS` of the 2-ply eval's avg score, where every
  eval game starts at the opening (`.auto/measure.sh` with `EVAL_RUNG=0`). The screen standard is two
  tapes (29000, 29320) ≈ 17 min/run with a warm control; a confirm is four to six tapes.
- **Strength gate** (`.auto/checks.sh`): the four-tape reach4096 / reach8192 sums must stay within
  4 games per 320-game tape of the control (summed tolerance `4 * tapes`), and the start census must
  match the requested mix.
- Secondary: `tail_score_320` (rung-2048 starts; faster, but it only sees play after 2048 and so
  over-rewards endgame patience — never make a keep on it without a full-game confirmation).

## Current recipe (kept, verified out of sample)
- Exclusive value convention (`GAME2048_VALUE_EXCLUSIVE=1`, commit 56b1911): the TD target is
  `next.reward + V(next.after)` and a terminal one is `0`, so `reward + V(afterstate)` — what the
  policy and every search level rank by — is the true expected score instead of counting the
  immediate merge twice.
- Budget 7,000 games, batch 6, lr 3e-4 linear to 10%, riskmix 70 deep / 30 mid, 12-seed soup
  (seeds 29..40 on the standard screen), `par` + batch_scale 2, replay_k 30.
- Measured on 4 full-game tapes vs the previous recipe (inclusive, 5,000 games): **+2,993**
  (convention +1,761, budget +1,231). Tail instrument agreed (+3,483).
- **Shipped** on 2026-12-18 (commit 4f24f28): `ai/solver/nn_weights.bin` is this soup (sha
  `b80add8d…`), `nn_weights.f32.bin` regenerated, the nn / nn2 goldens in `solver.zig` re-recorded.
  Full-game four-tape average 152,422.7 against the previous shipped net's 149,550.7 (+2,872).
  Every screen now warm-starts from this new net, so the old control cache entries miss.

## How to Run
- `./.auto/measure.sh` — trains both arms, evaluates on `EVAL_SEEDS`, prints `METRIC full_score_320=…`.
- `.auto/screen.env` holds the run's knobs (control = kept recipe; candidate = the change under test).
- Remember: after a non-keep the tree reverts, so an env knob that lives in unkept code is silently
  ignored — `grep` for the knob in the tree right before a run that depends on it.

## Files in Scope
- `ai/solver/nn.zig` — trainer (TD targets, `value_exclusive`, replay, start mix), search, ValueCache.
- `ai/solver/nn_main.zig` — CLI/env knobs, par batch loop.
- `.auto/{measure.sh,checks.sh,screen.env,ideas.md}` — harness; `.auto/ideas.md` is the notebook.

## Off Limits / Constraints
- Never touch `ai/solver/nn_weights.bin` (a training run must not run without an explicit candidate path).
- Do not judge on one 320-game tape (paired stderr ≈ ±1,300) or one 3-seed soup (±1.5k artifact noise).
- Keep the start census intact (`.auto/checks.sh`).

## What's Been Tried (see .auto/ideas.md and docs/solver-history.md for numbers)
- **Kept**: exclusive value convention (+1,761 full-game over 4 tapes; +2,739 tail over 2 soups);
  budget 5,000 → 7,000 (+718 ± 670 full-game over 6 tapes; +848 ± 650 tail).
- **Closed on the twelve-seed instrument**: batch 4 (−806), lr floor 0.2 (−390), lr hold 0.8 (+297,
  reach −6), deep-start tier narrowed to 4096+ (−359), weight EMA (−1,256), step momentum (−2,582),
  future weight 0.8 / 1.5 (−3,590 / −16 with reach −21), second round from the soup (−1,846),
  frozen bootstrap target (−27,843), data/step swap at fixed ∫lr (10k@1.5e-4 −949, 2.5k@6e-4 −989),
  death rewind (−3,148), tail-only 2-ply self-play (p2:3, −5,049 on one seed), off-policy afterstate
  updates (games collapse), mid share 35% (−670) and 25% (−1,684), opening starts 10% (−4,557).
- **Closed on the full-game twelve-seed instrument (2026-12-20)** — every axis is at an interior
  peak, and selected-seed (29..40) readings of ±500 flipped to −2k..−4k on fresh seeds (53..64):
  deep bucket weights 2:1:1 toward 2048 (−1,966, reach8192 −13; with the 4096+ tier filter −2,723
  the balanced 1:1:1 pool is a peak both ways); mid-depth pool half draws, deeper-only +503 →
  **−3,856** fresh, shallow-only −2,161 (50:50 is the peak); mid band recorded with 6..8 empties
  (−1,613, reach −12; the 7..8 band is the peak); merged batch scale 4 (−1,135, reach8192 −14);
  serial path at its optimum lr 3e-5 (+19 tie → **−1,947** fresh, at 2x training CPU); emptiness-
  weighted TD step `GAME2048_TAIL_ALPHA=1` (+133 → **−2,125** fresh; it was ~1.5x effective lr);
  Monte-Carlo target mix `GAME2048_MC_MIX=0.5` (**18,708**, collapses — #417 closed); off-policy
  afterstate updates at equal total step mass `GAME2048_OFFPOLICY=0.5` + lr 1.2e-4 (**52,662**,
  reach8192 4/640 — the scale-1.0 collapse was not an lr artifact); mid band recorded 6..8 empties
  (−1,613, reach −12) and with its tile ceiling raised to 4096 (−3,303, reach8192 −18) — the
  recorded 512..2048 / 7..8 band is a peak on both bounds; density reweighting of the per-move step
  at equal mass (`TAIL_ALPHA=2` + lr 1.16e-4, −1,105); the loss-shape axis Huber `GAME2048_HUBER_DELTA=1`
  (**42,345**, reach4096 421/640 — the near-terminal errors are the main learning signal);
  a low-lr polish from the shipped soup (12 fresh seeds x 1,000 games at 3e-5, −919, reach −14) —
  the soup is a fixed point even for gentle second stages; and 16 seeds x 5,250 games at fixed
  84,000 total games (−2,315), so 12 x 7,000 is the peak of the (seeds, games) frontier.
  Replications: seeds 89..100 on unseen tapes 29640/29960 gave +4,085 vs the original recipe.
  Max-tile step reweighting at equal mass (`GAME2048_TILE_ALPHA=0.5`, lr 1.955e-4: 2x at 8192+,
  1.5x at 4096) read +666 on the selection seeds then **−1,907** on fresh seeds 53..64 (#564/#565),
  closing the step-redistribution axis for both emptiness and tile. The expected-spawn target was
  retried after two fixes (the env knob had never been wired into the options; the exclusive target
  is `E_spawn[max_d(r_d + V(after_d))]` with no reward added) and still lost: **150,501 vs 153,309**
  at 5.4x training time (#566) — the drawn spawn's noise is useful noise on this recipe. A
  layer-wise rate for the first-layer (cell, level) embedding (`GAME2048_W1_LR_MULT`) also peaks at
  1.0: x2 read −631 with reach8192 −9 (#567), x0.5 read **−2,244** with reach −13 (#568). Annealing
  the schedule all the way to zero (`GAME2048_LR_END=0`) read **−2,068** with reach −12 (#569), so
  the 10% floor (3e-5) is the peak endpoint too (floor 5% −1,122, #572; floor 20% −1,554, #573).
  `par` batch size also peaks at 6 on full games: batch 8 read −978 (#574), batch 4 −347 with
  reach8192 −12 (#575). Re-recording the deep pool from the shipped soup
  instead of the pre-ship warm start (riskdump 1,000 games, lr 0, seed 1, sha `73354ea5…`) is a
  measured tie: −68 on seeds 29..40 (#570) and −52 on fresh seeds 53..64 (#571) — the pool's
  source policy does not move strength, the existing pool stays.
- **Search-side endgame depth (kept, 2026-12-20/21)**: 2-ply everywhere with a deeper narrow endgame
  (`phase_e3` ≤2→3-ply, `phase_e4` ≤2→4-ply, `phase_e34` staircase) reads +5.8k / +18.3k / +18.3k on
  the 160-game screen (control deep 150,973.6) and replicates on fresh seeds (#580/#581).
  - `phase_e4f` (endgame full width, cut 0): 161,086.6 — the 1e-2 cut is worth ~8k, not a cost knob.
  - `phase_e4c30` (endgame cut 3e-2): 161,791.6 — the other side of the cut also loses ~7.4k, so
    1e-2 is a sharp peak (row 67, cut 3e-3, aborted on host contention).
  - `phase_e4w` (4-ply at ≤3 empties): 169,503.6 — a tie with e4 (+270, inside ±1,295 stderr) at 2x
    leaves/time, so the 4-ply band peaks at ≤2 empties (consistent with `phase_e34`'s 3-ply tie).
  - Next rung: 5-ply at the narrowest end (`phase_e5n` row 68, `phase_e5` row 69). Rows 64–69 are
    implemented in the saved attempt `refs/autoresearch/attempts/586` (`5d9b8e5`,
    `git cherry-pick -n 5d9b8e5`); the working tree is at the last kept code (`5eeb6ea`).
  - Runs 586–588 are logged as discard, 589/590 as crash (host contention: 10–40x slower wall times);
    rerun the remaining sweep rows when the box is quiet.
- **Untried backlog: empty.** Every implemented knob has been screened on the full-game instrument.
  Small positive reads (±500 on two tapes) are not decision-grade: expect a confirmation run on
  fresh seeds before a keep.
- **Harness knobs added**: `.auto/measure.sh` reads `CONTROL_SCALE` / `CANDIDATE_SCALE` (default 2)
  and `CONTROL_PAR` / `CANDIDATE_PAR` (default 1; `0` = serial, whose argv is `- <dump> <restart>` —
  arg 12 there is the restart percent, **not** batch_scale).
- **Pool hygiene**: macOS cleaned `/tmp` and deleted `/tmp/game2048-risk-v2.dmp`; it is recoverable
  exactly (`sha256 f0801cb1…`) by `cp /tmp/shipped-v1.bin /tmp/risk-source.bin` then
  `zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0 1 riskdump 30 /tmp/risk-source.bin 1 - <out>`.
  Both pools are backed up in `.auto/pools/` (`risk-v2.dmp` `f0801cb1…`, `shallow-both-v1.dmp`
  `33d68dc9…`); restore them to `/tmp` if the harness's `[[ -f $dump && -f $shallow ]]` exits 1.
- **Closed after the ship (2026-12-18)**: per-game priority replay (`GAME2048_PRIORITY_M`, −3,813 on
  the first-generation recipe), per-move Adam (`GAME2048_ADAM_MOVE_MULT`, 82.6k against 153.3k),
  model-soup top-6 selection (−637), reservoir pools (−523), a flat per-move reward bonus (−1,369).
- **The shipped soup is the recipe's high point**: a second generation from it loses 2,875, so
  screening a recipe change needs `CONTROL_START=/tmp/shipped-v1.bin` (the pre-ship net; regain with
  `git show ffb8284:ai/solver/nn_weights.bin`), where the recipe's control is 153,309.4 on the two
  standard tapes.
