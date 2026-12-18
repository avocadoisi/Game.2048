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
- **Untried**: MC target mix (#417; the n-step family lost 12k and full-MC backward collapsed),
  non-uniform deep-bucket weights on full games (was −2.3k on tail) — both low prior.
- **Closed after the ship (2026-12-18)**: per-game priority replay (`GAME2048_PRIORITY_M`, −3,813 on
  the first-generation recipe), per-move Adam (`GAME2048_ADAM_MOVE_MULT`, 82.6k against 153.3k),
  model-soup top-6 selection (−637), reservoir pools (−523), a flat per-move reward bonus (−1,369).
- **The shipped soup is the recipe's high point**: a second generation from it loses 2,875, so
  screening a recipe change needs `CONTROL_START=/tmp/shipped-v1.bin` (the pre-ship net; regain with
  `git show ffb8284:ai/solver/nn_weights.bin`), where the recipe's control is 153,309.4 on the two
  standard tapes.
