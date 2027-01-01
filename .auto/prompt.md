# Autoresearch: より深い探索で score が上がるか検証 (deeper search vs nn2e4r)

## Objective
Verify whether **deeper search** actually raises full-game score on the fixed shipped net.
Candidate B = row 77 `Mode.e4_rec_all_norm` (cutoff 1.2e-3, `Policy.nn2e4rn`, true path-probability
recover-cut endgame; ~1.85x forward passes of nn2e4r). Control A = row 74 `Mode.e4_rec`
(`Policy.nn2e4r`). Same spawn tape per pair (`pairrow`).

## Instrument
- `.auto/measure.sh` builds `zig build nn-bin -Doptimize=ReleaseFast`, then runs
  `pairrow` A=row74 vs B=row77 with `GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4 GAME2048_PAIR_THREADS=4`.
  Default 32 pairs/range x 2 ranges = **64 pairs (128 full games) per block**, ~13 min wall on 4 P-cores.
  Overrides: `PAIR_SEED=<seed>` (fresh pre-registered sequence 235000, 236000, ...), `PAIR_A`, `PAIR_B`,
  `PAIR_GAMES_PER_RANGE`, `PAIR_RANGES`. Per-block log saved at `/tmp/deeper-pairrow-<seed>.log`.
- Primary metric: `pair_score_diff` (paired mean score diff B-A, higher is better).
- Secondary metrics printed: `pair_stderr`, `pair_better`, `pair_worse`, `leaves_ratio`, `ms_ratio`,
  `score_cand`, `score_ctrl`, `reach8192_cand`, `reach8192_ctrl`, `reach16384_*`, `moves_*`, `games`.
- `.auto/checks.sh`: shipped weight sha256 unchanged, `zig build test-nn -Dslow-tests=false`,
  `zig build test-nn-main -Dslow-tests=false`, same-time budget gate `leaves_ratio <= 2.0`,
  `ms_ratio <= 2.2`. Row 77 currently ~1.85x leaves/ms.

## Verification plan (anti-overfitting)
- Never use selection seed 200000 or already-used fresh seeds 220000..222000, 230000..234000 to claim a gain.
  Pre-registered fresh sequence: **235000, 236000, 237000, ...** one 64-pair block per seed.
- Do not stop early on a positive blip or cherry-pick seeds/games. Target: accumulate at least 10 new fresh
  blocks (640 pairs) before judging; pool ALL blocks (existing 6 + new) and report mean +/- stderr, t, and
  sign counts. If effect remains unresolved, keep accumulating fresh blocks.
- Existing prior blocks (all 64 pairs, row77 vs row74):
  - selection 200000: +3,910.7 ±5,083.5
  - fresh 230000: -2,296.9 ±5,028.9
  - fresh 231000: +3,857.1 ±5,347.0
  - fresh 232000: +3,853.7 ±3,039.8
  - fresh 233000: -2,309.2 ±4,941.4
  - fresh 234000: +2,684.3 ±3,456.0
  - pooled 6 blocks (384 pairs): **+1,617 ±1,866 (t≈0.87, 4/6 positive)** — positive hint, NOT confirmed.
- For verification blocks keep product code unchanged (HEAD = row 77 adopted). Do not optimize the fixed
  screen metric; only fresh-seed confirmation data counts.

## Files in scope
- `ai/solver/nn.zig`, `ai/solver/nn_main.zig`, `ai/solver/solver.zig` (only if adding a genuinely new
  deeper-search hypothesis; append new eval rows at index 78+ / append Policy enum at end).
- `.auto/*` session scripts/notes.

## Off limits / constraints
- NEVER modify `ai/solver/nn_weights.bin` or `ai/solver/nn_weights.f32.bin`.
- Keep existing `all_rows` indices 0..77 fixed and existing Policy ABI indices fixed.
- Deeper candidate must stay within same-time budget: `leaves_ratio <= 2.0` and `ms_ratio <= 2.2` vs row 74.
- No benchmark-specific shortcuts, no dropping/tuning seeds to favor a result, no weakening search to game
  a metric. Record every block (including negative ones) in `.auto/ideas.md` and session log.

## History / references
- Prior campaign details, row definitions and closed dead ends: `docs/solver-history.md` and `.auto/ideas.md`.
- Summary of prior search-perf/deeper-search work: nn2e4r is ~9-10% CPU faster bit-identically + pair LUT/f32
  leaf; e4_rec (row74) for the 2-ply recover-cut ended design; 4-ply depth saturates, 5-ply/3-ply midgame
  variants all neutral/negative. `normalize_cprob` true path-probability discovery moved the endgame recover
  cutoff optimum to ~1.2e-3. Only row 77 (`e4_rec_all_norm` 1.2e-3) showed a positive hint and is now default.
