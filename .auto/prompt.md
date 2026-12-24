# Autoresearch: 探索の性能改善 (2048 search performance — cost of `phase_e4` at non-regressing strength)

New session starting 2026-12-24 (branch `441-sprt-replay`). The previous value-net / training-recipe campaign is
closed; its history is in `docs/solver-history.md` and earlier `.auto/prompt.md` / `.auto/log.jsonl` revisions
(commit 0cc351b). Do NOT iterate on training recipes / warm-start soups / additive value-net heads in this session.

## Objective (user brief: 「探索の性能改善」)
Improve the **search performance / efficiency** of the NN expectimax search on the fixed shipped net.
Current best browser default and strongest cost-effective policy is `phase_e4` (eval row 60, `nn2e4`:
2-ply full width at >=3 empty cells, 4-ply at 1e-2 path-probability spawn cut at <=2 empty cells).
Profile of `phase_e4` (4 full games, 28.5k moves, ~171.6k avg score):
- 37.7% of moves are at <=2 empties and account for ~97% of leaf evaluations.
- At 2 empties: ~36,082 forward passes (`leaves`, cache misses) + ~45,698 ValueCache hits per move.
- ValueCache (2^16 = 65,536 slots, 1 MiB) hit rate is only ~54-56% in that band.
- NodeCache (2^14 = 16,384 slots, 48 B entries, 16-byte FNV hash computed twice per miss, cleared with a
  786 KiB memset before EVERY top-level move with ply>=3) has only ~17-19% hit rate (~37,700 probes/move at 2 empties).
So there is large headroom in (a) TT/cache hit rates and hashing overhead with **bit-identical moves**, and
(b) selective pruning / depth allocation that cuts subtrees without losing score.

## Metrics & instrument
- `command` for `experiment`: omit (defaults to `./.auto/measure.sh`; custom paths rejected), `checks_timeout_seconds`: 600.
- `measure.sh` builds candidate via `zig build nn-bin -Doptimize=ReleaseFast` (`zig-out/bin/nn`) and runs
  candidate then baseline binary `.auto/cache/search-base/nn` (pristine HEAD `2b3d945` build saved before edits).
- Eval config: row `60` (`phase_e4`), full games from opening on fresh never-before-used seeds
  `43100 + i` (`SEARCH_EVAL_SEED=43100`, `SEARCH_EVAL_GAMES=4` per range, `SEARCH_EVAL_RANGES=4` -> 16 games,
  seeds 43100..43115; 2-ply eval in prior sessions used seeds 29000..32500 and 9000/5000/12345, so 43xxx is fresh).
  Both binaries run with `GAME2048_MAP_MODE=dynamic GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4` on the 4 P-cores
  (Apple M1 = 4P + 4E; >4 busy threads spill onto E-cores and inflate CPU time ~2-3x).
- **Primary metric**: `leaves_per_move` = total forward evaluations (`leaves`) / total moves of candidate.
  Deterministic (identical integer on identical code), immune to M1 turbo/thermal/E-core noise. Direction: lower.
  `min_delta_percent` = 0.5. `experiment` compares against best kept `leaves_per_move` (~10.3k at baseline; run 1 baseline).
- Secondary metrics printed: `leaf_drop_pct` (vs same-run control), `cpu_speedup` (control user CPU ms/move /
  candidate user CPU ms/move from `/usr/bin/time -p` user time; noisy ~3-5%), `user_ms_per_move`,
  `score_cand`/`score_ctrl`/`score_diff`, `reach8192_cand`/`reach8192_ctrl`, `moves_cand`/`moves_ctrl`.
- `METRIC speedup` is NOT primary; primary is `leaves_per_move`.

## Gates (`.auto/checks.sh`, runs automatically after benchmark)
- `ai/solver/nn_weights.bin` and `ai/solver/nn_weights.f32.bin` sha256 must equal the shipped values
  (never touch them; candidates only change search code). Baseline binary lives only in `.auto/cache/search-base/`
  (untracked/ignored; if lost, rebuild from `git show 2b3d945` in a temp worktree — never from modified tree).
- `zig build test-nn -Dslow-tests=false` and `zig build test-nn-main -Dslow-tests=false` must pass.
- Strength gate on the 16 screen games (deterministic given seeds, not random per run):
  `score_cand >= score_ctrl - SCORE_TOL` (default SCORE_TOL=6000), `reach8192_cand >= reach8192_ctrl - REACH_TOL`
  (default 1), and `user_ms_per_move <= control_user_ms_per_move * CPU_MAX_RATIO` (default 1.05) so a leaf reduction
  that actually makes real CPU time slower does not pass.
- Env overrides for a run via `experiment(command="STRICT_IDENTICAL=1 ... ./.auto/measure.sh")`:
  `STRICT_IDENTICAL=1` requires score/moves/reach8192 exactly equal (use for pure cache/hash optimizations).
  Note: checks.sh reads env of `experiment` invocation? `experiment` passes env from `command` only to `measure.sh`
  shell command, NOT to `.auto/checks.sh` subprocess — so if strict gating is needed without env in checks, either
  encode candidate's own behavior (bit-identical code yields score_diff=0 anyway, gate 6000 passes it) or write a
  marker into `/tmp/search-bench-summary.env` from `measure.sh`. Keep default gate as configured above.

## Anti-overfitting / confirmation rule
- Reusing fixed screen seeds 43100..43115 is required so `leaves_per_move` is comparable across runs.
- Any **non-bit-identical** (move-changing) improvement MUST be confirmed on fresh, never-used full-game seeds
  (e.g. `SEARCH_EVAL_SEED=44100` then `SEARCH_EVAL_SEED=44600`, same-run control + candidate, larger 32-64 game count)
  before shipping / making default, checking both `leaves_per_move`/`cpu_speedup` and paired/full-game score and
  reach8192. Even bit-identical cache wins should be checked once on fresh seeds for speed (`cpu_speedup`) to verify
  hash-table memory footprint does not blow L2/cache on other board mixes.
- Do not game the metric: e.g. do not weaken `phase_e4` schedule so fewer plies run (score gate catches that),
  do not shrink/move cost by truncating games or skipping root directions without measuring score.
- Keep `all_rows` existing indices 0..71 fixed;
  append candidate rows at index 72+ only (tests assert indices 64..71). `pairrow` is available (`row 60` vs new row)
  for paired same-spawn-tape comparisons when needed.

## Current session state (updated after run #79, kept at commit 6aaac64 + guard commit)
- `experiment_set` target is NOW `relative_ms_per_move` (lower better, min_delta_percent 1.2, baseline 101.76, best 23.53).
  `measure.sh` runs control = `.auto/cache/search-base/nn` row 60 (`phase_e4`) and candidate = built tree row 72
  (`Mode.top2_e1`) in interleaved ABBA BAAB blocks on seeds 43100..43115. `.auto/measure.sh` is the default command
  (omit `command` in `experiment`; custom command strings are rejected unless `.auto/measure.sh`).
- Kept `Mode.top2_e1` (row 72 in `nn_main.zig` `all_rows`; do not reorder rows 0..71): 2-ply full width at >=2 empties,
  4-ply on only top-2 root moves by a 2-ply full-width pre-rank at <=1 empty. Current cut on `top2_e1` 4-ply row is 1.5e-2
  (also tested 1e-2 = 24.69 relative ms/move, both ~4x faster than e4 with level out-of-sample score).
- Shipped weights (`nn_weights.bin` / `.f32.bin`) untouched; `phase_e4` schedule itself restored to pristine (unit test
  `phase_e3 and phase_e4 keep 2-ply until 2 empty cells then deepen (#501)` enforces e4's original bands).
- Fresh-seed confirmation protocol: write `SEARCH_EVAL_SEED=<fresh>\n` to `/tmp/search-bench-override.env` and run
  `bash ./.auto/measure.sh` directly (not via `experiment`, so a confirmation metric slightly above best does not
  revert good code), then delete the override file. For paired same-spawn-tape score: `zig build nn-bin -Doptimize=ReleaseFast`
  then `GAME2048_ROOT_THREADS=1 GAME2048_THREADS=4 GAME2048_PAIR_THREADS=4 ./zig-out/bin/nn 0 24 <seed> 0 2 pairrow 30 ai/solver/nn_weights.bin 1 - 60 72`.
- Next candidate axes if continuing: cut bracket on `top2_e1` (e.g. 2e-2 vs 1.5e-2 vs 1e-2) with fresh-seed confirmation.

## Known search dead ends (from docs/solver-history.md and issues — do not retry unchanged)
- `phase_e5n` (5-ply at <=1 empty) ties e4 at 3.9x leaves; `phase_e5` worse. Depth saturates at 4-ply.
- `phase_e4w` (4-ply at <=3 empties) ties e4 with more cost; `phase_e4n` (4-ply at <=1) is +11.8k vs e4's +18.3k
  (cheaper intermediate, lower score). Midgame 3-ply (`phase_e34`, `phase_h4`, `phase_e4_3f/3t`) loses to e4's
  full-width 2-ply even when the 1e-2 cut is removed (3e-3) — midgame 3-ply is weaker than full-width 2-ply.
- Endgame cut: 1e-2 beats full width (`phase_e4f`, -8.1k) and 3e-2 (`phase_e4c30`); both directions worse.
- Mass cutoff 5% on `phase_h4` (#433) not adopted. CVaR / min / downside-risk chance weighting is catastrophically
  worse (monotonic, -2.3k to -70k). Low-probability spawn pruning beyond e4's 1e-2 loses -7~-8k.
- Batched leaves (2 boards packed into SIMD lanes) #429: closed (1.01x/0.87x; FMA-throughput bound, w1 L1 residency).
  Leaf forward is ~90% of time, FLOP-bound (~170-190 ns per f32 leaf with pair LUT). Pair LUT (#422) already default
  native. NodeCache epoch stamp instead of memset in wasm: closed (no gain at 1<<14).
- `pad_margin` tie-margin deepening (#383, removes cut on top 2) on h4: -5k and fires on nearly every move
  (gap < 0.5 units almost always). Root danger-trigger depth additions (#382-#385) all closed.
