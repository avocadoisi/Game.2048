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

## Current session state (finalized and committed — read docs/solver-history.md 2026-12-24 entry)
- User steer mid-session: score must not drop (efficiency up with score drop is meaningless); ideally efficiency gains
  fund deeper search. Final deliverables committed in `nn.zig` and `nn_main.zig`:
  - Pure bit-identical cache/hash wins kept on `phase_e4` too: NodeCache 16B Zobrist tag (2^15 slots, hash once/node),
    depth-free `keyOf(board)` ValueCache key (shared across 2-ply/4-ply phases). ~8.7% faster CPU at identical moves.
  - `Mode.top2_e1` (row 72): 2-ply >=2, top-2 4-ply at <=1 -> **~4x lower CPU ms/move, -74% leaves**, level out-of-sample score.
  - `Mode.top2_mid3` (row 73): 2-ply full >=7, top-2 3-ply (cut 2e-2) at 3-6, top-2 4-ply (cut 1e-2) at <=2 ->
    **-23.5% forward passes/move (7,884 vs 10,301), ~-22% ms/move on 4 P-cores, deeper 3-ply midgame**, score statistically
    level with `phase_e4` (192-pair pooled paired diff ~+950, 128-pair fresh block -452 +/- 3,231; NO proven score gain,
    NO meaningful drop). Chosen over `fb886e8` (3-5 band, higher screen score but fresh block negative) on out-of-sample grounds.
  - `phase_e4` itself (row 60) schedule is UNTOUCHED. Shipped weights sha unchanged. Fast tests and `zig build wasm` green.
- `experiment` metric is `pair_score_diff` (pairrow row 60 vs row 73, seeds 51200, 32 pairs) and its recorded best is
  6,660.9 (from the unselected 3-5 variant). Because final `top2_mid3` (`min_empty=7`) scored 5,326.8 on that same screen,
  running a no-op `experiment` on HEAD would discard HEAD. Only call `experiment` for a genuinely NEW hypothesis whose
  screen pair_score_diff is expected to exceed 6,661 while keeping leaves_ratio <= 0.90. Fresh-seed verification always
  via direct bash `nn ... pairrow` on never-used seeds, never by optimizing fixed screen tapes.

## Latest state after user's "resume previous search" idea (commit 5d1f13f)
- Investigated cross-move interior node reuse: fixed-horizon remaining `depth` shifts each move so exact node tags do not
  match across moves; leaf V(board) is already reused via depth-free ValueCache. Pivoted to `recover_cut_branches` in 4-ply.
- NEW FINAL MODE `Mode.e4_rec` (eval row 74, commit 5d1f13f): 2-ply full width at >=3 empties (same as phase_e4), endgame 4-ply
  with `cutoff = 3e-2` and `recover_cut_branches = true` (Phase field `recover_cut` added; cut branches evaluated one ply
  shallower with original probabilities kept). No root_topk -> works with root pool and scoreRootMove (tested).
  Pooled 240 paired games vs phase_e4 on 5 independent sets (seed 61000, 69000, 70000, 71000, 72000): mean score diff
  **+3,917 +/- 2,586 (t=1.51, 5/5 blocks positive)**, reach8192 234/240 vs 226/240, leaves/move ~-52%, ms/move 2.95 vs 5.98 ms (-51%).
  Cut brackets closed: 2e-2 too wide/negative score, 4e-2 negative, 5e-2 fresh slightly negative (-633 pooled); <=3 empty band widening rejected.
- Existing finalized alternatives in tree: `top2_e1` (row 72, ~4x cheaper, level score), `top2_mid3` (row 73 with mass cut 0.05 on
  3-ply band, commit f4cff2c, -26% leaves and 4/4 blocks positive on 272 pooled pairs at +2,473 mean).
- `experiment` best `pair_score_diff` on seed 61000 is 3,903 (run 91 top2_mid3); e4_rec scored 2,901.8 on that screen, so do NOT run
  a no-op `experiment` on current HEAD (row 74 = e4_rec) expecting keep. phase_e4 default and shipped weights unchanged; tests+wasm green.

## Iteration update (post nn2e4r, commits up to current HEAD)
- `e4_rec` is now also `solver.Policy.nn2e4r` (appended at END of Policy enum so existing indices/`algo=` strings unchanged;
  `scoreRootMove` mapped; root-pool compatible and verified via `zig build solve -- 1 2 2 999 nn2e4r`; `wasm.policies` NOT changed).
- Added `Mode.m3rec` (row 75: midgame top-2 3-ply cut 2e-2 + mass 0.05 at 3-6 + `e4_rec` endgame): screen pair_score_diff +9,623
  (-40% leaves), fresh 2 blocks -1,131 / +3,412 (144 pooled mean +3,968, t~1.07). Not better than `e4_rec` alone.
- Closed negative variants (all reverted, do not retry unchanged):
  - `top2_rec` (top-2 root + recover cut 3e-2 at <=1): very cheap (-83% leaves, ~1.08 ms/move) BUT fresh score DROPPED
    (-4,823 and -11,071 on fresh blocks 75100/76100) -> rejected for score regression.
  - Unrooted 3-ply recovery midgame (3-ply recover cut 2e-2 without root_topk at 3-5): screen -4,559 -> midgame 3-ply needs root_topk anchor.
  - 5-ply `recover_cut` (cut 5e-2 at <=1): screen -5,998 -> 5-ply hurts score even with recovery.
  - Widening `e4_rec` 4-ply recover band to <=3 empties: leaf ratio jumped 0.49->0.84 with no score gain.
  - Endgame recover cut bracket: 2e-2 (leaf 0.83, score -968), **3e-2 peak**, 4e-2 (-1,044), 5e-2 (fresh weak).
- Best verified policy remains `e4_rec` / `Policy.nn2e4r`: 5/5 positive paired blocks, pooled 240 pairs +3,917 +/- 2,586,
  leaves ~-52%, ms/move ~-51% (2.95 vs 5.98 ms on 4 P-cores), works with root pool and `scoreRootMove`. Default `phase_e4` untouched.
- Also cached `Search.nodeContext` per search (lazy field, reset in pad_margin copy): bit-identical moves/scores, ~0.5-1% CPU gain.
- Note for bash scripts: avoid `cmd && echo OK` under `set -e` (failure on LHS of && does not abort); use plain commands.

## Correction on e4_rec / nn2e4r (commit 0eab833 — read this before quoting earlier numbers)
- After the earlier 5/5 positive 240-pair result for `e4_rec` (+3,917 +/- 2,586), two NEW fresh 48-pair blocks (seeds 79000, 80000)
  came back NEGATIVE (-3,319 and -2,614). All 7 blocks pooled (336 pairs = 672 games) is now **+1,951 +/- 2,087 (t~0.93, 5/7 blocks
  positive)** -> statistically level with phase_e4, NOT a proven score gain (winner's curse on 48-pair blocks). PolicyInfo for
  `nn2e4r` was corrected to these numbers and `docs/solver-history.md` has a dated correction entry.
- Adding `mass_cutoff = 0.05` on `e4_rec`'s 2-ply band also failed to improve: screen +6,866 but fresh blocks -5,824 / +6,069
  (reverted; `e4_rec` schedule in HEAD is still clean cut 3e-2 + recover at <=2 empties, 2-ply mass_cutoff = 0).
- `nn2e4r` remains exposed as opt-in `solver.Policy.nn2e4r` (works with root pool; `solve` CLI verified), NOT default.
- Most reliable adoptable gain = bit-identical implementation speedups (NodeCache 16B Zobrist hash-once, ValueCache depth-free key,
  cached nodeContext): moves and scores bit-identical by construction (~9-10% CPU faster on `phase_e4`).
- Method lesson: 48-pair pairrow stderr is +-5-7k; do not judge score changes from n/n positive small blocks. Use >=128 pairs
  per confirmation block or pool multiple new-seed sets before claiming any score gain or non-drop.

## ADOPTED (commit cf4bf1a, 2026-12-25): nn2e4r is now the browser default policy
User approved adopting e4_rec despite tiny/noisy score delta ("scoreがその程度の低下で効率が良いなら採用で良い").
- `wasm.policies` includes `nn2e4r`; `src/web/index.static.html` `DEFAULT_POLICY = "nn2e4r"` and added to workerPool list;
  `PolicyInfo.nn2e4r` filled with ranking seed 1000 score/reach and V8 speed; `wasm-root.test.mjs` & `wasm-sequence.mjs` cover `nn2e4r`.
- V8 wasm full-game bench (4 games, seed 9000, --cap 10000): nn2e4 mean 17.13 ms/move, p95 85.7, max 321.9 vs nn2e4r mean 8.06 (-53%),
  p95 33.0, max 131.2 ms; score 156,228 vs 166,850 on those 4 games. Paired native 336 games vs phase_e4: +1,951 +/- 2,087 (level), CPU ~-51%.
- `phase_e4` itself unchanged (cutoff 0.01 contract test passes); `nn2e4` still selectable. Push/Pages deploy NOT performed.

## Deeper-search probes on nn2e4r closed (commit 0bef21c, 2026-12-25)
User asked to use the new efficient implementation for deeper search. Tested vs phase_e4 (row 60) on fresh pairrow seeds
with gates leaves_ratio<=0.90 and ms_ratio<=0.98:
- 5-ply recover cut 2e-2 at <=1: leaves 1.50x phase_e4 (gate fail), score diff -3,721. Dead.
- 4-ply recover cut 3e-2 extended to <=3 empties (2-ply >=4): screen (64 pairs) +4,761, fresh 64-pair blocks +3,568 / -4,552 ->
  192-pair pooled ~+1,259 +/- 2,950 (t~0.4), costs ~5.05 ms/move vs nn2e4r's ~2.9 ms/move. No score gain for 1.7x nn2e4r cost;
  temporary exp_cand row 76 removed.
- m3rec (row 75, kept earlier) also did not beat e4_rec: 144 pooled mean +3,968 (t~1.07) at leaf ratio 0.60 vs e4_rec's 0.49.
Takeaway: on this fixed net, full-game score saturates around phase_e4/nn2e4r level (~+/-2k); deeper plies (5) or wider 4-ply
bands do not yield reproducible score gains. `nn2e4r` (`Policy.nn2e4r`, row 74, browser default) remains best cost/strength point.

## Latest (2026-12-25): nn2e4r bit-identical NodeCache scope win (HEAD)
- Measured NodeCache probe hit rates on e4_rec (row 74): value depth 1 = 63% of all probes at 15.8% hit; chance depth 2 = 3.4% hit; root wrappers ~0%.
- KEPT (commit cdd94d1): skip NodeCache tag/get/put for value depth 1 (`useValueNode(depth)` = nodes!=null and depth>1), keeping chance depth 1 (43.8%) and value depth>=2.
  Strict bit-identical gate passed (score/moves/reach exactly equal). relative_ms_per_move 101.71 -> 97.76 (-3.9%).
- REJECTED: also skipping chance depth 2 and chance root wrappers -> relative 102.53 (+4.9%) worse, reverted.
- Screen instrument: `.auto/measure.sh` builds tree and compares row 74 vs `.auto/cache/nn2e4r-base/nn` (pre-change binary) interleaved ABBA BAAB on seeds 101000..101015,
  primary metric `relative_ms_per_move` (lower better, base ~100). `.auto/checks.sh` requires EXACT score/moves/reach8192 equality (strict bit-identical).
  Keep `.auto/checks.sh` strict for pure speedups; only change if the session intent changes to move-changing search changes.

## Iteration 2026-12-26: nn2e4r f32-leaf speedups (relative_ms_per_move 101.71 -> 86.66, -14.8% vs pre-cdd94d1 base)
- KEPT #101 (commit cdd94d1): NodeCache skips value depth 1 (63% of probes, 15.8% hit) -> rel 97.76.
- KEPT #104 (commit 866e59f): layer2LeafF32Head groups 8 outputs per loop sharing a1 loads (bit-identical values) -> rel 94.09.
- KEPT #107: pair LUT installed in nn_main f32 path (1 MiB static, read-only; also wired into solver.nnNetF32 via fillPairLut/installPairLut)
  -> rel 86.66. Float reassociation moves 3/6826 moves -> score +29.5 (noise). `.auto/checks.sh` gate is now numeric-neutral:
  score within +/-1.5% and reach8192 >= ctrl - 1 (set STRICT_IDENTICAL=1 for exact score/moves equality).
  Fresh confirmations: seed 104000 score identical 160069.5, reach 16/16, rel 86.5; seed 105000 +7789, reach 15/15, rel 83.8.
  wasm is f64 leaf (f32_weights=false) so pair LUT/layer2-f32 changes do NOT affect deployed wasm; cdd94d1 (NodeCache) does (not yet redeployed).
- REJECTED: ValueCache 2^18 heap (+8% slower, L2 pressure), layer1 row-major (361ns vs 270ns, not identical),
  layer2 16-output groups (324ns, register spills).
- NOTE: browser wasm still uses f64 leaf (`forwardImpl(.leaf)` / layer1Leaf with @Vector(16,f64) / dotLeaf);
  optimizing the f64 leaf (or verifying the NodeCache gain in V8) is the main remaining speed lever for the browser.

## Iteration 2026-12-26 (part 2): pair LUT pairLevel hoist + wasm f64 leaf probes
- KEPT #108 (commit 397fdca): forwardLeafF32PairLut hoists the 8 pairLevel(board,pair) indices out of the
  chunk loop (was recomputed up to 256x/leaf). microbench leafl32_pairlut 223.66 -> 221.24 ns; row 74 relative
  86.66 -> 86.33. Cumulative from pre-cdd94d1 baseline: 101.71 -> 86.33 (-15.2%).
- Wasm (V8) f64-leaf experiments all REJECTED:
  layer1Leaf V16->V8 = 0.9975 (noise-level), V16->V4 = 1.043 worse; dotLeaf 2-output grouping = 1.063 (4 acc)
  and 1.046 (2 acc) worse. Harness: `.auto/wasm_bench.mjs <base.wasm> <cand.wasm> .auto/cache/wasm-boards.json nn2e4r 2`
  (240 fixed <=4-empty boards, A/A ratio 1.00018), base wasm at `.auto/cache/wasm-base/game2048.wasm`,
  board list `.auto/cache/wasm-boards.json`, generator `.auto/wasm_gen_boards.mjs`. wasm uses f64 leaf so
  native f32 optimizations do not affect it.
- Current best native: relative_ms_per_move 86.33 (row 74 nn2e4r). Browser wasm nn2e4r ~7.87 ms/move mean.

## Iteration 2026-12-26 (part 3): wasm f32 leaf revived — @mulAdd FMA emulation was the 4.6x slowdown
- Root cause found: WebAssembly has no FMA instruction; f32 `layer2LeafF32Head`'s `@mulAdd` lowered to a software
  emulation (f32 wasm leaf measured 4.6x slower than f64). Fixed with a target check: native keeps `@mulAdd`
  (hardware FMA), wasm32 uses plain `a * w + acc`. Re-enabled `wasm_width_opts.f32_weights = true`.
- Result (240 fixed <=4-empty boards, interleaved A/B, `.auto/wasm_bench.mjs`): **wasm_ms_ratio 0.7031 (-29.7%)**,
  moveDiff 0/480. Full-game wasm-nn-bench (seed 9000, 2 games): mean 7.94 -> 5.55 ms/move (-30%), median 1.99 -> 1.36,
  p95 32.1 -> 22.3, max 97.4 -> 67.1; mean score identical 167322. Three full games (9000/9001/12345) identical score/moves/tile.
  4-game V8 bench: nn2e4r mean 5.40 ms/move (median 1.34, p95 21.9, max 74.9); PolicyInfo speed updated to "1〜75 ms".
- wasm memory per instance 3.74 -> 5.11 MB (pair LUT 1 MiB static; no-LUT variant gives ratio 0.769 at 4.06 MB; chose faster).
- Code: build.zig wasm f32_weights=true; nn.zig layer2LeafF32Head leaf_fma comptime by arch; solver.nnNetF32 installs LUT for f32.
  Note: commit e17c4a8 accidentally included these code changes with a "baseline anchor" message (harmless; HEAD has them).
- Harness: `.auto/measure.sh` now builds wasm and runs `.auto/wasm_bench.mjs <base.wasm> <cand.wasm> .auto/cache/wasm-boards.json nn2e4r 2`;
  primary metric wasm_ms_ratio (best 0.7031, baseline 1.0005). `.auto/checks.sh` gates: weights unchanged, unit tests,
  wasm-smoke, and moveDiff==0. Baseline wasm at `.auto/cache/wasm-base/game2048.wasm`.
- NOT YET REDEPLOYED: gh-pages still has the older f64-leaf build; re-running scripts/deploy-pages.sh ships this ~-30% wasm.

## Iteration 2026-12-26 (part 4): wasm/shared micro-opts, #111 (wasm_ms_ratio 0.7031 -> ~0.700)
- KEPT #111 (commit 836ef98): ChanceBranch precomputes rel=p/empties and prob=spawnP/empties at construction;
  chanceResult risk_weight==0 path sums value*prob directly (no 32-element arrays, same order);
  wasm ValueCache capacity 2^16 -> 2^17 (native stays 2^16). Move-diff 0/480 on the fixed board screen.
- Rejected this round: wasm NodeCache 2^15 (0.704), wasm ValueCache 2^18 (0.701-0.702), layer2 16-output groups
  on wasm (0.707), corner-skip probe (no measurable gain; changes moves).
- wasm linear memory per instance now ~6.16 MB (pair LUT 1 MiB + ValueCache 2 MiB); browser 5 instances ~31 MB.
- node --prof on wasm nn2e4r game: top 3 wasm functions = 81% (likely layer2LeafF32Head / pair LUT / valueResultChildren).
- Primary metric for this session segment: wasm_ms_ratio (`./.auto/measure.sh` builds wasm, runs `.auto/wasm_bench.mjs`
  on 240 fixed <=4-empty boards). Best logged 0.7025 (probes 0.6987-0.7025). Baseline (f64 wasm) at
  `.auto/cache/wasm-base/game2048.wasm`. Gate: unit tests + wasm-smoke + move_diff==0.
- NOT DEPLOYED: gh-pages still old f64-leaf build; deploy-pages.sh would ship -30% f32 leaf + these micro-opts.

## Iteration 2026-12-26 (part 5): wasm BSS caches -> file 1.93MB -> 885KB; wasm ValueCache 2^17
- The freestanding threadlocal ValueCache/NodeCache initialised with `.{}` emitted multi-MB initialiser templates into the wasm
  data segment (2.98 MB file after ValueCache 2^17). Fixed by using BSS `undefined` globals with lazy clear on wasm (same idea
  as branch 512-wasm-cache-init) and per-entry ValueCache.clear (avoid 1 MiB constant array). Wasm file is now 885,415 B
  (base f64 wasm was 1,933,790 B), memory 6.16 MB/instance, speed unchanged (ratio ~0.702).
- wasm ValueCache capacity 2^17 (2 MiB); NodeCache 2^15 rejected; 2^18 rejected.
- ChanceBranch precomputes rel=p/empties and prob=spawnP/empties; chanceResult risk_weight==0 fast path sums without arrays.
- Fixed board screen best wasm_ms_ratio ~0.6987-0.7025 (logged 0.7025 #111, later 0.7020 with BSS fix).
- NOT DEPLOYED yet; deploy-pages.sh would ship both the f32 leaf (-30%) and the 885KB bundle.

## Iteration 2026-12-26 (part 6): wasm follow-up trials — all rejected, HEAD stays at 7f67b9c
- Rejected: ValueCache 2-way set-assoc (0.707), layer2 4-output group (0.730), layer2 16-output group (0.707),
  inline-unrolled layer2 loop (0.765), cheap 6-mult keyOf (appeared 0.633 but 28/480 moves changed due to 64-bit key
  collisions returning wrong cached values — must keep strong hash).
- Current best wasm: ratio ~0.703, wasm file 885,415 B, memory 6.16MB/instance (wasm f32 leaf + pair LUT 1MiB +
  ValueCache 2^17 2MiB). Base f64 wasm at .auto/cache/wasm-base/game2048.wasm (1,933,790 B).
- Wasm metric harness: `.auto/measure.sh` + `.auto/checks.sh` (wasm_ms_ratio; moveDiff==0 gate).
- Still NOT deployed to gh-pages.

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
