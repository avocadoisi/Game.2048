# Ideas backlog (pruned 2026-11-25)

Everything cheap is measured and closed; see `.auto/prompt.md` "Update 2026-11-25".
The list below is only what still has a mechanism behind it.

## Needs a user decision (design work, not an experiment loop step)
- **Representation change**: a small CNN (2x2 conv over the 4x4 one-hot, 32-64 channels) or a
  residual MLP. Params ~40-80k, needs a new weight magic, a wasm build, a f32 converter path and a
  full retrain (300k base + 60k polish, ~1.5 h at h1=128 scale). Prior: docs' `downmix` best 90,792
  (-14%), `sym` collapsed — but neither was a learned conv. Expected +0-8%, unknown.
- **Product time budget**: endgame 4-ply measured 10.03 ms/move with 12/12 8192 (12 games, 9200)
  and endgame 3-ply 3.2-3.6x; only worth shipping if the app accepts ~3-10 ms/move in the browser.

## Cheap leftovers, low prior
- `clamp` (target bound) on the base 300k recipe: only a divergence guard; seed 2/3 failures are
  instability, not score. No score mechanism.
- Rotation-canonical eval (rotate the board so the max tile sits in a fixed corner, rotate the move
  back): no format change, ~free; the net is near-equivariant, so expected ~0. Untested.
- 60-game pairw (needs 2 sigma at the docs' bar; 40 games already gives 2.38 sigma, so only for a
  formal record).
- `-Dfeat` at 300k: closed at 100k (feat helps at 20k, gone by 100k; `par`+feat refused).

## Speed session (2026-11-25, latency 4.06 -> 0.687 ms/move)
- [ ] Sibling leaves through one pipelined forward: at a chance(0) node the two sampled spawns
      differ in one cell, so (a) z1_B = z1_A - w1[rowA] + w1[rowB] saves 14 of 16 row adds and
      (b) interleaving the two layer-2 loops fills the FMA latency bubble. Worth ~5% of the move
      (forward 320 ns, ~60% of sibling pairs both miss). Needs a paired-leaf API in nn.zig.
- [ ] Root-parallel search on native (4 root directions are independent, deterministic if joined in
      order). Potentially 2.5-3x per move, but the shared `nodes_left` budget and `out_of_budget`
      make the iteration order matter, so it needs a per-branch budget first. The browser build
      cannot use it.
- [ ] base-13 row table (85 KiB): measured 1.30x on mergeLine alone but no end-to-end signal under
      the box's 7% noise. Revisit only if a quiet machine appears.
- [ ] If a quiet box appears: re-run the four-seed strength gate and #61's compact table, then
      confirm 0.687.

## Speed session floor (2026-11-26, after #83 = 0.404 ms/move, 10.05x)
The single-thread spine is at its floor: leaf 267 ns (901.5 misses/move = 63% of the move,
layer 2 is issue/load bound; every arithmetic widening lost), and the rest is ~1,524 nodes'
worth of hash + probe + reward division + patch (20-25 ns each).
Four straight losses on the spine: #85 prepay the parent's first layer, #86 patch fast path,
#87 fast-math on the search functions, plus #84 f16 leaves. Do not re-run these without a
changed assumption (each has a "why it lost" in log.jsonl).

Remaining levers, in order of size:
- Root-parallel search: the four root moves are independent; one thread each with today's
  per-branch budget keeps the move quality and cuts latency 2-4x on native. Needs a
  per-branch ValueCache (caches are threadlocal), a join, and the wasm build keeping the
  serial path. Product resource profile changes (uses all cores per move) — user decision.
- Chance-aware leaf (retrain): 1.2-1.4x ceiling, strength coin-flip, new training run.
- ~2-3% scraps: `chanceResult` empties count, `patch`'s GameState copies.

## Root-parallel search, measured (#89 — retry only with the changes named here)
One thread per root move with the full per-branch budget reproduces the serial game bit for bit
(6048 moves / 148112 / 8192) and cuts in-process latency 1.4-1.65x, but the CLI only gained
1.14x wall (2.35 s -> 2.05 s) while costing 2.2x CPU, and leaves/move rose 901.5 -> 1073.8
because four per-direction caches lose the cross-direction sharing the single cache had.
To make it pay, change two things at once:
- persistent pool of 3 workers (a spawn+join per move is ~100 us of a ~380 us move), and
- 2^17+ per-direction caches, or one cache per thread with a direction-stable thread index.
Also: `.auto/measure.sh` measures per-move USER CPU, so it can never credit parallelism —
any retry must be judged on `/usr/bin/time real`, with the harness metric recorded as unchanged.
- Zig 0.17.1 here has **no `std.Thread.Pool` and no `std.Thread.WaitGroup`** (checked in the
  nix std: only `Thread.zig` exists, no Pool module), so a persistent worker pool has to be
  hand-rolled with a Mutex + Condition + a generation counter. Budget a full session for it.
- #90 measured the value-cache key fold at -2.1% in same-clock A/B but the harness said 0.406 vs
  0.404, so the probe stays as it is: ~1% of a move, not worth the noise.

## Metric discontinuity (#91, 2026-11-26)
`.auto/ab.sh` now times **wall clock** (`real`) per move instead of `user` seconds, because user
time sums every thread and structurally hides a parallel win. Consequence, recorded so nobody
compares across the line: the *same* tree reads 0.455 wall where it read 0.404 cpu time (the gap
is scheduler time), and per-rep spread on a loaded box grows from ~0.2% to ~3%.
Decision instrument is still the paired per-rep ratio (median), re-measured on both sides each run.

## Converged (2026-11-26, after #110)

Wall 4.06 -> 0.171 ms/move (23.7x), CPU-time 4.06 -> 0.404 (10.05x), strength gate
585,396.4 unchanged and the golden game bit-identical. Fourteen strength-neutral
micro-edits were measured (#84-#110): leaf width, precision, prefetch, unrolling,
cache sizing, hashing, handshakes, fast-math scope, branchless counting. Every one
was refused for a nameable reason, so the leaf is at the machine's issue limit and
the spine is at 20-25 ns a node.

The three ways forward, all of which change the policy and therefore need the user:
- Probability cut at 2-ply (`mass_cutoff` tightened): 20-30% of the move, some moves shift.
- Chance-aware leaf plus a retrain: 1.2-1.4x, a week of training, strength is a coin flip.
- Stop: ship 23.7x with the policy provably untouched.
- **Pool cache capacity (leaf-count test, load-immune signal).** The four per-direction
  `ValueCache`s are each 2^16 entries (1 MiB), so 4 MiB, and the direction split raised
  misses from 901.5 to 1,073.8 per move (+19%). Misses per move are a *property of the
  algorithm*, not the clock, so a retry can be judged at load 3: bump `capacity` to 2^17
  (8 MiB total) and read `leaves/move` from the golden run. Success = misses fall
  meaningfully with `avg2ply`/`moves` unchanged; only then spend a quiet window on the clock.
