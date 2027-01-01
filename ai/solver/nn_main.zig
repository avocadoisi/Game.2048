const std = @import("std");
const core = @import("core");
const solver = @import("solver");
const nn = @import("nn");
const qleaf = @import("qleaf");
const parallel = @import("parallel");
const cli = @import("args.zig");
const bench = @import("bench.zig");
const stats = @import("stats");
const game_limit = @import("game_limit");

const usage =
    \\usage: nn [train_games] [eval_games] [eval_seed] [learning_rate] [seed_ranges|diag] [variant|par] [replay_k] [weights_path] [train_seed] [par|-] [dump_path]
    \\
    \\  train_games   TD(0) self-play games; 0 loads ai/solver/nn_weights.bin (default 2000)
    \\  eval_games    games per seed range per policy, same seeds for every policy (default 100)
    \\  eval_seed     first eval seed; range r, game g uses eval_seed + r*eval_games + g (default 1000)
    \\  learning_rate SGD step for TD training (default 0.003)
    \\  seed_ranges   number of disjoint seed ranges; report mean ± stderr over them (default 1)
    \\  diag          literal "diag": print the TD error / value drop table by empty cells and moves to game over; "-" for none
    \\  variant       base (default), backward (sweep stored afterstates last to first), replay (re-train the last replay_k),
    \\              tnet    (#262: replay plus a frozen bootstrap net; `par` only. The target is a copy of the
    \\                       live net refreshed every arg-13 merged batches, default 100. Self-play moves and
    \\                       the spawn tape still use the live net, only the next-state V in every TD target is frozen)
    \\              priority (#34: 32 extra updates per game sampled from a |TD error| buffer, 50% uniform)
    \\              midgame (#59: 32 extra updates per game from buffer entries with 4..7 empty cells, uniform)
    \\              midmix  (#63: same but 50% uniform over the whole buffer, 50% |TD error| in the 4..7 bucket)
    \\              sym     (#72: every per-move update applied to all 8 dihedral transforms of the afterstate)
    \\              rsym    (#271: one per-move TD update, on a uniformly random dihedral transform of
    \\                       the afterstate; same cost as base, unlike sym's 8 updates)
    \\              rtgt    (#273: rsym plus the target's next board rotated by the same transform, so
    \\                       the update is the TD update of a rotated transition; same cost as base)
    \\              td1t    (#362: half the per-move updates train the transposed board; the transpose
    \\                       keeps the largest tile in its corner, unlike rsym's 8-way draw)
    \\              symlam  (#72: sym plus TD(lambda) eligibility traces with lambda = 0.7)
    \\              lam     (#300: `replay_k` from scratch, with the replay sweep itself run as TD(lambda) over one
    \\                              accumulating trace; index 13 = lambda, default 0.7, `0` = the TD(0) control)
    \\              rlam    (#300: resume + replay_k, with the replay sweep itself run as TD(lambda) over one
    \\                       accumulating trace instead of K independent TD(0) steps; lambda at index 13,
    \\                       default 0.7, `0` is the plain replay sweep = the control for the comparison)
    \\              symbatch (#98: the 8 transformed gradients from one net snapshot, averaged and
    \\                       norm-clipped, applied as a single step instead of eight)
    \\              nstep   (#84: online n-step TD with n = 4 instead of one-step returns)
    \\              explore (#224: 5% of the self-play moves are uniformly random instead of greedy,
    \\                       explore20: 20% — widens the boards the value is trained on)
    \\              open8   (#224: the first 8 moves of every game are uniformly random and train
    \\                       nothing, open16: 16 — widens the start boards only)
    \\              death   (#101: reward -1 per move so the value learns V ≈ -(moves to game over))
    \\              t2      (#158: TD target = score delta + the 2-ply value of the post-spawn board,
    \\                       i.e. what the eval search looks at, instead of V(next afterstate))
    \\              p2      (#158: self-play move = the eval's 2-ply search (deep) instead of the 1-ply argmax)
    \\              tp2     (#158: t2 + p2, both sides aligned with the 2-ply eval)
    \\              d2      (#167: distillation, 2-ply teacher: the self-play move is the deep search's
    \\                       and the TD target is the search value of the post-spawn board)
    \\              d3      (#167: distillation, 3-ply teacher: same, from the deep3 tree (1e-2 spawn cut),
    \\                       so a 2-ply eval learns what the deeper search thinks the position is worth)
    \\              dumpp2  (#175: `dump` from 2-ply self-play, i.e. the boards the 2-ply eval visits)
    \\              tch     (#175: teacher pass over a #159 dump: one spawn per stored afterstate, deep3 value,
    \\                       written to <dump_path>.tch; train_games is ignored and nothing is trained)
    \\              tchadd  (#207: same pass, appended to the <dump_path>.tch that must already exist, so
    \\                       several dumps (one per seed) build one teacher file; the cap is 32 dumps)
    \\              dist    (#175: offline distillation: base's per-move TD plus one regression step per step
    \\                       on a uniformly drawn teacher pair from <dump_path>.tch, so 50/50 the update)
    \\              dson    (#175: the teacher regression only: no self-play TD, so nothing but the deep
    \\                       positions trains the net, which shares its parameters with the early game)
    \\              oi / oi16 (#107: multiply the initial weights by 4 / 16 = optimistic initialization,
    \\                       then train exactly like base; only the init differs, so `par` works)
    \\              resume  (#66: load weights_path and train train_games more games from those weights, plain per-move path)
    \\              resumep2 (#130: `resume` with `p2`'s 2-ply self-play, so a fine tune trains on the
    \\                       distribution the served policy actually visits instead of the 1-ply argmax)
    \\              popart  (#289: plain TD(0) with adaptive target normalization; raw weights plus <weights_path>.popart stats sidecar)
    \\              popartresume (#289: resume PopArt weights and stats sidecar; no parallel training)
    \\              expspawn1 / expspawn2 (#360: the same target averaged over only 1 / 2 spawn cells,
    \\                       chosen deterministically from the afterstate hash; 2K branches instead of 2E)
    \\              resumexp1 (#360: `resume` with `expspawn1`'s target, so a fine tune trains on the
    \\                       expected spawn instead of the drawn one; loads `weights_path` first)
    \\              expspawn (#321: TD(0) whose target averages over every spawn outcome of the pending
    \\                       afterstate (each empty cell x 2:0.9 / 4:0.1) instead of the one tile the game
    \\                       drew; the same greedy 1-ply reply, no spawn drawn, `par` compatible)
    \\              mstd    (#107 MS-TD: one MLP per empty-cell stage (0..2, 3..4, 5..6, 7..8, 9..10,
    \\                       11..12, 13..16 empties); each TD step trains only the stage of the afterstate
    \\                       it reached. Weights go to a staged file (its own magic), so eval needs the same file)
    \\              dump    (#159: trains from weights_path like resume and also stores every afterstate
    \\                       with max tile >= 4096 into a bounded buffer, written to dump_path at the end)
    \\              riskdump (#392: balanced low-space 2048 / 4096 / 8192+ reachable checkpoints)
    \\                       trains from weights_path like resume and stores those checkpoints to dump_path)
    \\              restart (#159: fine tuning that starts every self-play game on a uniformly drawn deep
    \\                       afterstate of dump_path plus one fresh spawn; otherwise trains like resume)
    \\              mix10   (#392: the same reachable dump starts 10% of games; the other 90% retain the
    \\                       ordinary on-policy opening)
    \\              mix25   (#392: the same reachable dump starts 25% of games; the other 75% retain the
    \\                       ordinary on-policy opening so the shared value remains calibrated)
    \\              riskmix25 (#392: mix25 with balanced low-space 2048 / 4096 / 8192+ checkpoints)
    \\              riskmix   (#395: balanced risk starts at the index-12 percentage; 0..100,
    \\                         default 25. `riskmix25` remains the fixed-25 compatibility alias)
    \\              adam    (#231: `par` only. The batch gradient is stepped by Adam instead of plain SGD, so
    \\                       every parameter moves about adam_lr per step whatever its gradient scale is)
    \\              tailw   (#232: weights every per-move TD sample by how few empty cells its board has, so
    \\                       the late game takes up to `1 + tail_alpha` times the step of an open board)
    \\              clamp   (#234: bounds the TD target at +/- `clamp` (default 200, i.e. score 200,000) so a
    \\                       diverging value cannot bootstrap itself; `par` compatible)
    \\              shape   (#277: potential-based reward shaping with the empty-cell potential
    \\                       Phi = shape_c * empties / 15, so the target is reward + Phi(after) -
    \\                       Phi(before) + V(after); `par` compatible, coefficient in the row-spec slot,
    \\                       default 1, 0 refused. Only the per-move td1 + greedy1 path)
    \\              clip    (#246: bounds the update itself, cap in the row-spec slot, mode at arg 14:
    \\                       `norm` (default, `par` only) scales the merged batch delta to an L2 norm of
    \\                       the cap; `step` caps every |dw| of a step at the cap; `par` compatible)
    \\  pairw         (#210) paired comparison of two weight files: A = weights_path with `deep`,
    \\                B = the path after the `-` par slot with `deep`, same spawn tape per game
    \\                middle and terminal board phases; eval-only, no default-policy effect
    \\  tailhead      (#403) frozen 128/32 trunk plus one output head trained only on 8192+ states;
    \\                loads a plain base from GAME2048_TAIL_BASE (default ai/solver/nn_weights.bin)
    \\                and writes a distinct 2048-TH file to weights_path
    \\  pairleaf      (#260) A = current, B = omit the last reward before a leaf; same spawn tape,
    \\  pairq        A = f32 pair-LUT leaf, B = the int16 quantized leaf (`qleaf`) on the same net and
    \\                spawn tape; search mode from arg 11 (default `deep`, any `nn.Mode` name). eval-only
    \\  pairesn       (#361) A = one net, B = the mean of A's net and the extra path; same spawn tape,
    \\                optional search mode `deep` (default) or `deep3` at arg 12
    \\  pairrow       (#267) paired comparison of two eval rows: A = the row index at the dump slot
    \\                (arg 11), B = the index at arg 12, same net and spawn tape; prints per-side
    \\                avg score, reach8192, leaves/move and serially measured ms/move.
    \\                Optional arg 13/14 = pool dump path and rung tile (e.g. `.auto/pools/risk-v2.dmp 4096`):
    \\                pair i starts from board i of that rung's pool instead of the opening, both sides
    \\                on the same board and tape (mid-pool paired eval, cheaper than a full game).
    \\  leaf          (#260) eval-only candidate; rows 2 (`deep`) and 4 (`deep3`) omit the leaf reward
    \\  par           literal "par": train self-play in parallel batches of min(cpu count, 8) games;
    \\                game i uses seed train_seed + i and the batch result is the mean of its games.
    \\                (#99) as arg 10 it batches any stateless variant (base|backward|replay|tnet|sym|symlam|
    \\                nstep|resume); as arg 6 it keeps its old meaning, the plain per-move variant only,
    \\                so replay_k is ignored there but its slot must be filled to reach weights_path.
    \\                Not supported for priority|midgame|midmix (cross-game replay buffer)
    \\                or d2|d3 (#167: the teacher search is the whole cost). t2|p2|tp2 (#158) are plain
    \\                per-move runs, so (#228) they batch like base. "-" here means the same as leaving
    \\                it out, which is how dump_path is reached.
    \\  replay_k      afterstates re-trained per game for variant replay|tnet (default 30)
    \\  weights_path  file to load (train_games 0) or write (default ai/solver/nn_weights.bin); use a temp path for variant runs
    \\  train_seed    seed for weight init and self-play games (default 1, omitted = same weights as before #56)
    \\  dump_path     file for the deep-position buffer (#159); required by dump variants|restart, after a "-" par slot
    \\                For tch: the teacher search mode, `deep3` (default) or `h4` (3-ply + 4-ply in the endgame)
    \\  batch_scale   (#137) multiplier on the merged batch delta for `par` runs (default = sqrt of the
    \\                batch size, #203; `-` = 1 = the old mean, `8` = the #208 linear rule). Sits after
    \\                the "-" par dump slot
    \\  rows          (#203) eval-table rows to run, comma list after batch_scale (`-` = all), e.g.
    \\                "0,2" for 1-ply and 2-ply only; the 3-ply rows dominate a measurement run.
    \\                For variant adam this slot is adam_lr instead (default 0.01), like dist's divisor,
    \\                tailw's tail_alpha (default 1: twice the step on a full board), clamp's ceiling,
    \\                tnet's sync interval in merged batches (default 100) and clip's cap (default 1, the
    \\                sym_batch_clip scale). Arg 14 then picks clip's mode, `norm` (default) or `step`.
    \\
    \\A slot the run does not read is refused with any value but its default: replay_k outside
    \\replay|tnet|lam|rlam|dson, and train_seed at train_games 0 (tch|tchadd excepted).
    \\
    \\  variant+xtime (#336) one explicit extension after a promising first timeout: training 60 -> 300
    \\                seconds per game, NN evaluation 30 -> 120 minutes per game. Otherwise no extension.
    \\                A timed-out game is never aggregated or saved; a second timeout closes inconclusive.
    \\Weights are written to `weights_path` only when train_games > 0;
    \\train_games = 0 (eval only) never writes.
    \\A training run whose weights_path resolves to ai/solver/nn_weights.bin (or any file with that
    \\name) is refused, so a short command line cannot overwrite the shipped net; set
    \\GAME2048_ALLOW_SHIPPED_WRITE=1 to replace it on purpose.
    \\GAME2048_MC_MIX=<0..100> (#417) trains a drawn start's value toward the return its own recording
    \\                game earned, once per game, for that share of the pool starts; needs the pool's
    \\                `.final` sidecar.
    \\GAME2048_PER_MOVE_ADAM=1 (#430) takes one lazy Adam step per TD update instead of the plain SGD
    \\                step, at GAME2048_PER_MOVE_ADAM_LR; the moments are cross-game state, so `par`
    \\                refuses it.
    \\GAME2048_PRIORITY_REPLAY=1|midgame|midmix (#438) gives a start-mix recipe the |TD error| replay
    \\buffer; `par` refuses it, so the run is serial.
    \\GAME2048_TEMPORAL_COHERENCE=1 (#439) scales each weight's per-move step by its own |E| / A;
    \\                the statistics are cross-game state, so `par` refuses it.
    \\GAME2048_TARGET_NET=<path> (#437) freezes the bootstrap net for the whole run, so a `search2`
    \\                target is stationary; GAME2048_TARGET_CLAMP=<上限> bounds the TD target.
    \\
    \\No arguments (e.g. `zig build nn` without `--`) prints this and exits: it must not retrain and
    \\overwrite ai/solver/nn_weights.bin (#207).
    \\
;

const default_weights_path = "ai/solver/nn_weights.bin";

fn popartModeAllowed(is_popart: bool, is_resume: bool, train_games: u32) bool {
    return !is_popart or is_resume or train_games > 0;
}

/// A training run that resolves `weights_path` to the shipped net is refused unless the caller opts
/// in. The basename is compared as well, so an absolute path into another checkout cannot slip past.
fn shippedWeightsWriteAllowed(
    allocator: std.mem.Allocator,
    cwd: []const u8,
    train_games: u32,
    weights_path: []const u8,
    allow_shipped_write: bool,
) !bool {
    if (train_games == 0 or allow_shipped_write) return true;
    const output_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, weights_path });
    defer allocator.free(output_path);
    if (std.ascii.eqlIgnoreCase(std.fs.path.basename(output_path), std.fs.path.basename(default_weights_path))) return false;
    const shipped_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, default_weights_path });
    defer allocator.free(shipped_path);
    return !std.mem.eql(u8, output_path, shipped_path);
}

/// A terminal-head run reads the shipped net as its frozen base and writes its own file, so the two
/// paths must differ.
fn tailHeadTrainingPathAllowed(
    allocator: std.mem.Allocator,
    cwd: []const u8,
    train_games: u32,
    weights_path: []const u8,
    base_path: []const u8,
) !bool {
    if (train_games == 0) return true;
    const output_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, weights_path });
    defer allocator.free(output_path);
    if (std.ascii.eqlIgnoreCase(std.fs.path.basename(output_path), std.fs.path.basename(default_weights_path))) return false;
    const source_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, base_path });
    defer allocator.free(source_path);
    return !std.mem.eql(u8, output_path, source_path);
}

fn popartTrainingPathAllowed(
    allocator: std.mem.Allocator,
    cwd: []const u8,
    train_games: u32,
    weights_path: []const u8,
    allow_shipped_write: bool,
) !bool {
    if (train_games == 0 or allow_shipped_write) return true;
    const output_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, weights_path });
    defer allocator.free(output_path);
    if (std.ascii.eqlIgnoreCase(std.fs.path.basename(output_path), std.fs.path.basename(default_weights_path))) return false;
    const shipped_path = try std.fs.path.resolveAlloc(allocator, &.{ cwd, default_weights_path });
    defer allocator.free(shipped_path);
    return !std.mem.eql(u8, output_path, shipped_path);
}

// Positional defaults, one named constant each (`usage` above is the compatibility surface).
const default_train_games: u32 = 2000;
const default_eval_games: u32 = 100;
const default_eval_seed: u64 = 1000;
const default_learning_rate: f64 = 0.003;
const default_replay_k: usize = 30;
const default_seed_ranges: u32 = 1;
/// Appended after `weights_path` so existing command lines keep their meaning.
const default_train_seed: u64 = 1;

const RunPhase = game_limit.RunPhase;

/// A spent normal budget permits `variant+xtime` exactly once. A second timeout closes the trial
/// as inconclusive, never as an adopted or completed game.
fn gameTimeLimitNs(phase: RunPhase, extended: bool) u64 {
    return game_limit.limitNs(phase, extended);
}

fn promisingTimeout(score: u32, max_tile: core.Tile, extended: bool) bool {
    return game_limit.promising(score, max_tile, extended);
}

fn evaluationOptions(base: nn.Options, extended: bool) nn.Options {
    var out = base;
    out.game_time_limit_ns = gameTimeLimitNs(.evaluate, extended);
    return out;
}

/// Every accepted `variant` string, one tag per variant. The table owns the facts and options builders.
const Variant = enum {
    base,
    backward,
    replay,
    tnet,
    priority,
    midgame,
    midmix,
    sym,
    symlam,
    symbatch,
    rsym,
    rtgt,
    td1t,
    explore,
    explore20,
    open8,
    open16,
    nstep,
    death,
    t2,
    p2,
    tp2,
    d2,
    d3,
    dumpp2,
    tch,
    tchadd,
    dist,
    dson,
    oi,
    oi16,
    @"resume",
    resumep2,
    mstd,
    dump,
    riskdump,
    riskdump2,
    restart,
    mix10,
    mix25,
    riskmix25,
    riskmix,
    adam,
    tailw,
    clamp,
    shape,
    clip,
    pairw,
    tailhead,
    pairleaf,
    pairq,
    pairesn,
    pairrow,
    leaf,
    pair,
    par,
    lam,
    rlam,
    popart,
    popartresume,
    expspawn,
    expspawn1,
    expspawn2,
    resumexp1,
    /// Not in `variant_specs`: the placeholder for a name no entry matched. It carries every default
    /// fact and no builder, so `main` prints the usage where the old chain's final `else` did - the
    /// same place, and after the same parses, as before the table existed (the old code parsed later
    /// slots before it noticed the name was unknown).
    unknown,
};

/// Which arm of the old `max_args` if-chain a variant used. `rows` is the arm shared by the variants
/// that read the eval-row slot; the others carry one variant-specific ceiling.
const MaxArgs = enum { clip, value, rows, teacher, dump, pairw_pairleaf, pairrow };

/// The teacher pass over a dump: `tch` replaces `<dump_path>.tch`, `tchadd` appends to it.
const TeacherKind = enum { none, write, append };

/// Which two sides a paired run plays on one spawn tape. `tape` replays one net at `deep` then
/// `deep3`, `weights` loads a second file from the dump slot, `ens` averages the two nets, `leaf`
/// drops the leaf reward on B, `qleaf` evaluates B with the quantized int16 leaf instead of the f32
/// leaf, and `rows` compares two eval rows of the table.
const PairKind = enum { tape, weights, ens, leaf, qleaf, rows };

/// PopArt target normalization; `resume` reloads the `<weights_path>.popart` sidecar as well.
const PopArtKind = enum { none, fresh, @"resume" };

/// What a run does with `dump_path` once the slot is required: load it before training, or write
/// it after.
const DumpIo = enum { none, read, write };

/// What a run does with the teacher file: load it for the regression, with or without the
/// self-play TD half.
const DistillKind = enum { none, with_td, only };

/// Everything a variant's `nn.Options` builder reads. The buffers the options point at (`adam`,
/// `popart`, `priority`, `dump`, `teachers`, the `tnet` snapshot) belong to `main`, so they are borrowed
/// here; `args` is the raw command line, read only through the `parse*` helpers.
const BuildCtx = struct {
    args: []const []const u8,
    replay_k: usize,
    learning_rate: f64,
    adam: *nn.Adam,
    /// the target moments `popart`/`popartresume` point at; `main` owns it because the sidecar
    /// load and save happen around the game loop, outside the options.
    popart: *nn.PopArtState,
    priority: *nn.Priority,
    dump: *nn.Dump,
    teachers: *nn.Teachers,
    /// `tnet`: the snapshot the next-state value of every TD target is read from.
    target_net: *const nn.Net,
    /// parsed in `main`, which also needs it for the `par` rejection and the `clip:<mode>` log.
    clip_mode: ClipMode,
    /// parsed in `main` before the options are built, where the old chain parsed it: reading it
    /// inside the builder would reorder it after `replay_k`/`batch_scale` and turn an `InvalidDistill*`
    /// on a line with two bad slots into their error.
    dist_mix: DistillMix,
};

/// One variant's `nn.Options`, built from the command line. The tail every variant shares
/// (`batch_scale`, `nn.validateOptions`) stays in `main`.
const BuildFn = *const fn (*const BuildCtx) anyerror!nn.Options;

/// Facts that depend on the variant name. `build` is the entry's options builder (`null` only for the
/// `.unknown` placeholder, which exists to print the usage), `load_weights` loads `weights_path`
/// before training, `dump` requires the index-11 dump path, `rows` reads index 13 as eval rows, and
/// `max_args` selects the cap. The rest are what `main` does with the run once its options are built.
const VariantSpec = struct {
    variant: Variant,
    build: ?BuildFn = null,
    load_weights: bool = false,
    dump: bool = false,
    rows: bool = true,
    max_args: MaxArgs = .rows,
    /// Arg 7 (`replay_k`) reaches `nn.Options` only through the builders that set it, and `dson`
    /// reads it to refuse a non-zero value. Every other variant drops it, so a value other than the
    /// default there is refused instead of silently ignored.
    reads_replay_k: bool = false,
    /// The teacher pass, which prices a dump and returns before training.
    teacher: TeacherKind = .none,
    /// The paired comparison, which returns before the eval table.
    pair: ?PairKind = null,
    /// The variant never trains, so `train_games` has to be 0.
    eval_only: bool = false,
    /// Seven staged nets instead of one.
    staged: bool = false,
    /// Optimistic initialization: the random init is multiplied by this.
    init_scale: u8 = 1,
    /// PopArt target normalization on the plain serial TD(0) path.
    popart: PopArtKind = .none,
    /// What the run does with `dump_path`.
    dump_io: DumpIo = .none,
    /// What the run does with the teacher file.
    distill: DistillKind = .none,
    /// The Adam step only exists on the merged `par` batch.
    adam: bool = false,
    /// The frozen bootstrap snapshot is refreshed between merged batches, so it needs `par`.
    tnet: bool = false,
    /// Arg 14 picks which ceiling applies, and `norm` bounds the merged `par` delta.
    clip: bool = false,
};

/// One entry per accepted variant. The order is only for readers; lookup uses the tag name.
const variant_specs = [_]VariantSpec{
    .{ .variant = .base, .build = &buildPlain },
    .{ .variant = .backward, .build = &buildBackward },
    .{ .variant = .replay, .build = &buildReplay, .reads_replay_k = true },
    .{ .variant = .tnet, .build = &buildTnet, .rows = false, .max_args = .value, .reads_replay_k = true, .tnet = true },
    .{ .variant = .priority, .build = &buildPriority },
    .{ .variant = .midgame, .build = &buildMidgame },
    .{ .variant = .midmix, .build = &buildMidmix },
    .{ .variant = .sym, .build = &buildSym },
    .{ .variant = .symlam, .build = &buildSymLambda },
    .{ .variant = .symbatch, .build = &buildSymBatch },
    .{ .variant = .rsym, .build = &buildRsym },
    .{ .variant = .td1t, .build = &buildTd1t },
    .{ .variant = .rtgt, .build = &buildRtgt },
    .{ .variant = .explore, .build = &buildExplore },
    .{ .variant = .explore20, .build = &buildExplore20 },
    .{ .variant = .open8, .build = &buildOpen8 },
    .{ .variant = .open16, .build = &buildOpen16 },
    .{ .variant = .nstep, .build = &buildNstep },
    .{ .variant = .death, .build = &buildDeath },
    .{ .variant = .t2, .build = &buildT2, .load_weights = true },
    .{ .variant = .p2, .build = &buildP2, .load_weights = true },
    .{ .variant = .tp2, .build = &buildTp2, .load_weights = true },
    .{ .variant = .d2, .build = &buildD2 },
    .{ .variant = .d3, .build = &buildD3 },
    // `riskdump2` records the same balanced deep pool as `riskdump`, but from 2-ply self-play, the
    // distribution the 2-ply evaluation actually visits (#419).
    .{ .variant = .riskdump2, .build = &buildRiskDump2, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .write },
    .{ .variant = .dumpp2, .build = &buildDumpP2, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .write },
    .{ .variant = .tch, .build = &buildPlain, .load_weights = true, .dump = true, .max_args = .teacher, .teacher = .write, .dump_io = .read },
    .{ .variant = .tchadd, .build = &buildPlain, .load_weights = true, .dump = true, .max_args = .teacher, .teacher = .append, .dump_io = .read },
    .{ .variant = .dist, .build = &buildDist, .load_weights = true, .dump = true, .rows = false, .max_args = .value, .distill = .with_td },
    .{ .variant = .dson, .build = &buildDson, .load_weights = true, .dump = true, .rows = false, .max_args = .value, .reads_replay_k = true, .distill = .only },
    .{ .variant = .oi, .build = &buildPlain, .init_scale = 4 },
    .{ .variant = .oi16, .build = &buildPlain, .init_scale = 16 },
    .{ .variant = .@"resume", .build = &buildPlain, .load_weights = true },
    .{ .variant = .resumep2, .build = &buildP2, .load_weights = true },
    .{ .variant = .mstd, .build = &buildPlain, .staged = true },
    .{ .variant = .dump, .build = &buildDump, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .write },
    .{ .variant = .riskdump, .build = &buildRiskDump, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .write },
    .{ .variant = .restart, .build = &buildRestart, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .read },
    .{ .variant = .mix10, .build = &buildMix10, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .read },
    .{ .variant = .mix25, .build = &buildMix25, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .read },
    .{ .variant = .riskmix25, .build = &buildRiskMix25, .load_weights = true, .dump = true, .max_args = .dump, .dump_io = .read },
    .{ .variant = .riskmix, .build = &buildRiskMix, .load_weights = true, .dump = true, .max_args = .teacher, .dump_io = .read },
    .{ .variant = .adam, .build = &buildAdam, .rows = false, .max_args = .value, .adam = true },
    .{ .variant = .tailw, .build = &buildTailw, .rows = false, .max_args = .value },
    .{ .variant = .clamp, .build = &buildClamp, .rows = false, .max_args = .value },
    .{ .variant = .shape, .build = &buildShape, .rows = false, .max_args = .value },
    .{ .variant = .clip, .build = &buildClip, .rows = false, .max_args = .clip, .clip = true },
    .{ .variant = .pairw, .build = &buildPlain, .rows = false, .max_args = .pairw_pairleaf, .pair = .weights },
    .{ .variant = .pairleaf, .build = &buildPlain, .rows = false, .max_args = .pairw_pairleaf, .pair = .leaf, .eval_only = true },
    .{ .variant = .pairq, .build = &buildPlain, .rows = false, .max_args = .pairw_pairleaf, .pair = .qleaf, .eval_only = true },
    .{ .variant = .pairesn, .build = &buildPlain, .rows = false, .max_args = .pairw_pairleaf, .pair = .ens },
    .{ .variant = .pairrow, .build = &buildPlain, .rows = false, .max_args = .pairrow, .pair = .rows, .eval_only = true },
    .{ .variant = .leaf, .build = &buildLeaf, .eval_only = true },
    .{ .variant = .pair, .build = &buildPlain, .rows = false, .pair = .tape },
    .{ .variant = .tailhead, .build = &buildRiskMix, .load_weights = true, .dump = true, .max_args = .teacher, .dump_io = .read },
    .{ .variant = .par, .build = &buildPlain },
    .{ .variant = .lam, .build = &buildSweepReplay, .max_args = .value, .reads_replay_k = true },
    .{ .variant = .rlam, .build = &buildSweepReplay, .load_weights = true, .max_args = .value, .reads_replay_k = true },
    .{ .variant = .popart, .build = &buildPopart, .popart = .fresh },
    .{ .variant = .popartresume, .build = &buildPopartResume, .load_weights = true, .popart = .@"resume" },
    .{ .variant = .expspawn, .build = &buildExpectedSpawn },
    .{ .variant = .expspawn1, .build = &buildExpectedSpawn1 },
    .{ .variant = .expspawn2, .build = &buildExpectedSpawn2 },
    .{ .variant = .resumexp1, .build = &buildResumeExpectedSpawn1, .load_weights = true },
};

// One builder per options family: the arms of the options if-chain moved out of `main`, each
// keeping the variant's `parse*` call next to the field it fills. A builder that ignores the command
// line takes `_` instead of the context.

/// The plain per-move TD path: `base`, `resume`, `par`, the paired runs and the teacher pass all run
/// it with the default options, and `oi`/`oi16`/`mstd` differ from it outside `nn.Options`.
fn buildPlain(_: *const BuildCtx) anyerror!nn.Options {
    return .{};
}

/// `leaf` is the eval-only omit-leaf candidate: the rows take the flag up in the eval loop.
fn buildLeaf(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .omit_leaf_reward = true };
}

/// Re-train every stored afterstate from last to first after the game.
fn buildBackward(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .backward = true };
}

/// `replay`: re-train the last `replay_k` afterstates once more after the game.
fn buildReplay(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .replay_k = ctx.replay_k };
}

/// `lam` / `rlam`: the replay sweep run as TD(lambda) over one accumulating trace, so index
/// 13 is the lambda and `0` is the plain TD(0) sweep (the control).
fn buildSweepReplay(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .replay_k = ctx.replay_k, .sweep_lambda = try parseSweepLambda(ctx.args) };
}

/// `tnet`: `replay` whose next-state value comes from the frozen snapshot in `TargetSync`.
fn buildTnet(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .replay_k = ctx.replay_k, .target_net = ctx.target_net };
}

/// `priority`: 32 extra updates per game drawn from the shared |TD error| buffer.
fn buildPriority(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .priority = ctx.priority };
}

/// `midgame`: the buffer's extra updates draw from the 4..7 empty-cell bucket only.
fn buildMidgame(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .priority = ctx.priority, .midgame = true };
}

/// `midmix`: uniform over the whole buffer, |TD error| inside the 4..7 bucket.
fn buildMidmix(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .priority = ctx.priority, .midmix = true };
}

/// `sym`: every per-move update applied to all 8 dihedral transforms of the afterstate.
fn buildSym(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .symmetry = true };
}

/// `symlam`: `sym` plus TD(lambda) eligibility traces.
fn buildSymLambda(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .symmetry = true, .lambda = 0.7 };
}

/// `symbatch`: the 8 transformed gradients averaged and norm-clipped into one step.
fn buildSymBatch(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .sym_batch = true };
}

/// `rsym`: one update per move, on a uniformly random dihedral transform.
fn buildRsym(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .rsym = true };
}

/// `rtgt`: `rsym` with the TD target's next board rotated by the same transform.
fn buildRtgt(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .rtgt = true };
}

/// `td1t`: half the per-move updates train the transposed afterstate (#362).
fn buildTd1t(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .transpose_updates = true };
}

/// `explore`: 5% of the self-play moves are uniformly random instead of greedy.
fn buildExplore(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .explore = 0.05 };
}

fn buildExplore20(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .explore = 0.20 };
}

/// `open8`: the first 8 moves are uniformly random and train nothing.
fn buildOpen8(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .warm_open = 8 };
}

fn buildOpen16(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .warm_open = 16 };
}

/// `nstep`: online n-step TD with n = 4.
fn buildNstep(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .nstep = 4 };
}

/// `death`: -1 per move plus a backward sweep, so the value learns moves to game over.
fn buildDeath(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .death = true };
}

/// `t2`: the TD target is the eval's 2-ply search value of the post-spawn board.
fn buildT2(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .target = .search2 };
}

/// `p2`: the self-play move is the eval's 2-ply search instead of the 1-ply argmax.
fn buildP2(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .selfplay = .deep2 };
}

/// `tp2`: both sides aligned with the 2-ply eval.
fn buildTp2(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .target = .search2, .selfplay = .deep2 };
}

/// `d2` / `d3`: the per-move target and the self-play move are the deep search's, at 2 or 3 ply.
fn buildD2(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .teacher = .deep };
}

fn buildD3(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .teacher = .deep3 };
}

/// `adam`: Adam on the merged batch gradient; `par` is required, checked in `main`.
fn buildAdam(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .adam = ctx.adam, .adam_lr = try parseAdamLr(ctx.args) };
}

/// `tailw`: per-sample step weight from the afterstate's empty-cell count.
fn buildTailw(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .tail_alpha = try parseTailAlpha(ctx.args) };
}

/// `clamp`: ceiling on the TD target, so a diverging value cannot bootstrap itself.
fn buildClamp(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .clamp = try parseClamp(ctx.args) };
}

/// `shape`: potential-based shaping with the empty-cell potential, coefficient at index 13.
fn buildShape(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .shape_c = try parseShapeC(ctx.args) };
}

/// `clip`: `norm` caps the L2 norm of one merged batch delta, `step` every |dw| of a step.
/// Both read the cap at index 13; the mode at index 14 was parsed in `main`, which refuses a `norm`
/// cap without `par`.
fn buildClip(ctx: *const BuildCtx) anyerror!nn.Options {
    var opts: nn.Options = .{};
    const cap = try parseStepCap(ctx.args);
    switch (ctx.clip_mode) {
        .norm => opts.grad_clip = cap,
        .step => opts.step_clip = cap,
    }
    return opts;
}

/// `dump`: record every afterstate of the plain per-move path whose max tile reached 4096.
fn buildDump(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .dump_record = true, .dump = ctx.dump, .selfplay = .greedy1 };
}

fn buildRiskDump(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .dump_record = true, .risk_dump_record = true, .dump = ctx.dump, .selfplay = .greedy1 };
}

/// `riskdump2`: `riskdump`'s balanced deep pool recorded under 2-ply self-play (#419).
fn buildRiskDump2(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .dump_record = true, .risk_dump_record = true, .dump = ctx.dump, .selfplay = .deep2 };
}

/// `dumpp2`: the same buffer from 2-ply self-play boards, the distribution the 2-ply eval
/// actually visits, which is what the teacher regression is supposed to fix.
fn buildDumpP2(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .dump_record = true, .dump = ctx.dump, .selfplay = .deep2 };
}

/// `restart`: every self-play game starts on a deep afterstate of `dump` plus one spawn.
fn buildRestart(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .restart = true, .dump = ctx.dump };
}

fn buildMix10(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .restart_percent = 10, .dump = ctx.dump };
}

fn buildMix25(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .restart_percent = 25, .dump = ctx.dump };
}

fn buildRiskMix25(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .restart_percent = 25, .risk_restart = true, .dump = ctx.dump };
}

fn buildRiskMix(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .restart_percent = try parseRestartPercent(ctx.args), .risk_restart = true, .dump = ctx.dump };
}

/// `dist`: the per-move TD plus one teacher regression per `distill_every` steps at
/// `distillRate` (the TD rate over the index-13 divisor, see ).
fn buildDist(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{
        .distill = ctx.teachers,
        .distill_every = ctx.dist_mix.every,
        .distill_lr = distillRate(ctx.learning_rate, ctx.dist_mix.div),
    };
}

/// `dson`: the teacher regression alone, with no self-play TD update.
fn buildDson(ctx: *const BuildCtx) anyerror!nn.Options {
    var opts = try buildDist(ctx);
    opts.distill_only = true;
    return opts;
}

/// `popart`: plain TD(0) whose target is normalized by the running moments in `PopArtState`. The
/// builder only borrows the state; the rescale of `w3`/`b3` and of the target happens inside
/// `nn.trainStep`, and `main` refuses `par` because the moments are cross-move state.
fn buildPopart(ctx: *const BuildCtx) anyerror!nn.Options {
    return .{ .popart = ctx.popart };
}

/// `expspawn`: the opt-in expected-spawn TD(0) of #321. Its target replaces the sampled bootstrap, so
/// `nn.validateOptions` refuses every option that would change the update, the target or the policy;
/// the command line only picks the variant.
fn buildExpectedSpawn(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .expected_spawn = true };
}

/// `expspawn1` / `expspawn2` (#360): the same target, averaged over only K spawn cells chosen
/// deterministically from the afterstate's hash, so the cost is 2K branches instead of 2E.
fn buildExpectedSpawn1(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .expected_spawn = true, .expected_spawn_cells = 1 };
}

fn buildExpectedSpawn2(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .expected_spawn = true, .expected_spawn_cells = 2 };
}

/// `resumexp1` (#360): `expspawn1`'s target on the `resume` path. Loading is a spec property, not an
/// option, so the plain-TD(1) guard `validateOptions` enforces still holds.
fn buildResumeExpectedSpawn1(_: *const BuildCtx) anyerror!nn.Options {
    return .{ .expected_spawn = true, .expected_spawn_cells = 1 };
}

/// `popartresume`: the same options as `popart`. The difference is the spec row's
/// `load_weights`, which makes `main` load `weights_path` and then the `<weights_path>.popart` sidecar
/// into the same borrowed state before training or an eval-only run.
fn buildPopartResume(ctx: *const BuildCtx) anyerror!nn.Options {
    return buildPopart(ctx);
}

/// Resolve a command-line variant name exactly once. This is the only variant-name comparison left.
fn findVariant(name: []const u8) ?VariantSpec {
    for (variant_specs) |spec| {
        if (std.mem.eql(u8, name, @tagName(spec.variant))) return spec;
    }
    return null;
}

const ParsedVariant = struct { spec: VariantSpec, extended_time: bool };

/// A guarded argv slot the chosen run does not read, with the value it arrived with.
const UnreadSlot = struct { name: []const u8, index: usize, given: u64, default: u64 };

/// The first guarded slot the run does not read while carrying a value other than its default.
/// `replay_k` (arg 7) is a variant fact; `train_seed` (arg 9) is read by every run that plays
/// training games and by the teacher pass, which prices the dump with it even at train_games 0.
/// A slot the run does not read is a dead knob - moving it compares two identical runs - so `main`
/// refuses the value instead of dropping it.
fn unreadSlot(spec: VariantSpec, train_games: u32, replay_k: usize, train_seed: u64) ?UnreadSlot {
    if (!spec.reads_replay_k and replay_k != default_replay_k) {
        return .{ .name = "replay_k", .index = 7, .given = replay_k, .default = default_replay_k };
    }
    const reads_seed = train_games > 0 or spec.teacher != .none;
    if (!reads_seed and train_seed != default_train_seed) {
        return .{ .name = "train_seed", .index = 9, .given = train_seed, .default = default_train_seed };
    }
    return null;
}

fn parseVariantName(name: []const u8) ?ParsedVariant {
    const suffix = "+xtime";
    const extended = std.mem.endsWith(u8, name, suffix);
    const base_name = if (extended) name[0 .. name.len - suffix.len] else name;
    const spec = findVariant(base_name) orelse return null;
    return .{ .spec = spec, .extended_time = extended };
}

/// Reproduce the old `max_args` if-chain from the table facts and the two runtime slots that feed it.
fn maxArgs(spec: VariantSpec, row_spec: ?[]const u8, use_par: bool) usize {
    if (spec.variant == .riskmix and use_par) return 14;
    return switch (spec.max_args) {
        .clip => 15,
        .value => 14,
        .rows => if (row_spec != null) 14 else if (use_par) 13 else 11,
        .teacher => if (row_spec != null) 14 else 13,
        .dump => if (row_spec != null) 14 else 12,
        .pairw_pairleaf => if (use_par) 13 else 12,
        .pairrow => 15,
    };
}

/// Fill `sel` from the `rows` argument: comma-separated indices, any bad token or an index
/// past the table is an error, so a typo never silently runs the full table.
fn parseRows(sel: []bool, spec: []const u8) !void {
    @memset(sel, false);
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |tok| {
        const idx = std.fmt.parseInt(usize, std.mem.trim(u8, tok, " "), 10) catch return error.InvalidRow;
        if (idx >= sel.len) return error.InvalidRow;
        sel[idx] = true;
    }
}

/// Default `par` step multiplier: sqrt of the batch size. The linear rule (= the batch size)
/// matches serial over 20k games but oversteps on a 100k run at lr 0.003 (three seeds land 26k-68k
/// behind the shipped net in the paired test), while sqrt stays at the shipped net's level.
fn batchScaleFor(batch_size: usize) f64 {
    return @sqrt(@as(f64, @floatFromInt(batch_size)));
}

fn defaultBatchScale() f64 {
    return batchScaleFor(nn.trainBatchSize());
}

/// Positional arg 10, appended after `train_seed`: the literal "par" runs the variant of arg 6 in
/// parallel batches. "-" is the explicit "no par" placeholder that opens the dump slots
/// of ; any other value is a typo.
///
/// Batch delta multiplier for `par` runs, arg 12 (after the `par` slot and its `-` dump slot):
/// omitted = `defaultBatchScale`, `-` = the historical 1.0 ("mean of the per-game deltas", which
/// under-trains by 1/games), a number = that multiplier (`8` = the linear rule).
fn parseBatchScale(args: []const []const u8) !f64 {
    if (args.len <= 12) return defaultBatchScale();
    if (std.mem.eql(u8, args[12], "-")) return 1.0;
    return std.fmt.parseFloat(f64, args[12]) catch error.InvalidBatchScale;
}

/// `tch` takes the teacher's search mode at arg 12: `deep3` (the default) or `h4`
/// (`phase_h4`: 3-ply everywhere plus 4-ply in the endgame), which prices the deep boards the
/// dump actually holds with one more ply. Typo = error, so a label pass never silently uses the old mode.
fn parseTeacherMode(args: []const []const u8) !nn.Mode {
    if (args.len <= 12) return .deep3;
    const name = args[12];
    if (std.mem.eql(u8, name, "-") or std.mem.eql(u8, name, "deep3")) return .deep3;
    if (std.mem.eql(u8, name, "h4")) return .phase_h4;
    if (std.mem.eql(u8, name, "deep")) return .deep;
    return error.InvalidTeacherMode;
}

/// `riskmix` takes the deep share after the dump path: arg 12 is the percentage (0..100, default 25).
fn parseRestartPercent(args: []const []const u8) !u8 {
    const par = args.len > 10 and std.mem.eql(u8, args[10], "par");
    const index: usize = if (par) 13 else 12;
    if (args.len <= index or std.mem.eql(u8, args[index], "-")) return 25;
    const percent = std.fmt.parseInt(u8, args[index], 10) catch return error.InvalidRestartPercent;
    if (percent > 100) return error.InvalidRestartPercent;
    return percent;
}

/// `dist` / `dson` take the teacher mix after the dump path: arg 12 is `distill_every`
/// (1 = every step) and arg 13 is the divisor applied to the TD rate for teacher updates (0 = same rate).
const DistillMix = struct { every: u32 = 1, div: f64 = 0 };

fn parseDistillMix(args: []const []const u8) !DistillMix {
    var mix: DistillMix = .{};
    if (args.len > 12 and !std.mem.eql(u8, args[12], "-")) {
        mix.every = std.fmt.parseInt(u32, args[12], 10) catch return error.InvalidDistillEvery;
    }
    if (args.len > 13 and !std.mem.eql(u8, args[13], "-")) {
        mix.div = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidDistillLr;
        if (!(mix.div >= 0)) return error.InvalidDistillLr;
    }
    return mix;
}

/// Absolute teacher step: the TD rate divided by the arg-13 divisor, or 0 for "same as TD".
///
/// `nn.Options.distill_lr` is an absolute rate (see its tests in `nn.zig`), so the divisor has to be
/// applied here, where the TD rate is known. The code wrote `1 / div` into the field instead, and
/// `dist` with the documented divisor of 10 therefore took steps 300x the TD rate at lr 3e-4: the net
/// blew up to NaN within a few thousand games.
fn distillRate(learning_rate: f64, div: f64) f64 {
    return if (div > 0) learning_rate / div else 0;
}

fn parseParFlag(args: []const []const u8) !bool {
    if (args.len <= 10) return false;
    if (std.mem.eql(u8, args[10], "-")) return false;
    if (!std.mem.eql(u8, args[10], "par")) return error.InvalidParFlag;
    return true;
}

/// Adam's own step size for variant `adam`, at the row-spec slot (dist owns that slot for its
/// teacher divisor, so the two variants never collide).
fn parseAdamLr(args: []const []const u8) !f64 {
    if (args.len <= 13) return 0.01;
    if (std.mem.eql(u8, args[13], "-")) return 0.01;
    const lr = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidAdamLr;
    if (!(lr > 0)) return error.InvalidAdamLr;
    return lr;
}

/// Ceiling on the TD target for variant `clamp`, at the same row-spec slot as Adam's step size and
/// `tailw`'s alpha. 0 or `-` leaves the target alone (i.e. a plain `base` run), so a value is required.
fn parseClamp(args: []const []const u8) !f64 {
    if (args.len <= 13) return 200;
    if (std.mem.eql(u8, args[13], "-")) return 200;
    const cap = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidClamp;
    if (!(cap > 0)) return error.InvalidClamp;
    return cap;
}

/// `sweep_lambda` of the `rlam` variant, at the row-spec slot (index 13). Default 0.7; `0`
/// restores the plain TD(0) replay sweep, which is the control of the comparison, so 0 is allowed
/// (unlike `tailw`, where 0 would silently make the variant a plain `base`) but negatives are refused.
fn parseSweepLambda(args: []const []const u8) !f64 {
    if (args.len <= 13) return default_sweep_lambda;
    if (std.mem.eql(u8, args[13], "-")) return default_sweep_lambda;
    const lambda = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidSweepLambda;
    if (!(lambda >= 0 and lambda <= 1)) return error.InvalidSweepLambda;
    return lambda;
}

/// `tail_alpha` for variant `tailw`, at the same row-spec slot as Adam's step size: the step of a
/// per-move sample is `lr * (1 + alpha * (15 - empties) / 15)`, i.e. up to `1 + alpha` times `lr` on a
/// board with no empty cell. 0 would make the variant a plain `base` run, so it is refused.
fn parseTailAlpha(args: []const []const u8) !f64 {
    if (args.len <= 13) return 1;
    if (std.mem.eql(u8, args[13], "-")) return 1;
    const alpha = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidTailAlpha;
    if (!(alpha > 0)) return error.InvalidTailAlpha;
    return alpha;
}

/// `shape_c` for variant `shape`, at the same row-spec slot as Adam's step size, `tailw`'s
/// alpha, `clamp`'s target bound and `clip`'s cap. The default and `-` are 1; 0 would make the variant
/// a plain `base` run, so it is refused. Negative coefficients are valid potential shaping.
fn parseShapeC(args: []const []const u8) !f64 {
    if (args.len <= 13) return 1;
    if (std.mem.eql(u8, args[13], "-")) return 1;
    const shape_c = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidShapeC;
    if (!std.math.isFinite(shape_c) or shape_c == 0) return error.InvalidShapeC;
    return shape_c;
}

/// Which ceiling the `clip` variant applies: the L2 norm of one merged `par` batch delta
/// (`norm`, the `sym_batch_clip` style) or every element of one step's `|dw|` (`step`).
const ClipMode = enum { norm, step };

/// `clip`'s default ceiling: the unit L2 norm `sym_batch_clip` already uses for an averaged
/// symmetry gradient, so `clip` without a value bounds a batch step to a single sample's scale.
const default_clip_cap: f64 = nn.sym_batch_clip;

/// `clip`'s ceiling, at the same row-spec slot as Adam's step size, `tailw`'s alpha and
/// `clamp`'s target bound. 0 or `-` would be a plain `base` run, so it is refused.
fn parseStepCap(args: []const []const u8) !f64 {
    if (args.len <= 13) return default_clip_cap;
    if (std.mem.eql(u8, args[13], "-")) return default_clip_cap;
    const cap = std.fmt.parseFloat(f64, args[13]) catch return error.InvalidStepCap;
    if (!(cap > 0)) return error.InvalidStepCap;
    return cap;
}

/// `clip`'s mode at arg 14: `norm` (default) bounds the merged batch delta's L2 norm, `step`
/// bounds every element of a step. A stray token is an error, never a silent fallback to `norm`.
fn parseClipMode(args: []const []const u8) !ClipMode {
    if (args.len <= 14) return .norm;
    if (std.mem.eql(u8, args[14], "-") or std.mem.eql(u8, args[14], "norm")) return .norm;
    if (std.mem.eql(u8, args[14], "step")) return .step;
    return error.InvalidClipMode;
}

/// `par` forks whole games onto threads, so it cannot carry the cross-game priority buffer (shared by
/// pointer), the staged net (no batch path, one net is ~1 MB), or the teacher cells (their search
/// is the whole cost of the run; batching would only multiply it by the thread count).
/// The aligned variants t2/p2/tp2 use the plain per-move path, so they batch like base; the
/// value cache is threadlocal and cleared per move, so the games do not share stale leaves.
fn parSupported(opts: nn.Options, is_mstd: bool) bool {
    // `distill` stays out: it is read-only and race-free, but a 20,000-game `dist` net trained under `par`
    // is 30,000 points behind the same serial run at every batch_scale tried, so the batched path
    // is refused rather than silently offered.
    // `-Dfeat` builds stay out too: a feature net trained under `par` lands far below the same
    // serial run (#129 re-measured it with one protocol: feat 6, 20k games, sqrt rule = 35,311.7 under
    // `par` vs 63,663.9 serial, and feat 0 on the same rows is 38,831.6 par / 65,941.3 serial), so the
    // batched path would silently produce a broken net. The features themselves showed nothing at 20k
    // (feat 0 65,941.3 / feat 1 66,462.5 / feat 6 63,663.9 serial, 60 games each), so the whole axis is
    // closed for now and the serial path (5.2x slower) is not worth a 300k run.
    return opts.priority == null and opts.temporal_coherence == null and opts.per_move_adam == null and !is_mstd and opts.teacher == null and opts.distill == null and
        nn.feature_count == 0 and
        (opts.target == .td1 or opts.target == .search2) and
        (opts.selfplay == .greedy1 or opts.selfplay == .deep2);
}

/// Foreign rerank score of the eval row: the snake heuristic of `solver.evaluate` (the
/// `baseline` weights), divided by `nn.reward_scale` so it is on the NN value scale.
fn snakeScore(board: core.Board) f64 {
    return solver.evaluate(board) / nn.reward_scale;
}

/// Loads the teacher file (`tch` output) for `dist`. A missing, foreign or empty file is a
/// command-line error (usage + exit 1), never a silent fallback to plain self-play.
fn loadTeachers(buffer: *nn.Teachers, io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
    buffer.load(io, gpa, path) catch |err| {
        std.debug.print("error: cannot read teacher file {s}: {s}\n{s}", .{ path, @errorName(err), usage });
        std.process.exit(1);
    };
    if (buffer.len == 0) {
        std.debug.print("error: teacher file {s} holds no samples\n{s}", .{ path, usage });
        std.process.exit(1);
    }
    std.debug.print("teacher file {s}: {d} samples\n", .{ path, buffer.len });
}

/// Starting net for `main`: `weights_path` when resuming (or eval-only), otherwise a random init
/// from `train_seed`. Returns whether the file was loaded.
fn startNet(net: *nn.Net, io: std.Io, gpa: std.mem.Allocator, train_games: u32, from_file: bool, train_seed: u64, weights_path: []const u8) !bool {
    if (widen_from) |widen_path| {
        net.* = try nn.loadWidened(io, gpa, widen_path, widen_h1, widen_h2);
        return true;
    }
    if (train_games == 0 or from_file) {
        try nn.load(net, io, gpa, weights_path);
        return true;
    }
    var init_rng = std.Random.DefaultPrng.init(train_seed);
    net.* = nn.Net.init(init_rng.random());
    return false;
}

/// Narrow file to expand into this net's width (#498), and the width it was written at.
var widen_from: ?[]const u8 = null;
var widen_h1: u32 = nn.widen_h1_default;
var widen_h2: u32 = nn.widen_h2_default;

/// Starting terminal-head file: eval loads `weights_path`; training clones the plain source Net into
/// the frozen base and cloned terminal output head, then writes only a distinct TailHead file.
fn startTailHead(tail: *nn.TailHead, base: *nn.Net, io: std.Io, gpa: std.mem.Allocator, train_games: u32, weights_path: []const u8, base_path: []const u8) !bool {
    if (train_games == 0) {
        try tail.loadFile(io, gpa, weights_path);
        return true;
    }
    try nn.load(base, io, gpa, base_path);
    tail.initFrom(base);
    return false;
}

/// Starting staged value for `mstd`: `weights_path` when resuming (train_games 0) or otherwise 7 random
/// inits from `train_seed`. Returns whether the file was loaded.
fn startStaged(staged: *nn.Staged, io: std.Io, gpa: std.mem.Allocator, train_games: u32, train_seed: u64, weights_path: []const u8) !bool {
    if (train_games == 0) {
        try staged.loadFile(io, gpa, weights_path);
        return true;
    }
    var init_rng = std.Random.DefaultPrng.init(train_seed);
    nn.Staged.initInto(staged, init_rng.random());
    return false;
}

/// The search one eval row runs. Every row but the handcrafted expectimax baseline is an NN
/// search; `pairrow` refuses the expectimax row.
const NnEvalRow = struct {
    mode: nn.Mode,
    opts: nn.Options = .{},
    /// The eval-only `leaf` variant reads `omit_leaf_reward` from the run options. Only
    /// the rows whose leaves it changes set this; the row's other options stay in `opts`.
    leaf_override: bool = false,
};

const EvalRowSpec = union(enum) {
    nn: NnEvalRow,
    /// Handcrafted expectimax baseline; the payload is its depth.
    expectimax: u8,
};

/// One eval row: the name that is printed and the search that produces its numbers. The array index
/// is the row number used by `rows` and `pairrow`, so this is the only place a row is defined.
const EvalRow = struct {
    name: []const u8,
    spec: EvalRowSpec,
};

// Every row the binary knows about. `rows` selects the rows a measurement run needs (e.g. 0 and 2)
// instead of paying for the 3-ply rows twice over.
const all_rows = [_]EvalRow{
    .{ .name = "nn 1-ply", .spec = .{ .nn = .{ .mode = .greedy } } },
    .{ .name = "nn + 1 spawn lookahead", .spec = .{ .nn = .{ .mode = .chance } } },
    .{ .name = "nn 2-ply (deep)", .spec = .{ .nn = .{ .mode = .deep, .leaf_override = true } } },
    .{ .name = "expectimax depth 2", .spec = .{ .expectimax = 2 } },
    .{ .name = "nn 3-ply (deep3, #108)", .spec = .{ .nn = .{ .mode = .deep3, .opts = .{ .node_tt = false }, .leaf_override = true } } },
    .{ .name = "nn phase h1 (#157)", .spec = .{ .nn = .{ .mode = .phase_h1 } } },
    .{ .name = "nn phase h2 (#157)", .spec = .{ .nn = .{ .mode = .phase_h2 } } },
    .{ .name = "nn phase h3 (#157)", .spec = .{ .nn = .{ .mode = .phase_h3 } } },
    .{ .name = "nn phase h4 (#171)", .spec = .{ .nn = .{ .mode = .phase_h4 } } },
    // : the same 2-ply tree as `nn 2-ply (deep)`, minus each chance node's lowest-probability
    // spawn branches up to 5% of its mass.
    .{ .name = "nn 2-ply + mass cutoff (#182)", .spec = .{ .nn = .{ .mode = .deep_mass } } },
    // : the .deep row with every search leaf averaged over the 8 dihedral transforms.
    .{ .name = "nn 2-ply + sym leaf (#178)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .sym_leaf = true } } } },
    // : iterative deepening from the .deep row, stopping at a leaf-evaluation budget instead of
    // a fixed ply, so a position it can afford searches deeper than 2 and still costs the same.
    .{ .name = "nn iterative deepening (#183)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .id_budget = 200_000 } } } },
    // : the .deep row, reranked between the top two moves by the snake heuristic when the
    // net's own gap is within 0.05 (NN values are score deltas / reward_scale, so 50 points of
    // one-move score); the snake score enters at half its `reward_scale` units.
    .{ .name = "nn 2-ply + rerank (#189)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .rerank = .{ .margin = 0.05, .weight = 0.5, .score = &snakeScore } } } } },
    // : the .deep row with every chance node scored 30% by its CVaR below the lower 25%
    // quantile, so a move that is usually good but sometimes losing ranks below a stable one.
    .{ .name = "nn 2-ply + downside risk (#187)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .risk_weight = 0.3 } } } },
    // : the budget, but a root move that already beats its runner-up by more than 0.05
    // ends the deepening after the first iteration, so only near-tie positions pay for a deeper tree.
    .{ .name = "nn deepening on near ties (#188)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .id_budget = 200_000, .id_margin = 0.05 } } } },
    // : the .deep3 row with completed interior nodes reused inside one search. made this
    // the default for 3-ply, so the row passes no options and measures the shipped path; row 4 is
    // the explicit-off baseline the two are compared on.
    .{ .name = "nn 3-ply + node TT default (#266)", .spec = .{ .nn = .{ .mode = .deep3 } } },
    // : the same table at a 1e-3 spawn cut: the time the table saved, spent on a wider tree.
    .{ .name = "nn 3-ply 1e-3 + node TT (#263)", .spec = .{ .nn = .{ .mode = .deep3, .opts = .{ .cutoff = 1e-3 } } } },
    // : `deep4`, one more own move and spawn layer than row 15 at the same 1e-2 cut, with the
    // node table on. A/B against row 15 answers whether the saved time buys a deeper tree.
    .{ .name = "nn 4-ply + node TT (#267)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .node_tt = true } } } },
    // : row 15 with a higher spawn cut, so the 4 branches at empty cells >= 6 (0.02) or >= 3
    // (0.05) are dropped. A/B against row 15 measures whether the saved leaves buy a better score.
    .{ .name = "nn 3-ply cutoff 0.02 + node TT (#281)", .spec = .{ .nn = .{ .mode = .deep3, .opts = .{ .cutoff = 0.02, .node_tt = true } } } },
    .{ .name = "nn 3-ply cutoff 0.05 + node TT (#281)", .spec = .{ .nn = .{ .mode = .deep3, .opts = .{ .cutoff = 0.05, .node_tt = true } } } },
    // : the `deep3` tree, but a spawn branch under the fixed cut is evaluated on its real
    // child board one own-move/reward layer shallower instead of being dropped and renormalized.
    .{ .name = "nn 3-ply cut branches recovered 1 ply shallow (#261)", .spec = .{ .nn = .{ .mode = .deep3_recover } } },
    // : `deep4`'s extra ply, paid for by keeping only a finite weighted sample of each chance
    // node's spawns (0.9/0.1 kept, deterministic seed). A/B against row 15 answers whether the deeper
    // tree beats the full-width 3-ply at a comparable leaf budget.
    .{ .name = "nn 4-ply spawn sample 2 + node TT (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 2 } } } },
    .{ .name = "nn 4-ply spawn sample 3 + node TT (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 3 } } } },
    .{ .name = "nn 4-ply spawn sample 4 + node TT (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 4 } } } },
    .{ .name = "nn 4-ply spawn sample 6 + node TT (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 6 } } } },
    .{ .name = "nn 4-ply spawn sample 2, full last spawn layer (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 2, .sample_min_depth = 2 } } } },
    .{ .name = "nn 4-ply spawn sample 3, full last spawn layer (#320)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .sample = 3, .sample_min_depth = 2 } } } },
    // Uniform cells with both tiles, no probability cut, so 2:4 mass stays 0.9:0.1.
    .{ .name = "nn 4-ply stratified 1 cell (#353)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .stratified_cells = 1 } } } },
    .{ .name = "nn 4-ply stratified 2 cells (#353)", .spec = .{ .nn = .{ .mode = .deep4, .opts = .{ .stratified_cells = 2 } } } },
    .{ .name = "nn phase h5, 5-ply at 2 empties (#137)", .spec = .{ .nn = .{ .mode = .phase_h5 } } },
    .{ .name = "nn phase h4 full width at 2 empties (#137)", .spec = .{ .nn = .{ .mode = .phase_h4f } } },
    .{ .name = "nn phase h4 endgame cut 3e-3 (#137)", .spec = .{ .nn = .{ .mode = .phase_h4c3 } } },
    .{ .name = "nn phase h4 endgame cut 3e-2 (#137)", .spec = .{ .nn = .{ .mode = .phase_h4c30 } } },
    .{ .name = "nn phase h4 + corner weight 1 (#379)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .corner_weight = 1 } } } },
    .{ .name = "nn phase h4 + corner weight 3 (#379)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .corner_weight = 3 } } } },
    .{ .name = "nn 2-ply + corner weight 0.03 (#379)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .corner_weight = 0.03 } } } },
    .{ .name = "nn 2-ply + corner weight 0.1 (#379)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .corner_weight = 0.1 } } } },
    .{ .name = "nn 2-ply + corner weight 0.3 (#379)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .corner_weight = 0.3 } } } },
    .{ .name = "nn phase h4 + corner weight 0.03 (#379)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .corner_weight = 0.03 } } } },
    .{ .name = "nn phase h4 + corner weight 0.1 (#379)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .corner_weight = 0.1 } } } },
    .{ .name = "nn phase h4 + corner weight 0.3 (#379)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .corner_weight = 0.3 } } } },
    .{ .name = "nn phase h4 wide, 4-ply from 3 empties (#142)", .spec = .{ .nn = .{ .mode = .phase_h4w } } },
    .{ .name = "nn phase h5 narrow, 5-ply at 1 empty (#144)", .spec = .{ .nn = .{ .mode = .phase_h5n } } },
    .{ .name = "nn phase h5 zero, 5-ply only on a full board (#144)", .spec = .{ .nn = .{ .mode = .phase_h5z } } },
    .{ .name = "nn phase h4 + ladder 0.02 (#152)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .tail_weight = 0.02 } } } },
    .{ .name = "nn phase h4 + ladder 0.05 (#152)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .tail_weight = 0.05 } } } },
    // The hinge probe (#152) found root decisions in a saturated board that the 4-ply value cannot
    // separate but that are worth +50k: rerank the top two moves by the snake heuristic there.
    .{ .name = "nn phase h4 + snake rerank 0.2 (#152)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .rerank = .{ .margin = 0.05, .weight = 0.2, .score = &snakeScore } } } } },
    .{ .name = "nn phase h4 + snake rerank 0.5 (#152)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .rerank = .{ .margin = 0.05, .weight = 0.5, .score = &snakeScore } } } } },
    // #154: the tail penalties above were priced in value units, where 1.0 is 1,000 points, so 0.02
    // was ~20 points against a tail worth 30,000. Price one ladder pair at 10,000 points instead:
    // the hinge survey (8 spawn streams per direction) put a broken ladder 34,000 points behind.
    .{ .name = "nn phase h4 + ladder 1 (#154)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .tail_weight = 1 } } } },
    .{ .name = "nn phase h4 + ladder 3 (#154)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .tail_weight = 3 } } } },
    // #381 plan A: the trigger that buys h4's ply is "2 or fewer empty cells", but the hinge probe
    // found the same near-ties at 3-4 empties while a ladder was on the board, so pay the ply there
    // too — and only there, since on a roomy board a ladder still has room to recover.
    .{ .name = "nn phase h4 big, 4-ply at 3-4 empties with a ladder (#381)", .spec = .{ .nn = .{ .mode = .phase_h4b } } },
    // #383: the tail's value differences sit inside the spawn noise, so when the best two moves are
    // within `pad_margin` (net units: 1 = 1000 points) only those two are scored one ply deeper.
    .{ .name = "nn phase h4 + pad 0.5 (#383)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .pad_margin = 0.5 } } } },
    .{ .name = "nn phase h4 + pad 1 (#383)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .pad_margin = 1 } } } },
    .{ .name = "nn phase h4 + pad 3 (#383)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .pad_margin = 3 } } } },
    // #359: V(s) = V(s^T), and the transpose is the only dihedral transform that keeps the largest
    // tile in its corner, so the two values belong to the same policy. One extra forward pass per
    // leaf; the 8-way average (#178) is the row above for comparison.
    .{ .name = "nn 2-ply + transpose leaf (#359)", .spec = .{ .nn = .{ .mode = .deep, .opts = .{ .transpose_leaf = true }, .leaf_override = true } } },
    .{ .name = "nn 3-ply + transpose leaf (#359)", .spec = .{ .nn = .{ .mode = .deep3, .opts = .{ .node_tt = false, .transpose_leaf = true }, .leaf_override = true } } },
    // : `deep3` with the 5% mass cut at every chance node, on top of the 1e-2 spawn cut (#373).
    .{ .name = "nn 3-ply + mass cutoff 0.05 (#373)", .spec = .{ .nn = .{ .mode = .deep3_mass } } },
    .{ .name = "nn phase h4 + post-8192 snake rerank 0.2 (#391)", .spec = .{ .nn = .{ .mode = .phase_h4, .opts = .{ .rerank = .{ .margin = 0.05, .weight = 0.2, .min_max_tile = 8192, .score = &snakeScore } } } } },
    // #433: `phase_h4` with the 5% cumulative-mass chance cut on both rows. The 3-ply row is where
    // `deep3_mass` (#373) took 30% of the leaves off `deep3` for no measurable strength; the 4-ply
    // endgame row is the one that costs 20x a 2-ply move (#433), so the cut is tried on it too.
    .{ .name = "nn phase h4 + mass cutoff 0.05 (#433)", .spec = .{ .nn = .{ .mode = .phase_h4_mass } } },
    // #501: cheap endgame depth. 2-ply everywhere (the shipped cost class), then 3-ply or 4-ply
    // once 2 or fewer empty cells are left, where the tree is narrowest.
    .{ .name = "nn 2-ply + end 3-ply (#501)", .spec = .{ .nn = .{ .mode = .phase_e3 } } },
    .{ .name = "nn 2-ply + end 4-ply (#501)", .spec = .{ .nn = .{ .mode = .phase_e4 } } },
    .{ .name = "nn 2-ply + end 3-ply wide (#501)", .spec = .{ .nn = .{ .mode = .phase_e3w } } },
    .{ .name = "nn 2-ply + end 4-ply narrow (#501)", .spec = .{ .nn = .{ .mode = .phase_e4n } } },
    .{ .name = "nn 2-ply + end 3/4-ply stair (#501)", .spec = .{ .nn = .{ .mode = .phase_e34 } } },
    // #501 threshold sweep: the 4-ply band widened one step (≤3 empties), and the endgame cut
    // dropped (full width at ≤2 empties).
    .{ .name = "nn 2-ply + end 4-ply wide (#501)", .spec = .{ .nn = .{ .mode = .phase_e4w } } },
    .{ .name = "nn 2-ply + end 4-ply full width (#501)", .spec = .{ .nn = .{ .mode = .phase_e4f } } },
    // #501 cut sweep on the endgame 4-ply rows: full width lost 8.1k vs the 1e-2 cut, so both sides
    // of the 1e-2 point are tested (looser 3e-2 and tighter 3e-3).
    .{ .name = "nn 2-ply + end 4-ply cut 3e-2 (#501)", .spec = .{ .nn = .{ .mode = .phase_e4c30 } } },
    .{ .name = "nn 2-ply + end 4-ply cut 3e-3 (#501)", .spec = .{ .nn = .{ .mode = .phase_e4c3 } } },
    // #501 endgame depth: the endgame depth plateau is at <=2 empties (e34/e4w ties), so the next
    // rung is a fifth ply at the narrowest end - only at <=1 empty (e5n) or across the whole band (e5).
    .{ .name = "nn 2-ply + end 4-ply, 5-ply at 1 empty (#501)", .spec = .{ .nn = .{ .mode = .phase_e5n } } },
    .{ .name = "nn 2-ply + end 5-ply (#501)", .spec = .{ .nn = .{ .mode = .phase_e5 } } },
    // Midgame 3-ply without the 1e-2 cut bias on top of the phase_e4 endgame: `phase_h4` has the
    // same shape with the cut and lost to `phase_e4`, so this isolates the cutoff's bias.
    .{ .name = "nn 3-ply full width + end 4-ply (#new)", .spec = .{ .nn = .{ .mode = .phase_e4_3f } } },
    .{ .name = "nn 3-ply cut 3e-3 + end 4-ply (#new)", .spec = .{ .nn = .{ .mode = .phase_e4_3t } } },
    .{ .name = "nn 2-ply + top-2 end 4-ply at <=1 (#search-perf)", .spec = .{ .nn = .{ .mode = .top2_e1 } } },
    .{ .name = "nn 2-ply + top-2 3-ply mid + 4-ply end (#search-perf)", .spec = .{ .nn = .{ .mode = .top2_mid3 } } },
    .{ .name = "nn 2-ply + end 4-ply recover cut 3e-2 (#search-perf)", .spec = .{ .nn = .{ .mode = .e4_rec } } },
    .{ .name = "nn top-2 3-ply mid + recover 4-ply end (#search-perf)", .spec = .{ .nn = .{ .mode = .m3rec } } },
    .{ .name = "nn 2-ply + end 4-ply recover cut 3e-2 on both bands (#search-perf)", .spec = .{ .nn = .{ .mode = .e4_rec_all } } },
    .{ .name = "nn recover all with true path-probability propagation (#search-perf)", .spec = .{ .nn = .{ .mode = .e4_rec_all_norm } } },
    .{ .name = "nn recover all normalized, 4-ply from 3 empties (#pool-screen)", .spec = .{ .nn = .{ .mode = .e4_rec_all_norm3 } } },
};

const Eval = struct {
    name: []const u8,
    /// The search this row runs, copied from `all_rows` so eval and `pairrow` cannot drift.
    spec: EvalRowSpec,
    range_scores: []f64 = &.{},
    avg_moves: f64 = 0,
    best_tile: core.Tile = 0,
    total_score: u64 = 0,
    leaves: u64 = 0,
    /// interior-node probes and hits over the whole run (0 when the row has no node table).
    node_probes: u64 = 0,
    node_hits: u64 = 0,
    elapsed_ns: i96 = 0,
    /// Games whose final `max_tile` is at or above the tile (counts, not rates); the avg score is a
    /// central measure, so how often a run actually gets there has to be counted separately.
    reach_4096: u32 = 0,
    reach_8192: u32 = 0,
    reach_16384: u32 = 0,
    /// Games that ended below 2048, i.e. died early.
    dead_below_2048: u32 = 0,
};

fn printDiag(diag: *const nn.Diag) void {
    const empty_names = [_][]const u8{ "0..3", "4..7", "8+" };
    const dist_names = [_][]const u8{ "last 10", "11..30", "earlier" };
    std.debug.print("diag: |TD error| and value drop V(s')-V(s) (mean per step)\n", .{});
    std.debug.print("{s:<10} {s:<9} {s:>10} {s:>12} {s:>12} {s:>12}\n", .{ "empty", "moves", "steps", "mean |err|", "mean drop", "share err" });
    var total_err: f64 = 0;
    for (diag.stats) |row| for (row) |s| {
        total_err += s.abs_err;
    };
    for (diag.stats, 0..) |row, e| for (row, 0..) |s, d| {
        const n: f64 = @floatFromInt(@max(s.count, 1));
        std.debug.print("{s:<10} {s:<9} {d:>10} {d:>12.4} {d:>12.4} {d:>11.1}%\n", .{
            empty_names[e],
            dist_names[d],
            s.count,
            s.abs_err / n,
            s.drop / n,
            100 * s.abs_err / @max(total_err, 1e-300),
        });
    };
    printTileDiag(diag);
}

/// Max-tile half of the diagnostic: how many of the trained afterstates ever reach the deep tail.
fn printTileDiag(diag: *const nn.Diag) void {
    const tile_names = [_][]const u8{ "<=256", "512", "1024", "2048", "4096", "8192+" };
    var total: u64 = 0;
    for (diag.tiles) |s| total += s.count;
    std.debug.print("diag: steps by max tile of the trained afterstate\n", .{});
    std.debug.print("{s:<10} {s:>10} {s:>12} {s:>12}\n", .{ "max tile", "steps", "share steps", "mean |err|" });
    for (diag.tiles, 0..) |s, t| {
        const n: f64 = @floatFromInt(@max(s.count, 1));
        std.debug.print("{s:<10} {d:>10} {d:>11.1}% {d:>12.4}\n", .{
            tile_names[t],
            s.count,
            100 * @as(f64, @floatFromInt(s.count)) / @max(@as(f64, @floatFromInt(total)), 1e-300),
            s.abs_err / n,
        });
    }
}

/// Loads the deep-position file for the variants that train from it. A missing, foreign or empty
/// dump is a command-line error (usage + exit 1), never a silent no-op.
fn loadDump(dump: *nn.Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
    dump.load(io, gpa, path) catch |err| {
        std.debug.print("error: cannot read dump {s}: {s}\n{s}", .{ path, @errorName(err), usage });
        std.process.exit(1);
    };
    if (dump.len == 0) {
        std.debug.print("error: dump {s} holds no deep afterstates\n{s}", .{ path, usage });
        std.process.exit(1);
    }
    std.debug.print("dump {s}: {d} deep afterstates\n", .{ path, dump.len });
}

/// The record a recorded pool carries about the run that wrote it, so an eval can refuse a pool from
/// another generation. `train_games` is the count the run finished with: the pool is written after it.
fn stampPool(dump: *nn.Dump, net: *const nn.Net, train_seed: u64, variant_label: []const u8, train_games: u32) void {
    dump.recorder = .{ .weights_hash = nn.weightsHash(net), .train_seed = train_seed, .variant = variant_label, .games = train_games };
}

/// Mid-depth checkpoint pool for the shallow-start share. Same file format as `loadDump`, but the
/// class is a range inside the file, not the whole buffer: a pool with no shallow entry is an error
/// because the start share would silently fall back to openings.
fn loadShallowDump(dump: *nn.Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
    dump.loadShallow(io, gpa, path) catch |err| {
        std.debug.print("error: cannot read shallow dump {s}: {s}\n{s}", .{ path, @errorName(err), usage });
        std.process.exit(1);
    };
    if (dump.shallow_count == 0) {
        std.debug.print("error: shallow dump {s} holds no mid-depth checkpoints\n{s}", .{ path, usage });
        std.process.exit(1);
    }
    std.debug.print("shallow dump {s}: {d} checkpoints\n", .{ path, dump.shallow_count });
}

/// `GAME2048_PRIORITY_REPLAY` (#438): `1` draws by |TD error|, `midgame` from the 4..7 empty-cell
/// bucket, `midmix` from both, `0` keeps the shipped mix. `null` is a name it does not know.
fn parsePriorityReplay(text: []const u8) ?PriorityReplay {
    if (std.mem.eql(u8, text, "0")) return .none;
    if (std.mem.eql(u8, text, "1")) return .plain;
    if (std.mem.eql(u8, text, "midgame")) return .midgame;
    if (std.mem.eql(u8, text, "midmix")) return .midmix;
    return null;
}

/// (#438) Point the start-mix trainer at the run's priority buffer. `none` leaves `opts` exactly as
/// the variant's builder made it, so the default run trains no replay.
fn applyPriorityReplay(opts: *nn.Options, mode: PriorityReplay, buffer: *nn.Priority) void {
    switch (mode) {
        .none => {},
        .plain => opts.priority = buffer,
        .midgame => {
            opts.priority = buffer;
            opts.midgame = true;
        },
        .midmix => {
            opts.priority = buffer;
            opts.midmix = true;
        },
    }
}

/// (#439) Point the trainer at the run's temporal-coherence statistics. Off leaves `opts` exactly as
/// the variant's builder made it, so the default run takes the plain step.
fn applyTemporalCoherence(opts: *nn.Options, on: bool, state: *nn.TemporalCoherence) void {
    if (on) opts.temporal_coherence = state;
}

/// `GAME2048_TARGET_NET=<path>` (#437): the bootstrap net, loaded once and never refreshed. Unlike
/// `GAME2048_TARGET_EVERY`, which refreshes a copy every N batches, this one keeps the target
/// stationary for the whole run. The caller owns the returned net.
fn loadFrozenTarget(io: std.Io, gpa: std.mem.Allocator, path: []const u8) !*nn.Net {
    const frozen = try gpa.create(nn.Net);
    errdefer gpa.destroy(frozen);
    try nn.load(frozen, io, gpa, path);
    return frozen;
}

/// (#430) Point the trainer at the run's per-move Adam state. Off leaves `opts` exactly as the
/// variant's builder made it, so the default run takes the plain SGD step.
fn applyPerMoveAdam(opts: *nn.Options, on: bool, state: *nn.PerMoveAdam) void {
    if (on) opts.per_move_adam = state;
}

fn parseShallowPercent(text: ?[]const u8) u8 {
    const value = text orelse return 0;
    return std.fmt.parseInt(u8, value, 10) catch 0;
}

fn parsePairLeafMode(arg: ?[]const u8) ?nn.Mode {
    const mode = arg orelse return .deep;
    if (std.mem.eql(u8, mode, "deep")) return .deep;
    if (std.mem.eql(u8, mode, "deep3")) return .deep3;
    return null;
}

/// `pairq` search mode: any `nn.Mode` name, default `deep`.
fn parsePairQMode(arg: ?[]const u8) ?nn.Mode {
    const text = arg orelse return .deep;
    return std.meta.stringToEnum(nn.Mode, text);
}

/// `pairrow` row index: a 0-based index into `all_rows`, so `15` is the shipped 3-ply row.
fn parsePairRow(arg: ?[]const u8) ?usize {
    const text = arg orelse return null;
    return std.fmt.parseInt(usize, std.mem.trim(u8, text, " "), 10) catch null;
}

/// Frozen bootstrap net for `tnet`: a copy of the live net, refreshed only between merged
/// `par` batches. Every game inside a batch therefore prices its next afterstate from the same
/// snapshot; the target cannot chase the weights it is training, and no batch sees a mid-batch copy.
const TargetSync = struct {
    every: usize,
    batches: usize = 0,
    net: nn.Net,

    fn init(net: *const nn.Net, every: usize) TargetSync {
        return .{ .every = every, .net = net.* };
    }

    /// One merged batch finished; refresh the snapshot when the interval elapsed.
    fn afterBatch(self: *TargetSync, net: *const nn.Net) void {
        self.batches += 1;
        if (self.batches % self.every == 0) self.net = net.*;
    }
};

/// `tnet` sync interval: merged `par` batches between target snapshots, at the row-spec slot.
/// 0 would freeze the initial random net forever, so it is refused instead of silently meaning off.
const default_target_every: usize = 100;

/// TD(lambda) of the `rlam` replay sweep when index 13 is omitted or `-`.
const default_sweep_lambda: f64 = 0.7;

fn parseTargetEvery(args: []const []const u8) !usize {
    if (args.len <= 13) return default_target_every;
    if (std.mem.eql(u8, args[13], "-")) return default_target_every;
    const every = std.fmt.parseInt(usize, args[13], 10) catch return error.InvalidTargetEvery;
    if (every == 0) return error.InvalidTargetEvery;
    return every;
}

/// Arg 5 is the seed-range count, `diag` or `-`. A variant name landing here means the caller
/// dropped the slot (`... 0 pairw ...`, #367); the bare integer parse surfaced that only as
/// `error.InvalidCharacter`, so `main` names the slot and prints the usage instead.
/// `null` = the argument is not a seed-range value.
fn parseSeedRanges(arg: ?[]const u8) ?u32 {
    const a = arg orelse return default_seed_ranges;
    if (std.mem.eql(u8, a, "diag") or std.mem.eql(u8, a, "-")) return 1;
    return std.fmt.parseInt(u32, a, 10) catch null;
}

/// The board game `i` of an eval row starts from: the rung pool board when the row plays from the
/// pool, else the two-tile opening its own seed produces. `scripts/stage-stats.py` pairs two traces on
/// this board, so it has to be the board the game really played from, not a pool board a row ignored.
fn startBoard(spec: EvalRowSpec, starts: ?[]const core.Board, eval_seed: u64, i: usize) core.Board {
    if (starts) |pool| {
        if (spec == .nn) return pool[i];
    }
    var prng = std.Random.DefaultPrng.init(eval_seed + i);
    return core.GameState.gameStart(prng.random()).board;
}

/// FNV-1a over the 16 tiles, low byte first, so the value does not depend on the host byte order.
fn boardHash(board: core.Board) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (board) |row| for (row) |tile| {
        var value = tile;
        for (0..@sizeOf(core.Tile)) |_| {
            hash ^= value & 0xff;
            hash *%= 0x100000001b3;
            value >>= 8;
        }
    };
    return hash;
}

/// One `GAME2048_EVAL_TRACE=1` line. `h` and `sb` keep their place after the original four fields, and the
/// `r<target>=` reach fields come last (#410): they were added after a reader existed, so anything that
/// still reads the older line by position keeps working. `stop=` closes the line (#418): 1 says the game ended
/// at the move that reached the target, so `score=` and `moves=` are values at that move, not at the
/// end of a game. `sb` is the max tile of the start board, which
/// `stage-stats.py` needs to tell a reach from a board that already had the tile.
fn traceLine(buf: []u8, i: usize, result: nn.PlayResult, hash: u64, start_max: core.Tile) []const u8 {
    return std.fmt.bufPrint(buf, "trace i={d} best={d} score={d} moves={d} h={d} sb={d} r2048={d} r4096={d} r8192={d} r16384={d} stop={d} banked={d} total={d}", .{ i, result.max_tile, result.score, result.moves, hash, start_max, result.reach_moves[0], result.reach_moves[1], result.reach_moves[2], result.reach_moves[3], @intFromBool(result.stopped_early), result.banked, result.banked + result.score }) catch unreachable;
}

/// Every env knob's parsed value. The knobs are read in stages, at the points of the run that use
/// them, so an invalid value stops the run where the run would have read it: a stage the run never
/// reaches (an eval knob on a train-only run) is never read.
/// `GAME2048_PRIORITY_REPLAY` (#438): which sampler draws the start-mix trainer's extra updates from
/// the |TD error| buffer. `none` is the shipped mix, which has no buffer.
const PriorityReplay = enum { none, plain, midgame, midmix };

const Env = struct {
    /// `GAME2048_LR_END`: where the linear decay lands.
    lr_end: f64 = 0.1,
    /// `GAME2048_EXPSPAWN`: the expected-spawn target on the start-mix recipe.
    expected_spawn: bool = false,
    /// `GAME2048_ALLOW_SHIPPED_WRITE`: replace the shipped net on purpose.
    allow_shipped_write: bool = false,
    /// `GAME2048_SHALLOW_DUMP`: the mid-depth pool, and the file it came from.
    shallow: ?*nn.Dump = null,
    shallow_path: ?[]const u8 = null,
    /// `GAME2048_PER_MOVE_ADAM` (#430) and its step size `GAME2048_PER_MOVE_ADAM_LR`.
    per_move_adam: bool = false,
    per_move_adam_lr: f64 = 0.01,
    /// `GAME2048_PRIORITY_REPLAY` (#438): the |TD error| buffer the start-mix trainer replays from.
    priority_replay: PriorityReplay = .none,

    /// `GAME2048_TEMPORAL_COHERENCE` (#439): scale each weight's per-move step by its own |E| / A.
    temporal_coherence: bool = false,
    /// `GAME2048_CKPT_EVERY`: games between `<weights>.<games>` snapshots.
    ckpt_every: usize = 5000,
    /// `GAME2048_ADAM_LR`: the Adam state `opts` points at.
    adam: ?*nn.Adam = null,
    /// `GAME2048_TARGET_EVERY`: a frozen bootstrap copy, refreshed between merged batches.
    search_sync: bool = false,
    /// `GAME2048_EVAL_RUNG`: the pool boards every eval game starts from.
    rung_starts: ?[]const core.Board = null,
    /// (#409) The score each rung start already banked, so the trace can print `total=`.
    rung_banked: ?[]const u32 = null,
    /// `GAME2048_PAIR_THREADS`: workers for the `pairw` / `pairrow` pairs (0 = `GAME2048_THREADS`).
    pair_threads: usize = 0,
    /// `GAME2048_PAIR_LEGACY`: draw the pair seeds from the pre-#423 single stream, on one thread.
    pair_legacy: bool = false,
    /// `GAME2048_STOP_AT_TILE` (#418): end an eval game at the move that first leaves this tile on
    /// the board. 0 = play every game to game over. Only the eval rows read it, so training and the
    /// paired runs still play full games.
    stop_at_tile: core.Tile = 0,
    /// `GAME2048_POOL_RESERVOIR`: sample the capped start pools instead of keeping the first boards.
    pool_reservoir: bool = false,
    /// `GAME2048_POOL_SALT`: the reservoir hash salt (`null` = the run's training seed).
    pool_salt: ?u64 = null,
    /// `GAME2048_MAP_MODE` (#424): `static` (the fixed contiguous split) or `dynamic` (one index at
    /// a time from an atomic counter). Only a measurement sets this; `.static` stays the default.
    map_mode: parallel.Mode = .static,
};

/// A knob (or the file it names) refused: its message is already printed, so `main` stops the run
/// quietly on it instead of failing it. Every other error still fails the run.
const EnvStop = error{EnvStop};

fn envRefuse(comptime msg: []const u8, args: anytype) EnvStop {
    std.debug.print(msg, args);
    return error.EnvStop;
}

/// One knob's typed parse. `what` is the phrase its message names the value by, and `tail` is the
/// text a knob appends after the message (the usage, or `""` for the knobs that print none).
/// `GAME2048_MAP_MODE` (#424): which split `parallel.map` uses. `null` is "neither name".
fn parseMapMode(text: []const u8) ?parallel.Mode {
    return std.meta.stringToEnum(parallel.Mode, text);
}

fn envInt(comptime T: type, comptime name: []const u8, comptime what: []const u8, text: []const u8, tail: []const u8) EnvStop!T {
    return std.fmt.parseInt(T, text, 10) catch {
        return envRefuse("{s} must be {s}, got `{s}`\n{s}", .{ name, what, text, tail });
    };
}

fn envFloat(comptime name: []const u8, comptime what: []const u8, text: []const u8, tail: []const u8) EnvStop!f64 {
    return std.fmt.parseFloat(f64, text) catch {
        return envRefuse("{s} must be {s}, got `{s}`\n{s}", .{ name, what, text, tail });
    };
}

/// A parsed knob that has to fall in a range: `ok` is the range check, `msg` the refusal it prints.
fn envRange(comptime msg: []const u8, ok: bool, args: anytype) EnvStop!void {
    if (ok) return;
    return envRefuse(msg, args);
}

/// The knobs read before the command line. A knob that only writes a global applies it here; the
/// values `main` reads later come back in `Env`.
fn readBootEnv(init: std.process.Init, env: *Env) EnvStop!void {
    const map = init.environ_map;
    // `GAME2048_ROOT_THREADS=1` turns the per-move root pool off. Nothing read this before #159, so
    // every game in a suite ran four threads while `.auto/suite.sh` ran eight games at once: the box
    // spent its time in the scheduler and two 240-game suites finished no block in six hours.
    if (map.get("GAME2048_ROOT_THREADS")) |threads| {
        nn.root_pool_enabled = !std.mem.eql(u8, threads, "1");
    }
    // The eval itself maps its games over worker threads, so a suite running several seed blocks at
    // once has to divide the cores: `GAME2048_THREADS=2` with four blocks is the shape that keeps the
    // box at eight busy threads instead of thirty-two (#159).
    if (map.get("GAME2048_THREADS")) |threads| {
        parallel.thread_limit = @max(1, std.fmt.parseInt(usize, threads, 10) catch parallel.max_threads);
    }
    // The pairs of `pairw` / `pairrow` are independent games, so they run on their own workers now
    // (#423). This knob exists to measure that against one thread on the same command line.
    if (map.get("GAME2048_PAIR_THREADS")) |threads| {
        env.pair_threads = @max(1, std.fmt.parseInt(usize, threads, 10) catch parallel.max_threads);
    }
    // The pre-#423 seeds came from one stream drawn in pair order, so pair i depended on how many moves
    // pairs 0..i took. It cannot be reproduced out of order, so it stays available on one thread only.
    if (map.get("GAME2048_PAIR_LEGACY")) |on| {
        env.pair_legacy = !std.mem.eql(u8, on, "0");
    }
    // A cap that keeps the first boards keeps the first few games of a run, which is the weakest part
    // of it (#413): the recorded shallow pool kept 1.7% of its mid-depth boards, all from the opening.
    // Past the cap each board then replaces a slot with probability cap/n, chosen by a hash of the
    // board and the salt, so the pool is a uniform sample and the same recording reproduces it.
    if (map.get("GAME2048_POOL_RESERVOIR")) |on| {
        env.pool_reservoir = !std.mem.eql(u8, on, "0");
    }
    if (map.get("GAME2048_POOL_SALT")) |salt| {
        env.pool_salt = try envInt(u64, "GAME2048_POOL_SALT", "a u64 hash salt", salt, "");
    }
    // #424's measuring port: the split is chosen per process so one command line can time both.
    if (map.get("GAME2048_MAP_MODE")) |mode| {
        env.map_mode = parseMapMode(mode) orelse
            return envRefuse("GAME2048_MAP_MODE must be `static` or `dynamic`, got `{s}`\n", .{mode});
        parallel.mode = env.map_mode;
        if (env.map_mode == .dynamic) std.debug.print("map mode: dynamic hand-out (one index at a time)\n", .{});
    }
    if (map.get("GAME2048_BATCH_SIZE")) |size| {
        nn.train_batch_size_limit = @max(1, std.fmt.parseInt(usize, size, 10) catch 8);
    }
    // Where the linear lr decay lands (#426): 1.0 keeps the start rate, 0.0 anneals to zero. The recipe
    // has always decayed to 10% (`1 - 0.9 * frac`); the final 10% is where the net wanders, so this is
    // the one schedule knob that can be read directly.
    if (map.get("GAME2048_LR_END")) |end| {
        env.lr_end = try envFloat("GAME2048_LR_END", "a number in [0,1]", end, "");
        try envRange("GAME2048_LR_END must be in [0,1], got {d}\n", env.lr_end >= 0 and env.lr_end <= 1, .{env.lr_end});
    }
    // Net2wider start (#498): instead of loading a file of exactly this build's width, expand a narrow
    // file into it so a wider net begins where the shipped one left off. Function preserving, so a
    // 192x48 run with `GAME2048_WIDEN_FROM=ai/solver/nn_weights.bin` starts on the 128x32 value surface.
    if (map.get("GAME2048_WIDEN_FROM")) |widen_path| {
        if (widen_path.len == 0) return envRefuse("GAME2048_WIDEN_FROM must be a weights path\n", .{});
        if (map.get("GAME2048_WIDEN_H1")) |widen_h1_text| {
            widen_h1 = try envInt(u32, "GAME2048_WIDEN_H1", "a width", widen_h1_text, "");
        }
        if (map.get("GAME2048_WIDEN_H2")) |widen_h2_text| {
            widen_h2 = try envInt(u32, "GAME2048_WIDEN_H2", "a width", widen_h2_text, "");
        }
        widen_from = widen_path;
    }
    // Expected-spawn target on the start-mix recipe (#470). The drawn spawn is the largest source of
    // variance in a TD target, and the mix trainer uses the same per-move update, so the average over
    // every spawn outcome is allowed there too.
    if (map.get("GAME2048_EXPSPAWN")) |on| {
        env.expected_spawn = !std.mem.eql(u8, on, "0");
    }
    // Mid-depth start band (#436). Defaults are the measured 512..2048 / 7..8 empties class; the
    // share sweep moved the batch deeper, so the band can be widened without rebuilding the recorder.
    if (map.get("GAME2048_MID_TILE")) |tile| {
        const t = try envInt(core.Tile, "GAME2048_MID_TILE", "a power of two tile", tile, "");
        try envRange("GAME2048_MID_TILE must be in {d}..16384, got {d}\n", t >= nn.shallow_max_tile and t <= 16384, .{ nn.shallow_max_tile, t });
        nn.mid_max_tile = t;
    }
    if (map.get("GAME2048_MID_EMPTIES")) |empties| {
        const e = try envInt(usize, "GAME2048_MID_EMPTIES", "an integer", empties, "");
        try envRange("GAME2048_MID_EMPTIES must be in 3..{d}, got {d}\n", e >= 3 and e <= nn.mid_max_empties, .{ nn.mid_max_empties, e });
        nn.mid_min_empties = e;
    }
    // The self-play policy of the per-move trainer, including the start-mix one (#484): the served
    // policy is the 2-ply search, but every mix arm so far trained on 1-ply greedy moves. `GAME2048_SELFPLAY=p2`
    // sets `Options.selfplay = .deep2`, which only changes which boards a game visits, not the update.
    if (map.get("GAME2048_SELFPLAY")) |sp| {
        if (std.mem.eql(u8, sp, "p2")) {
            nn.selfplay_override = .deep2;
        } else if (std.mem.eql(u8, sp, "greedy") or std.mem.eql(u8, sp, "greedy1")) {
            nn.selfplay_override = null;
        } else {
            return envRefuse("GAME2048_SELFPLAY must be greedy1 or p2, got `{s}`\n", .{sp});
        }
    }
    // Which half of the mid-depth pool a run draws from (#483): `GAME2048_SHALLOW_HALF="1,0"` is the
    // 512..1024 half only, `"0,1"` the 1024..2048 half only, `"1,1"` (default) the recorded mix.
    if (map.get("GAME2048_SHALLOW_HALF")) |half| {
        var parts = std.mem.splitScalar(u8, half, ',');
        const first = try envInt(usize, "GAME2048_SHALLOW_HALF", "`shallow,mid`", parts.next() orelse "", "");
        const second = try envInt(usize, "GAME2048_SHALLOW_HALF", "`shallow,mid`", parts.next() orelse "", "");
        try envRange("GAME2048_SHALLOW_HALF weights are 0..8 and not both zero, got `{s}`\n", first <= 8 and second <= 8 and !(first == 0 and second == 0), .{half});
        nn.shallow_half_weights = .{ first, second };
    }
    // `GAME2048_START_STATS=1` (#414): count the realized training starts into a (band, max tile,
    // empty cells) census and print it after the run, so "70% deep / 30% mid" can be checked against
    // what the pools actually drew. Counting draws nothing from any rng, so seeds are unchanged.
    if (map.get("GAME2048_START_STATS")) |on| {
        nn.start_stats = !std.mem.eql(u8, on, "0");
    }
    if (map.get("GAME2048_ALLOW_SHIPPED_WRITE")) |on| {
        env.allow_shipped_write = !std.mem.eql(u8, on, "0");
    }
}

/// The knobs read once the variant's options are built: two write a global, two write `opts`, and the
/// shallow pool is loaded here because `nn.Dump` is ~1 MB, too much for the stack.
fn readOptsEnv(init: std.process.Init, env: *Env, opts: *nn.Options) !void {
    const map = init.environ_map;
    // `GAME2048_DUMP_MIN_TILE` (#487): the shallowest max tile a recorded deep start may hold. The pool
    // saturates at the 4096 tier upwards, so lowering this to 2048 widens the deep class downwards into
    // boards that are crowded but still young; `4096` is the default and keeps every older pool identical.
    if (map.get("GAME2048_DUMP_MIN_TILE")) |t| {
        const tile = try envInt(u32, "GAME2048_DUMP_MIN_TILE", "a tile value", t, "");
        nn.dump_min_tile = @intCast(tile);
    }
    // `GAME2048_RISK_MIN_TILE` (#486): refuse deep starts whose max tile is below this value, so a run can
    // begin only where the tiles are already high. `0` (default) disables the filter and keeps every
    // older seed bit-identical.
    if (map.get("GAME2048_RISK_MIN_TILE")) |t| {
        const tile = try envInt(u32, "GAME2048_RISK_MIN_TILE", "a tile value", t, "");
        nn.risk_min_tile = @intCast(tile);
    }
    // `GAME2048_TARGET=search2` (#485): bootstrap every step from the 2-ply search value instead of the
    // 1-ply net value, i.e. learn from the search the served policy uses. Only the bootstrap changes.
    if (map.get("GAME2048_TARGET")) |t| {
        if (std.mem.eql(u8, t, "search2")) {
            opts.target = .search2;
        } else if (std.mem.eql(u8, t, "td1")) {
            opts.target = .td1;
        } else {
            return envRefuse("GAME2048_TARGET must be td1 or search2, got `{s}`\n", .{t});
        }
    }
    // `GAME2048_SHALLOW_DUMP` is the mid-depth pool: a `riskdump` run with `GAME2048_SHALLOW_RECORD=1`
    // fills it, training reads it back with `GAME2048_SHALLOW_PERCENT`. Both pools live in one file
    // because the classes are disjoint.
    const shallow = try init.gpa.create(nn.Dump);
    shallow.* = .{};
    env.shallow = shallow;
    env.shallow_path = map.get("GAME2048_SHALLOW_DUMP");
    if (env.shallow_path != null and map.get("GAME2048_SHALLOW_RECORD") != null) {
        opts.shallow_dump_record = true;
        opts.shallow_dump = shallow;
    } else if (env.shallow_path) |path| {
        loadShallowDump(shallow, init.io, init.gpa, path);
        opts.shallow_dump = shallow;
        opts.shallow_percent = parseShallowPercent(map.get("GAME2048_SHALLOW_PERCENT"));
        // `GAME2048_START_QUOTA=1` (#415): the `par` batch pins each game's start class, so a batch of 6
        // at 30% carries exactly 2 pool starts instead of 0..3. Off keeps the single draw.
        if (map.get("GAME2048_START_QUOTA")) |on| opts.start_quota = !std.mem.eql(u8, on, "0");
    }
    // `GAME2048_PRIORITY_REPLAY` (#438): the start-mix trainer with the cross-game |TD error| buffer
    // wired in, so a mix game also replays `Priority.m` stored updates when it ends. `par` refuses the
    // buffer, so a run that sets this is serial. Unset keeps the shipped mix, which replays nothing.
    if (map.get("GAME2048_PRIORITY_REPLAY")) |mode| {
        env.priority_replay = parsePriorityReplay(mode) orelse
            return envRefuse("GAME2048_PRIORITY_REPLAY must be 0, 1, midgame or midmix, got `{s}`\n", .{mode});
        if (env.priority_replay != .none and !(opts.restart or opts.restart_percent > 0 or opts.shallow_percent > 0))
            return envRefuse("GAME2048_PRIORITY_REPLAY needs a start-mix recipe (restart, riskmix or GAME2048_SHALLOW_PERCENT)\n", .{});
    }

    // `GAME2048_TEMPORAL_COHERENCE=1` (#439): scale every per-move step by that weight's own |E| / A.
    // The statistics are cross-game state, so `par` refuses the run and it trains serially. Unset is
    // the shipped step, bit for bit.
    if (map.get("GAME2048_TEMPORAL_COHERENCE")) |on| env.temporal_coherence = !std.mem.eql(u8, on, "0");

    // `GAME2048_TARGET_CLAMP=<上限>` (#437): bound the TD target on any variant, so a `search2` target
    // that runs away cannot bootstrap from it. Unset leaves the target untouched, as the `clamp`
    // variant's own default does.
    if (map.get("GAME2048_TARGET_CLAMP")) |limit| {
        opts.clamp = try envFloat("GAME2048_TARGET_CLAMP", "a number", limit, "");
        try envRange("GAME2048_TARGET_CLAMP must be > 0, got {d}\n", opts.clamp > 0, .{opts.clamp});
    }
    // `GAME2048_PER_MOVE_ADAM=1` (#430): one lazy Adam step per TD update instead of the plain SGD
    // step, with its own step size. The moments are cross-game state, so `par` refuses the run and it
    // trains serially. Unset is the shipped SGD step, bit for bit.
    if (map.get("GAME2048_PER_MOVE_ADAM")) |on| env.per_move_adam = !std.mem.eql(u8, on, "0");
    if (map.get("GAME2048_PER_MOVE_ADAM_LR")) |lr| {
        env.per_move_adam_lr = try envFloat("GAME2048_PER_MOVE_ADAM_LR", "a positive number", lr, "");
        try envRange("GAME2048_PER_MOVE_ADAM_LR must be > 0, got {d}\n", env.per_move_adam_lr > 0, .{env.per_move_adam_lr});
    }
    // `GAME2048_MC_MIX=<0..100>` (#417): percent of pool starts whose drawn board also takes one
    // regression step toward the return its own recording game earned. It needs a pool whose `.final`
    // sidecar exists (`Dump.save` writes it); without one every target is 0 and the mix never fires.
    if (map.get("GAME2048_MC_MIX")) |percent| {
        const value = try envInt(u8, "GAME2048_MC_MIX", "a percentage", percent, "");
        try envRange("GAME2048_MC_MIX must be in 0..100, got {d}\n", value <= 100, .{value});
        opts.mc_mix = value;
    }
    // `GAME2048_DOWNGRADE=16384` (#436): search the root on a board with every tile at or above that size
    // halved. Independent of the start-mix knobs, so an eval run can turn it on with nothing else set.
    if (map.get("GAME2048_DOWNGRADE")) |t| {
        if (!std.mem.eql(u8, t, "0")) nn.downgrade_threshold = std.fmt.parseInt(u16, t, 10) catch 16384;
    }
}

/// The knobs read once the run is known to train: the checkpoint interval and the Adam optimizer.
fn readTrainEnv(init: std.process.Init, env: *Env, opts: *nn.Options) !void {
    const map = init.environ_map;
    // Checkpoint interval in games (#422): the default 5,000 is above every budget this repo trains at,
    // so a short run can only be inspected after its last game. A smaller interval writes
    // `<weights>.<games>` snapshots, which is how the score-vs-games curve is measured.
    if (map.get("GAME2048_CKPT_EVERY")) |every| {
        const n = try envInt(usize, "GAME2048_CKPT_EVERY", "a positive integer", every, usage);
        try envRange("GAME2048_CKPT_EVERY must be in 1..100000, got {d}\n{s}", n != 0 and n <= 100_000, .{ n, usage });
        env.ckpt_every = n;
    }
    // The optimizer (#417): `GAME2048_ADAM_LR=<lr>` replaces the merged-SGD step with one Adam step on
    // the same merged gradient, so every parameter moves about `lr` per batch regardless of the
    // gradient scale. The moments live for the whole run (a resumed run restarts them, which is fine
    // offline). `par` merges the per-game gradients and then steps once, which is the batch Adam wants.
    if (map.get("GAME2048_ADAM_LR")) |adam_lr| {
        const lr = try envFloat("GAME2048_ADAM_LR", "a number", adam_lr, usage);
        try envRange("GAME2048_ADAM_LR must be in (0, 1], got {d}\n{s}", lr > 0 and lr <= 1, .{ lr, usage });
        const state = try init.gpa.create(nn.Adam);
        state.* = .{};
        env.adam = state;
        opts.adam = state;
        opts.adam_lr = lr;
    }
    // The off-policy afterstates (#499): `GAME2048_OFFPOLICY=<scale>` gives the three afterstates the
    // greedy policy did not take one TD update per move, at `scale` of the taken move's step. The
    // search the net feeds ranks all four moves, so those boards are evaluated by the eval and trained
    // by nobody. Unset (the default 0) draws nothing and keeps every older seed bit-identical.
    if (map.get("GAME2048_OFFPOLICY")) |scale| {
        opts.offpolicy_scale = try envFloat("GAME2048_OFFPOLICY", "a number in (0, 1]", scale, usage);
        try envRange("GAME2048_OFFPOLICY must be in (0, 1], got {d}\n{s}", opts.offpolicy_scale > 0 and opts.offpolicy_scale <= 1, .{ opts.offpolicy_scale, usage });
    }
    // Leaf scale (#501): `GAME2048_LEAF_SCALE=<s>` multiplies every search leaf's value by s.
    if (map.get("GAME2048_LEAF_SCALE")) |text| {
        opts.leaf_scale = try envFloat("GAME2048_LEAF_SCALE", "a number in (0, 10]", text, usage);
        try envRange("GAME2048_LEAF_SCALE must be in (0, 10], got {d}\n{s}", opts.leaf_scale > 0 and opts.leaf_scale <= 10, .{ opts.leaf_scale, usage });
    }
    // The value convention (#499): `GAME2048_VALUE_EXCLUSIVE=1` trains `V(after)` as the score still
    // to come *after* the move that produced the afterstate, so the `reward + V(after)` the policy and
    // every level of the search rank by is the true expected score. Unset keeps the historical
    // convention, where that ranking counts the immediate merge twice.
    if (map.get("GAME2048_VALUE_EXCLUSIVE")) |on| {
        opts.value_exclusive = !std.mem.eql(u8, on, "0");
    }
    // `GAME2048_TAIL_ALPHA=<a>` (#232, never screened on the full-game instrument): multiply each
    // per-move TD step by `1 + a * (15 - empties) / 15`, so the near-full boards the 8192 rate is
    // decided on take up to `1 + a` times the step. `0` (the default) is bit-identical.
    // `GAME2048_TILE_ALPHA=<a>` (#499): multiply each per-move TD step by `1 + a * tileLevel`
    // (0 up to max tile 2048, 1 at 4096, 2 at 8192+), tilting the step toward the endgame tiles.
    // `0` (the default) is bit-identical.
    if (map.get("GAME2048_TILE_ALPHA")) |text| {
        const alpha = try envFloat("GAME2048_TILE_ALPHA", "a number in [0, 8]", text, "");
        try envRange("GAME2048_TILE_ALPHA must be in [0, 8], got {d}\n", alpha >= 0 and alpha <= 8, .{alpha});
        opts.tile_alpha = alpha;
    }
    if (map.get("GAME2048_TAIL_ALPHA")) |text| {
        const alpha = try envFloat("GAME2048_TAIL_ALPHA", "a number in [0, 8]", text, "");
        try envRange("GAME2048_TAIL_ALPHA must be in [0, 8], got {d}\n", alpha >= 0 and alpha <= 8, .{alpha});
        opts.tail_alpha = alpha;
    }
    // The line head's step (`-Dline-head` builds only): `GAME2048_LINE_LR=<s>` multiplies the per-move
    // step the eight line entries take relative to the MLP's lr. Ignored when the build has no head.
    if (comptime nn.line_head) {
        if (map.get("GAME2048_LINE_LR")) |text| {
            const scale = try envFloat("GAME2048_LINE_LR", "a number in [0, 1000]", text, "");
            try envRange("GAME2048_LINE_LR must be in [0, 1000], got {d}\n", scale >= 0 and scale <= 1000, .{scale});
            nn.line_lr_scale = scale;
        }
    }
    // The relative input block's step (`-Drel-input` builds only): `GAME2048_REL_LR=<s>` multiplies
    // the per-move step the new rows take relative to the MLP's lr.
    if (comptime nn.rel_input) {
        if (map.get("GAME2048_REL_LR")) |text| {
            const scale = try envFloat("GAME2048_REL_LR", "a number in [0, 1000]", text, "");
            try envRange("GAME2048_REL_LR must be in [0, 1000], got {d}\n", scale >= 0 and scale <= 1000, .{scale});
            nn.rel_lr_scale = scale;
        }
    }
    // `GAME2048_FREEZE_MLP=1`: only the pattern-table heads train, the MLP weights stay fixed, so
    // the table fits the Bellman residual of the frozen MLP (with `-Dcorner-head` etc.).
    if (map.get("GAME2048_FREEZE_MLP")) |on| {
        nn.freeze_mlp = !std.mem.eql(u8, on, "0");
    }
    // The all-blocks 2x2 table's step (`-Dblock-head` builds only): `GAME2048_BLOCK_LR=<s>`.
    if (comptime nn.block_head) {
        if (map.get("GAME2048_BLOCK_LR")) |text| {
            const scale = try envFloat("GAME2048_BLOCK_LR", "a number in [0, 1000]", text, "");
            try envRange("GAME2048_BLOCK_LR must be in [0, 1000], got {d}\n", scale >= 0 and scale <= 1000, .{scale});
            nn.block_lr_scale = scale;
        }
    }
    // The corner-2x2 table's step: `GAME2048_CORNER_LR=<s>`; the adopted recipe trains the table at
    // 16x the MLP lr (the module default of 1.0 keeps unit tests of the plain SGD step unchanged).
    if (comptime nn.corner_head) {
        nn.corner_lr_scale = 16.0;
        if (map.get("GAME2048_CORNER_LR")) |text| {
            const scale = try envFloat("GAME2048_CORNER_LR", "a number in [0, 1000]", text, "");
            try envRange("GAME2048_CORNER_LR must be in [0, 1000], got {d}\n", scale >= 0 and scale <= 1000, .{scale});
            nn.corner_lr_scale = scale;
        }
    }
}

/// `GAME2048_TARGET_EVERY=N` (#489): refresh a frozen copy of the net every N merged batches and use it
/// for the bootstrap, on any variant. The mix trainer needs this for `GAME2048_TARGET=search2`, whose
/// leaf values chase the live net; `tnet` is the variant that always does this.
fn readTargetEnv(init: std.process.Init, env: *Env, opts: *nn.Options, net: *const nn.Net, sync: *TargetSync) EnvStop!void {
    const n = init.environ_map.get("GAME2048_TARGET_EVERY") orelse return;
    const every = try envInt(usize, "GAME2048_TARGET_EVERY", "a positive integer", n, "");
    try envRange("GAME2048_TARGET_EVERY must be a positive integer, got 0\n", every != 0, .{});
    env.search_sync = true;
    sync.* = TargetSync.init(net, every);
    opts.target_net = &sync.net;
}

/// The knobs the eval table reads: the rung pool every game starts from and the per-game trace.
fn readEvalEnv(init: std.process.Init, env: *Env, games: usize) !void {
    const map = init.environ_map;
    // Ladder evaluation (#494): with `GAME2048_EVAL_RUNG` set, every eval game starts from a stored
    // board whose max tile is that rung instead of the two-tile opening. The boards come from a pool
    // (`GAME2048_EVAL_POOL`, else `GAME2048_DUMP`) in pool order, so every row and every net plays the
    // same starts: the comparison is paired on the board, not only on the seed. A rung whose reach rate
    // is saturated (1024 and 2048 for a strong net) carries no information, so a measurement starts at
    // the deepest saturated rung and pays only for the arc above it.
    if (map.get("GAME2048_EVAL_RUNG")) |rung_text| {
        const rung = try envInt(core.Tile, "GAME2048_EVAL_RUNG", "a tile (1024, 2048, 4096, 8192)", rung_text, "");
        const pool_path = map.get("GAME2048_EVAL_POOL") orelse map.get("GAME2048_DUMP") orelse
            return envRefuse("GAME2048_EVAL_RUNG needs GAME2048_EVAL_POOL (or GAME2048_DUMP)\n", .{});
        const rung_buffer = try init.arena.allocator().create(nn.Dump);
        rung_buffer.* = .{};
        rung_buffer.load(init.io, init.gpa, pool_path) catch |err| {
            return envRefuse("error: cannot read rung pool {s}: {s}\n{s}", .{ pool_path, @errorName(err), usage });
        };
        const starts = try init.arena.allocator().alloc(core.Board, games);
        // `GAME2048_REQUIRE_POOL_HASH` (#416): refuse a pool that does not carry that weight hash, so a
        // rung measurement cannot silently run on another generation's pool.
        const banked = try init.arena.allocator().alloc(u32, games);
        const found = rung_buffer.rungBoards(rung, starts, banked, nn.poolRequirement(map.get("GAME2048_REQUIRE_POOL_HASH")));
        if (found == 0) return envRefuse("error: rung pool {s} holds no board with max tile {d}\n", .{ pool_path, rung });
        // Cycle the rung boards so every game has a start even when the pool is smaller than `games`.
        for (found..games) |i| {
            starts[i] = starts[i % found];
            banked[i] = banked[i % found];
        }
        env.rung_starts = starts;
        env.rung_banked = banked;
        std.debug.print("eval rung: tile={d} distinct_starts={d} pool={s}\n", .{ rung, found, pool_path });
    }
    // Staged evaluation (#495): one line per game so the runner can pair two nets on the same board
    // and test the difference exactly, not just compare two aggregate reach counts.
    if (map.get("GAME2048_EVAL_TRACE")) |trace_text| {
        nn.trace_eval = !std.mem.eql(u8, trace_text, "0");
    }
    // Arc evals stop at the target (#418): `scripts/stage-eval.sh` asks only whether a rung's next
    // tile arrived, and a game that reached it would otherwise keep playing to game over, spending
    // most of the run's wall on moves that cannot change the verdict.
    if (map.get("GAME2048_STOP_AT_TILE")) |stop_text| {
        env.stop_at_tile = try envInt(core.Tile, "GAME2048_STOP_AT_TILE", "a tile (2048, 4096, 8192)", stop_text, "");
    }
}

/// Which side of a paired game a call plays.
const PairSide = enum { a, b };

/// One side's game and the time it took.
const PairSideResult = struct { play: nn.PlayResult, ns: u64 };

/// What a paired side needs besides its tape: the value, search and options that side plays, and the
/// name a timeout is reported under.
const PairCtx = struct {
    kind: PairKind,
    value: nn.Value,
    /// the second net of `weights` / `ens`; `value` for every other kind
    b_value: nn.Value,
    opts: nn.Options,
    leaf_mode: nn.Mode,
    row_a: ?NnEvalRow,
    row_b: ?NnEvalRow,
    name_a: []const u8,
    name_b: []const u8,
    extended_time: bool,
    io: std.Io,
    /// `pairrow` with a pool: pair i starts from board `i % starts.len` (both sides on that board).
    starts: ?[]const core.Board = null,
};

/// Play one side of a paired game on `tape`. A records the spawns and B replays them, so both sides
/// see identical tiles; `rng` is the run's, drawn in the order the sides are played.
fn pairSide(ctx: PairCtx, which: PairSide, game: usize, tape: *nn.Tape, rng: std.Random) error{EvalGameTimeLimit}!PairSideResult {
    const start = std.Io.Clock.awake.now(ctx.io);
    const row = if (which == .a) ctx.row_a else ctx.row_b;
    const value = if (which == .b and (ctx.kind == .weights or ctx.kind == .ens or ctx.kind == .qleaf)) ctx.b_value else ctx.value;
    const mode: nn.Mode = switch (ctx.kind) {
        .rows => row.?.mode,
        .tape => if (which == .a) .deep else .deep3,
        .weights, .ens => .deep,
        .leaf, .qleaf => ctx.leaf_mode,
    };
    var opts: nn.Options = switch (ctx.kind) {
        .rows => evaluationOptions(row.?.opts, ctx.extended_time),
        .leaf => if (which == .a) ctx.opts else evaluationOptions(.{ .omit_leaf_reward = true }, ctx.extended_time),
        .tape, .weights, .ens, .qleaf => ctx.opts,
    };
    if (ctx.starts) |starts| {
        opts.start_board = starts[game % starts.len];
        opts.start_score = 0;
    }
    const play = nn.playTapedValueOpts(value, rng, mode, tape, opts);
    const ns: u64 = @intCast(start.durationTo(std.Io.Clock.awake.now(ctx.io)).toNanoseconds());
    if (play.timed_out) {
        const name = if (ctx.kind == .rows) (if (which == .a) ctx.name_a else ctx.name_b) else if (which == .a) "A" else "B";
        return evalTimeLimit(name, game, play, ctx.extended_time);
    }
    return .{ .play = play, .ns = ns };
}

/// One side's seed. It depends only on `(eval_seed, pair, side)`, so a pair can run on any worker and
/// the result is the same for any thread count (#423). Before this the two seeds came from one stream
/// drawn in pair order, so pair i was seeded by however many moves pairs 0..i happened to take.
fn pairSeed(eval_seed: u64, pair: usize, side: u8) u64 {
    // The golden gamma is added before the finalizer (splitmix64's step) so `pairSeed(0, 0, 0)` is not
    // 0: a zero-seeded stream would be the one the training and eval rows already use.
    var z = (eval_seed ^ (@as(u64, @intCast(pair)) *% 0x9e37_79b9_7f4a_7c15) ^ (@as(u64, side) *% 0xc2b2_ae3d_27d4_eb4f)) +% 0x9e37_79b9_7f4a_7c15;
    z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
    z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
    return z ^ (z >> 31);
}

const PairRun = struct { a: PairSideResult, b: PairSideResult };

/// A pair either produced both sides or stopped on a time limit. The error travels in the slot instead
/// of through `try`, because a worker cannot unwind the run: the pair that failed is reported in pair
/// order after every worker has joined, so the message does not depend on which thread saw it first.
const PairOutcome = union(enum) { ok: PairRun, failed: anyerror };

/// A records the spawns on `tape_buf` and B replays them, inside one worker, so the two sides of a pair
/// stay coupled while the pairs themselves do not.
fn runPair(sides: PairCtx, pair: usize, tape_buf: []nn.Spawn, a_rng: std.Random, b_rng: std.Random) PairOutcome {
    var tape = nn.Tape.initRecord(tape_buf);
    const a = pairSide(sides, .a, pair, &tape, a_rng) catch |err| return .{ .failed = err };
    var replay = nn.Tape.initReplay(tape_buf[0..tape.len]);
    const b = pairSide(sides, .b, pair, &replay, b_rng) catch |err| return .{ .failed = err };
    return .{ .ok = .{ .a = a, .b = b } };
}

/// The pair loop as `parallel.map` wants it: `spawns` is `pairs * cap` so every pair records into its
/// own slice, and the seeds come from `pairSeed`, never from a shared stream.
const PairWork = struct {
    sides: PairCtx,
    eval_seed: u64,
    spawns: []nn.Spawn,
    cap: usize,

    fn run(self: PairWork, pair: usize) PairOutcome {
        const buf = self.spawns[pair * self.cap ..][0..self.cap];
        var a_prng = std.Random.DefaultPrng.init(pairSeed(self.eval_seed, pair, 0));
        var b_prng = std.Random.DefaultPrng.init(pairSeed(self.eval_seed, pair, 1));
        return runPair(self.sides, pair, buf, a_prng.random(), b_prng.random());
    }
};

const PairPhase = struct {
    init: std.process.Init,
    args: []const [:0]const u8,
    spec: VariantSpec,
    kind: PairKind,
    variant: []const u8,
    games: usize,
    eval_seed: u64,
    eval_value: nn.Value,
    net: *const nn.Net,
    net32: *const nn.Net32,
    opts: nn.Options,
    leaf_mode: nn.Mode,
    extended_time: bool,
    pair_legacy: bool,
    pair_threads: usize,
};

/// The `pair` / `pairw` / `pairleaf` / `pairesn` / `pairrow` phase, lifted out of `main` (#444).
/// Everything it touches comes in through `PairPhase`, so `main` keeps read -> build -> run.
fn runPairPhase(p: PairPhase) !void {
    // Two f32 nets with different weights cannot share one pair LUT (#422). The owner check in
    // `forwardLeafF32` keeps the second net correct, but it then reads the non-LUT leaf whose
    // rounding differs from A's by ~1e-5; drop the LUT for both sides so a paired game turns on
    // the nets and not on which side had the table.
    if (p.spec.pair == .weights or p.spec.pair == .ens) nn.setPairLutTable(null, null);

    // Paired comparison: play one game with A (`deep`), then replay the same spawns with B
    // (`deep3`), so both see identical tiles. The per-game difference has much less noise than two
    // independent runs. Opt-in with p.variant `pair` (train_games 0, eval as usual).
    // A second p.net.*, so `pairw` can put a candidate file against the reference on the same spawns.
    var net_b: nn.Net = undefined;
    var net32_b: nn.Net32 = undefined;
    var pair_ens: nn.Pair = undefined;
    var pair_ens32: nn.Pair32 = undefined;
    var qleaf_b: qleaf.QuantLeaf = undefined;
    var qleaf_hook_b: nn.LeafHook = undefined;
    var qleaf_b_ready = false;
    defer if (qleaf_b_ready) qleaf_b.deinit(p.init.gpa);
    if (p.spec.pair == .qleaf and comptime !nn.f32_weights) {
        std.debug.print("pairq needs the f32 net build (-Dnn-f32)\n{s}", .{usage});
        return;
    }
    const pair_b_value: nn.Value = if (p.spec.pair == .qleaf) blk: {
        qleaf_b = try qleaf.QuantLeaf.init(p.init.gpa, p.net32, qleaf.shipped_mode);
        qleaf_b_ready = true;
        qleaf_hook_b = .{ .ctx = @ptrCast(&qleaf_b), .func = qleaf.hookForward };
        break :blk .{ .hook = &qleaf_hook_b };
    } else if (p.spec.pair == .weights or p.spec.pair == .ens) blk: {
        // The second path sits in the dump slot (index 11): `pairw` has no dump to read.
        if (p.args.len <= 11) {
            std.debug.print("{s} needs the second weights path after the `-` par slot\n{s}", .{ p.variant, usage });
            return;
        }
        try nn.load(&net_b, p.init.io, p.init.gpa, p.args[11]);
        if (comptime nn.f32_weights) {
            net32_b = nn.toF32(&net_b);
            if (p.spec.pair == .ens) {
                // The ensemble stays on the f32 leaves for both sides: an average of two nets is
                // not a pair of quantized leaves.
                const a_f32: *const nn.Net32 = if (p.eval_value == .f32) p.eval_value.f32 else p.net32;
                pair_ens32 = .{ .a = a_f32, .b = &net32_b };
                break :blk .{ .pair32 = &pair_ens32 };
            }
            if (comptime qleaf.enabled) {
                qleaf_b = try qleaf.QuantLeaf.init(p.init.gpa, &net32_b, qleaf.shipped_mode);
                qleaf_b_ready = true;
                qleaf_hook_b = .{ .ctx = @ptrCast(&qleaf_b), .func = qleaf.hookForward };
                break :blk .{ .hook = &qleaf_hook_b };
            }
            break :blk .{ .f32 = &net32_b };
        }
        if (p.spec.pair == .ens) {
            pair_ens = .{ .a = if (p.eval_value == .single) p.eval_value.single else &p.net.*, .b = &net_b };
            break :blk .{ .pair = &pair_ens };
        }
        break :blk .{ .single = &net_b };
    } else p.eval_value;
    var pair_spec_a: ?NnEvalRow = null;
    var pair_spec_b: ?NnEvalRow = null;
    var pair_name_a: []const u8 = "";
    var pair_name_b: []const u8 = "";
    var pool_starts: ?[]const core.Board = null;
    if (p.spec.pair == .rows and p.args.len > 13) {
        if (p.args.len <= 14) {
            std.debug.print("pairrow pool needs both the pool path (arg 13) and the rung tile (arg 14)\n{s}", .{usage});
            return;
        }
        const rung = std.fmt.parseInt(core.Tile, p.args[14], 10) catch {
            std.debug.print("pairrow rung must be a tile (2048, 4096, 8192, ...), got `{s}`\n{s}", .{ p.args[14], usage });
            return;
        };
        var dump: nn.Dump = .{};
        try dump.load(p.init.io, p.init.gpa, p.args[13]);
        const boards = try p.init.gpa.alloc(core.Board, 65535);
        const found = dump.rungBoards(rung, boards, null, .{});
        if (found == 0) {
            std.debug.print("pairrow pool {s} holds no board with max tile {d}\n", .{ p.args[13], rung });
            return;
        }
        pool_starts = boards[0..found];
        std.debug.print("pairrow starts: pool={s} rung={d} boards={d} (both sides from board pair % boards on one tape)\n", .{ p.args[13], rung, found });
    }
    if (p.spec.pair == .rows) {
        if (p.args.len <= 12) {
            std.debug.print("pairrow needs two eval row indices after the `-` par slot (e.g. `- 15 17`)\n{s}", .{usage});
            return;
        }
        const row_a = parsePairRow(p.args[11]) orelse {
            std.debug.print("pairrow row A must be an eval row index, got `{s}`\n{s}", .{ p.args[11], usage });
            return;
        };
        const row_b = parsePairRow(p.args[12]) orelse {
            std.debug.print("pairrow row B must be an eval row index, got `{s}`\n{s}", .{ p.args[12], usage });
            return;
        };
        if (row_a >= all_rows.len or row_b >= all_rows.len) {
            std.debug.print("pairrow rows must be 0..{d}, got {d} and {d}\n{s}", .{ all_rows.len - 1, row_a, row_b, usage });
            return;
        }
        pair_name_a = all_rows[row_a].name;
        pair_name_b = all_rows[row_b].name;
        pair_spec_a = switch (all_rows[row_a].spec) {
            .nn => |nn_spec| nn_spec,
            .expectimax => {
                std.debug.print("pairrow row {d} ({s}) is not an NN search row\n{s}", .{ row_a, pair_name_a, usage });
                return;
            },
        };
        pair_spec_b = switch (all_rows[row_b].spec) {
            .nn => |nn_spec| nn_spec,
            .expectimax => {
                std.debug.print("pairrow row {d} ({s}) is not an NN search row\n{s}", .{ row_b, pair_name_b, usage });
                return;
            },
        };
    }
    // One tape per pair, not one shared buffer: a worker must be able to record without another
    // worker rewriting the spawns under it (#423).
    const tape_cap = 20_000;
    const spawns = try p.init.gpa.alloc(nn.Spawn, tape_cap * p.games);
    defer p.init.gpa.free(spawns);
    const outcomes = try p.init.gpa.alloc(PairOutcome, p.games);
    defer p.init.gpa.free(outcomes);
    const diffs = try p.init.gpa.alloc(f64, p.games);
    defer p.init.gpa.free(diffs);
    var pair_rng = std.Random.DefaultPrng.init(p.eval_seed);
    var a_reach_16384: usize = 0;
    var b_reach_16384: usize = 0;
    var a_post_score: u64 = 0;
    var b_post_score: u64 = 0;
    var a_post_moves: u64 = 0;
    var b_post_moves: u64 = 0;
    var a_rerank_checks: u64 = 0;
    var b_rerank_checks: u64 = 0;
    var a_rerank_changes: u64 = 0;
    var b_rerank_changes: u64 = 0;
    const start_pair = std.Io.Clock.awake.now(p.init.io);
    var a_ns: u64 = 0;
    var b_ns: u64 = 0;
    var a_moves: u64 = 0;
    var b_moves: u64 = 0;
    var a_score: u64 = 0;
    var b_score: u64 = 0;
    var a_leaves: u64 = 0;
    var b_leaves: u64 = 0;
    var a_reach_8192: usize = 0;
    var b_reach_8192: usize = 0;
    const a_value: nn.Value = if (comptime nn.f32_weights)
        (if (p.spec.pair == .qleaf or p.spec.pair == .ens) .{ .f32 = p.net32 } else p.eval_value)
    else
        p.eval_value;
    const sides = PairCtx{
        .kind = p.kind,
        .value = a_value,
        .b_value = pair_b_value,
        .opts = p.opts,
        .leaf_mode = p.leaf_mode,
        .row_a = pair_spec_a,
        .row_b = pair_spec_b,
        .name_a = pair_name_a,
        .name_b = pair_name_b,
        .extended_time = p.extended_time,
        .io = p.init.io,
        .starts = pool_starts,
    };
    // The pair phase is the only parallel phase running now, so the workers can be set for it.
    if (p.pair_legacy) {
        std.debug.print("pair seeds: legacy single stream, one thread (#423 opt-in)\n", .{});
        for (0..p.games) |i| {
            outcomes[i] = runPair(sides, i, spawns[0..tape_cap], pair_rng.random(), pair_rng.random());
        }
    } else {
        const saved_threads = parallel.thread_limit;
        const workers = @min(if (p.pair_threads != 0) p.pair_threads else saved_threads, p.games);
        if (p.pair_threads != 0) parallel.thread_limit = p.pair_threads;
        parallel.map(PairOutcome, outcomes, PairWork{ .sides = sides, .eval_seed = p.eval_seed, .spawns = spawns, .cap = tape_cap }, PairWork.run);
        parallel.thread_limit = saved_threads;
        std.debug.print("pair seeds: per pair from (seed, pair index), {d} thread(s)\n", .{workers});
    }
    for (outcomes, 0..) |outcome, i| {
        const run = switch (outcome) {
            .ok => |r| r,
            .failed => |err| return err,
        };
        const a = run.a;
        const b = run.b;
        diffs[i] = @as(f64, @floatFromInt(b.play.score)) - @as(f64, @floatFromInt(a.play.score));
        a_ns += a.ns;
        b_ns += b.ns;
        a_moves += a.play.moves;
        b_moves += b.play.moves;
        a_score += a.play.score;
        b_score += b.play.score;
        a_leaves += a.play.leaves;
        b_leaves += b.play.leaves;
        if (a.play.max_tile >= 8192) a_reach_8192 += 1;
        if (b.play.max_tile >= 8192) b_reach_8192 += 1;
        if (a.play.max_tile >= 16384) a_reach_16384 += 1;
        if (b.play.max_tile >= 16384) b_reach_16384 += 1;
        a_post_score += a.play.post_8192_score;
        b_post_score += b.play.post_8192_score;
        a_post_moves += a.play.post_8192_moves;
        b_post_moves += b.play.post_8192_moves;
        a_rerank_checks += a.play.rerank_checks;
        b_rerank_checks += b.play.rerank_checks;
        a_rerank_changes += a.play.rerank_changes;
        b_rerank_changes += b.play.rerank_changes;
        if (p.kind == .rows) {
            const a_ms = @as(f64, @floatFromInt(a.ns)) / 1e6 / @as(f64, @floatFromInt(a.play.moves));
            const b_ms = @as(f64, @floatFromInt(b.ns)) / 1e6 / @as(f64, @floatFromInt(b.play.moves));
            std.debug.print("pair {d}: A={d} ({d}) B={d} ({d}) diff={d:.0} A={d:.2} ms/move B={d:.2} ms/move\n", .{ i, a.play.score, a.play.moves, b.play.score, b.play.moves, diffs[i], a_ms, b_ms });
        } else {
            std.debug.print("pair {d}: A={d} ({d}) B={d} ({d}) diff={d:.0}\n", .{ i, a.play.score, a.play.moves, b.play.score, b.play.moves, diffs[i] });
        }
    }
    const st = nn.pairStats(diffs);
    const elapsed = start_pair.durationTo(std.Io.Clock.awake.now(p.init.io)).toNanoseconds();
    std.debug.print("pair A vs B: games={d} mean diff={d:.1} ± {d:.1} (stderr) better={d} worse={d} elapsed={d:.1} s\n", .{ st.games, st.mean, st.stderr, st.better, st.worse, @as(f64, @floatFromInt(elapsed)) / 1e9 });
    if (p.kind == .rows) {
        const n: f64 = @floatFromInt(p.games);
        const a_ms = @as(f64, @floatFromInt(a_ns)) / 1e6 / @as(f64, @floatFromInt(a_moves));
        const b_ms = @as(f64, @floatFromInt(b_ns)) / 1e6 / @as(f64, @floatFromInt(b_moves));
        const a_lpm = @as(f64, @floatFromInt(a_leaves)) / @as(f64, @floatFromInt(a_moves));
        const b_lpm = @as(f64, @floatFromInt(b_leaves)) / @as(f64, @floatFromInt(b_moves));
        const a_reachers: f64 = @floatFromInt(a_reach_8192);
        const b_reachers: f64 = @floatFromInt(b_reach_8192);
        const a_post_score_avg = if (a_reach_8192 == 0) 0 else @as(f64, @floatFromInt(a_post_score)) / a_reachers;
        const b_post_score_avg = if (b_reach_8192 == 0) 0 else @as(f64, @floatFromInt(b_post_score)) / b_reachers;
        const a_post_moves_avg = if (a_reach_8192 == 0) 0 else @as(f64, @floatFromInt(a_post_moves)) / a_reachers;
        const b_post_moves_avg = if (b_reach_8192 == 0) 0 else @as(f64, @floatFromInt(b_post_moves)) / b_reachers;
        std.debug.print("pairrow A={s}: avg={d:.1} reach8192={d}/{d} reach16384={d}/{d} post8192={d:.1} score/{d:.1} moves rerank={d}/{d} leaves/move={d:.1} ms/move={d:.2}\n", .{ pair_name_a, @as(f64, @floatFromInt(a_score)) / n, a_reach_8192, p.games, a_reach_16384, p.games, a_post_score_avg, a_post_moves_avg, a_rerank_changes, a_rerank_checks, a_lpm, a_ms });
        std.debug.print("pairrow B={s}: avg={d:.1} reach8192={d}/{d} reach16384={d}/{d} post8192={d:.1} score/{d:.1} moves rerank={d}/{d} leaves/move={d:.1} ms/move={d:.2}\n", .{ pair_name_b, @as(f64, @floatFromInt(b_score)) / n, b_reach_8192, p.games, b_reach_16384, p.games, b_post_score_avg, b_post_moves_avg, b_rerank_changes, b_rerank_checks, b_lpm, b_ms });
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    // `zig build nn` without `--` used to run the defaults (2000 games, write weights_path = the shipped
    // file). It silently retrained the shipped net twice, so no arguments now means "show me how".
    if (args.len <= 1) {
        std.debug.print("{s}", .{usage});
        return;
    }
    var env: Env = .{};
    readBootEnv(init, &env) catch |err| if (err == error.EnvStop) return else return err;
    const lr_decay: f64 = 1 - env.lr_end;
    const train_games: u32 = try cli.argOr(u32, args, 1, default_train_games);
    const eval_games: u32 = try cli.argOr(u32, args, 2, default_eval_games);
    const eval_seed: u64 = try cli.argOr(u64, args, 3, default_eval_seed);
    const learning_rate: f64 = try cli.argOr(f64, args, 4, default_learning_rate);
    // arg 5 is either the seed-range count or the literal "diag" ("-" = no diag, 1 range)
    const arg5: ?[]const u8 = if (args.len > 5) args[5] else null;
    const want_diag = arg5 != null and std.mem.eql(u8, arg5.?, "diag");
    const seed_ranges: u32 = parseSeedRanges(arg5) orelse {
        std.debug.print("arg 5 must be the seed-range count, `diag` or `-`, got `{s}`\n" ++
            "  the variant name belongs at arg 6; fill the slot: `... <lr> - {s} ...`\n{s}", .{ arg5.?, arg5.?, usage });
        return;
    };
    const variant_name = if (args.len > 6) args[6] else "base";
    // arg 6 `par` means base + parallel (unchanged); arg 10 `par` batches the variant of arg 6
    const par_tail = try parseParFlag(args);
    const parsed_variant = parseVariantName(variant_name);
    const spec = if (parsed_variant) |parsed| parsed.spec else VariantSpec{ .variant = .unknown };
    const extended_time = if (parsed_variant) |parsed| parsed.extended_time else false;
    const variant = @tagName(spec.variant);
    const use_par = spec.variant == .par or par_tail;
    const is_tailhead = spec.variant == .tailhead;
    const is_tail_model = is_tailhead;
    const leaf_mode: nn.Mode = if (spec.pair == .leaf) parsePairLeafMode(if (args.len > 11) args[11] else null) orelse {
        std.debug.print("pairleaf mode must be deep or deep3\\n{s}", .{usage});
        return;
    } else .deep;
    // replay with a frozen bootstrap net: a `par` variable, see `TargetSync`.
    const target_every: usize = if (spec.tnet) try parseTargetEvery(args) else 0;
    // the step ceiling: `norm` bounds the merged `par` delta, `step` every element of a step.
    const clip_mode: ClipMode = if (spec.clip) try parseClipMode(args) else .norm;
    // the teacher mix: `distill_every` (arg 12) and the rate divisor (arg 13). Handed to the
    // `dist`/`dson` builder instead of parsed there, to keep the old parse order (see `BuildCtx`).
    const dist_mix: DistillMix = if (spec.distill != .none) try parseDistillMix(args) else .{};
    // `use_resume` only decides whether `weights_path` is loaded; the variant's options come from its own
    // builder, never from this flag.
    const use_resume = spec.load_weights;
    // Variants that take dump_path at index 11: `dump` writes it, `restart` reads it.
    const uses_dump = spec.dump;
    const replay_k: usize = try cli.argOr(usize, args, 7, default_replay_k);
    const weights_path: []const u8 = try cli.argOr([]const u8, args, 8, default_weights_path);
    const tail_base_path: []const u8 = if (init.environ_map.get("GAME2048_TAIL_BASE")) |path| path else default_weights_path;
    const popart_path: ?[]const u8 = if (spec.popart != .none) try std.fmt.allocPrint(init.arena.allocator(), "{s}.popart", .{weights_path}) else null;
    const train_seed: u64 = try cli.argOr(u64, args, 9, default_train_seed);
    // A recording seeded this way reproduces its pool exactly, and a pool recorded with the reservoir
    // off is unaffected (#413).
    nn.pool_reservoir = env.pool_reservoir;
    nn.pool_salt = env.pool_salt orelse train_seed;
    // Deep-position buffer. Index 10 must say "par" or "-" (see `parseParFlag`); index 11 is the
    // dump path.
    const dump_path: ?[]const u8 = if (args.len > 11) args[11] else null;
    var dump: nn.Dump = .{};
    var priority: nn.Priority = .{};
    var temporal: nn.TemporalCoherence = try nn.TemporalCoherence.init(init.gpa);
    defer temporal.deinit(init.gpa);
    var adam: nn.Adam = .{};
    var popart_state: nn.PopArtState = .{};
    // Declared before `opts`, which points at its `net`; initialised from the live net after
    // `startNet` and refreshed between batches only.
    var target_sync: TargetSync = undefined;
    // `nn.Teachers` is ~40 MB (32 dumps worth), so it is heap allocated, unlike the small buffers.
    const teachers = try init.gpa.create(nn.Teachers);
    defer init.gpa.destroy(teachers);
    teachers.len = 0;
    teachers.draws = 0;
    // `par` merges whole-game deltas into one step; arg 12 scales that step (1 = historical mean).
    const batch_scale: f64 = if (use_par) try parseBatchScale(args) else 1.0;
    // Every variant owns its `nn.Options`: `findVariant` picked the entry and its `build` reads the
    // command line and the buffers above. `.unknown` has no builder, so a name no entry matched still
    // prints the usage here, where the old chain's final `else` did.
    const build = spec.build orelse {
        std.debug.print("{s}", .{usage});
        return;
    };
    if (unreadSlot(spec, train_games, replay_k, train_seed)) |slot| {
        std.debug.print("error: variant `{s}` does not read {s} (arg {d}): got {d}, and the default {d} runs the same\n{s}", .{
            variant, slot.name, slot.index, slot.given, slot.default, usage,
        });
        std.process.exit(1);
    }
    var opts: nn.Options = try build(&.{
        .args = args,
        .replay_k = replay_k,
        .learning_rate = learning_rate,
        .adam = &adam,
        .popart = &popart_state,
        .priority = &priority,
        .dump = &dump,
        .teachers = teachers,
        .target_net = &target_sync.net,
        .clip_mode = clip_mode,
        .dist_mix = dist_mix,
    });
    // the merge multiplier applies to every variant that reached a batched path; the builders never
    // set it, so it is assigned once here for all of them.
    opts.batch_scale = batch_scale;
    readOptsEnv(init, &env, &opts) catch |err| if (err == error.EnvStop) return else return err;
    // The moments live as long as the run, and `readOptsEnv` is what parsed their step size.
    var per_move_adam: nn.PerMoveAdam = try nn.PerMoveAdam.init(init.gpa, env.per_move_adam_lr);
    defer per_move_adam.deinit(init.gpa);
    applyPerMoveAdam(&opts, env.per_move_adam, &per_move_adam);
    applyPriorityReplay(&opts, env.priority_replay, &priority);

    applyTemporalCoherence(&opts, env.temporal_coherence, &temporal);
    defer if (env.shallow) |shallow| init.gpa.destroy(shallow);
    // `GAME2048_SELFPLAY=p2` (#484): the served policy is the 2-ply search, but every start-mix arm so
    // far trained on 1-ply greedy moves, so the trainer never visits the boards the eval visits. The
    // override only changes which nodes a game visits, not the update; the recording variants have to
    // stay greedy (their pools are defined on the greedy distribution), so they ignore it.
    if (nn.selfplay_override) |sp| {
        if (spec.dump_io != .write and spec.teacher == .none) opts.selfplay = sp;
    }
    // PopArt's EMA is cross-move state, so a merged `par` batch would race on it. Checked before
    // `validateOptions`, whose PopArt arm rejects a non-unit `batch_scale` with the generic usage.
    if (spec.popart != .none and use_par) {
        std.debug.print("PopArt is serial-only\n{s}", .{usage});
        return;
    }
    readTrainEnv(init, &env, &opts) catch |err| if (err == error.EnvStop) return else return err;
    defer if (env.adam) |state| init.gpa.destroy(state);
    opts.game_time_limit_ns = gameTimeLimitNs(.train, extended_time);
    // Refuse a shaped run mixed with a variant that retrains afterstates later or replaces the
    // TD target: those paths do not implement the shaped reward, and silently training on the raw
    // reward would hide the mistake.
    nn.validateOptions(opts) catch {
        std.debug.print("{s}", .{usage});
        return;
    };
    if (!popartModeAllowed(spec.popart != .none, spec.popart == .@"resume", train_games)) {
        std.debug.print("popart requires training; use popartresume to evaluate saved PopArt weights\n{s}", .{usage});
        return;
    }
    // A short command line leaves `weights_path` at its default, and every shipped policy embeds that
    // file, so a training run that resolves there is refused unless the caller opts in.
    if (train_games > 0) {
        const cwd = try std.process.currentPathAlloc(init.io, init.gpa);
        defer init.gpa.free(cwd);
        if (!try shippedWeightsWriteAllowed(init.gpa, cwd, train_games, weights_path, env.allow_shipped_write)) {
            std.debug.print("refusing to train into the shipped net ({s}): pass a candidate weights_path, or set GAME2048_ALLOW_SHIPPED_WRITE=1\n{s}", .{ weights_path, usage });
            std.process.exit(1);
        }
    }
    if (is_tailhead) {
        const cwd = try std.process.currentPathAlloc(init.io, init.gpa);
        defer init.gpa.free(cwd);
        if (!try tailHeadTrainingPathAllowed(init.gpa, cwd, train_games, weights_path, tail_base_path)) {
            std.debug.print("tailhead training requires a distinct candidate weights_path and keeps ai/solver/nn_weights.bin unchanged\n{s}", .{usage});
            return;
        }
    }
    // `dump` is the shared layout plus one slot: index 11 carries the dump path.
    // `par` runs may carry the batch_scale at index 12, after the `-` dump slot.
    // index 13 narrows the eval table to the rows a measurement needs (`0,2`). The variants that
    // own 13 for another parameter are marked `rows = false` in `variant_specs` (including `lam`/`rlam`,
    // whose current double-read is deliberately preserved).
    const riskmix_par = spec.variant == .riskmix and use_par;
    const row_spec: ?[]const u8 = if (spec.rows and args.len > 13 and !riskmix_par) args[13] else null;
    const max_args = maxArgs(spec, row_spec, use_par);
    if (args.len > max_args or seed_ranges == 0 or (uses_dump and dump_path == null and !(is_tailhead and train_games == 0)) or (spec.eval_only and train_games != 0)) {
        std.debug.print("{s}", .{usage});
        return;
    }
    // the priority ring buffer, the dump and the restart buffer are cross-game state:
    // batching would race on them. `mstd` has no batch path either (one staged net is ~1 MB).
    const unsafe_nonrisk_restart = opts.restart or (opts.restart_percent > 0 and !opts.risk_restart);
    if (use_par and (!parSupported(opts, spec.staged or is_tailhead) or opts.dump_record or unsafe_nonrisk_restart or opts.distill != null)) {
        std.debug.print("{s}", .{usage});
        return;
    }
    // Adam steps on the merged batch gradient only, so the variant needs `par` at arg 10.
    if (spec.adam and !use_par) {
        std.debug.print("{s}", .{usage});
        return;
    }
    // the norm ceiling is on the delta one merged batch builds, which only `par` has.
    if (spec.clip and clip_mode == .norm and !use_par) {
        std.debug.print("{s}", .{usage});
        return;
    }
    // the frozen snapshot is per merged batch, so the serial loop has no equivalent interval.
    if (spec.tnet and !use_par) {
        std.debug.print("{s}", .{usage});
        return;
    }
    // `dson` has no TD half, so a replay buffer would be dropped on the floor; `dist` keeps the plain
    // TD half, so replay applies to it.
    if (spec.distill == .only and replay_k > 0) {
        std.debug.print("{s}", .{usage});
        return;
    }
    if (spec.dump_io == .read and !(is_tailhead and train_games == 0)) loadDump(&dump, init.io, init.gpa, dump_path.?);
    if (spec.distill != .none) loadTeachers(teachers, init.io, init.gpa, dump_path.?);

    var net: nn.Net = undefined;
    // `nn.Staged` and `TailHead` carry full nets and stay off the test/training stack.
    const staged = try init.gpa.create(nn.Staged);
    defer init.gpa.destroy(staged);
    const tail_head = try init.gpa.create(nn.TailHead);
    defer init.gpa.destroy(tail_head);
    const loaded = if (spec.staged)
        try startStaged(staged, init.io, init.gpa, train_games, train_seed, weights_path)
    else if (is_tail_model)
        try startTailHead(tail_head, &net, init.io, init.gpa, train_games, weights_path, tail_base_path)
    else
        try startNet(&net, init.io, init.gpa, train_games, use_resume, train_seed, weights_path);
    if (loaded) std.debug.print("loaded {s}\n", .{weights_path}) else if (is_tailhead) std.debug.print("cloned tailhead base {s}\n", .{tail_base_path});
    if (spec.popart == .@"resume") {
        try popart_state.load(init.io, init.gpa, popart_path.?);
        std.debug.print("loaded PopArt EMA: target μ={d:.3}, var={d:.3}, σ={d:.3} (n={d}); value μ={d:.3}, var={d:.3}, σ={d:.3} (n={d})\n", .{
            popart_state.mu,
            popart_state.variance(),
            popart_state.sigma(),
            popart_state.updates,
            popart_state.value_mu,
            popart_state.valueVariance(),
            popart_state.valueSigma(),
            popart_state.value_updates,
        });
    }
    // The initial snapshot is the starting net; the first batch trains against it.
    if (!spec.tnet) readTargetEnv(init, &env, &opts, &net, &target_sync) catch |err| if (err == error.EnvStop) return else return err;
    // `GAME2048_TARGET_NET=<path>` (#437): a bootstrap net that is never refreshed, so a `search2`
    // target is stationary for the whole run. `tnet` and `GAME2048_TARGET_EVERY` both refresh a copy,
    // so the knob cannot be combined with either.
    var frozen_target: ?*nn.Net = null;
    defer if (frozen_target) |frozen| init.gpa.destroy(frozen);
    if (init.environ_map.get("GAME2048_TARGET_NET")) |path| {
        if (spec.tnet or env.search_sync) {
            std.debug.print("GAME2048_TARGET_NET freezes the bootstrap net for the whole run, so it cannot be combined with tnet or GAME2048_TARGET_EVERY\n", .{});
            return;
        }
        frozen_target = loadFrozenTarget(init.io, init.gpa, path) catch |err| {
            std.debug.print("GAME2048_TARGET_NET: cannot load {s}: {s}\n", .{ path, @errorName(err) });
            return;
        };
        opts.target_net = frozen_target;
    }
    if (spec.tnet) target_sync = TargetSync.init(&net, target_every);
    // Optimistic initialization only rescales the random init, so it stays out of `nn.Options`.
    if (spec.init_scale != 1) nn.scaleInit(&net, @floatFromInt(spec.init_scale));
    if (spec.teacher != .none) {
        // teacher pass: price every stored deep afterstate once, write `<dump_path>.tch`, train nothing.
        // `tchadd` appends to that file instead of replacing it, so N dumps give one N x 65,536 teacher.
        const path = try std.fmt.allocPrint(init.arena.allocator(), "{s}.tch", .{dump_path.?});
        if (spec.teacher == .append) loadTeachers(teachers, init.io, init.gpa, path);
        var rng = std.Random.DefaultPrng.init(train_seed);
        const start = std.Io.Clock.awake.now(init.io);
        const extra = try init.gpa.create(nn.Teachers);
        defer init.gpa.destroy(extra);
        nn.computeTeachers(&net, extra, &dump, rng.random(), try parseTeacherMode(args));
        const pass_len = extra.len;
        const dropped = teachers.appendBuffer(extra);
        try teachers.save(init.io, init.gpa, path);
        const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("teacher pass: {d} samples in {d:.1} s ({d:.1} ms/sample), file {s}: {d} samples, {d} dropped\n", .{
            pass_len,
            @as(f64, @floatFromInt(elapsed)) / 1e9,
            @as(f64, @floatFromInt(elapsed)) / 1e6 / @max(@as(f64, @floatFromInt(pass_len)), 1),
            path,
            teachers.len,
            dropped,
        });
        return;
    }
    if (train_games > 0) {
        var rng = std.Random.DefaultPrng.init(train_seed);
        const start = std.Io.Clock.awake.now(init.io);
        var last_score: u64 = 0;
        var total_moves: u64 = 0;
        var diag: nn.Diag = .{};
        if (spec.staged) {
            for (0..train_games) |g| {
                const frac = @as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(train_games));
                const game = nn.trainGameStagedOpts(staged, rng.random(), learning_rate * (1 - lr_decay * frac), opts);
                last_score = game.score;
                total_moves += game.moves;
                if (game.timed_out) return gameTimeLimit(g + 1, train_games, game, opts.game_time_limit_ns.?, extended_time, weights_path);
                if (game.capped) return moveCap(g + 1, train_games, game.moves, nn.default_move_cap, weights_path);
                if (!stagedFinite(staged)) return diverged(g + 1, train_games, weights_path);
                if ((g + 1) % 5000 == 0) {
                    std.debug.print("train {d}/{d} last game score {d}\n", .{ g + 1, train_games, last_score });
                    try staged.saveFile(init.io, init.gpa, weights_path); // checkpoint
                }
            }
        } else if (is_tailhead) {
            for (0..train_games) |g| {
                const frac = @as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(train_games));
                const game = try nn.trainGameTailHeadOpts(tail_head, rng.random(), learning_rate * (1 - 0.9 * frac), if (want_diag) &diag else null, opts);
                last_score = game.score;
                total_moves += game.moves;
                if (game.timed_out) return gameTimeLimit(g + 1, train_games, game, opts.game_time_limit_ns.?, extended_time, weights_path);
                if (game.capped) return moveCap(g + 1, train_games, game.moves, opts.move_cap, weights_path);
                if (!tailHeadFinite(tail_head)) return diverged(g + 1, train_games, weights_path);
                if ((g + 1) % 5000 == 0) {
                    std.debug.print("train {d}/{d} last game score {d}\n", .{ g + 1, train_games, last_score });
                    try tail_head.saveFile(init.io, init.gpa, weights_path);
                }
            }
        } else if (use_par) {
            const batch_size = nn.trainBatchSize();
            var g: usize = 0;
            while (g < train_games) : (g += @min(batch_size, train_games - g)) {
                const games = @min(batch_size, train_games - g);
                const frac = @as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(train_games));
                const batch = try nn.trainBatchOpts(&net, train_seed, g, games, learning_rate * (1 - lr_decay * frac), if (want_diag) &diag else null, opts);
                last_score = batch.score;
                total_moves += batch.moves;

                if (batch.timed_out_game) |i| return gameTimeLimit(g + i + 1, train_games, .{
                    .score = batch.timed_out_score,
                    .moves = batch.timed_out_moves,
                    .max_tile = batch.timed_out_max_tile,
                }, opts.game_time_limit_ns.?, extended_time, weights_path);
                // One pathological game stalls the whole batch (seed 3 spent 53 min in one at 60k),
                // so stop on the first capped game instead of waiting for the other seven.
                if (batch.capped_game) |i| return moveCap(g + i + 1, train_games, batch.capped_moves, opts.move_cap, weights_path);
                if (!nn.weightsFinite(&net)) return diverged(g + games, train_games, weights_path);
                // Refresh only after the merged batch is complete: every game in it saw the
                // same target, and no thread observed a half-written copy.
                if (spec.tnet or env.search_sync) target_sync.afterBatch(&net);
                if ((g + games) % env.ckpt_every == 0) {
                    std.debug.print("train {d}/{d} last game score {d}\n", .{ g + games, train_games, last_score });
                    if (env.ckpt_every == 5000) {
                        try nn.save(&net, init.io, weights_path); // checkpoint
                    } else {
                        const snap = try std.fmt.allocPrint(init.gpa, "{s}.{d}", .{ weights_path, g + games });
                        defer init.gpa.free(snap);
                        try nn.save(&net, init.io, snap);
                    }
                }
            }
        } else {
            for (0..train_games) |g| {
                // linear decay to 10% of the start rate: big steps early, fine tuning late
                const frac = @as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(train_games));
                const game = try nn.trainGameOpts(&net, rng.random(), learning_rate * (1 - lr_decay * frac), if (want_diag) &diag else null, opts);
                // (#417) A recording run writes the game's final score onto the entries it recorded.
                if (opts.dump_record) if (opts.dump) |buffer| buffer.endGame(game.score);
                if (opts.shallow_dump_record) if (opts.shallow_dump) |buffer| buffer.endGame(game.score);
                last_score = game.score;
                total_moves += game.moves;
                if (game.timed_out) return gameTimeLimit(g + 1, train_games, game, opts.game_time_limit_ns.?, extended_time, weights_path);
                if (game.capped) return moveCap(g + 1, train_games, game.moves, opts.move_cap, weights_path);
                if (!nn.weightsFinite(&net)) return diverged(g + 1, train_games, weights_path);
                if ((g + 1) % 5000 == 0) {
                    std.debug.print("train {d}/{d} last game score {d}\n", .{ g + 1, train_games, last_score });
                    try nn.save(&net, init.io, weights_path); // checkpoint
                    if (spec.popart != .none) try popart_state.save(init.io, popart_path.?);
                }
            }
        }
        const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        const variant_label = label: {
            // `clip` has two ceilings, so the log names the one that ran.
            const base_label = if (spec.clip) try std.fmt.allocPrint(init.arena.allocator(), "{s}:{s}", .{ variant, @tagName(clip_mode) }) else if (spec.tnet) try std.fmt.allocPrint(init.arena.allocator(), "tnet:{d}", .{target_every}) else if (spec.variant == .riskmix) try std.fmt.allocPrint(init.arena.allocator(), "riskmix:{d}", .{opts.restart_percent}) else variant;
            break :label if (par_tail) try std.fmt.allocPrint(init.arena.allocator(), "{s}+par", .{base_label}) else base_label;
        };
        std.debug.print("trained {d} games, {d} moves in {d:.1} s (lr={d}, seed={d}, variant={s})\n", .{
            train_games,
            total_moves,
            @as(f64, @floatFromInt(elapsed)) / 1e9,
            learning_rate,
            train_seed,
            variant_label,
        });
        // The start census (#414): silent unless `GAME2048_START_STATS=1`, and it names the shares the
        // recipe asked for, so a check compares the realization to the setting.
        nn.printStartStats(opts);
        if (comptime nn.line_head) {
            const ls = nn.lineTableStats(&net);
            std.debug.print("line head: lr_scale={d} table rms={d:.4} max={d:.4}\n", .{ nn.line_lr_scale, ls.rms, ls.max });
        }
        if (comptime nn.corner_head) {
            var sum2: f64 = 0;
            var hi: f64 = 0;
            for (net.corner) |w| {
                sum2 += w * w;
                hi = @max(hi, @abs(w));
            }
            std.debug.print("corner head: lr_scale={d} table rms={d:.4} max={d:.4}\n", .{ nn.corner_lr_scale, @sqrt(sum2 / @as(f64, @floatFromInt(nn.corner_len))), hi });
        }
        if (comptime nn.block_head) {
            var sum2: f64 = 0;
            var hi: f64 = 0;
            for (net.block) |w| {
                sum2 += w * w;
                hi = @max(hi, @abs(w));
            }
            std.debug.print("block head: lr_scale={d} table rms={d:.4} max={d:.4}\n", .{ nn.block_lr_scale, @sqrt(sum2 / @as(f64, @floatFromInt(nn.block_len))), hi });
        }
        if (spec.popart != .none) std.debug.print("PopArt EMA: target μ={d:.3}, var={d:.3}, σ={d:.3} (n={d}); value μ={d:.3}, var={d:.3}, σ={d:.3} (n={d})\n", .{
            popart_state.mu,
            popart_state.variance(),
            popart_state.sigma(),
            popart_state.updates,
            popart_state.value_mu,
            popart_state.valueVariance(),
            popart_state.valueSigma(),
            popart_state.value_updates,
        });
        if (want_diag and !spec.staged) printDiag(&diag);
        if (spec.distill != .none) std.debug.print("distill: {d} teacher samples, {d} regression steps\n", .{ teachers.len, teachers.draws });
        if (spec.dump_io == .write) {
            const path = dump_path.?;
            stampPool(&dump, &net, train_seed, variant_label, train_games);
            try dump.save(init.io, init.gpa, path);
            std.debug.print("dump: {d} deep afterstates ({d} dropped) -> {s}\n", .{ dump.len, dump.dropped, path });
            dump.printPoolStats();
            if (opts.shallow_dump_record) if (env.shallow_path) |shallow_file| {
                const shallow = env.shallow.?;
                try shallow.saveShallow(init.io, init.gpa, shallow_file);
                std.debug.print("shallow dump: {d} checkpoints ({d} dropped) -> {s}\n", .{ shallow.shallow_count, shallow.shallow_dropped, shallow_file });
                shallow.printPoolStats();
            };
        }
        if (spec.staged) {
            try staged.saveFile(init.io, init.gpa, weights_path);
        } else if (is_tailhead) {
            try tail_head.saveFile(init.io, init.gpa, weights_path);
        } else {
            try nn.save(&net, init.io, weights_path);
            if (spec.popart != .none) try popart_state.save(init.io, popart_path.?);
        }
    }

    // `eval_games = 0` is "train only": the table below plays every row on every eval game, and one
    // `deep3`/iterative-deepening row can cost minutes, so a short training run must be able to skip it.
    if (eval_games == 0) return;
    opts = evaluationOptions(opts, extended_time);

    // Rows are all on by default; `rows` (arg 13) keeps the two a measurement needs
    // (0 = 1-ply, 2 = 2-ply) instead of paying for the 3-ply rows twice over. A stray token is a
    // command-line error, never a silent fallback to the full table.
    var row_selection: [all_rows.len]bool = @splat(true);
    if (row_spec) |rows_arg| {
        if (!std.mem.eql(u8, rows_arg, "-"))
            parseRows(&row_selection, rows_arg) catch {
                std.debug.print("error: rows must be a comma list of row indices (e.g. 0,2)\n{s}", .{usage});
                return;
            };
    }
    var results_buf: [all_rows.len]Eval = undefined;
    var result_count: usize = 0;
    for (all_rows, 0..) |row, k| {
        if (!row_selection[k]) continue;
        results_buf[result_count] = .{ .name = row.name, .spec = row.spec };
        result_count += 1;
    }
    const results = results_buf[0..result_count];
    const games = eval_games * seed_ranges;
    readEvalEnv(init, &env, games) catch |err| if (err == error.EnvStop) return else return err;
    const rung_starts: ?[]const core.Board = env.rung_starts;
    const rung_banked: ?[]const u32 = env.rung_banked;
    // One search per core already: splitting each move over four threads as well only oversubscribes
    // the box (#92), so the root pool is for the single-game path. An explicit
    // `GAME2048_ROOT_THREADS=1` still wins, so a measurement can turn the pool off for one game.
    if (games > 1) nn.root_pool_enabled = false;
    // `mstd` evaluates through the staged value, everything else through the single net — unless
    // the build asks for f32 weights, in which case the eval runs exactly what `solver.nnValue`
    // hands the shipped policies (`-Dnn-f32`). Measuring anything else would measure unused code.
    var net32: nn.Net32 = undefined;
    var tail_head32: nn.TailHead32 = undefined;
    // `GAME2048_ENSEMBLE=<comma list of weight files>` (#499): evaluate the *function ensemble*
    // (mean of the nets' f32 values) instead of the single weights file, so the 12 fine-tune
    // members can be compared against their weight soup. Eval only; never set by training paths.
    var ens_storage: [16]*const nn.Net32 = undefined;
    var ens_len: usize = 0;
    var ens_value: nn.Ens32 = .{ .nets = ens_storage[0..0] };
    if (init.environ_map.get("GAME2048_ENSEMBLE")) |list| {
        var ens_it = std.mem.splitScalar(u8, list, ',');
        while (ens_it.next()) |ens_path| {
            if (ens_path.len == 0) continue;
            if (ens_len >= ens_storage.len) {
                std.debug.print("GAME2048_ENSEMBLE takes at most {d} nets\n", .{ens_storage.len});
                std.process.exit(1);
            }
            var ens_src: nn.Net = undefined;
            nn.load(&ens_src, init.io, init.gpa, ens_path) catch {
                std.debug.print("error: cannot load ensemble net {s}\n", .{ens_path});
                std.process.exit(1);
            };
            const ens_f32 = try init.gpa.create(nn.Net32);
            ens_f32.* = nn.toF32(&ens_src);
            ens_storage[ens_len] = ens_f32;
            ens_len += 1;
        }
        if (ens_len > 0) ens_value = .{ .nets = ens_storage[0..ens_len] };
    }
    const eval_value: nn.Value = if (ens_len > 0)
        .{ .ens32 = &ens_value }
    else if (spec.staged)
        .{ .staged = staged }
    else if (is_tail_model) blk: {
        if (comptime nn.f32_weights) {
            tail_head32.initFrom(tail_head);
            break :blk .{ .tail_head32 = &tail_head32 };
        }
        break :blk .{ .tail_head = tail_head };
    } else if (comptime nn.f32_weights) blk: {
        net32 = nn.toF32(&net);
        // Two-cell first-layer LUT (#422): built once and left installed for every f32 leaf.
        const table = try nn.buildPairLut(init.arena.allocator(), &net32);
        nn.setPairLutTable(table, &net32);
        // `-Dnn-qleaf` evaluates the rows with the quantized leaf; GAME2048_EVAL_QLEAF=0 forces f32.
        const force_f32 = if (init.environ_map.get("GAME2048_EVAL_QLEAF")) |t| std.mem.eql(u8, t, "0") else false;
        if (qleaf.enabled and !force_f32) {
            const ql = try init.arena.allocator().create(qleaf.QuantLeaf);
            ql.* = try qleaf.QuantLeaf.init(init.arena.allocator(), &net32, qleaf.shipped_mode);
            const hook = try init.arena.allocator().create(nn.LeafHook);
            hook.* = .{ .ctx = @ptrCast(ql), .func = qleaf.hookForward };
            break :blk .{ .hook = hook };
        }
        break :blk .{ .f32 = &net32 };
    } else .{ .single = &net };
    if (spec.pair) |pair_kind| {
        try runPairPhase(.{
            .init = init,
            .args = args,
            .spec = spec,
            .kind = pair_kind,
            .variant = variant,
            .games = eval_games * seed_ranges,
            .eval_seed = eval_seed,
            .eval_value = eval_value,
            .net = &net,
            .net32 = if (comptime nn.f32_weights) &net32 else undefined,
            .opts = opts,
            .leaf_mode = leaf_mode,
            .extended_time = extended_time,
            .pair_legacy = env.pair_legacy,
            .pair_threads = env.pair_threads,
        });
        return;
    }
    const EvalCtx = struct { vfn: nn.Value, spec: EvalRowSpec, eval_seed: u64, opts: nn.Options, starts: ?[]const core.Board, banked: ?[]const u32, stop_at_tile: core.Tile };
    // Game i uses seed eval_seed + i (= eval_seed + range*eval_games + g); games run in parallel.
    const playGame = struct {
        fn f(c: EvalCtx, i: usize) nn.PlayResult {
            var prng = std.Random.DefaultPrng.init(c.eval_seed + i);
            return switch (c.spec) {
                .expectimax => |depth| blk: {
                    const b = solver.playPolicyOpts(prng.random(), .expectimax, depth, .{ .game_time_limit_ns = c.opts.game_time_limit_ns });
                    break :blk nn.PlayResult{ .score = b.score, .max_tile = b.max_tile, .moves = b.moves, .timed_out = b.timed_out };
                },
                .nn => |row| blk: {
                    var row_opts = evaluationOptions(row.opts, false);
                    row_opts.game_time_limit_ns = c.opts.game_time_limit_ns;
                    row_opts.stop_at_tile = c.stop_at_tile;
                    if (c.starts) |starts| row_opts.start_board = starts[i];
                    if (c.banked) |scores| row_opts.start_score = scores[i];
                    // `leaf` is eval-only: rows 2 and 4 take its omit-leaf option, and row 4
                    // keeps its TT-off baseline from the table.
                    if (row.leaf_override) row_opts.omit_leaf_reward = c.opts.omit_leaf_reward;
                    // Search-side env knobs (#501) apply to every eval row: `GAME2048_LEAF_SCALE`
                    // arrives in `c.opts.leaf_scale` (default 1 = bit-identical).
                    row_opts.leaf_scale = c.opts.leaf_scale;
                    break :blk nn.playValueOpts(c.vfn, prng.random(), row.mode, row_opts);
                },
            };
        }
    }.f;
    for (results) |*r| {
        r.range_scores = try init.arena.allocator().alloc(f64, seed_ranges);
        const res_all = try init.arena.allocator().alloc(nn.PlayResult, games);
        const start = std.Io.Clock.awake.now(init.io);
        parallel.map(nn.PlayResult, res_all, EvalCtx{ .vfn = eval_value, .spec = r.spec, .eval_seed = eval_seed, .opts = opts, .starts = rung_starts, .banked = rung_banked, .stop_at_tile = env.stop_at_tile }, playGame);
        var allow_extension = !extended_time;
        var has_timeout = false;
        for (res_all) |result| {
            if (!result.timed_out) continue;
            has_timeout = true;
            allow_extension = allow_extension and promisingTimeout(result.score, result.max_tile, extended_time);
        }
        if (has_timeout) return evalTimeLimitResults(r.name, res_all, opts.game_time_limit_ns.?, allow_extension, extended_time);
        if (env.stop_at_tile != 0) {
            var stopped: usize = 0;
            for (res_all) |result| {
                if (result.stopped_early) stopped += 1;
            }
            if (stopped > 0) std.debug.print("eval stop: {d}/{d} games ended when the board held {d} or more, so their score= and moves= are the values at that move (#418)\n", .{ stopped, res_all.len, env.stop_at_tile });
        }
        if (nn.trace_eval) {
            var buf: [224]u8 = undefined;
            for (res_all, 0..) |result, i| {
                const board = startBoard(r.spec, rung_starts, eval_seed, i);
                std.debug.print("{s}\n", .{traceLine(&buf, i, result, boardHash(board), core.maxTile(board))});
            }
        }
        stats.rangeTotals(nn.PlayResult, Eval, r, res_all, eval_games);
        r.elapsed_ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    }
    const last_seed = eval_seed + seed_ranges * eval_games - 1;
    std.debug.print("eval: games={d}/range ranges={d} seeds={d}..{d}\n", .{ eval_games, seed_ranges, eval_seed, last_seed });
    for (results) |r| {
        const st = stats.meanStderr(r.range_scores);
        // `avg score` is the mean over seed ranges (not the pooled average), which is exactly what
        // `avg_score` of the shared row holds. The reach counts are this runner's own tail.
        bench.printEvalRow(r.name, st.stderr, seed_ranges, .{
            .games = games,
            .avg_score = st.mean,
            .avg_moves = r.avg_moves,
            .best_tile = r.best_tile,
            .elapsed_ns = r.elapsed_ns,
            .reach_4096 = r.reach_4096,
            .reach_8192 = r.reach_8192,
            .reach_16384 = r.reach_16384,
            .dead_below_2048 = r.dead_below_2048,
        }, r.total_score, r.leaves);
        std.debug.print(" reach4096={d}/{d} reach8192={d}/{d} reach16384={d}/{d} dead<2048={d}/{d}\n", .{ r.reach_4096, games, r.reach_8192, games, r.reach_16384, games, r.dead_below_2048, games });
        if (r.node_probes > 0) {
            const probes: f64 = @floatFromInt(r.node_probes);
            std.debug.print(" nodeTT probes={d} hits={d} hit_rate={d:.1}%\n", .{ r.node_probes, r.node_hits, 100 * @as(f64, @floatFromInt(r.node_hits)) / probes });
        }
    }
}

test "a pair's seed depends on the seed and the pair index, not on a shared stream (#423)" {
    // The pre-#423 loop drew both seeds from one RNG in pair order, so pair i could only start after
    // pairs 0..i had finished: that is what kept `pairw` on one core.
    try std.testing.expectEqual(pairSeed(7, 3, 0), pairSeed(7, 3, 0));
    try std.testing.expect(pairSeed(7, 3, 0) != pairSeed(7, 4, 0));
    try std.testing.expect(pairSeed(7, 3, 0) != pairSeed(8, 3, 0));
    // B replays A's spawns, so its stream only seeds B's search and must still be a different one.
    try std.testing.expect(pairSeed(7, 3, 0) != pairSeed(7, 3, 1));
    // Pair 0 must not reuse the bare eval seed: it is also the training / eval stream.
    try std.testing.expect(pairSeed(0, 0, 0) != 0);
}

test "pairrow reads two eval row indices and maps row 17 to deep4 (#267)" {
    try std.testing.expectEqual(@as(?usize, 15), parsePairRow("15"));
    try std.testing.expectEqual(@as(?usize, 17), parsePairRow(" 17 "));
    try std.testing.expectEqual(@as(?usize, null), parsePairRow("deep4"));
    try std.testing.expectEqual(@as(?usize, null), parsePairRow(null));
    try std.testing.expectEqual(nn.Mode.deep3, all_rows[15].spec.nn.mode);
    try std.testing.expectEqual(nn.Mode.deep4, all_rows[17].spec.nn.mode);
    try std.testing.expectEqual(@as(?bool, true), all_rows[17].spec.nn.opts.node_tt);
    try std.testing.expectEqual(@as(u8, 2), all_rows[3].spec.expectimax);
}

test "high spawn-cut rows 18 and 19 keep the default row 15 path (#281)" {
    try std.testing.expectEqual(nn.Mode.deep3, all_rows[15].spec.nn.mode);
    try std.testing.expectEqual(@as(?f64, null), all_rows[15].spec.nn.opts.cutoff);
    try std.testing.expectEqual(nn.Mode.deep3, all_rows[18].spec.nn.mode);
    try std.testing.expectEqual(@as(?f64, 0.02), all_rows[18].spec.nn.opts.cutoff);
    try std.testing.expectEqual(@as(?bool, true), all_rows[18].spec.nn.opts.node_tt);
    try std.testing.expectEqual(nn.Mode.deep3, all_rows[19].spec.nn.mode);
    try std.testing.expectEqual(@as(?f64, 0.05), all_rows[19].spec.nn.opts.cutoff);
    try std.testing.expectEqual(@as(?bool, true), all_rows[19].spec.nn.opts.node_tt);
}

test "recovered cut branch row 20 stays the default deep3 path (#261)" {
    try std.testing.expectEqual(nn.Mode.deep3_recover, all_rows[20].spec.nn.mode);
    try std.testing.expectEqual(@as(?f64, null), all_rows[20].spec.nn.opts.cutoff);
}

test "eval row table is the single row source (#310)" {
    try std.testing.expectEqual(@as(usize, 78), all_rows.len);
    try std.testing.expectEqualStrings("nn 1-ply", all_rows[0].name);
    try std.testing.expectEqualStrings("nn 3-ply + node TT default (#266)", all_rows[15].name);
    try std.testing.expectEqualStrings("nn 3-ply cut branches recovered 1 ply shallow (#261)", all_rows[20].name);
    try std.testing.expectEqualStrings("nn 4-ply spawn sample 2, full last spawn layer (#320)", all_rows[25].name);
    try std.testing.expectEqualStrings("nn phase h5, 5-ply at 2 empties (#137)", all_rows[29].name);
    try std.testing.expectEqualStrings("nn phase h4 full width at 2 empties (#137)", all_rows[30].name);
    try std.testing.expectEqualStrings("nn phase h4 endgame cut 3e-3 (#137)", all_rows[31].name);
    try std.testing.expectEqualStrings("nn phase h4 endgame cut 3e-2 (#137)", all_rows[32].name);
    try std.testing.expectEqualStrings("nn phase h4 + corner weight 1 (#379)", all_rows[33].name);
    try std.testing.expectEqualStrings("nn phase h4 + corner weight 3 (#379)", all_rows[34].name);
    try std.testing.expectEqualStrings("nn 2-ply + corner weight 0.03 (#379)", all_rows[35].name);
    try std.testing.expectEqualStrings("nn 2-ply + corner weight 0.1 (#379)", all_rows[36].name);
    try std.testing.expectEqualStrings("nn 2-ply + corner weight 0.3 (#379)", all_rows[37].name);
    try std.testing.expectEqualStrings("nn phase h4 + corner weight 0.03 (#379)", all_rows[38].name);
    try std.testing.expectEqualStrings("nn phase h4 + corner weight 0.1 (#379)", all_rows[39].name);
    try std.testing.expectEqualStrings("nn phase h4 + corner weight 0.3 (#379)", all_rows[40].name);
    try std.testing.expectEqualStrings("nn phase h4 wide, 4-ply from 3 empties (#142)", all_rows[41].name);
    try std.testing.expectEqualStrings("nn phase h5 narrow, 5-ply at 1 empty (#144)", all_rows[42].name);
    try std.testing.expectEqualStrings("nn phase h5 zero, 5-ply only on a full board (#144)", all_rows[43].name);
    try std.testing.expectEqualStrings("nn phase h4 + ladder 0.02 (#152)", all_rows[44].name);
    try std.testing.expectEqualStrings("nn phase h4 + ladder 0.05 (#152)", all_rows[45].name);
    try std.testing.expectEqualStrings("nn phase h4 + snake rerank 0.2 (#152)", all_rows[46].name);
    try std.testing.expectEqualStrings("nn phase h4 + snake rerank 0.5 (#152)", all_rows[47].name);
    try std.testing.expectEqualStrings("nn phase h4 + post-8192 snake rerank 0.2 (#391)", all_rows[57].name);
    try std.testing.expectEqual(@as(core.Tile, 8192), all_rows[57].spec.nn.opts.rerank.?.min_max_tile);
    try std.testing.expectEqualStrings("nn phase h4 + mass cutoff 0.05 (#433)", all_rows[58].name);
    try std.testing.expectEqualStrings("nn 2-ply + end 3-ply (#501)", all_rows[59].name);
    try std.testing.expectEqual(@as(u8, 0), @as(u8, switch (all_rows[59].spec) {
        .nn => |r| @backingInt(r.mode),
        else => unreachable,
    }) - @as(u8, @backingInt(nn.Mode.phase_e3)));
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply (#501)", all_rows[60].name);
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply wide (#501)", all_rows[64].name);
    try std.testing.expectEqual(nn.Mode.phase_e4w, all_rows[64].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply full width (#501)", all_rows[65].name);
    try std.testing.expectEqual(nn.Mode.phase_e4f, all_rows[65].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply cut 3e-2 (#501)", all_rows[66].name);
    try std.testing.expectEqual(nn.Mode.phase_e4c30, all_rows[66].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply cut 3e-3 (#501)", all_rows[67].name);
    try std.testing.expectEqual(nn.Mode.phase_e4c3, all_rows[67].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 2-ply + end 4-ply, 5-ply at 1 empty (#501)", all_rows[68].name);
    try std.testing.expectEqual(nn.Mode.phase_e5n, all_rows[68].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 2-ply + end 5-ply (#501)", all_rows[69].name);
    try std.testing.expectEqual(nn.Mode.phase_e5, all_rows[69].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 3-ply full width + end 4-ply (#new)", all_rows[70].name);
    try std.testing.expectEqual(nn.Mode.phase_e4_3f, all_rows[70].spec.nn.mode);
    try std.testing.expectEqualStrings("nn 3-ply cut 3e-3 + end 4-ply (#new)", all_rows[71].name);
    try std.testing.expectEqual(nn.Mode.phase_e4_3t, all_rows[71].spec.nn.mode);
    try std.testing.expectEqual(nn.Mode.top2_e1, all_rows[72].spec.nn.mode);
    try std.testing.expectEqual(nn.Mode.top2_mid3, all_rows[73].spec.nn.mode);
    try std.testing.expectEqual(nn.Mode.phase_h4_mass, all_rows[58].spec.nn.mode);
}

test "spawn-sample rows 21..26 only change the sample (#320)" {
    for ([_]usize{ 2, 3, 4, 6 }, 0..) |sample, i| {
        const row = all_rows[21 + i].spec.nn;
        try std.testing.expectEqual(nn.Mode.deep4, row.mode);
        try std.testing.expectEqual(@as(?usize, sample), row.opts.sample);
        try std.testing.expectEqual(@as(u8, 1), row.opts.sample_min_depth);
        // the cut and the node table are the ones `deep4` already uses
        try std.testing.expectEqual(@as(?f64, null), row.opts.cutoff);
        try std.testing.expectEqual(@as(?bool, null), row.opts.node_tt);
    }
    // rows 25/26 spend the same budget on the two deepest layers and keep the last spawn layer exact
    for ([_]usize{ 2, 3 }, 0..) |sample, i| {
        const row = all_rows[25 + i].spec.nn;
        try std.testing.expectEqual(nn.Mode.deep4, row.mode);
        try std.testing.expectEqual(@as(?usize, sample), row.opts.sample);
        try std.testing.expectEqual(@as(u8, 2), row.opts.sample_min_depth);
    }
}

test "stratified rows select complete spawn cells (#353)" {
    for ([_]usize{ 1, 2 }, 0..) |cells, i| {
        const row = all_rows[27 + i].spec.nn;
        try std.testing.expectEqual(nn.Mode.deep4, row.mode);
        try std.testing.expectEqual(cells, row.opts.stratified_cells);
    }
}

test "leaf keeps its omit-leaf override on rows 2 and 4 (#260)" {
    try std.testing.expect(all_rows[2].spec.nn.leaf_override);
    try std.testing.expect(all_rows[4].spec.nn.leaf_override);
    try std.testing.expectEqual(@as(?bool, false), all_rows[4].spec.nn.opts.node_tt);
}

test "usage text lists the pairrow variant (#267)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "pairrow") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "15") != null);
}

test "train seed argument (position 9) is optional and defaults to 1" {
    const no_args = [_][]const u8{"nn"};
    try std.testing.expectEqual(@as(u64, 1), try cli.argOr(u64, &no_args, 9, default_train_seed));
    const nine_args = [_][]const u8{ "nn", "0", "20", "2000", "0.003", "-", "base", "30", "x.bin" };
    try std.testing.expectEqual(@as(u64, 1), try cli.argOr(u64, &nine_args, 9, default_train_seed));
    const with_seed = [_][]const u8{ "nn", "0", "20", "2000", "0.003", "-", "base", "30", "x.bin", "3" };
    try std.testing.expectEqual(@as(u64, 3), try cli.argOr(u64, &with_seed, 9, default_train_seed));
    try std.testing.expectError(error.InvalidCharacter, cli.argOr(u64, &[_][]const u8{ "nn", "0", "20", "2000", "0.003", "-", "base", "30", "x.bin", "x" }, 9, default_train_seed));
}

/// `mstd` keeps seven nets, so the divergence check has to look at every stage.
fn stagedFinite(staged: *const nn.Staged) bool {
    for (0..nn.stage_count) |k| {
        if (!nn.weightsFinite(&staged.nets[k])) return false;
    }
    return true;
}

fn tailHeadFinite(tail: *const nn.TailHead) bool {
    if (!nn.weightsFinite(&tail.base) or !std.math.isFinite(tail.terminal_b3) or @abs(tail.terminal_b3) > 1e6) return false;
    for (tail.terminal_w3) |w| if (!std.math.isFinite(w) or @abs(w) > 1e6) return false;
    return true;
}

/// Stop before the checkpoint write: a diverged run must leave the last good weights file in place.
fn diverged(done: usize, total: usize, weights_path: []const u8) error{Diverged} {
    std.debug.print("diverged at {d}/{d} games (non-finite or |w| > 1e6), not saving {s}\n", .{ done, total, weights_path });
    return error.Diverged;
}

fn evalTimeLimit(row: []const u8, game: usize, result: nn.PlayResult, extended: bool) error{EvalGameTimeLimit} {
    printEvalTimeout(row, game, result, extended, promisingTimeout(result.score, result.max_tile, extended));
    return error.EvalGameTimeLimit;
}

fn evalTimeLimitResults(row: []const u8, results: []const nn.PlayResult, limit_ns: u64, allow_extension: bool, extended: bool) error{EvalGameTimeLimit} {
    for (results, 0..) |result, game| {
        if (result.timed_out) {
            std.debug.print("eval {s} game {d}: partial score={d} moves={d} max_tile={d}\n", .{ row, game, result.score, result.moves, result.max_tile });
        }
    }
    const disposition = if (extended) "inconclusive-close" else if (allow_extension) "extend-once" else "no-go-close";
    std.debug.print("eval {s}: {d:.1}min time cap, {s}, discarding this evaluation run\n", .{
        row, @as(f64, @floatFromInt(limit_ns)) / std.time.ns_per_min, disposition,
    });
    return error.EvalGameTimeLimit;
}

fn printEvalTimeout(row: []const u8, game: usize, result: nn.PlayResult, extended: bool, allow_extension: bool) void {
    const disposition = if (extended) "inconclusive-close" else if (allow_extension) "extend-once" else "no-go-close";
    std.debug.print("eval {s} game {d}: {d:.1}min cap, partial score={d} moves={d} max_tile={d}, {s}, discarding this evaluation run\n", .{
        row, game, @as(f64, @floatFromInt(gameTimeLimitNs(.evaluate, extended))) / std.time.ns_per_min, result.score, result.moves, result.max_tile, disposition,
    });
}

/// (#336) Do not save a non-terminal game, even when its partial score is high. The one explicit
/// extension is a second attempt, not evidence that the interrupted attempt completed.
fn gameTimeLimit(done: usize, total: usize, result: anytype, limit_ns: u64, extended: bool, weights_path: []const u8) error{GameTimeLimit} {
    const extend = promisingTimeout(result.score, result.max_tile, extended);
    const disposition = if (extended) "inconclusive-close" else if (extend) "extend-once" else "no-go-close";
    std.debug.print("game {d}/{d} hit the {d:.1}s time cap at {d} moves (partial score={d}, max_tile={d}), {s}, not saving {s}\n", .{
        done, total, @as(f64, @floatFromInt(limit_ns)) / std.time.ns_per_s, result.moves, result.score, result.max_tile, disposition, weights_path,
    });
    return error.GameTimeLimit;
}

/// Same policy for a game that hit the move cap: report which game and how many moves, then
/// stop without overwriting the last good checkpoint. The game is pathological, not a result to keep.
fn moveCap(done: usize, total: usize, moves: u32, cap: u32, weights_path: []const u8) error{MoveCap} {
    std.debug.print("game {d}/{d} hit the {d}-move cap at {d} moves, stopping the run and not saving {s}\n", .{ done, total, cap, moves, weights_path });
    return error.MoveCap;
}

/// Test-only replica of the serial training setup in `main` (init + game RNG both from the seed).
fn trainSeedWeights(seed: u64, games: usize) nn.Net {
    var init_rng = std.Random.DefaultPrng.init(seed);
    var net = nn.Net.init(init_rng.random());
    var rng = std.Random.DefaultPrng.init(seed);
    for (0..games) |_| _ = nn.trainGame(&net, rng.random(), 0.003, null);
    return net;
}

test "omitted train seed trains seed 1 and matches the recorded checksum" {
    const no_args = [_][]const u8{"nn"};
    const net_default = trainSeedWeights(try cli.argOr(u64, &no_args, 9, default_train_seed), 5);
    const net_seed1 = trainSeedWeights(1, 5);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net_seed1), std.mem.asBytes(&net_default));
    // SIMD changes floating-point association by one ulp, so each arithmetic recipe has its own
    // checksum. Both values still preserve the trained-model policy and score checks.
    const checksum: u32 = if (nn.simd_enabled) 3714459324 else 616332970;
    try std.testing.expectEqual(checksum, std.hash.Crc32.hash(std.mem.asBytes(&net_default)));
}

test "different train seeds produce different weights" {
    const net1 = trainSeedWeights(1, 5);
    const net2 = trainSeedWeights(2, 5);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&net1), std.mem.asBytes(&net2)));
}

test "resume starts from the saved weights file instead of a random init" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const path = "/tmp/nn_resume_test.bin";

    var init_rng = std.Random.DefaultPrng.init(7);
    const saved = nn.Net.init(init_rng.random());
    try nn.save(&saved, io, path);

    // resume: the net comes out of weights_path byte-for-byte, before any update
    var resumed: nn.Net = undefined;
    try std.testing.expect(try startNet(&resumed, io, std.testing.allocator, 5, true, 7, path));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&resumed));

    // default: train_games > 0 without resume still starts from a random init (seed 99, so it must differ)
    var fresh: nn.Net = undefined;
    try std.testing.expect(!try startNet(&fresh, io, std.testing.allocator, 5, false, 99, path));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&saved), std.mem.asBytes(&fresh)));
}

test "pairleaf accepts deep and deep3 and defaults to deep (#260)" {
    try std.testing.expectEqual(nn.Mode.deep, parsePairLeafMode(null).?);
    try std.testing.expectEqual(nn.Mode.deep, parsePairLeafMode("deep").?);
    try std.testing.expectEqual(nn.Mode.deep3, parsePairLeafMode("deep3").?);
    try std.testing.expectEqual(@as(?nn.Mode, null), parsePairLeafMode("greedy"));
}

test "usage text lists the leaf-reward evaluation modes (#260)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "pairleaf      (#260)") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "leaf          (#260)") != null);
}

test "usage text lists the resume variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "resume  (#66") != null);
}

test "usage text lists both PopArt variants and the raw-weight sidecar (#289)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "popart  (#289") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "popartresume (#289") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "<weights_path>.popart") != null);
}

test "fresh PopArt mode requires training while resume mode can evaluate (#289)" {
    try std.testing.expect(!popartModeAllowed(true, false, 0));
    try std.testing.expect(popartModeAllowed(true, false, 1));
    try std.testing.expect(popartModeAllowed(true, true, 0));
    try std.testing.expect(popartModeAllowed(false, false, 0));
}

test "training cannot overwrite the shipped net without an explicit opt-in (#452)" {
    const cwd = "/repo";
    const a = std.testing.allocator;
    // a short command line leaves weights_path at its default, and the same file written through
    // `./`, a `..` segment or an absolute path of this tree
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, default_weights_path, false)));
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "./ai/solver/nn_weights.bin", false)));
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "ai/solver/../solver/nn_weights.bin", false)));
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "/repo/ai/solver/nn_weights.bin", false)));
    // a shipped basename outside this tree, e.g. an absolute path into another checkout
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "/other/repo/ai/solver/nn_weights.bin", false)));
    try std.testing.expect(!(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "/tmp/NN_WEIGHTS.BIN", false)));
    // eval only never writes, and a candidate path trains
    try std.testing.expect(try shippedWeightsWriteAllowed(a, cwd, 0, default_weights_path, false));
    try std.testing.expect(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "/tmp/cand.bin", false));
    try std.testing.expect(try shippedWeightsWriteAllowed(a, cwd, default_train_games, "candidate.bin", false));
    try std.testing.expect(try shippedWeightsWriteAllowed(a, cwd, default_train_games, default_weights_path, true));
}

test "usage text documents the shipped-write opt-in (#452)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_ALLOW_SHIPPED_WRITE") != null);
}

test "usage text lists the nstep variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "nstep   (#84") != null);
}

test "usage text lists the death variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "death   (#101") != null);
}

test "par flag is off without arg 10 and on with the literal par" {
    const ten_args = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "sym", "30", "x.bin", "3" };
    try std.testing.expect(!try parseParFlag(&ten_args));
    const eleven_args = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "sym", "30", "x.bin", "3", "par" };
    try std.testing.expect(try parseParFlag(&eleven_args));
    const typo = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "sym", "30", "x.bin", "3", "pa" };
    try std.testing.expectError(error.InvalidParFlag, parseParFlag(&typo));
    // "-" is the explicit "no par" placeholder that uses to reach the dump path
    const dash = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "dump", "30", "x.bin", "3", "-", "x.dmp" };
    try std.testing.expect(!try parseParFlag(&dash));
}

test "parallel training batch size honors the configured cap" {
    const old = nn.train_batch_size_limit;
    defer nn.train_batch_size_limit = old;
    nn.train_batch_size_limit = 4;
    try std.testing.expect(nn.trainBatchSize() <= 4);
    try std.testing.expect(nn.trainBatchSize() >= 1);
}

test "omitted batch_scale is the sqrt rule, '-' is the old mean (#203)" {
    const omitted = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "base", "30", "x.bin", "3", "par", "-" };
    try std.testing.expectEqual(defaultBatchScale(), try parseBatchScale(&omitted));
    // The rule itself is checked at a fixed batch size; trainBatchSize is host-dependent, so the
    // default is then checked against whatever this machine reports.
    try std.testing.expectApproxEqAbs(@as(f64, 2.8284271247461903), batchScaleFor(8), 1e-12);
    try std.testing.expectEqual(batchScaleFor(nn.trainBatchSize()), defaultBatchScale());
    const dash = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "base", "30", "x.bin", "3", "par", "-", "-" };
    try std.testing.expectEqual(@as(f64, 1), try parseBatchScale(&dash));
    const explicit = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "base", "30", "x.bin", "3", "par", "-", "2.8284" };
    try std.testing.expectEqual(@as(f64, 2.8284), try parseBatchScale(&explicit));
    const typo = [_][]const u8{ "nn", "2000", "20", "2000", "0.003", "-", "base", "30", "x.bin", "3", "par", "-", "two" };
    try std.testing.expectError(error.InvalidBatchScale, parseBatchScale(&typo));
}

test "clamp variant reads its TD target ceiling from the row-spec slot (#234)" {
    const omitted = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clamp", "30", "x.bin", "3", "par" };
    try std.testing.expectEqual(@as(f64, 200), try parseClamp(&omitted));
    const dash = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clamp", "30", "x.bin", "3", "par", "-", "-", "-" };
    try std.testing.expectEqual(@as(f64, 200), try parseClamp(&dash));
    const explicit = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clamp", "30", "x.bin", "3", "par", "-", "2.8284", "50" };
    try std.testing.expectEqual(@as(f64, 50), try parseClamp(&explicit));
    const zero = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clamp", "30", "x.bin", "3", "par", "-", "-", "0" };
    try std.testing.expectError(error.InvalidClamp, parseClamp(&zero));
}

test "clip variant reads its step ceiling and mode from args 13 and 14 (#246)" {
    const omitted = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clip", "30", "x.bin", "3", "par" };
    try std.testing.expectEqual(default_clip_cap, try parseStepCap(&omitted));
    try std.testing.expectEqual(ClipMode.norm, try parseClipMode(&omitted));
    // the ceiling of a step is much smaller than the unit norm a batch delta is capped to
    const step = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clip", "30", "x.bin", "3", "par", "-", "2.8284", "0.001", "step" };
    try std.testing.expectEqual(@as(f64, 0.001), try parseStepCap(&step));
    try std.testing.expectEqual(ClipMode.step, try parseClipMode(&step));
    const dash = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clip", "30", "x.bin", "3", "par", "-", "-", "-", "-" };
    try std.testing.expectEqual(default_clip_cap, try parseStepCap(&dash));
    try std.testing.expectEqual(ClipMode.norm, try parseClipMode(&dash));
    const zero = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clip", "30", "x.bin", "3", "par", "-", "-", "0" };
    try std.testing.expectError(error.InvalidStepCap, parseStepCap(&zero));
    const typo = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "clip", "30", "x.bin", "3", "par", "-", "-", "1", "l2" };
    try std.testing.expectError(error.InvalidClipMode, parseClipMode(&typo));
}

test "usage text lists the clip variant and its mode slot (#246)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "clip    (#246") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "`norm` (default)") != null);
}

test "tnet sync interval defaults to 100 and rejects zero (#262)" {
    const omitted = [_][]const u8{ "nn", "2000", "0", "1", "0.003", "-", "tnet", "30", "/tmp/w.bin", "1", "par" };
    try std.testing.expectEqual(default_target_every, try parseTargetEvery(&omitted));
    const dash = [_][]const u8{ "nn", "2000", "0", "1", "0.003", "-", "tnet", "30", "/tmp/w.bin", "1", "par", "-", "-", "-" };
    try std.testing.expectEqual(default_target_every, try parseTargetEvery(&dash));
    const thousand = [_][]const u8{ "nn", "2000", "0", "1", "0.003", "-", "tnet", "30", "/tmp/w.bin", "1", "par", "-", "-", "1000" };
    try std.testing.expectEqual(@as(usize, 1000), try parseTargetEvery(&thousand));
    const zero = [_][]const u8{ "nn", "2000", "0", "1", "0.003", "-", "tnet", "30", "/tmp/w.bin", "1", "par", "-", "-", "0" };
    try std.testing.expectError(error.InvalidTargetEvery, parseTargetEvery(&zero));
}

test "frozen target snapshot refreshes only on the interval (#262)" {
    var live = std.mem.zeroes(nn.Net);
    var next = live;
    next.b3 = 1;
    var sync = TargetSync.init(&live, 2);
    try std.testing.expectEqual(@as(f64, 0), sync.net.b3);
    sync.afterBatch(&next);
    // between refreshes the snapshot must not chase the live net
    try std.testing.expectEqual(@as(f64, 0), sync.net.b3);
    sync.afterBatch(&next);
    try std.testing.expectEqual(@as(f64, 1), sync.net.b3);
    // a change inside the next interval is invisible until its end
    next.b3 = 2;
    sync.afterBatch(&next);
    try std.testing.expectEqual(@as(f64, 1), sync.net.b3);
    sync.afterBatch(&next);
    try std.testing.expectEqual(@as(f64, 2), sync.net.b3);
}

test "usage text lists the frozen target variant and its sync slot (#262)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "tnet    (#262") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "sync interval") != null);
}

test "rows argument keeps the listed eval rows and rejects junk (#203)" {
    var sel: [15]bool = @splat(true);
    try parseRows(&sel, "0, 2");
    try std.testing.expect(sel[0] and sel[2]);
    try std.testing.expect(!sel[1] and !sel[3] and !sel[14]);
    try std.testing.expectError(error.InvalidRow, parseRows(&sel, "0,2,x"));
    try std.testing.expectError(error.InvalidRow, parseRows(&sel, "15"));
}

test "usage text documents the par flag for stateless variants" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "#99") != null);
}

test "usage text lists the symbatch variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "symbatch (#98") != null);
}

test "usage text lists the rsym variant (#271)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "rsym    (#271") != null);
}

test "usage text lists the rtgt variant (#273)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "rtgt    (#273") != null);
}

test "par is refused for the global-feature build (#226, re-measured in #129)" {
    // the default build has no features, so the guard is a no-op there; a `-Dfeat` build must refuse
    try std.testing.expectEqual(nn.feature_count != 0, !parSupported(.{}, false));
}

test "usage text lists the exploration variants (#224)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "explore (#224") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "open8   (#224") != null);
}

test "usage text lists the restart variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "restart (#159") != null);
}

test "usage text lists the dump variant and its dump_path slot" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "dump    (#159") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "[dump_path]") != null);
}

test "a pool nn_main records reads back with the run that wrote it (#416)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/pool.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var board: core.Board = @splat(@splat(2));
    board[0][0] = 4096;
    board[3][3] = 0;
    var dump: nn.Dump = .{};
    dump.offer(board, 0);

    var prng = std.Random.DefaultPrng.init(11);
    const net = nn.Net.init(prng.random());
    stampPool(&dump, &net, 7, "riskdump", 5000);
    try dump.save(io, std.testing.allocator, path);

    var loaded: nn.Dump = .{};
    try loaded.load(io, std.testing.allocator, path);
    const record = loaded.provenance.?;
    try std.testing.expectEqual(nn.weightsHash(&net), record.weights_hash);
    try std.testing.expectEqual(@as(u64, 7), record.train_seed);
    try std.testing.expectEqual(@as(u64, 5000), record.games);
    try std.testing.expectEqualStrings("riskdump", std.mem.sliceTo(&record.variant, 0));
    try std.testing.expectEqual(board, loaded.boardAt(0));
}

test "usage text lists the mstd variant" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "mstd    (#107") != null);
}

test "usage text lists the aligned 2-ply variants (#158)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "t2      (#158") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "p2      (#158") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "tp2     (#158") != null);
}

test "usage text lists the distillation variants (#167)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "d2      (#167") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "d3      (#167") != null);
}

test "par is refused for the priority buffer, the staged net and the teacher variants (#158, #228)" {
    var pr: nn.Priority = .{};
    // heap, because `Teachers` is ~40 MB
    const teachers = try std.testing.allocator.create(nn.Teachers);
    defer std.testing.allocator.destroy(teachers);
    try std.testing.expect(parSupported(.{}, false));
    try std.testing.expect(parSupported(.{ .symmetry = true, .replay_k = 30 }, false));
    // : rsym is one per-move update with a random input orientation, stateless like base
    try std.testing.expect(parSupported(.{ .rsym = true }, false));
    // : rtgt is still one per-move update, with the same random orientation on both sides
    try std.testing.expect(parSupported(.{ .rtgt = true }, false));
    try std.testing.expect(!parSupported(.{}, true));
    try std.testing.expect(!parSupported(.{ .priority = &pr }, false));
    // : t2/p2/tp2 are plain per-move runs (the value cache is thread-local and cleared per move),
    // so they batch like base
    try std.testing.expect(parSupported(.{ .target = .search2 }, false));
    try std.testing.expect(parSupported(.{ .selfplay = .deep2 }, false));
    try std.testing.expect(parSupported(.{ .target = .search2, .selfplay = .deep2 }, false));
    // : the teacher search is the whole cost, so a batch would only multiply it
    try std.testing.expect(!parSupported(.{ .teacher = .deep }, false));
    try std.testing.expect(!parSupported(.{ .teacher = .deep3 }, false));
    // `dist` is read-only, but batched it loses ~30,000 points over 20,000 games.
    try std.testing.expect(!parSupported(.{ .distill = teachers, .distill_every = 8 }, false));
    // : the expected-spawn target is stateless per game, so `expspawn` batches like base
    try std.testing.expect(parSupported(.{ .expected_spawn = true }, false));
}

test "tailhead training requires distinct candidate and base paths" {
    const cwd = "/tmp/game2048-test";
    try std.testing.expect(!try tailHeadTrainingPathAllowed(std.testing.allocator, cwd, 1, default_weights_path, default_weights_path));
    try std.testing.expect(!try tailHeadTrainingPathAllowed(std.testing.allocator, cwd, 1, "/tmp/nn_weights.bin", default_weights_path));
    try std.testing.expect(try tailHeadTrainingPathAllowed(std.testing.allocator, cwd, 1, "/tmp/tail-head.bin", default_weights_path));
    try std.testing.expect(try tailHeadTrainingPathAllowed(std.testing.allocator, cwd, 0, default_weights_path, default_weights_path));
}

test "mstd starts from the staged weights file on eval and from 7 random nets otherwise" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/mstd.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var prng = std.Random.DefaultPrng.init(41);
    const saved = try std.testing.allocator.create(nn.Staged);
    defer std.testing.allocator.destroy(saved);
    nn.Staged.initInto(saved, prng.random());
    try saved.saveFile(io, std.testing.allocator, path);

    // eval-only (train_games 0) and resume load the staged file byte for byte
    const resumed = try std.testing.allocator.create(nn.Staged);
    defer std.testing.allocator.destroy(resumed);
    try std.testing.expect(try startStaged(resumed, io, std.testing.allocator, 0, 41, path));
    for (saved.nets, resumed.nets) |a, b| try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));

    // training without resume starts from a random init (seed 99, so it must differ)
    const fresh = try std.testing.allocator.create(nn.Staged);
    defer std.testing.allocator.destroy(fresh);
    try std.testing.expect(!try startStaged(fresh, io, std.testing.allocator, 5, 99, path));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&saved.nets), std.mem.asBytes(&fresh.nets)));
}

test "teacher mix parses the divisor and the teacher rate divides the TD rate (#207)" {
    const mix = try parseDistillMix(&.{ "nn", "0", "0", "9000", "0.0003", "1", "dist", "30", "w", "1", "-", "t.tch", "4", "3" });
    try std.testing.expectEqual(@as(u32, 4), mix.every);
    try std.testing.expectApproxEqAbs(@as(f64, 3), mix.div, 1e-12);
    // the teacher step is `learning_rate / div`, never `1 / div` (the code passed 0.1 to `train`)
    try std.testing.expectApproxEqRel(@as(f64, 1e-4), distillRate(3e-4, 3), 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 3e-5), distillRate(3e-4, 10), 1e-12);
    // divisor 0 / "-" keeps the teacher step at the TD rate (0 = "same as TD" in nn.Options)
    try std.testing.expectEqual(@as(f64, 0), distillRate(3e-4, 0));
    try std.testing.expectError(error.InvalidDistillLr, parseDistillMix(&.{ "nn", "0", "0", "9000", "0.0003", "1", "dist", "30", "w", "1", "-", "t.tch", "4", "-1" }));
}

test "teacher mode is deep3 by default and h4 on request (#207)" {
    try std.testing.expectEqual(nn.Mode.deep3, try parseTeacherMode(&.{"nn"}));
    try std.testing.expectEqual(nn.Mode.deep3, try parseTeacherMode(&.{ "nn", "0", "0", "9000", "0.0003", "1", "tch", "30", "w", "1", "-", "d.dmp" }));
    try std.testing.expectEqual(nn.Mode.deep3, try parseTeacherMode(&.{ "nn", "0", "0", "9000", "0.0003", "1", "tch", "30", "w", "1", "-", "d.dmp", "-" }));
    try std.testing.expectEqual(nn.Mode.phase_h4, try parseTeacherMode(&.{ "nn", "0", "0", "9000", "0.0003", "1", "tch", "30", "w", "1", "-", "d.dmp", "h4" }));
    try std.testing.expectEqual(nn.Mode.deep, try parseTeacherMode(&.{ "nn", "0", "0", "9000", "0.0003", "1", "tch", "30", "w", "1", "-", "d.dmp", "deep" }));
    try std.testing.expectError(error.InvalidTeacherMode, parseTeacherMode(&.{ "nn", "0", "0", "9000", "0.0003", "1", "tch", "30", "w", "1", "-", "d.dmp", "h5" }));
}

test "usage says no arguments must not retrain the shipped weights (#207)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "must not retrain") != null);
}

test "usage text lists the tchadd variant (#207)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "tchadd  (#207") != null);
}

test "usage text lists the expected-spawn variant (#321)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "expspawn (#321") != null);
}

test "shape variant reads its coefficient from the row-spec slot (#277)" {
    const omitted = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par" };
    try std.testing.expectEqual(@as(f64, 1), try parseShapeC(&omitted));
    const dash = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "-" };
    try std.testing.expectEqual(@as(f64, 1), try parseShapeC(&dash));
    const explicit = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "0.5" };
    try std.testing.expectEqual(@as(f64, 0.5), try parseShapeC(&explicit));
    // negative potential shaping is still potential-based shaping
    const negative = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "-0.25" };
    try std.testing.expectEqual(@as(f64, -0.25), try parseShapeC(&negative));
    const zero = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "0" };
    try std.testing.expectError(error.InvalidShapeC, parseShapeC(&zero));
    const infinite = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "inf" };
    try std.testing.expectError(error.InvalidShapeC, parseShapeC(&infinite));
    const typo = [_][]const u8{ "nn", "2000", "0", "2000", "0.003", "-", "shape", "30", "x.bin", "3", "par", "-", "-", "two" };
    try std.testing.expectError(error.InvalidShapeC, parseShapeC(&typo));
}

test "usage text lists the shape variant and its coefficient slot (#277)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "shape   (#277") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "empty-cell potential") != null);
}

test "one extended deadline is explicit and bounded (#336)" {
    try std.testing.expectEqual(@as(u64, 60 * std.time.ns_per_s), gameTimeLimitNs(.train, false));
    try std.testing.expectEqual(@as(u64, 300 * std.time.ns_per_s), gameTimeLimitNs(.train, true));
    try std.testing.expectEqual(@as(u64, 30 * std.time.ns_per_min), gameTimeLimitNs(.evaluate, false));
    try std.testing.expectEqual(@as(u64, 120 * std.time.ns_per_min), gameTimeLimitNs(.evaluate, true));

    const base = parseVariantName("base+xtime").?;
    try std.testing.expectEqual(Variant.base, base.spec.variant);
    try std.testing.expect(base.extended_time);
    try std.testing.expect(parseVariantName("base+xtime+xtime") == null);
    try std.testing.expect(parseVariantName("xtime") == null);
}

test "only a promising first timeout may use the extension (#336)" {
    try std.testing.expect(promisingTimeout(100_000, 128, false));
    try std.testing.expect(promisingTimeout(99_999, 8192, false));
    try std.testing.expect(!promisingTimeout(99_999, 4096, false));
    try std.testing.expect(!promisingTimeout(1_000_000, 16384, true));
}

test "variant table lists every accepted variant name once (#314)" {
    const names = [_][]const u8{
        "base",     "backward",     "replay",    "tnet",      "priority",  "midgame",   "midmix",    "sym",
        "symlam",   "symbatch",     "rsym",      "rtgt",      "td1t",      "explore",   "explore20", "open8",
        "nstep",    "death",        "t2",        "p2",        "tp2",       "d2",        "d3",        "dumpp2",
        "tch",      "tchadd",       "dist",      "dson",      "oi",        "oi16",      "resume",    "mstd",
        "dump",     "riskdump",     "riskdump2", "restart",   "mix10",     "mix25",     "riskmix25", "riskmix",
        "adam",     "tailw",        "clamp",     "shape",     "clip",      "pairw",     "pairesn",   "pairleaf",
        "pairq",    "pairrow",      "leaf",      "pair",      "par",       "lam",       "rlam",      "popart",
        "tailhead", "popartresume", "expspawn",  "expspawn1", "expspawn2", "resumexp1", "resumep2",  "open16",
    };
    try std.testing.expectEqual(names.len, variant_specs.len);
    for (variant_specs, 0..) |spec, i| {
        try std.testing.expectEqual(spec, findVariant(@tagName(spec.variant)).?);
        for (variant_specs[0..i]) |prev| {
            try std.testing.expect(!std.mem.eql(u8, @tagName(spec.variant), @tagName(prev.variant)));
        }
    }
    for (names) |name| try std.testing.expect(findVariant(name) != null);
    try std.testing.expect(findVariant("no-such-variant") == null);
}

test "variant table resume and dump sets match the old hand lists (#314)" {
    const resumes = [_][]const u8{
        "resume",       "resumexp1", "resumep2", "dump", "riskdump", "riskdump2", "dumpp2", "restart", "mix10", "mix25", "riskmix25", "riskmix", "tailhead", "dist", "dson", "tch", "tchadd", "t2", "p2", "tp2", "rlam",
        "popartresume",
    };
    const dumps = [_][]const u8{
        "dump", "riskdump", "riskdump2", "dumpp2", "restart", "mix10", "mix25", "riskmix25", "riskmix", "tailhead", "tch", "tchadd", "dist", "dson",
    };
    var resume_count: usize = 0;
    var dump_count: usize = 0;
    for (variant_specs) |spec| {
        var wants_resume = false;
        for (resumes) |name| {
            if (std.mem.eql(u8, name, @tagName(spec.variant))) wants_resume = true;
        }
        var wants_dump = false;
        for (dumps) |name| {
            if (std.mem.eql(u8, name, @tagName(spec.variant))) wants_dump = true;
        }
        try std.testing.expectEqual(wants_resume, spec.load_weights);
        try std.testing.expectEqual(wants_dump, spec.dump);
        if (spec.load_weights) resume_count += 1;
        if (spec.dump) dump_count += 1;
    }
    try std.testing.expectEqual(resumes.len, resume_count);
    try std.testing.expectEqual(dumps.len, dump_count);
}

test "variant table rows flag matches the old row_spec exclusion (#314)" {
    const no_rows = [_][]const u8{
        "dist", "dson", "adam", "tailw", "clamp", "shape", "tnet", "clip", "pairw", "pair", "pairleaf", "pairq", "pairrow", "pairesn",
    };
    var no_rows_count: usize = 0;
    for (variant_specs) |spec| {
        var expects_no_rows = false;
        for (no_rows) |name| {
            if (std.mem.eql(u8, name, @tagName(spec.variant))) expects_no_rows = true;
        }
        try std.testing.expectEqual(!expects_no_rows, spec.rows);
        if (!spec.rows) no_rows_count += 1;
    }
    try std.testing.expectEqual(no_rows.len, no_rows_count);
}

test "only the replay families read the replay_k slot (#450)" {
    const readers = [_][]const u8{ "replay", "tnet", "lam", "rlam", "dson" };
    var reader_count: usize = 0;
    for (variant_specs) |spec| {
        var reads = false;
        for (readers) |name| {
            if (std.mem.eql(u8, name, @tagName(spec.variant))) reads = true;
        }
        try std.testing.expectEqual(reads, spec.reads_replay_k);
        if (spec.reads_replay_k) reader_count += 1;
    }
    try std.testing.expectEqual(readers.len, reader_count);
}

test "variant table carries the run facts every variant name used to be compared for (#444)" {
    const has = struct {
        fn f(list: []const []const u8, name: []const u8) bool {
            for (list) |candidate| {
                if (std.mem.eql(u8, candidate, name)) return true;
            }
            return false;
        }
    }.f;
    const teachers = [_][]const u8{ "tch", "tchadd" };
    const appends = [_][]const u8{"tchadd"};
    const paired = [_][]const u8{ "pair", "pairw", "pairleaf", "pairq", "pairesn", "pairrow" };
    const eval_only = [_][]const u8{ "leaf", "pairleaf", "pairq", "pairrow" };
    const staged = [_][]const u8{"mstd"};
    const optimistic = [_][]const u8{ "oi", "oi16" };
    const popart = [_][]const u8{ "popart", "popartresume" };
    const popart_resume = [_][]const u8{"popartresume"};
    const reads_dump = [_][]const u8{ "restart", "mix10", "mix25", "riskmix25", "riskmix", "tch", "tchadd", "tailhead" };
    const writes_dump = [_][]const u8{ "dump", "dumpp2", "riskdump", "riskdump2" };
    const distills = [_][]const u8{ "dist", "dson" };
    const distill_only = [_][]const u8{"dson"};
    const batch_only = [_][]const u8{ "adam", "tnet" };
    const clips = [_][]const u8{"clip"};
    for (variant_specs) |spec| {
        const name = @tagName(spec.variant);
        try std.testing.expectEqual(has(&teachers, name), spec.teacher != .none);
        try std.testing.expectEqual(has(&appends, name), spec.teacher == .append);
        try std.testing.expectEqual(has(&paired, name), spec.pair != null);
        try std.testing.expectEqual(has(&eval_only, name), spec.eval_only);
        try std.testing.expectEqual(has(&staged, name), spec.staged);
        try std.testing.expectEqual(has(&optimistic, name), spec.init_scale != 1);
        try std.testing.expectEqual(has(&popart, name), spec.popart != .none);
        try std.testing.expectEqual(has(&popart_resume, name), spec.popart == .@"resume");
        try std.testing.expectEqual(has(&reads_dump, name), spec.dump_io == .read);
        try std.testing.expectEqual(has(&writes_dump, name), spec.dump_io == .write);
        try std.testing.expectEqual(has(&distills, name), spec.distill != .none);
        try std.testing.expectEqual(has(&distill_only, name), spec.distill == .only);
        try std.testing.expectEqual(has(&batch_only, name), spec.adam or spec.tnet);
        try std.testing.expectEqual(has(&clips, name), spec.clip);
    }
    try std.testing.expectEqual(@as(u8, 4), findVariant("oi").?.init_scale);
    try std.testing.expectEqual(@as(u8, 16), findVariant("oi16").?.init_scale);
}

test "each paired variant names the two sides it plays (#444)" {
    const Expect = struct { name: []const u8, kind: PairKind };
    const expected = [_]Expect{
        .{ .name = "pair", .kind = .tape },
        .{ .name = "pairw", .kind = .weights },
        .{ .name = "pairesn", .kind = .ens },
        .{ .name = "pairleaf", .kind = .leaf },
        .{ .name = "pairq", .kind = .qleaf },
        .{ .name = "pairrow", .kind = .rows },
    };
    for (expected) |e| try std.testing.expectEqual(e.kind, findVariant(e.name).?.pair.?);
}

test "a slot the run does not read is reported with a value other than its default (#450)" {
    const riskmix = findVariant("riskmix").?;
    const replay = unreadSlot(riskmix, 5000, 50, default_train_seed).?;
    try std.testing.expectEqualStrings("replay_k", replay.name);
    try std.testing.expectEqual(@as(usize, 7), replay.index);
    try std.testing.expectEqual(@as(u64, 50), replay.given);
    try std.testing.expectEqual(@as(u64, default_replay_k), replay.default);
    try std.testing.expect(unreadSlot(riskmix, 5000, default_replay_k, default_train_seed) == null);
    for ([_][]const u8{ "replay", "tnet", "lam", "rlam" }) |name| {
        try std.testing.expect(unreadSlot(findVariant(name).?, 5000, 50, default_train_seed) == null);
    }
    // `dson` reads arg 7 to refuse a non-zero value, so 0 has to reach that check
    try std.testing.expect(unreadSlot(findVariant("dson").?, 5000, 0, default_train_seed) == null);
    const seed = unreadSlot(findVariant("base").?, 0, default_replay_k, 2).?;
    try std.testing.expectEqualStrings("train_seed", seed.name);
    try std.testing.expectEqual(@as(usize, 9), seed.index);
    try std.testing.expectEqual(@as(u64, 2), seed.given);
    try std.testing.expectEqual(@as(u64, default_train_seed), seed.default);
    try std.testing.expect(unreadSlot(findVariant("base").?, 2000, default_replay_k, 2) == null);
    try std.testing.expect(unreadSlot(findVariant("tch").?, 0, default_replay_k, 2) == null);
    try std.testing.expect(unreadSlot(findVariant("base").?, 0, default_replay_k, default_train_seed) == null);
}

test "variant table max_args matches the old if-chain (#314)" {
    const MaxExpect = struct { name: []const u8, no_rows: usize, no_rows_par: usize, rows: ?usize };
    const expected = [_]MaxExpect{
        .{ .name = "base", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "backward", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "replay", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "tnet", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "priority", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "midgame", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "midmix", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "sym", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "symlam", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "symbatch", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "rsym", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "td1t", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "rtgt", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "explore", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "explore20", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "open8", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "open16", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "nstep", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "death", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "t2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "p2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "tp2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "d2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "d3", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "dumpp2", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "tch", .no_rows = 13, .no_rows_par = 13, .rows = 14 },
        .{ .name = "tchadd", .no_rows = 13, .no_rows_par = 13, .rows = 14 },
        .{ .name = "dist", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "dson", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "oi", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "oi16", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "resume", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "resumep2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "mstd", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "dump", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "riskdump", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "riskdump2", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "restart", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "mix10", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "mix25", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "riskmix25", .no_rows = 12, .no_rows_par = 12, .rows = 14 },
        .{ .name = "riskmix", .no_rows = 13, .no_rows_par = 14, .rows = 14 },
        .{ .name = "adam", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "tailw", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "clamp", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "shape", .no_rows = 14, .no_rows_par = 14, .rows = null },
        .{ .name = "clip", .no_rows = 15, .no_rows_par = 15, .rows = null },
        .{ .name = "pairw", .no_rows = 12, .no_rows_par = 13, .rows = null },
        .{ .name = "tailhead", .no_rows = 13, .no_rows_par = 13, .rows = 14 },
        .{ .name = "pairleaf", .no_rows = 12, .no_rows_par = 13, .rows = null },
        .{ .name = "pairq", .no_rows = 12, .no_rows_par = 13, .rows = null },
        .{ .name = "pairesn", .no_rows = 12, .no_rows_par = 13, .rows = null },
        .{ .name = "pairrow", .no_rows = 15, .no_rows_par = 15, .rows = null },
        .{ .name = "leaf", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "pair", .no_rows = 11, .no_rows_par = 13, .rows = null },
        .{ .name = "par", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "lam", .no_rows = 14, .no_rows_par = 14, .rows = 14 },
        .{ .name = "rlam", .no_rows = 14, .no_rows_par = 14, .rows = 14 },
        .{ .name = "popart", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "popartresume", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "expspawn", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "expspawn1", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "expspawn2", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
        .{ .name = "resumexp1", .no_rows = 11, .no_rows_par = 13, .rows = 14 },
    };
    try std.testing.expectEqual(variant_specs.len, expected.len);
    for (expected) |e| {
        const spec = findVariant(e.name).?;
        try std.testing.expectEqual(e.no_rows, maxArgs(spec, null, false));
        try std.testing.expectEqual(e.no_rows_par, maxArgs(spec, null, true));
        if (e.rows) |rows_cap| {
            try std.testing.expect(spec.rows);
            try std.testing.expectEqual(rows_cap, maxArgs(spec, "0,2", false));
            try std.testing.expectEqual(rows_cap, maxArgs(spec, "0,2", true));
        } else {
            try std.testing.expect(!spec.rows);
        }
    }
}

test "lam and rlam still read index 13 as rows before lambda (#314)" {
    var selected: [all_rows.len]bool = @splat(false);
    for ([_][]const u8{ "lam", "rlam" }) |name| {
        const spec = findVariant(name).?;
        const row_spec: ?[]const u8 = if (spec.rows and 14 > 13) "0.7" else null;
        try std.testing.expectEqual(@as(usize, 14), maxArgs(spec, row_spec, false));
        try std.testing.expectError(error.InvalidRow, parseRows(&selected, row_spec.?));
    }
}

test "riskmix reads an explicit restart percentage" {
    var fixture = try BuildFixture.init();
    defer fixture.deinit();
    const args = [_][]const u8{
        "0", "0", "0", "0", "0", "riskmix", "30", "weights", "1", "-", "dump", "-", "5",
    };
    const spec = findVariant("riskmix") orelse return error.TestExpectedEqual;
    const opts = try spec.build.?(&fixture.ctx(&args));
    try std.testing.expectEqual(@as(u8, 5), opts.restart_percent);
    try std.testing.expect(opts.risk_restart);

    var edge_args = args;
    edge_args[12] = "0";
    try std.testing.expectEqual(@as(u8, 0), try parseRestartPercent(&edge_args));
    edge_args[12] = "100";
    try std.testing.expectEqual(@as(u8, 100), try parseRestartPercent(&edge_args));
    edge_args[12] = "101";
    try std.testing.expectError(error.InvalidRestartPercent, parseRestartPercent(&edge_args));
}

test "riskmix reads percentage after parallel batch scale" {
    const args = [_][]const u8{
        "nn", "100", "0", "0", "0.0003", "1", "riskmix", "30", "weights", "1", "par", "dump", "2.8284271247461903", "40",
    };
    try std.testing.expectEqual(@as(u8, 40), try parseRestartPercent(&args));
    const spec = findVariant("riskmix").?;
    try std.testing.expectEqual(@as(usize, 14), maxArgs(spec, null, true));
}

test "an unknown variant keeps the old parse order and usage path (#314)" {
    // The old code parsed the later slots before it noticed the name was unknown, then printed the
    // usage from the options chain's final `else`. `.unknown` carries every default fact so dispatch
    // runs the same path; this pins those facts and the cap the placeholder computes.
    const spec = VariantSpec{ .variant = .unknown };
    try std.testing.expect(!spec.load_weights and !spec.dump and spec.rows);
    try std.testing.expectEqual(@as(usize, 14), maxArgs(spec, "0,2", false));
    try std.testing.expectEqual(@as(usize, 13), maxArgs(spec, null, true));
    try std.testing.expectEqual(@as(usize, 11), maxArgs(spec, null, false));
    // A borrowed name (`unknown`) is not in the table either, so it resolves to the placeholder.
    try std.testing.expect(findVariant("unknown") == null);
}

/// Buffers one `BuildCtx` borrows, so a builder test can build options from a command line and compare
/// them against a literal.
const BuildFixture = struct {
    adam: nn.Adam = .{},
    /// the state `popart`/`popartresume` point at; all defaults, like a fresh `main`.
    popart: nn.PopArtState = .{},
    priority: nn.Priority = .{},
    dump: nn.Dump = .{},
    teachers: *nn.Teachers,
    /// Only the address is read (the `tnet` builder hands it to `nn.Options.target_net`), so a builder
    /// test never initialises a net it does not train.
    net: nn.Net = undefined,
    clip_mode: ClipMode = .norm,
    dist_mix: DistillMix = .{},
    replay_k: usize = default_replay_k,
    learning_rate: f64 = default_learning_rate,

    fn init() !BuildFixture {
        // `nn.Teachers` is ~40 MB, so it is heap allocated like `main` does.
        const teachers = try std.testing.allocator.create(nn.Teachers);
        teachers.len = 0;
        teachers.draws = 0;
        return .{ .teachers = teachers };
    }

    fn deinit(self: *BuildFixture) void {
        std.testing.allocator.destroy(self.teachers);
    }

    fn ctx(self: *BuildFixture, args: []const []const u8) BuildCtx {
        return .{
            .args = args,
            .replay_k = self.replay_k,
            .learning_rate = self.learning_rate,
            .adam = &self.adam,
            .popart = &self.popart,
            .priority = &self.priority,
            .dump = &self.dump,
            .teachers = self.teachers,
            .target_net = &self.net,
            .clip_mode = self.clip_mode,
            .dist_mix = self.dist_mix,
        };
    }
};

/// An empty command line: every `parse*` helper defaults an absent slot, so a build from this is a
/// bare `<variant>` invocation. `main`'s shared tail (`batch_scale`, `validateOptions`) is not part of
/// the build, so the expectations below carry `batch_scale` at its struct default.
const no_build_args: []const []const u8 = &.{};

test "each variant builds the options of its own branch family (#315)" {
    var fixture = try BuildFixture.init();
    defer fixture.deinit();
    const ctx = fixture.ctx(no_build_args);
    const Expect = struct { name: []const u8, opts: nn.Options };
    const expected = [_]Expect{
        .{ .name = "base", .opts = .{} },
        .{ .name = "backward", .opts = .{ .backward = true } },
        .{ .name = "replay", .opts = .{ .replay_k = default_replay_k } },
        .{ .name = "tnet", .opts = .{ .replay_k = default_replay_k, .target_net = &fixture.net } },
        .{ .name = "priority", .opts = .{ .priority = &fixture.priority } },
        .{ .name = "midgame", .opts = .{ .priority = &fixture.priority, .midgame = true } },
        .{ .name = "midmix", .opts = .{ .priority = &fixture.priority, .midmix = true } },
        .{ .name = "sym", .opts = .{ .symmetry = true } },
        .{ .name = "symlam", .opts = .{ .symmetry = true, .lambda = 0.7 } },
        .{ .name = "symbatch", .opts = .{ .sym_batch = true } },
        .{ .name = "rsym", .opts = .{ .rsym = true } },
        .{ .name = "td1t", .opts = .{ .transpose_updates = true } },
        .{ .name = "rtgt", .opts = .{ .rtgt = true } },
        .{ .name = "explore", .opts = .{ .explore = 0.05 } },
        .{ .name = "explore20", .opts = .{ .explore = 0.20 } },
        .{ .name = "open8", .opts = .{ .warm_open = 8 } },
        .{ .name = "open16", .opts = .{ .warm_open = 16 } },
        .{ .name = "nstep", .opts = .{ .nstep = 4 } },
        .{ .name = "death", .opts = .{ .death = true } },
        .{ .name = "t2", .opts = .{ .target = .search2 } },
        .{ .name = "p2", .opts = .{ .selfplay = .deep2 } },
        .{ .name = "tp2", .opts = .{ .target = .search2, .selfplay = .deep2 } },
        .{ .name = "d2", .opts = .{ .teacher = .deep } },
        .{ .name = "d3", .opts = .{ .teacher = .deep3 } },
        .{ .name = "dumpp2", .opts = .{ .dump_record = true, .dump = &fixture.dump, .selfplay = .deep2 } },
        .{ .name = "tch", .opts = .{} },
        .{ .name = "tchadd", .opts = .{} },
        .{ .name = "dist", .opts = .{ .distill = fixture.teachers } },
        .{ .name = "dson", .opts = .{ .distill = fixture.teachers, .distill_only = true } },
        .{ .name = "oi", .opts = .{} },
        .{ .name = "oi16", .opts = .{} },
        .{ .name = "resume", .opts = .{} },
        .{ .name = "resumep2", .opts = .{ .selfplay = .deep2 } },
        .{ .name = "mstd", .opts = .{} },
        .{ .name = "dump", .opts = .{ .dump_record = true, .dump = &fixture.dump, .selfplay = .greedy1 } },
        .{ .name = "riskdump", .opts = .{ .dump_record = true, .risk_dump_record = true, .dump = &fixture.dump, .selfplay = .greedy1 } },
        .{ .name = "riskdump2", .opts = .{ .dump_record = true, .risk_dump_record = true, .dump = &fixture.dump, .selfplay = .deep2 } },
        .{ .name = "restart", .opts = .{ .restart = true, .dump = &fixture.dump } },
        .{ .name = "mix10", .opts = .{ .restart_percent = 10, .dump = &fixture.dump } },
        .{ .name = "mix25", .opts = .{ .restart_percent = 25, .dump = &fixture.dump } },
        .{ .name = "riskmix25", .opts = .{ .restart_percent = 25, .risk_restart = true, .dump = &fixture.dump } },
        .{ .name = "riskmix", .opts = .{ .restart_percent = 25, .risk_restart = true, .dump = &fixture.dump } },
        .{ .name = "adam", .opts = .{ .adam = &fixture.adam, .adam_lr = 0.01 } },
        .{ .name = "tailw", .opts = .{ .tail_alpha = 1 } },
        .{ .name = "clamp", .opts = .{ .clamp = 200 } },
        .{ .name = "shape", .opts = .{ .shape_c = 1 } },
        .{ .name = "clip", .opts = .{ .grad_clip = default_clip_cap } },
        .{ .name = "pairw", .opts = .{} },
        .{ .name = "tailhead", .opts = .{ .restart_percent = 25, .risk_restart = true, .dump = &fixture.dump } },
        .{ .name = "pairleaf", .opts = .{} },
        .{ .name = "pairq", .opts = .{} },
        .{ .name = "pairesn", .opts = .{} },
        .{ .name = "pairrow", .opts = .{} },
        .{ .name = "leaf", .opts = .{ .omit_leaf_reward = true } },
        .{ .name = "pair", .opts = .{} },
        .{ .name = "par", .opts = .{} },
        .{ .name = "lam", .opts = .{ .replay_k = default_replay_k, .sweep_lambda = default_sweep_lambda } },
        .{ .name = "rlam", .opts = .{ .replay_k = default_replay_k, .sweep_lambda = default_sweep_lambda } },
        .{ .name = "popart", .opts = .{ .popart = &fixture.popart } },
        .{ .name = "popartresume", .opts = .{ .popart = &fixture.popart } },
        .{ .name = "expspawn", .opts = .{ .expected_spawn = true } },
        .{ .name = "expspawn1", .opts = .{ .expected_spawn = true, .expected_spawn_cells = 1 } },
        .{ .name = "expspawn2", .opts = .{ .expected_spawn = true, .expected_spawn_cells = 2 } },
        .{ .name = "resumexp1", .opts = .{ .expected_spawn = true, .expected_spawn_cells = 1 } },
    };
    try std.testing.expectEqual(variant_specs.len, expected.len);
    for (expected) |e| {
        const build = findVariant(e.name).?.build.?;
        try std.testing.expectEqual(e.opts, try build(&ctx));
    }
}

test "every table variant resolves and builds without the usage path (#315)" {
    var fixture = try BuildFixture.init();
    defer fixture.deinit();
    const ctx = fixture.ctx(no_build_args);
    for (variant_specs) |spec| {
        const resolved = findVariant(@tagName(spec.variant)) orelse {
            std.debug.print("variant {s} does not resolve\n", .{@tagName(spec.variant)});
            return error.TestExpectedEqual;
        };
        try std.testing.expectEqual(spec.variant, resolved.variant);
        const build = resolved.build orelse {
            std.debug.print("variant {s} has no options builder\n", .{@tagName(spec.variant)});
            return error.TestExpectedEqual;
        };
        _ = try build(&ctx);
    }
    // `.unknown` is the only variant without an entry, and it must stay builder-less: that `null` is
    // what makes `main` print the usage for a name no entry matched.
    try std.testing.expect((VariantSpec{ .variant = .unknown }).build == null);
}

test "builders take the slots' values and the borrowed buffers from the context (#315)" {
    var fixture = try BuildFixture.init();
    defer fixture.deinit();
    fixture.replay_k = 7;
    fixture.dist_mix = .{ .every = 4, .div = 10 };
    const ctx = fixture.ctx(no_build_args);
    // The ctx fields, not the defaults, reach the options.
    try std.testing.expectEqual(@as(usize, 7), (try buildReplay(&ctx)).replay_k);
    const tnet = try buildTnet(&ctx);
    try std.testing.expectEqual(@as(usize, 7), tnet.replay_k);
    try std.testing.expect(tnet.target_net.? == &fixture.net);
    try std.testing.expect((try buildAdam(&ctx)).adam.? == &fixture.adam);
    try std.testing.expect((try buildPriority(&ctx)).priority.? == &fixture.priority);
    try std.testing.expect((try buildDump(&ctx)).dump.? == &fixture.dump);
    try std.testing.expect((try buildDist(&ctx)).distill.? == fixture.teachers);
    const dist = try buildDist(&ctx);
    try std.testing.expectEqual(@as(u32, 4), dist.distill_every);
    // The teacher rate is the TD rate over the arg-13 divisor; read the rate at runtime so the
    // comparison divides in f64 like `main` does, not in comptime precision.
    const td_rate: f64 = fixture.learning_rate;
    try std.testing.expectEqual(td_rate / 10, dist.distill_lr);
    try std.testing.expect((try buildDson(&ctx)).distill_only);
}

test "arg 5 takes a seed-range count, diag or -, and reports a variant that landed there (#367)" {
    try std.testing.expectEqual(@as(u32, 1), parseSeedRanges(null).?);
    try std.testing.expectEqual(@as(u32, 4), parseSeedRanges("4").?);
    try std.testing.expectEqual(@as(u32, 1), parseSeedRanges("diag").?);
    try std.testing.expectEqual(@as(u32, 1), parseSeedRanges("-").?);
    try std.testing.expectEqual(@as(?u32, null), parseSeedRanges("pairw"));
}

test "clip puts the cap in the field its mode names (#315)" {
    var fixture = try BuildFixture.init();
    defer fixture.deinit();
    // The cap sits at index 13 like Adam's step size, `tailw`'s alpha and `clamp`'s bound; the mode at
    // index 14 decides whether it bounds the merged batch delta or every element of a step.
    const args = [_][]const u8{ "nn", "-", "0", "9000", "0.003", "-", "clip", "-", "-", "-", "-", "-", "-", "0.25", "step" };
    fixture.clip_mode = .step;
    const step_ctx = fixture.ctx(&args);
    const step = try buildClip(&step_ctx);
    try std.testing.expectEqual(@as(f64, 0.25), step.step_clip);
    try std.testing.expectEqual(@as(f64, 0), step.grad_clip);
    fixture.clip_mode = .norm;
    const norm_ctx = fixture.ctx(&args);
    const norm = try buildClip(&norm_ctx);
    try std.testing.expectEqual(@as(f64, 0.25), norm.grad_clip);
    try std.testing.expectEqual(@as(f64, 0), norm.step_clip);
}

test "the map-mode knob accepts the two splits and nothing else (#424)" {
    try std.testing.expectEqual(parallel.Mode.static, parseMapMode("static").?);
    try std.testing.expectEqual(parallel.Mode.dynamic, parseMapMode("dynamic").?);
    try std.testing.expect(parseMapMode("dyn") == null);
    try std.testing.expect(parseMapMode("") == null);
}

test "the trace line ends with the start board hash, its max tile and the reach moves (#411, #412, #410)" {
    var buf: [256]u8 = undefined;
    var result = nn.PlayResult{ .score = 123_456, .max_tile = 8192, .moves = 4321, .reach_moves = .{ 900, 2980, 0, 0 } };
    try std.testing.expectEqualStrings("trace i=7 best=8192 score=123456 moves=4321 h=42 sb=16384 r2048=900 r4096=2980 r8192=0 r16384=0 stop=0 banked=0 total=123456", traceLine(&buf, 7, result, 42, 16384));
    // (#409) `total=` is the whole game: the start board's banked score plus the tail this game played.
    result.banked = 150_000;
    try std.testing.expect(std.mem.endsWith(u8, traceLine(&buf, 7, result, 42, 16384), " banked=150000 total=273456"));
    // (#418) `stop=1` says the rest of the line is the state at the target, not at game over.
    result.stopped_early = true;
    try std.testing.expect(std.mem.indexOf(u8, traceLine(&buf, 7, result, 42, 16384), " stop=1 ") != null);
}

test "the start board hash is fnv1a over the 16 tiles, low byte first (#411)" {
    const board: core.Board = .{ .{ 2, 0, 0, 0 }, .{ 0, 4, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 1024 } };
    try std.testing.expectEqual(@as(u64, 11059496608130613263), boardHash(board));
    try std.testing.expectEqual(@as(u64, 13380826962402805797), boardHash(std.mem.zeroes(core.Board)));
    // the same tiles in other cells are another board
    const moved: core.Board = .{ .{ 4, 0, 0, 0 }, .{ 0, 2, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 1024 } };
    try std.testing.expectEqual(@as(u64, 5905060378576134447), boardHash(moved));
}

test "the hashed board is the one the game started from (#411)" {
    const pool: []const core.Board = &.{.{ .{ 2, 0, 0, 0 }, .{ 0, 4, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 1024 } }};
    const nn_row: EvalRowSpec = .{ .nn = .{ .mode = .deep } };
    try std.testing.expectEqual(boardHash(pool[0]), boardHash(startBoard(nn_row, pool, 1000, 0)));

    var prng = std.Random.DefaultPrng.init(1000);
    const opening = boardHash(core.GameState.gameStart(prng.random()).board);
    try std.testing.expectEqual(opening, boardHash(startBoard(nn_row, null, 1000, 0)));
    // an expectimax row ignores the pool, so it starts from the opening its own seed produces
    try std.testing.expectEqual(opening, boardHash(startBoard(.{ .expectimax = 2 }, pool, 1000, 0)));
    try std.testing.expect(boardHash(startBoard(nn_row, null, 1000, 1)) != opening);
}

test "the priority-replay knob names one sampler and refuses anything else (#438)" {
    try std.testing.expectEqual(PriorityReplay.none, parsePriorityReplay("0").?);
    try std.testing.expectEqual(PriorityReplay.plain, parsePriorityReplay("1").?);
    try std.testing.expectEqual(PriorityReplay.midgame, parsePriorityReplay("midgame").?);
    try std.testing.expectEqual(PriorityReplay.midmix, parsePriorityReplay("midmix").?);
    try std.testing.expect(parsePriorityReplay("priority") == null);
    try std.testing.expect(parsePriorityReplay("") == null);
}

test "off leaves the mix as built and every mode points at the run's buffer (#438)" {
    var buffer: nn.Priority = .{};
    var opts: nn.Options = .{ .restart_percent = 70, .risk_restart = true };
    applyPriorityReplay(&opts, .none, &buffer);
    try std.testing.expect(opts.priority == null);
    try std.testing.expect(!opts.midgame and !opts.midmix);
    applyPriorityReplay(&opts, .plain, &buffer);
    try std.testing.expectEqual(&buffer, opts.priority.?);
    try std.testing.expect(!opts.midgame and !opts.midmix);
    applyPriorityReplay(&opts, .midgame, &buffer);
    try std.testing.expect(opts.priority != null and opts.midgame and !opts.midmix);
    applyPriorityReplay(&opts, .midmix, &buffer);
    try std.testing.expect(opts.priority != null and opts.midmix);
}

test "usage text documents the priority-replay knob (#438)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_PRIORITY_REPLAY") != null);
}

test "temporal coherence is off unless asked for, and then points at the run's statistics (#439)" {
    var state: nn.TemporalCoherence = try nn.TemporalCoherence.init(std.testing.allocator);
    defer state.deinit(std.testing.allocator);
    var opts: nn.Options = .{ .restart_percent = 70, .risk_restart = true };
    applyTemporalCoherence(&opts, false, &state);
    try std.testing.expect(opts.temporal_coherence == null);
    applyTemporalCoherence(&opts, true, &state);
    try std.testing.expectEqual(&state, opts.temporal_coherence.?);
}

test "par is refused for temporal coherence, which is cross-game state (#439)" {
    var state: nn.TemporalCoherence = try nn.TemporalCoherence.init(std.testing.allocator);
    defer state.deinit(std.testing.allocator);
    try std.testing.expect(parSupported(.{}, false));
    try std.testing.expect(!parSupported(.{ .temporal_coherence = &state }, false));
}

test "usage text documents the temporal-coherence knob (#439)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_TEMPORAL_COHERENCE") != null);
}

test "a frozen target net loads back byte for byte (#437)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/frozen.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var prng = std.Random.DefaultPrng.init(437);
    const net = nn.Net.init(prng.random());
    try nn.save(&net, io, path);
    const frozen = try loadFrozenTarget(io, std.testing.allocator, path);
    defer std.testing.allocator.destroy(frozen);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net), std.mem.asBytes(frozen));
}

test "usage text documents the search2 target brakes (#437)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_TARGET_NET") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_TARGET_CLAMP") != null);
}

test "per-move Adam is off unless asked for, and then points at the run's moments (#430)" {
    var state: nn.PerMoveAdam = try nn.PerMoveAdam.init(std.testing.allocator, 1e-4);
    defer state.deinit(std.testing.allocator);
    var opts: nn.Options = .{ .restart_percent = 70, .risk_restart = true };
    applyPerMoveAdam(&opts, false, &state);
    try std.testing.expect(opts.per_move_adam == null);
    applyPerMoveAdam(&opts, true, &state);
    try std.testing.expectEqual(&state, opts.per_move_adam.?);
}

test "par is refused for per-move Adam, which is cross-game state (#430)" {
    var state: nn.PerMoveAdam = try nn.PerMoveAdam.init(std.testing.allocator, 1e-4);
    defer state.deinit(std.testing.allocator);
    try std.testing.expect(parSupported(.{}, false));
    try std.testing.expect(!parSupported(.{ .per_move_adam = &state }, false));
}

test "usage text documents the per-move Adam knob (#430)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_PER_MOVE_ADAM") != null);
}

test "usage text documents the Monte-Carlo mix knob (#417)" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "GAME2048_MC_MIX") != null);
}

test "sb is the max tile of the board the game started from, not of the result (#412)" {
    var buf: [192]u8 = undefined;
    const nn_row: EvalRowSpec = .{ .nn = .{ .mode = .deep } };
    // A rung board is any pool board at or above the rung, so a rung-8192 pool can start a game on
    // 16384. Both games below end on 16384; only the first started there.
    const pool: []const core.Board = &.{
        .{ .{ 16384, 0, 0, 0 }, .{ 0, 8192, 0, 0 }, .{ 0, 0, 4, 0 }, .{ 0, 0, 0, 2 } },
        .{ .{ 8192, 0, 0, 0 }, .{ 0, 4096, 0, 0 }, .{ 0, 0, 4, 0 }, .{ 0, 0, 0, 2 } },
    };
    const result = nn.PlayResult{ .score = 1, .max_tile = 16384, .moves = 1 };
    const first = startBoard(nn_row, pool, 1000, 0);
    const second = startBoard(nn_row, pool, 1000, 1);
    try std.testing.expect(std.mem.indexOf(u8, traceLine(&buf, 0, result, boardHash(first), core.maxTile(first)), " sb=16384 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, traceLine(&buf, 1, result, boardHash(second), core.maxTile(second)), " sb=8192 ") != null);
}
