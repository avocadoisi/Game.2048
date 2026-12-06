const std = @import("std");
const core = @import("core");
const parallel = @import("parallel");
const nn = @import("nn");

const Board = core.Board;
const Direction = core.Direction;
const GameState = core.GameState;

const Net = nn.Net;
const Cache = nn.Cache;
const forward = nn.forward;
const train = nn.train;
const trainCapped = nn.trainCapped;
const Adam = nn.Adam;
const Value = nn.Value;
const Staged = nn.Staged;
const Pick = nn.Pick;
const pickMove = nn.pickMove;
const Stats = nn.Stats;
const Depth = nn.Depth;
const ValueCache = nn.ValueCache;
const sharedValueCache = nn.sharedValueCache;
const NodeCache = nn.NodeCache;
const sharedNodeCache = nn.sharedNodeCache;
const deep3_cutoff = nn.deep3_cutoff;
const Search = nn.Search;
const deepMoveId = nn.deepMoveId;
const Mode = nn.Mode;
const phaseDepth = nn.phaseDepth;
const bestMove = nn.bestMove;
const bestMoveWithStats = nn.bestMoveWithStats;
const bestMoveWithCache = nn.bestMoveWithCache;
const bestMoveWithCacheValueOpts = nn.bestMoveWithCacheValueOpts;
const PlayResult = nn.PlayResult;
const play = nn.play;
const Diag = nn.Diag;
const default_move_cap = nn.default_move_cap;
const Options = nn.Options;
const validateOptions = nn.validateOptions;
const Priority = nn.Priority;
const dump_min_tile = nn.dump_min_tile;
const Dump = nn.Dump;
const trainGame = nn.trainGame;
const trainGameOpts = nn.trainGameOpts;
const valueOf = nn.valueOf;
const tailWeight = nn.tailWeight;
const tdBootstrap = nn.tdBootstrap;
const trainGameStaged = nn.trainGameStaged;
const trainingSeed = nn.trainingSeed;
const trainBatch = nn.trainBatch;
const trainBatchOpts = nn.trainBatchOpts;
const parse = nn.parse;
const load = nn.load;
const flat = nn.flat;
const flatConst = nn.flatConst;
const sample_board = nn.sample_board;
const mid_board = nn.mid_board;
const late_board = nn.late_board;
const phase_modes = nn.phase_modes;
const dead_board = nn.dead_board;
const teacher_trace_moves = nn.teacher_trace_moves;
const spawnTrace = nn.spawnTrace;
const frozenGame = nn.frozenGame;
const boardWithEmpties = nn.boardWithEmpties;
const heapStaged = nn.heapStaged;
const testTeachers = nn.testTeachers;

test "tail weight scales only the nearly full boards (#232)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var open: Board = std.mem.zeroes(Board);
    open[0][0] = 1;
    try std.testing.expectEqual(@as(f64, 0.003), tailWeight(.{}, open, 0.003));
    try std.testing.expectEqual(@as(f64, 0.003), tailWeight(.{ .tail_alpha = 3 }, open, 0.003));
    var full: Board = std.mem.zeroes(Board);
    for (&full) |*row| {
        for (row) |*cell| cell.* = 1;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.012), tailWeight(.{ .tail_alpha = 3 }, full, 0.003), 1e-12);
    var half: Board = std.mem.zeroes(Board);
    for (0..4) |r| {
        for (0..4) |c| half[r][c] = if (c % 2 == 0) 1 else 0;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.0072), tailWeight(.{ .tail_alpha = 3 }, half, 0.003), 1e-12);
}

test "parallel nn games match the serial loop over 8 seeds" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(5);
    var net = Net.init(prng.random());
    const playSeed = struct {
        fn f(n: *const Net, i: usize) PlayResult {
            var p = std.Random.DefaultPrng.init(1000 + i);
            return play(n, p.random(), .chance);
        }
    }.f;
    var out: [8]PlayResult = undefined;
    parallel.map(PlayResult, &out, &net, playSeed);
    for (out, 0..) |res, i| try std.testing.expectEqual(playSeed(&net, i), res);
}

test "deep3 returns only legal moves on random boards" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(108);
    const net = Net.init(prng.random());
    var rng = std.Random.DefaultPrng.init(3);
    const random = rng.random();
    for (0..10) |_| {
        var state: GameState = .{};
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (random.uintLessThan(u8, 4) != 0) continue;
                state.board[r][c] = @as(core.Tile, 2) << random.uintLessThan(u5, 8);
            }
        }
        if (bestMove(&net, state, .deep3)) |d| {
            var moved = state;
            try std.testing.expect(moved.slide(d).changed);
        } else {
            for ([_]Direction{ .up, .left, .down, .right }) |d| {
                var moved = state;
                try std.testing.expect(!moved.slide(d).changed);
            }
        }
    }
}

test "node table is cleared at the start of every top-level search (#263)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var cache: ValueCache = .{};
    var stats: Stats = .{};
    const table = sharedNodeCache();
    // a depth no 3-ply search can store, so only the per-search clear can remove it
    const stale = NodeCache.keyFor(late_board.board, .value, 200, 1);
    table.put(stale, .{ .value = 123 });
    _ = bestMoveWithCacheValueOpts(vfn, mid_board, .deep3, &stats, &cache, .{ .node_tt = true });
    try std.testing.expect(table.get(stale, &stats) == null);

    // explicit off: no probes and no clear, so the table is untouched
    table.put(stale, .{ .value = 123 });
    var off_stats: Stats = .{};
    _ = bestMoveWithCacheValueOpts(vfn, mid_board, .deep3, &off_stats, &cache, .{ .node_tt = false });
    try std.testing.expectEqual(@as(u64, 0), off_stats.node_probes);
    try std.testing.expectEqual(@as(f64, 123), table.get(stale, &off_stats).?.value);
}

test "node cache keeps the chosen move along a game (#263/#266)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var prng = std.Random.DefaultPrng.init(263);
    const random = prng.random();
    var state = GameState.gameStart(random);
    var plain_leaf: ValueCache = .{};
    var cached_leaf: ValueCache = .{};
    var default_leaf: ValueCache = .{};
    for (0..4) |i| {
        const mode: Mode = if (i % 2 == 0) .deep3 else .deep;
        var plain_stats: Stats = .{};
        var cached_stats: Stats = .{};
        var default_stats: Stats = .{};
        const plain = bestMoveWithCacheValueOpts(vfn, state, mode, &plain_stats, &plain_leaf, .{ .node_tt = false });
        const cached = bestMoveWithCacheValueOpts(vfn, state, mode, &cached_stats, &cached_leaf, .{ .node_tt = true });
        // : the default is the same search as explicit on for 3-ply and as explicit off for 2-ply
        const default = bestMoveWithCacheValueOpts(vfn, state, mode, &default_stats, &default_leaf, .{});
        try std.testing.expectEqual(plain, cached);
        try std.testing.expectEqual(plain, default);
        if (mode == .deep3) {
            try std.testing.expect(default_stats.node_probes > 0);
        } else {
            try std.testing.expectEqual(@as(u64, 0), default_stats.node_probes);
        }
        const dir = plain orelse break;
        var moved = state;
        try std.testing.expect(moved.slide(dir).changed);
        _ = state.move(dir, random);
    }
}

test "phase modes return only legal moves on random boards (#157)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(157);
    const net = Net.init(prng.random());
    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    var rng = std.Random.DefaultPrng.init(3);
    const random = rng.random();
    var states: [5]GameState = undefined;
    for (&states) |*state| {
        state.* = .{};
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (random.uintLessThan(u8, 4) != 0) continue;
                state.board[r][c] = @as(core.Tile, 2) << random.uintLessThan(u5, 8);
            }
        }
    }
    for (phase_modes) |mode| {
        try std.testing.expectEqual(@as(?Direction, null), bestMove(&net, dead, mode));
        for (states) |state| {
            if (bestMove(&net, state, mode)) |d| {
                var moved = state;
                try std.testing.expect(moved.slide(d).changed);
            } else {
                for ([_]Direction{ .up, .left, .down, .right }) |d| {
                    var moved = state;
                    try std.testing.expect(!moved.slide(d).changed);
                }
            }
        }
    }
}

test "phase h4 depth 4 only in the last two empty cells (#171)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    // 4-ply from 2 empty cells down; everything above that is the `deep3` baseline
    for (0..17) |empties| {
        const depth = phaseDepth(.phase_h4, boardWithEmpties(empties));
        try std.testing.expectEqual(if (empties <= 2) @as(u8, 4) else @as(u8, 3), depth.ply);
        try std.testing.expectEqual(deep3_cutoff, depth.cutoff);
    }
    // the extra ply is really searched: one more own move and spawn layer than `deep3` costs on the same board
    var prng = std.Random.DefaultPrng.init(171);
    const net = Net.init(prng.random());
    const endgame: GameState = .{ .board = boardWithEmpties(2) };
    var h4_stats: Stats = .{};
    var deep3_stats: Stats = .{};
    const h4_move = bestMoveWithStats(&net, endgame, .phase_h4, &h4_stats);
    _ = bestMoveWithStats(&net, endgame, .deep3, &deep3_stats);
    try std.testing.expect(h4_move != null);
    try std.testing.expect(h4_stats.leaves > deep3_stats.leaves);
}

test "phase_h4b buys the extra ply only on a tight board with a ladder (#381)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    // A roomy board keeps `phase_h4`'s schedule whatever the ladder is.
    for (5..17) |empties| {
        try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_h4b, boardWithEmpties(empties)).ply);
    }
    // 3-4 empty cells: one more ply only once two tiles of 1024 or more are on the board, and the
    // ladder alone decides it — `phase_h4` stays at 3-ply on the same board.
    for ([_]usize{ 3, 4 }) |empties| {
        const small = boardWithEmpties(empties);
        try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_h4b, small).ply);
        var one = small;
        one[3][3] = 1024;
        try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_h4b, one).ply);
        var two = small;
        two[3][3] = 1024;
        two[3][2] = 2048;
        try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_h4b, two).ply);
        try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_h4, two).ply);
    }
    // The last two empty cells are `phase_h4`'s own zone, ladder or not.
    for (0..3) |empties| {
        try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_h4b, boardWithEmpties(empties)).ply);
    }
}

test "deep4 searches one row at 4-ply and the deep3 cutoff (#267)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    // every empty-cell count uses the same row: the extra ply is the only difference from `deep3`
    for (0..17) |empties| {
        try std.testing.expectEqual(
            Depth{ .ply = 4, .cutoff = deep3_cutoff },
            phaseDepth(.deep4, boardWithEmpties(empties)),
        );
    }
    // and the extra ply is really searched, even where `phase_h4` would still be at 3-ply
    var prng = std.Random.DefaultPrng.init(267);
    const net = Net.init(prng.random());
    const midgame: GameState = .{ .board = boardWithEmpties(3) };
    var deep4_stats: Stats = .{};
    var deep3_stats: Stats = .{};
    const deep4_move = bestMoveWithStats(&net, midgame, .deep4, &deep4_stats);
    _ = bestMoveWithStats(&net, midgame, .deep3, &deep3_stats);
    try std.testing.expect(deep4_move != null);
    try std.testing.expect(deep4_stats.leaves > deep3_stats.leaves);
}

test "sampled 4-ply is deterministic and cheaper (#320)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var a: Stats = .{};
    var b: Stats = .{};
    var cache_a: ValueCache = .{};
    var cache_b: ValueCache = .{};
    const first = bestMoveWithCacheValueOpts(vfn, late_board, .deep4, &a, &cache_a, .{ .sample = 3 });
    const second = bestMoveWithCacheValueOpts(vfn, late_board, .deep4, &b, &cache_b, .{ .sample = 3 });
    try std.testing.expect(first != null);
    try std.testing.expectEqual(first, second);
    try std.testing.expectEqual(a.leaves, b.leaves);
    // the seed is a real knob: a different one may pick another sample, never an illegal move
    var c: Stats = .{};
    var cache_c: ValueCache = .{};
    const third = bestMoveWithCacheValueOpts(vfn, late_board, .deep4, &c, &cache_c, .{ .sample = 3, .sample_seed = 42 });
    try std.testing.expect(third != null);
    // keeping the last spawn layer full width costs leaves but must stay deterministic too
    var d: Stats = .{};
    var e: Stats = .{};
    var cache_d: ValueCache = .{};
    var cache_e: ValueCache = .{};
    const fourth = bestMoveWithCacheValueOpts(vfn, late_board, .deep4, &d, &cache_d, .{ .sample = 2, .sample_min_depth = 2 });
    const fifth = bestMoveWithCacheValueOpts(vfn, late_board, .deep4, &e, &cache_e, .{ .sample = 2, .sample_min_depth = 2 });
    try std.testing.expectEqual(fourth, fifth);
    try std.testing.expectEqual(d.leaves, e.leaves);
}

test "phase modes are deterministic for a fixed board (#157)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(157);
    const net = Net.init(prng.random());
    for (phase_modes) |mode| {
        var a: Stats = .{};
        var b: Stats = .{};
        const first = bestMoveWithStats(&net, mid_board, mode, &a);
        const second = bestMoveWithStats(&net, mid_board, mode, &b);
        try std.testing.expect(first != null);
        try std.testing.expectEqual(first, second);
        try std.testing.expectEqual(a.leaves, b.leaves);
        try std.testing.expectEqual(a.hits, b.hits);
    }
}

test "a cache warmed at another depth still gives the fresh move (#157)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(157);
    const net = Net.init(prng.random());
    // mid_board has 6 empty cells, so phase_h1 searches 3-ply here while the warm-up searched 2-ply
    var warm: ValueCache = .{};
    var warm_stats: Stats = .{};
    _ = bestMoveWithCache(&net, mid_board, .deep, &warm_stats, &warm);
    var fresh: ValueCache = .{};
    var fresh_stats: Stats = .{};
    const fresh_move = bestMoveWithCache(&net, mid_board, .phase_h1, &fresh_stats, &fresh);
    const warm_move = bestMoveWithCache(&net, mid_board, .phase_h1, &warm_stats, &warm);
    try std.testing.expect(fresh_move != null);
    try std.testing.expectEqual(fresh_move, warm_move);
}

test "teacher target equals the mode's search value (#167)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    // `teacherValue` clears the thread-local cache at entry, so a leaf another test left in it
    // cannot answer for this test's net; the reset below is belt and braces.
    sharedValueCache().* = .{};
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    const next: Pick = .{ .dir = .left, .after = mid_board.board, .reward = 0, .value = valueOf(&weights, mid_board.board) };
    const state: GameState = .{ .board = mid_board.board };

    // `.deep` is the (ply 2, full width) row: the tree `search2Value` bootstraps, `Search.value` at 2
    var deep_cache: ValueCache = .{};
    var deep_search: Search = .{ .vfn = vfn, .cache = &deep_cache, .cutoff = 0, .ply = 2 };
    const want_deep = deep_search.value(state, 2, 1);
    try std.testing.expectEqual(want_deep, tdBootstrap(&weights, next, state, .{ .teacher = .deep }, null));
    // one own move deeper than `V` of the afterstate: the teacher target carries a searched reward
    try std.testing.expect(@abs(want_deep - next.value) > 1e-6);

    // `.deep3` is the (ply 3, `deep3_cutoff`) row, which is the tree `Mode.deep` ranks its moves with
    var deep3_cache: ValueCache = .{};
    var deep3_search: Search = .{ .vfn = vfn, .cache = &deep3_cache, .cutoff = deep3_cutoff, .ply = 3 };
    const want_deep3 = deep3_search.value(state, 3, 1);
    try std.testing.expectEqual(want_deep3, tdBootstrap(&weights, next, state, .{ .teacher = .deep3 }, null));
    try std.testing.expect(std.math.isFinite(want_deep3) and want_deep3 != want_deep);

    // the teacher owns the bootstrap: `target` is not consulted any more (a policy/target mismatch is
    // exactly the failure this cell exists to avoid)
    try std.testing.expectEqual(want_deep, tdBootstrap(&weights, next, state, .{ .teacher = .deep, .target = .search2 }, null));
    try std.testing.expectEqual(want_deep3, tdBootstrap(&weights, next, state, .{ .teacher = .deep3, .target = .td1 }, null));

    // no legal move means no search value, whichever teacher asks
    const dead: GameState = .{ .board = dead_board };
    try std.testing.expectEqual(@as(f64, 0), tdBootstrap(&weights, next, dead, .{ .teacher = .deep }, null));
    try std.testing.expectEqual(@as(f64, 0), tdBootstrap(&weights, next, dead, .{ .teacher = .deep3 }, null));
}

test "teacher self-play matches the deep2 spawn sequence (#167)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(167);
    const net = Net.init(prng.random());
    // `.deep` is `pickSearch2Value`'s own tree (`pickTeacherValue(.., .deep)`), so the teacher policy
    // makes the `.deep2` policy's moves, and since neither search draws from the rng both runs spawn
    // the same tiles in the same order for the same seed.
    try std.testing.expectEqual(
        spawnTrace(&net, 167, .{ .selfplay = .deep2 }),
        spawnTrace(&net, 167, .{ .teacher = .deep }),
    );
    // same for the whole game: with lr = 0 the net does not move, so the move count and the score have
    // to agree too — only the target the run computes differs (that is the point of the cell)
    const deep2 = frozenGame(&net, 167, .{ .selfplay = .deep2 });
    const teacher = frozenGame(&net, 167, .{ .teacher = .deep });
    try std.testing.expect(deep2.moves > 0);
    try std.testing.expectEqual(deep2.moves, teacher.moves);
    try std.testing.expectEqual(deep2.score, teacher.score);
    // `.deep3` plays the 3-ply row, so its moves differ from `.deep2`'s, but it spawns from the same rng
    // draws: the trace is populated and stays within one tile per move
    const deep3 = spawnTrace(&net, 167, .{ .teacher = .deep3 });
    try std.testing.expect(deep3[teacher_trace_moves - 1] != 0);
}

test "reused value cache returns the same moves as a fresh cache (#88)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    var warm: ValueCache = .{};
    var play_rng = std.Random.DefaultPrng.init(2048);
    const rng = play_rng.random();
    var state = GameState.gameStart(rng);
    for (0..30) |_| {
        var fresh: ValueCache = .{};
        var warm_stats: Stats = .{};
        var fresh_stats: Stats = .{};
        const fresh_move = bestMoveWithCache(&net, state, .deep, &fresh_stats, &fresh);
        const warm_move = bestMoveWithCache(&net, state, .deep, &warm_stats, &warm);
        try std.testing.expectEqual(fresh_move, warm_move);
        const dir = warm_move orelse break;
        _ = state.move(dir, rng);
    }
    // a repeated search on one board is mostly served from the warm workspace (the few
    // recomputes are the entries a slot collision evicted inside the first search)
    var once: Stats = .{};
    const once_move = bestMoveWithCache(&net, mid_board, .deep, &once, &warm);
    var twice: Stats = .{};
    const twice_move = bestMoveWithCache(&net, mid_board, .deep, &twice, &warm);
    try std.testing.expectEqual(once_move, twice_move);
    try std.testing.expect(once.leaves > 0);
    try std.testing.expect(twice.hits > 0);
    try std.testing.expect(twice.leaves < once.leaves);
}

test "trainGame is deterministic for a fixed seed" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = trainGame(&a, rng_a.random(), 0.001, null);
    _ = trainGame(&b, rng_b.random(), 0.001, null);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

test "death training drives values toward minus moves to game over (#101)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var net = Net.init(init_rng.random());
    var train_rng = std.Random.DefaultPrng.init(12);
    // 200 games at the 128/32 default: at 64 games the values had barely moved off 0
    for (0..200) |_| _ = try trainGameOpts(&net, train_rng.random(), 0.02, null, .{ .death = true });

    var play_rng = std.Random.DefaultPrng.init(13);
    const rng = play_rng.random();
    var state = GameState.gameStart(rng);
    var first_value: f64 = 0;
    var last_value: f64 = 0;
    var moves: u32 = 0;
    while (pickMove(&net, state, true)) |p| {
        if (moves == 0) first_value = p.value;
        last_value = p.value;
        moves += 1;
        _ = state.move(p.dir, rng);
    }
    try std.testing.expect(moves > 10);
    try std.testing.expect(first_value < last_value);
    try std.testing.expect(last_value < 0);
}

test "dump_record leaves the weights and the rng consumption unchanged" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    const plain = try trainGameOpts(&a, rng_a.random(), 0.003, null, .{});
    var dump: Dump = .{};
    var c = b;
    var rng_c = std.Random.DefaultPrng.init(12);
    const recorded = try trainGameOpts(&b, rng_b.random(), 0.003, null, .{ .dump_record = true, .dump = &dump });
    const again = try trainGameOpts(&c, rng_c.random(), 0.003, null, .{ .dump_record = true, .dump = &dump });
    try std.testing.expectEqual(plain.score, recorded.score);
    try std.testing.expectEqual(plain.moves, recorded.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    // recording is a pure side effect: a second identical game overwrites the same entries in the same order
    try std.testing.expectEqual(recorded.score, again.score);
    try std.testing.expectEqual(recorded.moves, again.moves);
    // a fresh net stays shallow, so most games record nothing; whatever it does record must be deep enough
    for (0..dump.len) |i| try std.testing.expect(core.maxTile(dump.boardAt(i)) >= dump_min_tile);
}

test "explore plays random legal moves and explore 0 keeps the greedy game (#224)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(21);
    const start = Net.init(init_rng.random());
    var plain_net = start;
    var plain_rng = std.Random.DefaultPrng.init(22);
    const plain = try trainGameOpts(&plain_net, plain_rng.random(), 0.003, null, .{});

    var zero_net = start;
    var zero_rng = std.Random.DefaultPrng.init(22);
    const zero = try trainGameOpts(&zero_net, zero_rng.random(), 0.003, null, .{ .explore = 0 });
    try std.testing.expectEqual(plain.score, zero.score);
    try std.testing.expectEqual(plain.moves, zero.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain_net), std.mem.asBytes(&zero_net));

    // explore = 1 never follows the policy, so the walk leaves the greedy game
    var wild_net = start;
    var wild_rng = std.Random.DefaultPrng.init(22);
    const wild = try trainGameOpts(&wild_net, wild_rng.random(), 0.003, null, .{ .explore = 1 });
    try std.testing.expect(wild.moves != plain.moves or wild.score != plain.score);
    try std.testing.expect(wild.moves > 0);

    // the random moves come from the game rng, so the same seed replays the same game
    var again_net = start;
    var again_rng = std.Random.DefaultPrng.init(22);
    const again = try trainGameOpts(&again_net, again_rng.random(), 0.003, null, .{ .explore = 1 });
    try std.testing.expectEqual(wild.moves, again.moves);
    try std.testing.expectEqual(wild.score, again.score);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&wild_net), std.mem.asBytes(&again_net));
}

test "warm_open skips training for the random opening and still trains the rest (#224)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(31);
    const start = Net.init(init_rng.random());
    var plain_net = start;
    var plain_rng = std.Random.DefaultPrng.init(32);
    const plain = try trainGameOpts(&plain_net, plain_rng.random(), 0.003, null, .{});

    var warm_net = start;
    var warm_rng = std.Random.DefaultPrng.init(32);
    const warm = try trainGameOpts(&warm_net, warm_rng.random(), 0.003, null, .{ .warm_open = 8 });
    try std.testing.expect(warm.moves != plain.moves or warm.score != plain.score);
    // the opening trains nothing, the greedy tail does: the net still moves away from `start`
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&start), std.mem.asBytes(&warm_net)));

    var again_net = start;
    var again_rng = std.Random.DefaultPrng.init(32);
    const again = try trainGameOpts(&again_net, again_rng.random(), 0.003, null, .{ .warm_open = 8 });
    try std.testing.expectEqual(warm.moves, again.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&warm_net), std.mem.asBytes(&again_net));
}

test "ft2 mixes one deep draw per self-play step and is deterministic" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var plain_net = a;
    var dump: Dump = .{};
    var first: Board = @splat(@splat(0));
    first[0][0] = dump_min_tile;
    first[0][1] = 4;
    var second: Board = @splat(@splat(0));
    second[2][2] = dump_min_tile * 2;
    second[3][0] = 2;
    dump.append(first);
    dump.append(second);

    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_plain = std.Random.DefaultPrng.init(12);
    const game = try trainGameOpts(&a, rng_a.random(), 0.001, null, .{ .deep_mix = true, .dump = &dump });
    const again = try trainGameOpts(&b, rng_b.random(), 0.001, null, .{ .deep_mix = true, .dump = &dump });
    _ = try trainGameOpts(&plain_net, rng_plain.random(), 0.001, null, .{});

    // one deep draw per self-play step, and no draw at all without the dump: 50% self-play / 50% deep
    try std.testing.expectEqual(@as(u64, game.moves) * 2, dump.draws.load(.monotonic));
    // same seed -> same games and byte-identical weights
    try std.testing.expectEqual(game.moves, again.moves);
    try std.testing.expectEqual(game.score, again.score);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    // the deep half is not a no-op: it changes the weights (and with them the rest of the game)
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&plain_net)));
}

test "restart games are deterministic and start from a deep position" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var plain_net = a;
    var dump: Dump = .{};
    var stored: Board = @splat(@splat(0));
    stored[0][0] = dump_min_tile;
    stored[0][1] = 128;
    dump.append(stored);

    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_plain = std.Random.DefaultPrng.init(12);
    const game = try trainGameOpts(&a, rng_a.random(), 0.001, null, .{ .restart = true, .dump = &dump });
    const again = try trainGameOpts(&b, rng_b.random(), 0.001, null, .{ .restart = true, .dump = &dump });
    const plain = try trainGameOpts(&plain_net, rng_plain.random(), 0.001, null, .{});

    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    try std.testing.expectEqual(game.moves, again.moves);
    try std.testing.expectEqual(game.score, again.score);
    // the restart half is a different trajectory: it starts from a 4096 board, not from two random tiles
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&plain_net)));
    try std.testing.expect(game.moves < plain.moves);
}

test "trainGame with diagnostic gives the same weights and records steps" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var diag: Diag = .{};
    _ = trainGame(&a, rng_a.random(), 0.001, null);
    _ = trainGame(&b, rng_b.random(), 0.001, &diag);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    var total: u64 = 0;
    for (diag.stats) |row| for (row) |s| {
        total += s.count;
    };
    try std.testing.expect(total > 0);
}

test "default trainGame weights match the recorded checksum (5 games, seeds 11/12)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var net = Net.init(init_rng.random());
    var rng = std.Random.DefaultPrng.init(12);
    for (0..5) |_| _ = trainGame(&net, rng.random(), 0.003, null);
    try std.testing.expectEqual(@as(u32, 3042928886), std.hash.Crc32.hash(std.mem.asBytes(&net)));
}

test "trainGameOpts with default options equals trainGame" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var a = Net.init(init_rng.random());
    var b = a;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = trainGame(&a, rng_a.random(), 0.003, null);
    _ = try trainGameOpts(&b, rng_b.random(), 0.003, null, .{});
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

test "td1 + greedy1 is the default self-play path, bit for bit (#158)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var default_opts = base;
    var explicit = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_c = std.Random.DefaultPrng.init(12);
    const plain = trainGame(&base, rng_a.random(), 0.003, null);
    const with_default = (try trainGameOpts(&default_opts, rng_b.random(), 0.003, null, .{})).score;
    const with_td1 = (try trainGameOpts(&explicit, rng_c.random(), 0.003, null, .{ .target = .td1, .selfplay = .greedy1 })).score;
    try std.testing.expectEqual(plain, with_default);
    try std.testing.expectEqual(plain, with_td1);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&default_opts));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&explicit));
}

test "search2, deep2 and tp2 train one game without NaN (#158)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const init = Net.init(init_rng.random());
    const variants = [_]Options{
        .{ .target = .search2 },
        .{ .selfplay = .deep2 },
        .{ .target = .search2, .selfplay = .deep2 },
    };
    for (variants) |opts| {
        var net = init;
        var rng = std.Random.DefaultPrng.init(12);
        const result = try trainGameOpts(&net, rng.random(), 0.003, null, opts);
        try std.testing.expect(result.score > 0);
        for (flat(&net)) |w| try std.testing.expect(std.math.isFinite(w));
        // the variant has to actually move the weights, otherwise it silently fell back to the default path
        try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&net), std.mem.asBytes(&init)));
    }
}

test "nstep = 1 reproduces TD(0) byte for byte" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var one = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    const td0 = try trainGameOpts(&base, rng_a.random(), 0.003, null, .{});
    const nstep = try trainGameOpts(&one, rng_b.random(), 0.003, null, .{ .nstep = 1 });
    try std.testing.expectEqual(td0, nstep);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&one));
}

test "nstep = 4 changes the weights, stays finite and is deterministic" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var plain = base;
    var four = base;
    var again = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_c = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&plain, rng_a.random(), 0.003, null, .{});
    _ = try trainGameOpts(&four, rng_b.random(), 0.003, null, .{ .nstep = 4 });
    _ = try trainGameOpts(&again, rng_c.random(), 0.003, null, .{ .nstep = 4 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain), std.mem.asBytes(&four)));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&four), std.mem.asBytes(&again));
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(&four))) |w| try std.testing.expect(std.math.isFinite(w));
}

test "nstep > 1 keeps a start mix, stays finite and is deterministic (#438)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var buffer: Dump = .{};
    var risky: Board = @splat(@splat(2));
    risky[0][0] = 2048;
    risky[core.BoardSize - 1][core.BoardSize - 1] = 0;
    buffer.offerRisk(risky);
    const one: Net = std.mem.zeroes(Net);
    const opts: Options = .{ .restart_percent = 40, .risk_restart = true, .dump = &buffer, .nstep = 4 };
    var prng = std.Random.DefaultPrng.init(11);
    var a = one;
    var b = one;
    _ = try trainGameOpts(&a, prng.random(), 0.003, null, opts);
    var prng2 = std.Random.DefaultPrng.init(11);
    _ = try trainGameOpts(&b, prng2.random(), 0.003, null, opts);
    for (flat(&a)) |w| try std.testing.expect(std.math.isFinite(w));
    try std.testing.expectEqualSlices(f64, flat(&a), flat(&b));
    // the window has to change the weights: TD(0) on the same start and seed is a different update
    var prng3 = std.Random.DefaultPrng.init(11);
    var c = one;
    _ = try trainGameOpts(&c, prng3.random(), 0.003, null, .{ .restart_percent = 40, .risk_restart = true, .dump = &buffer });
    try std.testing.expect(!std.mem.eql(f64, flat(&a), flat(&c)));
    // n = 1 on the same start mix must reproduce the TD(0) weights bit for bit
    var prng4 = std.Random.DefaultPrng.init(11);
    var d = one;
    _ = try trainGameOpts(&d, prng4.random(), 0.003, null, .{ .restart_percent = 40, .risk_restart = true, .dump = &buffer, .nstep = 1 });
    try std.testing.expectEqualSlices(f64, flat(&c), flat(&d));
}

test "nstep = 0 equals the default path" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var off = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&base, rng_a.random(), 0.003, null, .{});
    _ = try trainGameOpts(&off, rng_b.random(), 0.003, null, .{ .nstep = 0 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&off));
}

test "sweep_lambda = 0 keeps the replay sweep's TD(0) step byte for byte (#300)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var plain = base;
    var zero = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&plain, rng_a.random(), 0.003, null, .{ .replay_k = 8 });
    _ = try trainGameOpts(&zero, rng_b.random(), 0.003, null, .{ .replay_k = 8, .sweep_lambda = 0 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&zero));
}

test "sweep_lambda with replay_k = 1 matches the plain replay sweep (#300)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var td0 = base;
    var lam = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&td0, rng_a.random(), 0.003, null, .{ .replay_k = 1 });
    _ = try trainGameOpts(&lam, rng_b.random(), 0.003, null, .{ .replay_k = 1, .sweep_lambda = 0.7 });
    for (flatConst(&td0), flatConst(&lam)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-12);
}

test "sweep_lambda = 0.7 changes the weights, stays finite and is deterministic (#300)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var td0 = base;
    var lam = base;
    var again = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_c = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&td0, rng_a.random(), 0.003, null, .{ .replay_k = 8 });
    _ = try trainGameOpts(&lam, rng_b.random(), 0.003, null, .{ .replay_k = 8, .sweep_lambda = 0.7 });
    _ = try trainGameOpts(&again, rng_c.random(), 0.003, null, .{ .replay_k = 8, .sweep_lambda = 0.7 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&td0), std.mem.asBytes(&lam)));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&lam), std.mem.asBytes(&again));
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(&lam))) |w| try std.testing.expect(std.math.isFinite(w));
}

test "sweep_lambda = 0 leaves a non-replay run unchanged (#300)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var off = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&base, rng_a.random(), 0.003, null, .{});
    _ = try trainGameOpts(&off, rng_b.random(), 0.003, null, .{ .sweep_lambda = 0.7 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&off));
}

test "backward sweep changes the weights" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var back = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = trainGame(&base, rng_a.random(), 0.003, null);
    _ = try trainGameOpts(&back, rng_b.random(), 0.003, null, .{ .backward = true });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&base), std.mem.asBytes(&back)));
}

test "replay tail changes the weights and K=0 is off" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var replay = base;
    var off = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_c = std.Random.DefaultPrng.init(12);
    _ = trainGame(&base, rng_a.random(), 0.003, null);
    _ = try trainGameOpts(&replay, rng_b.random(), 0.003, null, .{ .replay_k = 30 });
    _ = try trainGameOpts(&off, rng_c.random(), 0.003, null, .{ .replay_k = 0 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&base), std.mem.asBytes(&replay)));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&off));
}

// lr = 0 makes every update a no-op, so the live net never moves. Any use of the frozen
// target for move selection would change the game; keeping score and moves equal proves the policy
// and the spawn tape still come from the live net.
test "frozen target leaves the live policy and spawn tape unchanged" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var target = base;
    target.b3 += 1;
    const target_before = target;
    var with_target = base;
    var live = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    const a = try trainGameOpts(&with_target, rng_a.random(), 0, null, .{ .target_net = &target });
    const b = try trainGameOpts(&live, rng_b.random(), 0, null, .{});
    try std.testing.expectEqual(b.score, a.score);
    try std.testing.expectEqual(b.moves, a.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&with_target));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&target_before), std.mem.asBytes(&target));
}

// The per-move path, the online half of the replay path (`replay_lr_scale = 0` leaves only
// the online updates at a nonzero rate) and the replay path itself all have to see the target. The
// same test asserts the target snapshot is never written during a game.
test "frozen target changes the online and replay updates without being mutated" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var target = base;
    target.b3 += 1;
    const target_before = target;

    var plain_with = base;
    var plain_without = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&plain_with, rng_a.random(), 0.003, null, .{ .target_net = &target });
    _ = try trainGameOpts(&plain_without, rng_b.random(), 0.003, null, .{});
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain_with), std.mem.asBytes(&plain_without)));

    var online_with = base;
    var online_without = base;
    var rng_c = std.Random.DefaultPrng.init(13);
    var rng_d = std.Random.DefaultPrng.init(13);
    _ = try trainGameOpts(&online_with, rng_c.random(), 0.003, null, .{ .target_net = &target, .replay_k = 30, .replay_lr_scale = 0 });
    _ = try trainGameOpts(&online_without, rng_d.random(), 0.003, null, .{ .replay_k = 30, .replay_lr_scale = 0 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&online_with), std.mem.asBytes(&online_without)));

    var replay_with = base;
    var replay_without = base;
    var rng_e = std.Random.DefaultPrng.init(14);
    var rng_f = std.Random.DefaultPrng.init(14);
    _ = try trainGameOpts(&replay_with, rng_e.random(), 0.003, null, .{ .target_net = &target, .replay_k = 30 });
    _ = try trainGameOpts(&replay_without, rng_f.random(), 0.003, null, .{ .replay_k = 30 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&replay_with), std.mem.asBytes(&replay_without)));

    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&target_before), std.mem.asBytes(&target));
}

test "priority pass changes the weights" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var base = Net.init(init_rng.random());
    var prio = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var pr: Priority = .{};
    _ = trainGame(&base, rng_a.random(), 0.003, null);
    _ = try trainGameOpts(&prio, rng_b.random(), 0.003, null, .{ .priority = &pr });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&base), std.mem.asBytes(&prio)));
    try std.testing.expect(pr.len > 0);
}

test "parallel training batch matches a serial run of the same game seeds" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 4;
    var init_rng = std.Random.DefaultPrng.init(77);
    var base = Net.init(init_rng.random());

    // Serial reference: game i uses seed (batch seed + i) from the same starting net,
    // then the batch result is net_start + mean(net_after_i - net_start), summed in game order.
    var units: [games]Net = undefined;
    for (&units, 0..) |*u, i| {
        u.* = base;
        var rng = std.Random.DefaultPrng.init(77 + i);
        _ = trainGame(u, rng.random(), 0.001, null);
    }
    const flat_len = @sizeOf(Net) / @sizeOf(f64);
    var sums: [flat_len]f64 = @splat(0);
    const start = flat(&base);
    for (&units) |*u| {
        for (flat(u), start, 0..) |v, s, k| sums[k] += v - s;
    }
    var serial = base;
    for (flat(&serial), start, sums) |*w, s, sum| w.* = s + sum / games;

    var par = base;
    const par_out = trainBatch(&par, 77, 0, games, 0.001, null);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&serial), std.mem.asBytes(&par));
    // : the batch reports the moves it played, so the `par` CLI line never prints `0 moves`.
    var serial_moves: u64 = 0;
    for (0..games) |i| {
        var rng = std.Random.DefaultPrng.init(77 + i);
        var u = base;
        serial_moves += (try trainGameOpts(&u, rng.random(), 0.001, null, .{})).moves;
    }
    try std.testing.expectEqual(serial_moves, par_out.moves);
}

test "batch_scale multiplies the merged delta so a batch does the work of its games (#137)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 4;
    var init_rng = std.Random.DefaultPrng.init(77);
    var base = Net.init(init_rng.random());

    // Same reconstruction as the plain batch test: the merged delta is the mean of the per-game
    // deltas, so `batch_scale = games` turns one batch step into the sum, which is what
    // `games` serial games' worth of update is (the linear scaling rule).
    var units: [games]Net = undefined;
    for (&units, 0..) |*u, i| {
        u.* = base;
        var rng = std.Random.DefaultPrng.init(77 + i);
        _ = trainGame(u, rng.random(), 0.001, null);
    }
    const flat_len = @sizeOf(Net) / @sizeOf(f64);
    var sums: [flat_len]f64 = @splat(0);
    const start = flat(&base);
    for (&units) |*u| {
        for (flat(u), start, 0..) |v, s, k| sums[k] += v - s;
    }

    var scaled_serial = base;
    for (flat(&scaled_serial), start, sums) |*w, s, sum| w.* = s + sum;

    var par = base;
    _ = try trainBatchOpts(&par, 77, 0, games, 0.001, null, .{ .batch_scale = @floatFromInt(games) });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&scaled_serial), std.mem.asBytes(&par));

    // 1.0 stays the historical mean (the plain batch test above pins the bytes).
    var unscaled = base;
    _ = try trainBatchOpts(&unscaled, 77, 0, games, 0.001, null, .{ .batch_scale = 1.0 });
    var mean_serial = base;
    for (flat(&mean_serial), start, sums) |*w, s, sum| w.* = s + sum / games;
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&mean_serial), std.mem.asBytes(&unscaled));
}

test "a zero step ceiling leaves serial and batch training bit-identical (#246)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(246);
    const base = Net.init(init_rng.random());
    var cache: Cache = .{};
    _ = forward(&base, sample_board, &cache);

    var plain = base;
    train(&plain, &cache, 0.7, 0.01);
    var zero = base;
    trainCapped(&zero, &cache, 0.7, 0.01, 0);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&zero));

    // the default Options carry both zeros, so an explicit zero batch is the historical batch
    const games = 3;
    var history = base;
    _ = trainBatch(&history, 246, 0, games, 0.003, null);
    var explicit = base;
    _ = try trainBatchOpts(&explicit, 246, 0, games, 0.003, null, .{ .grad_clip = 0, .step_clip = 0 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&history), std.mem.asBytes(&explicit));
}

test "grad clip bounds the L2 norm of one merged batch step (#246)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 4;
    var init_rng = std.Random.DefaultPrng.init(246);
    const base = Net.init(init_rng.random());

    var plain = base;
    _ = try trainBatchOpts(&plain, 246, 0, games, 0.003, null, .{});
    var norm2: f64 = 0;
    for (flat(&plain), flatConst(&base)) |a, b| norm2 += (a - b) * (a - b);
    const norm = @sqrt(norm2);
    try std.testing.expect(norm > 0);

    const cap = norm / 4;
    var capped = base;
    _ = try trainBatchOpts(&capped, 246, 0, games, 0.003, null, .{ .grad_clip = cap });
    const scale = cap / norm;
    var capped_norm2: f64 = 0;
    for (flat(&capped), flat(&plain), flatConst(&base)) |a, p, b| {
        // one scale for the whole delta: the direction of the step survives
        try std.testing.expectApproxEqRel((p - b) * scale, a - b, 1e-6);
        capped_norm2 += (a - b) * (a - b);
    }
    try std.testing.expectApproxEqRel(cap, @sqrt(capped_norm2), 1e-6);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain), std.mem.asBytes(&capped)));
}

test "par + Adam takes one bounded step per batch (#231)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 2;
    var init_rng = std.Random.DefaultPrng.init(77);
    var base = Net.init(init_rng.random());
    var state: Adam = .{};
    var net = base;
    _ = try trainBatchOpts(&net, 77, 0, games, 0.003, null, .{ .adam = &state, .adam_lr = 0.01 });
    try std.testing.expectEqual(@as(u64, 1), state.t);
    for (flat(&net)) |w| try std.testing.expect(std.math.isFinite(w));
    // the gradient scale never enters the step: |dw| <= adam_lr whatever the batch delta was
    for (flat(&net), flatConst(&base)) |w, s| try std.testing.expect(@abs(w - s) <= 0.0101);
}

test "parallel training batch with variant opts matches a serial run of the same game seeds" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 4;
    // symmetric per-move updates and the post-game replay pass take different branches of trainGameOpts
    const variants = [_]Options{ .{ .symmetry = true }, .{ .replay_k = 4 } };
    for (variants) |opts| {
        var init_rng = std.Random.DefaultPrng.init(77);
        var base = Net.init(init_rng.random());

        // Serial reference (same reconstruction as the plain batch test), one trainGameOpts per game.
        var units: [games]Net = undefined;
        for (&units, 0..) |*u, i| {
            u.* = base;
            var rng = std.Random.DefaultPrng.init(77 + i);
            _ = try trainGameOpts(u, rng.random(), 0.001, null, opts);
        }
        const flat_len = @sizeOf(Net) / @sizeOf(f64);
        var sums: [flat_len]f64 = @splat(0);
        const start = flat(&base);
        for (&units) |*u| {
            for (flat(u), start, 0..) |v, s, k| sums[k] += v - s;
        }
        var serial = base;
        for (flat(&serial), start, sums) |*w, s, sum| w.* = s + sum / games;

        var par = base;
        _ = try trainBatchOpts(&par, 77, 0, games, 0.001, null, opts);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&serial), std.mem.asBytes(&par));
    }
}

test "move cap leaves a normal game bit-identical and stops a long one (#242)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(242);
    const start = Net.init(init_rng.random());

    // The cap is on by default but 100,000 is far past a real game: nothing about a normal run moves,
    // including the rng draws left after the game (same spawn tape, same training, same `moves`).
    var plain_net = start;
    var plain_rng = std.Random.DefaultPrng.init(243);
    const plain = try trainGameOpts(&plain_net, plain_rng.random(), 0.003, null, .{});
    try std.testing.expect(!plain.capped);
    try std.testing.expect(plain.moves < default_move_cap);

    var same_net = start;
    var same_rng = std.Random.DefaultPrng.init(243);
    const same = try trainGameOpts(&same_net, same_rng.random(), 0.003, null, .{ .move_cap = default_move_cap });
    try std.testing.expectEqual(plain.score, same.score);
    try std.testing.expectEqual(plain.moves, same.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain_net), std.mem.asBytes(&same_net));
    try std.testing.expectEqual(plain_rng.random().uintLessThan(u64, 1_000_000), same_rng.random().uintLessThan(u64, 1_000_000));

    // A frozen (lr = 0) game has a fixed policy, so half its length is a cap the same spawn tape must hit.
    const frozen = frozenGame(&start, 243, .{});
    const cap: u32 = @max(1, frozen.moves / 2);
    var short_net = start;
    var short_rng = std.Random.DefaultPrng.init(243);
    const short = try trainGameOpts(&short_net, short_rng.random(), 0, null, .{ .move_cap = cap });
    try std.testing.expect(short.capped);
    try std.testing.expectEqual(cap, short.moves);
    // 0 disables the cap, so the same game runs to its normal end
    const uncapped = frozenGame(&start, 243, .{ .move_cap = 0 });
    try std.testing.expect(!uncapped.capped);
    try std.testing.expectEqual(frozen.moves, uncapped.moves);
}

test "the parallel batch reports and aggregates the capped game (#242)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 4;
    const cap: u32 = 20;
    var init_rng = std.Random.DefaultPrng.init(242);
    const base = Net.init(init_rng.random());

    var par = base;
    const out = try trainBatchOpts(&par, 242, 0, games, 0.003, null, .{ .move_cap = cap });

    // Same games serially: one capped game must not hide the other games' moves from the batch.
    var serial_moves: u64 = 0;
    var capped_game: ?usize = null;
    var capped_moves: u32 = 0;
    for (0..games) |i| {
        var unit = base;
        var rng = std.Random.DefaultPrng.init(trainingSeed(242, i));
        const game = try trainGameOpts(&unit, rng.random(), 0.003, null, .{ .move_cap = cap });
        serial_moves += game.moves;
        if (game.capped and capped_game == null) {
            capped_game = i;
            capped_moves = game.moves;
        }
    }
    try std.testing.expect(capped_game != null);
    try std.testing.expectEqual(capped_game, out.capped_game);
    try std.testing.expectEqual(capped_moves, out.capped_moves);
    try std.testing.expectEqual(serial_moves, out.moves);
    try std.testing.expectEqual(cap, out.capped_moves);
}

test "symmetry=false and lambda=0 reproduce the recorded checksum (5 games, seeds 11/12)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    var net = Net.init(init_rng.random());
    var rng = std.Random.DefaultPrng.init(12);
    for (0..5) |_| _ = try trainGameOpts(&net, rng.random(), 0.003, null, .{ .symmetry = false, .lambda = 0 });
    try std.testing.expectEqual(@as(u32, 3042928886), std.hash.Crc32.hash(std.mem.asBytes(&net)));
}

test "id_margin stops the deepening when the start depth's move is not a near tie (#188)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(3191);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    // a huge budget and a zero margin: any positive gap at ply 2 ends the search at ply 2
    var tight_stats: Stats = .{};
    var tight_cache: ValueCache = .{};
    const tight = deepMoveId(vfn, mid_board, &tight_stats, &tight_cache, null, phaseDepth(.deep, mid_board.board), 5_000_000, false, null, 0, 0);
    // without the margin the same budget goes deeper, so the cut is what saved the leaves
    var open_stats: Stats = .{};
    var open_cache: ValueCache = .{};
    const open = deepMoveId(vfn, mid_board, &open_stats, &open_cache, null, phaseDepth(.deep, mid_board.board), 5_000_000, false, null, 0, null);
    try std.testing.expect(tight.ply == 2);
    try std.testing.expect(open.ply > tight.ply);
    try std.testing.expect(tight.leaves < open.leaves);
}

test "id_margin = null and a wide margin keep every iteration (#188)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(3193);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var plain_stats: Stats = .{};
    var plain_cache: ValueCache = .{};
    const plain = deepMoveId(vfn, mid_board, &plain_stats, &plain_cache, null, phaseDepth(.deep, mid_board.board), 200_000, false, null, 0, null);
    // a margin no root gap can exceed never triggers the cut, so the search is the same one
    var wide_stats: Stats = .{};
    var wide_cache: ValueCache = .{};
    const wide = deepMoveId(vfn, mid_board, &wide_stats, &wide_cache, null, phaseDepth(.deep, mid_board.board), 200_000, false, null, 0, 1e9);
    try std.testing.expectEqual(plain.dir, wide.dir);
    try std.testing.expectEqual(plain.ply, wide.ply);
    try std.testing.expectEqual(plain.leaves, wide.leaves);
}

test "symmetry and symlam change the weights (smoke)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(11);
    const base = Net.init(init_rng.random());
    var plain = base;
    var sym = base;
    var symlam = base;
    var rng_a = std.Random.DefaultPrng.init(12);
    var rng_b = std.Random.DefaultPrng.init(12);
    var rng_c = std.Random.DefaultPrng.init(12);
    _ = try trainGameOpts(&plain, rng_a.random(), 0.003, null, .{});
    _ = try trainGameOpts(&sym, rng_b.random(), 0.003, null, .{ .symmetry = true });
    _ = try trainGameOpts(&symlam, rng_c.random(), 0.003, null, .{ .symmetry = true, .lambda = 0.7 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain), std.mem.asBytes(&sym)));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&sym), std.mem.asBytes(&symlam)));
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(&symlam))) |w| try std.testing.expect(std.math.isFinite(w));
}

test "staged self-play training is deterministic for a fixed seed" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_a = std.Random.DefaultPrng.init(19);
    var init_b = std.Random.DefaultPrng.init(19);
    const staged_a = try heapStaged(std.testing.allocator, init_a.random());
    defer std.testing.allocator.destroy(staged_a);
    const staged_b = try heapStaged(std.testing.allocator, init_b.random());
    defer std.testing.allocator.destroy(staged_b);
    const before = try std.testing.allocator.create(Staged);
    defer std.testing.allocator.destroy(before);
    before.* = staged_a.*;
    var rng_a = std.Random.DefaultPrng.init(23);
    var rng_b = std.Random.DefaultPrng.init(23);
    const game_a = trainGameStaged(staged_a, rng_a.random(), 0.003);
    const game_b = trainGameStaged(staged_b, rng_b.random(), 0.003);
    try std.testing.expectEqual(game_a, game_b);
    for (staged_a.nets, staged_b.nets) |a, b| try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&before.nets), std.mem.asBytes(&staged_a.nets)));
}

test "dist takes one regression step per self-play step on average (#175)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(97);
    const rng = prng.random();
    const net = Net.init(rng);
    const buffer = try testTeachers();
    defer std.testing.allocator.destroy(buffer);
    var board: Board = @splat(@splat(0));
    board[0][0] = 4096;
    buffer.append(board, 2.0);
    buffer.append(board, 0.5);
    const opts: Options = .{ .distill = buffer };
    var rng_a = std.Random.DefaultPrng.init(11);
    var rng_b = std.Random.DefaultPrng.init(11);
    var a = net;
    var b = net;
    const game = try trainGameOpts(&a, rng_a.random(), 0.001, null, opts);
    const again = try trainGameOpts(&b, rng_b.random(), 0.001, null, opts);
    try std.testing.expectEqual(game.moves, again.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    // the mix is observable and is not the plain path: draws > 0 and the net moved
    try std.testing.expect(buffer.draws > 0);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&net), std.mem.asBytes(&a)));
    // one regression step per move, and the drawn board is the afterstate the dump stored (not the
    // post-spawn completion), so `dist` labels `V` on the same domain the policy and the TD half use
    try std.testing.expectEqual(game.moves * 2, buffer.draws);
    // without the buffer the path is the plain one (the games differ: `dist` draws one extra rng value
    // per move for the teacher step, so only the net is comparable, not the move count)
    var plain = net;
    var rng_c = std.Random.DefaultPrng.init(11);
    _ = try trainGameOpts(&plain, rng_c.random(), 0.001, null, .{});
    try std.testing.expectEqual(game.moves * 2, buffer.draws);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&plain)));
}

test "distill_every thins the teacher mix and distill_lr does not change the TD half (#206)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(98);
    const rng = prng.random();
    const net = Net.init(rng);
    var board: Board = @splat(@splat(0));
    board[0][0] = 4096;
    // `distill_every = 4`: one regression per four self-play steps, so the draws are about moves/4
    const thinned = try testTeachers();
    defer std.testing.allocator.destroy(thinned);
    thinned.append(board, 2.0);
    var thinned_net = net;
    var rng_a = std.Random.DefaultPrng.init(11);
    const thinned_game = try trainGameOpts(&thinned_net, rng_a.random(), 0.001, null, .{ .distill = thinned, .distill_every = 4 });
    try std.testing.expect(thinned.draws > 0);
    try std.testing.expect(thinned.draws <= thinned_game.moves);
    // every = 1 is the dense mix, so the same game draws strictly more teacher steps than every = 4
    const dense = try testTeachers();
    defer std.testing.allocator.destroy(dense);
    dense.append(board, 2.0);
    var dense_net = net;
    var rng_b = std.Random.DefaultPrng.init(11);
    const dense_game = try trainGameOpts(&dense_net, rng_b.random(), 0.001, null, .{ .distill = dense, .distill_every = 1 });
    try std.testing.expectEqual(dense_game.moves, dense.draws);
    try std.testing.expect(dense.draws > thinned.draws);
    // `distill_lr` only rescales the teacher step: with a teacher buffer that is never drawn the TD half
    // is bit-identical (the rate is read only inside `distStep`)
    const empty = try testTeachers();
    defer std.testing.allocator.destroy(empty);
    var a = net;
    var b = net;
    var rng_c = std.Random.DefaultPrng.init(11);
    var rng_d = std.Random.DefaultPrng.init(11);
    _ = try trainGameOpts(&a, rng_c.random(), 0.001, null, .{ .distill = empty });
    _ = try trainGameOpts(&b, rng_d.random(), 0.001, null, .{ .distill = empty, .distill_lr = 1e-5 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

test "par accepts shape and matches the serial games (#277)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    const games = 2;
    const opts = Options{ .shape_c = 0.5 };
    var init_rng = std.Random.DefaultPrng.init(277);
    var base = Net.init(init_rng.random());

    var units: [games]Net = undefined;
    for (&units, 0..) |*u, i| {
        u.* = base;
        var rng = std.Random.DefaultPrng.init(277 + i);
        _ = try trainGameOpts(u, rng.random(), 0.001, null, opts);
    }
    const flat_len = @sizeOf(Net) / @sizeOf(f64);
    var sums: [flat_len]f64 = @splat(0);
    const start = flat(&base);
    for (&units) |*u| {
        for (flat(u), start, 0..) |v, s, k| sums[k] += v - s;
    }
    var serial = base;
    for (flat(&serial), start, sums) |*w, s, sum| w.* = s + sum / games;

    var par = base;
    _ = try trainBatchOpts(&par, 277, 0, games, 0.001, null, opts);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&serial), std.mem.asBytes(&par));
}

test "explicit shape_c zero trains exactly like base, serial and par (#277)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(277);
    const base = Net.init(init_rng.random());

    var plain = base;
    var zero = base;
    for (0..2) |i| {
        var plain_rng = std.Random.DefaultPrng.init(277 + i);
        var zero_rng = std.Random.DefaultPrng.init(277 + i);
        _ = trainGame(&plain, plain_rng.random(), 0.001, null);
        _ = try trainGameOpts(&zero, zero_rng.random(), 0.001, null, .{ .shape_c = 0 });
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&zero));

    var plain_par = base;
    var zero_par = base;
    _ = trainBatch(&plain_par, 277, 0, 3, 0.001, null);
    _ = try trainBatchOpts(&zero_par, 277, 0, 3, 0.001, null, .{ .shape_c = 0 });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain_par), std.mem.asBytes(&zero_par));
}

test "shape refuses variants that would drop the shaped reward (#277)" {
    if (!nn.slow_tests) return error.SkipZigTest;
    var init_rng = std.Random.DefaultPrng.init(277);
    try validateOptions(.{});
    try validateOptions(.{ .shape_c = 0, .replay_k = 30, .backward = true });
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .replay_k = 30 }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .nstep = 4 }));
    var target_net = Net.init(init_rng.random());
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .target_net = &target_net }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .teacher = .deep }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .backward = true }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .death = true }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .rsym = true }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .lambda = 0.7 }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .target = .search2 }));
    try std.testing.expectError(error.ShapeRequiresPlainTd1, validateOptions(.{ .shape_c = 1, .selfplay = .deep2 }));

    var net = Net.init(init_rng.random());
    var rng = std.Random.DefaultPrng.init(280);
    try std.testing.expectError(error.ShapeRequiresPlainTd1, trainGameOpts(&net, rng.random(), 0.001, null, .{ .shape_c = 1, .replay_k = 30 }));
}
