const std = @import("std");
const core = @import("core");
const nn = @import("nn");

pub fn main(init: std.process.Init) !void {
    const net = try nn.parse(@embedFile("nn_weights.bin"));
    var board: core.Board = .{
        .{ 1024, 512, 256, 128 }, .{ 64, 32, 16, 8 },
        .{ 4, 8, 16, 0 },         .{ 2, 0, 0, 0 },
    };
    // `mergeLine` cost, measured in the same process as `leafl32` below so the ratio of the two is
    // comparable across builds even when the machine clock drifts.
    {
        var lines: [4096]u16 = undefined;
        var state: u64 = 0x9e3779b97f4a7c15;
        for (&lines) |*l| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            l.* = @as(u16, @intCast(state & 0xf)) | @as(u16, @intCast((state >> 8) & 0xf)) << 4 |
                @as(u16, @intCast((state >> 16) & 0xf)) << 8 | @as(u16, @intCast((state >> 24) & 0xf)) << 12;
        }
        var touch: u64 = 0;
        const merge_iterations: usize = 1_000_000;
        const merge_start = std.Io.Clock.awake.now(init.io);
        for (0..merge_iterations) |i| {
            const key = lines[i % lines.len];
            var line: [core.BoardSize]core.Tile = undefined;
            inline for (&line, 0..) |*cell, c| {
                const exp: u4 = @truncate(key >> @intCast(c * 4));
                cell.* = if (exp == 0) 0 else @as(core.Tile, 1) << exp;
            }
            const merged = core.mergeLine(line);
            touch +%= merged.line[0] + merged.score_delta;
        }
        const merge_ns = merge_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("merge: {d} iterations, {d:.2} ns/call, sum={d}\n", .{ merge_iterations, @as(f64, @floatFromInt(merge_ns)) / @as(f64, @floatFromInt(merge_iterations)), touch });
    }
    var cache: nn.Cache = .{};
    var sum: f64 = 0;
    const iterations: usize = 1_000_000;
    // `forward` is the recipe (what training runs, scalar unless -Dnn-simd), `leaf` is what the
    // search pays for every position it evaluates.
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |i| {
        board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
        sum += nn.forward(&net, board, &cache);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    std.debug.print("forward: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(iterations)), sum });
    const leaf_start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |i| {
        board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
        sum += nn.forwardLeaf(&net, board, &cache);
    }
    const leaf_ns = leaf_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    std.debug.print("leaf: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(leaf_ns)) / @as(f64, @floatFromInt(iterations)), sum });
    // The f32 net is a build option, so its timing line only exists in a `-Dnn-f32` build.
    if (comptime nn.f32_weights) {
        const net32 = nn.toF32(&net);
        const f32_start = std.Io.Clock.awake.now(init.io);
        for (0..iterations) |i| {
            board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
            sum += nn.forwardLeafF32(&net32, board, &cache);
        }
        const f32_ns = f32_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("leafl32: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(f32_ns)) / @as(f64, @floatFromInt(iterations)), sum });
        // The same leaf with the second layer as one dot per output: both layouts in one
        // process, so the ratio between the two lines survives a busy machine.
        const row_start = std.Io.Clock.awake.now(init.io);
        for (0..iterations) |i| {
            board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
            sum += nn.forwardLeafF32Rows(&net32, board, &cache);
        }
        const row_ns = row_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("leafl32_rows: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(row_ns)) / @as(f64, @floatFromInt(iterations)), sum });
        // (#429) Two boards per call, reported per leaf so the pair of lines compares directly: the
        // status quo is two `leafl32` calls in one loop iteration, the experiment is one call whose
        // two first layers interleave. If batching is worth anything, `leafl32_pair` is the win.
        {
            var pair_board = board;
            var touch_a: f64 = 0;
            var touch_b: f64 = 0;
            const batch_start = std.Io.Clock.awake.now(init.io);
            for (0..iterations) |i| {
                board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
                pair_board[0][0] = @as(u32, 2) << @as(u5, @intCast((i + 5) % 12));
                touch_a += nn.forwardLeafF32(&net32, board, &cache);
                touch_b += nn.forwardLeafF32(&net32, pair_board, &cache);
            }
            const batch_ns = batch_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("leafl32_pairs: {d} pairs, {d:.2} ns/leaf, sum={d:.6}/{d:.6}\n", .{ iterations, @as(f64, @floatFromInt(batch_ns)) / @as(f64, @floatFromInt(2 * iterations)), touch_a, touch_b });
            var paired_a: f64 = 0;
            var paired_b: f64 = 0;
            const pair_start2 = std.Io.Clock.awake.now(init.io);
            for (0..iterations) |i| {
                board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
                pair_board[0][0] = @as(u32, 2) << @as(u5, @intCast((i + 5) % 12));
                const values = nn.forwardLeafF32Pair(&net32, board, pair_board);
                paired_a += values[0];
                paired_b += values[1];
            }
            const pair_ns2 = pair_start2.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("leafl32_pair1: {d} pairs, {d:.2} ns/leaf, sum={d:.6}/{d:.6}\n", .{ iterations, @as(f64, @floatFromInt(pair_ns2)) / @as(f64, @floatFromInt(2 * iterations)), paired_a, paired_b });
        }
        // (#422) The two-cell first-layer LUT: eight precomputed pair rows per leaf instead of sixteen
        // `w1` rows. The table is 1 MiB against `w1`'s 256 KiB, so the build time and the random-board
        // line below are what decide whether halving the adds pays for the cold working set.
        var lut_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer lut_arena.deinit();
        const lut_build_start = std.Io.Clock.awake.now(init.io);
        const pair_lut = nn.buildPairLut(lut_arena.allocator(), &net32) catch unreachable;
        const lut_build_ns = lut_build_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("pairlut_build: {d} bytes, {d:.2} ms\n", .{ pair_lut.len * @sizeOf(f32), @as(f64, @floatFromInt(lut_build_ns)) / 1e6 });
        const pair_start = std.Io.Clock.awake.now(init.io);
        for (0..iterations) |i| {
            board[3][3] = @as(u32, 2) << @as(u5, @intCast(i % 12));
            sum += nn.forwardLeafF32PairLut(&net32, pair_lut, board);
        }
        const pair_ns = pair_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("leafl32_pairlut: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(pair_ns)) / @as(f64, @floatFromInt(iterations)), sum });
        // `leafl32` again, but over boards the loop keeps changing: a leaf in a real search never
        // sees the same board twice, so its 16 weight rows are cold-ish and this is the honest
        // per-leaf figure. The gap to `leafl32` is the row-load traffic.
        {
            var state: u64 = 0x243f6a8885a308d3;
            var rand_board: [4][4]u32 = board;
            const rand_start = std.Io.Clock.awake.now(init.io);
            for (0..iterations) |_| {
                for (0..core.BoardCellCount) |cell| {
                    state = state *% 6364136223846793005 +% 1442695040888963407;
                    const exp: u5 = @intCast((state >> 33) % 13);
                    rand_board[cell / core.BoardSize][cell % core.BoardSize] = if (exp == 0) 0 else @as(u32, 2) << (exp - 1);
                }
                sum += nn.forwardLeafF32(&net32, rand_board, &cache);
            }
            const rand_ns = rand_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("leafl32_rand: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(rand_ns)) / @as(f64, @floatFromInt(iterations)), sum });
        }
        // (#422) The same random boards through the pair LUT: its working set is four times `w1`'s, so
        // this is the line that says whether the precompute survives a search that never reuses a board.
        {
            var state: u64 = 0x452821e638d01377;
            var rand_board: [4][4]u32 = board;
            const rand_pair_start = std.Io.Clock.awake.now(init.io);
            for (0..iterations) |_| {
                for (0..core.BoardCellCount) |cell| {
                    state = state *% 6364136223846793005 +% 1442695040888963407;
                    const exp: u5 = @intCast((state >> 33) % 13);
                    rand_board[cell / core.BoardSize][cell % core.BoardSize] = if (exp == 0) 0 else @as(u32, 2) << (exp - 1);
                }
                sum += nn.forwardLeafF32PairLut(&net32, pair_lut, rand_board);
            }
            const rand_pair_ns = rand_pair_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("leafl32_pairlut_rand: {d} iterations, {d:.2} ns/call, sum={d:.6}\n", .{ iterations, @as(f64, @floatFromInt(rand_pair_ns)) / @as(f64, @floatFromInt(iterations)), sum });
        }
        // What the search pays before any forward: `keyOfDepthSym` (the 16-cell FNV chain) plus the
        // direct-mapped probe. Same board every time, so this is the hit path with no forward; the
        // miss path adds `leafl32` and one store.
        const lookup_cache = nn.sharedValueCache();
        var stats: nn.Stats = .{};
        const vfn = nn.Value{ .f32 = &net32 };
        const lookup_start = std.Io.Clock.awake.now(init.io);
        for (0..iterations) |i| {
            // The board has to change or the hash is loop-invariant and folds to one probe; 12
            // boards keep every lookup a hit, so this times the key and the probe, not the forward.
            board[0][1] = @as(u32, 2) << @as(u5, @intCast(i % 12));
            std.mem.doNotOptimizeAway(&board);
            sum += lookup_cache.getValueAtDepthSym(vfn, board, .{}, false, &stats);
        }
        const lookup_ns = lookup_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("lookup_hit: {d} iterations, {d:.2} ns/call, sum={d:.6}, hits={d}\n", .{ iterations, @as(f64, @floatFromInt(lookup_ns)) / @as(f64, @floatFromInt(iterations)), sum, stats.hits });
        // The whole game as the eval runs it: `playValueOpts` with the `.deep` phase schedule, the
        // same entry `nn_main` times. This is the harness's metric measured in-process, so a few per
        // cent of change is visible without the box's drift, and the counters come from `PlayResult`.
        var prng = std.Random.DefaultPrng.init(9200);
        const play_start = std.Io.Clock.awake.now(init.io);
        const played = nn.playValueOpts(vfn, prng.random(), .deep, .{});
        const play_ns = play_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        // (#422) The same game with the pair LUT installed, so the two `search_deep` lines differ only
        // in the first layer of every leaf. The value cache is keyed by board, not by leaf, so both
        // runs take the same hits.
        nn.setPairLutTable(pair_lut, &net32);
        defer nn.setPairLutTable(null, null);
        var prng_pair = std.Random.DefaultPrng.init(9200);
        const pair_play_start = std.Io.Clock.awake.now(init.io);
        const pair_played = nn.playValueOpts(vfn, prng_pair.random(), .deep, .{});
        const pair_play_ns = pair_play_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        std.debug.print("search_deep_pairlut: {d} moves, {d:.0} ns/move, score={d}, tile={d}, leaves={d}, leaves/move={d:.1}\n", .{ pair_played.moves, @as(f64, @floatFromInt(pair_play_ns)) / @as(f64, @floatFromInt(@max(pair_played.moves, 1))), pair_played.score, pair_played.max_tile, pair_played.leaves, @as(f64, @floatFromInt(pair_played.leaves)) / @as(f64, @floatFromInt(@max(pair_played.moves, 1))) });
        std.debug.print("search_deep: {d} moves, {d:.0} ns/move, score={d}, tile={d}, leaves={d}, leaves/move={d:.1}, values/move={d:.1}, chances/move={d:.1}, branches/move={d:.1}\n", .{ played.moves, @as(f64, @floatFromInt(play_ns)) / @as(f64, @floatFromInt(@max(played.moves, 1))), played.score, played.max_tile, played.leaves, @as(f64, @floatFromInt(played.leaves)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.value_nodes)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.chance_nodes)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.branches)) / @as(f64, @floatFromInt(@max(played.moves, 1))) });
    }
}
