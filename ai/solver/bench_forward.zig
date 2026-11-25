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
        std.debug.print("search_deep: {d} moves, {d:.0} ns/move, score={d}, tile={d}, leaves={d}, leaves/move={d:.1}, values/move={d:.1}, chances/move={d:.1}, branches/move={d:.1}\n", .{ played.moves, @as(f64, @floatFromInt(play_ns)) / @as(f64, @floatFromInt(@max(played.moves, 1))), played.score, played.max_tile, played.leaves, @as(f64, @floatFromInt(played.leaves)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.value_nodes)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.chance_nodes)) / @as(f64, @floatFromInt(@max(played.moves, 1))), @as(f64, @floatFromInt(played.branches)) / @as(f64, @floatFromInt(@max(played.moves, 1))) });
    }
}
