//! int8 / int16 hidden→output dot kernels against the shipped f32 one (#425).
//!
//! The leaf's forward already runs f32x4; #425 asks whether quantising the hidden→output dot to int8
//! (extended to i16 so a SIMD dot exists at all) buys anything, and what it costs in value error. This
//! bench answers the measurement half: same weights, same hidden vectors, three kernels.
const std = @import("std");
const core = @import("core");
const nn = @import("nn");
const qleaf = @import("qleaf");

fn dotF64(a: []const f64, b: []const f64) f64 {
    const V = @Vector(8, f64);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) acc += @as(V, a[i..][0..8].*) * @as(V, b[i..][0..8].*);
    var sum: f64 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// i16 products into i32 lanes in pairs — the shape WebAssembly's `i32x4.dot_i16x8_s` computes, so the
/// backend has the chance to emit it. The i32 accumulator is the whole overflow story: 8 lanes of
/// |a|,|b| <= 32767 pair up to at most 4 * 2^30 per lane before the horizontal add.
fn dotI16(a: []const i16, b: []const i16) i32 {
    const V = @Vector(8, i16);
    const W = @Vector(8, i32);
    var acc: W = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const x: W = @as(V, a[i..][0..8].*);
        const y: W = @as(V, b[i..][0..8].*);
        acc += x * y;
    }
    var sum: i32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += @as(i32, a[i]) * @as(i32, b[i]);
    return sum;
}

/// int8 inputs, widened by one shift (the `i8x16` → `i16x8` extend WebAssembly needs) then the same
/// kernel. This is the path #425 asks about: there is no int8 dot, so the win can only come from
/// carrying twice the lanes per register through the extend.
fn dotI8(a: []const i8, b: []const i8) i32 {
    const V = @Vector(16, i8);
    const W = @Vector(16, i32);
    var acc: W = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const x: W = @as(V, a[i..][0..16].*);
        const y: W = @as(V, b[i..][0..16].*);
        acc += x * y;
    }
    var sum: i32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += @as(i32, a[i]) * @as(i32, b[i]);
    return sum;
}

/// Symmetric per-vector quantisation: `scale = max|x| / top`, zero point stays 0 because the activations
/// and weights are signed and the net has no asymmetric offset to preserve.
fn quantize(comptime T: type, top: f64, src: []const f64, dst: []T) f64 {
    var max: f64 = 0;
    for (src) |x| max = @max(max, @abs(x));
    if (max == 0) {
        @memset(dst, 0);
        return 1;
    }
    const scale = max / top;
    for (src, dst) |x, *d| d.* = @intFromFloat(@round(x / scale));
    return scale;
}

pub fn main(init: std.process.Init) !void {
    const net = try nn.parse(@embedFile("nn_weights.bin"));
    // Hidden vectors from real play: random walks from the opening, one `a2` per board.
    const samples = 512;
    const alloc = init.gpa;
    const hidden = try alloc.alloc(f64, samples * nn.h2_size);
    defer alloc.free(hidden);
    const board: core.Board = .{
        .{ 1024, 512, 256, 128 }, .{ 64, 32, 16, 8 },
        .{ 4, 8, 16, 0 },         .{ 2, 0, 0, 0 },
    };
    var rng = std.Random.DefaultPrng.init(0x425);
    var state = core.GameState{ .board = board, .score = 0 };
    var cache: nn.Cache = .{};
    var kept: usize = 0;
    while (kept < samples) {
        _ = nn.forward(&net, state.board, &cache);
        @memcpy(hidden[kept * nn.h2_size ..][0..nn.h2_size], cache.a2[0..nn.h2_size]);
        kept += 1;
        var moved: usize = 1;
        while (moved < 40) : (moved += 1) {
            const dirs = [_]core.Direction{ .up, .left, .down, .right };
            const dir = dirs[rng.random().uintLessThan(usize, 4)];
            if (state.move(dir, rng.random()).changed) break;
        }
        if (moved == 40) state = .{ .board = board, .score = 0 };
    }

    const w3 = net.w3[0..nn.h2_size];
    const i16_a = try alloc.alloc(i16, nn.h2_size);
    const i16_w = try alloc.alloc(i16, nn.h2_size);
    const i8_a = try alloc.alloc(i8, nn.h2_size);
    const i8_w = try alloc.alloc(i8, nn.h2_size);
    defer alloc.free(i16_a);
    defer alloc.free(i16_w);
    defer alloc.free(i8_a);
    defer alloc.free(i8_w);
    const scale_w16 = quantize(i16, 32767, w3, i16_w);
    const scale_w8 = quantize(i8, 127, w3, i8_w);

    // Value error: each kernel's dequantised dot against the f64 reference, over the real hidden vectors.
    var worst16: f64 = 0;
    var worst8: f64 = 0;
    var mean8: f64 = 0;
    for (0..samples) |s| {
        const a = hidden[s * nn.h2_size ..][0..nn.h2_size];
        const scale_a16 = quantize(i16, 32767, a, i16_a);
        const scale_a8 = quantize(i8, 127, a, i8_a);
        const reference = dotF64(w3, a);
        const v16 = @as(f64, @floatFromInt(dotI16(i16_w, i16_a))) * (scale_w16 * scale_a16);
        const v8 = @as(f64, @floatFromInt(dotI8(i8_w, i8_a))) * (scale_w8 * scale_a8);
        worst16 = @max(worst16, @abs(v16 - reference));
        worst8 = @max(worst8, @abs(v8 - reference));
        mean8 += @abs(v8 - reference);
    }
    mean8 /= @floatFromInt(samples);

    // Overflow margin: the accumulator's worst case for the largest reachable hidden magnitude.
    const acc_cap: f64 = 2147483647;
    const worst_lane16 = @as(f64, nn.h2_size) * 32767.0 * 32767.0;
    const worst_lane8 = @as(f64, nn.h2_size) * 127.0 * 127.0;

    const iterations: usize = 2_000_000;
    var touch: f64 = 0;
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |i| {
        const s = i % samples;
        touch += dotF64(w3, hidden[s * nn.h2_size ..][0..nn.h2_size]);
    }
    const f64_ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    const start16 = std.Io.Clock.awake.now(init.io);
    var touch16: i32 = 0;
    for (0..iterations) |i| {
        const s = i % samples;
        _ = quantize(i16, 32767, hidden[s * nn.h2_size ..][0..nn.h2_size], i16_a);
        touch16 +%= dotI16(i16_w, i16_a);
    }
    const i16_ns = start16.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    const start8 = std.Io.Clock.awake.now(init.io);
    var touch8: i32 = 0;
    for (0..iterations) |i| {
        const s = i % samples;
        _ = quantize(i8, 127, hidden[s * nn.h2_size ..][0..nn.h2_size], i8_a);
        touch8 +%= dotI8(i8_w, i8_a);
    }
    const i8_ns = start8.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    const per = @as(f64, @floatFromInt(iterations));
    std.debug.print("hidden→output dot ({d} lanes), {d} iterations with the per-call quantisation the leaf would pay\n", .{ nn.h2_size, iterations });
    std.debug.print("  f64x8      {d:.2} ns/dot  (touch {d})\n", .{ @as(f64, @floatFromInt(f64_ns)) / per, touch });
    std.debug.print("  i16 acc i32 {d:.2} ns/dot  (touch {d})\n", .{ @as(f64, @floatFromInt(i16_ns)) / per, touch16 });
    std.debug.print("  i8 → i16    {d:.2} ns/dot  (touch {d})\n", .{ @as(f64, @floatFromInt(i8_ns)) / per, touch8 });
    std.debug.print("  ratio i16/f64 {d:.3}, i8/f64 {d:.3}\n", .{ @as(f64, @floatFromInt(i16_ns)) / @as(f64, @floatFromInt(f64_ns)), @as(f64, @floatFromInt(i8_ns)) / @as(f64, @floatFromInt(f64_ns)) });
    std.debug.print("value error vs f64: i16 worst {d:.6}, i8 worst {d:.6} mean {d:.6}\n", .{ worst16, worst8, mean8 });
    std.debug.print("accumulator headroom: i16 worst case {e:.4} of {e:.4}, i8 {e:.4}\n", .{ worst_lane16, acc_cap, worst_lane8 });

    try leafSection(init, &net, alloc);
}

/// Full-leaf comparison: f32 pair-LUT leaf vs `qleaf.QuantLeaf` modes on boards from real play.
fn leafSection(init: std.process.Init, net: *const nn.Net, alloc: std.mem.Allocator) !void {
    // One search per core on the calling thread's cache: the root pool would give each worker its
    // own cache (not cleared between our calls) and its threads' wall time would crowd the numbers.
    nn.root_pool_enabled = false;
    defer nn.root_pool_enabled = true;
    const net32 = nn.toF32(net);
    const pl = try nn.buildPairLut(alloc, &net32);
    defer alloc.free(pl);

    const n_boards: usize = 1024;
    const boards = try alloc.alloc(core.Board, n_boards);
    defer alloc.free(boards);
    var prng = std.Random.DefaultPrng.init(0x1eaf);
    const rng = prng.random();
    var state = core.GameState.gameStart(rng);
    var count: usize = 0;
    var guard: usize = 0;
    while (count < n_boards and guard < 50_000) : (guard += 1) {
        if (state.isGameOver()) break;
        boards[count] = state.board;
        count += 1;
        const dir = nn.bestMoveValue(.{ .single = net }, state, .greedy) orelse break;
        _ = state.move(dir, rng);
    }
    if (count < 16) {
        std.debug.print("leaf: only {d} boards from the greedy game, skipping\n", .{count});
        return;
    }

    // Activation ranges over the sampled boards (f64 reference forward fills Cache).
    var f64_cache: nn.Cache = .{};
    var max_a1: f64 = 0;
    var max_a2: f64 = 0;
    const ref64 = try alloc.alloc(f64, count);
    defer alloc.free(ref64);
    for (boards[0..count], 0..) |b, i| {
        ref64[i] = nn.forward(net, b, &f64_cache);
        for (f64_cache.a1) |x| max_a1 = @max(max_a1, x);
        for (f64_cache.a2) |x| max_a2 = @max(max_a2, x);
    }
    std.debug.print("\nleaf: {d} boards from one greedy game; max a1={d:.3} max a2={d:.3}; a1 bound={d:.3}\n", .{ count, max_a1, max_a2, qleaf.a1Bound32(&net32) });

    nn.setPairLutTable(pl, &net32);
    defer nn.setPairLutTable(null, null);
    var cache32: nn.Cache = .{};
    const ref32 = try alloc.alloc(f64, count);
    defer alloc.free(ref32);
    var worst32: f64 = 0;
    for (boards[0..count], 0..) |b, i| {
        ref32[i] = nn.forwardLeafF32(&net32, b, &cache32);
        worst32 = @max(worst32, @abs(ref32[i] - ref64[i]));
    }
    std.debug.print("f32 pair-LUT leaf vs f64: worst {d:.6}\n", .{worst32});

    const modes = [_]qleaf.Mode{ .a15_w9, .a11_w13, .a8_w16, .a8_w8, .a15_w11, .a14_w12, .a13_w13 };
    var leaves: [modes.len]qleaf.QuantLeaf = undefined;
    var built: usize = 0;
    defer for (leaves[0..built]) |*q| q.deinit(alloc);
    for (modes, 0..) |m, k| {
        leaves[k] = try qleaf.QuantLeaf.init(alloc, &net32, m);
        built += 1;
    }

    // Value error vs the f64 reference and greedy move agreement against the f32 leaf.
    for (modes, 0..) |m, k| {
        var mean_err: f64 = 0;
        var max_err: f64 = 0;
        for (boards[0..count], 0..) |b, i| {
            const e = @abs(leaves[k].forward(b) - ref64[i]);
            mean_err += e;
            max_err = @max(max_err, e);
        }
        mean_err /= @as(f64, @floatFromInt(count));
        var agree: usize = 0;
        var checked: usize = 0;
        for (boards[0..count]) |b| {
            const da = greedyDir(leaves[k].net, &leaves[k], b, true);
            const db = greedyDir(leaves[k].net, &leaves[k], b, false);
            if (da) |x| {
                checked += 1;
                if (db != null and x == db.?) agree += 1;
            }
        }
        std.debug.print("quant {s}: mean |dV|={d:.4} max={d:.4} greedy agree={d}/{d} ({d:.2}%)\n", .{
            @tagName(m), mean_err, max_err, agree, checked, @as(f64, @floatFromInt(agree)) * 100.0 / @as(f64, @floatFromInt(@max(checked, 1))),
        });
    }

    // Speed: sequential (game order) and spread (index mixed) passes, so both the warm-L1 case and
    // the cache pressure of the 1 MiB f32 LUT against the 512 KiB i16 LUT show up.
    const iters: usize = 400_000;
    std.debug.print("\nleaf speed ({d} calls each):\n", .{iters});
    for ([_]bool{ false, true }) |spread| {
        var touch: f64 = 0;
        {
            var idx: usize = 0;
            const start = std.Io.Clock.awake.now(init.io);
            for (0..iters) |k| {
                const s = if (spread) blk: {
                    idx = (idx *% 2654435761 +% 12345) % count;
                    break :blk idx;
                } else k % count;
                touch += nn.forwardLeafF32(&net32, boards[s], &cache32);
            }
            const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("  {s} f32 LUT: {d:.2} ns/call (touch {d:.3})\n", .{ if (spread) "spread  " else "sequence", @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(iters)), touch });
        }
        for (modes, 0..) |m, k| {
            var touchq: f64 = 0;
            var idx: usize = 0;
            const start = std.Io.Clock.awake.now(init.io);
            for (0..iters) |i| {
                const s = if (spread) blk: {
                    idx = (idx *% 2654435761 +% 12345) % count;
                    break :blk idx;
                } else i % count;
                touchq += leaves[k].forward(boards[s]);
            }
            const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            std.debug.print("  {s} {s}: {d:.2} ns/call (touch {d:.3})\n", .{ if (spread) "spread  " else "sequence", @tagName(m), @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(iters)), touchq });
        }
    }
    // a15_w11 is the accuracy/speed point; run the search comparison with it.
    searchSection(init, &net32, &leaves[4]);
}

/// End-to-end search comparison: same net, f32 pair-LUT leaf vs the quantized leaf behind a hook.
fn searchSection(init: std.process.Init, net32: *const nn.Net32, q: *const qleaf.QuantLeaf) void {
    var hook = nn.LeafHook{ .ctx = @ptrCast(q), .func = qleaf.hookForward };
    const vfn_f = nn.Value{ .f32 = net32 };
    const vfn_q = nn.Value{ .hook = &hook };
    const modes = [_]nn.Mode{ .deep, .e4_rec_all_norm };
    // Search-level move agreement and timing on states visited by an f32-leaf 2-ply game.
    // The shared value cache is cleared before every call: a warm cache would answer the quant
    // search with the f32 leaf's cached values and hide the quantization effect.
    const states = std.heap.page_allocator.alloc(core.GameState, 1024) catch unreachable;
    defer std.heap.page_allocator.free(states);
    var n_states: usize = 0;
    {
        var prng = std.Random.DefaultPrng.init(9000);
        const rng = prng.random();
        var state = core.GameState.gameStart(rng);
        var moves: usize = 0;
        while (moves < 20_000 and n_states < states.len) : (moves += 1) {
            const df = nn.bestMoveValue(vfn_f, state, .deep) orelse break;
            if (moves % 5 == 0) {
                states[n_states] = state;
                n_states += 1;
            }
            _ = state.move(df, rng);
        }
    }
    var agree: [modes.len]usize = @splat(0);
    var total: [modes.len]usize = @splat(0);
    var agree_tail: [modes.len]usize = @splat(0);
    var total_tail: [modes.len]usize = @splat(0);
    var time_f: [modes.len]u64 = @splat(0);
    var time_q: [modes.len]u64 = @splat(0);
    var leaves_f: [modes.len]u64 = @splat(0);
    var leaves_q: [modes.len]u64 = @splat(0);
    for (states[0..n_states]) |st| {
        var empties: usize = 0;
        for (st.board) |row| for (row) |t| {
            if (t == 0) empties += 1;
        };
        inline for (modes, 0..) |mode, k| {
            var stats_f: nn.Stats = .{};
            var stats_q: nn.Stats = .{};
            nn.sharedValueCache().clear();
            const t0 = std.Io.Clock.awake.now(init.io);
            const df = nn.bestMoveWithCacheValue(vfn_f, st, mode, &stats_f, nn.sharedValueCache());
            const t1 = std.Io.Clock.awake.now(init.io);
            nn.sharedValueCache().clear();
            const t1b = std.Io.Clock.awake.now(init.io);
            const dq = nn.bestMoveWithCacheValue(vfn_q, st, mode, &stats_q, nn.sharedValueCache());
            const t2 = std.Io.Clock.awake.now(init.io);
            // Search-only time: the cache clears sit outside the timed windows.
            time_f[k] += @intCast(t0.durationTo(t1).toNanoseconds());
            time_q[k] += @intCast(t1b.durationTo(t2).toNanoseconds());
            leaves_f[k] += stats_f.leaves;
            leaves_q[k] += stats_q.leaves;
            if (df) |x| {
                total[k] += 1;
                if (dq != null and dq.? == x) agree[k] += 1;
                if (empties <= 2) {
                    total_tail[k] += 1;
                    if (dq != null and dq.? == x) agree_tail[k] += 1;
                }
            }
        }
    }
    std.debug.print("move agreement on {d} states ({d:.2}% tail <=2 empties ratio):\n", .{ n_states, @as(f64, @floatFromInt(total_tail[0])) * 100.0 / @as(f64, @floatFromInt(@max(total[0], 1))) });
    inline for (modes, 0..) |mode, k| {
        std.debug.print("  {s}: agree {d}/{d} ({d:.2}%), tail {d}/{d} ({d:.2}%), move-time ratio quant/f32 {d:.3} ({d:.2} vs {d:.2} ms over {d} states), leaves {d} vs {d} ({d:.1} vs {d:.1} ns/leaf)\n", .{
            @tagName(mode),
            agree[k],
            total[k],
            @as(f64, @floatFromInt(agree[k])) * 100.0 / @as(f64, @floatFromInt(@max(total[k], 1))),
            agree_tail[k],
            total_tail[k],
            @as(f64, @floatFromInt(agree_tail[k])) * 100.0 / @as(f64, @floatFromInt(@max(total_tail[k], 1))),
            @as(f64, @floatFromInt(time_q[k])) / @as(f64, @floatFromInt(@max(time_f[k], 1))),
            @as(f64, @floatFromInt(time_q[k])) / 1e6,
            @as(f64, @floatFromInt(time_f[k])) / 1e6,
            total[k],
            leaves_q[k],
            leaves_f[k],
            @as(f64, @floatFromInt(time_q[k])) / @as(f64, @floatFromInt(@max(leaves_q[k], 1))),
            @as(f64, @floatFromInt(time_f[k])) / @as(f64, @floatFromInt(@max(leaves_f[k], 1))),
        });
    }

    // Whole-game timing, alternating the order across seeds so load drift cancels.
    for ([_]u64{ 9000, 9001, 9002 }) |seed| {
        for (modes) |mode| {
            const quant_first = seed % 2 == 1;
            var rf: nn.PlayResult = undefined;
            var rq: nn.PlayResult = undefined;
            var ns_f: u64 = 0;
            var ns_q: u64 = 0;
            if (quant_first) {
                var prng = std.Random.DefaultPrng.init(seed);
                const t = std.Io.Clock.awake.now(init.io);
                rq = nn.playValueOpts(vfn_q, prng.random(), mode, .{});
                ns_q = @intCast(t.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
                prng = std.Random.DefaultPrng.init(seed);
                const t2 = std.Io.Clock.awake.now(init.io);
                rf = nn.playValueOpts(vfn_f, prng.random(), mode, .{});
                ns_f = @intCast(t2.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
            } else {
                var prng = std.Random.DefaultPrng.init(seed);
                const t = std.Io.Clock.awake.now(init.io);
                rf = nn.playValueOpts(vfn_f, prng.random(), mode, .{});
                ns_f = @intCast(t.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
                prng = std.Random.DefaultPrng.init(seed);
                const t2 = std.Io.Clock.awake.now(init.io);
                rq = nn.playValueOpts(vfn_q, prng.random(), mode, .{});
                ns_q = @intCast(t2.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
            }
            std.debug.print("game {s} seed {d}: f32 score={d} moves={d} leaves={d} {d:.0} ms | quant score={d} moves={d} leaves={d} {d:.0} ms | time ratio {d:.3}\n", .{
                @tagName(mode), seed, rf.score, rf.moves, rf.leaves, @as(f64, @floatFromInt(ns_f)) / 1e6, rq.score, rq.moves, rq.leaves, @as(f64, @floatFromInt(ns_q)) / 1e6, @as(f64, @floatFromInt(ns_q)) / @as(f64, @floatFromInt(ns_f)),
            });
        }
    }
}

/// Greedy move for `board`: `quant` picks the QuantLeaf (f32 pair-LUT max otherwise).
noinline fn greedyDir(net: *const nn.Net32, q: *const qleaf.QuantLeaf, board: core.Board, quant: bool) ?core.Direction {
    var best: f64 = -std.math.inf(f64);
    var best_dir: ?core.Direction = null;
    for ([_]core.Direction{ .up, .left, .down, .right }) |d| {
        var st = core.GameState{ .board = board, .score = 0 };
        const moved = st.slide(d);
        if (!moved.changed) continue;
        var cache: nn.Cache = .{};
        const leaf = if (quant) q.forward(st.board) else nn.forwardLeafF32(net, st.board, &cache);
        const v = @as(f64, @floatFromInt(moved.score_delta)) / nn.reward_scale + leaf;
        if (v > best) {
            best = v;
            best_dir = d;
        }
    }
    return best_dir;
}

test "symmetric quantisation round-trips within one step and pins the zero point at zero" {
    const src = [_]f64{ 0, 1, -1, 0.5, -0.5, 127, -127 };
    var q8: [src.len]i8 = undefined;
    const s8 = quantize(i8, 127, &src, &q8);
    try std.testing.expectEqual(@as(f64, 1), s8);
    // scale 1 leaves 0.5 unrepresentable: the guarantee is one half-step, not exactness.
    for (src, q8) |x, q| try std.testing.expectApproxEqAbs(x, @as(f64, @floatFromInt(q)) * s8, s8 / 2 + 1e-12);
    // A vector whose largest magnitude is not representable keeps its scale: dequantising the extreme
    // gives the original magnitude back within half a step of that scale.
    const big = [_]f64{ 0, 1000, -250 };
    var q8b: [big.len]i8 = undefined;
    const s8b = quantize(i8, 127, &big, &q8b);
    try std.testing.expectEqual(@as(i8, 127), q8b[1]);
    try std.testing.expectEqual(@as(i8, 0), q8b[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 1000), @as(f64, @floatFromInt(q8b[1])) * s8b, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, -250), @as(f64, @floatFromInt(q8b[2])) * s8b, s8b / 2 + 1e-9);
    // All-zero input is the one case where no scale exists; it must quantise to zeros, not divide by 0.
    const zeros = [_]f64{ 0, 0, 0 };
    var qz: [3]i8 = undefined;
    _ = quantize(i8, 127, &zeros, &qz);
    try std.testing.expectEqualSlices(i8, &[_]i8{ 0, 0, 0 }, &qz);
}

test "the i32 accumulator holds the i8 dot and not the i16 dot over 32 lanes" {
    // Worst case per lane over the shipped hidden width: the i8 kernel fits, the i16 kernel does not.
    const lanes: f64 = 32;
    try std.testing.expect(lanes * 127 * 127 <= 2147483647);
    try std.testing.expect(lanes * 32767 * 32767 > 2147483647);
    // And a dot whose true sum is inside i32 still returns the exact value for small inputs.
    const a = [_]i8{ 1, -2, 3, -4, 5, -6, 7, -8, 9, 10, -11, 12, 13, 14, -15, 16, 0, 0 };
    const b = [_]i8{ 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0 };
    var expect: i32 = 0;
    for (a, b) |x, y| expect += @as(i32, x) * @as(i32, y);
    try std.testing.expectEqual(expect, dotI8(&a, &b));
}
