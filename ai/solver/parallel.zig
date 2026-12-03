const std = @import("std");

/// Upper bound on worker threads (40: min(cpu count, 8)).
pub const max_threads = 8;

/// How many of those a caller wants right now. A suite that runs one process per seed block has to
/// divide the cores between the processes, so `nn_main` sets this from `GAME2048_THREADS` (#159);
/// left alone it is `max_threads`, which is what a single interactive run wants.
pub var thread_limit: usize = max_threads;

/// Fills `out[i] = play(ctx, i)` for every i, split into contiguous chunks over threads.
/// `play` must depend only on `(ctx, i)` (e.g. seed a PRNG from i), so the result is the same for any thread count.
/// If a thread cannot be spawned, its chunk runs on the calling thread instead.
pub fn map(comptime R: type, out: []R, ctx: anytype, comptime play: anytype) void {
    const Ctx = @TypeOf(ctx);
    const Work = struct {
        fn run(c: Ctx, slots: []R, first: usize) void {
            for (slots, 0..) |*slot, k| slot.* = play(c, first + k);
        }
    };
    const n = out.len;
    const cpus = std.Thread.getCpuCount() catch 1;
    const threads = @max(1, @min(cpus, thread_limit, max_threads, n));
    if (threads == 1) return Work.run(ctx, out, 0);

    var handles: [max_threads]std.Thread = undefined;
    var spawned: usize = 0;
    const per = (n + threads - 1) / threads;
    var first: usize = 0;
    while (first + per < n) : (first += per) {
        const end = first + per;
        if (std.Thread.spawn(.{}, Work.run, .{ ctx, out[first..end], first })) |h| {
            handles[spawned] = h;
            spawned += 1;
        } else |_| {
            Work.run(ctx, out[first..end], first);
        }
    }
    Work.run(ctx, out[first..n], first);
    for (handles[0..spawned]) |h| h.join();
}

/// Fills each output in place. This avoids materializing and returning a large value before the
/// assignment, while preserving the same chunk/thread/recovery behavior as `map`.
pub fn mapInto(comptime R: type, out: []R, ctx: anytype, comptime play: anytype) void {
    const Ctx = @TypeOf(ctx);
    const Work = struct {
        fn run(c: Ctx, slots: []R, first: usize) void {
            for (slots, 0..) |*slot, k| play(c, first + k, slot);
        }
    };
    const n = out.len;
    const cpus = std.Thread.getCpuCount() catch 1;
    const threads = @max(1, @min(cpus, thread_limit, max_threads, n));
    if (threads == 1) return Work.run(ctx, out, 0);

    var handles: [max_threads]std.Thread = undefined;
    var spawned: usize = 0;
    const per = (n + threads - 1) / threads;
    var first: usize = 0;
    while (first + per < n) : (first += per) {
        const end = first + per;
        if (std.Thread.spawn(.{}, Work.run, .{ ctx, out[first..end], first })) |h| {
            handles[spawned] = h;
            spawned += 1;
        } else |_| {
            Work.run(ctx, out[first..end], first);
        }
    }
    Work.run(ctx, out[first..n], first);
    for (handles[0..spawned]) |h| h.join();
}

fn square(_: void, i: usize) u64 {
    return @as(u64, i) * i;
}

test "map gives the same result as a serial loop" {
    var parallel_out: [37]u64 = undefined;
    map(u64, &parallel_out, {}, square);
    for (parallel_out, 0..) |v, i| try std.testing.expectEqual(square({}, i), v);
}

fn setSquare(_: void, i: usize, out: *u64) void {
    out.* = square({}, i);
}

test "mapInto gives the same result as a serial loop" {
    var parallel_out: [37]u64 = undefined;
    mapInto(u64, &parallel_out, {}, setSquare);
    for (parallel_out, 0..) |v, i| try std.testing.expectEqual(square({}, i), v);
}

test "map handles an empty slice" {
    var out: [0]u64 = .{};
    map(u64, &out, {}, square);
}
