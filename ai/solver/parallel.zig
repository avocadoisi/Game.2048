const std = @import("std");

/// Upper bound on worker threads (40: min(cpu count, 8)).
pub const max_threads = 8;

/// How many of those a caller wants right now. A suite that runs one process per seed block has to
/// divide the cores between the processes, so `nn_main` sets this from `GAME2048_THREADS` (#159);
/// left alone it is `max_threads`, which is what a single interactive run wants.
pub var thread_limit: usize = max_threads;

pub const Mode = enum { static, dynamic };

/// `.static` is the fixed contiguous split, kept only so a measurement can time it against the
/// hand-out on the same corpus (#424). It stays the default until that measurement shows a gain.
pub var mode: Mode = .static;

/// Fills `out[i] = play(ctx, i)` for every i, over `min(cpu count, thread_limit, max_threads, out.len)` workers.
/// `play` must depend only on `(ctx, i)` (e.g. seed a PRNG from i), so the result is the same for any thread count
/// and for whichever worker happens to take the index.
/// If a thread cannot be spawned, the calling thread takes the work instead.
pub fn map(comptime R: type, out: []R, ctx: anytype, comptime play: anytype) void {
    const Ctx = @TypeOf(ctx);
    const Work = struct {
        fn run(c: Ctx, slots: []R, first: usize) void {
            for (slots, 0..) |*slot, k| slot.* = play(c, first + k);
        }
    };
    const Queue = struct {
        ctx: Ctx,
        slots: []R,
        next: std.atomic.Value(usize) = .init(0),

        fn run(q: *@This()) void {
            while (true) {
                const i = q.next.fetchAdd(1, .monotonic);
                if (i >= q.slots.len) return;
                q.slots[i] = play(q.ctx, i);
            }
        }
    };
    const n = out.len;
    const cpus = std.Thread.getCpuCount() catch 1;
    const threads = @max(1, @min(cpus, thread_limit, max_threads, n));
    if (threads == 1) return Work.run(ctx, out, 0);

    var handles: [max_threads]std.Thread = undefined;
    var spawned: usize = 0;
    switch (mode) {
        // Every chunk runs on a spawned worker (16 MiB stack) rather than on the caller: a
        // `-Dline-head` Net is ~800 KiB, and the caller's 8 MiB main stack cannot hold the batch
        // frames. A spawn failure still falls back to running that chunk inline.
        .static => {
            const per = (n + threads - 1) / threads;
            var first: usize = 0;
            while (first < n) : (first += per) {
                const end = @min(first + per, n);
                if (std.Thread.spawn(.{}, Work.run, .{ ctx, out[first..end], first })) |h| {
                    handles[spawned] = h;
                    spawned += 1;
                } else |_| {
                    Work.run(ctx, out[first..end], first);
                }
            }
        },
        .dynamic => {
            var queue: Queue = .{ .ctx = ctx, .slots = out };
            while (spawned < threads) {
                if (std.Thread.spawn(.{}, Queue.run, .{&queue})) |h| {
                    handles[spawned] = h;
                    spawned += 1;
                } else |_| break;
            }
            if (spawned == 0) queue.run();
        },
    }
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

test "map handles an empty slice" {
    var out: [0]u64 = .{};
    map(u64, &out, {}, square);
}

const uneven_tasks = 16;

const UnevenCtx = struct {
    seen: [uneven_tasks]std.atomic.Value(u32) = @splat(std.atomic.Value(u32).init(0)),
};

/// Lopsided work: the first half of the indices burns orders of magnitude more time than the rest,
/// so a fixed contiguous split hands one worker every long task.
fn uneven(c: *UnevenCtx, i: usize) u64 {
    _ = c.seen[i].fetchAdd(1, .monotonic);
    var acc: u64 = @intCast(i);
    const spins: usize = if (i < uneven_tasks / 2) 400_000 else 100;
    for (0..spins) |k| acc = acc *% 31 +% k;
    return acc;
}

test "uneven tasks give the serial result at 1/2/4/8 threads in both modes" {
    var serial: [uneven_tasks]u64 = undefined;
    var serial_seen: UnevenCtx = .{};
    for (&serial, 0..) |*slot, i| slot.* = uneven(&serial_seen, i);

    const default_mode = mode;
    const default_limit = thread_limit;
    defer {
        mode = default_mode;
        thread_limit = default_limit;
    }
    for ([_]Mode{ .static, .dynamic }) |m| {
        for ([_]usize{ 1, 2, 4, 8 }) |limit| {
            mode = m;
            thread_limit = limit;
            var out: [uneven_tasks]u64 = undefined;
            var seen: UnevenCtx = .{};
            map(u64, &out, &seen, uneven);
            for (serial, out, 0..) |want, got, i| {
                try std.testing.expectEqual(want, got);
                try std.testing.expectEqual(@as(u32, 1), seen.seen[i].load(.monotonic));
            }
        }
    }
}
