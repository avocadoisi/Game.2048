//! Train and evaluate the conv value net (`#131`).
//!
//!   zig build conv -- <train_games> <eval_games> <eval_seed> <lr> <train_seed> [weights|-] [ply]
//!
//! A `train_games` of 0 evaluates an existing file without touching it, which is how a saved net is
//! re-scored. `ply` is the evaluation search depth (1 = greedy afterstate, 2 = spawn expectation).

const std = @import("std");
const core = @import("core");
const conv = @import("conv");

pub fn main(init: std.process.Init) !void {
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    const usage = "usage: conv <train_games> <eval_games> <eval_seed> <lr> <train_seed> [weights|-] [ply]";
    if (argv.len <= 1) {
        std.debug.print("{s}\n", .{usage});
        return;
    }
    const train_games: usize = @intCast(try argInt(argv, 1, 0, usage));
    const eval_games: usize = @intCast(try argInt(argv, 2, 0, usage));
    const eval_seed: u64 = @intCast(try argInt(argv, 3, 9000, usage));
    const lr = try argFloat(argv, 4, 0.003, usage);
    const train_seed: u64 = @intCast(try argInt(argv, 5, 1, usage));
    const path: ?[]const u8 = if (argv.len > 6 and !std.mem.eql(u8, argv[6], "-")) argv[6] else null;
    const ply: u8 = if (argv.len > 7) @intCast(try argInt(argv, 7, 2, usage)) else 1;

    var net = blk: {
        if (path) |p| {
            if (conv.load(init.io, init.gpa, p)) |loaded| break :blk loaded else |err| {
                if (err != error.FileNotFound) return err;
                std.debug.print("no {s}; starting from a fresh net\n", .{p});
            }
        }
        var prng = std.Random.DefaultPrng.init(train_seed);
        break :blk conv.Net.init(prng.random());
    };

    if (train_games > 0) {
        var prng = std.Random.DefaultPrng.init(train_seed + 1000);
        const rng = prng.random();
        const start = std.Io.Clock.awake.now(init.io);
        var moves: u64 = 0;
        var i: usize = 0;
        while (i < train_games) : (i += 1) {
            // The same linear anneal `nn.zig`'s `base` recipe uses: peak lr down to a tenth of it
            // over the run, so a 50k-game A/B gives both nets one full schedule rather than an
            // early slice of a 300k one.
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(train_games));
            const r = conv.playTrain(&net, rng, lr * (1 - 0.9 * frac));
            moves += r.moves;
            // Checkpoint every 10k games: a 300k-game run is hours long, and a mid-run file is the
            // only way to evaluate progress or survive an interruption.
            if (path) |p| if ((i + 1) % 10000 == 0 and i + 1 != train_games) try conv.save(&net, init.io, p);
            if ((i + 1) % 1000 == 0 or i + 1 == train_games) {
                const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
                std.debug.print("trained {d} games, {d} moves in {d:.1} s (lr={d})\n", .{ i + 1, moves, @as(f64, @floatFromInt(ns)) / 1e9, lr });
            }
        }
        if (path) |p| try conv.save(&net, init.io, p);
    }

    if (eval_games > 0) {
        const start = std.Io.Clock.awake.now(init.io);
        var total: u64 = 0;
        var total_moves: u64 = 0;
        var reach: usize = 0;
        var g: usize = 0;
        while (g < eval_games) : (g += 1) {
            var prng = std.Random.DefaultPrng.init(eval_seed + g);
            const r = conv.playEval(&net, prng.random(), ply);
            total += r.score;
            total_moves += r.moves;
            if (r.score >= 32768) reach += 1;
        }
        const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
        const n: f64 = @floatFromInt(eval_games);
        std.debug.print("METRIC avg_score={d:.1}\n", .{@as(f64, @floatFromInt(total)) / n});
        std.debug.print("METRIC avg_moves={d:.1}\n", .{@as(f64, @floatFromInt(total_moves)) / n});
        std.debug.print("METRIC reach32768={d}/{d}\n", .{ reach, eval_games });
        std.debug.print("METRIC ms_per_move={d:.2}\n", .{@as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(total_moves))});
    }
}

fn argInt(argv: []const []const u8, index: usize, default: i64, usage: []const u8) !i64 {
    if (argv.len <= index) return default;
    return std.fmt.parseInt(i64, argv[index], 10) catch {
        std.debug.print("{s}\n", .{usage});
        return error.BadArgument;
    };
}

fn argFloat(argv: []const []const u8, index: usize, default: f64, usage: []const u8) !f64 {
    if (argv.len <= index) return default;
    return std.fmt.parseFloat(f64, argv[index]) catch {
        std.debug.print("{s}\n", .{usage});
        return error.BadArgument;
    };
}
