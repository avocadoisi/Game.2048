const std = @import("std");
const core = @import("core");
const nn = @import("nn");

pub fn main(init: std.process.Init) !void {
    const net = try nn.parse(@embedFile("nn_weights.bin"));
    var board: core.Board = .{
        .{ 1024, 512, 256, 128 }, .{ 64, 32, 16, 8 },
        .{ 4, 8, 16, 0 },         .{ 2, 0, 0, 0 },
    };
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
    }
}
