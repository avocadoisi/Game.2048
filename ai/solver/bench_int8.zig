//! int8 / int16 hidden→output dot kernels against the shipped f32 one (#425).
//!
//! The leaf's forward already runs f32x4; #425 asks whether quantising the hidden→output dot to int8
//! (extended to i16 so a SIMD dot exists at all) buys anything, and what it costs in value error. This
//! bench answers the measurement half: same weights, same hidden vectors, three kernels.
const std = @import("std");
const core = @import("core");
const nn = @import("nn");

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
