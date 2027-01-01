//! Quantized int16 leaf: first layer from an i16 pair LUT, hidden activations as small integers,
//! second-layer weights as i16 with a per-output scale and an i32 (or i64-reduced) accumulator,
//! third layer and corner head still f32. With `-Dnn-qleaf` (default true) the f32 search leaf of
//! `solver.nnValue()` and the nn eval rows run through this module (`nn.Value.hook`); the f32
//! pair-LUT leaf stays reachable with `-Dnn-qleaf=false`. Its own module so the big `nn` module's
//! compile time is unchanged; `bench-int8` measures its speed and value error against the f32 leaf.

const std = @import("std");
const core = @import("core");
const nn = @import("nn");
const width = @import("nn_width");

/// `-Dnn-qleaf`: the shipped f32 leaf path uses this quantized leaf.
pub const enabled: bool = width.qleaf;
/// The mode the shipped leaf uses: a15_w11 had the best accuracy/speed point in `bench-int8`.
pub const shipped_mode: Mode = .a15_w11;

const h1_size = nn.h1_size;
const h2_size = nn.h2_size;
const levels = nn.levels;
const pair_lut_pairs = nn.pair_lut_pairs;
const pair_lut_len = nn.pair_lut_len;
const pair_lut_floats = nn.pair_lut_floats;
const Board = core.Board;

pub const Mode = enum {
    /// a1 15 bits, w2 9 bits: the largest product budget keeping the whole 128-term sum inside i32
    /// (free i32 horizontal reduce).
    a15_w9,
    /// a1 11 bits, w2 13 bits: the same i32-only budget split the other way.
    a11_w13,
    /// a1 8 bits, w2 full i16.
    a8_w16,
    /// both 8 bits.
    a8_w8,
    /// a1 15 bits, w2 11 bits: each of the 8 i32 lanes holds 16 products inside i32 and the final
    /// horizontal reduce happens in i64 (the wasm `i32x4.dot_i16x8_s` shape: 32 products a lane).
    a15_w11,
    /// a1 14 bits, w2 12 bits (same i64 reduce).
    a14_w12,
    /// a1 13 bits, w2 13 bits (same i64 reduce).
    a13_w13,
};

const Tops = struct { a: f64, w: f64 };

fn quantTops(mode: Mode) Tops {
    return switch (mode) {
        .a15_w9 => .{ .a = 32700.0, .w = 470.0 },
        .a11_w13 => .{ .a = 2040.0, .w = 7800.0 },
        .a8_w16 => .{ .a = 127.0, .w = 32767.0 },
        .a8_w8 => .{ .a = 127.0, .w = 127.0 },
        .a15_w11 => .{ .a = 32700.0, .w = 2040.0 },
        .a14_w12 => .{ .a = 16380.0, .w = 4095.0 },
        .a13_w13 => .{ .a = 8190.0, .w = 8190.0 },
    };
}

fn clampI16(x: f64) i16 {
    return @intFromFloat(std.math.clamp(@round(x), -32767.0, 32767.0));
}

/// Worst-case layer-1 activation magnitude over every board: per hidden unit, `b1` plus the sum over
/// the 16 cells of that cell's largest positive (or most negative) `w1` row. Unlike `activationBound1`
/// it only takes one level per cell, which is what a board actually lights up.
pub fn a1Bound32(net: *const nn.Net32) f64 {
    var bound: f64 = 0;
    for (0..h1_size) |h| {
        var pos: f64 = @max(@as(f64, net.b1[h]), 0);
        var neg: f64 = @min(@as(f64, net.b1[h]), 0);
        for (0..core.BoardCellCount) |cell| {
            var hi: f64 = -std.math.inf(f64);
            var lo: f64 = std.math.inf(f64);
            for (0..levels) |lvl| {
                const w: f64 = net.w1[cell * levels + lvl][h];
                hi = @max(hi, w);
                lo = @min(lo, w);
            }
            pos += @max(hi, 0);
            neg += @min(lo, 0);
        }
        bound = @max(bound, @max(pos, -neg));
    }
    return bound;
}

fn pairLevel(board: Board, pair: usize) usize {
    const a = board[(2 * pair) / core.BoardSize][(2 * pair) % core.BoardSize];
    const b = board[(2 * pair + 1) / core.BoardSize][(2 * pair + 1) % core.BoardSize];
    return nn.levelOf(a) | (nn.levelOf(b) << 4);
}

fn cornerPairIndex(b: usize, c: usize) usize {
    const lo = @min(b, c);
    const hi = @max(b, c);
    return lo * (33 - lo) / 2 + (hi - lo);
}

fn cornerCode(a: usize, b: usize, c: usize, d: usize) usize {
    return (a * 16 + d) * nn.corner_pair_count + cornerPairIndex(b, c);
}

fn cornerSum(net: *const nn.Net32, board: Board) f32 {
    const n = core.BoardSize - 1;
    const codes = [4]usize{
        cornerCode(nn.levelOf(board[0][0]), nn.levelOf(board[0][1]), nn.levelOf(board[1][0]), nn.levelOf(board[1][1])),
        cornerCode(nn.levelOf(board[0][n]), nn.levelOf(board[0][n - 1]), nn.levelOf(board[1][n]), nn.levelOf(board[1][n - 1])),
        cornerCode(nn.levelOf(board[n][0]), nn.levelOf(board[n][1]), nn.levelOf(board[n - 1][0]), nn.levelOf(board[n - 1][1])),
        cornerCode(nn.levelOf(board[n][n]), nn.levelOf(board[n][n - 1]), nn.levelOf(board[n - 1][n]), nn.levelOf(board[n - 1][n - 1])),
    };
    var sum: f32 = 0;
    for (codes) |code| sum += net.corner[code];
    return sum;
}

/// Shared first-layer table for `installStatic`: 512 KiB of i16 in BSS (no allocator).
pub var lut_static: [pair_lut_floats]i16 = undefined;
/// 0 = empty, 1 = being filled by one thread, 2 = ready.
var lut_state: std.atomic.Value(u8) = .init(0);

fn fillLut(net: *const nn.Net32, mode: Mode, lut: []i16) void {
    std.debug.assert(lut.len == pair_lut_floats);
    const tops = quantTops(mode);
    const s_a1 = a1Bound32(net) / tops.a;
    for (0..pair_lut_pairs) |pair| {
        for (0..pair_lut_len) |value| {
            const lo_row = 2 * pair * levels + (value & (levels - 1));
            const hi_row = (2 * pair + 1) * levels + (value >> 4);
            const dst = lut[(pair * pair_lut_len + value) * h1_size ..][0..h1_size];
            for (0..h1_size) |h| {
                const w = (@as(f64, net.w1[lo_row][h]) + @as(f64, net.w1[hi_row][h])) / s_a1;
                dst[h] = clampI16(w);
            }
        }
    }
}

fn initFromLut(net: *const nn.Net32, mode: Mode, lut: []i16) QuantLeaf {
    const tops = quantTops(mode);
    const s_a1 = a1Bound32(net) / tops.a;
    var q = QuantLeaf{
        .net = net,
        .lut = lut,
        .b1 = undefined,
        .w2 = undefined,
        .w2_step = undefined,
        .s_a1 = @floatCast(s_a1),
        .a_top = @intFromFloat(tops.a),
        .w_top = @intFromFloat(tops.w),
        .wide_reduce = tops.a * tops.w * h1_size > 2147483647.0,
    };
    for (0..h1_size) |h| q.b1[h] = clampI16(@as(f64, net.b1[h]) / s_a1);
    for (0..h2_size) |j| {
        var mx: f64 = 0;
        for (net.w2[j]) |w| mx = @max(mx, @abs(@as(f64, w)));
        const step = if (mx == 0) 0 else mx / tops.w;
        q.w2_step[j] = @floatCast(step);
        for (0..h1_size) |i| {
            q.w2[j][i] = if (step == 0) 0 else clampI16(@as(f64, net.w2[j][i]) / step);
        }
    }
    return q;
}

pub const QuantLeaf = struct {
    /// `net` stays referenced for w3 / b2 / b3 / corner (must outlive the leaf).
    net: *const nn.Net32,
    /// First-layer pair LUT at the a1 scale: `(w1[lo] + w1[hi]) / s_a1`.
    lut: []i16,
    b1: [h1_size]i16,
    w2: [h2_size][h1_size]i16,
    w2_step: [h2_size]f32,
    s_a1: f32,
    a_top: i16,
    w_top: i16,
    /// True when the 128-term sum exceeds i32 and the horizontal reduce has to widen to i64.
    wide_reduce: bool,

    pub fn init(gpa: std.mem.Allocator, net: *const nn.Net32, mode: Mode) !QuantLeaf {
        const lut = try gpa.alloc(i16, pair_lut_floats);
        errdefer gpa.free(lut);
        fillLut(net, mode, lut);
        return initFromLut(net, mode, lut);
    }

    /// Build the leaf without allocating: the first-layer LUT is written into the shared static
    /// table (once, guarded by an atomic claim) and every small field is filled per call. Read-only
    /// afterwards, so any number of threads may use their own `QuantLeaf` values over one table.
    pub fn installStatic(net: *const nn.Net32, mode: Mode) QuantLeaf {
        const state = lut_state.load(.acquire);
        if (state != 2) {
            if (lut_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
                fillLut(net, mode, lut_static[0..]);
                lut_state.store(2, .release);
            } else {
                while (lut_state.load(.acquire) != 2) std.atomic.spinLoopHint();
            }
        }
        return initFromLut(net, mode, lut_static[0..]);
    }

    pub fn deinit(self: *QuantLeaf, gpa: std.mem.Allocator) void {
        gpa.free(self.lut);
        self.* = undefined;
    }

    pub noinline fn forward(self: *const QuantLeaf, board: Board) f64 {
        @setFloatMode(.optimized);
        const V = @Vector(8, i16);
        const W = @Vector(8, i32);
        var pair_vals: [pair_lut_pairs]usize = undefined;
        inline for (0..pair_lut_pairs) |pair| pair_vals[pair] = pairLevel(board, pair);
        var a1: [h1_size]i16 = undefined;
        for (0..h1_size / 8) |chunk| {
            const c = chunk * 8;
            var acc: V = @as(V, self.b1[c..][0..8].*);
            inline for (0..pair_lut_pairs) |pair| {
                acc +%= @as(V, self.lut[(pair * pair_lut_len + pair_vals[pair]) * h1_size + c ..][0..8].*);
            }
            a1[c..][0..8].* = @max(acc, @as(V, @splat(0)));
        }
        var out: f32 = self.net.b3;
        for (0..h2_size) |j| {
            var acc: W = @splat(0);
            var i: usize = 0;
            while (i + 8 <= h1_size) : (i += 8) {
                const x: W = @as(V, a1[i..][0..8].*);
                const y: W = @as(V, self.w2[j][i..][0..8].*);
                acc += x * y;
            }
            const dot: i64 = if (self.wide_reduce) @reduce(.Add, @as(@Vector(8, i64), acc)) else @as(i64, @reduce(.Add, acc));
            const z: f32 = @as(f32, @floatFromInt(dot)) * (self.s_a1 * self.w2_step[j]) + self.net.b2[j];
            out += self.net.w3[j] * @max(z, 0);
        }
        if (comptime nn.corner_head) out += cornerSum(self.net, board);
        return out;
    }
};

/// `nn.LeafHook` callback: the quantized leaf behind a `nn.Value.hook`.
pub fn hookForward(ctx: *const anyopaque, board: Board) f64 {
    const q: *const QuantLeaf = @ptrCast(@alignCast(ctx));
    return q.forward(board);
}
