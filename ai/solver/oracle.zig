//! Exact / bounded-depth expectimax oracle on packed boards, for the endgame probe.
//!
//! Same value convention as the shipped search (`nn.Search`): `stateValue` is a board at the
//! player's turn (spawn already done), `afterstateValue` is the board after the player's move and
//! before the spawn, which is what the net's leaf `V` scores. A bounded `depth` is the number of
//! own moves read before the leaf (depth 1 = one move then `V(afterstate)`); `exact` reads the tree
//! to game over. Spawns are full width (0.9 a 2-tile, 0.1 a 4-tile, uniform over the empty cells),
//! and states are memoised on `(board, depth, phase)`.

const std = @import("std");
const core = @import("core");

pub const Board = u64;
pub const Direction = core.Direction;

/// Four-bit level per cell (0 = empty, level = log2 tile). Levels clamp at 15 (32768), the same
/// saturation as `bitboard.zig`; the probe skips boards above that.
pub const max_level: u8 = 15;
/// `depth` value that solves to game over instead of bounding the lookahead.
pub const exact: u16 = 0xffff;

fn rowAt(b: Board, r: usize) u16 {
    return @truncate(b >> @intCast(16 * r));
}

fn reverseRow(row: u16) u16 {
    return ((row & 0x000f) << 12) | ((row & 0x00f0) << 4) | ((row & 0x0f00) >> 4) | ((row & 0xf000) >> 12);
}

const RowInfo = struct { next: u16, gain: u32 };

var left_info: [65536]RowInfo = undefined;
var left_can: [65536]bool = undefined;
var tables_ready = false;

fn rowInfo(row: u16) RowInfo {
    var cells: [4]u8 = undefined;
    var n: usize = 0;
    for (0..4) |i| {
        const v: u8 = @truncate((row >> @intCast(4 * i)) & 0xf);
        if (v != 0) {
            cells[n] = v;
            n += 1;
        }
    }
    var out: [4]u8 = .{ 0, 0, 0, 0 };
    var gain: u32 = 0;
    var m: usize = 0;
    var i: usize = 0;
    while (i < n) {
        if (i + 1 < n and cells[i] == cells[i + 1]) {
            const nl: u8 = @min(cells[i] + 1, max_level);
            out[m] = nl;
            gain += @as(u32, 1) << @intCast(nl);
            m += 1;
            i += 2;
        } else {
            out[m] = cells[i];
            m += 1;
            i += 1;
        }
    }
    var next: u16 = 0;
    for (0..4) |k| next |= @as(u16, out[k]) << @intCast(4 * k);
    return .{ .next = next, .gain = gain };
}

/// Build the row tables. Must be called once before any slide; tests call it too.
pub fn initTables() void {
    if (tables_ready) return;
    for (0..65536) |i| {
        const row: u16 = @intCast(i);
        left_info[row] = rowInfo(row);
        left_can[row] = left_info[row].next != row;
    }
    tables_ready = true;
}

// ---- packing ----

pub fn levelOf(tile: core.Tile) u8 {
    if (tile == 0) return 0;
    return @min(@as(u8, @intCast(@ctz(tile))), max_level);
}

pub fn pack(board: core.Board) Board {
    var b: Board = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const shift: u6 = @intCast(4 * (core.BoardSize * r + c));
            b |= @as(Board, levelOf(board[r][c])) << shift;
        }
    }
    return b;
}

pub fn unpack(b: Board) core.Board {
    var board: core.Board = std.mem.zeroes(core.Board);
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const shift: u6 = @intCast(4 * (core.BoardSize * r + c));
            const level: u8 = @intCast((b >> shift) & 0xf);
            board[r][c] = if (level == 0) 0 else @as(core.Tile, 1) << @intCast(level);
        }
    }
    return board;
}

/// 4x4 transpose of 4-bit cells, row-major: cell (r, c) moves to nibble 4c + r.
pub fn transpose(x: Board) Board {
    const a1 = x & 0xf0f00f0ff0f00f0f;
    const a2 = x & 0x0000f0f00000f0f0;
    const a3 = x & 0x0f0f00000f0f0000;
    const a = a1 | (a2 << 12) | (a3 >> 12);
    const b1 = a & 0xff00ff0000ff00ff;
    const b2 = a & 0x00ff00ff00000000;
    const b3 = a & 0x00000000ff00ff00;
    return b1 | (b2 >> 24) | (b3 << 24);
}

// ---- moves ----

pub const Slide = struct { board: Board, gain: u32, changed: bool };

fn slideRows(b: Board, comptime reversed: bool) Slide {
    var out: Board = 0;
    var gain: u32 = 0;
    var changed = false;
    inline for (0..4) |r| {
        const row = rowAt(b, r);
        const src = if (reversed) reverseRow(row) else row;
        const info = left_info[src];
        const dst = if (reversed) reverseRow(info.next) else info.next;
        out |= @as(Board, dst) << @intCast(16 * r);
        gain += info.gain;
        changed = changed or left_can[src];
    }
    return .{ .board = out, .gain = gain, .changed = changed };
}

/// Slide and merge one direction; `gain` is the score added by the merges (in score points).
pub fn slide(b: Board, d: Direction) Slide {
    return switch (d) {
        .left => slideRows(b, false),
        .right => slideRows(b, true),
        .up => blk: {
            const r = slideRows(transpose(b), false);
            break :blk .{ .board = transpose(r.board), .gain = r.gain, .changed = r.changed };
        },
        .down => blk: {
            const r = slideRows(transpose(b), true);
            break :blk .{ .board = transpose(r.board), .gain = r.gain, .changed = r.changed };
        },
    };
}

pub fn empties(b: Board) u8 {
    var n: u8 = 0;
    for (0..16) |i| {
        if (((b >> @intCast(4 * i)) & 0xf) == 0) n += 1;
    }
    return n;
}

pub fn legalMoves(b: Board) u8 {
    var n: u8 = 0;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        if (slide(b, d).changed) n += 1;
    }
    return n;
}

// ---- solver ----

pub const LeafFn = *const fn (ctx: ?*anyopaque, board: Board) f64;

pub const Solver = struct {
    gpa: std.mem.Allocator,
    memo: std.AutoHashMapUnmanaged(u128, f64) = .{},
    leaf_fn: ?LeafFn = null,
    leaf_ctx: ?*anyopaque = null,
    nodes: u64 = 0,
    cap: u64 = 1_000_000,
    aborted: bool = false,

    pub fn init(gpa: std.mem.Allocator) Solver {
        initTables();
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *Solver) void {
        self.memo.deinit(self.gpa);
    }

    /// Drop the memo (the previous tree) and set a new node cap.
    pub fn reset(self: *Solver, cap: u64) void {
        self.memo.clearRetainingCapacity();
        self.nodes = 0;
        self.cap = cap;
        self.aborted = false;
    }

    pub fn leafValue(self: *const Solver, b: Board) f64 {
        const f = self.leaf_fn orelse return 0;
        return f(self.leaf_ctx, b);
    }

    fn keyOf(b: Board, depth: u16, after: bool) u128 {
        return @as(u128, b) | (@as(u128, depth) << 64) | (@as(u128, @intFromBool(after)) << 80);
    }

    fn store(self: *Solver, key: u128, v: f64) f64 {
        self.memo.put(self.gpa, key, v) catch @panic("oracle memo out of memory");
        return v;
    }

    fn charge(self: *Solver) bool {
        if (self.aborted) return false;
        self.nodes += 1;
        if (self.nodes > self.cap) {
            self.aborted = true;
            return false;
        }
        return true;
    }

    /// Value of a board at the player's turn (spawn already done) with `depth` own moves left, or
    /// `exact` for the tree to game over.
    pub fn stateValue(self: *Solver, b: Board, depth: u16) f64 {
        const key = keyOf(b, depth, false);
        if (self.memo.get(key)) |v| return v;
        if (!self.charge()) return 0;
        var best: f64 = -std.math.inf(f64);
        var any = false;
        for ([_]Direction{ .up, .left, .down, .right }) |d| {
            const m = slide(b, d);
            if (!m.changed) continue;
            any = true;
            const cont = if (depth == exact)
                self.afterstateValue(m.board, exact)
            else
                self.afterstateValue(m.board, depth - 1);
            if (self.aborted) return 0;
            best = @max(best, @as(f64, @floatFromInt(m.gain)) + cont);
        }
        const v: f64 = if (any) best else 0;
        return self.store(key, v);
    }

    /// Value of an afterstate (after the player's move, before the spawn): the net's leaf domain.
    /// Bounded depth 0 is the leaf itself; depth >= 1 counts the spawn and then that many own moves.
    pub fn afterstateValue(self: *Solver, a: Board, depth: u16) f64 {
        if (depth == 0) return self.leafValue(a);
        const key = keyOf(a, depth, true);
        if (self.memo.get(key)) |v| return v;
        if (!self.charge()) return 0;
        const e = empties(a);
        var v: f64 = undefined;
        if (e == 0) {
            v = self.stateValue(a, depth);
            if (self.aborted) return 0;
        } else {
            const inv: f64 = 1.0 / @as(f64, @floatFromInt(e));
            var sum: f64 = 0;
            for (0..16) |i| {
                const shift: u6 = @intCast(4 * i);
                if (((a >> shift) & 0xf) != 0) continue;
                const two = a | (@as(Board, 1) << shift);
                sum += 0.9 * inv * self.stateValue(two, depth);
                if (self.aborted) return 0;
                const four = a | (@as(Board, 2) << shift);
                sum += 0.1 * inv * self.stateValue(four, depth);
                if (self.aborted) return 0;
            }
            v = sum;
        }
        return self.store(key, v);
    }

    /// Root move values `gain + afterstate` in the order up, left, down, right; null is an illegal
    /// direction (or every entry is null when the node cap aborted the solve).
    pub fn rootMoveValues(self: *Solver, b: Board, depth: u16, out: *[4]?f64) void {
        for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, k| {
            const m = slide(b, d);
            if (!m.changed) {
                out[k] = null;
                continue;
            }
            const cont = if (depth == exact)
                self.afterstateValue(m.board, exact)
            else
                self.afterstateValue(m.board, depth - 1);
            out[k] = if (self.aborted) null else @as(f64, @floatFromInt(m.gain)) + cont;
        }
    }
};

// ---- tests ----

const testing = std.testing;

fn randomBoard(rng: std.Random, max_level_in: u8, empty_percent: u32) core.Board {
    var board: core.Board = std.mem.zeroes(core.Board);
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (rng.uintLessThan(u32, 100) < empty_percent) continue;
            const lvl: u5 = @intCast(1 + rng.uintLessThan(u8, max_level_in));
            board[r][c] = @as(core.Tile, 1) << lvl;
        }
    }
    return board;
}

test "slide and gain match core.GameState.slide on random boards" {
    initTables();
    var prng = std.Random.DefaultPrng.init(1);
    const rng = prng.random();
    for (0..200) |_| {
        const board = randomBoard(rng, 8, 35);
        const packed_b = pack(board);
        try testing.expectEqual(board, unpack(packed_b));
        for ([_]Direction{ .up, .left, .down, .right }) |d| {
            const got = slide(packed_b, d);
            var state = core.GameState{ .board = board };
            const want = state.slide(d);
            try testing.expectEqual(want.changed, got.changed);
            try testing.expectEqual(want.score_delta, got.gain);
            try testing.expectEqual(state.board, unpack(got.board));
        }
    }
}

test "transpose is its own inverse" {
    initTables();
    var prng = std.Random.DefaultPrng.init(2);
    const rng = prng.random();
    for (0..50) |_| {
        const b = pack(randomBoard(rng, 10, 30));
        try testing.expectEqual(b, transpose(transpose(b)));
    }
}

/// Straightforward reference on core boards, no memo: bounded depth or exact (no leaf).
const Ref = struct {
    fn stateValue(board: core.Board, depth: u16, leaf_c: f64, use_leaf: bool) f64 {
        var best: f64 = -std.math.inf(f64);
        var any = false;
        for ([_]Direction{ .up, .left, .down, .right }) |d| {
            var state = core.GameState{ .board = board };
            const moved = state.slide(d);
            if (!moved.changed) continue;
            any = true;
            const next_depth: u16 = if (depth == exact) exact else depth - 1;
            const cont = afterstateValue(state.board, next_depth, leaf_c, use_leaf);
            best = @max(best, @as(f64, @floatFromInt(moved.score_delta)) + cont);
        }
        return if (any) best else 0;
    }

    fn afterstateValue(board: core.Board, depth: u16, leaf_c: f64, use_leaf: bool) f64 {
        if (use_leaf and depth == 0) return leaf_c;
        var e: f64 = 0;
        for (board) |row| for (row) |tile| {
            if (tile == 0) e += 1;
        };
        if (e == 0) return stateValue(board, depth, leaf_c, use_leaf);
        var sum: f64 = 0;
        for (board, 0..) |row, r| for (row, 0..) |tile, c| {
            if (tile != 0) continue;
            for ([_]struct { v: core.Tile, p: f64 }{ .{ .v = 2, .p = 0.9 }, .{ .v = 4, .p = 0.1 } }) |sp| {
                var next = board;
                next[r][c] = sp.v;
                sum += sp.p / e * stateValue(next, depth, leaf_c, use_leaf);
            }
        };
        return sum;
    }
};

test "bounded depth matches the core-board reference" {
    initTables();
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    var solver = Solver.init(std.testing.allocator);
    defer solver.deinit();
    const Ctx = struct {
        fn leaf(_: ?*anyopaque, _: Board) f64 {
            return 3.5;
        }
    };
    solver.leaf_fn = Ctx.leaf;
    for (0..12) |_| {
        const board = randomBoard(rng, 5, 60);
        const b = pack(board);
        for ([_]u16{ 1, 2, 3 }) |depth| {
            solver.reset(10_000_000);
            const got = solver.stateValue(b, depth);
            try testing.expect(!solver.aborted);
            // reference leaf: afterstate depth 0 = 3.5
            const want = Ref.stateValue(board, depth, 3.5, true);
            try testing.expectApproxEqAbs(want, got, 1e-6);
        }
    }
}

test "exact on a board that ends after one merge" {
    initTables();
    // Full board, the only change left is the 32,32 pair on row 3. After the merge and the spawn
    // on the freed cell the board is full with no adjacent equal pair, so the game ends: the exact
    // value is the merge itself, 64.
    const board: core.Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 512, 1024, 2048, 4096 },
        .{ 8192, 16384, 32, 32 },
    };
    var solver = Solver.init(std.testing.allocator);
    defer solver.deinit();
    solver.reset(10_000);
    const v = solver.stateValue(pack(board), exact);
    try testing.expect(!solver.aborted);
    try testing.expectEqual(@as(f64, 64), v);
    // and the bounded depth 1 with a zero leaf agrees (the merge is the last reward)
    solver.reset(10_000);
    solver.leaf_fn = struct {
        fn leaf(_: ?*anyopaque, _: Board) f64 {
            return 0;
        }
    }.leaf;
    try testing.expectEqual(@as(f64, 64), solver.stateValue(pack(board), 1));
}

test "terminal board has zero value" {
    initTables();
    const board: core.Board = .{
        .{ 2, 4, 8, 16 },
        .{ 4, 8, 16, 32 },
        .{ 8, 16, 32, 64 },
        .{ 16, 32, 64, 128 },
    };
    var solver = Solver.init(std.testing.allocator);
    defer solver.deinit();
    solver.reset(1000);
    try testing.expectEqual(@as(f64, 0), solver.stateValue(pack(board), exact));
}

test "node cap aborts and reset clears the memo" {
    initTables();
    // Two 2s: the tree is huge, so a tiny cap must abort.
    var board: core.Board = std.mem.zeroes(core.Board);
    board[0][0] = 2;
    board[0][1] = 2;
    var solver = Solver.init(std.testing.allocator);
    defer solver.deinit();
    solver.reset(50);
    _ = solver.stateValue(pack(board), exact);
    try testing.expect(solver.aborted);
    try testing.expect(solver.nodes > 50);
    solver.reset(1000);
    try testing.expect(!solver.aborted);
    try testing.expectEqual(@as(u64, 0), solver.nodes);
    // bounded depth 1 is tiny and must resolve
    solver.leaf_fn = struct {
        fn leaf(_: ?*anyopaque, _: Board) f64 {
            return 0;
        }
    }.leaf;
    try testing.expectEqual(@as(f64, 4), solver.stateValue(pack(board), 1));
}
