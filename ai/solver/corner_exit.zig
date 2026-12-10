//! Corner-exit census (#426): what really happens when the largest tile leaves a corner at 8192+.
//!
//! The question is not whether the shape is nice (#379 compared boards statically) but what the
//! policy does after the fact, and whether the loss is the exit itself or the repair that follows. So
//! this plays whole games with the shipped net and the campaign's search, finds every move that takes
//! a *unique* maximum off a corner without raising the level, and then answers two questions per
//! event:
//!
//! - was the exit `forced` (every legal move breaks the corner) or `avoidable`?
//! - is the observed loss the exit itself? Each event is replayed twice from its pre-move board with
//!   the *same* cloned random stream — once taking the best corner-preserving move, once taking the
//!   move the policy played — so the two branches differ only in that one decision.
//!
//! The keep branch picks its move with one network evaluation of the afterstate, not a full search:
//! the counterfactual asks "what if the search had been told to keep the corner", and a 2-ply search
//! under that constraint would cost as much again per event. The docs say so.
//!
//! Events below 8192 are counted but not paired: the issue is about the anchor of an already-large
//! tile, and an exit at 1024 says nothing about it.
//!
//! usage: zig build corner-exit -- [games=20] [seed=30000] [net=ai/solver/nn_weights.bin] [min-level=13]

const std = @import("std");
const core = @import("core");
const nn = @import("nn");

const Board = core.Board;
const Direction = core.Direction;

const usage =
    \\Corner-exit census at 8192+ (#426).
    \\
    \\  games   games to play (default 20)
    \\  seed    base PRNG seed, game g uses seed + g (default 30000)
    \\  net     value net file (default ai/solver/nn_weights.bin)
    \\
;

/// Moves a branch is allowed to play after the event before it is called a survival. The issue asks
/// for 64 / 128 / 256; 128 is the one that decides `functional_recovery`, and the other two are
/// reported as prefix counts so they cost nothing extra. Branches still run to death (up to the cap)
/// because "survived 128" is only interesting next to "and then died at move 131".
const horizon: u32 = 128;
const short_horizon: u32 = 64;
const long_horizon: u32 = 256;
/// Hard cap on a replayed branch. A death at 8192+ is normally well inside this.
const branch_cap: u32 = 512;

const Options = struct {
    games: u32 = 20,
    seed: u64 = 30000,
    net_path: []const u8 = "ai/solver/nn_weights.bin",
    min_level: u8 = 13,
};

/// `log2` of a tile, 0 for an empty cell.
fn levelOf(tile: core.Tile) u8 {
    return if (tile == 0) 0 else @intCast(@ctz(tile));
}

fn maxLevel(board: Board) u8 {
    var best: u8 = 0;
    for (board) |row| {
        for (row) |tile| best = @max(best, levelOf(tile));
    }
    return best;
}

/// How many cells hold the board's maximum, and how many of those sit in a corner. The census is
/// about a *unique* maximum (two 8192s are a pair waiting to merge, not a broken anchor).
const MaxCells = struct { level: u8, total: u8, corners: u8 };

fn maxCells(board: Board) MaxCells {
    const level = maxLevel(board);
    var total: u8 = 0;
    var corners: u8 = 0;
    for (board, 0..) |row, r| for (row, 0..) |tile, c| {
        if (levelOf(tile) != level) continue;
        total += 1;
        const edge_row = r == 0 or r == core.BoardSize - 1;
        const edge_col = c == 0 or c == core.BoardSize - 1;
        if (edge_row and edge_col) corners += 1;
    };
    return .{ .level = level, .total = total, .corners = corners };
}

const Kind = enum {
    /// The unique maximum left every corner at the same level: the event this census is about.
    corner_exit,
    /// The maximum's level rose (8192 + 8192 -> 16384): a merge, never an exit.
    max_up,
    /// Anything else, including a maximum that never left a corner.
    other,
};

/// Classify one move by the boards before and after it (the after board already holds the spawn).
fn classify(before: Board, after: Board) Kind {
    const b = maxCells(before);
    const a = maxCells(after);
    if (a.level > b.level) return .max_up;
    if (b.total != 1 or b.corners != 1) return .other;
    if (a.level != b.level) return .other;
    if (a.corners != 0) return .other;
    return .corner_exit;
}

const Preserving = struct {
    /// The board's maximum is unique and on a corner, so the question is well posed at all.
    unique_corner_max: bool = false,
    moves: [4]bool = .{ false, false, false, false },

    fn count(self: Preserving) u8 {
        var n: u8 = 0;
        for (self.moves) |m| n += @intFromBool(m);
        return n;
    }

    /// `true` when no legal move keeps the maximum in a corner: the exit could not be avoided.
    fn forced(self: Preserving) bool {
        return self.unique_corner_max and self.count() == 0;
    }
};

const all_directions = [_]Direction{ .up, .down, .left, .right };

fn directionIndex(dir: Direction) usize {
    return switch (dir) {
        .up => 0,
        .down => 1,
        .left => 2,
        .right => 3,
    };
}

/// Which of the four moves keep the (unique, cornered) maximum in a corner at the same level. The
/// slide is spawn-free, which is right: the spawn cannot move the maximum.
fn preservingMoves(board: Board) Preserving {
    var out: Preserving = .{};
    const b = maxCells(board);
    if (b.total != 1 or b.corners != 1) return out;
    out.unique_corner_max = true;
    for (all_directions) |dir| {
        var next = core.GameState{ .board = board };
        const moved = next.slide(dir);
        if (!moved.changed) continue;
        const after = maxCells(next.board);
        if (after.level == b.level and after.total == 1 and after.corners == 1) {
            out.moves[directionIndex(dir)] = true;
        }
    }
    return out;
}

/// What one branch did after the event. `anchor` is the strict repair (the same level back in a
/// corner with a corner-preserving move and two empties to work with); `functional` is the weaker
/// "still alive at the horizon with the pre-exit room and merge count back".
const Branch = struct {
    moves: u32 = 0,
    score: u32 = 0,
    max_level: u8 = 0,
    /// Move index at which the strict repair happened, if it did.
    anchor_at: ?u32 = null,
    live_64: bool = false,
    live_128: bool = false,
    live_256: bool = false,
    functional: bool = false,
    /// The game ended before `branch_cap`.
    died: bool = false,

    fn anchor(self: *const Branch) bool {
        return self.anchor_at != null;
    }
};

fn empties(board: Board) u8 {
    var n: u8 = 0;
    for (board) |row| {
        for (row) |tile| n += @intFromBool(tile == 0);
    }
    return n;
}

fn mergesAvailable(board: Board) u8 {
    var n: u8 = 0;
    for (board, 0..) |row, r| for (row, 0..) |tile, c| {
        if (tile == 0) continue;
        if (c + 1 < core.BoardSize and board[r][c + 1] == tile) n += 1;
        if (r + 1 < core.BoardSize and board[r + 1][c] == tile) n += 1;
    };
    return n;
}

/// Play `state` with the shipped policy until death or `branch_cap`, watching for a strict repair.
fn playBranch(vfn: nn.Value, rng: std.Random, state_in: core.GameState, level: u8, floor_empties: u8, floor_merges: u8) Branch {
    var state = state_in;
    var out: Branch = .{};
    var cache: nn.ValueCache = .{};
    var stats: nn.Stats = .{};
    // The anchor may come back on the very first move, so test the starting board too.
    checkAnchor(&out, state.board, level);
    while (out.moves < branch_cap) {
        const dir = nn.bestMoveWithCacheValueOpts(vfn, state, .deep, &stats, &cache, .{}) orelse break;
        _ = state.move(dir, rng);
        out.moves += 1;
        checkAnchor(&out, state.board, level);
    }
    out.died = out.moves < branch_cap;
    out.live_64 = out.moves >= short_horizon;
    out.live_128 = out.moves >= horizon;
    out.live_256 = out.moves >= long_horizon;
    out.score = state.score;
    out.max_level = maxLevel(state.board);
    out.functional = out.moves >= horizon and empties(state.board) >= floor_empties and
        mergesAvailable(state.board) >= floor_merges;
    return out;
}

fn checkAnchor(out: *Branch, board: Board, level: u8) void {
    if (out.anchor_at != null) return;
    const m = maxCells(board);
    if (m.level != level or m.corners == 0) return;
    if (empties(board) < 2) return;
    if (preservingMoves(board).count() == 0) return;
    out.anchor_at = out.moves;
}

/// The corner-preserving move with the best one-ply value (see the file comment).
fn bestPreserving(vfn: nn.Value, board: Board, keep: Preserving) ?Direction {
    var best: ?Direction = null;
    var best_value: f64 = -std.math.inf(f64);
    for (all_directions) |dir| {
        if (!keep.moves[directionIndex(dir)]) continue;
        var next = core.GameState{ .board = board };
        const moved = next.slide(dir);
        if (!moved.changed) continue;
        var cache: nn.Cache = .{};
        const value: f64 = nn.forward(vfn.single, next.board, &cache);
        if (value > best_value) {
            best_value = value;
            best = dir;
        }
    }
    return best;
}

const Census = struct {
    events: u32 = 0,
    forced: u32 = 0,
    avoidable: u32 = 0,
    /// Same-level exits below `min_level`: counted, never paired.
    below_min: u32 = 0,
    max_up: u32 = 0,
    /// Events where both branches were replayed: the paired comparison.
    paired: u32 = 0,
    kept: u32 = 0,
    broken: u32 = 0,
    keep_anchor: u32 = 0,
    break_anchor: u32 = 0,
    keep_anchor_moves: u64 = 0,
    break_anchor_moves: u64 = 0,
    keep_functional: u32 = 0,
    break_functional: u32 = 0,
    keep_live_128: u32 = 0,
    break_live_128: u32 = 0,
    keep_live_256: u32 = 0,
    break_live_256: u32 = 0,
    keep_died: u32 = 0,
    break_died: u32 = 0,
    /// Paired differences over events where both branches were played.
    survive_diff_sum: f64 = 0,
    survive_diff_sq: f64 = 0,
    score_diff_sum: f64 = 0,
    score_diff_sq: f64 = 0,

    fn addPair(self: *Census, keep: Branch, broke: Branch) void {
        const survive: f64 = @as(f64, @floatFromInt(keep.moves)) - @as(f64, @floatFromInt(broke.moves));
        const score: f64 = @as(f64, @floatFromInt(keep.score)) - @as(f64, @floatFromInt(broke.score));
        self.paired += 1;
        self.survive_diff_sum += survive;
        self.survive_diff_sq += survive * survive;
        self.score_diff_sum += score;
        self.score_diff_sq += score * score;
        self.keep_anchor += @intFromBool(keep.anchor());
        self.break_anchor += @intFromBool(broke.anchor());
        self.keep_anchor_moves += keep.anchor_at orelse 0;
        self.break_anchor_moves += broke.anchor_at orelse 0;
        self.keep_functional += @intFromBool(keep.functional);
        self.break_functional += @intFromBool(broke.functional);
        self.keep_live_128 += @intFromBool(keep.live_128);
        self.break_live_128 += @intFromBool(broke.live_128);
        self.keep_live_256 += @intFromBool(keep.live_256);
        self.break_live_256 += @intFromBool(broke.live_256);
        self.keep_died += @intFromBool(keep.died);
        self.break_died += @intFromBool(broke.died);
        if (keep.moves > broke.moves) self.kept += 1;
        if (keep.moves < broke.moves) self.broken += 1;
    }

    fn mean(self: *const Census, sum: f64) f64 {
        return if (self.paired == 0) 0 else sum / @as(f64, @floatFromInt(self.paired));
    }

    fn meanU64(sum: u64, count: u32) f64 {
        return if (count == 0) 0 else @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(count));
    }

    /// Standard error of the paired mean difference; 0 with a single pair.
    fn stderr(self: *const Census, sum: f64, sq: f64) f64 {
        const n = @as(f64, @floatFromInt(self.paired));
        if (self.paired < 2) return 0;
        const mean_ = sum / n;
        const variance = (sq - n * mean_ * mean_) / (n - 1);
        return @sqrt(@max(variance, 0) / n);
    }
};

fn report(c: *const Census, games: u32) void {
    std.debug.print(
        "\\games={d} events={d} forced={d} avoidable={d} below_min={d} max_up={d} paired={d}\n",
        .{ games, c.events, c.forced, c.avoidable, c.below_min, c.max_up, c.paired },
    );
    std.debug.print(
        \\                 actual  keep
        \\  anchor back    {d:>6}  {d:>4}   (mean move {d:.1} / {d:.1})
        \\  functional     {d:>6}  {d:>4}
        \\  alive 128       {d:>6}  {d:>4}
        \\  alive 256       {d:>6}  {d:>4}
        \\  died < cap      {d:>6}  {d:>4}
        \\
    , .{
        c.break_anchor,     c.keep_anchor,     Census.meanU64(c.break_anchor_moves, c.break_anchor), Census.meanU64(c.keep_anchor_moves, c.keep_anchor),
        c.break_functional, c.keep_functional, c.break_live_128,                                     c.keep_live_128,
        c.break_live_256,   c.keep_live_256,   c.break_died,                                         c.keep_died,
    });
    std.debug.print(
        "  keep longer {d} / break longer {d}\n  survive diff {d:.2} ± {d:.2} moves\n  score   diff {d:.1} ± {d:.1}\n",
        .{ c.kept, c.broken, c.mean(c.survive_diff_sum), c.stderr(c.survive_diff_sum, c.survive_diff_sq), c.mean(c.score_diff_sum), c.stderr(c.score_diff_sum, c.score_diff_sq) },
    );
    std.debug.print("METRIC corner_exit_events={d}\n", .{c.events});
    std.debug.print("METRIC corner_exit_forced={d}\n", .{c.forced});
    std.debug.print("METRIC corner_exit_avoidable={d}\n", .{c.avoidable});
    std.debug.print("METRIC corner_exit_max_up={d}\n", .{c.max_up});
    std.debug.print("METRIC corner_exit_survive_diff={d:.2}\n", .{c.mean(c.survive_diff_sum)});
    std.debug.print("METRIC corner_exit_score_diff={d:.1}\n", .{c.mean(c.score_diff_sum)});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();
    var opts: Options = .{};
    if (args.next()) |text| opts.games = std.fmt.parseInt(u32, text, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "games must be a number" });
        return;
    };
    if (args.next()) |text| opts.seed = std.fmt.parseInt(u64, text, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "seed must be a number" });
        return;
    };
    if (args.next()) |text| opts.net_path = text;
    if (args.next()) |text| opts.min_level = std.fmt.parseInt(u8, text, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "min-level must be a number" });
        return;
    };

    var net: nn.Net = undefined;
    try nn.load(&net, init.io, allocator, opts.net_path);
    const vfn: nn.Value = .{ .single = &net };

    var census: Census = .{};
    var g: u32 = 0;
    while (g < opts.games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(opts.seed + g);
        var state = core.GameState.gameStart(prng.random());
        var cache: nn.ValueCache = .{};
        var stats: nn.Stats = .{};
        while (true) {
            const before = state.board;
            const dir = nn.bestMoveWithCacheValueOpts(vfn, state, .deep, &stats, &cache, .{}) orelse break;
            const rng_before = prng;
            const moved = state.move(dir, prng.random());
            if (!moved.changed) continue;
            const pre = maxCells(before);
            switch (classify(before, state.board)) {
                .max_up => census.max_up += @intFromBool(pre.level >= opts.min_level),
                .other => {},
                .corner_exit => {
                    census.events += 1;
                    if (pre.level < opts.min_level) {
                        census.below_min += 1;
                        continue;
                    }
                    const keep = preservingMoves(before);
                    const level = pre.level;
                    const floor_empties = empties(before);
                    const floor_merges = mergesAvailable(before);
                    if (keep.forced()) {
                        census.forced += 1;
                        continue;
                    }
                    census.avoidable += 1;
                    const keep_dir = bestPreserving(vfn, before, keep) orelse continue;
                    // Two clones of the same stream: the branches differ only in the move.
                    var rng_keep = rng_before;
                    var rng_break = rng_before;
                    var keep_state = core.GameState{ .board = before };
                    _ = keep_state.move(keep_dir, rng_keep.random());
                    var break_state = core.GameState{ .board = before };
                    _ = break_state.move(dir, rng_break.random());
                    if (levelOf(core.maxTile(keep_state.board)) != level) continue;
                    const a = playBranch(vfn, rng_keep.random(), keep_state, level, floor_empties, floor_merges);
                    const b = playBranch(vfn, rng_break.random(), break_state, level, floor_empties, floor_merges);
                    census.addPair(a, b);
                },
            }
        }
    }
    report(&census, opts.games);
}

// ---- tests ----

const test_board_corner: Board = .{
    .{ 8192, 2, 4, 0 },
    .{ 1024, 0, 0, 0 },
    .{ 0, 0, 0, 0 },
    .{ 0, 0, 0, 0 },
};

test "classify calls a same-level move off the corner a corner exit" {
    // 8192 slides right and lands at (0,1), mid-row; the spawn (a 2 at (3,3)) leaves every corner
    // off-max, so the maximum is alive but no longer anchored.
    const after: Board = .{
        .{ 0, 8192, 2, 4 },
        .{ 1024, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 2 },
    };
    try std.testing.expectEqual(Kind.corner_exit, classify(test_board_corner, after));
}

test "classify does not fire when the maximum slides into another corner" {
    // The same board with no trailing gap: the slide parks 8192 at (0,3), still a corner.
    const before: Board = .{
        .{ 8192, 2, 4, 8 },
        .{ 1024, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const after: Board = .{
        .{ 0, 2, 4, 8192 },
        .{ 1024, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 2 },
    };
    try std.testing.expectEqual(Kind.other, classify(before, after));
}

test "classify never calls a merge up a corner exit" {
    const before: Board = .{
        .{ 8192, 8192, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const after: Board = .{
        .{ 16384, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    try std.testing.expectEqual(Kind.max_up, classify(before, after));
}

test "classify ignores boards without a unique cornered maximum" {
    // Two 8192s: a pair waiting to merge, not an anchor.
    const two: Board = .{
        .{ 8192, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 8192 },
    };
    const after: Board = .{
        .{ 0, 0, 0, 8192 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 8192, 0, 0, 0 },
    };
    try std.testing.expectEqual(Kind.other, classify(two, after));
    // An empty board has no maximum at all.
    try std.testing.expectEqual(Kind.other, classify(std.mem.zeroes(Board), std.mem.zeroes(Board)));
}

test "preservingMoves reports the corner as forced when the maximum is boxed in" {
    // 8192 at (0,0) with a row and a column of small tiles: up and left do nothing, down and right
    // slide the 8192 off the corner, so nothing keeps it.
    const boxed: Board = .{
        .{ 8192, 1024, 512, 0 },
        .{ 1024, 0, 0, 0 },
        .{ 512, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const p = preservingMoves(boxed);
    try std.testing.expect(p.unique_corner_max);
    try std.testing.expect(p.forced());

    // Room below and to the right of the column means down keeps the corner.
    const open: Board = .{
        .{ 8192, 1024, 512, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const o = preservingMoves(open);
    try std.testing.expect(!o.forced());
    try std.testing.expect(o.moves[directionIndex(.left)] or o.moves[directionIndex(.down)] or o.moves[directionIndex(.up)]);
}

test "maxCells counts a duplicated maximum" {
    const board: Board = .{
        .{ 8192, 8192, 2, 2 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const m = maxCells(board);
    try std.testing.expectEqual(@as(u8, 13), m.level);
    try std.testing.expectEqual(@as(u8, 2), m.total);
    try std.testing.expectEqual(@as(u8, 1), m.corners);
}
