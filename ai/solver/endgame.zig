//! Endgame survey: from stored deep-start boards (the risk pool) measure each start board's shape
//! and play it out with the shipped value net's 2-ply search, so shape features can be related to
//! the tail score the policy realises from that board.
//!
//! The pool holds boards recorded at 2048 / 4096 / 8192+ with 0..6 empty cells — exactly the
//! crowded endgame positions the "board efficiency" question is about. Each sampled board is a
//! fixed start: the same board played with different spawn streams gives the sampling error of the
//! feature -> outcome relation.
//!
//! usage: endgame [pool] [tier] [samples] [seed] [weights]
//! CSV to stdout:
//!   index,empties,max_tile,merges,legal,corner,chain,snake_breaks,sorted_pairs,sum_level,
//!   roughness,second_level,tiles,v,score,moves,final_max

const std = @import("std");
const core = @import("core");
const nn = @import("nn");
const parallel = @import("parallel");

const Board = core.Board;
const Direction = core.Direction;

const usage =
    \\usage: endgame [pool] [tier=4096] [samples=200] [seed=1] [weights=ai/solver/nn_weights.bin] [strategy=baseline] [mode=deep]
    \\
    \\  pool     a risk/shard dump (default /tmp/game2048-risk-v2.dmp)
    \\  tier     exact max tile of the start boards: 1024, 2048, 4096 (or 8192 = "8192 or deeper")
    \\  samples  how many boards to draw, spread evenly across the pool
    \\  seed     board k plays with seed + k
    \\  weights  value net
    \\
;

const Options = struct {
    pool: []const u8 = "/tmp/game2048-risk-v2.dmp",
    tier: core.Tile = 4096,
    samples: usize = 200,
    seed: u64 = 1,
    weights: []const u8 = "ai/solver/nn_weights.bin",
    /// First-move rule: `baseline` lets the 2-ply search pick; the others override the FIRST move
    /// from the start board and then continue with the baseline policy (same spawn stream), so the
    /// paired difference is that one choice.
    strategy: Strategy = .baseline,
    /// Search mode played after the optional first-move override: `deep` (2-ply), `deep3` (3-ply),
    /// `phase_h4` (3-ply, 4-ply at <=2 empties), etc. — any `nn.Mode` name.
    mode: nn.Mode = .deep,
};

const Strategy = enum { baseline, corner, smooth, young, corner4, corner4share };

/// Leaf multiplier for the search (#501), from GAME2048_LEAF_SCALE; 1 is the plain net value.
var leaf_scale: f64 = 1.0;

fn levelOf(tile: core.Tile) u8 {
    return if (tile == 0) 0 else @intCast(@ctz(tile));
}

fn empties(board: Board) u8 {
    var n: u8 = 0;
    for (board) |row| {
        for (row) |tile| n += @intFromBool(tile == 0);
    }
    return n;
}

/// Orthogonally adjacent equal nonzero pairs: the merges available right now.
fn merges(board: Board) u8 {
    var n: u8 = 0;
    for (board, 0..) |row, r| for (row, 0..) |tile, c| {
        if (tile == 0) continue;
        if (c + 1 < core.BoardSize and board[r][c + 1] == tile) n += 1;
        if (r + 1 < core.BoardSize and board[r + 1][c] == tile) n += 1;
    };
    return n;
}

/// Directions whose slide changes the board.
fn legalMoves(board: Board) u8 {
    var n: u8 = 0;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var state = core.GameState{ .board = board };
        if (state.slide(d).changed) n += 1;
    }
    return n;
}

/// The largest level sum over the four 2x2 corner blocks (the "collect the big tiles in the corner
/// four cells" shape the user asked about).
fn cornerBlock(board: Board) u8 {
    const blocks = [_][4]usize{
        .{ 0, 1, 4, 5 }, // top-left
        .{ 2, 3, 6, 7 }, // top-right
        .{ 8, 9, 12, 13 }, // bottom-left
        .{ 10, 11, 14, 15 }, // bottom-right
    };
    var best: u8 = 0;
    for (blocks) |cells| {
        var s: u8 = 0;
        for (cells) |cell| s += levelOf(board[cell / 4][cell % 4]);
        if (s > best) best = s;
    }
    return best;
}

/// 1 when the largest tile sits in a corner.
fn cornerMax(board: Board) u8 {
    const max = core.maxTile(board);
    if (max == 0) return 0;
    const corners = [_][2]usize{ .{ 0, 0 }, .{ 0, core.BoardSize - 1 }, .{ core.BoardSize - 1, 0 }, .{ core.BoardSize - 1, core.BoardSize - 1 } };
    for (corners) |rc| {
        if (board[rc[0]][rc[1]] == max) return 1;
    }
    return 0;
}

/// 1 when the largest tile touches an equal or half-size tile (an immediate merge or a staircase).
fn chainMax(board: Board) u8 {
    const max = core.maxTile(board);
    if (max == 0) return 0;
    const dirs = [_][2]i32{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 1 } };
    for (board, 0..) |row, r| for (row, 0..) |tile, c| {
        if (tile != max) continue;
        for (dirs) |d| {
            const nr = @as(i32, @intCast(r)) + d[0];
            const nc = @as(i32, @intCast(c)) + d[1];
            if (nr < 0 or nc < 0 or nr >= core.BoardSize or nc >= core.BoardSize) continue;
            const v = board[@intCast(nr)][@intCast(nc)];
            if (v == max or v == max / 2) return 1;
        }
    };
    return 0;
}

/// Number of ascents along the snake order (row 0 left->right, row 1 right->left, ...): 0 is the
/// ideal monotone snake. An empty->tile step counts as an ascent.
fn snakeBreaks(board: Board) u8 {
    var order: [16]u8 = undefined;
    var k: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const col = if (r % 2 == 0) c else core.BoardSize - 1 - c;
            order[k] = levelOf(board[r][col]);
            k += 1;
        }
    }
    var n: u8 = 0;
    for (1..order.len) |i| {
        if (order[i] > order[i - 1]) n += 1;
    }
    return n;
}

/// Ascending pairs left-to-right within rows and top-to-bottom within columns.
fn sortedPairs(board: Board) u8 {
    var n: u8 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize - 1) |c| {
            if (levelOf(board[r][c + 1]) > levelOf(board[r][c])) n += 1;
        }
    }
    for (0..core.BoardSize) |c| {
        for (0..core.BoardSize - 1) |r| {
            if (levelOf(board[r + 1][c]) > levelOf(board[r][c])) n += 1;
        }
    }
    return n;
}

/// Roughness: sum of |level difference| over the 24 adjacent pairs.
fn roughness(board: Board) u8 {
    var n: u8 = 0;
    for (board, 0..) |row, r| {
        for (row, 0..) |tile, c| {
            if (c + 1 < core.BoardSize) n += @intCast(@abs(@as(i16, levelOf(tile)) - @as(i16, levelOf(board[r][c + 1]))));
            if (r + 1 < core.BoardSize) n += @intCast(@abs(@as(i16, levelOf(tile)) - @as(i16, levelOf(board[r + 1][c]))));
        }
    }
    return n;
}

/// Second largest tile's level (0 when the board has only one tile).
fn secondLevel(board: Board) u8 {
    var top: u8 = 0;
    var second: u8 = 0;
    for (board) |row| {
        for (row) |tile| {
            const l = levelOf(tile);
            if (l > top) {
                second = top;
                top = l;
            } else if (l > second) second = l;
        }
    }
    return second;
}

/// The 16 cell levels as 16 hex digits, row-major.
fn boardHex(board: Board, out: *[16]u8) void {
    var k: usize = 0;
    for (board) |row| {
        for (row) |tile| {
            out[k] = "0123456789abcdef"[levelOf(tile)];
            k += 1;
        }
    }
}

fn sumLevel(board: Board) u32 {
    var s: u32 = 0;
    for (board) |row| {
        for (row) |tile| s += levelOf(tile);
    }
    return s;
}

const Outcome = struct {
    score: u32,
    moves: u32,
    final_max: core.Tile,
    /// The net's own value of the start board, in reward_scale units (score / 1000).
    v: f64,
};

/// The first move a fixed rule picks from `board`, ranked by its afterstate (slide only, no spawn):
/// `corner` prefers a cornered max, `smooth` the lowest roughness, `young` the lowest second tile.
fn ruleDir(board: Board, which: Strategy, vfn: nn.Value, cache: *nn.ValueCache, stats: *nn.Stats) ?Direction {
    var best: ?Direction = null;
    var best_key: [3]i32 = .{ std.math.minInt(i32), std.math.minInt(i32), std.math.minInt(i32) };
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var next = core.GameState{ .board = board };
        const moved = next.slide(d);
        if (!moved.changed) continue;
        const after = next.board;
        var key: [3]i32 = undefined;
        switch (which) {
            .baseline => unreachable,
            .corner => key = .{ cornerMax(after), -@as(i32, roughness(after)), -@as(i32, secondLevel(after)) },
            .smooth => key = .{ -@as(i32, roughness(after)), cornerMax(after), -@as(i32, secondLevel(after)) },
            .young => key = .{ -@as(i32, secondLevel(after)), -@as(i32, roughness(after)), cornerMax(after) },
            // "collect the big tiles in the corner four cells": the level sum of the best corner 2x2
            // block (corner4), or its share of the board's mass (corner4share), then smoothness.
            .corner4 => key = .{ cornerBlock(after), -@as(i32, roughness(after)), cornerMax(after) },
            .corner4share => key = .{
                @intCast(@as(u32, cornerBlock(after)) * 100 / @max(1, sumLevel(after))),
                -@as(i32, roughness(after)),
                cornerMax(after),
            },
        }
        if (best == null or std.mem.order(i32, &key, &best_key) == .gt) {
            best = d;
            best_key = key;
        }
    }
    _ = vfn;
    _ = cache;
    _ = stats;
    return best;
}

fn playFromBoard(vfn: nn.Value, board: Board, seed: u64) Outcome {
    return playFromBoardStrategy(vfn, board, seed, .baseline);
}

fn playFromBoardStrategy(vfn: nn.Value, board: Board, seed: u64, strategy: Strategy) Outcome {
    return playFromBoardMode(vfn, board, seed, strategy, .deep);
}

fn playFromBoardMode(vfn: nn.Value, board: Board, seed: u64, strategy: Strategy, mode: nn.Mode) Outcome {
    var prng = std.Random.DefaultPrng.init(seed);
    var state = core.GameState{ .board = board, .score = 0 };
    var cache: nn.ValueCache = .{};
    var stats: nn.Stats = .{};
    var moves: u32 = 0;
    if (strategy != .baseline) {
        if (nn.bestMoveWithCacheValueOpts(vfn, state, .deep, &stats, &cache, .{}) == null) return .{ .score = 0, .moves = 0, .final_max = core.maxTile(state.board), .v = 0 };
        if (ruleDir(board, strategy, vfn, &cache, &stats)) |d| {
            _ = state.move(d, prng.random());
            moves += 1;
        }
    }
    var vcache: nn.Cache = .{};
    const v = nn.forward(vfn.single, board, &vcache);
    while (true) {
        const dir = nn.bestMoveWithCacheValueOpts(vfn, state, mode, &stats, &cache, .{ .leaf_scale = leaf_scale }) orelse break;
        _ = state.move(dir, prng.random());
        moves += 1;
    }
    return .{ .score = state.score, .moves = moves, .final_max = core.maxTile(state.board), .v = v };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();
    var opts: Options = .{};
    if (args.next()) |t| opts.pool = t;
    if (args.next()) |t| opts.tier = std.fmt.parseInt(core.Tile, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "tier must be a tile" });
        return;
    };
    if (args.next()) |t| opts.samples = std.fmt.parseInt(usize, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "samples must be a number" });
        return;
    };
    if (args.next()) |t| opts.seed = std.fmt.parseInt(u64, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "seed must be a number" });
        return;
    };
    if (args.next()) |t| opts.weights = t;
    if (args.next()) |t| {
        opts.strategy = std.meta.stringToEnum(Strategy, t) orelse {
            std.debug.print("{s}\n{s}\n", .{ usage, "strategy must be baseline, corner, smooth or young" });
            return;
        };
    }
    if (args.next()) |t| {
        opts.mode = std.meta.stringToEnum(nn.Mode, t) orelse {
            std.debug.print("{s}\n{s}\n", .{ usage, "mode must be a search mode name (deep, deep3, phase_h4, ...)" });
            return;
        };
    }

    var dump: nn.Dump = .{};
    try dump.load(init.io, allocator, opts.pool);
    const boards = try allocator.alloc(Board, 65535);
    const found = dump.rungBoards(opts.tier, boards, null, .{});
    if (found == 0) {
        std.debug.print("error: pool {s} holds no board with max tile {d}\n", .{ opts.pool, opts.tier });
        return;
    }
    if (init.environ_map.get("GAME2048_LEAF_SCALE")) |text| {
        leaf_scale = std.fmt.parseFloat(f64, text) catch 1.0;
    }
    var net: nn.Net = undefined;
    try nn.load(&net, init.io, allocator, opts.weights);
    const vfn: nn.Value = .{ .single = &net };

    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(init.io, &buf);
    const w = &out.interface;
    try w.print("index,empties,max_tile,merges,legal,corner,chain,snake_breaks,sorted_pairs,sum_level,roughness,second_level,tiles,v,score,moves,final_max\n", .{});
    try w.flush();

    const n_take = @min(opts.samples, found);
    // A game's search uses the calling thread's cache only; the per-move root pool would start four
    // threads per game, which is wrong when games themselves are the unit of parallelism.
    nn.root_pool_enabled = false;
    const outcomes = try allocator.alloc(Outcome, n_take);
    const Ctx = struct { vfn: nn.Value, boards: []const Board, found: usize, n_take: usize, seed: u64, strategy: Strategy, mode: nn.Mode };
    parallel.map(Outcome, outcomes, Ctx{ .vfn = vfn, .boards = boards, .found = found, .n_take = n_take, .seed = opts.seed, .strategy = opts.strategy, .mode = opts.mode }, struct {
        fn f(c: Ctx, k: usize) Outcome {
            const idx = (k * c.found) / c.n_take;
            return playFromBoardMode(c.vfn, c.boards[idx], c.seed + @as(u64, @intCast(k)), c.strategy, c.mode);
        }
    }.f);
    for (outcomes, 0..) |o, k| {
        const idx = (k * found) / n_take;
        const board = boards[idx];
        var hex: [16]u8 = undefined;
        boardHex(board, &hex);
        try w.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{s},{d:.1},{d},{d},{d}\n", .{
            idx,
            empties(board),
            core.maxTile(board),
            merges(board),
            legalMoves(board),
            cornerMax(board),
            chainMax(board),
            snakeBreaks(board),
            sortedPairs(board),
            sumLevel(board),
            roughness(board),
            secondLevel(board),
            &hex,
            o.v,
            o.score,
            o.moves,
            o.final_max,
        });
    }
    try w.flush();
}
