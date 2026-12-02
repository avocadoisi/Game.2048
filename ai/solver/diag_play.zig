const std = @import("std");
const core = @import("core");
const nn = @import("nn");
const ntuple = @import("ntuple");

const Board = core.Board;
const Direction = core.Direction;
const GameState = core.GameState;

const usage =
    \\usage: diag_play <games> <seed> [weights_path] [mode] [drop_threshold]
    \\       diag_play whatif <seed> [weights_path] [from_move]
    \\
    \\Modes:
    \\  play    (default) one CSV row per move of a full game with the shipped policy:
    \\          game,move,score,empties,max,corner,dir,v_after,delta_v,best_root,nbig,pairmax,mass,
    \\          snake_breaks,lane_mass,usable_empties,line_span,holes,tail_gap,arm_len,arm_near_empty,far_empty,corridor,partner_n,partner_d
    \\          `v_after` is the net's one-ply value of the state after the chosen move and its spawn,
    \\          `delta_v` its change since the previous move, `corner` the largest tile in a corner.
    \\          `drop_threshold` > 0 also prints the 4x4 board before every move whose `delta_v` is
    \\          below -threshold (#152).
    \\  decide  per-sampled-move signals vs whether a deeper search picks the same move (#384)
    \\  spawn4  per-sampled-move "a 4 instead of a 2" gap at the root, for the #382 trigger
    \\  ntu     per-sampled-move disagreement between the NN and an n-tuple table (#355)
    \\  roll    per-sampled-move finite rollout value vs the 3-ply referee (#354)
    \\  corner  counterfactual corner probe (#379): at sampled moves, swap the unique largest tile
    \\          with every other cell and print the net's value delta per destination
    \\          (c = corner, e = edge, i = interior), so "does V already price the corner?" is
    \\          answered on the same board instead of across boards.
    \\  skill   headroom gate for a tail rerank (#158): from sampled tight positions (<=4 empties),
    \\          force each direction and finish with the policy on the same spawn tape, streams times.
    \\          Per position the stream-averaged score per direction is the measured expectation, so
    \\          the policy's own pick can be scored against it without another net.
    \\          args: games seed weights every streams max_empties limit min_max min_move tail_mode
    \\  whatif  play one game to `from_move`, then force each legal direction there and let the policy
    \\          finish: the undo experiment, run offline without touching the game's random stream.
    \\
    \\  games          number of full games (default 3)
    \\  seed           first game seed; game g uses seed + g (default 9000)
    \\  weights_path   net to load (default ai/solver/nn_weights.bin)
    \\  mode           deep | deep3 | phase_h4 | phase_h4c3 | phase_h5z (default phase_h4)
    \\
;

fn modeOf(name: []const u8) !nn.Mode {
    if (std.mem.eql(u8, name, "deep")) return .deep;
    if (std.mem.eql(u8, name, "deep3")) return .deep3;
    if (std.mem.eql(u8, name, "phase_h4")) return .phase_h4;
    if (std.mem.eql(u8, name, "phase_h4c3")) return .phase_h4c3;
    if (std.mem.eql(u8, name, "phase_h5z")) return .phase_h5z;
    return error.UnknownMode;
}

/// Cells holding nothing: the axis the drops are bucketed by.
fn emptiesOf(board: Board) u32 {
    var n: u32 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell == 0) n += 1;
        }
    }
    return n;
}

fn maxTileOf(board: Board) core.Tile {
    var best: core.Tile = 0;
    for (board) |row| {
        for (row) |cell| best = @max(best, cell);
    }
    return best;
}

/// The largest tile sitting in one of the four corners: the discipline a human looks at first.
fn maxCorner(board: Board) core.Tile {
    return @max(
        @max(board[0][0], board[0][core.BoardSize - 1]),
        @max(board[core.BoardSize - 1][0], board[core.BoardSize - 1][core.BoardSize - 1]),
    );
}

fn bigCount(board: Board) u32 {
    var n: u32 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell >= 512) n += 1;
        }
    }
    return n;
}

/// Whether some other cell already holds the largest tile, i.e. whether it has a merge partner.
fn maxHasPair(board: Board) bool {
    const top = maxTileOf(board);
    var seen: u32 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell == top and top != 0) seen += 1;
        }
    }
    return seen > 1;
}

/// Level (log2) of a cell, with 0 for an empty one: 0 is the floor of the ladder, not a gap.
fn levelOf(cell: core.Tile) u32 {
    return if (cell == 0) 0 else @ctz(cell);
}

/// The boustrophedon order the boards are supposed to follow: row 0 left to right, row 1 right to
/// left, and so on, so the ladder snakes down the board (abcd/hgfe/ijkl/ponm in the issue's picture).
fn snakeCell(i: usize) [2]usize {
    const r = i / core.BoardSize;
    const c = if (r % 2 == 0) i % core.BoardSize else core.BoardSize - 1 - (i % core.BoardSize);
    return .{ r, c };
}

/// Steps that climb the ladder the wrong way along the snake (#386). A perfect snake reads as a
/// non-increasing level sequence, so every ascent — including an empty cell followed by a tile — is a
/// break. 0 means the board is exactly the shape the policy is supposed to build.
fn snakeBreaks(board: Board) u32 {
    var breaks: u32 = 0;
    var prev = levelOf(board[snakeCell(0)[0]][snakeCell(0)[1]]);
    for (1..core.BoardSize * core.BoardSize) |i| {
        const cell = snakeCell(i);
        const here = levelOf(board[cell[0]][cell[1]]);
        if (here > prev) breaks += 1;
        prev = here;
    }
    return breaks;
}

/// Share (percent) of the level mass that sits in the two columns next to the largest tile's edge.
/// The observed "2-column block" (abcx/defx/gxxx/xxxx) puts almost everything there, so a high value
/// is the shape the issue is about; a full snake spreads the mass across all four columns.
fn laneMass(board: Board) u32 {
    var top: core.Tile = 0;
    var top_col: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] > top) {
                top = board[r][c];
                top_col = c;
            }
        }
    }
    const first: usize = if (top_col < 2) 0 else 2;
    var total: u32 = 0;
    var lane: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const lvl = levelOf(board[r][c]);
            total += lvl;
            if (c == first or c == first + 1) lane += lvl;
        }
    }
    return if (total == 0) 0 else (lane * 100) / total;
}

/// Empty cells that touch a tile of 32 or more: the room a tail can still use. Empty cells sealed
/// off behind the big tiles are the waste the "block" shape creates.
fn usableEmpties(board: Board) u32 {
    var n: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != 0) continue;
            var usable = false;
            if (r > 0 and board[r - 1][c] >= 32) usable = true;
            if (r + 1 < core.BoardSize and board[r + 1][c] >= 32) usable = true;
            if (c > 0 and board[r][c - 1] >= 32) usable = true;
            if (c + 1 < core.BoardSize and board[r][c + 1] >= 32) usable = true;
            if (usable) n += 1;
        }
    }
    return n;
}

/// Where a cell sits on the boustrophedon path: the total order a perfect snake would be built along.
/// These three columns (#387) are geometry relative to that path — the policy does NOT follow it (its
/// big tiles stack in one edge column), so treat them as a description, not as "usable area".
fn pathIndex(r: usize, c: usize) usize {
    return r * core.BoardSize + (if (r % 2 == 0) c else core.BoardSize - 1 - c);
}

/// The furthest cell on the path that still holds a tile: the usable region cannot extend past it
/// without breaking the monotone order. A finished snake reads 15, the observed two-column block 6-8.
fn lineSpan(board: Board) u32 {
    var span: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != 0) span = @max(span, @as(u32, @intCast(pathIndex(r, c))));
        }
    }
    return span;
}

/// Empty cells in front of the last tile on the path: slots the ladder skipped, so a spawn landing
/// there is cut off from the tail (#387).
fn holes(board: Board) u32 {
    const span = lineSpan(board);
    var n: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] == 0 and pathIndex(r, c) < span) n += 1;
        }
    }
    return n;
}

/// Path distance between the two tiles that must merge next (the largest level). 0 when the largest
/// tile has no partner: every extra cell between them is a cell the pair has to travel (#387).
fn tailGap(board: Board) u32 {
    const top = maxTileOf(board);
    if (top == 0) return 0;
    var first: ?usize = null;
    var second: ?usize = null;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != top) continue;
            const i = pathIndex(r, c);
            if (first == null) {
                first = i;
            } else if (second == null) {
                second = i;
            } else {
                second = @min(second.?, i);
            }
        }
    }
    const a = first orelse return 0;
    const b = second orelse return 0;
    return @intCast(if (a > b) a - b else b - a);
}

/// The arm (#387): the cells holding the two largest levels, chained from the largest tile through
/// 4-neighbours. That is the ladder the policy actually builds (an edge column), and the cells
/// outside it are the scratch area a spawn has to be parked in.
fn armOf(board: Board) [core.BoardCellCount]bool {
    var mark: [core.BoardCellCount]bool = @splat(false);
    const max = maxTileOf(board);
    if (max < 8) return mark;
    const floor_level = levelOf(max) - 1;
    var seed: ?usize = null;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] == max) seed = r * core.BoardSize + c;
        }
    }
    var stack: [core.BoardCellCount]usize = undefined;
    var n: usize = 0;
    if (seed) |s| {
        mark[s] = true;
        stack[0] = s;
        n = 1;
    }
    while (n > 0) {
        n -= 1;
        const cell = stack[n];
        const r = cell / core.BoardSize;
        const c = cell % core.BoardSize;
        const step = [_][2]isize{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
        for (step) |d| {
            const nr = @as(isize, @intCast(r)) + d[0];
            const nc = @as(isize, @intCast(c)) + d[1];
            if (nr < 0 or nc < 0 or nr >= core.BoardSize or nc >= core.BoardSize) continue;
            const rr: usize = @intCast(nr);
            const cc: usize = @intCast(nc);
            if (mark[rr * core.BoardSize + cc]) continue;
            if (board[rr][cc] == 0 or levelOf(board[rr][cc]) < floor_level) continue;
            mark[rr * core.BoardSize + cc] = true;
            stack[n] = rr * core.BoardSize + cc;
            n += 1;
        }
    }
    return mark;
}

/// Arm length, empty cells touching it, and empty cells that touch no arm cell at all (#387): the
/// last number is the part of the board a spawn reaches only after the arm has moved.
fn armStats(board: Board) struct { len: u32, near: u32, far: u32 } {
    const mark = armOf(board);
    var len: u32 = 0;
    var near: u32 = 0;
    var far: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (mark[r * core.BoardSize + c]) len += 1;
        }
    }
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != 0) continue;
            var touches = false;
            var dr: isize = -1;
            while (dr <= 1) : (dr += 1) {
                var dc: isize = -1;
                while (dc <= 1) : (dc += 1) {
                    const nr = @as(isize, @intCast(r)) + dr;
                    const nc = @as(isize, @intCast(c)) + dc;
                    if (nr < 0 or nc < 0 or nr >= core.BoardSize or nc >= core.BoardSize) continue;
                    if (mark[@as(usize, @intCast(nr)) * core.BoardSize + @as(usize, @intCast(nc))]) touches = true;
                }
            }
            if (touches) near += 1 else far += 1;
        }
    }
    return .{ .len = len, .near = near, .far = far };
}

/// Sum of levels: the total tile mass, a monotone measure of how much has been built.
fn massOf(board: Board) u32 {
    var m: u32 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell != 0) m += @ctz(cell);
        }
    }
    return m;
}

/// Empties on the arm's own lines: cells a slide can feed into without leaving the lane. Small means
/// the arm is walled in with nowhere to put its partner — the "narrow corridor" of #387/#388.
fn corridorOf(board: Board) u32 {
    const arm = armOf(board);
    var seen: [core.BoardCellCount]bool = @splat(false);
    var count: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (!arm[r * core.BoardSize + c]) continue;
            for ([_][2]isize{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } }) |d| {
                var nr = @as(isize, @intCast(r)) + d[0];
                var nc = @as(isize, @intCast(c)) + d[1];
                while (nr >= 0 and nc >= 0 and nr < core.BoardSize and nc < core.BoardSize) : ({
                    nr += d[0];
                    nc += d[1];
                }) {
                    const rr: usize = @intCast(nr);
                    const cc: usize = @intCast(nc);
                    if (board[rr][cc] != 0) break;
                    if (!seen[rr * core.BoardSize + cc]) {
                        seen[rr * core.BoardSize + cc] = true;
                        count += 1;
                    }
                }
            }
        }
    }
    return count;
}

/// #389: how far the next arm segment is. `n` = tiles of max/2 on the board, `d` = Manhattan
/// distance from the closest one to the arm (99 when there is none).
fn partnerStats(board: Board) [2]u32 {
    const max = maxTileOf(board);
    if (max < 4) return .{ 0, 99 };
    const target = max / 2;
    var n: u32 = 0;
    var best: u32 = 99;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != target) continue;
            n += 1;
            for (0..core.BoardSize) |ar| {
                for (0..core.BoardSize) |ac| {
                    if (board[ar][ac] != max) continue;
                    const dr = if (r > ar) r - ar else ar - r;
                    const dc = if (c > ac) c - ac else ac - c;
                    const d: u32 = @intCast(dr + dc);
                    if (d < best) best = d;
                }
            }
        }
    }
    return .{ n, best };
}

fn printBoard(board: Board) void {
    for (board) |row| {
        var line: [80]u8 = undefined;
        var n: usize = 0;
        for (row) |cell| {
            const written = std.fmt.bufPrint(line[n..], "{d:>6}", .{cell}) catch break;
            n += written.len;
        }
        std.debug.print("    |{s}\n", .{line[0..n]});
    }
}

fn dirName(d: Direction) []const u8 {
    return switch (d) {
        .up => "U",
        .left => "L",
        .down => "D",
        .right => "R",
    };
}

/// Plays the shipped policy from a fresh game for `moves` moves; returns the state reached.
fn playTo(net: *const nn.Net, rng: std.Random, moves: u32) GameState {
    const vfn: nn.Value = .{ .single = net };
    var state: GameState = .{};
    _ = state.spawnRandomTile(rng);
    _ = state.spawnRandomTile(rng);
    var i: u32 = 0;
    while (i < moves) : (i += 1) {
        const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
        _ = state.slideTrusted(chosen);
        _ = state.spawnRandomTile(rng);
    }
    return state;
}

/// #354: a finite rollout from each root move, compared with the 3-ply referee. The rollout plays
/// the NN's 2-ply policy for `horizon` moves with its own spawn stream (one seed per rollout index,
/// shared by every direction so the draws are common up to where the boards diverge), sums the score
/// and adds the final afterstate's value. Values are in units of 1,000 points.
fn rolloutValue(vfn: nn.Value, state: GameState, dir: Direction, seed: u64, horizon: u32) f64 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var s = state;
    var total: f64 = 0;
    if (!s.slideTrusted(dir).changed) return -std.math.inf(f64);
    total += @floatFromInt(s.score);
    var h: u32 = 0;
    while (h < horizon) : (h += 1) {
        const mv = nn.bestMoveValue(vfn, s, nn.Mode.deep) orelse break;
        if (!s.slideTrusted(mv).changed) break;
        total += @floatFromInt(s.score);
        _ = s.spawnRandomTile(rng);
    }
    var cache: nn.Cache = .{};
    return total / 1000.0 + nn.valueAt(vfn, s.board, &cache);
}

fn rollMode(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 2;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 5000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 200;
    const horizon: u32 = if (args.len > 6) try std.fmt.parseInt(u32, args[6], 10) else 40;
    const samples: u32 = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 4;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,empties,roll_best,v3_best,v3_roll,diff\n", .{});
    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            if (move % every == 0) {
                var rollv = [_]f64{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var probe = state;
                    if (!probe.slideTrusted(d).changed) continue;
                    var acc: f64 = 0;
                    var r: u32 = 0;
                    while (r < samples) : (r += 1) {
                        acc += rolloutValue(vfn, state, d, 0x9e3779b97f4a7c15 ^ (@as(u64, move) << 8) ^ r, horizon);
                    }
                    rollv[i] = acc / @as(f64, @floatFromInt(samples));
                }
                var v3 = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                var best3: f64 = -std.math.inf(f64);
                var best3_i: usize = 4;
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var probe = state;
                    if (!probe.slideTrusted(d).changed) continue;
                    var cache: nn.ValueCache = .{};
                    v3[i] = nn.scoreRootMoveValue(vfn, state, nn.Mode.deep3, d, &cache) orelse std.math.nan(f64);
                    if (v3[i] > best3) {
                        best3 = v3[i];
                        best3_i = i;
                    }
                }
                var roll_i: usize = 4;
                var best_roll: f64 = -std.math.inf(f64);
                for (rollv, 0..) |v, i| {
                    if (v > best_roll) {
                        best_roll = v;
                        roll_i = i;
                    }
                }
                const dirs = [_]Direction{ .up, .left, .down, .right };
                var empties: u32 = 0;
                for (0..core.BoardSize) |r| {
                    for (0..core.BoardSize) |c| if (state.board[r][c] == 0) {
                        empties += 1;
                    };
                }
                std.debug.print("{d},{d},{d},{s},{s},{d:.2},{d:.2},{d:.2}\n", .{
                    g,                                                  move,        empties,    if (roll_i == 4) "-" else @tagName(dirs[roll_i]),
                    if (best3_i == 4) "-" else @tagName(dirs[best3_i]), v3[best3_i], v3[roll_i], if (roll_i == 4) 0 else v3[roll_i] - v3[best3_i],
                });
            }
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
    }
}

/// #355: does the n-tuple representation disagree with the NN on the same positions, and how often is
/// the n-tuple's choice inside the NN's top two? The table is the quantized wide one the browser
/// plays (1-ply, summed readout); a `deep` n-tuple is stronger (105,315 vs 68,383) but the premise
/// only needs the disagreement rate of a *different* representation.
fn ntuMode(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 3;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 5000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 100;
    const table = if (args.len > 6) args[6] else "ai/solver/ntuple_wide_q16.bin";
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    const q = try ntuple.loadQuantized(init.io, gpa, table);
    std.debug.print("game,move,empties,nn_best,nn_second,ntu,same,in_top2,v3_best,v3_ntu\n", .{});
    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            if (move % every == 0) {
                var vals = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var probe = state;
                    if (!probe.slideTrusted(d).changed) continue;
                    var cache: nn.ValueCache = .{};
                    vals[i] = nn.scoreRootMoveValue(vfn, state, nn.Mode.deep, d, &cache) orelse std.math.nan(f64);
                }
                var best_i: usize = 4;
                var second_i: usize = 4;
                var best_v: f64 = -std.math.inf(f64);
                var second_v: f64 = -std.math.inf(f64);
                for (vals, 0..) |v, i| {
                    if (std.math.isNan(v)) continue;
                    if (v > best_v) {
                        second_v = best_v;
                        second_i = best_i;
                        best_v = v;
                        best_i = i;
                    } else if (v > second_v) {
                        second_v = v;
                        second_i = i;
                    }
                }
                const dirs = [_]Direction{ .up, .left, .down, .right };
                const ntu_dir = ntuple.bestMoveQuantized(&q, state) orelse dirs[best_i];
                const ntu_i = @backingInt(ntu_dir);
                var empties: u32 = 0;
                for (0..core.BoardSize) |r| {
                    for (0..core.BoardSize) |c| if (state.board[r][c] == 0) {
                        empties += 1;
                    };
                }
                // The referee: the 3-ply value of both candidates, so "who is right" has a number even
                // though deep3 is itself only +4k over deep.
                var v3 = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var probe = state;
                    if (!probe.slideTrusted(d).changed) continue;
                    var cache: nn.ValueCache = .{};
                    v3[i] = nn.scoreRootMoveValue(vfn, state, nn.Mode.deep3, d, &cache) orelse std.math.nan(f64);
                }
                std.debug.print("{d},{d},{d},{s},{s},{s},{d},{d},{d:.2},{d:.2}\n", .{
                    g,                 move,                          empties,                                            @tagName(dirs[best_i]), if (second_i == 4) "-" else @tagName(dirs[second_i]),
                    @tagName(ntu_dir), @intFromBool(ntu_i == best_i), @intFromBool(ntu_i == best_i or ntu_i == second_i), v3[best_i],             v3[ntu_i],
                });
            }
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
    }
}

/// #382: how much does a 4 instead of a 2 cost at the root, and would a trigger ever fire?
/// For every root direction we price the afterstate's leaf value with a 4 and with a 2 in the same
/// empty cell and average over the cells, so `gap` is the worst direction's mean loss from the 4.
/// Values are in units of 1,000 points (the same scale as the trigger thresholds 1..3).
fn spawn4(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 4;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 5000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 100;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,empties,gap,argmax_flip\n", .{});
    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            if (move % every == 0) {
                var v2 = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                var v4 = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var after = state;
                    if (!after.slideTrusted(d).changed) continue;
                    var sum2: f64 = 0;
                    var sum4: f64 = 0;
                    var cells: u32 = 0;
                    for (0..core.BoardSize) |r| {
                        for (0..core.BoardSize) |c| {
                            if (after.board[r][c] != 0) continue;
                            var child = after;
                            child.board[r][c] = 2;
                            var cache2: nn.Cache = .{};
                            sum2 += nn.valueAt(vfn, child.board, &cache2);
                            child.board[r][c] = 4;
                            var cache4: nn.Cache = .{};
                            sum4 += nn.valueAt(vfn, child.board, &cache4);
                            cells += 1;
                        }
                    }
                    if (cells == 0) continue;
                    v2[i] = sum2 / @as(f64, @floatFromInt(cells));
                    v4[i] = sum4 / @as(f64, @floatFromInt(cells));
                }
                var best2: f64 = -std.math.inf(f64);
                var best4: f64 = -std.math.inf(f64);
                var gap: f64 = 0;
                var dir2: usize = 4;
                var dir4: usize = 4;
                for (0..4) |i| {
                    if (std.math.isNan(v2[i])) continue;
                    if (v2[i] > best2) {
                        best2 = v2[i];
                        dir2 = i;
                    }
                    if (v4[i] > best4) {
                        best4 = v4[i];
                        dir4 = i;
                    }
                    gap = @max(gap, v2[i] - v4[i]);
                }
                var empties: u32 = 0;
                for (0..core.BoardSize) |r| {
                    for (0..core.BoardSize) |c| if (state.board[r][c] == 0) {
                        empties += 1;
                    };
                }
                std.debug.print("{d},{d},{d},{d:.6},{d}\n", .{ g, move, empties, gap, @intFromBool(dir2 != dir4) });
            }
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
    }
}

/// #384: does any cheap search signal tell a decided position from an undecided one? The label is
/// "the 2-ply choice is the 3-ply choice" on the same board; the candidates are the top-two gap, the
/// spread of the four root values, the empties count and how many directions merge at all.
fn decide(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 2;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 9000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 10;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,empties,best2,best3,same,gap2,sd2,merges\n", .{});
    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            if (move % every == 0) {
                const deep3 = nn.bestMoveValue(vfn, state, nn.Mode.deep3) orelse chosen;
                var vals = [_]f64{ std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64) };
                var merges: u32 = 0;
                for ([_]Direction{ .up, .left, .down, .right }, 0..) |d, i| {
                    var probe = state;
                    if (!probe.slideTrusted(d).changed) continue;
                    merges += 1;
                    var cache: nn.ValueCache = .{};
                    vals[i] = nn.scoreRootMoveValue(vfn, state, nn.Mode.deep, d, &cache) orelse std.math.nan(f64);
                }
                var best_v: f64 = -std.math.inf(f64);
                var second_v: f64 = -std.math.inf(f64);
                var sum: f64 = 0;
                var n: u32 = 0;
                for (vals) |v| {
                    if (std.math.isNan(v)) continue;
                    if (v > best_v) {
                        second_v = best_v;
                        best_v = v;
                    } else if (v > second_v) second_v = v;
                    sum += v;
                    n += 1;
                }
                const mean = if (n == 0) 0 else sum / @as(f64, @floatFromInt(n));
                var var_: f64 = 0;
                for (vals) |v| {
                    if (!std.math.isNan(v)) var_ += (v - mean) * (v - mean);
                }
                const sd = if (n < 2) 0 else @sqrt(var_ / @as(f64, @floatFromInt(n)));
                const gap = if (n < 2) 0 else best_v - second_v;
                std.debug.print("{d},{d},{d},{s},{s},{d},{d:.4},{d:.4},{d}\n", .{
                    g, move, emptiesOf(state.board), dirName(chosen), dirName(deep3), @intFromBool(chosen == deep3), gap, sd, merges,
                });
            }
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
    }
}

/// The undo experiment, run offline: play to `from_move`, then force each legal direction there and
/// let the policy finish. If every branch ends at the same score the loss was accumulated shuffling;
/// if one branch survives much longer, that move was the hinge (#152).
fn whatIf(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 9002;
    const path = if (args.len > 3) args[3] else "ai/solver/nn_weights.bin";
    const from_move: u32 = if (args.len > 4) try std.fmt.parseInt(u32, args[4], 10) else 5000;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };

    var prng = std.Random.DefaultPrng.init(seed);
    const state = playTo(&net, prng.random(), from_move);
    std.debug.print("# seed {d}: after {d} moves score {d} empties {d} max {d} corner {d}\n", .{
        seed, from_move, state.score, emptiesOf(state.board), maxTileOf(state.board), maxCorner(state.board),
    });
    printBoard(state.board);
    for ([_]Direction{ .up, .left, .down, .right }) |dir| {
        var branch = state;
        if (!branch.slideTrusted(dir).changed) {
            std.debug.print("# {s}: illegal\n", .{dirName(dir)});
            continue;
        }
        _ = branch.spawnRandomTile(prng.random());
        var moves: u32 = 1;
        while (true) : (moves += 1) {
            const chosen = nn.bestMoveValue(vfn, branch, nn.Mode.phase_h4) orelse break;
            _ = branch.slideTrusted(chosen);
            _ = branch.spawnRandomTile(prng.random());
        }
        std.debug.print("# {s}: final score {d} (+{d} from the branch point, {d} more moves)\n", .{
            dirName(dir), branch.score, branch.score - state.score, moves,
        });
    }
}

/// Structural features of an afterstate: the candidates a data-driven tail evaluation could use.
fn features(board: Board) struct { empties: u32, ladder: u32, equal: u32, corner: bool, mass: u32, big: u32, top4: u32 } {
    var empties: u32 = 0;
    var ladder: u32 = 0;
    var equal: u32 = 0;
    var mass: u32 = 0;
    var big: u32 = 0;
    var top4: u32 = 0;
    var levels: [16]u32 = @splat(0);
    var n: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const cell = board[r][c];
            if (cell == 0) {
                empties += 1;
                continue;
            }
            const lvl = @ctz(cell);
            mass += lvl;
            levels[n] = lvl;
            n += 1;
            if (cell >= 512) big += 1;
            var here: u32 = 0;
            if (c + 1 < core.BoardSize) here += pairRank(cell, board[r][c + 1], &equal);
            if (r + 1 < core.BoardSize) here += pairRank(cell, board[r + 1][c], &equal);
            ladder += here;
        }
    }
    std.mem.sort(u32, levels[0..n], {}, std.sort.desc(u32));
    for (0..@min(n, 4)) |i| top4 += levels[i];
    return .{
        .empties = empties,
        .ladder = ladder,
        .equal = equal,
        .corner = maxCorner(board) == maxTileOf(board),
        .mass = mass,
        .big = big,
        .top4 = top4,
    };
}

fn pairRank(cell: core.Tile, other: core.Tile, equal: *u32) u32 {
    if (other == 0) return 0;
    const lo = @min(cell, other);
    const hi = @max(cell, other);
    if (lo == hi) {
        equal.* += 1;
        return 1;
    }
    return if (hi == lo * 2) 1 else 0;
}

/// The hinge survey (#154): for each sampled position, force every legal direction, finish the game
/// with the policy, and print the branch score next to the structural features of its afterstate, so
/// a feature that identifies the winning branch can be found in the data instead of guessed.
fn hinge(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 2;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 9000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const from_move: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 5000;
    const count: u32 = if (args.len > 6) try std.fmt.parseInt(u32, args[6], 10) else 3;
    const step: u32 = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 500;
    // The tail spawn stream is a knob of its own: re-running the same positions with another base
    // tells skill (same direction wins again) from luck (the winner flips).
    const tail_base: u64 = if (args.len > 8) try std.fmt.parseInt(u64, args[8], 10) else 0;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("pos,dir,score,empties,ladder,equal,corner,mass,big,top4\n", .{});

    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        // one policy game to find where that seed turns tight; every sample re-plays from the start
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            var replay = std.Random.DefaultPrng.init(first_seed + g);
            const state = playTo(&net, replay.random(), from_move + i * step);
            const pos_id: u32 = g * count + i;
            for ([_]Direction{ .up, .left, .down, .right }) |dir| {
                var branch = state;
                if (!branch.slideTrusted(dir).changed) continue;
                _ = branch.spawnRandomTile(prng.random());
                const f = features(branch.board);
                // each branch replays the rest of the game on its own spawn stream, seeded the same
                // way, so the four branches of one position differ only by the forced move
                var tail = std.Random.DefaultPrng.init(0x9e3779b9 +% pos_id +% (tail_base *% 0x100000001b3));
                var moves: u32 = 1;
                while (true) : (moves += 1) {
                    const chosen = nn.bestMoveValue(vfn, branch, nn.Mode.phase_h4) orelse break;
                    _ = branch.slideTrusted(chosen);
                    _ = branch.spawnRandomTile(tail.random());
                }
                std.debug.print("{d},{s},{d},{d},{d},{d},{d},{d},{d},{d}\n", .{
                    pos_id,                 dirName(dir), branch.score, f.empties, f.ladder, f.equal,
                    @intFromBool(f.corner), f.mass,       f.big,        f.top4,
                });
            }
        }
    }
}

fn cornerMode(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 2;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 9000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 25;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,score,empties,max,src_corner,kind,cell,swapped,delta\n", .{});
    var cache: nn.Cache = .{};
    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            if (move % every == 0 and maxTileOf(state.board) >= 512) probeCorner(g, move, &state, vfn, &cache);
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
        std.debug.print("# game {d} over: score={d} moves={d}\n", .{ g, state.score, move });
    }
}

const CellKind = enum { c, e, i };

fn cellKind(cell: usize) CellKind {
    const r = cell / core.BoardSize;
    const c = cell % core.BoardSize;
    const edge_r = r == 0 or r == core.BoardSize - 1;
    const edge_c = c == 0 or c == core.BoardSize - 1;
    if (edge_r and edge_c) return .c;
    if (edge_r or edge_c) return .e;
    return .i;
}

/// #379: across boards the net looks like it prices the corner (+11k at 8192 with <=4 empties), but
/// boards that hold the corner differ in everything else. This pays the counterfactual instead: take
/// the unique largest tile and swap it with every other cell, so each destination is scored on the
/// same board with the same tile multiset. Only the largest tile's position changes.
fn probeCorner(g: u32, move: u32, state: *const GameState, vfn: nn.Value, cache: *nn.Cache) void {
    const board = state.board;
    const mx = maxTileOf(board);
    var src: usize = core.BoardCellCount;
    var count: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] == mx) {
                src = r * core.BoardSize + c;
                count += 1;
            }
        }
    }
    // a duplicated largest tile has no unique "the corner tile", so the swap would be ambiguous
    if (count != 1) return;
    const src_corner = cellKind(src) == .c;
    const v0 = nn.valueAt(vfn, board, cache);
    for (0..core.BoardCellCount) |dest| {
        if (dest == src) continue;
        var probe = board;
        const sr = src / core.BoardSize;
        const sc = src % core.BoardSize;
        const dr = dest / core.BoardSize;
        const dc = dest % core.BoardSize;
        probe[sr][sc] = board[dr][dc];
        probe[dr][dc] = board[sr][sc];
        const v = nn.valueAt(vfn, probe, cache);
        std.debug.print("{d},{d},{d},{d},{d},{d},{s},{d},{d},{d:.4}\n", .{
            g,                        move, state.score,   emptiesOf(board), mx, @intFromBool(src_corner),
            @tagName(cellKind(dest)), dest, board[dr][dc], v - v0,
        });
    }
}

/// The headroom gate for a learned tail rerank: from a sampled tight position, force each legal
/// direction and finish the game with the shipped policy on the SAME spawn tape, `streams` times.
/// Per direction the mean over streams is the expected score of that move, so the best direction is
/// known by measurement rather than by another net. Printing the policy's own pick next to it answers
/// the question a rerank would have to beat: how often is the policy already right, and how much does
/// it give up when it is wrong? If the pick is right most of the time on the positions where the
/// spread is wide, no rerank of these four numbers can buy anything (#158).
fn skillMode(gpa: std.mem.Allocator, init: std.process.Init, args: []const []const u8) !void {
    const games: u32 = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 2;
    const first_seed: u64 = if (args.len > 3) try std.fmt.parseInt(u64, args[3], 10) else 9000;
    const path = if (args.len > 4) args[4] else "ai/solver/nn_weights.bin";
    const every: u32 = if (args.len > 5) try std.fmt.parseInt(u32, args[5], 10) else 100;
    const streams: u32 = if (args.len > 6) try std.fmt.parseInt(u32, args[6], 10) else 8;
    const max_empties: u32 = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 4;
    const limit: u32 = if (args.len > 8) try std.fmt.parseInt(u32, args[8], 10) else 1_000_000;
    const min_max: core.Tile = if (args.len > 9) try std.fmt.parseInt(core.Tile, args[9], 10) else 1024;
    // A tail that runs from move 600 to game over is ~5,000 moves, i.e. 20x the cost of one that starts
    // at 8192. The question is the endgame, so the sampling floor is a parameter, not a default.
    const min_move: u32 = if (args.len > 10) try std.fmt.parseInt(u32, args[10], 10) else 0;
    // The reference the four moves are finished with. The policy's own pick stays `phase_h4`; the tail
    // can be cheaper, because the question is the ordering of the first moves, not the final number.
    const tail_mode = if (args.len > 11) try modeOf(args[11]) else nn.Mode.phase_h4;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("pos,dir,stream,score,legal\n", .{});
    var pos: u32 = 0;
    var g: u32 = 0;
    outer: while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, nn.Mode.phase_h4) orelse break;
            const empties = emptiesOf(state.board);
            const mx = maxTileOf(state.board);
            if (pos < limit and move >= min_move and move % every == 0 and empties >= 1 and empties <= max_empties and mx >= min_max) {
                var rc: nn.ValueCache = .{};
                const v = nn.scoreRootMoveValue(vfn, state, nn.Mode.phase_h4, chosen, &rc) orelse std.math.nan(f64);
                std.debug.print("#pick,{d},{d},{s},{d:.4},{d},{d},{d}\n", .{
                    pos, move, dirName(chosen), v, empties, mx, state.score,
                });
                // `streams = 0`: the same positions with the V of every legal direction and no
                // playouts. Seconds instead of an hour, and it joins the playout CSV on `pos`.
                if (streams == 0) {
                    var vc: nn.ValueCache = .{};
                    for ([_]Direction{ .up, .left, .down, .right }) |dir| {
                        const dv = nn.scoreRootMoveValue(vfn, state, nn.Mode.phase_h4, dir, &vc) orelse std.math.nan(f64);
                        std.debug.print("#v,{d},{s},{d:.4}\n", .{ pos, dirName(dir), dv });
                    }
                    pos += 1;
                    if (pos >= limit) break :outer;
                    // Play the pick anyway: skipping it would hold the board still and shift every
                    // later sample, so the positions would no longer join the playout CSV.
                    var vnext = state;
                    _ = vnext.slideTrusted(chosen);
                    _ = vnext.spawnRandomTile(rng);
                    state = vnext;
                    continue;
                }
                var s: u32 = 0;
                while (s < streams) : (s += 1) {
                    for ([_]Direction{ .up, .left, .down, .right }) |dir| {
                        var branch = state;
                        if (!branch.slideTrusted(dir).changed) {
                            std.debug.print("{d},{s},{d},0,0\n", .{ pos, dirName(dir), s });
                            continue;
                        }
                        // one tape per (position, stream), shared by all four directions: the
                        // branches then differ by the forced move, not by the tiles that fall
                        var tape = std.Random.DefaultPrng.init(0x51ed270b +% (@as(u64, pos) *% 0x9e3779b9) +% (@as(u64, s) *% 0x2545f491));
                        _ = branch.spawnRandomTile(tape.random());
                        var tail_moves: u32 = 1;
                        while (true) : (tail_moves += 1) {
                            const best = nn.bestMoveValue(vfn, branch, tail_mode) orelse break;
                            _ = branch.slideTrusted(best);
                            _ = branch.spawnRandomTile(tape.random());
                        }
                        std.debug.print("{d},{s},{d},{d},1,{d}\n", .{ pos, dirName(dir), s, branch.score, tail_moves });
                    }
                }
                pos += 1;
                if (pos >= limit) break :outer;
            }
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            state = next;
        }
        std.debug.print("# game {d} over score={d} moves={d} empties={d}\n", .{ g, state.score, move, emptiesOf(state.board) });
    }
    std.debug.print("# positions {d}\n", .{pos});
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const raw = try init.minimal.args.toSlice(gpa);
    var args = try gpa.alloc([]const u8, raw.len);
    for (raw, 0..) |a, i| args[i] = a;
    // Nothing read the thread knobs here before #379's probes, so six parallel diag runs each ran a
    // root pool: 24 threads, load 27, and a nondeterministic result across runs. Same knobs as `nn`.
    if (init.environ_map.get("GAME2048_ROOT_THREADS")) |threads| {
        nn.root_pool_enabled = !std.mem.eql(u8, threads, "1");
    }
    if (args.len > 1 and (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help"))) {
        std.debug.print("{s}", .{usage});
        return;
    }
    if (args.len > 1 and std.mem.eql(u8, args[1], "whatif")) return whatIf(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "hinge")) return hinge(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "decide")) return decide(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "spawn4")) return spawn4(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "ntu")) return ntuMode(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "roll")) return rollMode(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "corner")) return cornerMode(gpa, init, args);
    if (args.len > 1 and std.mem.eql(u8, args[1], "skill")) return skillMode(gpa, init, args);

    const games: u32 = if (args.len > 1) try std.fmt.parseInt(u32, args[1], 10) else 3;
    const first_seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 9000;
    const path = if (args.len > 3) args[3] else "ai/solver/nn_weights.bin";
    const mode = if (args.len > 4) try modeOf(args[4]) else nn.Mode.phase_h4;
    const drop_threshold: f64 = if (args.len > 5) try std.fmt.parseFloat(f64, args[5]) else 0;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,score,empties,max,corner,dir,v_after,delta_v,best_root,nbig,pairmax,mass,snake_breaks,lane_mass,usable_empties,line_span,holes,tail_gap,arm_len,arm_near_empty,far_empty,corridor,partner_n,partner_d\n", .{});

    var g: u32 = 0;
    while (g < games) : (g += 1) {
        var prng = std.Random.DefaultPrng.init(first_seed + g);
        const rng = prng.random();
        var state: GameState = .{};
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        var move: u32 = 0;
        var previous: f64 = 0;
        while (true) : (move += 1) {
            const chosen = nn.bestMoveValue(vfn, state, mode) orelse break;
            var next = state;
            _ = next.slideTrusted(chosen);
            _ = next.spawnRandomTile(rng);
            var cache: nn.Cache = .{};
            const v_after = nn.valueAt(vfn, next.board, &cache);
            var root_cache: nn.ValueCache = .{};
            const root = nn.scoreRootMoveValue(vfn, state, mode, chosen, &root_cache) orelse std.math.nan(f64);
            const arm_ = armStats(state.board);
            const corridor = corridorOf(state.board);
            const partner = partnerStats(state.board);
            std.debug.print("{d},{d},{d},{d},{d},{d},{s},{d:.4},{d:.4},{d:.4},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}\n", .{
                g,                      move,                     state.score,           emptiesOf(state.board),
                maxTileOf(state.board), maxCorner(state.board),   dirName(chosen),       v_after,
                v_after - previous,     root,                     bigCount(state.board), @intFromBool(maxHasPair(state.board)),
                massOf(state.board),    snakeBreaks(state.board), laneMass(state.board), usableEmpties(state.board),
                lineSpan(state.board),  holes(state.board),       tailGap(state.board),  arm_.len,
                arm_.near,              arm_.far,                 corridor,              partner[0],
                partner[1],
            });
            if (drop_threshold > 0 and v_after - previous < -drop_threshold) {
                std.debug.print("# drop game {d} move {d}: dv {d:.2} score {d} before:\n", .{ g, move, v_after - previous, state.score });
                printBoard(state.board);
            }
            previous = v_after;
            state = next;
        }
        std.debug.print("# game {d} over: score={d} moves={d}\n", .{ g, state.score, move });
    }
}
