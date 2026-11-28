const std = @import("std");
const core = @import("core");
const nn = @import("nn");

const Board = core.Board;
const Direction = core.Direction;
const GameState = core.GameState;

const usage =
    \\usage: diag_play <games> <seed> [weights_path] [mode] [drop_threshold]
    \\       diag_play whatif <seed> [weights_path] [from_move]
    \\
    \\Modes:
    \\  play    (default) one CSV row per move of a full game with the shipped policy:
    \\          game,move,score,empties,max,corner,dir,v_after,delta_v,best_root,nbig,pairmax,mass
    \\          `v_after` is the net's one-ply value of the state after the chosen move and its spawn,
    \\          `delta_v` its change since the previous move, `corner` the largest tile in a corner.
    \\          `drop_threshold` > 0 also prints the 4x4 board before every move whose `delta_v` is
    \\          below -threshold (#152).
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const raw = try init.minimal.args.toSlice(gpa);
    var args = try gpa.alloc([]const u8, raw.len);
    for (raw, 0..) |a, i| args[i] = a;
    if (args.len > 1 and (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help"))) {
        std.debug.print("{s}", .{usage});
        return;
    }
    if (args.len > 1 and std.mem.eql(u8, args[1], "whatif")) return whatIf(gpa, init, args);

    const games: u32 = if (args.len > 1) try std.fmt.parseInt(u32, args[1], 10) else 3;
    const first_seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 9000;
    const path = if (args.len > 3) args[3] else "ai/solver/nn_weights.bin";
    const mode = if (args.len > 4) try modeOf(args[4]) else nn.Mode.phase_h4;
    const drop_threshold: f64 = if (args.len > 5) try std.fmt.parseFloat(f64, args[5]) else 0;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 20));
    const net = try nn.parse(bytes);
    const vfn: nn.Value = .{ .single = &net };
    std.debug.print("game,move,score,empties,max,corner,dir,v_after,delta_v,best_root,nbig,pairmax,mass\n", .{});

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
            std.debug.print("{d},{d},{d},{d},{d},{d},{s},{d:.4},{d:.4},{d:.4},{d},{d},{d}\n", .{
                g,                      move,                   state.score,           emptiesOf(state.board),
                maxTileOf(state.board), maxCorner(state.board), dirName(chosen),       v_after,
                v_after - previous,     root,                   bigCount(state.board), @intFromBool(maxHasPair(state.board)),
                massOf(state.board),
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
