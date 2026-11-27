//! A convolutional value net whose board representation is *learned*, instead of the fixed 256-dim
//! one-hot that `nn.zig` uses (`#131`).
//!
//! Shape of the net, bottom up:
//!   level (0..15)      -> `e[level][emb_dim]`         learned tile embedding, shared by every cell
//!   4x4 x emb_dim      -> 3x3 conv, stride 2, pad 1   `ch` channels, 2x2 spatial positions
//!   2x2 x ch  (= 64)   -> dense `h1_size`             the same 128/32 heads the MLP has
//!   h1                 -> h2 -> value                 TD(0) target in `reward_scale` units
//!
//! Why it exists: `docs/solver-history.md` closes every other axis (games, lr, schedule, capacity,
//! distillation, feature inputs, search rows) and leaves only "the board representation" open. This
//! module is that experiment, kept out of `nn.zig` so the shipped MLP, the f32/quantized leaves and
//! the wasm build are untouched.

const std = @import("std");
const core = @import("core");

const Board = core.Board;
const Direction = core.Direction;
const GameState = core.GameState;

/// Log2 tile level, 0 = empty; tiles >= 2^15 share the top level (as in `nn.zig`).
pub const levels = 16;
/// Learned embedding width per cell.
pub const emb_dim = 8;
/// Spatial pooling. `false` keeps every cell's conv output (4x4 x `ch`), which is the shape the
/// value function needs: 2048 is dominated by where the big tile sits, and a stride-2 conv folds
/// four cells into one vector at each of 4 positions. `true` is the cheaper quarter-resolution net
/// (#131 measured it: 50k games, 2-ply 37,572.5 against the one-hot MLP's 96,820.4 on the same seeds).
pub const pooled = false;
/// Conv channels: fewer when every position is kept, so the dense layer stays affordable.
pub const ch = if (pooled) 16 else 8;
/// Conv output grid: `(4 + 2*pad - kernel) / stride + 1`.
pub const grid = if (pooled) 2 else 4;
/// Flattened conv output.
pub const flat = grid * grid * ch;
/// The one-hot indicators the MLP sees: one input per (cell, level).
pub const onehot = core.BoardCellCount * levels;
/// Hybrid: give the dense layer the MLP's one-hot inputs *in addition* to the conv output, so the
/// net keeps the MLP's exact first-layer capacity and the conv features ride on top instead of
/// replacing it. Strictly more information than the MLP, at the cost of a bigger first layer.
pub const hybrid = false;
/// Dense layer input width.
pub const dense_in = flat + (if (hybrid) onehot else 0);
pub const kernel = 3;
pub const stride = if (pooled) 2 else 1;
pub const h1_size = 128;
pub const h2_size = 32;
pub const reward_scale: f64 = 1000;

/// Weights file magic: "CONV" + a version byte, so a stale file is refused instead of misread.
pub const magic = [_]u8{ 'C', 'O', 'N', 'V' } ++ [_]u8{1};

pub const Net = extern struct {
    /// Tile embedding, shared across the 16 cells.
    e: [levels][emb_dim]f64,
    /// 3x3 conv kernels, `emb_dim` input channels to `ch` output channels.
    cw: [ch][emb_dim][kernel * kernel]f64,
    /// Per-output-position bias, so the conv can learn that a corner is not an interior cell.
    cb: [grid][grid][ch]f64,
    /// Dense heads: conv output -> h1 -> h2 -> value.
    w1: [dense_in][h1_size]f64,
    b1: [h1_size]f64,
    w2: [h2_size][h1_size]f64,
    b2: [h2_size]f64,
    w3: [h2_size]f64,
    b3: f64,

    pub fn init(rng: std.Random) Net {
        var net = std.mem.zeroes(Net);
        for (&net.e) |*row| for (row) |*v| {
            v.* = uniform(rng, 0.5);
        };
        for (&net.cw) |*c| for (&c.*) |*k| for (k) |*v| {
            v.* = uniform(rng, 1.0 / @sqrt(@as(f64, emb_dim * kernel * kernel)));
        };
        for (&net.w1) |*row| for (row) |*w| {
            w.* = uniform(rng, 1.0 / @sqrt(@as(f64, dense_in)));
        };
        for (&net.w2) |*row| for (row) |*w| {
            w.* = uniform(rng, 1.0 / @sqrt(@as(f64, h1_size)));
        };
        for (&net.w3) |*w| w.* = uniform(rng, 1.0 / @sqrt(@as(f64, h2_size)));
        return net;
    }
};

fn uniform(rng: std.Random, scale: f64) f64 {
    return (rng.float(f64) * 2 - 1) * scale;
}

pub fn levelOf(value: core.Tile) usize {
    if (value == 0) return 0;
    return @min(levels - 1, std.math.log2_int(core.Tile, value));
}

/// The input coordinate a conv output position reads for one kernel tap, or null outside the board.
fn tapPos(base: usize, k: usize) ?usize {
    const v = @as(isize, @intCast(base * stride)) + @as(isize, @intCast(k)) - 1;
    if (v < 0 or v >= core.BoardSize) return null;
    return @intCast(v);
}

/// Activations kept from one forward pass; `train` reads them.
pub const Cache = struct {
    /// Level of each cell, row-major (`cell = r * 4 + c`).
    level: [core.BoardCellCount]usize = undefined,
    pre: [grid][grid][ch]f64 = undefined,
    con: [grid][grid][ch]f64 = undefined,
    f: [flat]f64 = undefined,
    z1: [h1_size]f64 = undefined,
    a1: [h1_size]f64 = undefined,
    z2: [h2_size]f64 = undefined,
    a2: [h2_size]f64 = undefined,
    out: f64 = 0,
};

pub fn forward(net: *const Net, board: Board, cache: *Cache) f64 {
    for (0..core.BoardCellCount) |cell| {
        cache.level[cell] = levelOf(board[cell / core.BoardSize][cell % core.BoardSize]);
    }
    for (0..grid) |oy| {
        for (0..grid) |ox| {
            for (0..ch) |c| {
                var acc = net.cb[oy][ox][c];
                for (0..kernel) |ky| {
                    const iy = tapPos(oy, ky) orelse continue;
                    for (0..kernel) |kx| {
                        const ix = tapPos(ox, kx) orelse continue;
                        const cell = iy * core.BoardSize + ix;
                        const emb = net.e[cache.level[cell]];
                        for (0..emb_dim) |k| acc += net.cw[c][k][ky * kernel + kx] * emb[k];
                    }
                }
                cache.pre[oy][ox][c] = acc;
                const a = act(acc);
                cache.con[oy][ox][c] = a;
                cache.f[(oy * grid + ox) * ch + c] = a;
            }
        }
    }
    for (0..h1_size) |i| {
        var acc = net.b1[i];
        for (cache.f, 0..) |fv, k| acc += net.w1[k][i] * fv;
        if (comptime hybrid) {
            for (0..core.BoardCellCount) |cell| {
                acc += net.w1[flat + cell * levels + cache.level[cell]][i];
            }
        }
        cache.z1[i] = acc;
        cache.a1[i] = act(acc);
    }
    for (0..h2_size) |j| {
        var acc = net.b2[j];
        for (cache.a1, 0..) |av, i| acc += net.w2[j][i] * av;
        cache.z2[j] = acc;
        cache.a2[j] = act(acc);
    }
    var out = net.b3;
    for (cache.a2, 0..) |av, j| out += net.w3[j] * av;
    cache.out = out;
    return out;
}

fn act(z: f64) f64 {
    return @max(z, 0);
}

fn actGrad(z: f64, g: f64) f64 {
    return if (z > 0) g else 0;
}

/// `d(0.5 * (out - target)^2)/dw` for the activations in `cache`.
pub fn gradOf(net: *const Net, cache: *const Cache, target: f64) Net {
    var g = std.mem.zeroes(Net);
    const d = cache.out - target;
    var dz2: [h2_size]f64 = undefined;
    var da1: [h1_size]f64 = @splat(0);
    for (0..h2_size) |j| {
        dz2[j] = actGrad(cache.z2[j], d * net.w3[j]);
        for (0..h1_size) |i| da1[i] += net.w2[j][i] * dz2[j];
    }
    g.b3 = d;
    for (0..h2_size) |j| {
        g.w3[j] = d * cache.a2[j];
        g.b2[j] = dz2[j];
        for (0..h1_size) |i| g.w2[j][i] = dz2[j] * cache.a1[i];
    }

    var df: [flat]f64 = @splat(0);
    for (0..h1_size) |i| {
        const dz1 = actGrad(cache.z1[i], da1[i]);
        g.b1[i] = dz1;
        for (0..flat) |k| {
            df[k] += net.w1[k][i] * dz1;
            g.w1[k][i] = dz1 * cache.f[k];
        }
        // A one-hot input is 1 where its (cell, level) is active, so its gradient is just dz1.
        if (comptime hybrid) {
            for (0..core.BoardCellCount) |cell| {
                g.w1[flat + cell * levels + cache.level[cell]][i] += dz1;
            }
        }
    }

    // d(pre) per conv output, used by both the kernel and the embedding gradient.
    var dpre: [grid][grid][ch]f64 = undefined;
    for (0..grid) |oy| for (0..grid) |ox| for (0..ch) |c| {
        dpre[oy][ox][c] = actGrad(cache.pre[oy][ox][c], df[(oy * grid + ox) * ch + c]);
    };

    for (0..grid) |oy| {
        for (0..grid) |ox| {
            for (0..ch) |c| {
                const dp = dpre[oy][ox][c];
                g.cb[oy][ox][c] = dp;
                if (dp == 0) continue;
                for (0..kernel) |ky| {
                    const iy = tapPos(oy, ky) orelse continue;
                    for (0..kernel) |kx| {
                        const ix = tapPos(ox, kx) orelse continue;
                        const cell = iy * core.BoardSize + ix;
                        const lv = cache.level[cell];
                        const w = ky * kernel + kx;
                        for (0..emb_dim) |k| g.cw[c][k][w] += dp * net.e[lv][k];
                    }
                }
            }
        }
    }

    // Every (position, channel, tap) that read a cell contributes to that cell's embedding row.
    for (0..grid) |oy| {
        for (0..grid) |ox| {
            for (0..kernel) |ky| {
                const iy = tapPos(oy, ky) orelse continue;
                for (0..kernel) |kx| {
                    const ix = tapPos(ox, kx) orelse continue;
                    const cell = iy * core.BoardSize + ix;
                    const lv = cache.level[cell];
                    const w = ky * kernel + kx;
                    for (0..ch) |c| {
                        const dp = dpre[oy][ox][c];
                        if (dp == 0) continue;
                        for (0..emb_dim) |k| g.e[lv][k] += dp * net.cw[c][k][w];
                    }
                }
            }
        }
    }
    return g;
}

/// The weights as one flat slice, so the SGD step and the gradient check walk the same layout.
fn flatSlice(net: *Net) []f64 {
    return std.mem.bytesAsSlice(f64, std.mem.asBytes(net));
}

fn flatConst(net: *const Net) []const f64 {
    return std.mem.bytesAsSlice(f64, std.mem.asBytes(net));
}

/// Plain SGD on the afterstate in `cache`: `w -= lr * dL/dw`.
pub fn train(net: *Net, cache: *const Cache, target: f64, lr: f64) void {
    const g = gradOf(net, cache, target);
    for (flatSlice(net), flatConst(&g)) |*w, x| w.* -= lr * x;
}

/// A greedy 1-ply move: the direction with the largest `reward + V(afterstate)`.
pub const Pick = struct { dir: Direction, after: Board, reward: f64, value: f64 };

pub fn pickMove(net: *const Net, state: GameState) ?Pick {
    var best: ?Pick = null;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var next = state;
        const moved = next.slideTrusted(d);
        if (!moved.changed) continue;
        var cache: Cache = .{};
        const reward = @as(f64, @floatFromInt(moved.score_delta)) / reward_scale;
        const pick: Pick = .{ .dir = d, .after = next.board, .reward = reward, .value = forward(net, next.board, &cache) };
        if (best == null or pick.reward + pick.value > best.?.reward + best.?.value) best = pick;
    }
    return best;
}

pub const GameResult = struct { score: u32, moves: u32 };

/// One TD(0) self-play game: greedy 1-ply play over afterstate values, one update per move with the
/// target `reward + V(next afterstate)` (gamma = 1, terminal target = reward), as `nn.trainGamePerMove`.
pub fn playTrain(net: *Net, rng: std.Random, lr: f64) GameResult {
    var state = GameState.gameStart(rng);
    var pending: ?Pick = null;
    var cache: Cache = .{};
    var moves: u32 = 0;
    while (true) {
        const pick = pickMove(net, state) orelse break;
        if (pending) |p| {
            _ = forward(net, p.after, &cache);
            train(net, &cache, p.reward + pick.value, lr);
        }
        pending = pick;
        moves += 1;
        _ = state.move(pick.dir, rng);
    }
    if (pending) |p| {
        _ = forward(net, p.after, &cache);
        train(net, &cache, p.reward, lr);
    }
    return .{ .score = state.score, .moves = moves };
}

/// Best `reward + V(afterstate)` over the legal moves of `state` (0 at game over).
fn bestAfterValue(net: *const Net, state: GameState) f64 {
    const pick = pickMove(net, state) orelse return 0;
    return pick.reward + pick.value;
}

/// Greedy 2-ply move: each root move is scored by the spawn expectation of the best reply, the same
/// shape as `nn.zig`'s `chanceMove` with one move of lookahead under the spawn.
pub fn pickMove2(net: *const Net, state: GameState) ?Direction {
    var best: ?Direction = null;
    var best_value: f64 = -std.math.inf(f64);
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var moved = state;
        const result = moved.slideTrusted(d);
        if (!result.changed) continue;
        var total: f64 = 0;
        var empties: f64 = 0;
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (moved.board[r][c] != 0) continue;
                empties += 1;
                for ([_]struct { value: core.Tile, p: f64 }{ .{ .value = 2, .p = 0.9 }, .{ .value = 4, .p = 0.1 } }) |spawn| {
                    var child = moved;
                    child.board[r][c] = spawn.value;
                    total += spawn.p * bestAfterValue(net, child);
                }
            }
        }
        const chance = if (empties == 0) bestAfterValue(net, moved) else total / empties;
        const value = @as(f64, @floatFromInt(result.score_delta)) / reward_scale + chance;
        if (best == null or value > best_value) {
            best = d;
            best_value = value;
        }
    }
    return best;
}

/// Greedy evaluation game, no updates. `ply` 1 = afterstate greedy, 2 = `pickMove2`.
pub fn playEval(net: *const Net, rng: std.Random, ply: u8) GameResult {
    var state = GameState.gameStart(rng);
    var moves: u32 = 0;
    while (true) {
        if (ply >= 2) {
            const dir = pickMove2(net, state) orelse break;
            _ = state.move(dir, rng);
        } else {
            const pick = pickMove(net, state) orelse break;
            _ = state.move(pick.dir, rng);
        }
        moves += 1;
    }
    return .{ .score = state.score, .moves = moves };
}

pub fn save(net: *const Net, io: std.Io, path: []const u8) !void {
    const bytes = std.mem.asBytes(net);
    var buf: [magic.len + @sizeOf(Net)]u8 = undefined;
    @memcpy(buf[0..magic.len], &magic);
    @memcpy(buf[magic.len..], bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &buf });
}

pub fn load(io: std.Io, gpa: std.mem.Allocator, path: []const u8) !Net {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(file_len + 1));
    defer gpa.free(bytes);
    return parse(bytes);
}

pub const file_len = magic.len + @sizeOf(Net);

pub fn parse(bytes: []const u8) !Net {
    if (bytes.len != file_len) return error.WrongWeightFileSize;
    if (!std.mem.eql(u8, bytes[0..magic.len], &magic)) return error.BadWeightMagic;
    var net: Net = undefined;
    @memcpy(std.mem.asBytes(&net), bytes[magic.len..]);
    return net;
}

fn lossOf(net: *const Net, board: Board, target: f64) f64 {
    var cache: Cache = .{};
    const v = forward(net, board, &cache);
    const d = v - target;
    return 0.5 * d * d;
}

test "the conv forward is finite and passes the value range sanity check (#131)" {
    var prng = std.Random.DefaultPrng.init(3);
    var net = Net.init(prng.random());
    var board = std.mem.zeroes(Board);
    board[0][0] = 2;
    board[0][1] = 4;
    board[1][0] = 2;
    board[3][3] = 1024;
    var cache: Cache = .{};
    const v = forward(&net, board, &cache);
    try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(@abs(v) < 10);
}

test "the conv gradients match a numerical difference (#131)" {
    var prng = std.Random.DefaultPrng.init(11);
    var net = Net.init(prng.random());
    // Every cell filled, so every conv tap reads a non-zero embedding row.
    var board = std.mem.zeroes(Board);
    const tiles = [_]core.Tile{ 2, 4, 8, 16, 32, 64, 2, 4, 128, 2, 4, 8, 256, 2, 4, 8 };
    for (0..core.BoardCellCount) |cell| board[cell / core.BoardSize][cell % core.BoardSize] = tiles[cell];
    const target: f64 = 0.37;
    const eps = 1e-6;

    var cache: Cache = .{};
    _ = forward(&net, board, &cache);
    const grad = gradOf(&net, &cache, target);

    // One weight from every block, plus a slice of the dense row: enough to catch a transposed or
    // mis-scaled term without making the Debug-mode test a 20-second job.
    const cases = [_]struct { name: []const u8, analytic: f64, w: *f64 }{
        .{ .name = "e", .analytic = grad.e[3][2], .w = &net.e[3][2] },
        .{ .name = "e-empty", .analytic = grad.e[0][0], .w = &net.e[0][0] },
        .{ .name = "cw", .analytic = grad.cw[1][2][4], .w = &net.cw[1][2][4] },
        .{ .name = "cw-corner", .analytic = grad.cw[0][0][0], .w = &net.cw[0][0][0] },
        .{ .name = "cb", .analytic = grad.cb[1][0][5], .w = &net.cb[1][0][5] },
        .{ .name = "w1", .analytic = grad.w1[7][9], .w = &net.w1[7][9] },
        .{ .name = "w1-last", .analytic = grad.w1[flat - 1][h1_size - 1], .w = &net.w1[flat - 1][h1_size - 1] },
        .{ .name = "b1", .analytic = grad.b1[3], .w = &net.b1[3] },
        .{ .name = "w2", .analytic = grad.w2[5][6], .w = &net.w2[5][6] },
        .{ .name = "b2", .analytic = grad.b2[1], .w = &net.b2[1] },
        .{ .name = "w3", .analytic = grad.w3[2], .w = &net.w3[2] },
        .{ .name = "b3", .analytic = grad.b3, .w = &net.b3 },
    };
    for (cases) |case| {
        const old = case.w.*;
        case.w.* = old + eps;
        const up = lossOf(&net, board, target);
        case.w.* = old - eps;
        const down = lossOf(&net, board, target);
        case.w.* = old;
        const numeric = (up - down) / (2 * eps);
        try std.testing.expectApproxEqAbs(numeric, case.analytic, 1e-6);
    }
}

test "the hybrid one-hot rows are trained, not frozen (#131)" {
    // Only meaningful with `hybrid` on: the rows for (cell, level) must receive the same gradient a
    // plain MLP first layer would, otherwise the hybrid is a conv net with dead extra inputs.
    if (!hybrid) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x1313);
    var net = Net.init(prng.random());
    var board = std.mem.zeroes(Board);
    board[0][0] = 2;
    board[1][2] = 64;
    board[3][3] = 512;
    const target: f64 = 0.31;
    const eps = 1e-6;
    var cache: Cache = .{};
    _ = forward(&net, board, &cache);
    const grad = gradOf(&net, &cache, target);
    const cell = 5;
    const idx = flat + cell * levels + cache.level[cell];
    const i = 17;
    const old = net.w1[idx][i];
    net.w1[idx][i] = old + eps;
    const up = lossOf(&net, board, target);
    net.w1[idx][i] = old - eps;
    const down = lossOf(&net, board, target);
    net.w1[idx][i] = old;
    try std.testing.expectApproxEqAbs((up - down) / (2 * eps), grad.w1[idx][i], 1e-6);
}

test "one conv SGD step lowers the loss on a fixed board (#131)" {
    var prng = std.Random.DefaultPrng.init(5);
    var net = Net.init(prng.random());
    var board = std.mem.zeroes(Board);
    board[0][0] = 2;
    board[1][1] = 4;
    const target: f64 = 0.5;
    const before = lossOf(&net, board, target);
    var cache: Cache = .{};
    _ = forward(&net, board, &cache);
    train(&net, &cache, target, 0.01);
    try std.testing.expect(lossOf(&net, board, target) < before);
}
