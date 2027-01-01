const std = @import("std");
const core = @import("core");
const game_limit = @import("game_limit");
const parallel = @import("parallel");
const eval_stats = @import("stats");
const blob = @import("blob");
/// Hidden layer widths. Compile-time because the net is an `extern struct` whose layout is the weights
/// file; `zig build nn -Dh1=… -Dh2=…` sweeps capacity without editing copies of the net.
const width = @import("nn_width");

const Board = core.Board;
const Direction = core.Direction;
const GameState = core.GameState;

/// Cell encoding: log2 tile level (0 = empty), one-hot per cell. Tiles >= 2^15 share the top level.
pub const levels = 16;
pub const input_count = core.BoardCellCount * levels;
pub const h1_size: u32 = width.h1;
pub const h2_size: u32 = width.h2;
/// Gate tier: false under `zig build test -Dslow-tests=false` (pre-push). A slow full-game /
/// training / deep-search regression test starts with `if (!slow_tests) return error.SkipZigTest;`
/// so it runs only in CI (`gate.sh all`). Re-exported by `solver` for the targets that import it.
pub const slow_tests = width.slow_tests;
pub const simd_enabled = width.simd;
/// Hand-engineered global board features: 0 (the default build) keeps the 256 one-hot inputs and the current
/// weights file; `zig build nn -Dfeat=6` adds the first `feature_count` of `feature_all` as extra input rows
/// (`Net.wf`), so the net need not learn empty-count/monotonicity from scratch.
pub const feature_count: u32 = width.feat;
/// Line head (`-Dline-head`, default off): a shared four-cell row/column pattern table added to the
/// value output. 4 rows + 4 columns, one table of 16^4 entries indexed by the four cell levels, with
/// each line canonicalised under reversal (min of the code and its reverse), so the factor is
/// dihedral-symmetric by construction and shared across every position on the board. The default
/// build has a zero-length table and every lookup below is compiled out.
pub const line_head: bool = width.line_head;
pub const line_len: usize = if (line_head) 1 << 16 else 0;
const LineWeights = if (line_head) [line_len]f64 else [0]f64;
const LineWeights32 = if (line_head) [line_len]f32 else [0]f32;
const LineCodes = if (line_head) [8]usize else [0]usize;
/// Set from `GAME2048_LINE_LR`: the line table's per-move step as a multiple of the MLP's lr.
pub var line_lr_scale: f64 = 1.0;
/// Corner-block head (`-Dcorner-head`, default off): one shared 16^4 table over the four corner 2x2
/// blocks, each read corner-cell first (a=corner, b=along row, c=along column, d=diagonal) and
/// canonicalised under the diagonal swap b<->c. The learned form of the "high tiles clustered in a
/// corner block" evaluation: unlike the line table it carries 2x2 interactions.
pub const corner_head: bool = width.corner_head;
/// Dense index space of the corner table: the corner level `a` and diagonal level `d` are each
/// 0..15 and `{b, c}` is one unordered pair of 16 levels (136 pairs), so 16 * 16 * 136 = 34,816
/// entries hold exactly the corner-anchored, diagonal-swap-canonical patterns the raw 16-bit code
/// addressed in 65,536 slots.
pub const corner_pair_count: usize = 136;
pub const corner_len: usize = if (corner_head) 16 * 16 * corner_pair_count else 0;
const CornerWeights = if (corner_head) [corner_len]f64 else [0]f64;
const CornerWeights32 = if (corner_head) [corner_len]f32 else [0]f32;
const CornerCodes = if (corner_head) [4]usize else [0]usize;
/// Set from `GAME2048_CORNER_LR`: the corner table's per-move step as a multiple of the MLP's lr.
pub var corner_lr_scale: f64 = 1.0;
/// Set from `GAME2048_FREEZE_MLP=1`: `trainCapped` applies only the pattern-table updates (corner,
/// line, block) and leaves the MLP weights fixed. The table then fits the Bellman residual of the
/// frozen MLP instead of the MLP absorbing it; the self-play policy still uses the updated value.
pub var freeze_mlp: bool = false;
/// 2x2 block head (`-Dblock-head`, default off): one shared 16^4 table over all nine 2x2 blocks of
/// the board, each block canonicalised under the full D4 symmetry of a square (min of its 8
/// transforms), added to the value output. Generalises the corner-2x2 head to every block position.
pub const block_head: bool = width.block_head;
pub const block_len: usize = if (block_head) 1 << 16 else 0;
const BlockWeights = if (block_head) [block_len]f64 else [0]f64;
const BlockWeights32 = if (block_head) [block_len]f32 else [0]f32;
const BlockCodes = if (block_head) [9]usize else [0]usize;
/// Set from `GAME2048_BLOCK_LR`: the block table's per-move step as a multiple of the MLP's lr.
pub var block_lr_scale: f64 = 1.0;
/// Level-relative input block (`-Drel-input`, default off): a second one-hot row per cell indexing
/// the cell's level relative to the board's maximum tile (`max_level - level`), with every empty
/// cell taking the last row. The absolute block stays: the two blocks are summed into the same first
/// layer, so a warm start from the shipped net leaves the new rows zero and learns a level-invariant
/// description of where the top tiles sit (including a corner block).
pub const rel_input: bool = width.rel_input;
const RelWeights = if (rel_input) [input_count][h1_size]f64 else [0]f64;
const RelWeights32 = if (rel_input) [input_count][h1_size]f32 else [0]f32;
const RelRows = if (rel_input) [core.BoardCellCount]usize else [0]usize;
/// Set from `GAME2048_REL_LR`: the relative block's per-move step as a multiple of the MLP's lr.
pub var rel_lr_scale: f64 = 1.0;
/// Every feature is normalised to 0..1 so one learning rate serves all of them, in this order:
/// empties, max level, monotonicity, smoothness, max tile in a corner, total level mass.
pub const feature_all = 6;
/// Score deltas are divided by this before they enter the value target, so values stay near unit scale.
pub const reward_scale: f64 = 1000;
/// Reward of one move: its score delta in `reward_scale` units, plus the potential step when shaping
/// is on (#148). `before` is the board the move is played from, `after` its result before the spawn.
fn rewardOf(score_delta: u32, before: Board, after: Board) f64 {
    var plain = @as(f64, @floatFromInt(score_delta)) / reward_scale;
    if (comptime step_bonus != 0) plain += step_bonus;
    if (comptime shaping == 0) return plain;
    return plain + shaping * (spawnedPotential(after) - potential(before));
}

/// The potential of the state this move leads to, which is the afterstate plus one spawned tile: a
/// spawn fills one empty cell, so the step must be measured one cell lower or every move carries an
/// uncompensated `1 / cells` drop that the value function has to absorb as a linear drift. That drift
/// is what made the 300k run diverge at 49,800 games at beta 0.1 (#149).
fn spawnedPotential(after: Board) f64 {
    const p = potential(after);
    return if (p > 0) p - 1 / @as(f64, core.BoardCellCount) else p;
}

/// Empty cells over the cell count, the shaping potential (#148). Only called when shaping is on.
fn potential(board: Board) f64 {
    var empties: f64 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell == 0) empties += 1;
        }
    }
    return empties / @as(f64, core.BoardCellCount);
}

/// `-Dnn-f32`: the shipped net is evaluated from f32 weights (#348). On by default since the f32
/// leaf measured 1.4x faster per move at the same score (the browser module always shipped f32);
/// `-Dnn-f32=false` restores the f64 reference path.
pub const f32_weights: bool = width.f32_weights;

/// Reward shaping (`-Dshaping`, default 0 = the shipped reward). Potential-based shaping with
/// gamma = 1 adds `Phi(after) - Phi(before)` to every move's reward, `Phi` = empty cells over the
/// number of cells. Because it telescopes through a search, it cannot reorder the moves a fixed value
/// function ranks; what it changes is the TD target the net is trained on, which is the one
/// reward-side axis this net has never been trained with (#148).
pub const shaping: f64 = width.shaping;
/// Flat bonus per move (`-Dstep`, default 0), in `reward_scale` units: `0.00625` is 6.25 points of
/// score per move survived. The uncompensated potential of #148 quietly added exactly this, and it
/// turned out to be the whole effect, so it is measured on its own here (#150).
pub const step_bonus: f64 = width.step;

/// Leaky-ReLU slope (`-Dleaky`, default 0 = the plain ReLU the shipped net uses). Only the activation
/// differs, so the weight layout and every file stay the same.
pub const leaky: f64 = width.leaky;

inline fn act(z: f64) f64 {
    // Plain ReLU (`leaky == 0`) is `max`: no branch to mispredict on a 128-wide layer whose
    // signs are essentially random. The value is the same for every finite z (z > 0 ? z : 0).
    if (comptime leaky == 0) return @max(z, 0);
    return if (z > 0) z else leaky * z;
}

/// `act` for the f32 nets: `act` takes f64, so calling it on f32 costs two conversions per element
/// and stops the ReLU from vectorizing. Same value, one sign test.
inline fn act32(z: f32) f32 {
    if (comptime leaky == 0) return @max(z, 0);
    return if (z > 0) z else @as(f32, @floatCast(leaky)) * z;
}

inline fn actGrad(z: f64, g: f64) f64 {
    return if (z > 0) g else leaky * g;
}

/// Plain f64 weights. `extern` keeps the layout fixed, so the file is the raw struct bytes.
pub const Net = extern struct {
    /// First layer, one row per (cell, level) pair. Only 16 rows are active for any board.
    w1: [input_count][h1_size]f64,
    b1: [h1_size]f64,
    w2: [h2_size][h1_size]f64,
    b2: [h2_size]f64,
    w3: [h2_size]f64,
    b3: f64,
    /// One row per global feature; zero width unless the build sets `-Dfeat`.
    wf: [feature_count][h1_size]f64,
    /// The level-relative input block; zero length unless the build sets `-Drel-input`.
    wrel: RelWeights,
    /// The row/column pattern table; zero length unless the build sets `-Dline-head`.
    line: LineWeights,
    /// The corner-2x2 pattern table; zero length unless the build sets `-Dcorner-head`.
    corner: CornerWeights,
    /// The all-blocks 2x2 pattern table; zero length unless the build sets `-Dblock-head`.
    block: BlockWeights,

    pub fn init(rng: std.Random) Net {
        var net = std.mem.zeroes(Net);
        for (&net.w1) |*row| for (row) |*w| {
            w.* = uniform(rng, 1.0 / 4.0);
        };
        for (&net.w2) |*row| for (row) |*w| {
            w.* = uniform(rng, 1.0 / 8.0);
        };
        for (&net.w3) |*w| w.* = uniform(rng, 1.0 / @sqrt(@as(f64, h2_size)));
        // `wf` stays zero: these rows contribute nothing to a fresh net, so a `-Dfeat` build reproduces
        // the plain one until training moves them, and they still get their gradient on the first step
        // because the update uses `cache.feat`, not the current weight.
        return net;
    }
};

test "widen duplicates units with halved outgoing weights (#498)" {
    // Source narrower than this build in both layers, so the expansion has work to do.
    const h1_src: u32 = h1_size - h1_size / 4;
    const h2_src: u32 = h2_size - h2_size / 4;
    var prng = std.Random.DefaultPrng.init(4_980);
    const rng = prng.random();
    const src = try std.testing.allocator.alloc(f64, narrowLen(h1_src, h2_src));
    defer std.testing.allocator.free(src);
    for (src) |*w| w.* = rng.float(f64) - 0.5;
    const net = try widen(src, h1_src, h2_src);
    const extra1 = h1_size - h1_src;
    const extra2 = h2_size - h2_src;
    // Layer-1 duplicates carry the source's incoming weight and half of its outgoing one.
    var at: usize = 0;
    for (0..input_count) |a| {
        try std.testing.expectEqual(src[at], net.w1[a][0]);
        for (0..extra1) |k| try std.testing.expectEqual(net.w1[a][k], net.w1[a][h1_src + k]);
        at += h1_src;
    }
    at += h1_src; // b1
    for (0..h2_src) |b| {
        for (0..extra1) |k| try std.testing.expectEqual(net.w2[b][k] * 2, src[at + k]);
        for (0..extra1) |k| try std.testing.expectEqual(net.w2[b][k], net.w2[b][h1_src + k]);
        at += h1_src;
    }
    // Layer-2 duplicates copy their row and halve their share of the output weight.
    for (0..extra2) |k| {
        try std.testing.expectEqual(net.w2[k], net.w2[h2_src + k]);
        try std.testing.expectEqual(net.w3[k], net.w3[h2_src + k]);
    }
    // A source wider than the build is refused rather than silently truncated.
    try std.testing.expectError(error.WidenTooWide, widen(src, h1_size + 1, h2_src));
    try std.testing.expectError(error.WrongWeightFileSize, widen(src, h1_src, h2_src - 1));
}

fn uniform(rng: std.Random, scale: f64) f64 {
    return (rng.float(f64) * 2 - 1) * scale;
}

/// Optimistic initialization: multiply every weight by `k`, so the initial value surface has more spread and
/// the self-play policy explores more early on. Only the spread can matter: a constant shift of `b3` adds the
/// same amount to every afterstate, so the argmax over moves is unchanged.
pub fn scaleInit(net: *Net, k: f64) void {
    for (&net.w1) |*row| {
        for (row) |*w| w.* *= k;
    }
    for (&net.w2) |*row| {
        for (row) |*w| w.* *= k;
    }
    for (&net.w3) |*w| w.* *= k;
}

/// Activations kept from one forward pass; needed by `train`.
pub const Cache = struct {
    rows: [core.BoardCellCount]usize = undefined,
    z1: [h1_size]f64 = undefined,
    a1: [h1_size]f64 = undefined,
    z2: [h2_size]f64 = undefined,
    a2: [h2_size]f64 = undefined,
    out: f64 = 0,
    /// The global features of the same board (empty array unless the build sets `-Dfeat`).
    feat: [feature_count]f64 = undefined,
    /// The eight canonical line codes of the same board (empty unless `-Dline-head`); `trainCapped`
    /// reads them so one step updates every line the afterstate actually shows.
    line_codes: LineCodes = undefined,
    /// The four canonical corner-block codes of the same board (empty unless `-Dcorner-head`).
    corner_codes: CornerCodes = undefined,
    /// The nine canonical 2x2 block codes of the same board (empty unless `-Dblock-head`).
    block_codes: BlockCodes = undefined,
    /// The active relative-level rows of the same board (empty unless `-Drel-input`).
    rel_rows: RelRows = undefined,
};

pub fn levelOf(value: core.Tile) usize {
    if (value == 0) return 0;
    return @min(levels - 1, std.math.log2_int(core.Tile, value));
}

/// Four cell levels (0..15) packed into one 16-bit code, canonical under reversal.
inline fn lineCode(a: usize, b: usize, c: usize, d: usize) usize {
    const fwd = a | (b << 4) | (c << 8) | (d << 12);
    const rev = d | (c << 4) | (b << 8) | (a << 12);
    return @min(fwd, rev);
}

/// The board's eight lines: four rows then four columns, each canonical under reversal.
inline fn lineCodes(board: Board) [8]usize {
    var codes: [8]usize = undefined;
    for (0..core.BoardSize) |i| {
        codes[i] = lineCode(
            levelOf(board[i][0]),
            levelOf(board[i][1]),
            levelOf(board[i][2]),
            levelOf(board[i][3]),
        );
        codes[4 + i] = lineCode(
            levelOf(board[0][i]),
            levelOf(board[1][i]),
            levelOf(board[2][i]),
            levelOf(board[3][i]),
        );
    }
    return codes;
}

inline fn lineSumF64(net: *const Net, board: Board) f64 {
    var sum: f64 = 0;
    for (lineCodes(board)) |code| sum += net.line[code];
    return sum;
}

inline fn lineSumF32(net: *const Net32, board: Board) f32 {
    var sum: f32 = 0;
    for (lineCodes(board)) |code| sum += net.line[code];
    return sum;
}

/// Dense index of an unordered pair of levels in 0..15.
inline fn cornerPairIndex(b: usize, c: usize) usize {
    const lo = @min(b, c);
    const hi = @max(b, c);
    return lo * (33 - lo) / 2 + (hi - lo);
}

/// A corner 2x2 block with the board corner first: a=corner, b=along the row, c=along the column,
/// d=the diagonal cell. Canonical under the diagonal swap b<->c (the board's transpose), which is
/// the unordered pair `{b, c}` of the dense index.
inline fn cornerCode(a: usize, b: usize, c: usize, d: usize) usize {
    return (a * 16 + d) * corner_pair_count + cornerPairIndex(b, c);
}

inline fn cornerCodes(board: Board) [4]usize {
    const n = core.BoardSize - 1;
    return .{
        cornerCode(levelOf(board[0][0]), levelOf(board[0][1]), levelOf(board[1][0]), levelOf(board[1][1])),
        cornerCode(levelOf(board[0][n]), levelOf(board[0][n - 1]), levelOf(board[1][n]), levelOf(board[1][n - 1])),
        cornerCode(levelOf(board[n][0]), levelOf(board[n][1]), levelOf(board[n - 1][0]), levelOf(board[n - 1][1])),
        cornerCode(levelOf(board[n][n]), levelOf(board[n][n - 1]), levelOf(board[n - 1][n]), levelOf(board[n - 1][n - 1])),
    };
}

inline fn cornerSumF64(net: *const Net, board: Board) f64 {
    var sum: f64 = 0;
    for (cornerCodes(board)) |code| sum += net.corner[code];
    return sum;
}

inline fn cornerSumF32(net: *const Net32, board: Board) f32 {
    var sum: f32 = 0;
    for (cornerCodes(board)) |code| sum += net.corner[code];
    return sum;
}

/// Canonical 16-bit code of one 2x2 block (a,b,c,d nibbles, row-major) under the 8 symmetries of
/// the square: min over identity, three rotations and the four reflections.
inline fn blockCanon(code: usize) usize {
    const a = code & 15;
    const b = (code >> 4) & 15;
    const c = (code >> 8) & 15;
    const d = (code >> 12) & 15;
    const t0 = a | (b << 4) | (c << 8) | (d << 12);
    const t1 = c | (a << 4) | (d << 8) | (b << 12);
    const t2 = d | (c << 4) | (b << 8) | (a << 12);
    const t3 = b | (d << 4) | (a << 8) | (c << 12);
    const t4 = a | (c << 4) | (b << 8) | (d << 12);
    const t5 = d | (b << 4) | (c << 8) | (a << 12);
    const t6 = b | (a << 4) | (d << 8) | (c << 12);
    const t7 = c | (d << 4) | (a << 8) | (b << 12);
    return @min(@min(@min(t0, t1), @min(t2, t3)), @min(@min(t4, t5), @min(t6, t7)));
}

inline fn blockCodes(board: Board) [9]usize {
    var out: [9]usize = undefined;
    var n: usize = 0;
    for (0..core.BoardSize - 1) |r| {
        for (0..core.BoardSize - 1) |c| {
            const a = levelOf(board[r][c]);
            const b = levelOf(board[r][c + 1]);
            const cc = levelOf(board[r + 1][c]);
            const d = levelOf(board[r + 1][c + 1]);
            out[n] = blockCanon(a | (b << 4) | (cc << 8) | (d << 12));
            n += 1;
        }
    }
    return out;
}

inline fn blockSumF64(net: *const Net, board: Board) f64 {
    var sum: f64 = 0;
    for (blockCodes(board)) |code| sum += net.block[code];
    return sum;
}

inline fn blockSumF32(net: *const Net32, board: Board) f32 {
    var sum: f32 = 0;
    for (blockCodes(board)) |code| sum += net.block[code];
    return sum;
}

/// The board's maximum tile level (0 when empty).
inline fn maxLevelOf(board: Board) usize {
    var m: usize = 0;
    for (0..core.BoardCellCount) |cell| {
        m = @max(m, levelOf(board[cell / core.BoardSize][cell % core.BoardSize]));
    }
    return m;
}

/// The relative-level row of a cell: `max_level - level`, or the last row for an empty cell, so
/// every cell activates exactly one row of the relative block.
inline fn relRow(cell: usize, level: usize, max_level: usize) usize {
    const rel = if (level == 0) levels - 1 else max_level - level;
    return cell * levels + rel;
}

inline fn relRowsOf(board: Board) [core.BoardCellCount]usize {
    const mx = maxLevelOf(board);
    var rows: [core.BoardCellCount]usize = undefined;
    for (0..core.BoardCellCount) |cell| {
        rows[cell] = relRow(cell, levelOf(board[cell / core.BoardSize][cell % core.BoardSize]), mx);
    }
    return rows;
}

/// Root-mean-square and max of the line table (diagnostics for the training log).
pub fn lineTableStats(net: *const Net) struct { rms: f64, max: f64 } {
    if (comptime !line_head) return .{ .rms = 0, .max = 0 };
    var sum2: f64 = 0;
    var hi: f64 = 0;
    for (net.line) |w| {
        sum2 += w * w;
        hi = @max(hi, @abs(w));
    }
    return .{ .rms = @sqrt(sum2 / @as(f64, @floatFromInt(line_len))), .max = hi };
}

/// The global features of `board`, in `feature_all` order, each in 0..1.
pub fn featureValues(board: Board) [feature_all]f64 {
    var empties: f64 = 0;
    var max_level: f64 = 0;
    var mass: f64 = 0;
    var monotone_penalty: f64 = 0;
    var roughness: f64 = 0;
    for (0..core.BoardCellCount) |cell| {
        const level: f64 = @floatFromInt(levelOf(board[cell / core.BoardSize][cell % core.BoardSize]));
        if (level == 0) empties += 1;
        max_level = @max(max_level, level);
        mass += level;
    }
    // Rows and columns as 8 lines of 4 log2 levels (0 = empty, and empties count as 0 in both terms).
    for (0..core.BoardSize) |fixed| {
        for (0..2) |axis| {
            var inc: f64 = 0;
            var dec: f64 = 0;
            var prev: f64 = 0;
            for (0..core.BoardSize) |k| {
                const level: f64 = @floatFromInt(if (axis == 0)
                    levelOf(board[fixed][k])
                else
                    levelOf(board[k][fixed]));
                const diff = level - prev;
                if (k > 0) {
                    inc += @max(diff, 0);
                    dec += @max(-diff, 0);
                    if (level > 0 and prev > 0) roughness += @abs(diff);
                }
                prev = level;
            }
            monotone_penalty += @min(inc, dec);
        }
    }
    const max_tile = @max(1, max_level);
    const corners = [_]usize{ 0, core.BoardSize - 1, core.BoardCellCount - core.BoardSize, core.BoardCellCount - 1 };
    var in_corner = false;
    if (max_level > 0) for (corners) |c| {
        const level = levelOf(board[c / core.BoardSize][c % core.BoardSize]);
        if (@as(f64, @floatFromInt(level)) == max_tile) in_corner = true;
    };
    const scale: f64 = @floatFromInt(core.BoardSize * core.BoardSize);
    return .{
        empties / scale,
        max_level / @as(f64, @floatFromInt(levels - 1)),
        @max(0, 1 - monotone_penalty / (scale / 2 * @as(f64, @floatFromInt(levels - 1)))),
        @max(0, 1 - roughness / (scale * @as(f64, @floatFromInt(levels - 1)))),
        if (in_corner) 1 else 0,
        mass / (scale * @as(f64, @floatFromInt(levels - 1))),
    };
}

/// The first `feature_count` values of `featureValues`, which is what the net consumes.
pub fn features(board: Board) [feature_count]f64 {
    const all = featureValues(board);
    var out: [feature_count]f64 = undefined;
    for (0..feature_count) |k| out[k] = all[k];
    return out;
}

/// Each lane follows the same row-addition order as the scalar loop.
fn accumulateRowsSimd(dst: []f64, src: []const f64) void {
    const V = @Vector(4, f64);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const a: V = dst[i..][0..4].*;
        const b: V = src[i..][0..4].*;
        dst[i..][0..4].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

/// f64x8 dot product: compiler-lowered to two hardware vector ops while halving loop overhead.
fn dotSimd(a: []const f64, b: []const f64) f64 {
    const V = @Vector(8, f64);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const x: V = a[i..][0..8].*;
        const y: V = b[i..][0..8].*;
        acc += x * y;
    }
    var sum: f64 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Afterstate value estimate (scalar, unit-scale). Fills `cache` for a following `train`.
pub fn forward(net: *const Net, board: Board, cache: *Cache) f64 {
    return if (width.simd)
        forwardImpl(net, board, cache, .leaf, .simd)
    else
        forwardImpl(net, board, cache, .scalar, .scalar);
}

/// How the first layer's row add and the second layer's dot are computed.
///   scalar: the reference recipe, in the order the training weights reproduce from.
///   simd:   f64x4 with the same summation order (bit-identical to `scalar`).
///   leaf:   f64x4 with four independent accumulators, so neither the 16-row add chain nor the
///           32-lane dot chain stalls on the FP add/FMA latency. This reassociates both sums
///           (values move by ~1e-16), which only the search leaf does: a leaf runs millions of
///           times per game, while training keeps `forward` scalar.
const ForwardMode = enum { scalar, simd, leaf };

/// The search's leaf: the leaf-mode forward (~2.5x the scalar recipe).
pub fn forwardLeaf(net: *const Net, board: Board, cache: *Cache) f64 {
    return forwardImpl(net, board, cache, .leaf, .leaf);
}

/// f64x4 dot with four independent accumulators: a single accumulator is a 32-long chain of
/// dependent FMAs, which leaves the FP pipes idle for ~2/3 of the loop.
fn dotLeaf(a: []const f64, b: []const f64) f64 {
    const V = @Vector(4, f64);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var acc2: V = @splat(0);
    var acc3: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        acc0 += @as(V, a[i..][0..4].*) * @as(V, b[i..][0..4].*);
        acc1 += @as(V, a[i + 4 ..][0..4].*) * @as(V, b[i + 4 ..][0..4].*);
        acc2 += @as(V, a[i + 8 ..][0..4].*) * @as(V, b[i + 8 ..][0..4].*);
        acc3 += @as(V, a[i + 12 ..][0..4].*) * @as(V, b[i + 12 ..][0..4].*);
    }
    var acc = (acc0 + acc1) + (acc2 + acc3);
    while (i + 4 <= a.len) : (i += 4) {
        acc += @as(V, a[i..][0..4].*) * @as(V, b[i..][0..4].*);
    }
    var sum: f64 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// The leaf's first layer: the 16 one-hot rows summed chunk-wise, four rows per accumulator, so
/// the chunk is four 4-long chains instead of one 16-long chain of dependent adds.
fn layer1Leaf(net: *const Net, rows: *const [core.BoardCellCount]usize, z1: *[h1_size]f64, a1: *[h1_size]f64) void {
    const V = @Vector(16, f64);
    const rows_per_lane = core.BoardCellCount / 4;
    for (0..h1_size / 16) |chunk| {
        const c = chunk * 16;
        var acc: [4]V = .{ net.b1[c..][0..16].*, @splat(0), @splat(0), @splat(0) };
        inline for (0..rows_per_lane) |k| {
            inline for (0..4) |lane| {
                acc[lane] += @as(V, net.w1[rows[k + rows_per_lane * lane]][c..][0..16].*);
            }
        }
        const z = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        z1[c..][0..16].* = z;
        a1[c..][0..16].* = if (comptime leaky == 0)
            @max(z, @as(V, @splat(0)))
        else
            @select(f64, z > @as(V, @splat(0)), z, z * @as(V, @splat(leaky)));
    }
}

fn forwardImpl(net: *const Net, board: Board, cache: *Cache, comptime rows_mode: ForwardMode, comptime dot_mode: ForwardMode) f64 {
    for (0..core.BoardCellCount) |cell| {
        const value = board[cell / core.BoardSize][cell % core.BoardSize];
        cache.rows[cell] = cell * levels + levelOf(value);
    }
    switch (rows_mode) {
        .leaf => layer1Leaf(net, &cache.rows, &cache.z1, &cache.a1),
        .scalar, .simd => {
            cache.z1 = net.b1;
            for (cache.rows) |row| {
                if (comptime rows_mode == .simd) {
                    accumulateRowsSimd(&cache.z1, &net.w1[row]);
                } else {
                    for (0..h1_size) |i| cache.z1[i] += net.w1[row][i];
                }
            }
        },
    }
    if (comptime rel_input) {
        cache.rel_rows = relRowsOf(board);
        for (cache.rel_rows) |row| {
            if (comptime rows_mode != .scalar) {
                accumulateRowsSimd(&cache.z1, &net.wrel[row]);
            } else {
                for (0..h1_size) |i| cache.z1[i] += net.wrel[row][i];
            }
        }
    }
    if (comptime feature_count > 0) {
        cache.feat = features(board);
        for (cache.feat, 0..) |f, k| {
            if (f == 0) continue;
            if (comptime width.simd) {
                const V = @Vector(4, f64);
                const scale: V = @splat(f);
                var i: usize = 0;
                while (i + 4 <= h1_size) : (i += 4) {
                    const z: V = cache.z1[i..][0..4].*;
                    const weight: V = net.wf[k][i..][0..4].*;
                    cache.z1[i..][0..4].* = z + weight * scale;
                }
            } else {
                for (0..h1_size) |i| cache.z1[i] += net.wf[k][i] * f;
            }
        }
    }
    if (comptime width.simd) {
        if (comptime rows_mode != .leaf or feature_count != 0 or rel_input) {
            const V = @Vector(4, f64);
            var i: usize = 0;
            while (i + 4 <= h1_size) : (i += 4) {
                const z: V = cache.z1[i..][0..4].*;
                const a: V = if (comptime leaky == 0)
                    @max(z, @as(V, @splat(0)))
                else
                    @select(f64, z > @as(V, @splat(0)), z, z * @as(V, @splat(leaky)));
                cache.a1[i..][0..4].* = a;
            }
        }
    } else {
        for (0..h1_size) |i| cache.a1[i] = act(cache.z1[i]);
    }

    var out = net.b3;
    for (0..h2_size) |j| {
        var z = net.b2[j];
        switch (dot_mode) {
            .leaf => z += dotLeaf(&net.w2[j], &cache.a1),
            .simd => z += dotSimd(&net.w2[j], &cache.a1),
            .scalar => for (0..h1_size) |i| {
                z += net.w2[j][i] * cache.a1[i];
            },
        }
        cache.z2[j] = z;
        cache.a2[j] = act(z);
        if (comptime dot_mode == .scalar) out += net.w3[j] * cache.a2[j];
    }
    if (comptime dot_mode != .scalar) out += dotSimd(&net.w3, &cache.a2);
    if (comptime line_head) {
        cache.line_codes = lineCodes(board);
        for (cache.line_codes) |code| out += net.line[code];
    }
    if (comptime corner_head) {
        cache.corner_codes = cornerCodes(board);
        for (cache.corner_codes) |code| out += net.corner[code];
    }
    if (comptime block_head) {
        cache.block_codes = blockCodes(board);
        for (cache.block_codes) |code| out += net.block[code];
    }
    cache.out = out;
    return out;
}

/// One SGD step on 0.5 * (out - target)^2, using the activations in `cache` (from forward on the same board).
pub fn train(net: *Net, cache: *const Cache, target: f64, lr: f64) void {
    trainCapped(net, cache, target, lr, 0);
}

/// One element of a step, cut to +-`cap` when `cap > 0`. A non-positive cap returns the delta unchanged, so
/// `train` (which passes 0) is a plain SGD step.
fn capStep(delta: f64, cap: f64) f64 {
    return if (cap > 0) std.math.clamp(delta, -cap, cap) else delta;
}

/// One SGD step on the pattern-table entries named by `codes` (with repetition). Without a step cap
/// this is the plain per-occurrence update (bit-identical to looping the table); with one, duplicate
/// codes are counted first so the cap bounds the *entry's* total move, not each occurrence.
inline fn updateTable(table: []f64, codes: []const usize, rate: f64, step_clip: f64) void {
    if (step_clip <= 0) {
        for (codes) |code| table[code] -= rate;
        return;
    }
    for (codes, 0..) |code, i| {
        var seen = false;
        for (codes[0..i]) |prev| {
            if (prev == code) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        var count: usize = 0;
        for (codes[i..]) |other| {
            if (other == code) count += 1;
        }
        table[code] -= capStep(rate * @as(f64, @floatFromInt(count)), step_clip);
    }
}

/// `train` with a per-element ceiling on `|dw|`: the serial per-move step and the merged `par` step are the
/// two places that apply a step, and both pass their `step_clip` here.
pub fn trainCapped(net: *Net, cache: *const Cache, target: f64, lr: f64, step_clip: f64) void {
    trainCappedTc(net, cache, target, lr, step_clip, null);
}

/// `trainCapped` with temporal coherence (#439): the step is taken as usual and then every weight's
/// part of it is scaled by that weight's own |E| / A, so a weight whose updates keep reversing takes a
/// smaller step. `null` is the plain step, bit for bit.
pub fn trainCappedTc(net: *Net, cache: *const Cache, target: f64, lr: f64, step_clip: f64, tc: ?*TemporalCoherence) void {
    if (tc) |state| {
        state.save(net, cache.rows);
        trainCappedInner(net, cache, target, lr, step_clip);
        state.apply(net);
        return;
    }
    trainCappedInner(net, cache, target, lr, step_clip);
}

fn trainCappedInner(net: *Net, cache: *const Cache, target: f64, lr: f64, step_clip: f64) void {
    const d = cache.out - target;
    if (comptime line_head) {
        if (d != 0 and line_lr_scale != 0) updateTable(net.line[0..], &cache.line_codes, lr * d * line_lr_scale, step_clip);
    }
    if (comptime corner_head) {
        if (d != 0 and corner_lr_scale != 0) updateTable(net.corner[0..], &cache.corner_codes, lr * d * corner_lr_scale, step_clip);
    }
    if (comptime block_head) {
        if (d != 0 and block_lr_scale != 0) updateTable(net.block[0..], &cache.block_codes, lr * d * block_lr_scale, step_clip);
    }
    if (freeze_mlp) return;
    var dz2: [h2_size]f64 = undefined;
    var da1: [h1_size]f64 = undefined;
    if (comptime width.simd) {
        const V = @Vector(8, f64);
        const dvec: V = @splat(d);
        var i: usize = 0;
        while (i + 8 <= h2_size) : (i += 8) {
            const z: V = cache.z2[i..][0..8].*;
            const weight: V = net.w3[i..][0..8].*;
            const upstream = dvec * weight;
            dz2[i..][0..8].* = if (comptime leaky == 0)
                @select(f64, z > @as(V, @splat(0)), upstream, @as(V, @splat(0)))
            else
                @select(f64, z > @as(V, @splat(0)), upstream, upstream * @as(V, @splat(leaky)));
        }
    } else {
        for (0..h2_size) |j| dz2[j] = actGrad(cache.z2[j], d * net.w3[j]);
    }
    for (0..h2_size) |j| {
        if (comptime width.simd) {
            const V = @Vector(8, f64);
            const scale: V = @splat(dz2[j]);
            const rate: V = @splat(lr * dz2[j]);
            var i: usize = 0;
            while (i + 8 <= h1_size) : (i += 8) {
                const weight: V = net.w2[j][i..][0..8].*;
                const activation: V = cache.a1[i..][0..8].*;
                if (j == 0) {
                    da1[i..][0..8].* = weight * scale;
                } else {
                    const acc: V = da1[i..][0..8].*;
                    da1[i..][0..8].* = acc + weight * scale;
                }
                if (step_clip <= 0) net.w2[j][i..][0..8].* = weight - rate * activation;
            }
        } else {
            if (j == 0) {
                for (0..h1_size) |i| da1[i] = net.w2[j][i] * dz2[j];
            } else {
                for (0..h1_size) |i| da1[i] += net.w2[j][i] * dz2[j];
            }
        }
    }

    net.b3 -= capStep(lr * d, step_clip);
    if (comptime width.simd) {
        if (step_clip <= 0) {
            const V = @Vector(8, f64);
            const rate: V = @splat(lr * d);
            const lr_vec: V = @splat(lr);
            var j: usize = 0;
            while (j + 8 <= h2_size) : (j += 8) {
                const w3: V = net.w3[j..][0..8].*;
                const b2: V = net.b2[j..][0..8].*;
                const a2: V = cache.a2[j..][0..8].*;
                const grad2: V = dz2[j..][0..8].*;
                net.w3[j..][0..8].* = w3 - rate * a2;
                net.b2[j..][0..8].* = b2 - lr_vec * grad2;
            }
        }
    }
    for (0..h2_size) |j| {
        if (comptime width.simd) {
            if (step_clip > 0) {
                net.w3[j] -= capStep(lr * d * cache.a2[j], step_clip);
                net.b2[j] -= capStep(lr * dz2[j], step_clip);
                for (0..h1_size) |i| net.w2[j][i] -= capStep(lr * dz2[j] * cache.a1[i], step_clip);
            }
        } else {
            net.w3[j] -= capStep(lr * d * cache.a2[j], step_clip);
            net.b2[j] -= capStep(lr * dz2[j], step_clip);
            for (0..h1_size) |i| net.w2[j][i] -= capStep(lr * dz2[j] * cache.a1[i], step_clip);
        }
    }

    if (comptime width.simd) {
        if (step_clip <= 0) {
            const V = @Vector(8, f64);
            var step: [h1_size]f64 = undefined;
            const lr_vec: V = @splat(lr);
            var i: usize = 0;
            while (i + 8 <= h1_size) : (i += 8) {
                const z: V = cache.z1[i..][0..8].*;
                const grad: V = da1[i..][0..8].*;
                const active_grad: V = if (comptime leaky == 0)
                    @select(f64, z > @as(V, @splat(0)), grad, @as(V, @splat(0)))
                else
                    @select(f64, z > @as(V, @splat(0)), grad, grad * @as(V, @splat(leaky)));
                const delta = lr_vec * active_grad;
                step[i..][0..8].* = delta;
                const bias: V = net.b1[i..][0..8].*;
                net.b1[i..][0..8].* = bias - delta;
            }
            i = 0;
            for (cache.rows) |row| {
                i = 0;
                while (i + 8 <= h1_size) : (i += 8) {
                    const weight: V = net.w1[row][i..][0..8].*;
                    const delta: V = step[i..][0..8].*;
                    net.w1[row][i..][0..8].* = weight - delta;
                }
            }
            if (comptime rel_input) {
                const rel_scale: V = @splat(rel_lr_scale);
                for (cache.rel_rows) |row| {
                    i = 0;
                    while (i + 8 <= h1_size) : (i += 8) {
                        const weight: V = net.wrel[row][i..][0..8].*;
                        const delta: V = step[i..][0..8].*;
                        net.wrel[row][i..][0..8].* = weight - delta * rel_scale;
                    }
                }
            }
            if (comptime feature_count > 0) {
                for (0..feature_count) |k| if (cache.feat[k] != 0) {
                    const scale: V = @splat(cache.feat[k]);
                    i = 0;
                    while (i + 8 <= h1_size) : (i += 8) {
                        const weight: V = net.wf[k][i..][0..8].*;
                        const delta: V = step[i..][0..8].*;
                        net.wf[k][i..][0..8].* = weight - delta * scale;
                    }
                };
            }
            return;
        }
    }
    for (0..h1_size) |i| {
        const dz1 = actGrad(cache.z1[i], da1[i]);
        net.b1[i] -= capStep(lr * dz1, step_clip);
        for (cache.rows) |row| net.w1[row][i] -= capStep(lr * dz1, step_clip);
        if (comptime rel_input) {
            for (cache.rel_rows) |row| net.wrel[row][i] -= capStep(lr * dz1 * rel_lr_scale, step_clip);
        }
        if (comptime feature_count > 0) {
            for (0..feature_count) |k| if (cache.feat[k] != 0) {
                net.wf[k][i] -= capStep(lr * dz1 * cache.feat[k], step_clip);
            };
        }
    }
}

/// PopArt uses exponential target moments in the existing reward_scale units; the weight file still
/// stores the ordinary raw-value network, while the optimizer sidecar stores these statistics.
pub const popart_beta: f64 = 1e-3;
const popart_min_variance: f64 = 1e-6;
const popart_state_magic = "2048-PA\x00";
const popart_state_version: u32 = 1;
const popart_state_file_len = 72;

pub const PopArtState = struct {
    mu: f64 = 0,
    nu: f64 = 1,
    updates: u64 = 0,
    value_mu: f64 = 0,
    value_nu: f64 = 1,
    value_updates: u64 = 0,
    beta: f64 = popart_beta,

    pub fn variance(self: *const PopArtState) f64 {
        return @max(self.nu - self.mu * self.mu, popart_min_variance);
    }

    pub fn sigma(self: *const PopArtState) f64 {
        return @sqrt(self.variance());
    }

    /// EMA variance of raw predictions, for diagnostics only (not the normalization target).
    pub fn valueVariance(self: *const PopArtState) f64 {
        return @max(self.value_nu - self.value_mu * self.value_mu, popart_min_variance);
    }

    pub fn valueSigma(self: *const PopArtState) f64 {
        return @sqrt(self.valueVariance());
    }

    pub fn denormalize(self: *const PopArtState, normalized: f64) f64 {
        return self.sigma() * normalized + self.mu;
    }

    /// Update target moments and temporarily convert the raw-value output layer to the new normalized
    /// coordinates. `cache` was computed before the conversion; its hidden activations remain valid.
    pub fn startTrainingUpdate(self: *PopArtState, net: *Net, cache: *Cache, raw_target: f64) f64 {
        const raw_value = cache.out;
        self.value_mu = (1 - self.beta) * self.value_mu + self.beta * raw_value;
        self.value_nu = @max((1 - self.beta) * self.value_nu + self.beta * raw_value * raw_value, self.value_mu * self.value_mu + popart_min_variance);
        self.value_updates += 1;
        self.mu = (1 - self.beta) * self.mu + self.beta * raw_target;
        self.nu = @max((1 - self.beta) * self.nu + self.beta * raw_target * raw_target, self.mu * self.mu + popart_min_variance);
        self.updates += 1;
        const sigma_now = self.sigma();
        for (&net.w3) |*weight| weight.* /= sigma_now;
        net.b3 = (net.b3 - self.mu) / sigma_now;
        cache.out = (cache.out - self.mu) / sigma_now;
        return (raw_target - self.mu) / sigma_now;
    }

    /// Restore the raw-value parameterization after the normalized SGD step, preserving the existing
    /// Net/weight-file contract for play, evaluation, and non-PopArt variants.
    pub fn finishTrainingUpdate(self: *const PopArtState, net: *Net) void {
        const sigma_now = self.sigma();
        for (&net.w3) |*weight| weight.* *= sigma_now;
        net.b3 = sigma_now * net.b3 + self.mu;
    }

    pub fn encode(self: *const PopArtState) [popart_state_file_len]u8 {
        var bytes: [popart_state_file_len]u8 = undefined;
        @memcpy(bytes[0..8], popart_state_magic);
        std.mem.writeInt(u32, bytes[8..12], popart_state_version, .little);
        std.mem.writeInt(u32, bytes[12..16], endian_marker, .little);
        std.mem.writeInt(u64, bytes[16..24], self.updates, .little);
        std.mem.writeInt(u64, bytes[24..32], @bitCast(self.mu), .little);
        std.mem.writeInt(u64, bytes[32..40], @bitCast(self.nu), .little);
        std.mem.writeInt(u64, bytes[40..48], @bitCast(self.beta), .little);
        std.mem.writeInt(u64, bytes[48..56], self.value_updates, .little);
        std.mem.writeInt(u64, bytes[56..64], @bitCast(self.value_mu), .little);
        std.mem.writeInt(u64, bytes[64..72], @bitCast(self.value_nu), .little);
        return bytes;
    }

    pub fn parse(bytes: []const u8) !PopArtState {
        if (bytes.len != popart_state_file_len) return error.InvalidPopArtStateSize;
        if (!std.mem.eql(u8, bytes[0..8], popart_state_magic)) return error.BadPopArtMagic;
        if (std.mem.readInt(u32, bytes[8..12], .little) != popart_state_version) return error.UnsupportedPopArtVersion;
        if (std.mem.readInt(u32, bytes[12..16], .little) != endian_marker) return error.WrongPopArtEndianness;
        const state = PopArtState{
            .updates = std.mem.readInt(u64, bytes[16..24], .little),
            .mu = @bitCast(std.mem.readInt(u64, bytes[24..32], .little)),
            .nu = @bitCast(std.mem.readInt(u64, bytes[32..40], .little)),
            .beta = @bitCast(std.mem.readInt(u64, bytes[40..48], .little)),
            .value_updates = std.mem.readInt(u64, bytes[48..56], .little),
            .value_mu = @bitCast(std.mem.readInt(u64, bytes[56..64], .little)),
            .value_nu = @bitCast(std.mem.readInt(u64, bytes[64..72], .little)),
        };
        if (!std.math.isFinite(state.mu) or !std.math.isFinite(state.nu) or
            !std.math.isFinite(state.value_mu) or !std.math.isFinite(state.value_nu) or
            !(state.nu >= state.mu * state.mu) or !(state.value_nu >= state.value_mu * state.value_mu) or
            state.updates != state.value_updates or state.beta != popart_beta) return error.InvalidPopArtState;
        return state;
    }

    pub fn save(self: *const PopArtState, io: std.Io, path: []const u8) !void {
        const bytes = self.encode();
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &bytes });
    }

    pub fn load(self: *PopArtState, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(popart_state_file_len + 1));
        defer gpa.free(bytes);
        // Qualified: `nn.parse` (the Net file) is also in scope here, so a bare `parse` is ambiguous.
        self.* = try PopArtState.parse(bytes);
    }
};

/// Adam moment estimates, one per weight. The optimizer state lives outside the weight file, so the
/// format, the shipped net and every existing variant stay untouched.
pub const Adam = struct {
    m: Net = std.mem.zeroes(Net),
    v: Net = std.mem.zeroes(Net),
    t: u64 = 0,
};

/// Temporal coherence (#439): per-weight step scaling by how consistently that weight's own updates
/// point one way. `signed` is the running sum of a weight's steps and `absolute` the running sum of
/// their magnitudes, so `|signed| / absolute` is 1 for a weight that only ever moves one way and near
/// 0 for one that keeps reversing. The statistics never decay, as in the n-tuple learner (#288).
/// Cross-game state shared by pointer, so `par` refuses it.
pub const TemporalCoherence = struct {
    signed: []f64,
    absolute: []f64,
    /// Number of valid entries at the front of `indices` / `before` (repeated pattern codes
    /// collapse to one weight, so this can be less than `touched_len`).
    count: usize = 0,
    /// The weights one update can move, in flat order: the `w1` rows of the board's own tile levels
    /// plus every dense block (#502). `before` holds their values from before the step, so the pass
    /// never copies or scans the `w1` rows the board does not touch.
    indices: []u32,
    before: []f64,

    pub fn init(gpa: std.mem.Allocator) !TemporalCoherence {
        const signed = try gpa.alloc(f64, weight_count);
        errdefer gpa.free(signed);
        const absolute = try gpa.alloc(f64, weight_count);
        errdefer gpa.free(absolute);
        const indices = try gpa.alloc(u32, PerMoveAdam.touched_len);
        errdefer gpa.free(indices);
        const before = try gpa.alloc(f64, PerMoveAdam.touched_len);
        @memset(signed, 0);
        @memset(absolute, 0);
        return .{ .signed = signed, .absolute = absolute, .indices = indices, .before = before };
    }

    pub fn deinit(self: *TemporalCoherence, gpa: std.mem.Allocator) void {
        gpa.free(self.signed);
        gpa.free(self.absolute);
        gpa.free(self.indices);
        gpa.free(self.before);
    }

    /// The scale one weight's next step gets: 0 while the weight has never moved, then |E| / A.
    pub fn scaleOf(signed: f64, absolute: f64) f64 {
        return if (absolute == 0) 0 else @abs(signed) / absolute;
    }

    /// Remember the weights this update can move, before the step takes them.
    pub fn save(self: *TemporalCoherence, net: *const Net, rows: [core.BoardCellCount]usize) void {
        self.count = fillTouched(self.indices, rows);
        const w = flatConst(net);
        for (self.indices[0..self.count], self.before[0..self.count]) |k, *s| s.* = w[k];
    }

    /// Scale every step the update took from the saved weights by that weight's coherence, then
    /// record the step. A scale of 1 leaves the plain update exactly as it is, so a consistent weight
    /// keeps its bits, and a weight no update moved keeps both its value and its statistics.
    pub fn apply(self: *TemporalCoherence, net: *Net) void {
        const w = flat(net);
        for (self.indices[0..self.count], self.before[0..self.count]) |k, start| {
            const step = w[k] - start;
            const scale = scaleOf(self.signed[k], self.absolute[k]);
            if (scale != 1) w[k] = start + step * scale;
            self.signed[k] += step;
            self.absolute[k] += @abs(step);
        }
    }
};

/// The flat indices of the weights one update from a board with these `w1` rows can move: those rows
/// plus every dense block. Shared by the per-move Adam and the temporal-coherence pass (#430, #502).
fn levelsFromRows(rows: *const [core.BoardCellCount]usize) [core.BoardCellCount]usize {
    var lv: [core.BoardCellCount]usize = undefined;
    for (0..core.BoardCellCount) |cell| lv[cell] = rows[cell] - cell * levels;
    return lv;
}

/// Add one pattern-table weight once: repeated codes on one board update the same entry, so the
/// optimizer lists (and scales) that entry once.
fn addUniqueEntry(indices: []u32, n: *usize, base: usize, code: usize) void {
    const k: u32 = @intCast(base + code);
    for (indices[0..n.*]) |seen| if (seen == k) return;
    indices[n.*] = k;
    n.* += 1;
}

pub fn fillTouched(indices: []u32, rows: [core.BoardCellCount]usize) usize {
    var n: usize = 0;
    const w1 = blockOf("w1");
    for (rows) |row| {
        const base = w1.offset + row * h1_size;
        for (0..h1_size) |h| {
            indices[n] = @intCast(base + h);
            n += 1;
        }
    }
    inline for (.{ "b1", "w2", "b2", "w3", "b3" }) |field| {
        const block = blockOf(field);
        for (0..block.len) |i| {
            indices[n] = @intCast(block.offset + i);
            n += 1;
        }
    }
    if (comptime feature_count > 0) {
        const block = blockOf("wf");
        for (0..block.len) |i| {
            indices[n] = @intCast(block.offset + i);
            n += 1;
        }
    }
    const lv = levelsFromRows(&rows);
    if (comptime line_head) {
        const block = blockOf("line");
        for (0..core.BoardSize) |i| {
            const r = i * core.BoardSize;
            addUniqueEntry(indices, &n, block.offset, lineCode(lv[r], lv[r + 1], lv[r + 2], lv[r + 3]));
            addUniqueEntry(indices, &n, block.offset, lineCode(lv[i], lv[i + 4], lv[i + 8], lv[i + 12]));
        }
    }
    if (comptime corner_head) {
        const block = blockOf("corner");
        const last = core.BoardSize - 1;
        addUniqueEntry(indices, &n, block.offset, cornerCode(lv[0], lv[1], lv[4], lv[5]));
        addUniqueEntry(indices, &n, block.offset, cornerCode(lv[last], lv[last * 4 + last - 1], lv[4 + last], lv[4 + last - 1]));
        addUniqueEntry(indices, &n, block.offset, cornerCode(lv[last * 4], lv[last * 4 + 1], lv[(last - 1) * 4], lv[(last - 1) * 4 + 1]));
        addUniqueEntry(indices, &n, block.offset, cornerCode(lv[last * 4 + last], lv[last * 4 + last - 1], lv[(last - 1) * 4 + last], lv[(last - 1) * 4 + last - 1]));
    }
    if (comptime block_head) {
        const block = blockOf("block");
        for (0..core.BoardSize - 1) |r| {
            for (0..core.BoardSize - 1) |c| {
                const a = lv[r * 4 + c];
                const b = lv[r * 4 + c + 1];
                const cc = lv[(r + 1) * 4 + c];
                const d = lv[(r + 1) * 4 + c + 1];
                addUniqueEntry(indices, &n, block.offset, blockCanon(a | (b << 4) | (cc << 8) | (d << 12)));
            }
        }
    }
    std.debug.assert(n <= indices.len);
    return n;
}

/// Per-move Adam (#430): one optimizer step per TD update instead of one per batch. `m` and `v` are
/// every weight's moments and `last` the step each weight was last updated on, so a weight whose
/// gradient is zero is skipped and its moments decay by `beta^gap` at its next update — the moments a
/// dense Adam would hold, without paying for the `w1` rows the board's tiles do not touch. Cross-game
/// state shared by pointer, so `par` refuses it.
pub const PerMoveAdam = struct {
    pub const beta1: f64 = 0.9;
    pub const beta2: f64 = 0.999;
    pub const eps: f64 = 1e-8;
    /// The weights one update can move: the `w1` rows of the board's own tile levels plus every dense
    /// block (`b1`, `w2`, `b2`, `w3`, `b3` and the feature rows of a `-Dfeat` build).
    pub const touched_len = core.BoardCellCount * h1_size + h1_size + @as(usize, h2_size) * h1_size + h2_size + h2_size + 1 + @as(usize, feature_count) * h1_size + (if (line_head) 8 else 0) + (if (corner_head) 4 else 0) + (if (block_head) 9 else 0);

    m: []f64,
    v: []f64,
    last: []u32,
    indices: []u32,
    /// Valid entries at the front of `indices` / `scratch` (see `TemporalCoherence.count`).
    count: usize = 0,
    scratch: []f64,
    steps: u32 = 0,
    /// Adam's own step size, independent of the training `lr`.
    lr: f64 = 0.01,

    pub fn init(gpa: std.mem.Allocator, lr: f64) !PerMoveAdam {
        const m = try gpa.alloc(f64, weight_count);
        errdefer gpa.free(m);
        const v = try gpa.alloc(f64, weight_count);
        errdefer gpa.free(v);
        const last = try gpa.alloc(u32, weight_count);
        errdefer gpa.free(last);
        const indices = try gpa.alloc(u32, touched_len);
        errdefer gpa.free(indices);
        const scratch = try gpa.alloc(f64, touched_len);
        @memset(m, 0);
        @memset(v, 0);
        @memset(last, 0);
        return .{ .m = m, .v = v, .last = last, .indices = indices, .scratch = scratch, .lr = lr };
    }

    pub fn deinit(self: *PerMoveAdam, gpa: std.mem.Allocator) void {
        gpa.free(self.m);
        gpa.free(self.v);
        gpa.free(self.last);
        gpa.free(self.indices);
        gpa.free(self.scratch);
    }

    fn fillIndices(self: *PerMoveAdam, rows: [core.BoardCellCount]usize) void {
        self.count = fillTouched(self.indices, rows);
    }

    /// Remember the weights this update can move, before the plain step takes them.
    pub fn save(self: *PerMoveAdam, net: *const Net, rows: [core.BoardCellCount]usize) void {
        self.fillIndices(rows);
        const w = flatConst(net);
        for (self.indices[0..self.count], self.scratch[0..self.count]) |k, *s| s.* = w[k];
    }

    /// Replace the plain SGD step with one Adam step per touched weight. `lr` is the plain step's
    /// learning rate, which turns the step it took back into this sample's gradient.
    pub fn apply(self: *PerMoveAdam, net: *Net, lr: f64) void {
        self.steps += 1;
        const t: f64 = @floatFromInt(self.steps);
        const c1 = 1 - std.math.pow(f64, beta1, t);
        const c2 = 1 - std.math.pow(f64, beta2, t);
        const w = flat(net);
        for (self.indices[0..self.count], self.scratch[0..self.count]) |k, start| {
            const g = -(w[k] - start) / lr;
            if (g == 0) continue;
            const gap = self.steps - self.last[k];
            self.last[k] = self.steps;
            const m = std.math.pow(f64, beta1, @floatFromInt(gap)) * self.m[k] + (1 - beta1) * g;
            const v = std.math.pow(f64, beta2, @floatFromInt(gap)) * self.v[k] + (1 - beta2) * g * g;
            self.m[k] = m;
            self.v[k] = v;
            w[k] = start - self.lr * (m / c1) / (@sqrt(v / c2) + eps);
        }
    }
};

/// One Adam step on `net` from the raw gradient `g` (= d loss / d w, the gradient of `train`'s
/// 0.5 * (out - target)^2). `lr` is Adam's own step size: every parameter moves about `lr` per step
/// regardless of how large `g` is, so the step does not couple to the number of updates per move.
///
/// `par` feeds it one gradient per batch (the per-game SGD deltas divided by `lr`, i.e. the summed
/// gradient of the games in the batch) and steps once, which is the batch update Adam wants.
pub fn applyAdam(net: *Net, g: *const Net, state: *Adam, lr: f64) void {
    const beta1: f64 = 0.9;
    const beta2: f64 = 0.999;
    const eps: f64 = 1e-8;
    state.t += 1;
    const t: f64 = @floatFromInt(state.t);
    const c1 = 1 - std.math.pow(f64, beta1, t);
    const c2 = 1 - std.math.pow(f64, beta2, t);
    for (flat(net), flatConst(g), flat(&state.m), flat(&state.v)) |*w, x, *m, *v| {
        m.* = beta1 * m.* + (1 - beta1) * x;
        v.* = beta2 * v.* + (1 - beta2) * x * x;
        w.* -= lr * (m.* / c1) / (@sqrt(v.* / c2) + eps);
    }
}

/// Multi-stage TD value function: one value net per afterstate stage, staged by the number of empty cells.
/// Boundaries: 0..2, 3..4, 5..6, 7..8, 9..10, 11..12, 13..16 empties.
pub const stage_count: usize = 7;

pub fn stageOfEmpties(empties: usize) usize {
    return switch (empties) {
        0...2 => 0,
        3...4 => 1,
        5...6 => 2,
        7...8 => 3,
        9...10 => 4,
        11...12 => 5,
        else => 6,
    };
}

/// Value function used by the search: one net for every board, or one net per empty-cell stage.
/// `.quantized` is the opt-in int16 path: same policy code, weights from the quantized file. `.f32`
/// (#348) is the same net stored and evaluated as f32: half the bytes to read per leaf and an
/// f32x4 first layer under `-Dnn-simd`. Nothing selects either on its own; the f64 net stays the
/// default.
/// Two nets averaged at a leaf (#361). Each forward runs its own net, so the leaf costs twice as
/// much as `.single`; the buffers are thread-local, so the value stays a pure function of the board.
/// The mean value of several f32 nets, for the ensemble-vs-soup measurement (#499): the function
/// ensemble of the soup's members, evaluated through the same f32 path the shipped net uses.
pub const Ens32 = struct { nets: []const *const Net32 };

pub const Pair = struct { a: *const Net, b: *const Net };

/// The same pair for the f32 weight path (the shipped default, `-Dnn-f32`), so the ensemble does not
/// force a load into f64.
pub const Pair32 = struct { a: *const Net32, b: *const Net32 };

pub const Value = union(enum) {
    single: *const Net,
    staged: *const Staged,
    tail_head: *const TailHead,
    quantized: *const Quantized,
    f32: *const Net32,
    tail_head32: *const TailHead32,
    pair: *const Pair,
    pair32: *const Pair32,
    ens32: *const Ens32,
    /// Custom leaf hook (prototype: `qleaf.QuantLeaf`), returns the same units as the f32 leaf.
    hook: *const LeafHook,
};

pub const LeafHook = struct {
    ctx: *const anyopaque,
    func: *const fn (ctx: *const anyopaque, board: Board) f64,
};

threadlocal var pair_cache_a: Cache = undefined;
threadlocal var pair_cache_b: Cache = undefined;

/// `forward` for a `Value`; `cache` belongs to the net being evaluated and is unused for staged,
/// quantized and f32 values.
pub fn valueAt(value: Value, board: Board, cache: *Cache) f64 {
    return switch (value) {
        .single => |net| forward(net, board, cache),
        .staged => |staged| staged.forward(board),
        .tail_head => |tail| tail.forward(board),
        .quantized => |q| forwardQuantized(q, board),
        .f32 => |net| forwardF32(net, board),
        .tail_head32 => |tail| tail.forward(board),
        .pair => |p| 0.5 * (forward(p.a, board, &pair_cache_a) + forward(p.b, board, &pair_cache_b)),
        .pair32 => |p| 0.5 * (forwardF32(p.a, board) + forwardF32(p.b, board)),
        .ens32 => |e| blk: {
            var sum: f64 = 0;
            for (e.nets) |n| sum += forwardF32(n, board);
            break :blk sum / @as(f64, @floatFromInt(e.nets.len));
        },
        .hook => |h| h.func(h.ctx, board),
    };
}

// Container-level aliases: the `Staged` methods below shadow `forward` / `train` by name.
const netForward = forward;
const netForwardLeaf = forwardLeaf;
const netTrain = train;

/// Boards at or above 8192 route through the terminal output head. Lower boards continue to use the
/// shipped base output exactly; neither accumulated score nor empties participate in the selector.
pub fn usesTerminalHead(board: Board) bool {
    return core.maxTile(board) >= 8192;
}

/// Frozen 128/32 representation plus one trainable output head for terminal boards. The terminal head
/// starts as a byte-identical clone of the base `w3/b3`, so only observed terminal examples can move it.
pub const TailHead = struct {
    base: Net,
    terminal_w3: [h2_size]f64,
    terminal_b3: f64,

    pub fn initFrom(self: *TailHead, base: *const Net) void {
        self.base = base.*;
        self.terminal_w3 = base.w3;
        self.terminal_b3 = base.b3;
    }

    fn forwardWith(self: *const TailHead, board: Board, cache: *Cache, comptime leaf: bool) f64 {
        const base_value = if (leaf)
            netForwardLeaf(&self.base, board, cache)
        else
            netForward(&self.base, board, cache);
        if (!usesTerminalHead(board)) return base_value;
        var out = self.terminal_b3;
        for (0..h2_size) |j| out += self.terminal_w3[j] * cache.a2[j];
        cache.out = out;
        return out;
    }

    pub fn forward(self: *const TailHead, board: Board) f64 {
        var cache: Cache = .{};
        return self.forwardWith(board, &cache, false);
    }

    pub fn forwardLeaf(self: *const TailHead, board: Board, cache: *Cache) f64 {
        return self.forwardWith(board, cache, true);
    }

    /// One TD(0) update. Opening/middle states deliberately return their TD error without mutating any
    /// parameter; terminal afterstates update exactly `terminal_w3` and `terminal_b3`.
    pub fn train(self: *TailHead, after: Board, next: ?Board, reward: f64, lr: f64) f64 {
        var cache: Cache = .{};
        const v = self.forwardWith(after, &cache, false);
        const target = reward + if (next) |n| self.forward(n) else 0;
        const err = target - v;
        if (usesTerminalHead(after)) {
            self.terminal_b3 -= lr * (v - target);
            for (0..h2_size) |j| self.terminal_w3[j] -= lr * (v - target) * cache.a2[j];
        }
        return err;
    }

    pub fn saveFile(self: *const TailHead, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try gpa.alloc(u8, tail_head_file_len);
        defer gpa.free(bytes);
        var w = blob.Writer.init(bytes);
        blob.writeHeader(&w, tail_head_file_magic, file_version);
        writeWeights(&w, &self.base);
        for (self.terminal_w3) |weight| w.writeF64(weight);
        w.writeF64(self.terminal_b3);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }

    pub fn loadFile(self: *TailHead, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(tail_head_file_len + 1));
        defer gpa.free(bytes);
        if (bytes.len != tail_head_file_len) return error.WrongWeightFileSize;
        var r = blob.Reader.init(bytes);
        try blob.readHeader(&r, tail_head_file_magic, file_version, .{
            .magic = error.BadWeightMagic,
            .version = error.UnsupportedWeightVersion,
            .endian = error.WrongWeightEndianness,
        });
        self.base = try readWeights(&r);
        for (&self.terminal_w3) |*weight| weight.* = try r.readF64();
        self.terminal_b3 = try r.readF64();
    }
};

/// Multi-stage TD value function: `stage_count` nets of the `Net` architecture, chosen by the afterstate's
/// empty-cell count. Search and training reach it through `Value`.
pub const Staged = struct {
    nets: [stage_count]Net,

    /// Writer form: `Staged` is `stage_count` Nets (~4 MB at the corner-head default), so it must be
    /// built in place, never returned by value.
    pub fn initInto(self: *Staged, rng: std.Random) void {
        for (&self.nets) |*net| net.* = Net.init(rng);
    }

    /// Stage of a board; afterstates with fewer empty cells use the earlier nets.
    pub fn stageOf(board: Board) usize {
        return stageOfEmpties(countEmpty(board));
    }

    /// Value of `board` from the net of its own stage.
    pub fn forward(self: *const Staged, board: Board) f64 {
        var cache: Cache = .{};
        return netForward(&self.nets[stageOf(board)], board, &cache);
    }

    /// One TD(0) step (gamma = 1, like the rest of the learner): `after` is the afterstate the move
    /// reached, `next` the afterstate of the following step (null at game over). Only the net of
    /// `after`'s stage is updated. Returns the TD error `reward + V(next) - V(after)`.
    pub fn train(self: *Staged, after: Board, next: ?Board, reward: f64, lr: f64) f64 {
        const stage = stageOf(after);
        var cache: Cache = .{};
        const v = netForward(&self.nets[stage], after, &cache);
        const target = reward + if (next) |n| self.forward(n) else 0;
        netTrain(&self.nets[stage], &cache, target, lr);
        return target - v;
    }

    pub fn saveFile(self: *const Staged, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try gpa.alloc(u8, staged_file_len);
        defer gpa.free(bytes);
        var w = blob.Writer.init(bytes);
        blob.writeHeader(&w, staged_file_magic, file_version);
        for (0..stage_count) |k| writeWeights(&w, &self.nets[k]);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }

    pub fn loadFile(self: *Staged, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(staged_file_len + 1));
        defer gpa.free(bytes);
        try self.parseStaged(bytes);
    }

    fn parseStaged(self: *Staged, bytes: []const u8) !void {
        if (bytes.len != staged_file_len) return error.WrongWeightFileSize;
        var r = blob.Reader.init(bytes);
        try blob.readHeader(&r, staged_file_magic, file_version, .{
            .magic = error.BadWeightMagic,
            .version = error.UnsupportedWeightVersion,
            .endian = error.WrongWeightEndianness,
        });
        for (0..stage_count) |k| self.nets[k] = try readWeights(&r);
    }
};

/// Dihedral symmetry: 8 cell-index permutations, rotations 0..3 then their mirrors 4..7.
/// `symmetryMap(k, cell)` is the cell that `cell` moves to under transform `k` (k = 0 is identity).
pub const symmetry_count = 8;

pub fn symmetryMap(k: usize, cell: usize) usize {
    const n = core.BoardSize;
    var r = cell / n;
    var c = cell % n;
    if (k >= 4) c = n - 1 - c;
    for (0..k % 4) |_| {
        const t = r;
        r = c;
        c = n - 1 - t;
    }
    return r * n + c;
}

/// Board under the k-th dihedral transform (pure, deterministic).
pub fn transformBoard(k: usize, board: Board) Board {
    var out: Board = undefined;
    for (0..core.BoardCellCount) |cell| {
        const to = symmetryMap(k, cell);
        out[to / core.BoardSize][to % core.BoardSize] = board[cell / core.BoardSize][cell % core.BoardSize];
    }
    return out;
}

/// Afterstate chosen by the self-play policy, with its scaled reward and the value that policy assigned
/// to `after`: `V(after)` for the 1-ply policy, the 2-ply search value of the afterstate for `deep2`.
pub const Pick = struct {
    dir: Direction,
    after: Board,
    reward: f64,
    value: f64,
};

/// One legal move drawn uniformly: the exploration half of `Options.explore`. The pick's `value` is
/// `V(after)` so the TD step and the priority buffer see the same numbers as a greedy pick.
fn randomPick(vfn: Value, state: GameState, rng: std.Random, death: bool) ?Pick {
    var picks: [4]Pick = undefined;
    var n: usize = 0;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var next = state;
        const moved = next.slideTrusted(d);
        if (!moved.changed) continue;
        var cache: Cache = undefined;
        const reward = if (death) -1 / reward_scale else rewardOf(moved.score_delta, state.board, next.board);
        picks[n] = .{ .dir = d, .after = next.board, .reward = reward, .value = valueAt(vfn, next.board, &cache) };
        n += 1;
    }
    if (n == 0) return null;
    return picks[rng.uintLessThan(usize, n)];
}

/// Best legal move by reward + V(afterstate); null when no move changes the board.
pub fn pickMove(net: *const Net, state: GameState, death: bool) ?Pick {
    return pickMoveValue(.{ .single = net }, state, death);
}

/// `pickMove` for a single or staged value function.
fn pickMoveValue(vfn: Value, state: GameState, death: bool) ?Pick {
    var best: ?Pick = null;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var next = state;
        const moved = next.slideTrusted(d);
        if (!moved.changed) continue;
        var cache: Cache = undefined;
        const reward = if (death) -1 / reward_scale else rewardOf(moved.score_delta, state.board, next.board);
        const pick: Pick = .{ .dir = d, .after = next.board, .reward = reward, .value = valueAt(vfn, next.board, &cache) };
        if (best == null or pick.reward + pick.value > best.?.reward + best.?.value) best = pick;
    }
    return best;
}

/// Value of a post-spawn board for the chance-node search: best reward + V over the legal moves (0 if none).
fn bestAfterValue(vfn: Value, board_state: GameState) f64 {
    const pick = pickMoveValue(vfn, board_state, false) orelse return 0;
    return pick.reward + pick.value;
}

/// Expectimax with one spawn of lookahead: for each move, average over spawns of the best NN afterstate value.
fn chanceMove(vfn: Value, state: GameState) ?Direction {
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
                    total += spawn.p * bestAfterValue(vfn, child);
                }
            }
        }
        const chance = if (empties == 0) bestAfterValue(vfn, moved) else total / empties;
        const value = rewardOf(result.score_delta, state.board, moved.board) + chance;
        if (best == null or value > best_value) {
            best = d;
            best_value = value;
        }
    }
    return best;
}

/// Search statistics for one move: afterstate evaluations and value-cache hits, plus the interior-node
/// lookups of the transposition table (both counters stay 0 when it is off).
pub const Stats = struct {
    leaves: u64 = 0,
    hits: u64 = 0,
    node_probes: u64 = 0,
    node_hits: u64 = 0,
    chance_nodes: u64 = 0,
    branches: u64 = 0,
    value_nodes: u64 = 0,
    rerank_checks: u64 = 0,
    rerank_changes: u64 = 0,
};

/// Default seed of the per-chance-node spawn sampler. Any fixed value does; it only has to make a sampled
/// run reproducible, so an A/B on the same spawn tape sees only the policy difference.
pub const default_sample_seed: u64 = 0x9e3779b97f4a7c15;

/// Depth one search runs at: `ply` own moves deep, dropping spawn branches under path probability
/// `cutoff` (`0` keeps every branch) and dropping the lowest-probability branches up to a share
/// `mass_cutoff` of each chance node's mass (`0` keeps every branch). Part of the value-cache key,
/// because a phase game asks for the same board at two depths.
pub const Depth = struct {
    ply: u8 = 0,
    root_topk: usize = 0,
    cutoff: f64 = 0,
    mass_cutoff: f64 = 0,
    risk_weight: f64 = 0,
    /// Score value subtracted from every leaf whose highest tile is not in a corner (#379), in the
    /// net's own units (score deltas over `reward_scale`, so `1` = 1000 points of one-move score).
    /// `0` leaves every pre-#379 tree exactly as it was.
    corner_weight: f64 = 0,
    /// When the root's best and second move are this close (#383), score just those two one ply deeper
    /// and keep the larger. In the net's own units, so `1` = 1000 points: the hinge survey measured a
    /// 5,700-16,600 point per-sample spread at the tail, which is why `#188`'s 0.05 margin fired on
    /// every move. `0` (the default) keeps the plain argmax and every pre-#383 tree.
    pad_margin: f64 = 0,
    /// Average every leaf with the net's value of the transposed board (#359). V(s) = V(s^T) is an
    /// exact symmetry, and the transpose (k = 7 in `symmetryMap`) is the only non-trivial transform
    /// that keeps the largest tile in its corner, so unlike the 8-way average (#178) it cannot mix
    /// two policies' values. Costs one extra forward pass per leaf; `false` (the default) is the
    /// single pass, bit for bit as before.
    transpose_leaf: bool = false,
    /// Added to every leaf of a board with at most two empty cells, per adjacent pair of tiles that
    /// are equal or one double of the other (#152). A saturated board lives on its ladder: the dumps
    /// of the shipped policy show the big tiles sitting next to strangers while the value says
    /// nothing, so the pair count prices the structure V is blind to. `0` keeps every pre-#152 tree.
    tail_weight: f64 = 0,
    omit_leaf_reward: bool = false,
    /// Multiply every leaf's value by this (#501): the net prices the 1-ply greedy continuation, the
    /// search continues with 2-ply play (which lives 2-3x longer), so a value above 1 restores the
    /// trade-off between an immediate reward and the future the leaf represents. 1 = off.
    leaf_scale: f64 = 1.0,
    recover_cut_branches: bool = false,
    /// Pass true path probability (branch probability including /empties) to child nodes instead of
    /// the unnormalized spawn-probability product. Only meaningful with a nonzero cutoff; opt-in.
    normalize_cprob: bool = false,
    /// At most this many spawn branches per chance node, drawn by weighted sampling without replacement.
    /// `0` (the default) keeps every branch.
    sample: usize = 0,
    /// The seed of that sampler. Same board, depth and seed give the same spawns, so a re-search (or the
    /// interior-node table) is consistent with a fresh one.
    sample_seed: u64 = default_sample_seed,
    /// The shallowest chance node the sample applies to. `1` samples every spawn layer; `2` keeps the layer
    /// directly above the leaves at full width, so the spawn that decides whether the last move survives is
    /// never thinned.
    sample_min_depth: u8 = 1,
    /// Number of uniformly sampled empty cells, each with both spawn tiles; 0 disables it.
    stratified_cells: usize = 0,
};

/// A completed search node: its value and whether that value is a direct leaf. The node table
/// stores both, because the parent of a direct leaf omits that move's reward.
const SearchResult = struct { value: f64 = 0, direct_leaf: bool = false };

/// Key depth of the 1-ply lookups (`get` / `getValue`, e.g. the `nnmcts` rollouts), which never search.
pub const leaf_depth: Depth = .{};

/// Bounded transposition table for afterstate values, direct-mapped and deterministic.
/// shortcut: 2^16 slots (1 MiB) keyed by the board hash and the search depth; a collision drops the
/// entry (a miss, never a wrong value), so the table only changes speed, not the chosen move.
pub const ValueCache = struct {
    /// 2^16 slots (1 MiB) on every target. The 8K-entry version already overflowed the 1 MiB wasm
    /// stack, so the wasm path takes the table from `sharedValueCache()` (thread-local) instead of a local.
    pub const capacity = if (@import("builtin").target.os.tag == .freestanding) (1 << 17) else (1 << 16);
    const empty_key = std.math.maxInt(u64);
    const Entry = struct { key: u64 = empty_key, value: f64 = 0 };
    entries: [capacity]Entry = @splat(.{}),

    /// Drops every entry. `getValue` keys on the board contents alone, so a table filled by an older
    /// weight snapshot silently answers for the current one: anything that prices a board *between*
    /// weight updates (every teacher label, / ) has to start from an empty table.
    pub fn clear(self: *ValueCache) void {
        // Per-entry loop, not array `@splat`: assigning a 65,536-slot array literal lets LLVM emit
        // a 1 MiB constant array for `memcpy`, which lands in the wasm data section.
        for (&self.entries) |*entry| entry.* = .{};
    }

    /// Cache key: the board as eight u64 words, folded by four multiply-xor-rotate rounds.
    /// The sixteen-cell FNV chain costs roughly ten nanoseconds of dependent multiplies and this
    /// table is probed once per value node -- six thousand times per move -- so the cheap fold is
    /// what the cache uses. Quality only decides how often a slot collides (a miss, never a wrong
    /// value), and eight words folded this way spread far better than the ~900 live entries need.
    fn keyOf(board: Board) u64 {
        const words: [8]u64 = @bitCast(board);
        // Four independent products first, then two, then one: the same number of multiplies as a
        // serial chain but only three dependency steps instead of eight, and this runs six thousand
        // times a move.
        const a = (words[0] *% 0xff51afd7ed558ccd) ^ (words[1] *% 0xc4ceb9fe1a85ec53);
        const b = (words[2] *% 0x9e3779b97f4a7c15) ^ (words[3] *% 0xbf58476d1ce4e5b9);
        const c = (words[4] *% 0x94d049bb133111eb) ^ (words[5] *% 0xd6e8feb86659fd93);
        const d = (words[6] *% 0xa0761d6478bd642f) ^ (words[7] *% 0xe7037ed1a0b428db);
        var h = ((a ^ b) *% 0x8ebc6af09c88c6e3) ^ ((c ^ d) *% 0x589965cc75374cc3);
        h ^= h >> 32;
        return h *% 0xff51afd7ed558ccd;
    }

    /// The spawn sampler's seed: the sixteen-cell FNV chain. Unlike `keyOf` this one is **policy** --
    /// it decides which of a chance node's branches the search keeps, so changing it changes the move
    /// the solver plays (measured: 148,112 -> 120,992 on the golden game). It is needed once per
    /// chance node, a hundred and thirty times a move, so its cost does not matter.
    fn keyOfPolicy(board: Board) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (board) |row| for (row) |value| {
            h = (h ^ @as(u64, value)) *% 0x100000001b3;
        };
        return h;
    }

    /// `keyOf` mixed with the search depth. The stored value is the depth-free leaf value
    /// today, but a phase game asks for one board at 2-ply and at 3-ply: without the depth in the key
    /// one entry would stand in for the other, and any depth-dependent leaf or backup would then be
    /// silently wrong. Both fields are mixed here, so the table keeps one key space.
    fn keyOfDepth(board: Board, depth: Depth) u64 {
        var h = keyOf(board);
        h = (h ^ @as(u64, depth.ply)) *% 0x100000001b3;
        h = (h ^ @as(u64, @bitCast(depth.cutoff))) *% 0x100000001b3;
        // the mass cut changes the value too, so it is part of the key as well; a zero mass
        // cut does not mix, which keeps every pre-#182 key (and the recorded golden values) as is.
        // The spawn sample stays out on purpose: a leaf is the net's exact V whatever the sample
        // size, and this table holds leaves only. Sampled interior values live in the per-search node
        // table, which is cleared before every top-level search, so its config cannot leak across runs.
        if (depth.mass_cutoff != 0) h = (h ^ @as(u64, @bitCast(depth.mass_cutoff))) *% 0x100000001b3;
        // The corner term changes the leaf value too, so it earns its own key; a zero weight does not
        // mix, which keeps every pre-#379 key (and the recorded golden values) as is.
        if (depth.corner_weight != 0) h = (h ^ @as(u64, @bitCast(depth.corner_weight))) *% 0x100000001b3;
        // Same for the tail term: a zero weight keeps every pre-#152 key (and golden value) as is.
        if (depth.tail_weight != 0) h = (h ^ @as(u64, @bitCast(depth.tail_weight))) *% 0x100000001b3;
        // A transpose-averaged leaf is a different value (#359); the flag mixes a constant so every
        // pre-#359 key stays as is.
        if (!depth.transpose_leaf) return h;
        return (h ^ 0x9e3779b97f4a7c15) *% 0x100000001b3;
    }

    /// `keyOfDepth` mixed with the leaf flag. The false case keeps the old key bit for bit, so a
    /// cache behaves exactly as before; the true case is a bijection of the key, which adds no new
    /// collision risk (a collision would be a miss, never a wrong value).
    fn keyOfDepthSym(board: Board, depth: Depth, sym_leaf: bool) u64 {
        const key = keyOfDepth(board, depth);
        if (key == empty_key or !sym_leaf) return key;
        return (key ^ 1) *% 0x100000001b3;
    }

    /// `forward(net, board)` with memoization; `stats` counts leaf evaluations and hits.
    pub fn get(self: *ValueCache, net: *const Net, board: Board, stats: *Stats) f64 {
        return self.getValue(.{ .single = net }, board, stats);
    }

    /// `get` for a single or staged value function.
    pub fn getValue(self: *ValueCache, vfn: Value, board: Board, stats: *Stats) f64 {
        return self.getValueAtDepth(vfn, board, leaf_depth, stats);
    }

    /// `getValue` for one search depth: the same board at another (ply, cutoff) is another entry.
    pub fn getValueAtDepth(self: *ValueCache, vfn: Value, board: Board, depth: Depth, stats: *Stats) f64 {
        return self.getValueAtDepthSym(vfn, board, depth, false, stats);
    }

    /// `getValueAtDepth` with the leaf flag: a symmetrically averaged leaf is another value, so
    /// it gets its own key instead of sharing the entry of the single-forward one.
    pub inline fn getValueAtDepthSym(self: *ValueCache, vfn: Value, board: Board, depth: Depth, sym_leaf: bool, stats: *Stats) f64 {
        const key = keyOfDepthSym(board, depth, sym_leaf);
        if (key == empty_key) return leafValueSym(vfn, board, sym_leaf, depth.transpose_leaf, depth.corner_weight, depth.tail_weight, stats);
        const slot: usize = @intCast(key & (capacity - 1));
        if (self.entries[slot].key == key) {
            stats.hits += 1;
            return self.entries[slot].value;
        }
        return self.leafMiss(vfn, board, slot, key, sym_leaf, depth.transpose_leaf, depth.corner_weight, depth.tail_weight, stats);
    }

    /// Pure V(board) leaf lookup for single-board leaves: the leaf forward does not depend on root
    /// ply or cutoff, so 2-ply and 4-ply phases of one game share entries and the key needs no depth mix.
    pub inline fn getLeaf(self: *ValueCache, vfn: Value, board: Board, transpose_leaf: bool, corner_weight: f64, tail_weight: f64, stats: *Stats) f64 {
        var key = keyOf(board);
        if (transpose_leaf) key = (key ^ 0x9e3779b97f4a7c15) *% 0x100000001b3;
        if (corner_weight != 0 or tail_weight != 0) {
            key = ((key ^ @as(u64, @bitCast(corner_weight))) *% 0x9e3779b97f4a7c15 ^ @as(u64, @bitCast(tail_weight))) *% 0xbf58476d1ce4e5b9;
        }
        if (key == empty_key or key == 0) return leafValueSym(vfn, board, false, transpose_leaf, corner_weight, tail_weight, stats);
        const slot: usize = @intCast(key & (capacity - 1));
        if (self.entries[slot].key == key) {
            stats.hits += 1;
            return self.entries[slot].value;
        }
        return self.leafMiss(vfn, board, slot, key, false, transpose_leaf, corner_weight, tail_weight, stats);
    }

    /// The miss half of `getValueAtDepthSym`, kept out of line so the hot probe inlines into the
    /// search without dragging the forward pass along with it.
    fn leafMiss(self: *ValueCache, vfn: Value, board: Board, slot: usize, key: u64, sym_leaf: bool, transpose_leaf: bool, corner_weight: f64, tail_weight: f64, stats: *Stats) f64 {
        const value_ = leafValueSym(vfn, board, sym_leaf, transpose_leaf, corner_weight, tail_weight, stats);
        self.entries[slot] = .{ .key = key, .value = value_ };
        return value_;
    }
};

/// The leaf: `sym_leaf = false` is the single forward pass as before; `true` averages the value
/// over the 8 dihedral transforms (`symmetryMap`), so one leaf costs `symmetry_count` forward passes
/// instead of one.
fn leafValueSym(vfn: Value, board: Board, sym_leaf: bool, transpose_leaf: bool, corner_weight: f64, tail_weight: f64, stats: *Stats) f64 {
    // `= .{}` zeroes the whole 2.3 KiB `Cache` on every leaf -- ~900 times per move -- although each
    // field is written before it is read (`forwardImpl` fills rows, z1, a1 and out). `undefined` is
    // therefore just as safe and costs nothing.
    var cache: Cache = undefined;
    stats.leaves += 1;
    const value = blk: {
        if (sym_leaf) {
            var total: f64 = 0;
            for (0..symmetry_count) |k| total += leafValueFast(vfn, transformBoard(k, board), &cache);
            break :blk total / @as(f64, @floatFromInt(symmetry_count));
        }
        // #359: the transpose only — the one transform that keeps the corner tile in place, so the
        // average cannot blend the value of a policy that builds toward another corner (#2034).
        if (transpose_leaf) {
            const a = leafValueFast(vfn, board, &cache);
            break :blk (a + leafValueFast(vfn, transformBoard(7, board), &cache)) / 2;
        }
        break :blk leafValueFast(vfn, board, &cache);
    };
    // Both terms are diagonal-invariant, so they are applied after the averaging (#379, #152).
    var total = value;
    if (corner_weight != 0 and !maxTileHoldsCorner(board)) total -= corner_weight;
    if (tail_weight != 0 and emptyCells(board) <= tail_empty_limit) {
        total += tail_weight * @as(f64, @floatFromInt(ladderPairs(board)));
    }
    return total;
}

/// A leaf scores its ladder only when the board is this tight. With more room every move has slack
/// and the pair count would reward clumping exactly where the net is already strong.
const tail_empty_limit: u32 = 2;

/// Adjacent pairs of tiles that are equal (a merge now) or one double of the other (a merge one
/// build away): the reserve a saturated board survives on.
fn ladderPairs(board: Board) u32 {
    var n: u32 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            const cell = board[r][c];
            if (cell == 0) continue;
            if (c + 1 < core.BoardSize) n += pairOf(cell, board[r][c + 1]);
            if (r + 1 < core.BoardSize) n += pairOf(cell, board[r + 1][c]);
        }
    }
    return n;
}

fn pairOf(a: core.Tile, b: core.Tile) u32 {
    if (a == 0 or b == 0) return 0;
    const lo = @min(a, b);
    const hi = @max(a, b);
    return if (lo == hi or hi == lo * 2) 1 else 0;
}

/// Empty cells: the room left to absorb a spawn.
fn emptyCells(board: Board) u32 {
    var n: u32 = 0;
    for (board) |row| {
        for (row) |cell| {
            if (cell == 0) n += 1;
        }
    }
    return n;
}

/// True when a cell holding the board's highest tile sits in one of the four corners. A game is
/// usually lost by letting the biggest tile wander out of its corner, so the corner rows (#379) price
/// exactly that state instead of trusting the net to have learned it.
fn maxTileHoldsCorner(board: Board) bool {
    var max_tile: u32 = 0;
    for (board) |row| {
        for (row) |tile| max_tile = @max(max_tile, tile);
    }
    if (max_tile == 0) return true;
    const size = core.BoardSize;
    for ([_]usize{ 0, size - 1, core.BoardCellCount - size, core.BoardCellCount - 1 }) |c| {
        if (board[c / size][c % size] == max_tile) return true;
    }
    return false;
}

/// The single-forward leaf, delegated to `forwardLeaf` (always the f64x4 second layer): a leaf is
/// evaluated millions of times per game. Training keeps calling `forward`, so the shipped weights
/// still reproduce bit-for-bit from the scalar recipe; only the search's arithmetic order changes.
fn leafValueFast(vfn: Value, board: Board, cache: *Cache) f64 {
    return switch (vfn) {
        .single => |net| forwardLeaf(net, board, cache),
        .tail_head => |tail| tail.forwardLeaf(board, cache),
        .f32 => |net| forwardLeafF32(net, board, cache),
        .tail_head32 => |tail| tail.forwardLeaf(board, cache),
        .pair => |p| 0.5 * (forwardLeaf(p.a, board, &pair_cache_a) + forwardLeaf(p.b, board, &pair_cache_b)),
        .pair32 => |p| 0.5 * (forwardLeafF32(p.a, board, &pair_cache_a) + forwardLeafF32(p.b, board, &pair_cache_b)),
        .ens32 => |e| blk: {
            var sum: f64 = 0;
            for (e.nets) |n| sum += forwardLeafF32(n, board, cache);
            break :blk sum / @as(f64, @floatFromInt(e.nets.len));
        },
        .hook => |h| h.func(h.ctx, board),
        else => valueAt(vfn, board, cache),
    };
}

/// Per-thread cache reused across moves. A value is a pure function of the board and
/// the net, so a warm cache can only change speed, never the chosen move; there is no shared
/// mutable state because each thread keeps its own workspace.
threadlocal var move_cache: ValueCache = .{};
/// Wasm instances are single-threaded; non-TLS `undefined` storage lands in BSS without
/// a thread-local template copying megabytes of initial bytes into the wasm data section.
var wasm_move_cache: ValueCache = undefined;
var wasm_move_cache_ready: bool = false;

/// The calling thread's reusable cache, e.g. for policies that keep their own search loops.
pub fn sharedValueCache() *ValueCache {
    if (@import("builtin").target.os.tag == .freestanding) {
        if (!wasm_move_cache_ready) {
            wasm_move_cache.clear();
            wasm_move_cache_ready = true;
        }
        return &wasm_move_cache;
    }
    return &move_cache;
}

/// Bounded transposition table for the completed interior nodes of one search, direct-mapped
/// and deterministic like `ValueCache`. A node is identified by its exact board fingerprint, whether
/// it is a `value` or a `chance` node, its remaining depth, and the path probability where that
/// probability can still change the result. The full fingerprint is compared on a probe, so a slot
/// collision is a miss and never returns another position's value.
///
/// It is cleared at the start of every top-level search: the key does not carry the net, the cutoffs
/// or `risk_weight`, and a table surviving a weight update would price boards with the old net. Within
/// one search those settings are fixed, and the key's remaining depth keeps a shallower backup from
/// answering a deeper node (iterations may share nodes that really are at the same remaining depth).
pub const NodeCache = struct {
    /// 2^15 slots of 16 B (512 KiB) on native, 2^14 (256 KiB) on wasm. Thread-local, BSS zero-init.
    pub const capacity = if (@import("builtin").target.os.tag == .freestanding) (1 << 14) else (1 << 15);
    const mask63: u64 = 0x7fffffffffffffff;
    const leaf_bit: u64 = 0x8000000000000000;
    const NodeKind = enum(u8) { value, chance };
    pub const Entry = struct { key: u64 = 0, value: f64 = 0 };
    entries: [capacity]Entry = @splat(.{}),

    pub fn clear(self: *NodeCache) void {
        @memset(&self.entries, .{});
    }

    fn cprobRelevant(kind: NodeKind, depth: u8) bool {
        return switch (kind) {
            .value => depth > 2,
            .chance => depth > 1,
        };
    }

    fn slotOfTag(tag: u64) usize {
        return @intCast(tag & (capacity - 1));
    }

    fn get(self: *const NodeCache, tag: u64, stats: *Stats) ?SearchResult {
        stats.node_probes += 1;
        const entry = self.entries[slotOfTag(tag)];
        if ((entry.key & mask63) != tag or tag == 0) return null;
        stats.node_hits += 1;
        return .{ .value = entry.value, .direct_leaf = (entry.key & leaf_bit) != 0 };
    }

    fn put(self: *NodeCache, tag: u64, result: SearchResult) void {
        if (tag == 0) return;
        self.entries[slotOfTag(tag)] = .{
            .key = tag | (if (result.direct_leaf) leaf_bit else 0),
            .value = result.value,
        };
    }
};

/// Zobrist keys for 16 cells x 32 tile exponents: 4 KiB in L1, 16 independent XORs (no serial FNV chain).
const node_zobrist = blk: {
    @setEvalBranchQuota(100000);
    var table: [core.BoardCellCount * 32]u64 = undefined;
    var state: u64 = 0x9e3779b97f4a7c15;
    for (&table) |*entry| {
        state +%= 0x9e3779b97f4a7c15;
        var z = state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        entry.* = z ^ (z >> 31);
    }
    break :blk table;
};

/// Per-thread interior-node table reused by the opt-in search. The search clears it, so
/// a warm table changes speed only and can never answer across a weight update.
threadlocal var node_cache: NodeCache = .{};
/// Same reason as `wasm_move_cache`: plain BSS instead of a wasm thread-local template.
var wasm_node_cache: NodeCache = undefined;
var wasm_node_cache_ready: bool = false;

/// The calling thread's reusable interior-node table. Wasm's first call clears the table so
/// no probe reads uninitialised slots before the search's own clear.
pub fn sharedNodeCache() *NodeCache {
    if (@import("builtin").target.os.tag == .freestanding) {
        if (!wasm_node_cache_ready) {
            wasm_node_cache.clear();
            wasm_node_cache_ready = true;
        }
        return &wasm_node_cache;
    }
    return &node_cache;
}

/// shortcut: branch probability cut for `deep3`, the same idea as `solver.zig`'s
/// `prob_cutoff` at a coarser scale. A 4 under a 4 is already ~1e-3 of the path at the second spawn
/// layer, so 1e-2 drops those subtrees (about 10% of a node's mass, renormalized away) while the
/// last spawn layer next to the leaves stays full width. Raise it for speed, lower it for accuracy,
/// 0 disables the cut (that is `.deep`).
pub const deep3_cutoff: f64 = 1e-2;

/// The two spawns of one empty cell, with their probabilities.
const spawn_tiles = [_]struct { value: core.Tile, p: f64 }{ .{ .value = 2, .p = 0.9 }, .{ .value = 4, .p = 0.1 } };

/// One spawn branch of a chance node: where the tile lands, what it is, and its probability
/// `cprob * spawn.p`. Collected in board order, which is also the tie-break of the mass cut.
const ChanceBranch = struct {
    r: usize,
    c: usize,
    tile: core.Tile,
    p: f64,
    /// `p / empties`, the fixed-cut comparison, and `spawnP / empties`, the branch's normalised
    /// probability: computed once per branch instead of per use.
    rel: f64 = 0,
    prob: f64 = 0,
};

fn spawnProbability(tile: core.Tile) f64 {
    for (spawn_tiles) |spawn| if (spawn.value == tile) return spawn.p;
    unreachable;
}

/// The cutoff fallback keeps a cut branch's board and drops exactly one own-move layer.
fn spawnBranchDepth(depth: u8, cut: bool, recover_cut_branches: bool) u8 {
    return if (cut and recover_cut_branches and depth > 1) depth - 1 else depth;
}

/// Expected value over a complete chance node, with each branch's local probability as its weight.
fn weightedChanceValue(values: []const f64, probabilities: []const f64) f64 {
    std.debug.assert(values.len == probabilities.len);
    var total: f64 = 0;
    for (values, probabilities) |value, probability| total += value * probability;
    return total;
}

/// A full board's worth of branches: at most one spawn pair per cell.
const max_chance_branches = core.BoardSize * core.BoardSize * spawn_tiles.len;

/// The tail of the downside-risk mix: a chance node's CVaR is the probability-weighted mean
/// of its branches below this lower quantile of the node's mass.
const risk_alpha: f64 = 0.25;

/// The CVaR of one chance node: the probability-weighted mean of the branches below the node's
/// lower `alpha` quantile, so a node that is mostly good but sometimes ruinous scores worse than one
/// that is always equally good. `values` and `probs` are the kept branches of the node in board order;
/// ties keep that order, so the result is deterministic and the search stays tie-break stable.
/// The smallest branch is always in the tail, even when it alone carries more than `alpha` of the mass,
/// so the tail is never empty and `alpha <= 1` always describes a whole branch.
fn downsideRisk(values: []const f64, probs: []const f64, alpha: f64) f64 {
    std.debug.assert(values.len == probs.len and values.len > 0);
    // insertion sort of the indices by value, stable: the board-order tie-break of the mass cut
    var order: [max_chance_branches]usize = undefined;
    for (0..values.len) |i| {
        var j = i;
        while (j > 0 and values[order[j - 1]] > values[i]) : (j -= 1) order[j] = order[j - 1];
        order[j] = i;
    }
    var all_p: f64 = 0;
    for (probs) |p| all_p += p;
    const tail_mass = alpha * all_p;
    var tail_p: f64 = 0;
    var tail_v: f64 = 0;
    for (order[0..values.len]) |i| {
        // the first branch is always taken; after that the tail stops before the branch that would
        // cross the quantile, so the mean is over branches that are wholly below it
        if (tail_p > 0 and tail_p + probs[i] > tail_mass) break;
        tail_v += values[i] * probs[i];
        tail_p += probs[i];
    }
    return tail_v / tail_p;
}

/// The score of a chance node: its probability-weighted `mean` moved toward the node's CVaR by
/// `risk_weight` (`0` = the plain mean, the pre-#187 value, with no tail work at all; `1` = CVaR
/// alone). Because the tail mean of the lowest branches never exceeds the mean over all of them,
/// `risk_weight` in `0..1` only ever lowers a node's score and never reorders it above its own mean.
fn riskScore(mean: f64, values: []const f64, probs: []const f64, risk_weight: f64) f64 {
    if (risk_weight == 0) return mean;
    return (1 - risk_weight) * mean + risk_weight * downsideRisk(values, probs, risk_alpha);
}

/// Marks the branches `mass_cutoff` drops and returns the share of the node's mass they carry:
/// the lowest `p` first, dropped while their cumulative share stays within `mass_cutoff`; a branch that
/// would push it over stays. Equal probabilities keep `branches` order, and the heaviest branch is never
/// dropped, so `mass_cutoff` below 1 always keeps at least one branch. `0` (and the full-width
/// spelling 1) drops nothing.
fn massCutMask(branches: []const ChanceBranch, mass_cutoff: f64, dropped: *[max_chance_branches]bool) f64 {
    if (mass_cutoff <= 0 or mass_cutoff >= full_width_cutoff or branches.len < 2) return 0;
    var all_p: f64 = 0;
    for (branches) |b| all_p += b.p;
    const limit = mass_cutoff * all_p;
    // insertion sort of the indices by `p`, stable, so equal probabilities stay in board order
    var order: [max_chance_branches]usize = undefined;
    for (0..branches.len) |i| {
        var j = i;
        while (j > 0 and branches[order[j - 1]].p > branches[i].p) : (j -= 1) order[j] = order[j - 1];
        order[j] = i;
    }
    var dropped_p: f64 = 0;
    for (order[0..branches.len]) |i| {
        if (dropped_p + branches[i].p > limit) break;
        dropped[i] = true;
        dropped_p += branches[i].p;
    }
    return dropped_p / all_p;
}

/// a deterministic uniform in (0, 1) for one branch of one chance node. The node's board hash,
/// depth and the branch's index in board order are hashed with the run seed, so the same node under
/// the same seed always proposes the same spawns. `cprob` is deliberately not an input: it scales
/// every branch weight of a node equally, which leaves a weighted sample unchanged.
fn sampleUniform(seed: u64, board_hash: u64, depth: u8, index: usize) f64 {
    var h = seed ^ board_hash;
    h ^= @as(u64, depth) *% 0x9e3779b97f4a7c15;
    h +%= @as(u64, @intCast(index)) *% 0x165667b19e3779f9;
    // splitmix64 finalizer
    h ^= h >> 30;
    h *%= 0xbf58476d1ce4e5b9;
    h ^= h >> 27;
    h *%= 0x94d049bb133111eb;
    h ^= h >> 31;
    // 53 random bits, shifted off both ends so the result is never exactly 0 (log would be -inf) or 1
    return (@as(f64, @floatFromInt(h >> 11)) + 0.5) / 9007199254740992.0;
}

/// marks all but `keep` branches of one chance node as dropped, choosing them by weighted
/// sampling without replacement (Efraimidis-Spirakis: keep the largest `u^(1/p)`, equivalently the
/// smallest `-ln(u)/p`). Probabilities are the same `cprob * spawn.p` the full enumeration averages
/// with, but renormalizing over the kept mass does not in general preserve the 2/4 ratio or give an
/// unbiased estimate. The stratified sampler below separately retains both tiles in sampled cells.
/// Every key depends only on the node identity and the branch index, so the choice is deterministic
/// for a seed. `keep` at or above the branch count drops nothing, and branches already dropped by the
/// mass cut are never brought back.
fn sampleMask(branches: []const ChanceBranch, keep: usize, seed: u64, board_hash: u64, depth: u8, dropped: *[max_chance_branches]bool) void {
    if (keep == 0) return;
    var available: usize = 0;
    for (branches, 0..) |_, i| {
        if (!dropped[i]) available += 1;
    }
    if (keep >= available) return;
    var keys: [max_chance_branches]f64 = undefined;
    var taken: [max_chance_branches]bool = @splat(false);
    for (branches, 0..) |branch, i| {
        keys[i] = if (dropped[i]) std.math.inf(f64) else -@log(sampleUniform(seed, board_hash, depth, i)) / branch.p;
    }
    for (0..keep) |_| {
        var best: ?usize = null;
        for (branches, 0..) |_, i| {
            if (taken[i] or dropped[i]) continue;
            if (best == null or keys[i] < keys[best.?]) best = i;
        }
        taken[best.?] = true;
    }
    for (branches, 0..) |_, i| {
        if (!taken[i]) dropped[i] = true;
    }
}

/// Uniformly sample cells without replacement, keeping both spawn values for each selected cell.
/// Branches are generated in cell order, 2 followed by 4. Their original probabilities then give
/// 0.9 * mean(V2) + 0.1 * mean(V4); fixed child values have an unbiased expectation over seeds.
fn stratifiedMask(branches: []const ChanceBranch, keep: usize, seed: u64, hash: u64, depth: u8, dropped: *[max_chance_branches]bool) void {
    const cells = branches.len / 2;
    if (keep == 0 or keep >= cells) return;
    var taken: [core.BoardSize * core.BoardSize]bool = @splat(false);
    for (0..keep) |_| {
        var best: ?usize = null;
        for (0..cells) |i| {
            if (taken[i]) continue;
            if (best == null or sampleUniform(seed, hash, depth, i) < sampleUniform(seed, hash, depth, best.?)) best = i;
        }
        taken[best.?] = true;
    }
    for (0..cells) |i| {
        dropped[2 * i] = !taken[i];
        dropped[2 * i + 1] = !taken[i];
    }
}

/// Depth-limited expectimax: our moves and every spawn (2 at 0.9, 4 at 0.1), no RNG.
/// The caller owns the value cache so a game can reuse one workspace for all of its moves.
/// Root downgrade (#436): write the board a tile at or above this size would leave into the region the
/// shipped net was trained on, then search that board and play the direction it picks. `0` (the default)
/// searches the real board, so every existing run is unchanged; `GAME2048_DOWNGRADE=16384` halves every
/// 16384+ tile at the root, and a board whose largest tile is smaller is searched as is.
pub var downgrade_threshold: core.Tile = 0;

/// Halve every tile at or above `threshold` (exponent − 1). Equal tiles stay equal and a tile that can
/// merge still can, so the legal moves and the merge structure of the original board are unchanged.
pub fn downgradeBoard(board: Board, threshold: core.Tile) Board {
    if (threshold == 0) return board;
    const set = std.math.log2_int(core.Tile, threshold);
    var out = board;
    for (&out) |*row| for (row) |*cell| {
        if (cell.* >= threshold) cell.* >>= 1;
    };
    _ = set;
    return out;
}

pub const Search = struct {
    vfn: Value,
    cache: *ValueCache,
    /// Optional interior-node table; null (the default) searches exactly as before.
    nodes: ?*NodeCache = null,
    stats: Stats = .{},
    /// Spawn branches under this path probability are dropped; 0 searches every branch (`.deep`).
    cutoff: f64 = 0,
    /// Chance nodes may drop their lowest-probability branches while the dropped share of the node's
    /// mass stays within this value; 0 searches every branch, as `cutoff = 0` did.
    mass_cutoff: f64 = 0,
    /// : how far a chance node's score moves from its mean toward its CVaR. `0` (the default)
    /// returns `total / mass` exactly as before, bit for bit; `1` scores the node by its CVaR alone.
    /// Only the aggregation at chance nodes changes, never a leaf, so it is not part of the cache key.
    risk_weight: f64 = 0,
    /// Score value subtracted from a leaf whose highest tile is not in a corner (#379). Unlike
    /// `risk_weight` it changes the leaf itself, so it is part of the leaf cache key.
    corner_weight: f64 = 0,
    /// Per adjacent equal-or-double pair added to a leaf of a saturated board (#152); part of the key.
    tail_weight: f64 = 0,
    /// Deepen only the best two root moves when they are within this value gap (#383). Not part of any
    /// cache key: it changes which depths the root asks for, never what a leaf is worth.
    pad_margin: f64 = 0,
    /// Own-move plies this whole search runs at; with `cutoff` it keys every leaf lookup.
    ply: u8 = 0,
    root_topk: usize = 0,
    node_ctx: u64 = 0,
    node_ctx_ready: bool = false,
    /// : omit the reward of a move whose following chance node resolves directly to a leaf.
    omit_leaf_reward: bool = false,
    /// Scale applied to every leaf's value (#501); 1 is the plain value.
    leaf_scale: f64 = 1.0,
    /// : evaluate cutoff spawn children one own-move layer shallower instead of dropping their mass.
    recover_cut_branches: bool = false,
    /// : propagate true path probability to children (affects probability cutoff decisions only).
    normalize_cprob: bool = false,
    /// : average every leaf over the 8 dihedral transforms instead of one forward pass.
    sym_leaf: bool = false,
    /// : average every leaf with the transposed board's value (#359).
    transpose_leaf: bool = false,
    /// : at most this many spawn branches per chance node (0 keeps every branch). The draw is a
    /// pure function of the node's board, its depth and `sample_seed`, so the search still never
    /// touches the game's spawn RNG.
    sample: usize = 0,
    sample_seed: u64 = default_sample_seed,
    /// : chance nodes shallower than this keep every branch (see `Depth.sample_min_depth`).
    sample_min_depth: u8 = 1,
    stratified_cells: usize = 0,
    /// : `leaf` calls this search may still make (cache hits count too). Unbounded by default, so
    /// every pre-#183 tree is searched exactly as before; the iterative deepening sets it per iteration.
    nodes_left: usize = std.math.maxInt(usize),
    /// : a `leaf` found `nodes_left == 0`. The tree above it is incomplete, so its value is
    /// meaningless and whoever set the budget throws the whole iteration away.
    out_of_budget: bool = false,

    /// `cache.getValue` at this search's depth: one entry per (board, ply, cutoff, sym_leaf).
    inline fn leaf(self: *Search, board: Board) f64 {
        if (self.nodes_left == 0) {
            self.out_of_budget = true;
            return 0;
        }
        self.nodes_left -= 1;
        const v = if (!self.sym_leaf)
            self.cache.getLeaf(self.vfn, board, self.transpose_leaf, self.corner_weight, self.tail_weight, &self.stats)
        else
            self.cache.getValueAtDepthSym(self.vfn, board, .{
                .ply = self.ply,
                .cutoff = self.cutoff,
                .mass_cutoff = self.mass_cutoff,
                .corner_weight = self.corner_weight,
                .tail_weight = self.tail_weight,
                .transpose_leaf = self.transpose_leaf,
            }, true, &self.stats);
        return if (self.leaf_scale == 1) v else v * self.leaf_scale;
    }

    /// Completed-node lookup in the table; null when this search has no table or the slot holds
    /// another node. The counters stay at 0 without a table, so every pre-#263 search is unchanged.
    inline fn nodeContext(self: *Search) u64 {
        if (self.node_ctx_ready) return self.node_ctx;
        self.node_ctx = self.computeNodeContext();
        self.node_ctx_ready = true;
        return self.node_ctx;
    }

    fn computeNodeContext(self: *const Search) u64 {
        var h: u64 = (@as(u64, @bitCast(self.cutoff)) *% 0x9e3779b97f4a7c15) ^ @as(u64, self.ply);
        h = (h ^ @as(u64, @bitCast(self.mass_cutoff))) *% 0xbf58476d1ce4e5b9;
        var flags: u64 = 0;
        if (self.omit_leaf_reward) flags |= 1;
        if (self.recover_cut_branches) flags |= 2;
        if (self.sym_leaf) flags |= 4;
        if (self.transpose_leaf) flags |= 8;
        if (self.normalize_cprob) flags |= 16;
        h = (h ^ (flags << 12)) *% 0x94d049bb133111eb;
        h = (h ^ @as(u64, @bitCast(self.leaf_scale)) ^ (@as(u64, @bitCast(self.risk_weight)) << 7)) *% 0x517cc1b727220a95;
        if (self.corner_weight != 0 or self.tail_weight != 0) {
            h = (h ^ @as(u64, @bitCast(self.corner_weight)) ^ (@as(u64, @bitCast(self.tail_weight)) *% 0x9e3779b9)) *% 0x94d049bb133111eb;
        }
        if (self.sample != 0 or self.stratified_cells != 0) {
            h = (h ^ @as(u64, self.sample) ^ (self.sample_seed *% 0x9e3779b1) ^ @as(u64, self.sample_min_depth) ^ @as(u64, self.stratified_cells)) *% 0x517cc1b727220a95;
        }
        return h;
    }

    fn nodeTag(board: Board, kind: NodeCache.NodeKind, depth: u8, cprob: f64, ctx: u64) u64 {
        var h: u64 = 0x517cc1b727220a95;
        inline for (0..4) |r| {
            inline for (0..4) |c| {
                const tile = board[r][c];
                const exp: usize = if (tile == 0) 0 else @as(usize, @ctz(tile)) & 31;
                h ^= node_zobrist[(r * 4 + c) * 32 + exp];
            }
        }
        h = (h ^ @as(u64, depth) ^ (@as(u64, @backingInt(kind)) << 8)) *% 0x9e3779b97f4a7c15;
        if (NodeCache.cprobRelevant(kind, depth)) h = (h ^ @as(u64, @bitCast(cprob))) *% 0xbf58476d1ce4e5b9;
        h = (h ^ ctx) *% 0x94d049bb133111eb;
        h ^= h >> 32;
        h &= NodeCache.mask63;
        return if (h == 0) 1 else h;
    }

    inline fn useValueNode(self: *const Search, depth: u8) bool {
        return self.nodes != null and depth > 1;
    }

    fn nodeGet(self: *Search, tag: u64) ?SearchResult {
        const nodes = self.nodes orelse return null;
        if (tag == 0) return null;
        return nodes.get(tag, &self.stats);
    }

    fn nodePut(self: *Search, tag: u64, result: SearchResult) void {
        const nodes = self.nodes orelse return;
        if (tag == 0) return;
        if (self.out_of_budget) return;
        nodes.put(tag, result);
    }

    /// `value` with the leaf one own move further out and no reward at it: `bootValue(S, 0)` is the
    /// best afterstate value one move from `S`, and every level above adds one reward plus the spawn
    /// average below it, `bootValue(S, r) = max_d (score_delta / reward_scale +
    /// E_spawn[bootValue(S', r - 1)])`. So `bootValue(S, r)` is `r` rewards and the value of the
    /// afterstate `r + 1` moves ahead: exactly one move past the last reward it summed. A leaf taken
    /// at the last reward's afterstate (what `value` does) would count that reward twice.
    fn bootValue(self: *Search, state: GameState, rewards: u8, cprob: f64) f64 {
        if (self.out_of_budget) return 0; // #183: the caller discards this iteration
        var best: f64 = -std.math.inf(f64);
        for ([_]Direction{ .up, .left, .down, .right }) |d| {
            var next = state;
            const moved = next.slideTrusted(d);
            if (!moved.changed) continue;
            const v = if (rewards == 0)
                self.leaf(next.board)
            else
                rewardOf(moved.score_delta, state.board, next.board) + self.bootChance(next, rewards - 1, cprob);
            best = @max(best, v);
        }
        return if (best == -std.math.inf(f64)) 0 else best;
    }

    /// Chance node of `bootValue`: `chance`'s spawn width, branch cut and mass renormalization, one
    /// reward count shallower. With nothing to spawn the search keeps moving at the same count; a node
    /// whose every branch is cut does the same, because the afterstate leaf here would be the one the
    /// last reward already reached.
    fn bootChance(self: *Search, state: GameState, rewards: u8, cprob: f64) f64 {
        if (self.out_of_budget) return 0; // #183
        var empties: f64 = 0;
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (state.board[r][c] == 0) empties += 1;
            }
        }
        if (empties == 0) return self.bootValue(state, rewards, cprob);
        var total: f64 = 0;
        var mass: f64 = 0;
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (state.board[r][c] != 0) continue;
                for ([_]struct { value: core.Tile, p: f64 }{ .{ .value = 2, .p = 0.9 }, .{ .value = 4, .p = 0.1 } }) |spawn| {
                    const p = cprob * spawn.p;
                    // the spawn layer right above the leaves stays full width, as in `chance`
                    if (rewards > 0 and p / empties < self.cutoff) continue;
                    var child = state;
                    child.board[r][c] = spawn.value;
                    total += p * self.bootValue(child, rewards, p);
                    mass += p;
                }
            }
        }
        return if (mass == 0) self.bootValue(state, rewards, cprob) else total / mass;
    }

    /// Max over legal moves of reward + expected value after the spawn; 0 when no move changes the board.
    fn valueResult(self: *Search, state: GameState, depth: u8, cprob: f64) SearchResult {
        if (self.out_of_budget) return .{ .value = 0 }; // #183: the caller discards this iteration
        const tag = if (self.useValueNode(depth)) nodeTag(state.board, .value, depth, cprob, self.nodeContext()) else 0;
        if (self.nodeGet(tag)) |cached| return cached;
        self.stats.value_nodes += 1;
        // One pass for all four directions: `slideAll` packs the eight line keys the two
        // orientations need and derives the other eight by nibble reversal, and the four children
        // it writes are what the body below evaluates.
        const all = state.slideAll();
        return self.valueResultChildren(state.board, &all.states, &all.results, depth, cprob, tag);
    }

    /// The body of `valueResult` once the four children are known.
    fn valueResultChildren(self: *Search, board: Board, children: *const [4]GameState, results: *const [4]core.MoveResult, depth: u8, cprob: f64, tag: u64) SearchResult {
        var best: f64 = -std.math.inf(f64);
        if (depth == 1) {
            // the children sit exactly on the leaf, so `chanceResult` would answer `self.leaf` for
            // each of them -- and it is a big function that the compiler does not inline here, six
            // thousand calls a move. Same values, same budget decrements, no call.
            inline for ([_]Direction{ .up, .left, .down, .right }, 0..) |_, k| {
                if (results[k].changed) {
                    const moved = results[k];
                    const leaf_value = self.leaf(children[k].board);
                    const reward = if (self.omit_leaf_reward)
                        0
                    else
                        rewardOf(moved.score_delta, board, children[k].board);
                    best = @max(best, reward + leaf_value);
                }
            }
            const leaf_result: SearchResult = .{ .value = if (best == -std.math.inf(f64)) 0 else best };
            self.nodePut(tag, leaf_result);
            return leaf_result;
        }
        inline for ([_]Direction{ .up, .left, .down, .right }, 0..) |_, k| {
            if (results[k].changed) {
                const moved = results[k];
                const continuation = self.chanceResult(children[k], depth - 1, cprob);
                const reward = if (self.omit_leaf_reward and continuation.direct_leaf)
                    0
                else
                    rewardOf(moved.score_delta, board, children[k].board);
                best = @max(best, reward + continuation.value);
            }
        }
        const result: SearchResult = .{ .value = if (best == -std.math.inf(f64)) 0 else best };
        self.nodePut(tag, result);
        return result;
    }

    /// `valueResult` for the child of a chance node: the child differs from the afterstate by one
    /// spawned cell, so its four slides are the afterstate's slides with a single line re-merged
    /// (`core.GameState.SlideAll.patch`) instead of four full slides.
    fn valueResultPatched(self: *Search, state: GameState, all: *const core.GameState.SlideAll, branch: ChanceBranch, depth: u8, cprob: f64) SearchResult {
        if (self.out_of_budget) return .{ .value = 0 }; // #183: the caller discards this iteration
        const tag = if (self.useValueNode(depth)) nodeTag(state.board, .value, depth, cprob, self.nodeContext()) else 0;
        if (self.nodeGet(tag)) |cached| return cached;
        self.stats.value_nodes += 1;
        var children: [4]GameState = undefined;
        const results = all.patch(state.board, branch.r, branch.c, branch.tile, &children);
        return self.valueResultChildren(state.board, &children, &results, depth, cprob, tag);
    }

    pub fn value(self: *Search, state: GameState, depth: u8, cprob: f64) f64 {
        return self.valueResult(state, depth, cprob).value;
    }

    /// Expected value of a post-move board after spawning; depth 0 is the value leaf (the afterstate itself).
    /// `cprob` is the probability of reaching this node. Kept branches are averaged over their own
    /// mass, so a cut node keeps the scale of a full average instead of shrinking with the dropped ones.
    /// Two passes: the first collects every branch's probability, the second evaluates the ones
    /// the fixed `cutoff` and the mass `mass_cutoff` both keep.
    /// Direct leaves include both the depth boundary and all-pruned chance nodes; a full board instead
    /// keeps moving at the same depth, and a terminal board's value remains 0 (no legal move).
    inline fn childProbability(self: *const Search, branch: ChanceBranch) f64 {
        return if (self.normalize_cprob) branch.rel else branch.p;
    }

    fn chanceResult(self: *Search, state: GameState, depth: u8, cprob: f64) SearchResult {
        if (depth == 0) return .{ .value = self.leaf(state.board), .direct_leaf = true };
        if (self.out_of_budget) return .{ .value = 0 }; // #183: the caller discards this iteration
        const tag = if (self.nodes != null) nodeTag(state.board, .chance, depth, cprob, self.nodeContext()) else 0;
        if (self.nodeGet(tag)) |cached| return cached;
        var empties: f64 = 0;
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (state.board[r][c] == 0) empties += 1;
            }
        }
        if (empties == 0) return self.valueResult(state, depth, cprob);
        // pass 1: every branch of this node, in board order (the tie-break of the mass cut)
        var branches: [max_chance_branches]ChanceBranch = undefined;
        var count: usize = 0;
        for (0..core.BoardSize) |r| {
            for (0..core.BoardSize) |c| {
                if (state.board[r][c] != 0) continue;
                for (spawn_tiles) |spawn| {
                    const p = cprob * spawn.p;
                    branches[count] = .{ .r = r, .c = c, .tile = spawn.value, .p = p, .rel = p / empties, .prob = spawn.p / empties };
                    count += 1;
                }
            }
        }
        std.debug.assert(count <= max_chance_branches);
        self.stats.chance_nodes += 1;
        self.stats.branches += count;
        // the mass cut drops the smallest branches first, the fixed cut its usual depth > 1 way
        var dropped: [max_chance_branches]bool = @splat(false);
        _ = massCutMask(branches[0..count], self.mass_cutoff, &dropped);
        // : keep only a finite weighted sample of this node's spawns. The dropped branches follow
        // the cut path below, so the kept ones renormalize over their own mass exactly as a cut node
        // does and the value keeps the scale of a full average. Not combined with the recovery:
        // that row evaluates every branch one layer shallower, which sampling would silently undo.
        if (self.stratified_cells > 0) {
            stratifiedMask(branches[0..count], self.stratified_cells, self.sample_seed, ValueCache.keyOfPolicy(state.board), depth, &dropped);
        } else if (self.sample > 0 and depth >= self.sample_min_depth and !self.recover_cut_branches) {
            sampleMask(branches[0..count], self.sample, self.sample_seed, ValueCache.keyOfPolicy(state.board), depth, &dropped);
        }
        // : if the fixed cutoff removes any branch, evaluate every spawn from its real child
        // board. Kept branches retain this depth; cut branches lose one own-move/reward layer. Their
        // local probabilities sum to 1, so no mass is discarded or renormalized.
        var has_cut_branch = false;
        if (self.recover_cut_branches) {
            for (branches[0..count], 0..) |branch, i| {
                if (!dropped[i] and depth > 1 and branch.rel < self.cutoff) {
                    has_cut_branch = true;
                    break;
                }
            }
        }
        // The branches differ from this afterstate by one spawned cell, so one set of slides serves
        // all of them: each child is these slides with the line holding the spawn re-merged.
        const all = state.slideAll();
        if (has_cut_branch) {
            if (self.risk_weight == 0) {
                // Same products in the same branch order as `weightedChanceValue` (bit-identical),
                // without materialising the values/probabilities arrays the risk tail alone needs.
                var total: f64 = 0;
                for (branches[0..count], 0..) |branch, i| {
                    if (dropped[i]) continue;
                    const cut = depth > 1 and branch.rel < self.cutoff;
                    var child = state;
                    child.board[branch.r][branch.c] = branch.tile;
                    const result = self.valueResultPatched(child, &all, branch, spawnBranchDepth(depth, cut, true), self.childProbability(branch));
                    total += result.value * branch.prob;
                }
                return .{ .value = total };
            }
            var values: [max_chance_branches]f64 = undefined;
            var probabilities: [max_chance_branches]f64 = undefined;
            var evaluated: usize = 0;
            for (branches[0..count], 0..) |branch, i| {
                if (dropped[i]) continue;
                const cut = depth > 1 and branch.rel < self.cutoff;
                var child = state;
                child.board[branch.r][branch.c] = branch.tile;
                const result = self.valueResultPatched(child, &all, branch, spawnBranchDepth(depth, cut, true), self.childProbability(branch));
                values[evaluated] = result.value;
                probabilities[evaluated] = branch.prob;
                evaluated += 1;
            }
            return .{ .value = riskScore(weightedChanceValue(values[0..evaluated], probabilities[0..evaluated]), values[0..evaluated], probabilities[0..evaluated], self.risk_weight) };
        }

        // Legacy full/cut path: unchanged when there are no fallback branches. Retained branches
        // are averaged over their own mass, preserving the existing deep3 behavior bit for bit.
        var total: f64 = 0;
        var mass: f64 = 0;
        var kept_values: [max_chance_branches]f64 = undefined;
        var kept_probs: [max_chance_branches]f64 = undefined;
        var kept: usize = 0;
        for (branches[0..count], 0..) |branch, i| {
            if (dropped[i] or (depth > 1 and branch.rel < self.cutoff)) continue;
            var child = state;
            child.board[branch.r][branch.c] = branch.tile;
            const result = self.valueResultPatched(child, &all, branch, depth, self.childProbability(branch));
            total += branch.p * result.value;
            mass += branch.p;
            kept_values[kept] = result.value;
            kept_probs[kept] = branch.p;
            kept += 1;
        }
        // every branch cut: the node is already that unlikely, so the afterstate leaf is the answer
        const result: SearchResult = if (mass == 0)
            .{ .value = self.leaf(state.board), .direct_leaf = true }
        else
            .{ .value = riskScore(total / mass, kept_values[0..kept], kept_probs[0..kept], self.risk_weight) };
        self.nodePut(tag, result);
        return result;
    }

    fn chance(self: *Search, state: GameState, depth: u8, cprob: f64) f64 {
        return self.chanceResult(state, depth, cprob).value;
    }
};

/// The fixed root move order of every pre-#183 search: the tie-break of `deepMove` is "first move in
/// this order with a strictly larger value".
const dir_order = [4]Direction{ .up, .left, .down, .right };

/// One root's best move and its score (reward + `Search.chance`), `dir = null` on a dead board.
const RootBest = struct {
    dir: ?Direction = null,
    value: f64 = -std.math.inf(f64),
    /// The runner-up, which only `Rerank` and the tie-margin deepening read.
    second_dir: ?Direction = null,
    second_value: f64 = -std.math.inf(f64),
};

fn rootMoveScore(search: *Search, state: GameState, dir: Direction) ?f64 {
    var next = state;
    const moved = next.slideTrusted(dir);
    if (!moved.changed) return null;
    const continuation = search.chanceResult(next, search.ply, 1);
    const reward = if (search.omit_leaf_reward and continuation.direct_leaf)
        0
    else
        rewardOf(moved.score_delta, state.board, next.board);
    return reward + continuation.value;
}

/// The root layer of `deepMove`: max over `order` of reward + expected value after the spawn. `order`
/// is the fixed one except in iterative deepening, where the previous iteration's best move
/// goes first; moving a later direction earlier only breaks ties differently if the two scores are
/// bit-identical, which can only happen on a symmetric board.
fn rootMove(search: *Search, state: GameState, order: [4]Direction, rerank: ?Rerank) RootBest {
    var best: RootBest = .{};
    var second: RootBest = .{};
    var selected: [4]bool = .{ true, true, true, true };
    if (search.root_topk > 0 and search.ply >= 3 and search.out_of_budget == false) {
        // Cheap full-width 2-ply pre-rank of the four root moves, then run the expensive deep tree
        // only on the top `root_topk` directions. Deep candidates are still scored by the identical
        // deep search (same ply and cutoff), never mixed with the shallow values.
        var shallow = search.*;
        shallow.ply = 2;
        shallow.cutoff = 0;
        shallow.mass_cutoff = 0;
        shallow.root_topk = 0;
        shallow.nodes = null;
        shallow.stats = .{};
        var cheap_v: [4]f64 = .{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
        var legal_n: usize = 0;
        for (order, 0..) |d, i| {
            if (rootMoveScore(&shallow, state, d)) |v| {
                cheap_v[i] = v;
                legal_n += 1;
            }
        }
        search.stats.leaves += shallow.stats.leaves;
        search.stats.hits += shallow.stats.hits;
        search.stats.value_nodes += shallow.stats.value_nodes;
        search.stats.chance_nodes += shallow.stats.chance_nodes;
        search.stats.branches += shallow.stats.branches;
        if (legal_n > search.root_topk) {
            selected = .{ false, false, false, false };
            // insertion sort of indices by cheap_v desc, stable on order
            var idx = [_]usize{ 0, 1, 2, 3 };
            for (1..4) |a| {
                const cur = idx[a];
                var b = a;
                while (b > 0 and cheap_v[idx[b - 1]] < cheap_v[cur]) : (b -= 1) idx[b] = idx[b - 1];
                idx[b] = cur;
            }
            var picked: usize = 0;
            for (idx) |i| {
                if (cheap_v[i] == -std.math.inf(f64) or picked >= search.root_topk) continue;
                selected[i] = true;
                picked += 1;
            }
        }
    }
    for (order, 0..) |d, oi| {
        if (!selected[oi]) continue;
        const v = rootMoveScore(search, state, d) orelse continue;
        if (best.dir == null or v > best.value) {
            second = best;
            best = .{ .dir = d, .value = v };
        } else if (second.dir == null or v > second.value) {
            second = .{ .dir = d, .value = v };
        }
        // : out of budget, so this root's score is garbage — stop before spending another branch
        if (search.out_of_budget) return best;
    }
    best.second_dir = second.dir;
    best.second_value = second.value;
    // Tie-margin deepening (#383): the tail's value differences sit inside the spawn noise, so when the
    // top two are within `pad_margin` the 1-ply-shallower ordering may be arbitrary. Score just those
    // two one ply deeper and keep the larger — two branches, not the whole slate, which is what makes
    // this cheaper than raising the phase's own ply.
    if (search.pad_margin != 0 and best.dir != null and second.dir != null and search.ply > 0 and
        search.ply < max_id_ply and best.value - second.value <= search.pad_margin)
    {
        var deeper = search.*;
        deeper.stats = .{};
        deeper.pad_margin = 0; // never recurse
        // A full extra ply for both candidates measured 6.3x h4's leaves (#383), so the second opinion
        // is the same ply with the spawn cut removed instead: the two candidates that matter are
        // priced with every 4-spawn visible, and nothing else pays.
        deeper.cutoff = 0;
        deeper.mass_cutoff = 0;
        deeper.node_ctx_ready = false;
        const deeper_best = rootMoveScore(&deeper, state, best.dir.?) orelse null;
        const deeper_second = rootMoveScore(&deeper, state, second.dir.?) orelse null;
        search.stats.leaves += deeper.stats.leaves;
        search.stats.chance_nodes += deeper.stats.chance_nodes;
        search.stats.branches += deeper.stats.branches;
        search.stats.value_nodes += deeper.stats.value_nodes;
        if (deeper_best != null and deeper_second != null and deeper_second.? > deeper_best.?) {
            best.dir = second.dir;
            best.value = deeper_second.?;
        }
    }
    // : only a near tie is worth a second opinion, and only a nonzero weight can change the pick.
    if (rerank) |r| {
        if (best.dir != null and second.dir != null and r.weight != 0 and best.value - second.value <= r.margin) {
            search.stats.rerank_checks += 1;
            const best_other = rerankScore(r, state, best.dir.?);
            const second_other = rerankScore(r, state, second.dir.?);
            if (second.value + r.weight * second_other > best.value + r.weight * best_other) {
                search.stats.rerank_changes += 1;
                return second;
            }
        }
    }
    return best;
}

/// Opt-in heterogeneous rerank of the top two moves. The 2-ply search still scores every
/// legal move with the net; if the gap between its best and its second move is within `margin`, only
/// those two are re-scored with a cheap foreign evaluator and the move with the larger
/// `nn + weight * other` wins. `null` (the default) or `weight = 0` keeps the plain argmax.
pub const Rerank = struct {
    /// Earliest board phase on which the rerank may run. 0 keeps the historical global behaviour.
    min_max_tile: core.Tile = 0,
    /// Largest NN-value gap (best - second) that still triggers the rerank. NN values are score
    /// deltas over `reward_scale`, so 0.05 is 50 points of one-move score.
    margin: f64,
    /// Weight of the foreign score in the combined value `nn + weight * other`. 0 = never changes
    /// the pick, whatever the margin.
    weight: f64,
    /// Foreign evaluator of an afterstate board, already on the NN value scale (a
    /// `solver.evaluate` score divided by `reward_scale`).
    score: *const fn (Board) f64,

    pub fn active(self: Rerank, board: Board) bool {
        return self.min_max_tile == 0 or core.maxTile(board) >= self.min_max_tile;
    }
};

fn activeRerank(rerank: ?Rerank, board: Board) ?Rerank {
    const r = rerank orelse return null;
    return if (r.active(board)) r else null;
}

/// `Rerank.score` of a move: the foreign evaluator on the afterstate the move leads to.
fn rerankScore(r: Rerank, state: GameState, d: Direction) f64 {
    var next = state;
    _ = next.slideTrusted(d);
    return r.score(next.board);
}

/// One thread per root move (#389/#92). The four root moves are independent and each keeps the full
/// per-branch budget, so the move the search picks is bit-identical to `rootMove`'s serial loop: only
/// the wall clock of a move changes. The workers are persistent -- a spawn per move costs 100 of the
/// 380 microseconds a move takes -- and each direction owns a value cache, so a warm table survives
/// across moves even though the threads no longer start per move.
/// Single-threaded targets (the browser build) and the tests keep `1` and run the serial loop.
pub const root_threads: usize = if (@import("builtin").single_threaded or @import("builtin").is_test) 1 else 4;

/// Whether this build reaches the pool at all. `root_threads` is 1 in a test build, which would
/// prune `rootMoveParallel`; keeping it compiled there is what lets a test set `root_pool_enabled`
/// and run the pool's own path.
const pool_compiled = root_threads > 1 or @import("builtin").is_test;

/// Set false by a caller that already runs one search per core (a batch of games), so the root pool
/// does not put four threads on every game. The tests keep it off by default, for the same reason
/// they want deterministic single-threaded timing.
pub var root_pool_enabled: bool = !@import("builtin").is_test;

/// Per-game trace for the staged evaluation (#495): with this on, every eval game prints its own
/// `best`, `score` and `moves`, so two runs over the same rung pool line up as paired samples and the
/// comparison can be an exact McNemar test instead of a difference of two aggregate reach counts.
/// Off by default, so nothing but the staged runner changes output.
pub var trace_eval: bool = false;

/// Whether `deepMove` may split a move over the pool.
fn rootPoolWanted() bool {
    if (comptime !pool_compiled) return false;
    return root_pool_enabled;
}

/// One root move on its own worker: same depth, same budget, own cache, own stats.
const RootRun = struct {
    state: GameState,
    vfn: Value,
    nodes: ?*NodeCache,
    depth: Depth,
    sym_leaf: bool,
    risk_weight: f64,
    dir: Direction,
    score: ?f64 = null,
    out_of_budget: bool = false,
    stats: Stats = .{},

    fn run(self: *RootRun) void {
        const index: usize = switch (self.dir) {
            .up => 0,
            .left => 1,
            .down => 2,
            .right => 3,
        };
        var search = newSearch(self.vfn, &root_caches[index], self.nodes, self.depth, self.sym_leaf, self.risk_weight);
        self.score = rootMoveScore(&search, self.state, self.dir);
        self.out_of_budget = search.out_of_budget;
        self.stats = search.stats;
    }
};

/// Per-direction value caches for the parallel root (touched only by the search that holds the pool).
var root_caches: [4]ValueCache = @splat(.{});

/// Three persistent workers plus the caller as the fourth: the caller always takes direction 0, so a
/// batch costs one atomic bump instead of three thread spawns and joins. This std has neither a
/// blocking mutex usable without an `Io` nor a futex, so the handshake is two atomics and yields;
/// the workers spin only while a move is in flight, and the caller joins at the end of it.
const RootPool = struct {
    batch: *[4]RootRun = undefined,
    generation: std.atomic.Value(u64) = .init(0),
    pending: std.atomic.Value(usize) = .init(0),
    busy: std.atomic.Value(u8) = .init(0),
    closed: std.atomic.Value(u8) = .init(0),
    broken: bool = false,

    fn worker(self: *RootPool, index: usize) void {
        var seen: u64 = 0;
        while (true) {
            while (self.generation.load(.acquire) == seen and self.closed.load(.acquire) == 0) std.Thread.yield() catch {};
            if (self.closed.load(.acquire) != 0) return;
            seen = self.generation.load(.acquire);
            self.batch[1 + index].run();
            _ = self.pending.fetchSub(1, .acq_rel);
        }
    }

    /// Runs branches 1..3 on the workers while the caller runs branch 0, then waits for all four.
    fn dispatch(self: *RootPool, batch: *[4]RootRun) void {
        self.batch = batch;
        self.pending.store(3, .release);
        _ = self.generation.fetchAdd(1, .release);
        batch[0].run();
        while (self.pending.load(.acquire) != 0) std.Thread.yield() catch {};
    }
};

var root_pool: RootPool = .{};
var root_pool_ready: bool = false;

/// Takes the pool for one search. The pool is process-wide, so the invariant it keeps is one search
/// at a time: `batch` points into the holder's stack frame, `pending` counts the holder's workers and
/// every `root_caches` slot is written by one of them, so a second thread that took it would read
/// another thread's `runs` and count its branches in this `pending`. A caller that finds the pool
/// taken runs its own serial loop, which picks the same move on one thread.
fn claimRootPool() bool {
    return root_pool.busy.swap(1, .acq_rel) == 0;
}

fn releaseRootPool() void {
    root_pool.busy.store(0, .release);
}

/// Stops the workers and leaves the pool broken, so a later search runs every branch on its caller.
/// Only a caller that is between batches may close it: a worker reads `closed` while it waits, never
/// while it runs a branch, so closing mid-batch would strand `pending`.
fn closeRootPool() void {
    root_pool.closed.store(1, .release);
    root_pool.broken = true;
}

/// Stops the pool's workers and leaves it broken, so a test that turned the pool on does not leave
/// three spinning threads behind: every later search then runs its branches on the caller, which
/// picks the same move. Only a caller between batches may call it (see `closeRootPool`).
pub fn stopRootPool() void {
    if (!root_pool_ready) return;
    closeRootPool();
}

/// Starts the workers on first use (from the calling thread, before a batch). A spawn failure marks
/// the pool broken, and `rootMoveParallel` then runs every branch on the caller: slower, never wrong.
fn ensureRootPool() *RootPool {
    if (!root_pool_ready) {
        root_pool_ready = true;
        for (0..3) |index| {
            _ = std.Thread.spawn(.{}, RootPool.worker, .{ &root_pool, index }) catch {
                root_pool.broken = true;
                return &root_pool;
            };
        }
    }
    return &root_pool;
}

/// `rootMove` with the four branches split over the pool. The selection below is the serial loop's,
/// in the same direction order and with the same early stop, so ties and budget exhaustion resolve
/// exactly as they do on one thread.
fn rootMoveParallel(state: GameState, vfn: Value, nodes: ?*NodeCache, depth: Depth, sym_leaf: bool, rerank: ?Rerank, risk_weight: f64, stats: *Stats) RootBest {
    var runs: [4]RootRun = undefined;
    inline for (dir_order, 0..) |d, k| {
        runs[k] = .{ .state = state, .vfn = vfn, .nodes = nodes, .depth = depth, .sym_leaf = sym_leaf, .risk_weight = risk_weight, .dir = d };
    }
    const pool = ensureRootPool();
    if (pool.broken) {
        for (runs[0..]) |*run| run.run();
    } else {
        pool.dispatch(&runs);
    }

    var total: Stats = .{};
    var best: RootBest = .{};
    var second: RootBest = .{};
    for (runs[0..]) |*run| {
        total.leaves += run.stats.leaves;
        total.hits += run.stats.hits;
        total.node_probes += run.stats.node_probes;
        total.node_hits += run.stats.node_hits;
        total.chance_nodes += run.stats.chance_nodes;
        total.branches += run.stats.branches;
        total.value_nodes += run.stats.value_nodes;
        const v = run.score orelse continue;
        if (best.dir == null or v > best.value) {
            second = best;
            best = .{ .dir = run.dir, .value = v };
        } else if (second.dir == null or v > second.value) {
            second = .{ .dir = run.dir, .value = v };
        }
        if (run.out_of_budget) break;
    }
    stats.* = total;
    best.second_dir = second.dir;
    best.second_value = second.value;
    if (rerank) |r| {
        if (best.dir != null and second.dir != null and r.weight != 0 and best.value - second.value <= r.margin) {
            stats.rerank_checks += 1;
            const best_other = rerankScore(r, state, best.dir.?);
            const second_other = rerankScore(r, state, second.dir.?);
            if (second.value + r.weight * second_other > best.value + r.weight * best_other) {
                stats.rerank_changes += 1;
                return second;
            }
        }
    }
    return best;
}

/// `depth.ply` own moves deep: my move -> spawn -> ... -> afterstate value + score_delta/reward_scale.
/// `ply` 2 is `deep` (full width); `ply` 3 is `deep3`, whose cost only fits with a spawn-probability cut;
/// `ply` 4 is `deep4` or `phase_h4`, the former everywhere at that cut and the latter
/// only where the board is nearly full.
fn deepMove(vfn: Value, state: GameState, stats: *Stats, cache: *ValueCache, nodes: ?*NodeCache, depth: Depth, sym_leaf: bool, rerank: ?Rerank, risk_weight: f64) ?Direction {
    // #436: the root may be searched on a halved board. Only the board handed to the search changes:
    // the direction it returns is legal on the real board too, since halving preserves merges.
    const searched = if (downgrade_threshold != 0 and core.maxTile(state.board) >= downgrade_threshold)
        GameState{ .board = downgradeBoard(state.board, downgrade_threshold), .score = state.score }
    else
        state;
    // The per-direction root caches are keyed on board, depth and sym_leaf only, so a risk-weighted
    // search (a different value for the same key) keeps the shared cache and the serial loop. A
    // caller that already runs one search per core (a batch of games) turns the root pool off with
    // `GAME2048_ROOT_THREADS=1`, otherwise four threads per game oversubscribe the box.
    if (comptime pool_compiled) {
        // The pool runs one direction per worker, so it cannot see the runner-up's value and the
        // tie-margin deepening has nothing to compare: pad_margin asks for the serial loop (#383).
        if (risk_weight == 0 and depth.pad_margin == 0 and depth.root_topk == 0 and rootPoolWanted() and claimRootPool()) {
            defer releaseRootPool();
            return rootMoveParallel(searched, vfn, nodes, depth, sym_leaf, rerank, risk_weight, stats).dir;
        }
    }
    var search = newSearch(vfn, cache, nodes, depth, sym_leaf, risk_weight);
    defer stats.* = search.stats;
    return rootMove(&search, searched, dir_order, rerank).dir;
}

/// A `Search` over the depth row `depth` (#183 factored this out of `deepMove` so the iterative
/// deepening can rebuild the same search at another ply).
fn newSearch(vfn: Value, cache: *ValueCache, nodes: ?*NodeCache, depth: Depth, sym_leaf: bool, risk_weight: f64) Search {
    return .{
        .vfn = vfn,
        .cache = cache,
        .nodes = nodes,
        // A probability cut would drop the 4-tile stratum and bias the intended estimator.
        .cutoff = if (depth.stratified_cells > 0) 0 else depth.cutoff,
        .mass_cutoff = if (depth.stratified_cells > 0) 0 else depth.mass_cutoff,
        .ply = depth.ply,
        .root_topk = depth.root_topk,
        .omit_leaf_reward = depth.omit_leaf_reward,
        .leaf_scale = depth.leaf_scale,
        .recover_cut_branches = depth.recover_cut_branches,
        .normalize_cprob = depth.normalize_cprob,
        .sym_leaf = sym_leaf,
        .transpose_leaf = depth.transpose_leaf,
        .sample = depth.sample,
        .sample_seed = depth.sample_seed,
        .sample_min_depth = depth.sample_min_depth,
        .stratified_cells = depth.stratified_cells,
        // a phase row may carry its own weight; the caller's option is the one every other row uses
        .risk_weight = if (depth.risk_weight != 0) depth.risk_weight else risk_weight,
        .corner_weight = depth.corner_weight,
        .tail_weight = depth.tail_weight,
        .pad_margin = depth.pad_margin,
    };
}

/// Highest ply an iterative deepening iteration may reach. The budget normally stops it long before;
/// the cap only keeps a huge budget from running away into a tree no cache can hold.
const max_id_ply: u8 = 6;

/// Result of `deepMoveId`.
pub const IdMove = struct {
    /// The move of the deepest *completed* iteration; `null` only when no iteration completed (a budget
    /// too small for one full 2-ply tree, e.g. 0), in which case the caller falls back to a legal move.
    dir: ?Direction,
    /// Ply of the deepest completed iteration, 0 when none completed.
    ply: u8,
    /// Leaf evaluations spent over every iteration, the discarded partial one included.
    leaves: u64,
};

/// Iterative deepening over the ply: search the start depth, then one ply deeper, and keep the
/// best move of the last iteration that finished, which is what makes a truncated iteration harmless
/// (a partial tree is never adopted). The budget is leaf evaluations, never wall clock, so the same
/// board and budget always give the same move.
///
/// The start row's `cutoff` / `mass_cutoff` apply to every iteration: the deeper iterations are the
/// same tree one spawn layer out, not a different width. The previous iteration's root move goes first
/// in the next iteration's move order, so with a budget that runs out mid-iteration the deeper tree is
/// explored from its most promising branch outward.
pub fn deepMoveId(vfn: Value, state: GameState, stats: *Stats, cache: *ValueCache, nodes: ?*NodeCache, start: Depth, budget: usize, sym_leaf: bool, rerank: ?Rerank, risk_weight: f64, margin: ?f64) IdMove {
    var order = dir_order;
    var spent: u64 = 0;
    var hits: u64 = 0;
    var node_probes: u64 = 0;
    var node_hits: u64 = 0;
    var rerank_checks: u64 = 0;
    var rerank_changes: u64 = 0;
    var best: ?Direction = null;
    var best_ply: u8 = 0;
    var ply: u8 = @max(start.ply, 2);
    while (ply <= max_id_ply) : (ply += 1) {
        var search = newSearch(vfn, cache, nodes, .{ .ply = ply, .cutoff = start.cutoff, .mass_cutoff = start.mass_cutoff, .omit_leaf_reward = start.omit_leaf_reward, .leaf_scale = start.leaf_scale, .recover_cut_branches = start.recover_cut_branches, .normalize_cprob = start.normalize_cprob, .sample = start.sample, .sample_seed = start.sample_seed, .sample_min_depth = start.sample_min_depth, .stratified_cells = start.stratified_cells }, sym_leaf, risk_weight);
        // what this iteration may still spend: the budget minus every iteration before it
        search.nodes_left = budget -| @as(usize, @intCast(spent));
        const root = rootMove(&search, state, order, rerank);
        spent += search.stats.leaves;
        hits += search.stats.hits;
        node_probes += search.stats.node_probes;
        node_hits += search.stats.node_hits;
        rerank_checks += search.stats.rerank_checks;
        rerank_changes += search.stats.rerank_changes;
        // a partial iteration (or a dead board) keeps the previous iteration's move
        if (search.out_of_budget or root.dir == null) break;
        // : with a tie margin, only the first iteration's near tie justifies a deeper tree. A root
        // move that is already clearly better than its runner-up gains nothing from the extra ply, so
        // the search stops here and returns it (its value does not enter the comparison, only the gap).
        const first_iteration = best == null;
        best = root.dir;
        best_ply = ply;
        if (first_iteration) {
            if (margin) |m| {
                if (root.second_dir == null or root.value - root.second_value > m) break;
            }
        }
        // move ordering: the completed iteration's best move first, the rest of the order as it was
        const first = root.dir.?;
        var next_order = order;
        next_order[0] = first;
        var at: usize = 1;
        for (order) |d| {
            if (d == first) continue;
            next_order[at] = d;
            at += 1;
        }
        order = next_order;
    }
    stats.leaves += spent;
    stats.hits += hits;
    stats.node_probes += node_probes;
    stats.node_hits += node_hits;
    stats.rerank_checks += rerank_checks;
    stats.rerank_changes += rerank_changes;
    return .{ .dir = best, .ply = best_ply, .leaves = spent };
}

/// the last-resort move when no iteration completed (budget 0 included): the first legal
/// direction in the fixed order, which needs no leaf evaluation at all.
fn firstLegalMove(state: GameState) ?Direction {
    for (dir_order) |d| {
        var next = state;
        if (next.slideTrusted(d).changed) return d;
    }
    return null;
}

/// Lookahead of the 2-ply training variants: `search2_ply` own moves below the board being
/// valued, with a spawn layer before each of them — the tree `Mode.deep` visits at this ply.
const search2_ply: u8 = 2;

/// Bootstrap of the `search2` TD target of a post-spawn board: the `.deep` tree's shape with
/// its last reward moved into the leaf, `search2_ply - 1` searched rewards and then `V` of the
/// afterstate one own move past the last of them.
///
/// The per-move target is `r_t + bootValue(S_{t+1}, search2_ply - 1)` = `r_t + r_{t+1} + V(A_{t+2})`:
/// the reward of the step being trained plus the searched reward `r_{t+1}` and the value of the
/// afterstate both moves led to, whose own reward `r_{t+2}` is inside `V` and nowhere else.
/// `Search.value` at the same count instead returns `search2_ply` rewards plus `V` of the afterstate
/// the *last* reward reached, so that last reward lands in the target twice and the fixed point of
/// the `search2` target sits ~1.5x above the true value on a 1-reward-per-move chain.
fn search2Value(vfn: Value, state: GameState, cache: *ValueCache, sym_leaf: bool) f64 {
    // a target is priced between weight updates, so a table filled by an older snapshot would
    // answer for the current weights; start empty, as `teacherValue` does. The search inside
    // this call still reuses its own entries, which all come from the current weights.
    cache.clear();
    // The leaf sits one own move deeper than `value` at the same reward count: key it as such.
    var search: Search = .{ .vfn = vfn, .cache = cache, .ply = search2_ply + 1, .sym_leaf = sym_leaf };
    return search.bootValue(state, search2_ply - 1, 1);
}

/// Self-play move under `Options.teacher`: the mode's own move ranking, `reward +
/// `Search.chance(afterstate)` at the mode's phase row — the moves `Mode.deep` / `Mode.deep3` pick —
/// so `Pick.value` is that chance value (not `V`) and `reward + value` is the teacher's q of the move.
/// `teacherValue` of the board this move is made on is the tree one own move deeper, exactly as
/// `deepMove` scores the same move. Spawns are enumerated, so this draws nothing from the rng.
fn pickTeacherValue(vfn: Value, state: GameState, mode: Mode, cache: *ValueCache, sym_leaf: bool) ?Pick {
    // same as `search2Value`: this pick is priced after the previous move's weight update, so
    // it must not read leaves cached with the older weights.
    cache.clear();
    const depth = phaseDepth(mode, state.board);
    var search: Search = .{
        .vfn = vfn,
        .cache = cache,
        .cutoff = depth.cutoff,
        .mass_cutoff = depth.mass_cutoff,
        .ply = depth.ply,
        .sym_leaf = sym_leaf,
    };
    var best: ?Pick = null;
    var best_value: f64 = -std.math.inf(f64);
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var next = state;
        const moved = next.slideTrusted(d);
        if (!moved.changed) continue;
        const pick: Pick = .{
            .dir = d,
            .after = next.board,
            .reward = rewardOf(moved.score_delta, state.board, next.board),
            .value = search.chance(next, depth.ply, 1),
        };
        const value = pick.reward + pick.value;
        if (best == null or value > best_value) {
            best = pick;
            best_value = value;
        }
    }
    return best;
}

/// `pickMoveValue` for the 2-ply self-play policy: candidates are ranked by the eval's `.deep`
/// value, `reward + Search.chance(afterstate)` — the `1 + search2_ply` own moves deep that `deepMove`
/// at `ply = search2_ply` scores — so `Pick.value` is that chance value (not `V`), covering
/// `search2_ply` moves and a reward-bearing leaf below the afterstate. `search2Value` bootstraps the
/// same tree with its last reward moved into the leaf, so a `search2` target spans `search2_ply`
/// rewards and V one move past the last of them. Spawns are enumerated, so this draws nothing from
/// the rng and the spawn sequence of the game is the same as with `greedy1`.
/// The `.deep` phase row is `(ply = search2_ply, full width)`, so this is `pickTeacherValue(.., .deep)`:
/// the `d2` cell of plays exactly this move.
fn pickSearch2Value(vfn: Value, state: GameState, cache: *ValueCache, sym_leaf: bool) ?Pick {
    return pickTeacherValue(vfn, state, .deep, cache, sym_leaf);
}

pub const Mode = enum {
    /// 1-ply over afterstates: argmax of reward + V(afterstate).
    greedy,
    /// greedy plus one spawn of chance-node lookahead (see `chanceMove`).
    chance,
    /// 2-ply: one more own move and spawn layer below `chance` (see `deepMove`).
    deep,
    /// 3-ply: `deep` plus one more own move and spawn layer, with the probability cut.
    deep3,
    /// 4-ply: `deep3` plus one more own move and spawn layer at the same 1e-2 cut.
    deep4,
    /// : `deep3` with cutoff spawn children evaluated one own-move layer shallower.
    deep3_recover,
    /// 2-ply with the cumulative-mass cut of instead of the fixed probability cut: the same tree as
    /// `deep`, minus the lowest-probability spawn branches up to `mass2_ply_cutoff` of each node's mass.
    deep_mass,
    /// `deep3` plus the `deep_mass` chance cut: the 1e-2 spawn cut and the 5% mass cut together.
    deep3_mass,
    /// 2-ply while the board has 8+ empty cells, then 3-ply with the 1e-2 cut.
    phase_h1,
    /// Same start, 3-ply from 5..7 empty cells, and the 1e-4 cut once 4 or fewer are left.
    phase_h2,
    /// 2-ply only down to 10 empty cells, then 3-ply from 6 and the 1e-4 cut near the end.
    phase_h3,
    /// 3-ply everywhere, then 4-ply once 2 or fewer empty cells are left: the endgame is where
    /// the branching factor collapses, so the extra ply is cheap there and it is the ply that decides
    /// 4096 -> 8192.
    phase_h4,
    /// `phase_h4` with the 5% cumulative-mass chance cut on every row (#433): the same tree with the
    /// lowest-probability spawn branches dropped, which is where `deep3_mass` took 30% of the leaves
    /// off `deep3` for no measurable strength (#373).
    phase_h4_mass,
    /// `phase_h4` plus one more ply in the same zone: 5-ply once 2 or fewer empty cells are left, so
    /// the search sees the move after the spawn that follows the one it is judging (#137).
    phase_h5,
    /// `phase_h4` with no spawn cut in that zone: 4-ply at full width once 2 or fewer empty cells are
    /// left. The tree is small there, so the cut may be dropping the 4-tile branch that ends the game
    /// rather than the leaves it was meant to save (#137).
    phase_h4f,
    /// 2-ply everywhere, then 3-ply once 2 or fewer empty cells are left (#501): the deep-start
    /// survey showed the endgame is where depth pays (+16k for 3-ply over 2-ply), and the last 2
    /// empty cells are where the branching is small enough to pay it cheaply.
    phase_e3,
    /// Same 2-ply start, 4-ply in the last 2 empty cells: the endgame ply `phase_h4` adds, without
    /// its 3-ply midgame.
    phase_e4,
    /// 2-ply down to 2 empties, then 4-ply on only the top-2 root moves (by a 2-ply pre-rank) at <=1 empty.
    top2_e1,
    /// 2-ply full width at >=7 empties, top-2 root-selected 3-ply (cut 2e-2 + mass cut 5%) at 3-6 empties,
    /// and top-2 root-selected 4-ply (cut 1e-2) at <=2 empties. ~26% fewer forward passes per move than phase_e4.
    top2_mid3,
    e4_rec,
    m3rec,
    /// `phase_e3` one step wider: 2-ply down to 4 empty cells, then 3-ply (#501).
    phase_e3w,
    /// `phase_e4` one step narrower: 2-ply down to 2 empty cells, then 4-ply only at ≤1 (#501).
    phase_e4n,
    /// Staircase: 2-ply above 3 empties, 3-ply at exactly 3, and 4-ply at ≤2 (#501).
    phase_e34,
    /// `phase_e4` one band wider: 2-ply above 3 empties, 4-ply at ≤3 (#501). The 3-empty band is
    /// the one `phase_e34` reached with 3-ply for no gain over `phase_e4`; this asks the same band
    /// for the full 4-ply tree.
    phase_e4w,
    /// `phase_e4` with no spawn cut in the endgame rows: 4-ply at ≤2 at full width (#501). At 2
    /// empties the tree is small, so the 1e-2 cut is only dropping the rare deep spawn branches.
    phase_e4f,
    /// `phase_e4` with a looser endgame cut (3e-2 instead of 1e-2): full width lost 8.1k against the
    /// 1e-2 cut, so this asks the other side of the same axis (#501).
    phase_e4c30,
    /// `phase_e4` with a tighter endgame cut (3e-3): the intermediate point between the 1e-2 cut and
    /// full width (#501).
    phase_e4c3,
    /// `phase_e4` plus a fifth ply where the board is nearly full: 2-ply above 3 empties, 4-ply at 2
    /// empties, 5-ply at ≤1 (#501). `phase_h5n` bought +4.3k over `phase_h4` with that extra ply.
    phase_e5n,
    /// `phase_e4` with 5-ply in the whole endgame band: 2-ply above 3 empties, 5-ply at ≤2 (#501).
    phase_e5,
    /// `phase_e4` with a full-width 3-ply midgame: 3-ply above 3 empties with no spawn cut, then the
    /// same 4-ply / 1e-2 endgame as `phase_e4`. `phase_h4` has the same shape but its midgame keeps
    /// the 1e-2 cut and lost to `phase_e4`; this asks whether the cut bias is what ate the gain.
    phase_e4_3f,
    /// The same with a 3e-3 midgame cut: less biased than `phase_h4`, cheaper than full width.
    phase_e4_3t,
    /// `phase_h4` with a tighter endgame cut (3e-3 instead of 1e-2), i.e. pruning less than `phase_h4`
    /// and more than `phase_h4f`: the same probe in the other direction (#137).
    phase_h4c3,
    /// `phase_h4` with a looser endgame cut (3e-2), i.e. pruning more than `phase_h4` (#137).
    phase_h4c30,
    /// `phase_h4` starting one step earlier: 4-ply once 3 or fewer empty cells are left, so the ply
    /// that plans the final packing also covers the position where the board first becomes tight
    /// (#142).
    phase_h4w,
    /// `phase_h4` plus a fifth ply only where the game actually ends: 5-ply once 1 or fewer empty
    /// cells are left (#144). The h5 screen (+4.3k over h4 at 5.3x the leaves) spends most of that
    /// cost on the 2-empty band, where h4's own ply already decides the move.
    phase_h5n,
    /// `phase_h5n` with the fifth ply only on a full board: 4-ply at 1 and 2 empties, 5-ply at 0
    /// (#144). The 1-empty band is where `h5n` spends most of its extra leaves, so this asks whether
    /// the last ply is worth anything away from the position that literally ends the game.
    phase_h5z,
    /// `phase_h4` that also covers the 3-4 empty band while two or more tiles of 1024 are on the
    /// board: the tail's decisions are worth a ply before the board is nearly full, but only while a
    /// ladder of big tiles makes one bad slide fatal (#381).
    phase_h4b,
    /// `e4_rec` with the same probability-preserving recovery cut on the 2-ply midgame row too:
    /// rare 4-tile spawn branches in wide positions are evaluated one move shallower instead of full width.
    e4_rec_all,
    /// `e4_rec_all` with true path-probability propagation (dividing by empties each chance layer).
    e4_rec_all_norm,
    /// `e4_rec_all_norm` with the endgame 4-ply band widened from <=2 to <=3 empties (2-ply at >=4).
    e4_rec_all_norm3,
};

/// One row of a phase schedule: a board with at least `min_empty` empty cells searches `ply`
/// own moves deep, dropping spawn branches under path probability `cutoff` (`full_width_cutoff` keeps
/// every branch) and dropping the lowest-probability branches up to `mass_cutoff` of a chance node's
/// mass.
///
/// `big_min` asks for a ladder: the row applies only when the board holds at least that many tiles of
/// 1024 or more, so a schedule can raise the ply on a tight board that still has big tiles on it
/// while leaving the same empty-cell count alone earlier in the game (#381).
pub const Phase = struct { min_empty: u8, ply: u8, cutoff: f64, mass_cutoff: f64 = 0, risk_weight: f64 = 0, sample: usize = 0, sample_min_depth: u8 = 1, big_min: u8 = 0, root_topk: usize = 0, recover_cut: bool = false, normalize_cprob: bool = false };

/// A row cutoff that keeps every spawn branch: no branch probability ever reaches 1.
const full_width_cutoff: f64 = 1;

/// Tighter cut for the last rows of `phase_h2` / `phase_h3`: the board is nearly full there, so
/// the 3-ply tree stays small even with more spawn branches kept.
const phase_tight_cutoff: f64 = 1e-4;

/// The mass cut of the `deep_mass` row: 5% of every chance node's mass may be dropped, which is
/// the low-probability tail (the 4s under a wide board) rather than a fixed probability floor.
const mass2_ply_cutoff: f64 = 0.05;

/// The search depth of every `Mode`, one table: rows are in descending `min_empty`, so the
/// first row the board's empty cells reach is its phase. `deep` and `deep3` are one row each, which is
/// what keeps their behavior exactly the pre-#157 search.
const phase_schedules = struct {
    const deep = [_]Phase{.{ .min_empty = 0, .ply = 2, .cutoff = full_width_cutoff }};
    const deep3 = [_]Phase{.{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff }};
    /// : one row, `deep3` plus one more own move and spawn layer at the same cut, so the only
    /// difference from `deep3` is the extra ply.
    const deep4 = [_]Phase{.{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff }};
    /// : the `deep3` tree with the cut spawn children evaluated one own-move layer shallower.
    const deep3_recover = [_]Phase{.{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff }};
    /// : one row, the `deep` tree with the cumulative-mass cut
    const deep_mass = [_]Phase{.{ .min_empty = 0, .ply = 2, .cutoff = full_width_cutoff, .mass_cutoff = mass2_ply_cutoff }};
    /// `deep3`'s 1e-2 cut plus the same 5% mass cut at every chance node.
    const deep3_mass = [_]Phase{.{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff, .mass_cutoff = mass2_ply_cutoff }};
    const phase_h1 = [_]Phase{
        .{ .min_empty = 8, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff },
    };
    const phase_h2 = [_]Phase{
        .{ .min_empty = 8, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 5, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 3, .cutoff = phase_tight_cutoff },
    };
    const phase_h3 = [_]Phase{
        .{ .min_empty = 10, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 6, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 3, .cutoff = phase_tight_cutoff },
    };
    /// : `deep3` is the baseline and the only row that changes is the very end, so the rows above
    /// the 3-empty boundary are one row. 4-ply keeps the `deep3` cut because the tree it searches is
    /// already tiny — at 2 empties it is a handful of spawns, not a midgame branching factor.
    const phase_h4 = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    /// `phase_h4`'s two rows with `mass2_ply_cutoff` on each (#433). The ply and the 1e-2 spawn cut are
    /// the same, so the only difference from `phase_h4` is the chance mass that is dropped.
    const phase_h4_mass = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff, .mass_cutoff = mass2_ply_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff, .mass_cutoff = mass2_ply_cutoff },
    };
    const phase_h5 = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 5, .cutoff = deep3_cutoff },
    };
    const phase_h4f = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = full_width_cutoff },
    };
    const phase_e3 = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff },
    };
    const phase_e4 = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    /// 2-ply at >=2 empties, 4-ply (1e-2 cut) on only the 2 best root moves by a 2-ply pre-rank at <=1 empty.
    const top2_e1 = [_]Phase{
        .{ .min_empty = 2, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 2e-2, .root_topk = 2 },
    };
    const top2_mid3 = [_]Phase{
        .{ .min_empty = 7, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 3, .ply = 3, .cutoff = 2e-2, .mass_cutoff = mass2_ply_cutoff, .root_topk = 2 },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff, .root_topk = 2 },
    };
    /// Like phase_e4 (2-ply full width at >=3 empties), but the endgame 4-ply cut branches are kept at
    /// one own-move shallower with their original probabilities instead of dropped and renormalized.
    const e4_rec = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-2, .recover_cut = true },
    };
    const e4_rec_all = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = 3e-2, .recover_cut = true },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-2, .recover_cut = true },
    };
    const e4_rec_all_norm = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = 1.2e-3, .recover_cut = true, .normalize_cprob = true },
        .{ .min_empty = 0, .ply = 4, .cutoff = 1.2e-3, .recover_cut = true, .normalize_cprob = true },
    };
    const e4_rec_all_norm3 = [_]Phase{
        .{ .min_empty = 4, .ply = 2, .cutoff = 1.2e-3, .recover_cut = true, .normalize_cprob = true },
        .{ .min_empty = 0, .ply = 4, .cutoff = 1.2e-3, .recover_cut = true, .normalize_cprob = true },
    };
    const m3rec = [_]Phase{
        .{ .min_empty = 7, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 3, .ply = 3, .cutoff = 2e-2, .mass_cutoff = mass2_ply_cutoff, .root_topk = 2 },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-2, .recover_cut = true },
    };
    const phase_e3w = [_]Phase{
        .{ .min_empty = 4, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 3, .cutoff = deep3_cutoff },
    };
    const phase_e4n = [_]Phase{
        .{ .min_empty = 2, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_e34 = [_]Phase{
        .{ .min_empty = 4, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_e4w = [_]Phase{
        .{ .min_empty = 4, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_e4f = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = full_width_cutoff },
    };
    const phase_e4c30 = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-2 },
    };
    const phase_e4c3 = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-3 },
    };
    const phase_e5n = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 2, .ply = 4, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 5, .cutoff = deep3_cutoff },
    };
    const phase_e5 = [_]Phase{
        .{ .min_empty = 3, .ply = 2, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 5, .cutoff = deep3_cutoff },
    };
    const phase_e4_3f = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = full_width_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_e4_3t = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = 3e-3 },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_h4c3 = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-3 },
    };
    const phase_h5z = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 1, .ply = 4, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 5, .cutoff = deep3_cutoff },
    };
    const phase_h4b = [_]Phase{
        .{ .min_empty = 5, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 3, .ply = 4, .cutoff = deep3_cutoff, .big_min = 2 },
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_h5n = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 2, .ply = 4, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 5, .cutoff = deep3_cutoff },
    };
    const phase_h4w = [_]Phase{
        .{ .min_empty = 4, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = deep3_cutoff },
    };
    const phase_h4c30 = [_]Phase{
        .{ .min_empty = 3, .ply = 3, .cutoff = deep3_cutoff },
        .{ .min_empty = 0, .ply = 4, .cutoff = 3e-2 },
    };
};

/// Rows `mode` searches with, in the order they are matched; empty for the 1-ply modes.
fn schedule(mode: Mode) []const Phase {
    return switch (mode) {
        .greedy, .chance => &.{},
        .deep => &phase_schedules.deep,
        .deep3 => &phase_schedules.deep3,
        .deep4 => &phase_schedules.deep4,
        .deep3_recover => &phase_schedules.deep3_recover,
        .deep_mass => &phase_schedules.deep_mass,
        .deep3_mass => &phase_schedules.deep3_mass,
        .phase_h1 => &phase_schedules.phase_h1,
        .phase_h2 => &phase_schedules.phase_h2,
        .phase_h3 => &phase_schedules.phase_h3,
        .phase_h4 => &phase_schedules.phase_h4,
        .phase_e3 => &phase_schedules.phase_e3,
        .phase_e4 => &phase_schedules.phase_e4,
        .top2_e1 => &phase_schedules.top2_e1,
        .top2_mid3 => &phase_schedules.top2_mid3,
        .e4_rec => &phase_schedules.e4_rec,
        .e4_rec_all => &phase_schedules.e4_rec_all,
        .e4_rec_all_norm => &phase_schedules.e4_rec_all_norm,
        .e4_rec_all_norm3 => &phase_schedules.e4_rec_all_norm3,
        .m3rec => &phase_schedules.m3rec,
        .phase_e3w => &phase_schedules.phase_e3w,
        .phase_e4n => &phase_schedules.phase_e4n,
        .phase_e34 => &phase_schedules.phase_e34,
        .phase_e4w => &phase_schedules.phase_e4w,
        .phase_e4f => &phase_schedules.phase_e4f,
        .phase_e4c30 => &phase_schedules.phase_e4c30,
        .phase_e4c3 => &phase_schedules.phase_e4c3,
        .phase_e5n => &phase_schedules.phase_e5n,
        .phase_e5 => &phase_schedules.phase_e5,
        .phase_e4_3f => &phase_schedules.phase_e4_3f,
        .phase_e4_3t => &phase_schedules.phase_e4_3t,
        .phase_h4_mass => &phase_schedules.phase_h4_mass,
        .phase_h5 => &phase_schedules.phase_h5,
        .phase_h4f => &phase_schedules.phase_h4f,
        .phase_h4c3 => &phase_schedules.phase_h4c3,
        .phase_h4c30 => &phase_schedules.phase_h4c30,
        .phase_h4w => &phase_schedules.phase_h4w,
        .phase_h5n => &phase_schedules.phase_h5n,
        .phase_h5z => &phase_schedules.phase_h5z,
        .phase_h4b => &phase_schedules.phase_h4b,
    };
}

/// `Search` runs full width at `cutoff = 0`; the table spells that as `full_width_cutoff` because no
/// branch probability reaches it. Converted once, where a row becomes a search.
fn searchCutoff(cutoff: f64) f64 {
    return if (cutoff >= full_width_cutoff) 0 else cutoff;
}

/// `searchCutoff` for the mass cut: `0` and its full-width spelling 1 both mean keep everything.
fn searchMassCutoff(mass_cutoff: f64) f64 {
    return if (mass_cutoff >= full_width_cutoff) 0 else mass_cutoff;
}

/// The row that applies to `board` under the search `mode`, in `Search`'s own units. Rows are in
/// descending `min_empty` and every schedule ends at 0, so one row always matches.
pub fn phaseDepth(mode: Mode, board: Board) Depth {
    const rows = schedule(mode);
    std.debug.assert(rows.len != 0);
    const empties = countEmpty(board);
    var big: ?u8 = null;
    for (rows) |row| {
        if (row.big_min != 0 and big == null) big = bigTiles(board);
        if (empties >= row.min_empty and (row.big_min == 0 or big.? >= row.big_min)) return .{
            .ply = row.ply,
            .root_topk = row.root_topk,
            .cutoff = searchCutoff(row.cutoff),
            .mass_cutoff = searchMassCutoff(row.mass_cutoff),
            .risk_weight = row.risk_weight,
            .recover_cut_branches = row.recover_cut or mode == .deep3_recover,
            .normalize_cprob = row.normalize_cprob,
            .sample = row.sample,
            .sample_min_depth = row.sample_min_depth,
        };
    }
    unreachable; // every schedule ends with min_empty = 0
}

fn searchDepth(mode: Mode, board: Board, omit_leaf_reward: bool) Depth {
    var depth = phaseDepth(mode, board);
    depth.omit_leaf_reward = omit_leaf_reward;
    return depth;
}

/// Score one root branch using the same fixed horizon and cutoff as the serial deep search.
pub fn scoreRootMove(net: *const Net, state: GameState, mode: Mode, dir: Direction, cache: *ValueCache) ?f64 {
    return scoreRootMoveValue(.{ .single = net }, state, mode, dir, cache);
}

/// `scoreRootMove` for any `Value`, so the f32 build scores root branches with the f32 net (#348).
pub fn scoreRootMoveValue(vfn: Value, state: GameState, mode: Mode, dir: Direction, cache: *ValueCache) ?f64 {
    // Every scheduled mode has a fixed horizon for the board in front of it, so its root branches
    // are comparable one at a time. The 1-ply modes have no schedule and no root score (#135).
    if (schedule(mode).len == 0) return null;
    const depth = searchDepth(mode, state.board, false);
    // Selective-root schedules score only a pre-ranked subset of directions: a lone direction's
    // score is not comparable across worker calls and is never used standalone.
    if (depth.root_topk > 0) return null;
    const nodes: ?*NodeCache = if (depth.ply >= 3) blk: {
        const table = sharedNodeCache();
        table.clear();
        break :blk table;
    } else null;
    var search = newSearch(vfn, cache, nodes, depth, false, 0);
    return rootMoveScore(&search, state, dir);
}

pub fn bestMove(net: *const Net, state: GameState, mode: Mode) ?Direction {
    return bestMoveValue(.{ .single = net }, state, mode);
}

/// `bestMove` for a single or staged value function.
pub fn bestMoveValue(vfn: Value, state: GameState, mode: Mode) ?Direction {
    var stats: Stats = .{};
    return bestMoveWithCacheValue(vfn, state, mode, &stats, sharedValueCache());
}

/// `bestMove` plus search counters (leaves = `forward` evaluations, hits = value-cache reuse).
/// Uses a fresh cache per call, so the counters describe exactly this search.
pub fn bestMoveWithStats(net: *const Net, state: GameState, mode: Mode, stats: *Stats) ?Direction {
    var cache: ValueCache = .{};
    return bestMoveWithCache(net, state, mode, stats, &cache);
}

/// `bestMoveWithStats` with a caller-owned cache: reuse it across moves for speed.
/// A warm cache returns the same moves as a fresh one — only faster.
pub fn bestMoveWithCache(net: *const Net, state: GameState, mode: Mode, stats: *Stats, cache: *ValueCache) ?Direction {
    return bestMoveWithCacheValue(.{ .single = net }, state, mode, stats, cache);
}

pub fn bestMoveWithCacheValue(vfn: Value, state: GameState, mode: Mode, stats: *Stats, cache: *ValueCache) ?Direction {
    return bestMoveWithCacheValueOpts(vfn, state, mode, stats, cache, .{});
}

/// `bestMoveWithCacheValue` with the search options: `sym_leaf` averages every leaf, and
/// `id_budget` swaps the fixed-depth search for a node-budgeted iterative deepening.
/// `rerank` re-scores the top two moves of a near tie with a foreign evaluator.
pub fn bestMoveWithCacheValueOpts(vfn: Value, state: GameState, mode: Mode, stats: *Stats, cache: *ValueCache, opts: Options) ?Direction {
    const rerank = activeRerank(opts.rerank, state.board);
    // `.greedy` / `.chance` have no phase schedule (and no search), so only search modes resolve a depth.
    var depth: Depth = undefined;
    var searching = false;
    switch (mode) {
        .greedy, .chance => {},
        else => {
            depth = searchDepth(mode, state.board, opts.omit_leaf_reward);
            if (opts.cutoff) |cutoff| depth.cutoff = cutoff;
            if (opts.corner_weight != 0) depth.corner_weight = opts.corner_weight;
            if (opts.tail_weight != 0) depth.tail_weight = opts.tail_weight;
            if (opts.pad_margin != 0) depth.pad_margin = opts.pad_margin;
            depth.transpose_leaf = opts.transpose_leaf;
            depth.leaf_scale = opts.leaf_scale;
            if (opts.sample) |sample| depth.sample = sample;
            depth.sample_seed = opts.sample_seed;
            depth.sample_min_depth = opts.sample_min_depth;
            depth.stratified_cells = opts.stratified_cells;
            searching = true;
        },
    }
    // : one interior-node table per top-level search, cleared here because settings and net are
    // not part of its key (a table surviving a weight update would price boards with the old net).
    // : 3-ply and deeper default to the table (same moves, ~40% cheaper); 2-ply keeps no table.
    const nodes: ?*NodeCache = if (opts.node_tt orelse (searching and depth.ply >= 3)) blk: {
        const table = sharedNodeCache();
        table.clear();
        break :blk table;
    } else null;
    // : a node budget means iterative deepening. `mode` only sets the first iteration's depth (its
    // phase row, so `.deep` starts at ply 2 and `.deep3` at ply 3) and the spawn cut every ply keeps.
    if (opts.id_budget) |budget| {
        const dir = switch (mode) {
            .greedy, .chance => if (pickMoveValue(vfn, state, false)) |p| p.dir else null,
            .deep, .deep3, .deep4, .deep3_recover, .deep_mass, .deep3_mass, .phase_h1, .phase_h2, .phase_h3, .phase_h4, .phase_e3, .phase_e4, .top2_e1, .top2_mid3, .e4_rec, .m3rec, .e4_rec_all, .e4_rec_all_norm, .e4_rec_all_norm3, .phase_e3w, .phase_e4n, .phase_e34, .phase_e4w, .phase_e4f, .phase_e4c30, .phase_e4c3, .phase_e5n, .phase_e5, .phase_e4_3f, .phase_e4_3t, .phase_h4_mass, .phase_h5, .phase_h4f, .phase_h4c3, .phase_h4c30, .phase_h4w, .phase_h5n, .phase_h5z, .phase_h4b => deepMoveId(vfn, state, stats, cache, nodes, depth, budget, opts.sym_leaf, rerank, opts.risk_weight, opts.id_margin).dir,
        };
        // a budget too small for one full iteration still has to answer with a legal move
        return dir orelse firstLegalMove(state);
    }
    return switch (mode) {
        .greedy => if (pickMoveValue(vfn, state, false)) |p| p.dir else null,
        .chance => chanceMove(vfn, state),
        // every search mode takes its (ply, cutoff, mass cutoff) for this board from the phase table
        .deep, .deep3, .deep4, .deep3_recover, .deep_mass, .deep3_mass, .phase_h1, .phase_h2, .phase_h3, .phase_h4, .phase_e3, .phase_e4, .top2_e1, .top2_mid3, .e4_rec, .m3rec, .e4_rec_all, .e4_rec_all_norm, .e4_rec_all_norm3, .phase_e3w, .phase_e4n, .phase_e34, .phase_e4w, .phase_e4f, .phase_e4c30, .phase_e4c3, .phase_e5n, .phase_e5, .phase_e4_3f, .phase_e4_3t, .phase_h4_mass, .phase_h5, .phase_h4f, .phase_h4c3, .phase_h4c30, .phase_h4w, .phase_h5n, .phase_h5z, .phase_h4b => deepMove(vfn, state, stats, cache, nodes, depth, opts.sym_leaf, rerank, opts.risk_weight),
    };
}

/// The tiles a staged eval measures a reach of (`GAME2048_EVAL_TRACE`, #410), ascending. A rung stage
/// targets twice its rung, so these are exactly the targets `scripts/stage-eval.sh` asks for.
pub const reach_targets = [_]core.Tile{ 2048, 4096, 8192, 16384 };
pub const reach_slot_count = reach_targets.len;

pub const PlayResult = struct {
    score: u32,
    max_tile: core.Tile,
    moves: u32,
    /// Score and moves after the move that first brought 8192 onto the board (0 if not reached).
    post_8192_score: u32 = 0,
    post_8192_moves: u32 = 0,
    /// (#410) How many moves the game had played when each of `reach_targets` first stood on the board,
    /// in `reach_targets` order. 0 means "already there after move 0", not "never": a game that does not
    /// reach a target keeps 0 in that slot, so read it with `max_tile` / the trace's `best=`.
    reach_moves: [reach_slot_count]u32 = @splat(0),
    /// (#409) The score the start board had already banked, copied from `Options.start_score`. `score`
    /// stays the tail (the moves this game played), so `banked + score` is the whole game's score.
    banked: u32 = 0,
    /// Near-tie reranks checked by the active foreign evaluator, and how many changed the move.
    rerank_checks: u64 = 0,
    rerank_changes: u64 = 0,
    /// `forward` leaf evaluations summed over the game (0 for modes that do not search).
    leaves: u64 = 0,
    /// Interior-node lookups and hits summed over the game (#263; both 0 for a 2-ply search or with
    /// `Options.node_tt = false`).
    node_probes: u64 = 0,
    node_hits: u64 = 0,
    /// Interior value and chance nodes expanded, and the spawn branches they enumerated.
    value_nodes: u64 = 0,
    chance_nodes: u64 = 0,
    branches: u64 = 0,
    /// The board the game ended on (the tape replay test compares it). Zero for callers that
    /// build a `PlayResult` without playing (the expectimax row of `nn_main`).
    board: Board = std.mem.zeroes(Board),
    /// (#336) Stopped at the caller's time budget. Partial score/tile/moves are diagnostics only.
    timed_out: bool = false,
    /// (#418) Ended at the move that first brought `Options.stop_at_tile` onto the board, so `score`
    /// and `moves` are partial. Only set when the caller asked for that; a game that never reached
    /// the tile plays to game over and leaves this false.
    stopped_early: bool = false,
};

/// (#410) The moves each target first stood on the board at, plus the 8192 bookkeeping the post-8192
/// score and move split needs. `observe` is called at the top of every play loop, before the move, so a
/// target counts as reached by the moves *played so far* - the same convention `moves_at_8192` had.
const ReachTracker = struct {
    moves: [reach_slot_count]u32 = @splat(0),
    next: usize = 0,
    reached_8192: bool = false,
    score_at_8192: u32 = 0,
    moves_at_8192: u32 = 0,
    /// (#418) The caller's `Options.stop_at_tile` ended the game, so `score` and `moves` are the
    /// values at that move. The reach slots are complete: every target below it was stamped first.
    stopped: bool = false,

    fn observe(self: *ReachTracker, board: core.Board, score: u32, played: u32) void {
        while (self.next < reach_slot_count and core.maxTile(board) >= reach_targets[self.next]) {
            if (reach_targets[self.next] == 8192) {
                self.reached_8192 = true;
                self.score_at_8192 = score;
                self.moves_at_8192 = played;
            }
            self.moves[self.next] = played;
            self.next += 1;
        }
    }
};

/// Play one game to game over with the network policy.
pub fn play(net: *const Net, rng: std.Random, mode: Mode) PlayResult {
    return playValue(.{ .single = net }, rng, mode);
}

/// `play` for a single or staged value function.
pub fn playValue(vfn: Value, rng: std.Random, mode: Mode) PlayResult {
    return playValueOpts(vfn, rng, mode, .{});
}

/// `playValue` with the search options: `sym_leaf` averages every search leaf over the 8
/// dihedral transforms. Modes without a search (`.greedy`, `.chance`) are unchanged.
pub fn playValueOpts(vfn: Value, rng: std.Random, mode: Mode, opts: Options) PlayResult {
    var stats: Stats = .{};
    return playWithOptsValue(vfn, rng, mode, &stats, opts);
}

pub fn playWithStats(net: *const Net, rng: std.Random, mode: Mode, stats: *Stats) PlayResult {
    return playWithStatsValue(.{ .single = net }, rng, mode, stats);
}

pub fn playWithStatsValue(vfn: Value, rng: std.Random, mode: Mode, stats: *Stats) PlayResult {
    return playWithOptsValue(vfn, rng, mode, stats, .{});
}

/// `playWithStatsValue` with the search options.
pub fn playWithOptsValue(vfn: Value, rng: std.Random, mode: Mode, stats: *Stats, opts: Options) PlayResult {
    const start = gameStartTime(opts.game_time_limit_ns);
    var state = if (opts.start_board) |board| GameState{ .board = board, .score = 0 } else GameState.gameStart(rng);
    var moves: u32 = 0;
    var timed_out = false;
    var reach: ReachTracker = .{};
    var move_stats: Stats = .{};
    var cache: ValueCache = .{}; // one workspace for the whole game (issue #88)
    while (true) {
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) {
            timed_out = true;
            break;
        }
        reach.observe(state.board, state.score, moves);
        // (#418) An arc eval asks whether the target arrived, not what happened after it did: once
        // the board holds `stop_at_tile`, the rest of the game costs wall time and cannot change the
        // reach decision, so the caller can end it here. `moves` counts the moves played, which is
        // the same number `ReachTracker` just stamped, so `reach_moves` and `moves=` agree with a
        // game that played on.
        if (opts.stop_at_tile != 0 and core.maxTile(state.board) >= opts.stop_at_tile) {
            reach.stopped = true;
            break;
        }
        move_stats = .{};
        const dir = bestMoveWithCacheValueOpts(vfn, state, mode, &move_stats, &cache, opts) orelse break;
        stats.leaves += move_stats.leaves;
        stats.hits += move_stats.hits;
        stats.value_nodes += move_stats.value_nodes;
        stats.chance_nodes += move_stats.chance_nodes;
        stats.branches += move_stats.branches;
        stats.node_probes += move_stats.node_probes;
        stats.node_hits += move_stats.node_hits;
        stats.rerank_checks += move_stats.rerank_checks;
        stats.rerank_changes += move_stats.rerank_changes;
        _ = state.move(dir, rng);
        moves += 1;
    }
    return .{ .score = state.score, .max_tile = core.maxTile(state.board), .moves = moves, .post_8192_score = if (reach.reached_8192) state.score - reach.score_at_8192 else 0, .post_8192_moves = if (reach.reached_8192) moves - reach.moves_at_8192 else 0, .reach_moves = reach.moves, .banked = opts.start_score, .rerank_checks = stats.rerank_checks, .rerank_changes = stats.rerank_changes, .leaves = stats.leaves, .node_probes = stats.node_probes, .node_hits = stats.node_hits, .value_nodes = stats.value_nodes, .chance_nodes = stats.chance_nodes, .branches = stats.branches, .board = state.board, .timed_out = timed_out, .stopped_early = reach.stopped };
}

/// One spawn of a game: a board-independent random pick and which of the two values the tile had.
/// The pick gives each board an almost-uniform hole choice, even when the policies diverge.
pub const Spawn = struct {
    /// A common random number, uniform over all `u32` values. Both boards map it onto their own
    /// empty cells with `slotFor`. Each hole owns either floor(2^32 / n) or ceil(2^32 / n) picks, so
    /// the distribution is exact when n divides 2^32 and otherwise differs by at most one pick.
    ///
    /// Recording an index and clamping it to the other board's hole count was biased: with 4 holes
    /// on A and 2 on B, A's index 2 and 3 both became B's hole 1, which then took 75% of B's spawns.
    /// Mapping one common pick into nearly equal-width buckets on both boards keeps each marginal
    /// uniform to 32-bit precision — the textbook common-random-numbers construction.
    pick: u32,
    /// 1 for the 1-in-10 draw that spawns a 4, 0 for a 2.
    four: u1,

    pub fn tile(self: Spawn) core.Tile {
        return if (self.four == 1) 4 else 2;
    }

    /// The hole `pick` selects out of `empty_count`, in `spawnRandomTile`'s row-major order. If
    /// `empty_count` does not divide 2^32, bucket sizes differ by one value out of 4,294,967,296.
    pub fn slotFor(pick: u32, empty_count: usize) usize {
        std.debug.assert(empty_count > 0);
        return @intCast((@as(u64, pick) * @as(u64, @intCast(empty_count))) >> 32);
    }

    /// The `pick` that lands in `slot` out of `empty_count` holes (the middle of the bucket).
    pub fn pickFor(slot: usize, empty_count: usize) u32 {
        std.debug.assert(slot < empty_count);
        const lo = (@as(u64, @intCast(slot)) << 32) / @as(u64, @intCast(empty_count));
        const hi = (@as(u64, @intCast(slot + 1)) << 32) / @as(u64, @intCast(empty_count));
        return @intCast((lo + hi) / 2);
    }

    pub fn at(pick: u32, value: core.Tile) Spawn {
        std.debug.assert(value == 2 or value == 4);
        return .{ .pick = pick, .four = @intFromBool(value == 4) };
    }
};

/// Spawn tape for common random numbers: one game's spawn sequence, recorded while policy A
/// plays and replayed while policy B plays the same game. Spawn luck alone is worth ±5,000 points
/// between two seeds (`docs/solver-history.md`), so two policies compared on the same tapes
/// leave only their own difference in the paired statistics.
pub const Tape = struct {
    pub const Recording = enum { record, replay };

    mode: Recording,
    /// Record: room for the game's spawns, `len` entries are written. Replay: the recorded sequence,
    /// `len` = `spawns.len`.
    spawns: []Spawn,
    len: usize = 0,
    cursor: usize = 0,

    pub fn initRecord(spawns: []Spawn) Tape {
        return .{ .mode = .record, .spawns = spawns };
    }

    pub fn initReplay(spawns: []Spawn) Tape {
        return .{ .mode = .replay, .spawns = spawns, .len = spawns.len };
    }

    /// Spawn one tile through the tape. Record mode draws a full-range `u32` pick and then the tile
    /// value, mapping the pick into this board's holes. This intentionally does not promise the same
    /// game as `playValue` with the same seed: `spawnRandomTile` draws a bounded index instead. Replay
    /// mode maps the recorded pick into the replay board and draws nothing while tape entries remain.
    /// Returns false when the board is full, like `spawnRandomTile`.
    fn spawn(self: *Tape, state: *GameState, rng: std.Random) bool {
        switch (self.mode) {
            .record => {
                var empties: [core.BoardCellCount]core.Position = undefined;
                var empty_count: usize = 0;
                for (0..core.BoardSize) |row| for (0..core.BoardSize) |col| {
                    if (state.board[row][col] == 0) {
                        empties[empty_count] = .{ .row = row, .col = col };
                        empty_count += 1;
                    }
                };
                if (empty_count == 0) return false;
                const pick = rng.int(u32);
                const slot = Spawn.slotFor(pick, empty_count);
                const pos = empties[slot];
                const value: core.Tile = if (rng.uintLessThan(u8, 10) == 0) 4 else 2;
                // a full buffer only stops the recording; the game keeps consuming the same rng draws
                if (self.len < self.spawns.len) {
                    self.spawns[self.len] = Spawn.at(pick, value);
                    self.len += 1;
                }
                state.board[pos.row][pos.col] = value;
                return true;
            },
            .replay => {
                // ran out of tape (the replayed game is longer than the recorded one): draw as usual
                // so the game still ends legally; the pair was on the same stream up to here
                if (self.cursor >= self.len) return state.spawnRandomTile(rng);
                const recorded = self.spawns[self.cursor];
                self.cursor += 1;
                // Use the same row-major empty-cell order as `spawnRandomTile`; map the common pick
                // independently for this board so its own holes retain an almost-uniform distribution.
                var empties: [core.BoardCellCount]core.Position = undefined;
                var empty_count: usize = 0;
                for (0..core.BoardSize) |row| for (0..core.BoardSize) |col| {
                    if (state.board[row][col] == 0) {
                        empties[empty_count] = .{ .row = row, .col = col };
                        empty_count += 1;
                    }
                };
                if (empty_count == 0) return false;
                // the same uniform number, mapped onto this board's holes: B draws from its own uniform
                // distribution over its own holes instead of inheriting a clamped index
                const slot = Spawn.slotFor(recorded.pick, empty_count);
                const pos = empties[slot];
                state.board[pos.row][pos.col] = recorded.tile();
                return true;
            },
        }
    }
};

/// Play with a spawn tape. Record mode generates a tape-specific sequence of common random picks;
/// replay mode maps those picks onto this policy's board so two policies can be compared on shared randomness.
pub fn playTapedValue(vfn: Value, rng: std.Random, mode: Mode, tape: *Tape) PlayResult {
    return playTapedValueOpts(vfn, rng, mode, tape, .{});
}

pub fn playTapedValueOpts(vfn: Value, rng: std.Random, mode: Mode, tape: *Tape, opts: Options) PlayResult {
    var stats: Stats = .{};
    return playTapedWithStatsValueOpts(vfn, rng, mode, tape, &stats, opts);
}

/// `playTapedValue` plus search counters. The tape owns the spawns of the whole game, the two start
/// tiles included, and `GameState.move` is spelled out (slide, then a taped spawn) so record mode draws
/// randomness in the same order (cell pick, then tile value) as `move`'s spawn path.
pub fn playTapedWithStatsValue(vfn: Value, rng: std.Random, mode: Mode, tape: *Tape, stats: *Stats) PlayResult {
    return playTapedWithStatsValueOpts(vfn, rng, mode, tape, stats, .{});
}

/// `playTapedWithStatsValue` with the search options, so a tape recorded by one policy can be
/// replayed with a search option on exactly the same spawns.
pub fn playTapedWithStatsValueOpts(vfn: Value, rng: std.Random, mode: Mode, tape: *Tape, stats: *Stats, opts: Options) PlayResult {
    const start = gameStartTime(opts.game_time_limit_ns);
    // `start_board` (#494) plays the tail from that board: the two opening spawns are not drawn, so
    // the tape holds only the spawns of the moves played. Both sides of a `pairrow` pool pair set
    // the same board, so their tapes still line up spawn for spawn.
    var state = if (opts.start_board) |board| GameState{ .board = board, .score = opts.start_score } else blk: {
        var s = GameState.initEmpty();
        _ = tape.spawn(&s, rng);
        _ = tape.spawn(&s, rng);
        break :blk s;
    };
    var moves: u32 = 0;
    var timed_out = false;
    var reach: ReachTracker = .{};
    var move_stats: Stats = .{};
    var cache: ValueCache = .{};
    while (true) {
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) {
            timed_out = true;
            break;
        }
        reach.observe(state.board, state.score, moves);
        // (#418) An arc eval asks whether the target arrived, not what happened after it did: once
        // the board holds `stop_at_tile`, the rest of the game costs wall time and cannot change the
        // reach decision, so the caller can end it here. `moves` counts the moves played, which is
        // the same number `ReachTracker` just stamped, so `reach_moves` and `moves=` agree with a
        // game that played on.
        if (opts.stop_at_tile != 0 and core.maxTile(state.board) >= opts.stop_at_tile) {
            reach.stopped = true;
            break;
        }
        move_stats = .{};
        const dir = bestMoveWithCacheValueOpts(vfn, state, mode, &move_stats, &cache, opts) orelse break;
        stats.leaves += move_stats.leaves;
        stats.hits += move_stats.hits;
        stats.value_nodes += move_stats.value_nodes;
        stats.chance_nodes += move_stats.chance_nodes;
        stats.branches += move_stats.branches;
        stats.node_probes += move_stats.node_probes;
        stats.node_hits += move_stats.node_hits;
        stats.rerank_checks += move_stats.rerank_checks;
        stats.rerank_changes += move_stats.rerank_changes;
        const result = state.slideTrusted(dir);
        if (result.changed) _ = tape.spawn(&state, rng);
        moves += 1;
    }
    return .{ .score = state.score, .max_tile = core.maxTile(state.board), .moves = moves, .post_8192_score = if (reach.reached_8192) state.score - reach.score_at_8192 else 0, .post_8192_moves = if (reach.reached_8192) moves - reach.moves_at_8192 else 0, .reach_moves = reach.moves, .banked = opts.start_score, .rerank_checks = stats.rerank_checks, .rerank_changes = stats.rerank_changes, .leaves = stats.leaves, .node_probes = stats.node_probes, .node_hits = stats.node_hits, .value_nodes = stats.value_nodes, .chance_nodes = stats.chance_nodes, .branches = stats.branches, .board = state.board, .timed_out = timed_out, .stopped_early = reach.stopped };
}

/// Move agreement of two values on the exact board states visited by policy A. The same state is
/// scored by B only as a probe; A alone still advances the taped game, so this is a policy diagnostic
/// rather than a second play. Existing score pairing replays that tape with B below.
pub const PhaseAgreement = struct {
    compared: [learning_phase_count]u64 = @splat(0),
    disagree: [learning_phase_count]u64 = @splat(0),

    pub fn observe(self: *PhaseAgreement, board: Board, same_move: bool) void {
        const phase: usize = @backingInt(learningPhaseOf(board));
        self.compared[phase] += 1;
        if (!same_move) self.disagree[phase] += 1;
    }
};

/// `playTapedValueOpts` plus an opt-in same-state policy probe. Every probe is grouped by board phase;
/// A's spawn tape and search counters are unchanged. B's search runs only to compare its selected move.
pub fn playTapedPhaseProbeValueOpts(a: Value, b: Value, rng: std.Random, mode: Mode, tape: *Tape, opts: Options, phase: *PhaseAgreement) PlayResult {
    const start = gameStartTime(opts.game_time_limit_ns);
    var state = GameState.initEmpty();
    _ = tape.spawn(&state, rng);
    _ = tape.spawn(&state, rng);
    var moves: u32 = 0;
    var timed_out = false;
    var stats: Stats = .{};
    var move_stats: Stats = .{};
    var probe_stats: Stats = .{};
    var a_cache: ValueCache = .{};
    var b_cache: ValueCache = .{};
    while (true) {
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) {
            timed_out = true;
            break;
        }
        move_stats = .{};
        probe_stats = .{};
        const a_dir = bestMoveWithCacheValueOpts(a, state, mode, &move_stats, &a_cache, opts) orelse break;
        const b_dir = bestMoveWithCacheValueOpts(b, state, mode, &probe_stats, &b_cache, opts);
        phase.observe(state.board, b_dir == @as(?Direction, a_dir));
        stats.leaves += move_stats.leaves;
        stats.hits += move_stats.hits;
        stats.value_nodes += move_stats.value_nodes;
        stats.chance_nodes += move_stats.chance_nodes;
        stats.branches += move_stats.branches;
        stats.node_probes += move_stats.node_probes;
        stats.node_hits += move_stats.node_hits;
        const result = state.slideTrusted(a_dir);
        if (result.changed) _ = tape.spawn(&state, rng);
        moves += 1;
    }
    return .{ .score = state.score, .max_tile = core.maxTile(state.board), .moves = moves, .leaves = stats.leaves, .node_probes = stats.node_probes, .node_hits = stats.node_hits, .value_nodes = stats.value_nodes, .chance_nodes = stats.chance_nodes, .branches = stats.branches, .board = state.board, .timed_out = timed_out };
}

/// Paired comparison of two policies on the same spawn tape: `diffs[i]` is `score_b - score_a`
/// of game `i`, summarized as mean ± standard error over the games themselves (not over seed ranges,
/// which would make a single range's stderr 0 and hide the pairing).
pub const PairSummary = struct {
    games: usize = 0,
    mean: f64 = 0,
    stderr: f64 = 0,
    /// Games where B scored above A, and games where it scored below A (ties in neither).
    better: usize = 0,
    worse: usize = 0,
};

/// Aggregate the per-game score differences of a paired run; the mean is the paired effect and the
/// standard error is its uncertainty (the paired design shrinks it, which is the point of ).
pub fn pairStats(diffs: []const f64) PairSummary {
    var out: PairSummary = .{ .games = diffs.len };
    if (diffs.len == 0) return out;
    const st = meanStderr(diffs);
    out.mean = st.mean;
    out.stderr = st.stderr;
    for (diffs) |d| {
        if (d > 0) out.better += 1 else if (d < 0) out.worse += 1;
    }
    return out;
}

/// Buckets for the training diagnostic: empty cells 0..3, 4..7, 8+; moves left 0..9, 10..29, 30+.
pub fn emptyBucket(empties: usize) usize {
    return if (empties <= 3) 0 else if (empties <= 7) 1 else 2;
}

pub fn distBucket(moves_left: usize) usize {
    return if (moves_left < 10) 0 else if (moves_left < 30) 1 else 2;
}

/// Max-tile buckets of the deep-position diagnostic: <=256, 512, 1024, 2048, 4096, 8192+.
/// The tail beyond 4096 is where the value error is concentrated, so the table has to show
/// how many training steps ever reach it.
pub const tile_buckets = 6;

pub const learning_phase_count: usize = 3;
pub const LearningPhase = enum(usize) { opening = 0, middle = 1, terminal = 2 };

/// Broad learning phase for diagnostics only. It uses board contents, never accumulated score:
/// opening before 1024, middle through 4096, terminal at 8192+.
pub fn learningPhaseOf(board: Board) LearningPhase {
    const max_tile = core.maxTile(board);
    if (max_tile < 1024) return .opening;
    if (max_tile < 8192) return .middle;
    return .terminal;
}

pub fn tileBucket(max_tile: core.Tile) usize {
    if (max_tile <= 256) return 0;
    if (max_tile <= 512) return 1;
    if (max_tile <= 1024) return 2;
    if (max_tile <= 2048) return 3;
    if (max_tile <= 4096) return 4;
    return 5;
}

/// Per-bucket sums over the training steps: TD error |target - V(s)| and value change V(s_{t+1}) - V(s_t).
pub const Diag = struct {
    pub const Stat = struct { count: u64 = 0, abs_err: f64 = 0, drop: f64 = 0 };
    /// Steps still inside the last-30 window; their distance to game over is not known until the game ends.
    const Pending = struct { empties: usize, err: f64, drop: f64 };
    const window = 30;

    stats: [3][3]Stat = @splat(@splat(.{})),
    /// Steps and |TD error| by max tile. No window: the bucket of an afterstate is known at once.
    tiles: [tile_buckets]Stat = @splat(.{}),
    ring: [window]Pending = undefined,
    pushed: usize = 0,

    pub fn add(self: *Diag, empties: usize, moves_left: usize, err: f64, drop: f64) void {
        const s = &self.stats[emptyBucket(empties)][distBucket(moves_left)];
        s.count += 1;
        s.abs_err += err;
        s.drop += drop;
    }

    /// Record one training step of the current game (the afterstate it trained). Steps older than the
    /// window are at least 30 moves from the end.
    pub fn push(self: *Diag, after: Board, err: f64, drop: f64) void {
        const empties = countEmpty(after);
        const tile = &self.tiles[tileBucket(core.maxTile(after))];
        tile.count += 1;
        tile.abs_err += err;
        if (self.pushed >= window) {
            const old = self.ring[self.pushed % window];
            self.add(old.empties, window, old.err, old.drop);
        }
        self.ring[self.pushed % window] = .{ .empties = empties, .err = err, .drop = drop };
        self.pushed += 1;
    }

    /// Call at game end: flush the window with the known distances, then reset for the next game.
    pub fn finish(self: *Diag) void {
        const n = self.pushed;
        for (n -| window..n) |i| {
            const p = self.ring[i % window];
            self.add(p.empties, n - 1 - i, p.err, p.drop);
        }
        self.pushed = 0;
    }
};

/// Thin alias so the existing `nn.countEmpty` callers (training diagnostics, replay buckets) keep
/// compiling; the scan itself is the core board predicate.
/// Tiles of 1024 or more on the board: one row of the ladder that `phase_h4b` wants to see before it
/// spends an extra ply on a tight board (#381).
pub fn bigTiles(board: Board) u8 {
    var n: u8 = 0;
    for (board) |row| for (row) |v| {
        if (v >= 1024) n += 1;
    };
    return n;
}

pub fn countEmpty(board: Board) usize {
    return core.countEmpty(board);
}

/// TD target of the per-move trainer; see `Options.target`.
pub const Target = enum { td1, search2 };

/// Self-play policy of the per-move trainer; see `Options.selfplay`.
pub const SelfPlay = enum { greedy1, deep2 };

/// Process-wide self-play policy override (#484). `null` leaves each variant's own choice alone, so every
/// older seed stays bit-identical; `nn_main` sets it from `GAME2048_SELFPLAY=p2` so the start-mix trainer
/// can visit the boards the served 2-ply policy visits without a new variant.
pub var selfplay_override: ?SelfPlay = null;

/// Default upper bound on the moves of one self-play game. A healthy game ends in a few
/// thousand moves, so this is far past anything normal; a game that reaches it is pathological.
pub const default_move_cap: u32 = 100_000;

const clockNow = game_limit.clockNow;
const gameStartTime = game_limit.start;

fn gameTimeLimitReached(start: std.Io.Timestamp, limit_ns: ?u64) bool {
    return game_limit.reached(start, limit_ns);
}

/// Opt-in training variants. The default `.{}` is the plain per-move TD(0) of `trainGame`; every
/// option whose default is 0/false/null leaves that path bit-identical.
pub const Options = struct {
    /// Upper bound on the moves of one self-play game, 0 = no cap. Reaching it ends the game with
    /// `GameResult.capped = true` and trains nothing more, and the CLI stops the run before the
    /// checkpoint write. Without it one pathological game can hang a batch for the whole run.
    move_cap: u32 = default_move_cap,
    /// Candidate : adaptive target normalization for the plain TD(0) path only.
    popart: ?*PopArtState = null,
    /// (#336) One game's wall-clock budget; null leaves library calls unlimited. The CLI sets it.
    game_time_limit_ns: ?u64 = null,
    /// (#418) End the game at the move that first leaves this tile or a larger one on the board;
    /// 0 = play to game over. Only the arc evals set it (`scripts/stage-eval.sh`): they ask whether
    /// the target arrived, and once it has, the rest of the game costs wall time without moving that
    /// answer. The game's `score` and `moves` are then partial, so `PlayResult.stopped_early` marks
    /// it and nothing that needs an end-of-game score may read such a result.
    stop_at_tile: core.Tile = 0,
    /// Candidate (#321): TD(0) whose target is the expectation over every spawn outcome of the pending
    /// afterstate instead of the one tile the game actually drew. Each empty cell is equally likely and
    /// the tile is 2 with p = 0.9 and 4 with p = 0.1, so the weights sum to 1; every branch is priced
    /// with the same greedy 1-ply `reward + V` the sampled target bootstraps from, with the weights
    /// frozen. The enumeration reads the net only, so it draws nothing from the game's spawn rng and
    /// the spawns, and the moves every seed plays, stay those of the sampled run. Plain per-move TD(0)
    /// with the `greedy1` policy only, see `expectedSpawnIsPlainTd1`.
    expected_spawn: bool = false,
    /// With `expected_spawn`, average over only this many spawn cells instead of every empty cell
    /// (#360): K cells are chosen deterministically from a hash of the afterstate, so no rng is drawn
    /// and the spawn tape is unchanged. 0 = every empty cell (the #321 behaviour, bit-identical).
    expected_spawn_cells: u8 = 0,
    /// Candidate A: no per-move update during the game; afterwards train every stored afterstate from last to first.
    backward: bool = false,
    /// After the game, re-train the last `replay_k` afterstates once more (0 = off), oldest first.
    replay_k: usize = 0,
    /// Learning rate of that replay pass, as a factor of the training lr.
    replay_lr_scale: f64 = 0.5,
    /// Frozen bootstrap net: the V of the next afterstate in every TD target (online TD, priority
    /// replay, backward/replay sweeps) comes from this net instead of the live one. Self-play still
    /// moves and ranks by the live net, so policy and spawn tape are unchanged. The caller owns the net
    /// and must not mutate it during a parallel batch.
    target_net: ?*const Net = null,
    /// Prioritized replay buffer; null = off. Normal per-move updates run as well.
    priority: ?*Priority = null,
    /// With `priority`, the `m` extra updates draw uniformly from entries with 4..7 empty cells
    /// (midgame) instead of by |TD error|.
    midgame: bool = false,
    /// With `priority`, keep the uniform share over the whole buffer and draw the rest by |TD error|
    /// from the 4..7 empty-cell bucket only.
    midmix: bool = false,
    /// Probability that a self-play move is a uniformly random legal move instead of the policy's
    /// pick. Widens the state distribution; such a move's TD target is the usual `reward + V(after)`.
    explore: f64 = 0,
    /// With `warm_open` > 0 the first `warm_open` moves of every game are random and train nothing;
    /// they never enter a TD target, so only the start distribution widens (unlike `explore`).
    warm_open: u32 = 0,
    /// Apply every per-move TD update to all 8 dihedral transforms of the afterstate, with the same
    /// target (8 samples per visited board, deterministic).
    symmetry: bool = false,
    /// Apply each per-move TD update to one uniformly random dihedral transform of the afterstate.
    /// Keeps one update per move, at `base`'s cost, but draws one rng value per update, so the self-play
    /// spawn stream differs from `base` after the first move.
    rsym: bool = false,
    /// Draw one random dihedral transform per per-move TD update and apply it to both the trained
    /// afterstate and the target's next board, so the update is that of the rotated transition. A
    /// terminal target is the reward alone and is not rotated. Draws one rng value per update.
    rtgt: bool = false,
    /// Half the per-move TD updates train the transposed board instead of the board itself (#362).
    /// The transpose is the one non-trivial transform that keeps the largest tile in its corner, so
    /// this doubles the data without mixing two policies' values, unlike `rsym` (8-way) or `#178`.
    /// Draws one rng value per update, so the spawn stream differs from `base` after the first move.
    transpose_updates: bool = false,
    /// Potential-based reward shaping with `Phi(board) = shape_c * countEmpty(board) / 15` and
    /// gamma = 1: the target becomes `reward + Phi(next.after) - Phi(p.after) + V(next.after)`
    /// (`reward - Phi(p.after)` when terminal). `0` returns the raw reward through a branch, not
    /// `reward + 0.0`, so `base`/`par` stay bit-identical. Only the per-move `td1` + `greedy1` path
    /// implements it; `validateOptions` refuses combinations that would silently drop the shape.
    shape_c: f64 = 0,
    /// Reward every move with -1 and sweep the afterstates backward at game over, so the net learns
    /// V ≈ -(moves to game over) and the policy plays the fastest game over (a death net). With -1 per
    /// move the TD target is the same for every board, so this must keep the backward full return:
    /// plain TD(0) collapses the net to a constant.
    death: bool = false,
    /// TD(lambda) with accumulating eligibility traces over the parameters; 0 = TD(0).
    lambda: f64 = 0,
    /// TD(lambda) over the `replay_k` sweep `trainAfter` runs: one accumulating trace across the whole
    /// sweep instead of K independent one-step updates. `0` keeps the TD(0) sweep bit for bit;
    /// `replay_k = 1` makes it the gradient itself, matching the sweep up to float associativity.
    sweep_lambda: f64 = 0,
    /// Multiplier on the merged batch delta in `trainBatchOpts`. One batch applies a single SGD step
    /// built from `games` per-game deltas, so the mean step is `1/games` of the serial work for the same
    /// games; `batch_scale` recovers it (`games` = linear scaling rule, `sqrt(games)` = noise-only).
    batch_scale: f64 = 1.0,
    /// Take an Adam step on the merged batch gradient instead of the SGD step, normalising every
    /// parameter's step size. Only `par` implements it: the serial path would need per-sample state.
    adam: ?*Adam = null,
    /// Adam's own step size, independent of `lr` (which only sets how far the per-game nets walk while
    /// the batch gradient accumulates, and cancels out of the normalised step).
    adam_lr: f64 = 0.01,
    /// Per-move Adam (#430): one lazy Adam step per TD update instead of the plain SGD step. Null =
    /// off, bit-identical. It replaces the plain step, so a shaped target (PopArt), a lambda trace or
    /// a variant whose step is not one plain update is refused; cross-game state, so `par` refuses it.
    per_move_adam: ?*PerMoveAdam = null,
    /// Temporal coherence (#439): scale each weight's per-move TD step by |E| / A, the consistency of
    /// that weight's own update direction. Null = off, bit-identical. It scales the per-move step only:
    /// the replay sweeps, the lambda trace and the merged `par` step keep the plain step. Cross-game
    /// state, so `par` refuses it.
    temporal_coherence: ?*TemporalCoherence = null,
    /// (#417) Percent of pool starts whose drawn board also takes one regression step toward the
    /// return its own recording game earned (`mcTarget`). 0 = off, and the decision then draws
    /// nothing from the rng, so every existing seed stays bit-identical.
    mc_mix: u8 = 0,
    /// Weight each per-move sample by how few empty cells its board has, so the tail that decides the
    /// 8192 rate takes a larger step. 0 = off, bit-identical to the historical run: for plain SGD a
    /// per-sample loss weight *is* an `lr` multiplier, so this scales the step (`1 + alpha` at 0 empties,
    /// 1 at 15) instead of touching the loss.
    tail_alpha: f64 = 0,
    /// Weight each per-move sample by the tile it is training on: `1 + tile_alpha * level` where
    /// `level` is 0 up to max tile 2048, 1 at 4096 and 2 at 8192+ (capped). At equal total step
    /// mass (`lr / mean_weight`) this tilts the update toward the endgame states where the score
    /// is won; 0 (the default) keeps every older seed bit-identical.
    tile_alpha: f64 = 0,
    /// Ceiling on the TD target, in `reward_scale` units (0 = off). TD(0) with function approximation
    /// has no fixed point when the bootstrapped value runs away, and the 128/32 net did exactly that on
    /// training seed 2 (|w| 1e86, 6,334 NaN between 100,000 and 300,000 games). A score is bounded by
    /// the board (~131 for a 16k tile), so the ceiling keeps every sane update and cuts the
    /// V -> target -> V feedback that explodes.
    clamp: f64 = 0,
    /// L2-norm ceiling on the delta one merged `par` batch applies, 0 = off. The batch delta is
    /// `lr x the sum of the games' gradients`, so its norm grows with the batch while a single sample's
    /// cannot. Scales the whole delta down to the cap, never up — same style as `sym_batch_clip`.
    grad_clip: f64 = 0,
    /// Per-element ceiling on one step's `|dw|`, 0 = off. Applies to the serial per-move step and to
    /// the single merged `par` step; the per-game nets inside a batch only accumulate gradient.
    step_clip: f64 = 0,
    /// True batch symmetry augmentation: one averaged step per afterstate, all 8 transformed gradients
    /// from one net snapshot (unlike `symmetry`, which steps 8 times sequentially).
    sym_batch: bool = false,
    /// Fixed n-step TD on the afterstate chain; 0 = off. When set it owns the game loop and the other
    /// options are ignored. 1 is TD(0); larger n propagates rewards faster.
    nstep: usize = 0,
    /// TD target of the per-move path (`trainGamePerMove`, the default). `td1` is
    /// `reward + V(next afterstate)`. `search2` keeps the eval's `.deep` tree with `search2_ply - 1`
    /// searched rewards and then V of the afterstate one move past the last of them, so no reward is in
    /// the target twice (see `search2Value`). The `backward`/`death`/`nstep` paths keep the 1-ply policy.
    target: Target = .td1,
    /// Self-play move of the per-move path. `greedy1` is the 1-ply argmax; `deep2` plays the eval's
    /// 2-ply search (`.deep`: same tie-break, spawns enumerated, no rng use).
    selfplay: SelfPlay = .greedy1,
    /// `true` prices an afterstate without the reward of the move that produced it (#499): the TD
    /// target becomes `next.reward + V(next.after)` and a terminal one becomes `0`. The default
    /// (`false`) trains `V(after) = its own move's reward + V(next after)`, so the value already
    /// contains that reward while the policy and the search rank moves by `reward + V(after)` -- the
    /// immediate merge is counted twice. A net trained the exclusive way makes that ranking the true
    /// expected score, so every level of the search becomes consistent with the value function.
    value_exclusive: bool = false,
    /// Step scale of the TD updates on the afterstates of the moves the greedy policy did not take
    /// (#499). The search the net feeds ranks all four moves, so those three afterstates are evaluated
    /// by the eval and trained by nobody. `0` (the default) draws nothing and keeps every older seed
    /// bit-identical; a positive scale gives each of them one update per move, with a spawn drawn from
    /// the game's own stream (which shifts the tape) and the same 1-ply greedy bootstrap the taken
    /// move uses.
    offpolicy_scale: f64 = 0,
    /// Distillation. When set, the per-move target is the search value of the post-spawn board under
    /// this mode (`teacherValue`: the mode's phase row, `ply` own moves and the eval's `V` at the leaf)
    /// and the self-play move is that mode's move (`pickTeacherValue`), so policy and target look at one
    /// tree: `.deep` distils the 2-ply value, `.deep3` the 3-ply one a 2-ply eval could not afford at
    /// play time. `null` keeps `target`/`selfplay`; when set both are ignored. Modes with a phase
    /// schedule only (`.greedy`/`.chance` have none).
    teacher: ?Mode = null,
    /// Append every afterstate the plain per-move path visits whose max tile reached `dump_min_tile`
    /// to `dump` (bounded, overflow dropped). The updates are unchanged.
    dump_record: bool = false,
    /// Keep balanced low-space 2048 / 4096 / 8192+ checkpoints instead of the old max>=4096 stream.
    risk_dump_record: bool = false,
    /// Deep-position buffer: written by `dump_record`, read by the variants that train from it.
    dump: ?*Dump = null,
    /// Search depth of the teacher label that `tch` writes (`h4` for the endgame variant).
    deep_mode: Mode = .deep3,
    /// Every game starts on a uniformly drawn deep afterstate of `dump` instead of an empty board.
    /// Requires `dump`.
    restart: bool = false,
    /// Draw mixed starts evenly across the 2048 / 4096 / 8192+ risk buckets instead of uniformly.
    risk_restart: bool = false,
    /// Percentage of games started from `dump`; the rest keep the ordinary on-policy opening.
    /// Zero is bit-identical to the historical path; 100 has the same start source as `restart`.
    restart_percent: u8 = 0,
    /// Keep mid-depth checkpoints (see `isShallowStart`) in this buffer instead of a risk checkpoint.
    shallow_dump_record: bool = false,
    /// Second buffer for the shallow class; written by `shallow_dump_record`, read by `shallow_percent`.
    shallow_dump: ?*Dump = null,
    /// Percentage of games started on a drawn shallow checkpoint. Disjoint from `restart_percent`
    /// (one draw splits `[0, restart_percent)` risk, then `shallow_percent` shallow, rest opening),
    /// and zero draws nothing, so every existing variant stays bit-identical.
    shallow_percent: u8 = 0,
    /// Batch quota for the start mix (#415): `trainBatchOpts` then pins each game's start class so a
    /// batch of 6 at 30% carries exactly 2 non-opening starts instead of 0..3. Off by default, which
    /// keeps `mixedStartState`'s one draw and its rng consumption exactly as shipped.
    start_quota: bool = false,
    /// The start class the quota plan pinned for this game; null draws it (#415).
    start_class: ?StartBand = null,
    /// Average every search leaf (`Search.leaf`) over the 8 dihedral transforms of the board instead of
    /// one forward pass: less evaluation noise at 8x the leaf cost. The 1-ply modes (`.greedy`/`.chance`)
    /// have no `Search` and are unchanged.
    sym_leaf: bool = false,
    /// Eval-only start: play the game from this board (score 0) instead of the two-tile opening.
    /// The two opening spawns are then not drawn, so the spawn stream of the game differs from a
    /// from-scratch game; nothing in training sets it, so every training path stays bit-identical.
    /// Used by the ladder evaluation (#494): a game that starts at 4096 measures the 4096 -> 8192 arc
    /// with the moves of that arc alone instead of paying for the 6,000 moves before it.
    start_board: ?Board = null,
    /// (#409) The score the start board already banked. Reporting only: the game still counts its own
    /// moves from zero, so training and the tail score are unchanged; the trace adds it back as `total=`.
    start_score: u32 = 0,
    /// Omit only a move reward whose next chance node resolves directly to a leaf.
    omit_leaf_reward: bool = false,
    /// Multiply every search leaf's value by this (#501); 1 is the plain value. The net prices the
    /// 1-ply greedy continuation while the search plays 2-ply (which lives 2-3x longer), so a value
    /// above 1 restores the reward-versus-future trade-off in `reward + V(after)`.
    leaf_scale: f64 = 1.0,
    /// Reuse completed `Search.value` / `Search.chance` nodes inside one top-level search. The table is
    /// cleared per move, so the same board/depth/cprob gives the same value as without it. `null` turns
    /// it on for a search whose phase row is 3-ply or deeper and leaves 2-ply (`deep`) without it, so
    /// `deep` stays byte-identical and allocates nothing; `false` is the explicit off switch.
    node_tt: ?bool = null,
    /// Override the spawn-probability cut the mode's phase row would use (`null` = the row's cutoff).
    /// A measurement needs e.g. `.deep3` at 1e-3 instead of 1e-2 without a second mode.
    cutoff: ?f64 = null,
    /// At most this many spawn branches per chance node, drawn by weighted sampling without replacement
    /// from the node's 0.9/0.1 probabilities. `null` keeps every branch; with a finite budget a 4-ply
    /// tree then fits a 3-ply cost. The draw is deterministic in the node's board, its depth and
    /// `sample_seed`, and never consumes the game's spawn RNG or the value cache.
    sample: ?usize = null,
    /// Seed of that sampler, so the same board and seed sample the same spawns.
    sample_seed: u64 = default_sample_seed,
    /// Number of uniformly sampled empty cells, with both spawn tiles (0 disables stratification).
    stratified_cells: usize = 0,
    /// Shallowest chance node to sample (`1` = every spawn layer). At `2` the spawn layer above the
    /// leaves keeps every branch, which keeps the last move's death risk exact.
    sample_min_depth: u8 = 1,
    /// Leaf-evaluation budget of an iterative deepening search, `null` = off. When set,
    /// `bestMoveWithCacheValueOpts` searches depth 2, 3, ... and keeps the best move of the last
    /// iteration that finished inside the budget (`mode` only sets the first depth and the spawn cut).
    /// The budget is what makes cost predictable: no wall clock, so the same board and budget always
    /// pick the same move.
    id_budget: ?usize = null,
    /// With `id_budget`, deepen only while the start depth's best move beats its runner-up by at most
    /// this NN-value gap (score deltas over `reward_scale`, so 0.05 = 50 points of one-move score). A
    /// root move that is already clearly better stops after its first iteration, which is where most of
    /// the saving comes from. `null` = always deepen.
    id_margin: ?f64 = null,
    /// Heterogeneous rerank of the 2-ply search's top two moves by a cheap foreign evaluator when the
    /// net's own gap is within `Rerank.margin`; null = the plain argmax.
    rerank: ?Rerank = null,
    /// Candidate: how far every chance node's score moves from its mean toward its CVaR, so a
    /// move that is usually good but sometimes losing ranks below one that is always equally good.
    /// `0` (the default) is the plain expectation, bit for bit as before; `1` is the CVaR alone. A
    /// phase row with a nonzero `Phase.risk_weight` overrides it for that row.
    risk_weight: f64 = 0,
    /// Score value subtracted from every leaf whose highest tile is not in a corner (#379). `0` (the
    /// default) leaves the search bit for bit as before.
    corner_weight: f64 = 0,
    /// Added to every leaf of a board with at most two empty cells, per adjacent pair of tiles that
    /// are equal or one double of the other (#152). `0` leaves the search bit for bit as before.
    tail_weight: f64 = 0,
    /// Score the best two root moves one ply deeper when they are within this value gap (#383), in the
    /// net's own units (1 = 1000 points). `0` (the default) keeps the plain argmax.
    pad_margin: f64 = 0,
    /// Average every leaf with the value of the transposed board (#359): V(s) = V(s^T) is an exact
    /// symmetry, so the average halves the leaf noise for one extra forward pass.
    transpose_leaf: bool = false,
    /// Candidate `dist`: teacher pairs from `computeTeachers`. Every self-play step also takes one
    /// regression step on a uniformly drawn pair, so 1/2 of the updates are distillation.
    distill: ?*Teachers = null,
    /// Candidate how many self-play steps run between two teacher regressions (`1` = every step,
    /// the historical behavior; `8` puts 1 teacher update in 9). The decay that showed is
    /// caused by the teacher signal drowning the shallow game, so the mix is the knob to sweep.
    distill_every: u32 = 1,
    /// Candidate learning rate of the teacher regression alone; `0` uses the TD rate. A teacher
    /// update that is 10x smaller cannot drag the shared parameters away as fast.
    distill_lr: f64 = 0,
    /// Candidate `dson`: the teacher regression only, with the self-play TD update switched off.
    /// The 50/50 mix is not for value quality: it exists so the shallow half of the game (which the deep
    /// buffer never covers) keeps being trained. `dson` answers the other half of that question — whether
    /// the teacher regression alone is stable, given that the parameters are shared with the early game.
    distill_only: bool = false,
};

/// Shape is implemented only by the per-move `td1` + `greedy1` TD(0) update. The variants
/// below re-train afterstates after the game, use another target, or own a different update path, so
/// they would silently ignore the shaped reward. Refuse them explicitly instead of falling back to
/// the raw reward. `shape_c == 0` is always allowed and takes the untouched historical path.
/// PopArt is also restricted to the plain serial TD(0) path: its EMA lives at `trainStep`, so
/// any other field would change the update, the target or the game against statistics that no longer
/// describe what is being trained.
pub const OptionsError = error{ ShapeRequiresPlainTd1, PopArtRequiresPlainTd1, ExpectedSpawnRequiresPlainTd1, ExpectedSpawnCellsOutOfRange, RestartPercentOutOfRange, ShallowStartNeedsDump, NStepNeedsPlainTd1, PerMoveAdamNeedsPlainStep };

/// Everything but the PopArt pointer itself must stay at its default; `move_cap` is a safety
/// bound on one game, not an update, so it is carried over. `target = .search2` is the one other
/// target the normalization composes with (#437): the 2-ply search prices the next board in raw units
/// before `startTrainingUpdate` normalizes it, so the target alone is normalized.
fn popartIsPlainTd1(opts: Options) bool {
    const plain: Options = .{ .popart = opts.popart, .move_cap = opts.move_cap, .game_time_limit_ns = opts.game_time_limit_ns };
    const search2: Options = .{ .popart = opts.popart, .move_cap = opts.move_cap, .game_time_limit_ns = opts.game_time_limit_ns, .target = .search2 };
    return std.meta.eql(opts, plain) or std.meta.eql(opts, search2);
}

/// Same shape as `popartIsPlainTd1`: the expected-spawn target replaces the sampled bootstrap, so a
/// variant that changes the update, the target or the policy would be silently ignored. `move_cap` and
/// the game time limit bound one game instead of changing an update, so they are carried over.
fn expectedSpawnIsPlainTd1(opts: Options) bool {
    // The expected-spawn target replaces the sampled bootstrap, so every field that changes the
    // update, the target or the policy must stay at its default. The start-mix fields
    // (`restart_percent`, `shallow_percent`, the dumps) only choose which board a game begins on and
    // run through the same per-move update, so they compose (#470); `move_cap` and the game time
    // limit bound one game rather than an update.
    return
    // update shape
    opts.target == .td1 and !opts.death and !opts.backward and opts.nstep <= 1 and
        opts.replay_k == 0 and opts.priority == null and opts.distill == null and !opts.distill_only and
        opts.teacher == null and opts.lambda <= 0 and !opts.rsym and !opts.rtgt and
        !opts.transpose_updates and opts.popart == null and opts.shape_c == 0 and opts.target_net == null and
        // policy and recording
        opts.selfplay == .greedy1 and !opts.dump_record and !opts.risk_dump_record and
        opts.explore == 0 and opts.warm_open == 0 and opts.sample == null and !opts.symmetry and
        !opts.sym_batch and !opts.midgame and !opts.midmix and opts.tail_alpha == 0 and opts.tile_alpha == 0 and
        opts.clamp == 0 and opts.grad_clip == 0 and opts.step_clip == 0 and opts.adam == null and
        opts.risk_weight == 0 and opts.corner_weight == 0 and opts.rerank == null and
        opts.omit_leaf_reward == false and opts.sym_leaf == false and opts.sweep_lambda == 0;
}

pub fn validateOptions(opts: Options) OptionsError!void {
    if (opts.restart_percent > 100) return error.RestartPercentOutOfRange;
    if (@as(u16, opts.restart_percent) + opts.shallow_percent > 100) return error.RestartPercentOutOfRange;
    if (opts.shallow_percent > 0 and opts.shallow_dump == null) return error.ShallowStartNeedsDump;
    // The per-move Adam step reads the plain step's weights back as this sample's gradient, so a
    // target the plain step would not have produced (PopArt's normalized one, a lambda trace) is
    // refused, and so is a variant whose step is not the single plain update it replaces.
    if (opts.per_move_adam != null and
        (opts.popart != null or opts.lambda > 0 or opts.symmetry or opts.sym_batch or opts.backward or opts.death))
        return error.PerMoveAdamNeedsPlainStep;
    if (opts.popart != null and !popartIsPlainTd1(opts)) return error.PopArtRequiresPlainTd1;
    if (opts.expected_spawn and !expectedSpawnIsPlainTd1(opts)) return error.ExpectedSpawnRequiresPlainTd1;
    if (opts.expected_spawn_cells > core.BoardCellCount) return error.ExpectedSpawnCellsOutOfRange;
    // The start-mix trainer adds its own window (#438); it only implements the plain TD(1) shape, and a
    // priority buffer / distillation would silently stop being fed, so reject those combinations.
    if (opts.nstep > 1 and usesMixStart(opts) and
        (opts.replay_k != 0 or opts.priority != null or opts.distill != null or opts.distill_only or
            opts.teacher != null or opts.lambda > 0 or opts.rsym or opts.rtgt or opts.transpose_updates or
            opts.expected_spawn or opts.target != .td1 or opts.death or opts.backward))
        return error.NStepNeedsPlainTd1;
    if (opts.shape_c == 0) return;
    if (opts.nstep > 0 or opts.backward or opts.replay_k != 0 or opts.priority != null or
        opts.target_net != null or opts.death or opts.teacher != null or
        opts.distill != null or opts.distill_only or opts.dump_record or opts.risk_dump_record or
        opts.restart or opts.risk_restart or opts.rsym or opts.rtgt or opts.transpose_updates or opts.lambda > 0 or
        opts.shallow_dump_record or opts.shallow_percent > 0 or
        opts.target != .td1 or opts.selfplay != .greedy1)
        return error.ShapeRequiresPlainTd1;
}

/// Prioritized replay: ring buffer of recent TD updates. After each game, `m` extra updates
/// are drawn from the buffer: with probability `uniform_share` uniformly, otherwise with probability
/// proportional to (|TD error| + err_floor)^alpha. The drawn entry's error is refreshed after its update.
pub const Priority = struct {
    pub const cap = 1024;
    pub const err_floor = 1e-3;
    m: usize = 32,
    alpha: f64 = 0.5,
    uniform_share: f64 = 0.5,
    len: usize = 0,
    head: usize = 0,
    items: [cap]Entry = undefined,

    /// One TD update: afterstate, scaled reward, next afterstate (ignored when terminal), last |error|.
    pub const Entry = struct { after: Board, reward: f64, next: Board, terminal: bool, err: f64 };

    pub fn push(self: *Priority, e: Entry) void {
        self.items[self.head] = e;
        self.head = (self.head + 1) % cap;
        self.len = @min(self.len + 1, cap);
    }

    /// Index into items[0..len]: uniform with prob uniform_share, else proportional to priority weight.
    pub fn sample(self: *const Priority, rng: std.Random) usize {
        if (rng.float(f64) < self.uniform_share) return rng.uintLessThan(usize, self.len);
        var total: f64 = 0;
        for (self.items[0..self.len]) |e| total += self.weight(e.err);
        var r = rng.float(f64) * total;
        for (self.items[0..self.len], 0..) |e, i| {
            r -= self.weight(e.err);
            if (r < 0) return i;
        }
        return self.len - 1;
    }

    /// `m` extra updates, midgame variant: uniform over entries with 4..7 empty cells,
    /// whole buffer when none exist.
    pub fn sampleMidgame(self: *const Priority, rng: std.Random) usize {
        var eligible: usize = 0;
        for (self.items[0..self.len]) |e| if (isMidgame(e.after)) {
            eligible += 1;
        };
        if (eligible == 0) return rng.uintLessThan(usize, self.len);
        var k = rng.uintLessThan(usize, eligible);
        for (self.items[0..self.len], 0..) |e, i| {
            if (!isMidgame(e.after)) continue;
            if (k == 0) return i;
            k -= 1;
        }
        unreachable;
    }

    /// Midgame branch of the midmix variant: entries with 4..7 empty cells, by priority weight.
    /// Whole buffer (uniform) when that bucket is empty.
    pub fn sampleMidmix(self: *const Priority, rng: std.Random) usize {
        if (rng.float(f64) < self.uniform_share) return rng.uintLessThan(usize, self.len);
        var total: f64 = 0;
        var eligible: usize = 0;
        for (self.items[0..self.len]) |e| if (isMidgame(e.after)) {
            total += self.weight(e.err);
            eligible += 1;
        };
        if (eligible == 0) return rng.uintLessThan(usize, self.len);
        var r = rng.float(f64) * total;
        var last: usize = 0;
        for (self.items[0..self.len], 0..) |e, i| {
            if (!isMidgame(e.after)) continue;
            last = i;
            r -= self.weight(e.err);
            if (r < 0) return i;
        }
        return last;
    }

    fn isMidgame(board: Board) bool {
        const empty = countEmpty(board);
        return empty >= 4 and empty <= 7;
    }

    fn weight(self: *const Priority, err: f64) f64 {
        return std.math.pow(f64, @abs(err) + err_floor, self.alpha);
    }
};

/// The label of one deep afterstate: one spawn from `rng`, then the value of `mode`'s search on it. `tch`
/// (offline) and `ft2` (online) both call this, so the two teacher paths cannot drift apart.
fn deepSampleTarget(net: *const Net, board: Board, rng: std.Random, mode: Mode) f64 {
    var state = GameState{ .board = board, .score = 0 };
    _ = state.spawnRandomTile(rng);
    return teacherValue(.{ .single = net }, state, mode, false);
}

/// Deep-position dump: fixed-capacity buffer of afterstates whose max tile reached
/// `dump_min_tile`. The score does not enter the TD target (reward = score_delta / `reward_scale`),
/// so training from these positions means the same thing as training from them mid-game.
///
/// File layout (all little endian): 8-byte magic `2048-DMP`, u32 entry count, then `count` entries of
/// 16 bytes — one byte per cell, row-major, holding log2 of the tile (0 = empty, so a 4096 is 12 and
/// an 8192 is 13). Tiles are powers of two, so the round trip is exact.
pub const dump_magic = "2048-DMP";
pub var dump_min_tile: core.Tile = 4096;
/// 1 MiB of entries: far more deep positions than one training run needs, small enough to heap-allocate.
pub const dump_cap: usize = 1 << 16;
pub const dump_header_len = 12;
pub const dump_entry_len = core.BoardCellCount;
pub const risk_bucket_count = 3;
pub const risk_bucket_cap = dump_cap / risk_bucket_count;
/// Deep starts below this tile are refused by `drawRisk` (#486); `0` disables the filter. The pool mixes
/// boards from every tile class, and the tail of the score comes from the late game, so a run can choose to
/// begin only where the tiles are already high.
pub var risk_min_tile: core.Tile = 0;
pub const risk_min_tries: usize = 8;
pub const risk_max_empties: usize = 6;

/// Real low-space late-game checkpoint class for #392. Roomy and terminal boards are excluded.
fn riskBucket(board: Board) ?usize {
    const max = core.maxTile(board);
    const empties = countEmpty(board);
    if (max < 2048 or empties == 0 or empties > risk_max_empties) return null;
    if (max == 2048) return 0;
    if (max == 4096) return 1;
    return 2;
}

/// Mid-depth checkpoint class for the fast-start experiments: past the opening, not yet low-space.
/// A 40% deep start skips this whole band, so a minority of starts here is the cheaper half of the
/// same shortcut: the max tile is one or two merges below the risk classes and the board still has
/// room to play, which is where a deep start is most likely to teach the wrong shape.
pub const shallow_min_empties: usize = 9;
pub const shallow_max_empties: usize = 13;
pub const shallow_min_tile: core.Tile = 512;
pub const shallow_max_tile: core.Tile = 1024;
/// 4096 mid-depth checkpoints: a 40% start share over one training run draws ~1300 of them, with
/// replacement, so the pool only needs to cover the band, not every board in it.
pub const shallow_cap: usize = dump_cap / 16;
/// The band just above `shallow`: one or two merges deeper, still with room to play. Boards here are
/// only reachable with 7..8 empties (fewer empties means low-space, which is the risk pool's job).
/// The band is tunable at runtime (#436) because the mid-depth start share moved from 30% to 50%: the
/// deeper half of the band is what the batch now wants, so the *class* has to be able to grow with it.
pub var mid_min_empties: usize = 7;
pub const mid_max_empties: usize = 8;
pub var mid_max_tile: core.Tile = 2048;
pub const mid_cap: usize = shallow_cap;

/// Weight of each half of the mid-depth band in `drawShallow`: `{ shallow, mid }`. The pool records the
/// 512..1024 half and the 1024..2048 half separately and the draw is uniform over both, so a run gets
/// the two halves in the proportion it recorded; this knob changes that proportion at load time, which
/// is the only way to lean on one half without re-recording (#483). `{ 1, 1 }` keeps the historical
/// single-draw path, so every older seed stays bit-identical.
pub var shallow_half_weights: [2]usize = .{ 1, 1 };
pub const shallow_magic = "2048-SHW";
/// `u32` mid count in front of the entries and a `u64` dropped counter after them.
const mid_trailer_len = 4 + 8;

/// (#413) Reservoir sampling for the capped pools below. A cap that keeps the *first* `cap` boards
/// keeps the first few games of a run, which is the weakest part of it: the recorded shallow pool
/// dropped 240,262 mid-depth boards and kept 1.7%, all from the opening games. With `pool_reservoir`
/// the `index`-th board past a cap replaces a slot with probability `cap / (index + 1)`, chosen by a
/// hash of the board and `pool_salt`, so the pool becomes a uniform sample of the run's boards and the
/// same recording always produces the same pool. Off by default: every existing pool and every seed
/// that reads one keeps its exact entries.
pub var pool_reservoir: bool = false;
/// Salt of that hash. The recorder sets it from its training seed, so two recordings with the same seed
/// keep the same pool, and `GAME2048_POOL_SALT` can make them differ without changing anything else.
pub var pool_salt: u64 = 0;

/// (#413) How one capped pool was filled. `last_seen / seen` is the share of the recording that the
/// kept boards span: the first-come pool froze it at `cap`, the reservoir keeps it near 1.
pub const ReservoirTrace = struct {
    seen: u64 = 0,
    replaced: u64 = 0,
    last_seen: u64 = 0,
};

/// splitmix64's finalizer: a board that differs in one cell lands in an unrelated slot and gets an
/// unrelated accept decision, so near-identical boards do not cluster (#413).
fn mixHash(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// FNV-1a over the tiles, salted, then mixed (#413).
fn boardHashSalt(board: Board, salt: u64) u64 {
    var h: u64 = 0xcbf29ce484222325 ^ salt;
    for (board) |row| {
        for (row) |tile| h = (h ^ tile) *% 0x100000001b3;
    }
    return mixHash(h);
}

/// (#413) The slot the `index`-th board of a capped pool takes, or null when the board is discarded.
/// The first `cap` boards keep their order, so a pool that never fills — and every pool recorded with
/// `pool_reservoir` off — is bit-identical to the first-come pool.
fn reservoirSlot(index: u64, cap: usize, board: Board) ?usize {
    if (index < cap) return @intCast(index);
    if (!pool_reservoir) return null;
    const h = boardHashSalt(board, pool_salt);
    const keep = @as(f64, @floatFromInt(cap)) / @as(f64, @floatFromInt(index + 1));
    const unit = @as(f64, @floatFromInt(h >> 11)) * (1.0 / 9007199254740992.0);
    if (!(unit < keep)) return null;
    return @intCast(mixHash(h ^ 0xa5a5a5a5a5a5a5a5) % @as(u64, cap));
}

fn isMidStart(board: Board) bool {
    const max = core.maxTile(board);
    if (max < shallow_min_tile or max > mid_max_tile) return false;
    const empties = countEmpty(board);
    return empties >= mid_min_empties and empties <= mid_max_empties;
}

fn isShallowStart(board: Board) bool {
    const max = core.maxTile(board);
    if (max < shallow_min_tile or max > shallow_max_tile) return false;
    const empties = countEmpty(board);
    return empties >= shallow_min_empties and empties <= shallow_max_empties;
}

/// One board as `Dump` and `Teachers` store it: row-major log2 per cell, 0 for empty. Tiles are powers
/// of two, so `decodeBoard` restores the board exactly.
fn encodeBoard(board: Board) [dump_entry_len]u8 {
    var out: [dump_entry_len]u8 = undefined;
    for (0..core.BoardCellCount) |cell| {
        const value = board[cell / core.BoardSize][cell % core.BoardSize];
        out[cell] = if (value == 0) 0 else @intCast(std.math.log2_int(core.Tile, value));
    }
    return out;
}

fn decodeBoard(cells: *const [dump_entry_len]u8) Board {
    var out: Board = undefined;
    for (0..core.BoardCellCount) |cell| {
        const level = cells[cell];
        out[cell / core.BoardSize][cell % core.BoardSize] = if (level == 0) 0 else @as(core.Tile, 1) << @intCast(level);
    }
    return out;
}

/// The record a v2 pool file appends after its entries: which weights and recipe recorded it, and
/// the band and bucket counts the pool holds. A file without the trailer is a v1 pool and says
/// nothing about itself.
///
/// File layout (all little endian): 8-byte magic `2048-PRV`, u32 record version, u32 entry-format
/// version, u64 `fnv1a` of the weight file, u64 train seed, u64 games elapsed when recorded,
/// u64 dropped, u32 `dump_min_tile`, u32 `risk_min_tile`, u32 `risk_max_empties`, one u32 per risk
/// bucket, then the variant label NUL-padded to `provenance_variant_len`.
pub const provenance_magic = "2048-PRV";
pub const provenance_version: u32 = 2;
pub const provenance_entry_version: u32 = 1;
pub const provenance_variant_len = 32;
pub const provenance_len = provenance_magic.len + 4 + 4 + 4 * 8 + 4 * (3 + risk_bucket_count) + provenance_variant_len;

pub const Provenance = struct {
    weights_hash: u64,
    train_seed: u64,
    games: u64,
    dropped: u64,
    dump_min_tile: u32,
    risk_min_tile: u32,
    risk_max_empties: u32,
    buckets: [risk_bucket_count]u32,
    variant: [provenance_variant_len]u8,
};

/// What the recorder tells the pool about itself. `save` fills the band and the counts from the pool
/// and the module knobs, so a record cannot claim a band the pool was not recorded with.
pub const Recorder = struct {
    weights_hash: u64,
    train_seed: u64,
    variant: []const u8,
    games: u64,
};

/// Whether a pool may be used when the caller demands the weight-file hash `expected`. A v1 pool
/// shows no hash at all, so it can never meet a demand.
pub fn poolHashAccepted(record: ?Provenance, expected: u64) bool {
    const have = record orelse return false;
    return have.weights_hash == expected;
}

/// `GAME2048_REQUIRE_POOL_HASH` as a hash, with or without a `0x` prefix; null when `text` is not one.
pub fn parsePoolHash(text: []const u8) ?u64 {
    const hex = if (std.mem.startsWith(u8, text, "0x") or std.mem.startsWith(u8, text, "0X")) text[2..] else text;
    return std.fmt.parseInt(u64, hex, 16) catch null;
}

pub const PoolHashRequirement = struct {
    /// The demanded hash; null when the caller demands none.
    hash: ?u64 = null,
    /// The caller read a value it cannot honour, so no pool can satisfy it.
    invalid: bool = false,
};

/// `GAME2048_REQUIRE_POOL_HASH` as a requirement. The library never reads the environment itself
/// (Zig 0.17 has no accessor a library can call; `std.process.Init` owns it), so the caller passes
/// the value in.
pub fn poolRequirement(text: ?[]const u8) PoolHashRequirement {
    const value = text orelse return .{};
    const hash = parsePoolHash(value) orelse return .{ .invalid = true };
    return .{ .hash = hash };
}

/// Whether a pool whose record is `record` may be used under `required`. An unusable requirement
/// refuses every pool: reading it as "no requirement" would run the eval on any generation's pool.
pub fn poolRefused(record: ?Provenance, required: PoolHashRequirement) bool {
    if (required.invalid) return true;
    const expected = required.hash orelse return false;
    return !poolHashAccepted(record, expected);
}

fn decodeProvenance(bytes: []const u8) !Provenance {
    var r = blob.Reader.init(bytes);
    if (!std.mem.eql(u8, try r.take(provenance_magic.len), provenance_magic)) return error.BadProvenanceMagic;
    if (try r.readU32() != provenance_version) return error.UnsupportedProvenanceVersion;
    if (try r.readU32() != provenance_entry_version) return error.UnsupportedEntryVersion;
    const weights_hash = try r.readU64();
    const train_seed = try r.readU64();
    const games = try r.readU64();
    const dropped = try r.readU64();
    const min_tile = try r.readU32();
    const risk_min = try r.readU32();
    const max_empties = try r.readU32();
    var buckets: [risk_bucket_count]u32 = undefined;
    for (&buckets) |*count| count.* = try r.readU32();
    const variant = try r.take(provenance_variant_len);
    if (std.mem.indexOfScalar(u8, variant, 0) == null) return error.BadProvenanceVariant;
    var record: Provenance = .{
        .weights_hash = weights_hash,
        .train_seed = train_seed,
        .games = games,
        .dropped = dropped,
        .dump_min_tile = min_tile,
        .risk_min_tile = risk_min,
        .risk_max_empties = max_empties,
        .buckets = buckets,
        .variant = undefined,
    };
    @memcpy(&record.variant, variant);
    return record;
}

/// (#409) The banked-score sidecar: magic, version, then each pool with its own count.
pub const banked_magic = "2048-BNK";
pub const banked_version: u32 = 1;

/// (#417) What a pool draw knows about the board it returned: the board itself (before the start
/// spawn), the score banked before it, and the final score of the game that recorded it (0 = unknown).
pub const DrawInfo = struct { drawn: Board = @splat(@splat(0)), banked: u32 = 0, final: u32 = 0 };

/// (#417) The Monte-Carlo target of a recorded board: what its own game went on to earn, in
/// `reward_scale` units. 0 when the recording has no final score.
pub fn mcTarget(info: DrawInfo) f64 {
    if (info.final == 0) return 0;
    return (@as(f64, @floatFromInt(info.final)) - @as(f64, @floatFromInt(info.banked))) / reward_scale;
}

/// (#417) The final score of the recording game, in the same layout as the banked scores.
pub const final_magic = "2048-FNL";
pub const final_version: u32 = 1;

/// Bytes a sidecar of these counts takes.
pub fn banked_len(deep: usize, shallow: usize, mid: usize) usize {
    return banked_magic.len + 4 * 4 + 4 * (deep + shallow + mid);
}

/// Bytes a final-score sidecar of these counts takes.
pub fn final_len(deep: usize, shallow: usize, mid: usize) usize {
    return final_magic.len + 4 * 4 + 4 * (deep + shallow + mid);
}

pub const Dump = struct {
    entries: [dump_cap][dump_entry_len]u8 = undefined,
    len: usize = 0,
    /// Deep afterstates seen after the buffer filled. They are discarded, so the dump stays the first
    /// `dump_cap` ones in training order (no rng involved, hence deterministic).
    dropped: u64 = 0,
    /// Counts of the risk-checkpoint classes (not serialized; rebuilt on load).
    risk_counts: [risk_bucket_count]usize = .{ 0, 0, 0 },
    /// Mid-depth checkpoints (see `isShallowStart`), in their own array so the risk pool above keeps
    /// exactly the entries it would have had without a shallow pool (`drawRisk` ranks over `entries`).
    shallow_entries: [shallow_cap][dump_entry_len]u8 = undefined,
    shallow_count: usize = 0,
    /// Mid-depth boards seen after the shallow cap filled; they are dropped like `dropped` above.
    shallow_dropped: u64 = 0,
    /// The deeper half of the mid-depth band (see `isMidStart`), in its own array so neither half
    /// crowds out the other.
    mid_entries: [mid_cap][dump_entry_len]u8 = undefined,
    mid_count: usize = 0,
    mid_dropped: u64 = 0,
    /// (#409) The score banked before the board became reachable: `state.score` at the move that
    /// produced it. Parallel to `entries` / `shallow_entries` / `mid_entries`, and kept out of the dump
    /// file (`save` writes `<path>.banked` beside it), so every older pool still loads and reads as
    /// "no banked score" instead of a made-up zero that a total would silently believe.
    banked: [dump_cap]u32 = @splat(0),
    shallow_banked: [shallow_cap]u32 = @splat(0),
    mid_banked: [mid_cap]u32 = @splat(0),
    /// (#417) The final score of the game that recorded each entry, written when that game ends
    /// (`endGame`). Parallel to `entries` / `shallow_entries` / `mid_entries` and kept out of the dump
    /// file (`save` writes `<path>.final` beside it), like the banked scores. 0 = unknown.
    final: [dump_cap]u32 = @splat(0),
    shallow_final: [shallow_cap]u32 = @splat(0),
    mid_final: [mid_cap]u32 = @splat(0),
    /// (#417) Which recording game wrote each slot, so `endGame` patches only its own entries even
    /// after a reservoir replacement. Not part of any file; 0 is never a recording game.
    game_of: [dump_cap]u32 = @splat(0),
    shallow_game_of: [shallow_cap]u32 = @splat(0),
    mid_game_of: [mid_cap]u32 = @splat(0),
    current_game: u32 = 1,
    /// (#413) Reservoir bookkeeping per capped pool, plus where each risk-bucket board sits in
    /// `entries`: the reservoir replaces the k-th board of a bucket, and `risk_counts` alone does not
    /// say which slots those are. Not part of the file; `parse` rebuilds `risk_entry`.
    deep_trace: ReservoirTrace = .{},
    shallow_trace: ReservoirTrace = .{},
    mid_trace: ReservoirTrace = .{},
    risk_trace: [risk_bucket_count]ReservoirTrace = .{ .{}, .{}, .{} },
    risk_entry: [risk_bucket_count][risk_bucket_cap]u16 = undefined,
    /// Deep afterstates drawn for training (`ft2`, `restart`). Not part of the file.
    draws: std.atomic.Value(u64) = .init(0),
    /// The record a v2 file carried; null for a v1 file. Not part of the entries.
    provenance: ?Provenance = null,
    /// Set by whoever records the pool: without it `save` writes a v1 file.
    recorder: ?Recorder = null,

    /// Record `board` when its max tile reached `dump_min_tile`; shallower boards are ignored.
    pub fn offer(self: *Dump, board: Board, score: u32) void {
        if (core.maxTile(board) < dump_min_tile) return;
        self.deep_trace.seen += 1;
        const position = self.deep_trace.seen - 1;
        if (self.len < dump_cap) {
            self.banked[self.len] = score;
            self.game_of[self.len] = self.current_game;
            self.append(board);
            self.deep_trace.last_seen = position;
            return;
        }
        self.dropped += 1;
        const slot = reservoirSlot(position, dump_cap, board) orelse return;
        self.banked[slot] = score;
        self.game_of[slot] = self.current_game;
        self.entries[slot] = encodeBoard(board);
        self.deep_trace.replaced += 1;
        self.deep_trace.last_seen = position;
    }

    /// Keep low-space 2048 / 4096 / 8192+ states under a fixed per-stage cap.
    pub fn offerRisk(self: *Dump, board: Board, score: u32) void {
        const bucket = riskBucket(board) orelse return;
        const trace = &self.risk_trace[bucket];
        trace.seen += 1;
        const position = trace.seen - 1;
        if (self.risk_counts[bucket] < risk_bucket_cap) {
            self.risk_entry[bucket][self.risk_counts[bucket]] = @intCast(self.len);
            self.banked[self.len] = score;
            self.game_of[self.len] = self.current_game;
            self.append(board);
            self.risk_counts[bucket] += 1;
            trace.last_seen = position;
            return;
        }
        self.dropped += 1;
        const slot = reservoirSlot(position, risk_bucket_cap, board) orelse return;
        self.banked[self.risk_entry[bucket][slot]] = score;
        self.game_of[self.risk_entry[bucket][slot]] = self.current_game;
        self.entries[self.risk_entry[bucket][slot]] = encodeBoard(board);
        trace.replaced += 1;
        trace.last_seen = position;
    }

    /// Keep one mid-depth checkpoint per board of that class, to a fixed cap, in a separate array.
    /// Both halves of the band go through here; each has its own slots.
    pub fn offerShallow(self: *Dump, board: Board, score: u32) void {
        if (isMidStart(board)) {
            self.mid_trace.seen += 1;
            const position = self.mid_trace.seen - 1;
            if (self.mid_count < mid_cap) {
                self.mid_banked[self.mid_count] = score;
                self.mid_game_of[self.mid_count] = self.current_game;
                self.mid_entries[self.mid_count] = encodeBoard(board);
                self.mid_count += 1;
                self.mid_trace.last_seen = position;
                return;
            }
            self.mid_dropped += 1;
            const slot = reservoirSlot(position, mid_cap, board) orelse return;
            self.mid_banked[slot] = score;
            self.mid_game_of[slot] = self.current_game;
            self.mid_entries[slot] = encodeBoard(board);
            self.mid_trace.replaced += 1;
            self.mid_trace.last_seen = position;
            return;
        }
        if (!isShallowStart(board)) return;
        self.shallow_trace.seen += 1;
        const position = self.shallow_trace.seen - 1;
        if (self.shallow_count < shallow_cap) {
            self.shallow_banked[self.shallow_count] = score;
            self.shallow_game_of[self.shallow_count] = self.current_game;
            self.shallow_entries[self.shallow_count] = encodeBoard(board);
            self.shallow_count += 1;
            self.shallow_trace.last_seen = position;
            return;
        }
        self.shallow_dropped += 1;
        const slot = reservoirSlot(position, shallow_cap, board) orelse return;
        self.shallow_banked[slot] = score;
        self.shallow_game_of[slot] = self.current_game;
        self.shallow_entries[slot] = encodeBoard(board);
        self.shallow_trace.replaced += 1;
        self.shallow_trace.last_seen = position;
    }

    /// (#417) The recording game ended: write its final score onto every entry it still owns, then
    /// move to the next game. A slot a later game replaced already carries that game's number, so it
    /// keeps the later game's score.
    pub fn endGame(self: *Dump, final_score: u32) void {
        const game = self.current_game;
        for (0..self.len) |i| {
            if (self.game_of[i] == game) self.final[i] = final_score;
        }
        for (0..self.shallow_count) |i| {
            if (self.shallow_game_of[i] == game) self.shallow_final[i] = final_score;
        }
        for (0..self.mid_count) |i| {
            if (self.mid_game_of[i] == game) self.mid_final[i] = final_score;
        }
        self.current_game +%= 1;
    }

    /// (#413) One `METRIC` line per capped pool: how many boards the run offered, how many of them
    /// replaced a slot, and where the last change happened in the stream. `*_freeze_share` near 0 with
    /// `*_replaced` at 0 is the first-come pool; the reservoir keeps the share near 1.
    pub fn printPoolStats(self: *const Dump) void {
        self.printPoolTrace("deep", self.deep_trace, self.len);
        self.printPoolTrace("shallow", self.shallow_trace, self.shallow_count);
        self.printPoolTrace("mid", self.mid_trace, self.mid_count);
        for (self.risk_trace, 0..) |trace, bucket| {
            var name: [8]u8 = undefined;
            const label = std.fmt.bufPrint(&name, "risk{d}", .{bucket}) catch unreachable;
            self.printPoolTrace(label, trace, @min(self.risk_counts[bucket], risk_bucket_cap));
        }
    }

    fn printPoolTrace(self: *const Dump, name: []const u8, trace: ReservoirTrace, kept: usize) void {
        _ = self;
        if (trace.seen == 0) return;
        const share = @as(f64, @floatFromInt(trace.last_seen)) / @as(f64, @floatFromInt(trace.seen));
        std.debug.print("METRIC pool_{s}_seen={d}\n", .{ name, trace.seen });
        std.debug.print("METRIC pool_{s}_kept={d}\n", .{ name, kept });
        std.debug.print("METRIC pool_{s}_replaced={d}\n", .{ name, trace.replaced });
        std.debug.print("METRIC pool_{s}_freeze_share={d:.3}\n", .{ name, share });
    }

    pub fn append(self: *Dump, board: Board) void {
        std.debug.assert(self.len < dump_cap);
        self.entries[self.len] = encodeBoard(board);
        self.len += 1;
    }

    /// The score banked before the `index`-th stored board became reachable (#409). 0 when the pool was
    /// recorded without scores, which is what an older file says: read it beside `start_board`, never
    /// as a total on its own.
    pub fn bankedAt(self: *const Dump, index: usize) u32 {
        return if (index < self.len) self.banked[index] else 0;
    }

    /// The `index`-th stored afterstate, decoded back to tiles.
    pub fn boardAt(self: *const Dump, index: usize) Board {
        return decodeBoard(&self.entries[index]);
    }

    /// Every stored board whose max tile is the ladder rung `rung`, copied into `out` in pool order.
    /// Rungs 1024 / 2048 / 4096 need an exact max tile; `8192` means "8192 or deeper", because the deep
    /// pool's third bucket holds every board above 4096 (#494). Returns how many were written.
    pub fn rungBoards(self: *const Dump, rung: core.Tile, out: []Board, banked_out: ?[]u32, required: PoolHashRequirement) usize {
        self.reportProvenance(required);
        var n: usize = 0;
        for (self.shallow_entries[0..self.shallow_count], 0..) |*entry, i| n = self.pushRung(rung, decodeBoard(entry), self.shallow_banked[i], out, banked_out, n);
        for (self.mid_entries[0..self.mid_count], 0..) |*entry, i| n = self.pushRung(rung, decodeBoard(entry), self.mid_banked[i], out, banked_out, n);
        for (0..self.len) |i| n = self.pushRung(rung, self.boardAt(i), self.banked[i], out, banked_out, n);
        return n;
    }

    /// One line on the pool an eval is about to start from, and the refusal when the pool does not
    /// meet the hash the caller demanded (`GAME2048_REQUIRE_POOL_HASH`). The refusal ends the process:
    /// the eval path that calls this only prints an error and returns 0, so a pool from another
    /// generation has to stop here.
    /// A test build says nothing, because `zig build` fails a test step whose binary writes to stderr.
    fn reportProvenance(self: *const Dump, required: PoolHashRequirement) void {
        if (@import("builtin").is_test) return;
        if (self.provenance) |record| {
            std.debug.print("pool provenance: v{d} entry={d} weights={x:0>16} seed={d} variant={s} games={d} min_tile={d} risk_min_tile={d} risk_max_empties={d} buckets={d}/{d}/{d} dropped={d}\n", .{
                provenance_version,
                provenance_entry_version,
                record.weights_hash,
                record.train_seed,
                std.mem.sliceTo(&record.variant, 0),
                record.games,
                record.dump_min_tile,
                record.risk_min_tile,
                record.risk_max_empties,
                record.buckets[0],
                record.buckets[1],
                record.buckets[2],
                record.dropped,
            });
        } else {
            std.debug.print("pool provenance: v1 none\n", .{});
        }
        if (!poolRefused(self.provenance, required)) return;
        if (required.invalid) {
            std.debug.print("error: GAME2048_REQUIRE_POOL_HASH is not a 64-bit hex hash; refusing the pool\n", .{});
            std.process.exit(1);
        }
        const expected = required.hash.?;
        if (self.provenance) |record| {
            std.debug.print("error: pool weights={x:0>16} is not the required GAME2048_REQUIRE_POOL_HASH={x:0>16}; refusing the pool\n", .{ record.weights_hash, expected });
        } else {
            std.debug.print("error: pool has no provenance record, so GAME2048_REQUIRE_POOL_HASH={x:0>16} cannot be met; refusing the pool\n", .{expected});
        }
        std.process.exit(1);
    }

    fn pushRung(self: *const Dump, rung: core.Tile, board: Board, banked: u32, out: []Board, banked_out: ?[]u32, n: usize) usize {
        _ = self;
        if (n == out.len) return n;
        // Exact tile only: a pool board that already holds `rung` or more would otherwise start the
        // rung game one tile up and score the reach without a move (#412).
        if (core.maxTile(board) != rung) return n;
        out[n] = board;
        if (banked_out) |scores| scores[n] = banked;
        return n + 1;
    }

    /// Uniform draw of one stored afterstate, counted so the 50/50 mix of `ft2` is observable.
    /// Uniform on purpose: lost with |TD error| and midgame resampling of existing data.
    pub fn draw(self: *Dump, rng: std.Random, info: ?*DrawInfo) Board {
        std.debug.assert(self.len > 0);
        _ = self.draws.fetchAdd(1, .monotonic);
        const index = rng.uintLessThan(usize, self.len);
        const board = self.boardAt(index);
        if (info) |out| out.* = .{ .drawn = board, .banked = self.banked[index], .final = self.final[index] };
        return board;
    }

    /// Draw one occupied stage first, then one real board uniformly inside that stage.
    /// Draw a deep start, optionally refusing boards below `risk_min_tile` (#486). The filter retries a
    /// bounded number of times, so a pool that holds no board above the threshold still returns a start
    /// instead of looping; with `risk_min_tile == 0` no extra draw happens and every older seed is
    /// bit-identical.
    pub fn drawRisk(self: *Dump, rng: std.Random, info: ?*DrawInfo) Board {
        const counted = start_stats;
        if (risk_min_tile == 0) {
            const board = self.drawRiskOnce(rng, info);
            if (counted) _ = start_risk_draws.fetchAdd(1, .monotonic);
            return board;
        }
        var fallback: Board = undefined;
        var tries: usize = 0;
        while (tries < risk_min_tries) : (tries += 1) {
            const board = self.drawRiskOnce(rng, info);
            fallback = board;
            if (core.maxTile(board) >= risk_min_tile) {
                if (counted) {
                    _ = start_risk_draws.fetchAdd(1, .monotonic);
                    _ = start_risk_redraws.fetchAdd(tries, .monotonic);
                }
                return board;
            }
        }
        if (counted) {
            _ = start_risk_draws.fetchAdd(1, .monotonic);
            _ = start_risk_redraws.fetchAdd(risk_min_tries, .monotonic);
            _ = start_risk_fallbacks.fetchAdd(1, .monotonic);
        }
        return fallback;
    }

    fn drawRiskOnce(self: *Dump, rng: std.Random, info: ?*DrawInfo) Board {
        var occupied: [risk_bucket_count]usize = undefined;
        var n: usize = 0;
        for (self.risk_counts, 0..) |count, bucket| {
            if (count == 0) continue;
            occupied[n] = bucket;
            n += 1;
        }
        std.debug.assert(n > 0);
        const bucket = occupied[rng.uintLessThan(usize, n)];
        var rank = rng.uintLessThan(usize, self.risk_counts[bucket]);
        for (0..self.len) |i| {
            const board = self.boardAt(i);
            if (riskBucket(board) != bucket) continue;
            if (rank == 0) {
                _ = self.draws.fetchAdd(1, .monotonic);
                if (info) |out| out.* = .{ .drawn = board, .banked = self.banked[i], .final = self.final[i] };
                return board;
            }
            rank -= 1;
        }
        unreachable;
    }

    /// Uniform draw of one stored mid-depth checkpoint over both halves of the band, counted like
    /// `drawRisk`. The share of each half is the share of the pool, so a run can lean deeper by
    /// recording more of those boards.
    pub fn drawShallow(self: *Dump, rng: std.Random, info: ?*DrawInfo) Board {
        const total = self.shallow_count + self.mid_count;
        std.debug.assert(total > 0);
        _ = self.draws.fetchAdd(1, .monotonic);
        const weights = shallow_half_weights;
        if (weights[0] == 1 and weights[1] == 1) {
            // Historical path: one draw over both halves, so the stream is unchanged for every seed.
            const index = rng.uintLessThan(usize, total);
            if (index < self.shallow_count) return self.shallowAt(index, info);
            return self.midAt(index - self.shallow_count, info);
        }
        // Weighted half choice: one draw over `w_shallow * shallow_count + w_mid * mid_count`, then a
        // uniform pick inside the half, so a zero weight never lands on that half and no rejection loop
        // is needed.
        const shallow_slots = weights[0] * self.shallow_count;
        const slots = shallow_slots + weights[1] * self.mid_count;
        std.debug.assert(slots > 0);
        const pick = rng.uintLessThan(usize, slots);
        if (pick < shallow_slots) return self.shallowAt(pick / weights[0], info);
        return self.midAt((pick - shallow_slots) / weights[1], info);
    }

    fn shallowAt(self: *const Dump, index: usize, info: ?*DrawInfo) Board {
        const board = decodeBoard(&self.shallow_entries[index]);
        if (info) |out| out.* = .{ .drawn = board, .banked = self.shallow_banked[index], .final = self.shallow_final[index] };
        return board;
    }

    fn midAt(self: *const Dump, index: usize, info: ?*DrawInfo) Board {
        const board = decodeBoard(&self.mid_entries[index]);
        if (info) |out| out.* = .{ .drawn = board, .banked = self.mid_banked[index], .final = self.mid_final[index] };
        return board;
    }

    /// The shallow pool as its own file, so a run can carry a risk pool and a mid-depth pool without
    /// either pool's contents depending on the other.
    pub fn saveShallow(self: *const Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try gpa.alloc(u8, dump_header_len + (self.shallow_count + self.mid_count) * dump_entry_len + mid_trailer_len);
        defer gpa.free(bytes);
        var w = blob.Writer.init(bytes);
        w.raw(shallow_magic);
        w.writeU32(@intCast(self.shallow_count));
        w.raw(std.mem.sliceAsBytes(self.shallow_entries[0..self.shallow_count]));
        w.writeU32(@intCast(self.mid_count));
        w.raw(std.mem.sliceAsBytes(self.mid_entries[0..self.mid_count]));
        w.writeU64(self.mid_dropped);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
        try self.saveBanked(io, gpa, path);
        try self.saveFinal(io, gpa, path);
    }

    pub fn parseShallow(self: *Dump, bytes: []const u8) !void {
        self.shallow_count = 0;
        self.shallow_dropped = 0;
        self.mid_count = 0;
        self.mid_dropped = 0;
        // a loaded pool was recorded by another process, so its reservoir counters do not describe
        // this one (#413)
        self.shallow_trace = .{};
        self.mid_trace = .{};
        if (bytes.len < dump_header_len) return error.DumpTooShort;
        var r = blob.Reader.init(bytes);
        if (!std.mem.eql(u8, try r.take(shallow_magic.len), shallow_magic)) return error.BadDumpMagic;
        const count = try r.readU32();
        if (count > shallow_cap) return error.DumpTooLarge;
        const shallow_len = dump_header_len + @as(usize, count) * dump_entry_len;
        // A pool recorded before the band had a deeper half is still a valid pool: shallow only.
        if (bytes.len == shallow_len) {
            try r.raw(std.mem.sliceAsBytes(self.shallow_entries[0..count]));
            self.shallow_count = count;
            return;
        }
        try r.raw(std.mem.sliceAsBytes(self.shallow_entries[0..count]));
        self.shallow_count = count;
        const mid = try r.readU32();
        if (mid > mid_cap) return error.DumpTooLarge;
        if (bytes.len != shallow_len + 4 + @as(usize, mid) * dump_entry_len + 8) return error.WrongDumpFileSize;
        try r.raw(std.mem.sliceAsBytes(self.mid_entries[0..mid]));
        self.mid_count = mid;
        self.mid_dropped = try r.readU64();
    }

    pub fn loadShallow(self: *Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(dump_header_len + (shallow_cap + mid_cap) * dump_entry_len + mid_trailer_len + 1));
        defer gpa.free(bytes);
        try self.parseShallow(bytes);
        self.loadBanked(io, gpa, path);
        self.loadFinal(io, gpa, path);
    }

    fn encodeInto(self: *const Dump, bytes: []u8) void {
        var w = blob.Writer.init(bytes);
        w.raw(dump_magic);
        w.writeU32(@intCast(self.len));
        w.raw(std.mem.sliceAsBytes(self.entries[0..self.len]));
    }

    fn encodeProvenance(self: *const Dump, recorder: Recorder, bytes: []u8) !void {
        if (recorder.variant.len >= provenance_variant_len) return error.VariantTooLong;
        var variant: [provenance_variant_len]u8 = @splat(0);
        @memcpy(variant[0..recorder.variant.len], recorder.variant);
        var w = blob.Writer.init(bytes);
        w.raw(provenance_magic);
        w.writeU32(provenance_version);
        w.writeU32(provenance_entry_version);
        w.writeU64(recorder.weights_hash);
        w.writeU64(recorder.train_seed);
        w.writeU64(recorder.games);
        w.writeU64(self.dropped);
        w.writeU32(dump_min_tile);
        w.writeU32(risk_min_tile);
        w.writeU32(@intCast(risk_max_empties));
        for (self.entryBuckets()) |count| w.writeU32(count);
        w.raw(&variant);
    }

    /// The risk buckets the stored entries fall into, counted from the boards themselves rather than
    /// from `risk_counts`, which only `offerRisk` maintains.
    fn entryBuckets(self: *const Dump) [risk_bucket_count]u32 {
        var counts: [risk_bucket_count]u32 = @splat(0);
        for (0..self.len) |i| if (riskBucket(self.boardAt(i))) |bucket| {
            counts[bucket] += 1;
        };
        return counts;
    }

    pub fn save(self: *const Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const v1_len = dump_header_len + self.len * dump_entry_len;
        const bytes = try gpa.alloc(u8, v1_len + if (self.recorder != null) provenance_len else 0);
        defer gpa.free(bytes);
        self.encodeInto(bytes[0..v1_len]);
        if (self.recorder) |recorder| try self.encodeProvenance(recorder, bytes[v1_len..]);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
        try self.saveBanked(io, gpa, path);
        try self.saveFinal(io, gpa, path);
    }

    /// (#409) The banked scores as `<path>.banked`. They live beside the dump so the entry format stays
    /// 16 bytes and every pool recorded before this change still loads; the counts travel with the
    /// scores, so a sidecar from another recording is refused instead of landing in the wrong slots.
    pub fn saveBanked(self: *const Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const side = try std.fmt.allocPrint(gpa, "{s}.banked", .{path});
        defer gpa.free(side);
        const bytes = try gpa.alloc(u8, banked_len(self.len, self.shallow_count, self.mid_count));
        defer gpa.free(bytes);
        var w = blob.Writer.init(bytes);
        w.raw(banked_magic);
        w.writeU32(banked_version);
        w.writeU32(@intCast(self.len));
        for (self.banked[0..self.len]) |score| w.writeU32(score);
        w.writeU32(@intCast(self.shallow_count));
        for (self.shallow_banked[0..self.shallow_count]) |score| w.writeU32(score);
        w.writeU32(@intCast(self.mid_count));
        for (self.mid_banked[0..self.mid_count]) |score| w.writeU32(score);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = side, .data = bytes });
    }

    /// Read `<path>.banked` when it is there and matches this pool's counts. A missing sidecar, a
    /// foreign one or a short read leaves every score at zero, because the dump itself is still usable.
    pub fn loadBanked(self: *Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
        const side = std.fmt.allocPrint(gpa, "{s}.banked", .{path}) catch return;
        defer gpa.free(side);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, side, gpa, .limited(banked_len(dump_cap, shallow_cap, mid_cap) + 1)) catch return;
        defer gpa.free(bytes);
        var r = blob.Reader.init(bytes);
        if (!std.mem.eql(u8, r.take(banked_magic.len) catch return, banked_magic)) return;
        if ((r.readU32() catch return) != banked_version) return;
        // The three pools are saved by two calls (`save` writes the deep entries, `saveShallow` the two
        // shallow halves), so a section whose count does not match this pool is skipped, not fatal.
        const deep = r.readU32() catch return;
        if (deep == self.len) {
            for (self.banked[0..self.len]) |*score| score.* = r.readU32() catch return;
        } else _ = r.take(4 * @as(usize, deep)) catch return;
        const shallow = r.readU32() catch return;
        if (shallow == self.shallow_count) {
            for (self.shallow_banked[0..self.shallow_count]) |*score| score.* = r.readU32() catch return;
        } else _ = r.take(4 * @as(usize, shallow)) catch return;
        const mid = r.readU32() catch return;
        if (mid == self.mid_count) {
            for (self.mid_banked[0..self.mid_count]) |*score| score.* = r.readU32() catch return;
        }
    }

    /// (#417) The final scores as `<path>.final`, the same way `saveBanked` writes `<path>.banked`.
    pub fn saveFinal(self: *const Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const side = try std.fmt.allocPrint(gpa, "{s}.final", .{path});
        defer gpa.free(side);
        const bytes = try gpa.alloc(u8, final_len(self.len, self.shallow_count, self.mid_count));
        defer gpa.free(bytes);
        var w = blob.Writer.init(bytes);
        w.raw(final_magic);
        w.writeU32(final_version);
        w.writeU32(@intCast(self.len));
        for (self.final[0..self.len]) |score| w.writeU32(score);
        w.writeU32(@intCast(self.shallow_count));
        for (self.shallow_final[0..self.shallow_count]) |score| w.writeU32(score);
        w.writeU32(@intCast(self.mid_count));
        for (self.mid_final[0..self.mid_count]) |score| w.writeU32(score);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = side, .data = bytes });
    }

    /// Read `<path>.final` when it is there and matches this pool's counts, like `loadBanked`.
    pub fn loadFinal(self: *Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
        const side = std.fmt.allocPrint(gpa, "{s}.final", .{path}) catch return;
        defer gpa.free(side);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, side, gpa, .limited(final_len(dump_cap, shallow_cap, mid_cap) + 1)) catch return;
        defer gpa.free(bytes);
        var r = blob.Reader.init(bytes);
        if (!std.mem.eql(u8, r.take(final_magic.len) catch return, final_magic)) return;
        if ((r.readU32() catch return) != final_version) return;
        const deep = r.readU32() catch return;
        if (deep == self.len) {
            for (self.final[0..self.len]) |*score| score.* = r.readU32() catch return;
        } else _ = r.take(4 * @as(usize, deep)) catch return;
        const shallow = r.readU32() catch return;
        if (shallow == self.shallow_count) {
            for (self.shallow_final[0..self.shallow_count]) |*score| score.* = r.readU32() catch return;
        } else _ = r.take(4 * @as(usize, shallow)) catch return;
        const mid = r.readU32() catch return;
        if (mid == self.mid_count) {
            for (self.mid_final[0..self.mid_count]) |*score| score.* = r.readU32() catch return;
        }
    }

    pub fn parse(self: *Dump, bytes: []const u8) !void {
        self.len = 0;
        self.dropped = 0;
        self.risk_counts = .{ 0, 0, 0 };
        self.deep_trace = .{};
        self.risk_trace = .{ .{}, .{}, .{} };
        self.draws.store(0, .monotonic);
        self.provenance = null;
        if (bytes.len < dump_header_len) return error.DumpTooShort;
        var r = blob.Reader.init(bytes);
        if (!std.mem.eql(u8, try r.take(dump_magic.len), dump_magic)) return error.BadDumpMagic;
        const count = try r.readU32();
        if (count > dump_cap) return error.DumpTooLarge;
        const v1_len = dump_header_len + @as(usize, count) * dump_entry_len;
        // A v1 file ends after its entries. Anything else has to be exactly one record, so a
        // truncated or foreign trailer is an error instead of a pool that silently claims no provenance.
        if (bytes.len != v1_len and bytes.len != v1_len + provenance_len) return error.WrongDumpFileSize;
        try r.raw(std.mem.sliceAsBytes(self.entries[0..count]));
        self.len = count;
        var bucket_seen: [risk_bucket_count]usize = @splat(0);
        for (0..count) |i| if (riskBucket(self.boardAt(i))) |bucket| {
            self.risk_counts[bucket] += 1;
            if (bucket_seen[bucket] < risk_bucket_cap) {
                self.risk_entry[bucket][bucket_seen[bucket]] = @intCast(i);
                bucket_seen[bucket] += 1;
            }
        };
        if (bytes.len == v1_len) return;
        self.provenance = try decodeProvenance(bytes[v1_len..]);
    }

    pub fn load(self: *Dump, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(dump_header_len + dump_cap * dump_entry_len + provenance_len + 1));
        defer gpa.free(bytes);
        try self.parse(bytes);
        self.loadBanked(io, gpa, path);
        self.loadFinal(io, gpa, path);
    }
};

/// Offline teacher pass: the deep-search value of the stored deep positions, computed once.
///
/// Online distillation (variant `d3`) prices every training move with a 3-ply tree, which costs
/// 30-46 ms/move and puts 100k games at ~35-40 h per seed. The stored deep positions  only need
/// that tree once each: 65,536 x ~20 ms is ~22 min, and the regression that follows runs at the ordinary
/// 0.5 ms/move speed. This is the cheap path to a better `V`, which is what the 8192 rate is limited by
/// (depth alone did not move it: see `docs/solver-history.md` 「深さ別の比較」).
///
/// File layout (all little endian): 8-byte magic `2048-TCH`, u32 entry count, then `count` entries of
/// 20 bytes — 16 bytes board (the post-spawn board, log2 per cell like `Dump`), then the f32 target.
/// The board is post-spawn because `V` is defined on post-spawn boards (that is what `forward` sees).
pub const teacher_magic = "2048-TCH";
/// One `tch` pass is one dump (`dump_cap` = 65,536 samples); the cap is 32x that so several passes can be
/// merged into one teacher file (`tchadd`). The struct is ~40 MB, so it lives on the heap
/// (`nn_main.zig` allocates it), not on the stack.
pub const teacher_cap: usize = 32 * dump_cap;
pub const teacher_header_len = dump_header_len;
pub const teacher_entry_len = dump_entry_len + @sizeOf(f32);

pub const Teachers = struct {
    entries: [teacher_cap][dump_entry_len]u8 = undefined,
    targets: [teacher_cap]f32 = undefined,
    len: usize = 0,
    /// Regression steps drawn from the buffer (`dist`). Not part of the file.
    draws: u64 = 0,

    pub fn append(self: *Teachers, board: Board, target: f64) void {
        std.debug.assert(self.len < teacher_cap);
        self.entries[self.len] = encodeBoard(board);
        self.targets[self.len] = @floatCast(target);
        self.len += 1;
    }

    /// Appends every entry of `other` (a second `tch` pass), stopping at `teacher_cap`.
    /// Returns the number of samples that did not fit.
    pub fn appendBuffer(self: *Teachers, other: *const Teachers) usize {
        const room = teacher_cap - self.len;
        const n = @min(room, other.len);
        for (0..n) |i| {
            @memcpy(&self.entries[self.len + i], &other.entries[i]);
            self.targets[self.len + i] = other.targets[i];
        }
        self.len += n;
        return other.len - n;
    }

    pub fn boardAt(self: *const Teachers, index: usize) Board {
        return decodeBoard(&self.entries[index]);
    }

    pub fn targetAt(self: *const Teachers, index: usize) f64 {
        return self.targets[index];
    }

    fn encodeInto(self: *const Teachers, bytes: []u8) void {
        var w = blob.Writer.init(bytes);
        w.raw(teacher_magic);
        w.writeU32(@intCast(self.len));
        for (0..self.len) |i| {
            w.raw(&self.entries[i]);
            w.writeF32(self.targets[i]);
        }
    }

    pub fn save(self: *const Teachers, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try gpa.alloc(u8, teacher_header_len + self.len * teacher_entry_len);
        defer gpa.free(bytes);
        self.encodeInto(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }

    pub fn parse(self: *Teachers, bytes: []const u8) !void {
        self.len = 0;
        self.draws = 0;
        if (bytes.len < teacher_header_len) return error.TeacherTooShort;
        var r = blob.Reader.init(bytes);
        if (!std.mem.eql(u8, try r.take(teacher_magic.len), teacher_magic)) return error.BadTeacherMagic;
        const count = try r.readU32();
        if (count > teacher_cap) return error.TeacherTooLarge;
        if (bytes.len != teacher_header_len + @as(usize, count) * teacher_entry_len) return error.WrongTeacherFileSize;
        for (0..count) |i| {
            try r.raw(&self.entries[i]);
            self.targets[i] = try r.readF32();
        }
        self.len = count;
    }

    pub fn load(self: *Teachers, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(teacher_header_len + teacher_cap * teacher_entry_len + 1));
        defer gpa.free(bytes);
        try self.parse(bytes);
    }
};

/// One teacher pass over `dump`: each stored afterstate is completed with one uniformly drawn
/// spawn and priced with `teacherValue` at `mode` (the caller uses `.deep3`). One spawn per position on
/// purpose: the stored target is then a one-sample estimate of the spawn expectation, which is all a
/// single regression step on a single board can express anyway. The spawns come from `rng`, so the pass
/// is reproducible.
///
/// The sample's input is the dump's **afterstate**, not the post-spawn board: every consumer of `V`
/// (the policy at `pickMove`, the search leaf, the `td1` bootstrap) feeds it an afterstate, and the
/// `d3` variant pairs `A_t` with `r_t + deep3(S_{t+1})`. Using the post-spawn board as the input while
/// the target prices the same post-spawn board shifts the input distribution by one tile and puts
/// label noise between the two halves of the update (the TD half says `V(A) = r + V(A')` for the same
/// board contents), so the spawn stays in the target's search and out of the input.
pub fn computeTeachers(net: *const Net, buffer: *Teachers, dump: *const Dump, rng: std.Random, mode: Mode) void {
    buffer.len = 0;
    for (0..dump.len) |i| {
        // the input is the stored afterstate, exactly what every V consumer evaluates
        buffer.append(dump.boardAt(i), deepSampleTarget(net, dump.boardAt(i), rng, mode));
    }
}

/// One regression step on a drawn teacher pair (`dist`). Same gradient path as a TD step; the
/// target comes from the cached teacher file instead of a bootstrap. 1/2 of the steps are these, so the
/// self-play half keeps the early game (which the deep buffer never covers) from drifting.
fn distStep(net: *Net, rng: std.Random, buffer: *Teachers, lr: f64, cache: *Cache) void {
    const index = rng.uintLessThan(usize, buffer.len);
    buffer.draws += 1;
    _ = forward(net, buffer.boardAt(index), cache);
    train(net, cache, buffer.targetAt(index), lr);
}

/// TD(lambda) eligibility trace of the plain per-move path: `trace = lambda * trace + grad V`
/// (gamma = 1: the target of an afterstate is its reward plus the next afterstate value),
/// then `net -= lr * (V - target) * trace`.
fn trainTrace(net: *Net, cache: *const Cache, target: f64, lr: f64, trace: *Net, lambda: f64) void {
    var grad = gradOf(net, cache);
    const d = cache.out - target;
    const tz = flat(trace);
    for (flat(&grad), tz) |g, *z| z.* = lambda * z.* + g;
    for (flat(net), tz) |*w, z| w.* -= lr * d * z;
}

/// Gradient of `forward`'s output with respect to every parameter, using the activations in `cache`.
fn gradOf(net: *const Net, cache: *const Cache) Net {
    var g = std.mem.zeroes(Net);
    var da1: [h1_size]f64 = @splat(0);
    for (0..h2_size) |j| {
        const dz2: f64 = actGrad(cache.z2[j], net.w3[j]);
        g.w3[j] = cache.a2[j];
        g.b2[j] = dz2;
        for (0..h1_size) |i| {
            g.w2[j][i] = dz2 * cache.a1[i];
            da1[i] += net.w2[j][i] * dz2;
        }
    }
    g.b3 = 1;
    if (comptime corner_head) {
        for (cache.corner_codes) |code| g.corner[code] += 1;
    }
    for (0..h1_size) |i| {
        const dz1 = actGrad(cache.z1[i], da1[i]);
        g.b1[i] = dz1;
        for (cache.rows) |row| g.w1[row][i] += dz1;
    }
    return g;
}

/// Stored afterstates of one game for the variants (ring buffer; the last `step_cap` steps are kept).
/// shortcut: games longer than step_cap only replay/sweep their last step_cap afterstates, upgrade if games get that long.
const step_cap = 8192;
const Step = struct { after: Board, reward: f64 };

/// Cap on the n-step lookahead the window allocates; the CLI variant uses 4.
/// shortcut: longer returns than `nstep_cap` are treated as `nstep_cap`, raise the cap (8 * 72 bytes per game) if tried.
pub const nstep_cap = 8;

/// Pending steps of an n-step return, oldest first. A step's target is known once the values of the n-1
/// steps after it are: their rewards plus V of the next afterstate (0 at game over).
const NStepWindow = struct {
    slots: [nstep_cap]Step = undefined,
    len: usize = 0,
    n: usize,

    pub const Done = struct { after: Board, target: f64 };

    fn init(n: usize) NStepWindow {
        std.debug.assert(n >= 1);
        return .{ .n = @min(n, nstep_cap) };
    }

    /// Add one step. `value` = V(afterstate) of that step, which closes the target of the step leaving
    /// the window; that step is returned once the window is full, otherwise null.
    fn push(self: *NStepWindow, step: Step, value: f64) ?Done {
        const closed: ?Done = if (self.len == self.n) .{ .after = self.slots[0].after, .target = self.rewardSum() + value } else null;
        if (closed != null) self.dropFront();
        self.slots[self.len] = step;
        self.len += 1;
        return closed;
    }

    /// Game over: the remaining steps, oldest first, with the truncated return of their rewards alone.
    fn nextFinish(self: *NStepWindow) ?Done {
        if (self.len == 0) return null;
        const done: Done = .{ .after = self.slots[0].after, .target = self.rewardSum() };
        self.dropFront();
        return done;
    }

    fn rewardSum(self: *const NStepWindow) f64 {
        var g: f64 = 0;
        for (self.slots[0..self.len]) |s| g += s.reward;
        return g;
    }

    fn dropFront(self: *NStepWindow) void {
        std.mem.copyForwards(Step, self.slots[0 .. self.len - 1], self.slots[1..self.len]);
        self.len -= 1;
    }
};

/// TD(0) on afterstates over one self-play game (greedy 1-ply moves, fixed rng).
/// Target for the previous afterstate = its scaled reward + V(next afterstate); 0 after game over.
/// `diag` (optional) records each step's TD error and value change; it does not touch the rng or the update.
pub fn trainGame(net: *Net, rng: std.Random, lr: f64, diag: ?*Diag) u32 {
    return trainGameOptsUnchecked(net, rng, lr, diag, .{}).score;
}

pub const GameResult = struct {
    score: u32,
    moves: u32,
    capped: bool = false,
    timed_out: bool = false,
    /// Diagnostic partial result on a timeout; never a completed-game reach count.
    max_tile: core.Tile = 0,
};

/// `trainGame` with options. `diag` is only recorded on the default path (`opts` all off).
/// Returns `error.ShapeRequiresPlainTd1` rather than silently dropping a shaped reward on a
/// path that does not implement it.
pub fn trainGameOpts(net: *Net, rng: std.Random, lr: f64, diag: ?*Diag, opts: Options) OptionsError!GameResult {
    try validateOptions(opts);
    return trainGameOptsUnchecked(net, rng, lr, diag, opts);
}

fn trainGameOptsUnchecked(net: *Net, rng: std.Random, lr: f64, diag: ?*Diag, opts: Options) GameResult {
    if (opts.nstep > 0 and !usesMixStart(opts)) return trainGameNStep(net, rng, lr, opts.nstep, opts.move_cap, opts.game_time_limit_ns);
    if (opts.priority != null and !opts.death) return trainGamePerMove(net, rng, lr, diag, opts);
    if (!opts.backward and opts.replay_k == 0 and !opts.death) return trainGamePerMove(net, rng, lr, diag, opts);
    const start = gameStartTime(opts.game_time_limit_ns);
    var steps: [step_cap]Step = undefined;
    var n: usize = 0;
    var state = GameState.gameStart(rng);
    var cache: Cache = .{};
    var pending: ?Pick = null;
    while (true) {
        // Stop before the pick: a capped game is pathological, and its unfinished tail must not
        // enter any target. The check reads no rng, so every normal game is unchanged.
        if (opts.move_cap > 0 and n >= @as(usize, opts.move_cap)) return .{ .score = state.score, .moves = @intCast(n), .capped = true };
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) return .{ .score = state.score, .moves = @intCast(n), .capped = true, .timed_out = true, .max_tile = core.maxTile(state.board) };
        const pick = pickMove(net, state, opts.death) orelse break;
        // With replay_k > 0 this path, not `tdBootstrap`, is the online TD update. Keep the
        // live `pick.value` unless a frozen target was asked for, so the default stays bit-identical.
        const next_value = if (opts.target_net != null) bootstrapValue(net, opts, pick.after) else pick.value;
        if (pending) |p| if (!opts.backward and !opts.death) trainAfter(net, &cache, p.after, p.reward + next_value, lr);
        steps[n % step_cap] = .{ .after = pick.after, .reward = pick.reward };
        n += 1;
        pending = pick;
        _ = state.move(pick.dir, rng);
    }
    if (pending) |p| if (!opts.backward and !opts.death) trainAfter(net, &cache, p.after, p.reward, lr);

    if (opts.backward or opts.death) {
        var i = n;
        while (i > n -| step_cap) {
            i -= 1;
            const s = steps[i % step_cap];
            const next = if (i + 1 < n) bootstrapValue(net, opts, steps[(i + 1) % step_cap].after) else 0;
            trainAfter(net, &cache, s.after, s.reward + next, lr);
        }
    }
    if (opts.replay_k > 0) {
        const lr_replay = lr * opts.replay_lr_scale;
        // One trace for the whole sweep: the TD(lambda) of the replayed tail. Unused (all zeros,
        // never read) when `sweep_lambda == 0`, which keeps the TD(0) sweep bit for bit.
        var sweep_trace: Net = std.mem.zeroes(Net);
        var i = n -| @min(opts.replay_k, step_cap);
        while (i < n) : (i += 1) {
            const s = steps[i % step_cap];
            const next = if (i + 1 < n) bootstrapValue(net, opts, steps[(i + 1) % step_cap].after) else 0;
            if (opts.sweep_lambda > 0) {
                _ = forward(net, s.after, &cache);
                trainTrace(net, &cache, s.reward + next, lr_replay, &sweep_trace, opts.sweep_lambda);
            } else trainAfter(net, &cache, s.after, s.reward + next, lr_replay);
        }
    }
    return .{ .score = state.score, .moves = @intCast(n) };
}

fn trainAfter(net: *Net, cache: *Cache, after: Board, target: f64, lr: f64) void {
    _ = forward(net, after, cache);
    train(net, cache, target, lr);
}

pub fn valueOf(net: *const Net, after: Board) f64 {
    var cache: Cache = .{};
    return forward(net, after, &cache);
}

/// V of the afterstate that closes a TD target. A frozen target net answers the bootstrap;
/// without one this is exactly the old `valueOf(net, after)`.
fn bootstrapValue(net: *const Net, opts: Options, after: Board) f64 {
    return valueOf(opts.target_net orelse net, after);
}

/// Global L2 norm the averaged symmetry gradient is clipped to. Measured averaged-gradient norms are
/// 0.04..0.26 on a fresh net but 4..300 late in training, so a unit-norm step is a no-op early and, with lr,
/// caps a late-game update at lr = 0.003 against a mean |w| of 0.44.
pub const sym_batch_clip: f64 = 1.0;

/// Batch symmetry: 8 gradients from one snapshot, averaged elementwise, one SGD step.
fn trainSymBatch(net: *Net, after: Board, target: f64, lr: f64) void {
    var grad = std.mem.zeroes(Net);
    var cache: Cache = .{};
    for (0..symmetry_count) |k| {
        const v = forward(net, transformBoard(k, after), &cache);
        const step = gradOf(net, &cache);
        for (flat(&grad), flat(@constCast(&step))) |*acc, x| acc.* += (v - target) * x;
    }
    for (flat(&grad)) |*acc| acc.* /= @as(f64, @floatFromInt(symmetry_count));
    var norm2: f64 = 0;
    for (flat(&grad)) |x| norm2 += x * x;
    const norm = @sqrt(norm2);
    const scale: f64 = if (norm > sym_batch_clip) sym_batch_clip / norm else 1;
    for (flat(net), flat(&grad)) |*w, x| w.* -= lr * scale * x;
}

/// Bound the TD target at `Options.clamp` (0 = untouched), so a diverging value cannot bootstrap
/// itself into `inf`.
fn clampTarget(target: f64, opts: Options) f64 {
    if (!(opts.clamp > 0)) return target;
    return std.math.clamp(target, -opts.clamp, opts.clamp);
}

/// The tile level of a board for `Options.tile_alpha`: 0 up to a max tile of 2048, 1 at 4096,
/// 2 at 8192 or more (capped).
pub fn tileLevel(board: Board) f64 {
    const max = core.maxTile(board);
    if (max <= 2048) return 0;
    const lg = std.math.log2_int(core.Tile, max);
    return @min(@max(@as(f64, @floatFromInt(lg)) - 11, 0), 2);
}

/// The step size of one per-move TD sample: `lr` itself, or up to `lr * (1 + tail_alpha)` when the
/// board the target bootstrapped from is nearly full, times the tile weighting `1 + tile_alpha *
/// tileLevel(board)`. Exact SGD loss weighting, see `Options.tail_alpha` / `Options.tile_alpha`.
pub fn tailWeight(opts: Options, board: Board, lr: f64) f64 {
    if (opts.tail_alpha <= 0 and opts.tile_alpha <= 0) return lr;
    var w: f64 = 1;
    if (opts.tail_alpha > 0) {
        const empty: f64 = @floatFromInt(core.countEmpty(board));
        w += opts.tail_alpha * (15 - empty) / 15;
    }
    if (opts.tile_alpha > 0) w += opts.tile_alpha * tileLevel(board);
    return lr * w;
}

/// Empty-cell potential `Phi(board) = shape_c * countEmpty(board) / 15`: 0 on a full board,
/// `shape_c` on the empty board. It is dimensionless per empty cell, so `shape_c` sets the reward scale.
fn shapePotential(board: Board, shape_c: f64) f64 {
    const empty: f64 = @floatFromInt(core.countEmpty(board));
    return shape_c * empty / 15;
}

/// Shaped reward of one non-terminal TD transition. The `shape_c == 0` branch returns the raw
/// reward itself (not `raw + 0.0`), keeping `base`/`par` bit-identical.
fn shapedReward(p: Pick, next: Pick, opts: Options) f64 {
    if (opts.shape_c == 0) return p.reward;
    return p.reward + shapePotential(next.after, opts.shape_c) - shapePotential(p.after, opts.shape_c);
}

/// Shaped reward of the last transition: the terminal afterstate has no empty cell, so its
/// potential is 0 and only `-Phi(p.after)` remains.
fn shapedTerminalReward(p: Pick, opts: Options) f64 {
    if (opts.shape_c == 0) return p.reward;
    return p.reward - shapePotential(p.after, opts.shape_c);
}

/// One per-move TD update on `after` with `target`: all 8 dihedral transforms when `opts.symmetry`,
/// and TD(lambda) through `trace` when `opts.lambda > 0` (otherwise the plain TD(0) `train` step).
fn trainStep(net: *Net, cache: *Cache, after: Board, target: f64, lr: f64, opts: Options, trace: *Net) void {
    if (opts.sym_batch) return trainSymBatch(net, after, target, lr);
    if (opts.per_move_adam) |state| {
        // (#430) The plain step runs first, only so its delta can be read back as the gradient.
        _ = forward(net, after, cache);
        state.save(net, cache.rows);
        trainCappedInner(net, cache, target, lr, opts.step_clip);
        state.apply(net, lr);
        return;
    }
    const transforms: usize = if (opts.symmetry) symmetry_count else 1;
    for (0..transforms) |k| {
        _ = forward(net, if (opts.symmetry) transformBoard(k, after) else after, cache);
        if (opts.popart) |popart| {
            const normalized_target = popart.startTrainingUpdate(net, cache, target);
            trainCappedTc(net, cache, normalized_target, lr, opts.step_clip, opts.temporal_coherence);
            popart.finishTrainingUpdate(net);
        } else if (opts.lambda > 0) {
            trainTrace(net, cache, target, lr, trace, opts.lambda);
        } else {
            trainCappedTc(net, cache, target, lr, opts.step_clip, opts.temporal_coherence);
        }
    }
}

/// Start of a `restart` game: a stored deep afterstate plus exactly one fresh spawn re-rolled from
/// `rng` (so the games from one dump differ, and one rng draw per game keeps them reproducible). Score 0:
/// only score deltas enter the target, and the stored board carries no score.
fn restartState(rng: std.Random, buffer: *Dump, risk: bool, info: ?*DrawInfo) GameState {
    var state = GameState{ .board = if (risk) buffer.drawRisk(rng, info) else buffer.draw(rng, info), .score = 0 };
    _ = state.spawnRandomTile(rng);
    return state;
}

/// The dihedral index of the transpose (`symmetryMap` k = 7); see `transpose_updates` (#362).
pub const transpose_sym: usize = 7;

/// The dihedral transform drawn for one per-move TD update. `rtgt` draws once and gives the same
/// `k` to the input afterstate and to the target's next board, so the update is the TD update of the
/// rotated transition. `rsym` keeps the target canonical and rotates only the input.
const UpdateSym = struct {
    /// Transform of the stored afterstate (the trained input), or null for none.
    after: ?usize = null,
    /// Transform of the target's next board, or null for none. Only `rtgt` sets it.
    next: ?usize = null,
};

/// One draw per update for `rtgt`/`rsym`; `base` returns `.{}` and draws nothing, so its rng stream,
/// spawns and updates stay bit-identical. `distill_only` skips both `tdUpdate` calls below.
fn updateSym(rng: std.Random, opts: Options) UpdateSym {
    if (opts.rtgt) {
        const k = rng.uintLessThan(usize, symmetry_count);
        return .{ .after = k, .next = k };
    }
    if (opts.transpose_updates and rng.boolean()) {
        return .{ .after = transpose_sym, .next = transpose_sym };
    }
    if (opts.rsym) return .{ .after = rng.uintLessThan(usize, symmetry_count) };
    return .{};
}

fn symBoard(board: Board, k: ?usize) Board {
    return if (k) |index| transformBoard(index, board) else board;
}

fn symState(state: GameState, k: ?usize) GameState {
    return if (k) |index| .{ .board = transformBoard(index, state.board), .score = state.score } else state;
}

/// The expected-spawn bootstrap (#321): `bestAfterValue` of the pending afterstate averaged over every
/// spawn outcome the game could produce there, i.e. `V` of the greedy 1-ply reply to each. Cells are
/// uniform and the tile is 0.9/0.1, so the weights sum to 1 and a board with no empty cell has no spawn
/// left to average (0, the value of a finished game). Read-only: no spawn is drawn and no weight moves.
fn expectedSpawnValue(net: *const Net, after: Board, cells_k: u8) f64 {
    const empties = core.countEmpty(after);
    if (empties == 0) return 0;
    const vfn: Value = .{ .single = net };
    var cells: [core.BoardCellCount]u8 = undefined;
    var n: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (after[r][c] != 0) continue;
            cells[n] = @intCast(r * core.BoardSize + c);
            n += 1;
        }
    }
    const take = if (cells_k == 0 or n <= cells_k) n else blk: {
        var h: u64 = 0x9e3779b97f4a7c15;
        for (after) |row| {
            for (row) |v| {
                h ^= v;
                h *%= 0x100000001b3;
            }
        }
        var i: usize = 0;
        while (i < cells_k) : (i += 1) {
            h = h *% 6364136223846793005 +% 1442695040888963407;
            const j = i + @as(usize, @intCast((h >> 33) % (n - i)));
            const t = cells[i];
            cells[i] = cells[j];
            cells[j] = t;
        }
        break :blk @as(usize, cells_k);
    };
    var total: f64 = 0;
    for (cells[0..take]) |cell| {
        const r = @as(usize, cell) / core.BoardSize;
        const c = @as(usize, cell) % core.BoardSize;
        for ([_]struct { value: core.Tile, p: f64 }{ .{ .value = 2, .p = 0.9 }, .{ .value = 4, .p = 0.1 } }) |spawn| {
            var child: GameState = .{ .board = after };
            child.board[r][c] = spawn.value;
            total += spawn.p * bestAfterValue(vfn, child);
        }
    }
    return total / @as(f64, @floatFromInt(take));
}

/// One non-terminal per-move TD update: draw the update's symmetry once, build the target
/// from the next board rotated by the same `k`, and train the rotated afterstate. Returns the target for
/// the diagnostics and the priority buffer. `spawned` is the post-spawn board the pending step led into
/// (this move has not been applied yet), the board the `search2` and `teacher` targets evaluate.
fn tdUpdate(net: *Net, cache: *Cache, p: Pick, next: Pick, spawned: GameState, lr: f64, rng: std.Random, opts: Options, trace: *Net) f64 {
    const sym = updateSym(rng, opts);
    const reward = if (opts.value_exclusive) next.reward else shapedReward(p, next, opts);
    const bootstrap = if (opts.expected_spawn) expectedSpawnValue(net, p.after, opts.expected_spawn_cells) else tdBootstrap(net, next, spawned, opts, sym.next);
    const target = clampTarget(reward + bootstrap, opts);
    trainStep(net, cache, symBoard(p.after, sym.after), target, tailWeight(opts, spawned.board, lr), opts, trace);
    return target;
}

/// The last update of a game: a terminal transition has no next board, so its target is
/// the (possibly shaped) reward alone and is never rotated; the input afterstate still gets the
/// update's one draw. With `expected_spawn` the target also prices the spawns that would have followed
/// `p.after` (#321), where the sampled run saw the one tile that ended the game: the drawn tile always
/// kills the board, but the spawns the expectation averages over are not all dead.
fn tdTerminalUpdate(net: *Net, cache: *Cache, p: Pick, spawned: GameState, lr: f64, rng: std.Random, opts: Options, trace: *Net) f64 {
    const sym = updateSym(rng, opts);
    const reward = shapedTerminalReward(p, opts);
    // Exclusive pricing (#499): a terminal afterstate has no next move, so nothing is left to earn.
    const target = if (opts.value_exclusive) 0 else if (opts.expected_spawn) reward + expectedSpawnValue(net, p.after, opts.expected_spawn_cells) else reward;
    trainStep(net, cache, symBoard(p.after, sym.after), target, tailWeight(opts, spawned.board, lr), opts, trace);
    return target;
}

/// Opt-in census of the boards the start mix actually starts from (#414), enabled by
/// `GAME2048_START_STATS=1`. The recipe names shares (70% deep, 30% mid-depth), but the boards the net
/// learns from are what the pool realized: the deep pool is thin at 8192 and `drawRisk` may redraw or
/// fall back. Counting draws nothing from any rng, so every seed's start stream stays bit-identical.
pub var start_stats: bool = false;

/// The four classes a training start comes from, in the order the mix draws them.
pub const StartBand = enum { opening, shallow, mid, risk };
pub const start_band_count = std.enums.values(StartBand).len;
/// Max-tile slots hold log2(tile): 1 for a 2 up to 16 for a 65536, and 0 for a board with no tile.
pub const start_tile_slots = 17;
const start_empties_slots = core.BoardCellCount;

/// `[band][log2(max tile)][empty cells]`, atomic because `par` starts the games on worker threads.
pub var start_counts: [start_band_count][start_tile_slots][start_empties_slots]std.atomic.Value(u64) = @splat(@splat(@splat(std.atomic.Value(u64).init(0))));
/// Deep-start draws, how many extra draws they needed, and how many ended in `drawRisk`'s fallback.
pub var start_risk_draws: std.atomic.Value(u64) = .init(0);
pub var start_risk_redraws: std.atomic.Value(u64) = .init(0);
pub var start_risk_fallbacks: std.atomic.Value(u64) = .init(0);

/// One realized start. `band` is the class the draw asked for; the histogram counts the board the run
/// plays, so a drawn mid-depth board whose spawn leaves 6 empty cells is still filed under `mid`: the
/// label answers "what did the recipe hand the trainer", not "which pool would hold it".
fn recordStart(board: Board, band: StartBand) void {
    if (!start_stats) return;
    const max = core.maxTile(board);
    const tile: usize = if (max == 0) 0 else @min(@as(usize, std.math.log2_int(core.Tile, max)), start_tile_slots - 1);
    const empties: usize = @min(countEmpty(board), start_empties_slots - 1);
    _ = start_counts[@backingInt(band)][tile][empties].fetchAdd(1, .monotonic);
}

/// Counters reset for a test that asserts a census; the process-wide counters are otherwise written once.
pub fn resetStartStats() void {
    for (&start_counts) |*band| for (band) |*tile| for (tile) |*slot| slot.store(0, .monotonic);
    start_risk_draws.store(0, .monotonic);
    start_risk_redraws.store(0, .monotonic);
    start_risk_fallbacks.store(0, .monotonic);
}

pub fn startBandTotal(band: StartBand) u64 {
    var total: u64 = 0;
    for (start_counts[@backingInt(band)]) |tile| for (tile) |slot| {
        total += slot.load(.monotonic);
    };
    return total;
}

/// Every recorded start, over every band.
pub fn startTotal() u64 {
    var total: u64 = 0;
    for (std.enums.values(StartBand)) |band| total += startBandTotal(band);
    return total;
}

/// How many starts of `band` held exactly `tile` and `empties` empty cells.
pub fn startCellCount(band: StartBand, tile: core.Tile, empties: usize) u64 {
    const level: usize = if (tile == 0) 0 else @min(@as(usize, std.math.log2_int(core.Tile, tile)), start_tile_slots - 1);
    if (empties >= start_empties_slots) return 0;
    return start_counts[@backingInt(band)][level][empties].load(.monotonic);
}

/// The census as the lines a screen reads: one share per band, the shares the recipe asked for, the
/// deep-draw counters, and one `METRIC start_<band>_<tile>_<empties>=<n>` per non-empty cell.
pub fn printStartStats(opts: Options) void {
    if (!start_stats) return;
    const total = startTotal();
    if (total == 0) return;
    const slice = @as(f64, @floatFromInt(total));
    const share = struct {
        fn of(count: u64, all: f64) f64 {
            return @as(f64, @floatFromInt(count)) / all;
        }
    }.of;
    std.debug.print("start census: {d} starts, risk {d} ({d:.1}%), mid {d} ({d:.1}%), shallow {d} ({d:.1}%), opening {d} ({d:.1}%)\n", .{
        total,
        startBandTotal(.risk),
        100 * share(startBandTotal(.risk), slice),
        startBandTotal(.mid),
        100 * share(startBandTotal(.mid), slice),
        startBandTotal(.shallow),
        100 * share(startBandTotal(.shallow), slice),
        startBandTotal(.opening),
        100 * share(startBandTotal(.opening), slice),
    });
    inline for (std.enums.values(StartBand)) |band| {
        std.debug.print("METRIC start_band_{s}={d}\nMETRIC start_share_{s}={d:.4}\n", .{
            @tagName(band), startBandTotal(band), @tagName(band), share(startBandTotal(band), slice),
        });
    }
    // What the recipe asked for, so a check compares the realization to the setting instead of to a
    // number baked into the script. `restart` is the old all-deep family and asks for no mid-depth start.
    const configured_risk: f64 = if (opts.restart) 1 else @as(f64, @floatFromInt(opts.restart_percent)) / 100;
    const configured_shallow: f64 = if (opts.restart) 0 else @as(f64, @floatFromInt(opts.shallow_percent)) / 100;
    std.debug.print("METRIC start_configured_risk={d:.2}\nMETRIC start_configured_shallow={d:.2}\n", .{ configured_risk, configured_shallow });
    std.debug.print("METRIC start_risk_draws={d}\nMETRIC start_risk_redraws={d}\nMETRIC start_risk_fallbacks={d}\n", .{
        start_risk_draws.load(.monotonic), start_risk_redraws.load(.monotonic), start_risk_fallbacks.load(.monotonic),
    });
    inline for (std.enums.values(StartBand)) |band| {
        for (0..start_tile_slots) |level| {
            for (0..start_empties_slots) |empties| {
                const count = start_counts[@backingInt(band)][level][empties].load(.monotonic);
                if (count == 0) continue;
                const tile: core.Tile = if (level == 0) 0 else @as(core.Tile, 1) << @intCast(level);
                std.debug.print("METRIC start_{s}_{d}_{d}={d}\n", .{ @tagName(band), tile, empties, count });
            }
        }
    }
}

/// The start-mix families (`restart`/`restart_percent`/`shallow_percent`) own their own trainer, so an
/// `nstep` must be applied *there* (see `trainGamePerMove`) instead of on the plain `trainGameNStep`
/// path, which always starts from an empty board (#438).
fn usesMixStart(opts: Options) bool {
    return opts.restart or opts.restart_percent > 0 or opts.shallow_percent > 0;
}

fn shouldRestart(percent: u8, draw: u8) bool {
    return percent != 0 and (percent >= 100 or draw < percent);
}

fn shallowStartState(rng: std.Random, buffer: *Dump, info: ?*DrawInfo) GameState {
    const board = buffer.drawShallow(rng, info);
    // The band is the drawn board's half, before the spawn: a shallow board with 9 empty cells would
    // otherwise look like the mid band's 7..8 once the spawn removes one.
    recordStart(board, if (isMidStart(board)) .mid else .shallow);
    var state = GameState{ .board = board, .score = 0 };
    _ = state.spawnRandomTile(rng);
    return state;
}

/// One draw per game splits the start classes, so `restart_percent` stays the risk share even when a
/// shallow share is added: `[0, restart_percent)` risk, `[restart_percent, restart_percent +
/// shallow_percent)` shallow, the rest an ordinary opening.
fn mixedStartState(rng: std.Random, opts: Options, info: ?*DrawInfo) GameState {
    const draw: u8 = @intCast(rng.uintLessThan(u8, 100));
    if (opts.restart or shouldRestart(opts.restart_percent, draw)) {
        const state = restartState(rng, opts.dump.?, opts.risk_restart, info);
        recordStart(state.board, .risk);
        return state;
    }
    if (@as(u16, draw) < @as(u16, opts.restart_percent) + opts.shallow_percent) return shallowStartState(rng, opts.shallow_dump.?, info);
    const state = GameState.gameStart(rng);
    recordStart(state.board, .opening);
    return state;
}

/// The state a pinned start class means, drawn without the class draw (#415). The risk and opening
/// starts consume the rng like their drawn counterparts; a `shallow` draw covers both pool bands, and
/// `shallowStartState` records the band the board actually sits in.
fn pinnedStartState(rng: std.Random, opts: Options, class: StartBand, info: ?*DrawInfo) GameState {
    switch (class) {
        .risk => {
            const state = restartState(rng, opts.dump.?, opts.risk_restart, info);
            recordStart(state.board, .risk);
            return state;
        },
        .shallow, .mid => return shallowStartState(rng, opts.shallow_dump.?, info),
        .opening => {
            const state = GameState.gameStart(rng);
            recordStart(state.board, .opening);
            return state;
        },
    }
}

fn trainingStartState(rng: std.Random, opts: Options, info: ?*DrawInfo) GameState {
    if (opts.start_class) |class| return pinnedStartState(rng, opts, class, info);
    if (opts.shallow_percent > 0) return mixedStartState(rng, opts, info);
    if (opts.restart or (opts.restart_percent > 0 and shouldRestart(
        opts.restart_percent,
        if (opts.restart_percent >= 100) 0 else @intCast(rng.uintLessThan(u8, 100)),
    ))) {
        const state = restartState(rng, opts.dump.?, opts.risk_restart, info);
        recordStart(state.board, .risk);
        return state;
    }
    const state = GameState.gameStart(rng);
    recordStart(state.board, .opening);
    return state;
}

fn trainGamePerMove(net: *Net, rng: std.Random, lr: f64, diag: ?*Diag, opts: Options) GameResult {
    const start = gameStartTime(opts.game_time_limit_ns);
    const pr = opts.priority;
    const vfn: Value = .{ .single = net };
    var start_info: DrawInfo = .{};
    var state = trainingStartState(rng, opts, &start_info);
    var pending: ?Pick = null;
    var cache: Cache = undefined;
    var dist_tick: u32 = 0;
    var moves: u32 = 0;
    var trace: Net = undefined;
    if (opts.lambda > 0) trace = std.mem.zeroes(Net);
    // (#417) An offline Monte-Carlo target for a drawn start: the board its own game recorded goes on
    // to earn `final - banked`, and `mc_mix` percent of the pool starts train `V(drawn)` toward it
    // once, before the game's own TD updates. The draw comes after the start, so a run with `mc_mix`
    // on does not share its spawn stream with an off run.
    if (opts.mc_mix > 0 and start_info.final != 0 and rng.uintLessThan(u8, 100) < opts.mc_mix) {
        _ = forward(net, start_info.drawn, &cache);
        trainStep(net, &cache, start_info.drawn, mcTarget(start_info), lr, opts, &trace);
    }
    // n-step returns over the start-mix trainer (#438). `n = 0/1` never touches the window, so every
    // older seed stays bit-identical; `n > 1` trains a step once `n` of its successors' rewards are in.
    const nstep = opts.nstep;
    var window: [nstep_cap]Step = undefined;
    var window_len: usize = 0;
    while (true) {
        // See `Options.move_cap`: stop before the search, and before the pending step's update.
        if (opts.move_cap > 0 and moves >= opts.move_cap) {
            if (diag) |d| d.finish();
            return .{ .score = state.score, .moves = moves, .capped = true };
        }
        // Checking a monotonic clock on every move is expensive relative to the small 1-ply
        // network evaluation. Timeout limits are safety bounds, not move-exact accounting: check
        // at move zero (preserving a zero limit) and once per 64 moves thereafter.
        if (moves % 64 == 0 and gameTimeLimitReached(start, opts.game_time_limit_ns)) {
            if (diag) |d| d.finish();
            return .{ .score = state.score, .moves = moves, .capped = true, .timed_out = true, .max_tile = core.maxTile(state.board) };
        }
        var pick = selfplayPick(vfn, state, opts.death, opts.selfplay, opts.teacher, opts.sym_leaf) orelse break;
        // The afterstates of the moves this state did not take (#499). The greedy pick's own afterstate
        // is the one the pending update below trains; the other three are what the eval's search ranks
        // against it, and they only ever get a value the net generalizes to. Each takes one TD step
        // here, priced the way the taken move's is: a spawn from the game's own stream, then the
        // 1-ply greedy continuation. A board with no empty cell, or one the spawn leaves dead, is a
        // terminal transition and takes the reward alone.
        if (opts.offpolicy_scale > 0 and !opts.distill_only and nstep <= 1) {
            for ([_]Direction{ .up, .left, .down, .right }) |d| {
                if (d == pick.dir) continue;
                var branch = state;
                const moved = branch.slideTrusted(d);
                if (!moved.changed) continue;
                const after = branch.board;
                // the same convention the taken move's update uses (`tdUpdate`): inclusive prices the
                // afterstate as its own reward plus the value of the next afterstate.
                var target = if (opts.value_exclusive) 0 else rewardOf(moved.score_delta, state.board, after);
                if (branch.spawnRandomTile(rng)) {
                    if (pickMoveValue(vfn, branch, opts.death)) |cont| {
                        target += if (opts.value_exclusive) cont.reward + cont.value else cont.value;
                    }
                }
                trainStep(net, &cache, after, target, tailWeight(opts, state.board, lr * opts.offpolicy_scale), opts, &trace);
            }
        }
        //: with probability `explore` play a uniformly random legal move, so the self-play walks
        // through boards the greedy policy would never visit. `0` (the default) draws nothing from the
        // rng, so every older seed still spawns the same tiles. Trained targets then include the random
        // step, which is why the variant loses badly: see `warm_open` for the target-free opening.
        if (opts.explore > 0 and rng.float(f64) < opts.explore) {
            if (randomPick(vfn, state, rng, opts.death)) |p| pick = p;
        }
        // opening diversity: the first `warm_open` moves are random and produce NO training
        // sample, so the games start from boards the greedy policy never reaches while every stored
        // target still comes from greedy play (random-move targets poisoned the value, see `explore`).
        if (moves < opts.warm_open) {
            if (randomPick(vfn, state, rng, opts.death)) |p| pick = p;
            moves += 1;
            pending = null;
            _ = state.move(pick.dir, rng);
            continue;
        }
        moves += 1;
        if (opts.dump_record) if (opts.dump) |buffer| {
            if (opts.risk_dump_record) buffer.offerRisk(pick.after, state.score) else buffer.offer(pick.after, state.score);
        };
        if (opts.shallow_dump_record) if (opts.shallow_dump) |buffer| buffer.offerShallow(pick.after, state.score);
        if (pending) |p| {
            if (!opts.distill_only and nstep > 1) {
                // V of what follows the chain's last step: the afterstate of the move just picked.
                const end = tdBootstrap(net, pick, state, opts, null);
                window[window_len] = .{ .after = p.after, .reward = p.reward };
                window_len += 1;
                if (window_len == nstep) {
                    var target = end;
                    for (window[0..window_len]) |step| target += step.reward;
                    trainStep(net, &cache, window[0].after, target, tailWeight(opts, state.board, lr), opts, &trace);
                    std.mem.copyForwards(Step, window[0 .. window_len - 1], window[1..window_len]);
                    window_len -= 1;
                }
            } else if (!opts.distill_only) {
                // `state` is still the post-spawn board the pending step led into (this move has not been
                // applied yet), which is the board the `search2` and `teacher` targets evaluate.
                const target = tdUpdate(net, &cache, p, pick, state, lr, rng, opts, &trace);
                if (diag) |d| d.push(p.after, @abs(target - p.value), pick.value - p.value);
                if (pr) |b| b.push(.{ .after = p.after, .reward = p.reward, .next = pick.after, .terminal = false, .err = @abs(target - p.value) });
            }
        }
        pending = pick;
        //: the teacher regression only every `distill_every` steps and at its own rate, so the
        // shallow half of the game keeps the parameters it learned.
        if (opts.distill) |buffer| if (buffer.len > 0) {
            dist_tick += 1;
            if (dist_tick % @max(opts.distill_every, 1) == 0) {
                distStep(net, rng, buffer, if (opts.distill_lr > 0) opts.distill_lr else lr, &cache);
            }
        };
        _ = state.move(pick.dir, rng);
    }
    if (pending) |p| {
        if (!opts.distill_only and nstep > 1) {
            window[window_len] = .{ .after = p.after, .reward = p.reward };
            window_len += 1;
            // Game over truncates the returns: each leftover step trains on its own reward tail.
            var i: usize = 0;
            while (i < window_len) : (i += 1) {
                var target: f64 = 0;
                for (window[i..window_len]) |step| target += step.reward;
                trainStep(net, &cache, window[i].after, target, tailWeight(opts, state.board, lr), opts, &trace);
            }
            window_len = 0;
        } else if (!opts.distill_only) {
            const target = tdTerminalUpdate(net, &cache, p, state, lr, rng, opts, &trace);
            if (diag) |d| d.push(p.after, @abs(target - p.value), -p.value);
            if (pr) |b| b.push(.{ .after = p.after, .reward = p.reward, .next = p.after, .terminal = true, .err = @abs(target - p.value) });
        }
    }
    if (pr) |b| for (0..b.m) |_| {
        const e = &b.items[
            if (opts.midmix)
                b.sampleMidmix(rng)
            else if (opts.midgame)
                b.sampleMidgame(rng)
            else
                b.sample(rng)
        ];
        const target = e.reward + if (e.terminal) 0 else bootstrapValue(net, opts, e.next);
        _ = forward(net, e.after, &cache);
        e.err = @abs(target - cache.out);
        train(net, &cache, target, lr);
    };
    if (diag) |d| d.finish();
    return .{ .score = state.score, .moves = moves };
}

/// One self-play move of the per-move trainer. `greedy1` is the historical 1-ply argmax;
/// `deep2` plays the eval's 2-ply search; a `teacher` mode plays that mode's search (see
/// `pickTeacherValue`). None of them draws from the rng (the search enumerates spawns), so all policies
/// spawn the same tiles in the same order for the same seed and differ only in the move they pick.
fn selfplayPick(vfn: Value, state: GameState, death: bool, selfplay: SelfPlay, teacher: ?Mode, sym_leaf: bool) ?Pick {
    if (teacher) |mode| return pickTeacherValue(vfn, state, mode, sharedValueCache(), sym_leaf);
    return switch (selfplay) {
        .greedy1 => pickMoveValue(vfn, state, death),
        .deep2 => pickSearch2Value(vfn, state, sharedValueCache(), sym_leaf),
    };
}

/// Value of a post-spawn board under a teacher mode: `Search.value(state, ply, 1)` at the mode's
/// phase row, i.e. `ply` own moves with the eval's `V` at the leaf. For `.deep` (ply 2, full width)
/// that is the tree `search2Value` bootstraps (`t2`); for `.deep3` (ply 3, its `deep3_cutoff`) it is
/// the tree `Mode.deep` ranks its moves with, so the target is what the 2-ply play side already
/// believes the position is worth, one own move deeper than `t2` and cheap enough to train on.
fn teacherValue(vfn: Value, state: GameState, mode: Mode, sym_leaf: bool) f64 {
    // a fresh table per label: the previous one was filled with the weights as they stood a few steps
    // ago, and `getValue` cannot tell
    sharedValueCache().clear();
    const depth = phaseDepth(mode, state.board);
    var search: Search = .{
        .vfn = vfn,
        .cache = sharedValueCache(),
        .cutoff = depth.cutoff,
        .mass_cutoff = depth.mass_cutoff,
        .ply = depth.ply,
        .sym_leaf = sym_leaf,
    };
    return search.value(state, depth.ply, 1);
}

/// Bootstrap of one per-move TD target: the value of what follows the step's reward.
/// `td1` keeps the historical V of the afterstate the next move reached; `search2` bootstraps
/// `spawned`, the post-spawn board the step led into, with `search2_ply - 1` searched rewards and V of
/// the afterstate one move past the last of them (see `search2Value`). With a `deep2` policy `next.value`
/// is already a search value, so `td1` reads V of the afterstate directly then. A teacher
/// replaces the bootstrap entirely: its own search value of `spawned`, and `target` is ignored.
/// `next_sym` is the `rtgt` transform of the board being valued: `next.after` for `td1`, the
/// post-spawn `spawned` for `search2` and a teacher. When set, `td1` prices the rotated board directly
/// (a frozen `target_net` included) instead of reusing `next.value`, which is canonical.
pub fn tdBootstrap(net: *const Net, next: Pick, spawned: GameState, opts: Options, next_sym: ?usize) f64 {
    if (opts.teacher) |mode| return teacherValue(.{ .single = net }, symState(spawned, next_sym), mode, opts.sym_leaf);
    return switch (opts.target) {
        // A frozen target prices the next afterstate even when the live policy is `deep2`: `next.value`
        // would be the live net's search value, i.e. the moving target this variant removes.
        .td1 => if (next_sym) |k|
            bootstrapValue(net, opts, transformBoard(k, next.after))
        else if (opts.target_net != null)
            bootstrapValue(net, opts, next.after)
        else if (opts.selfplay == .deep2)
            valueOf(net, next.after)
        else
            next.value,
        // A frozen target prices the search leaves too (#489): with the live net the 2-ply target chases
        // itself, because every improvement raises the value the next update aims at, so `search2` on the
        // mix trainer diverged at 112..360 games. With `target_net` set the search is evaluated by the
        // frozen copy and the loop has the brake `tnet` gives the plain TD target.
        .search2 => search2Value(.{ .single = opts.target_net orelse net }, symState(spawned, next_sym), sharedValueCache(), opts.sym_leaf),
    };
}

/// Online n-step TD on the same 1-ply self-play policy as `trainGamePerMove`: each step enters
/// the window with V of its afterstate, and the step leaving the window is trained on its n rewards plus
/// that value. The last min(n, game length) steps are flushed at game over with the rewards alone.
fn trainGameNStep(net: *Net, rng: std.Random, lr: f64, n: usize, move_cap: u32, time_limit_ns: ?u64) GameResult {
    const start = gameStartTime(time_limit_ns);
    var window = NStepWindow.init(n);
    var state = GameState.gameStart(rng);
    var cache: Cache = .{};
    var moves: u32 = 0;
    while (true) {
        // A capped game is not terminal, so its window is not flushed as one either.
        if (move_cap > 0 and moves >= move_cap) return .{ .score = state.score, .moves = moves, .capped = true };
        if (gameTimeLimitReached(start, time_limit_ns)) return .{ .score = state.score, .moves = moves, .capped = true, .timed_out = true, .max_tile = core.maxTile(state.board) };
        const pick = pickMove(net, state, false) orelse break;
        moves += 1;
        if (window.push(.{ .after = pick.after, .reward = pick.reward }, pick.value)) |done|
            trainAfter(net, &cache, done.after, done.target, lr);
        _ = state.move(pick.dir, rng);
    }
    while (window.nextFinish()) |done| trainAfter(net, &cache, done.after, done.target, lr);
    return .{ .score = state.score, .moves = moves };
}

/// MS-TD self-play game over the staged value: the same 1-ply policy as `trainGamePerMove`,
/// one TD(0) step per move (gamma = 1), and each step trains only the net of the afterstate it reached.
pub fn trainGameStaged(staged: *Staged, rng: std.Random, lr: f64) GameResult {
    return trainGameStagedOpts(staged, rng, lr, .{});
}

pub fn trainGameStagedOpts(staged: *Staged, rng: std.Random, lr: f64, opts: Options) GameResult {
    const start = gameStartTime(opts.game_time_limit_ns);
    const value: Value = .{ .staged = staged };
    var state = GameState.gameStart(rng);
    var pending: ?Pick = null;
    var moves: u32 = 0;
    while (true) {
        // Same cap on the MS-TD path; the staged weights are also finite-safe.
        if (moves >= default_move_cap) return .{ .score = state.score, .moves = moves, .capped = true };
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) return .{ .score = state.score, .moves = moves, .capped = true, .timed_out = true, .max_tile = core.maxTile(state.board) };
        const pick = pickMoveValue(value, state, false) orelse break;
        moves += 1;
        if (pending) |p| _ = staged.train(p.after, pick.after, p.reward, lr);
        pending = pick;
        _ = state.move(pick.dir, rng);
    }
    if (pending) |p| _ = staged.train(p.after, null, p.reward, lr);
    return .{ .score = state.score, .moves = moves };
}

/// Optional harness cap for parallel training batches; production defaults to the historical 8.
pub var train_batch_size_limit: usize = 8;

/// Games per parallel training batch: min(cpu count, configured cap, max_threads), at least 1.
/// Terminal-head self-play. It has the same default 1-ply/TD(0) transitions and risk-start mixer as
/// `trainGamePerMove`, but only the 33 terminal output parameters may move.
pub fn trainGameTailHeadOpts(tail: *TailHead, rng: std.Random, lr: f64, diag: ?*Diag, opts: Options) OptionsError!GameResult {
    try validateOptions(opts);
    const start = gameStartTime(opts.game_time_limit_ns);
    const value: Value = .{ .tail_head = tail };
    var state = trainingStartState(rng, opts, null);
    var pending: ?Pick = null;
    var moves: u32 = 0;
    while (true) {
        if (opts.move_cap > 0 and moves >= opts.move_cap) {
            if (diag) |d| d.finish();
            return .{ .score = state.score, .moves = moves, .capped = true };
        }
        if (gameTimeLimitReached(start, opts.game_time_limit_ns)) {
            if (diag) |d| d.finish();
            return .{ .score = state.score, .moves = moves, .capped = true, .timed_out = true, .max_tile = core.maxTile(state.board) };
        }
        const pick = pickMoveValue(value, state, false) orelse break;
        moves += 1;
        if (pending) |p| {
            const err = tail.train(p.after, pick.after, p.reward, lr);
            if (diag) |d| d.push(p.after, @abs(err), pick.value - p.value);
        }
        pending = pick;
        _ = state.move(pick.dir, rng);
    }
    if (pending) |p| {
        const err = tail.train(p.after, null, p.reward, lr);
        if (diag) |d| d.push(p.after, @abs(err), -p.value);
    }
    if (diag) |d| d.finish();
    return .{ .score = state.score, .moves = moves };
}

/// Games per parallel training batch: min(cpu count, max_threads), at least 1.
pub fn trainBatchSize() usize {
    const cpus = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(cpus, @min(train_batch_size_limit, parallel.max_threads)));
}

/// Seed for training game `index`; depends only on the game index, not on thread count or batch layout.
pub fn trainingSeed(seed: u64, index: usize) u64 {
    return seed +% @as(u64, @intCast(index));
}

const BatchGameCtx = struct {
    net: *const Net,
    seed: u64,
    first_game: usize,
    lr: f64,
    want_diag: bool,
    opts: Options,
    /// One class per game in the batch when the quota is on (#415); unused otherwise.
    classes: [parallel.max_threads]StartBand = @splat(.opening),
};

const BatchGame = struct {
    net: Net,
    score: u32,
    moves: u32,
    capped: bool = false,
    timed_out: bool = false,
    max_tile: core.Tile = 0,
    diag: Diag = .{},
};

fn runBatchGame(ctx: BatchGameCtx, i: usize) BatchGame {
    const game = ctx.first_game + i;
    var result: BatchGame = .{ .net = ctx.net.*, .score = 0, .moves = 0 };
    var rng = std.Random.DefaultPrng.init(trainingSeed(ctx.seed, game));
    var game_opts = ctx.opts;
    if (game_opts.start_quota) game_opts.start_class = ctx.classes[i];
    const trained = trainGameOptsUnchecked(&result.net, rng.random(), ctx.lr, if (ctx.want_diag) &result.diag else null, game_opts);
    result.score = trained.score;
    result.moves = trained.moves;
    result.capped = trained.capped;
    result.timed_out = trained.timed_out;
    result.max_tile = trained.max_tile;
    return result;
}

/// One start class per game in `[first_game, first_game + games)` (#415). Counts are the running
/// difference of the cumulative share, so the remainder rotates across batches instead of piling up in
/// every one: at 30% with batches of 6 a batch carries 1 or 2 non-opening starts and the run as a whole
/// keeps exactly 30%. The risk band comes first, then the shallow pool, then openings; within a batch the
/// classes are spread by stride so no thread's games are the ones that always carry the pool starts.
fn quotaPlan(first_game: usize, games: usize, opts: Options) [parallel.max_threads]StartBand {
    var plan: [parallel.max_threads]StartBand = @splat(.opening);
    const risk_permille: usize = @as(usize, opts.restart_percent) * 10 + @as(usize, @intFromBool(opts.restart)) * 1000;
    const shallow_permille: usize = @as(usize, opts.shallow_percent) * 10;
    const risk_total = cumShare(first_game + games, risk_permille) - cumShare(first_game, risk_permille);
    const shallow_total = cumShare(first_game + games, shallow_permille) - cumShare(first_game, shallow_permille);
    // The batch size is fixed, so the rotation has to live in which slot carries the class: slot `i`
    // takes absolute position `i + first_game`, so successive batches put the pool starts on other
    // threads while every batch keeps its exact count.
    for (0..games) |i| {
        const p = (i + first_game) % games;
        plan[i] = if (p < risk_total) .risk else if (p < risk_total + shallow_total) .shallow else .opening;
    }
    return plan;
}

/// `round`-free cumulative share: the count in `[first, first + games)` when every game up to `n` has
/// `permille` of a class.
fn cumShare(n: usize, permille: usize) usize {
    return n * permille / 1000;
}

test "the start quota pins exact per-batch counts and rotates the remainder (#415)" {
    // 30% over batches of 8: the cumulative share is 2.4 per batch, so batches carry 2 or 3 pool starts
    // and three batches carry exactly 7 (floor of 24 * 30%), not 0..8 per batch.
    var opts: Options = .{ .shallow_percent = 30 };
    var total: usize = 0;
    for (0..3) |batch| {
        const plan = quotaPlan(batch * 8, 8, opts);
        var pool: usize = 0;
        for (plan[0..8]) |class| pool += @intFromBool(class != .opening);
        try std.testing.expect(pool == 2 or pool == 3);
        total += pool;
    }
    try std.testing.expectEqual(@as(usize, 7), total);
    // A risk share is folded into the same plan: 25% risk + 25% pool over a batch of 8 is 2 + 2.
    opts = .{ .restart_percent = 25, .shallow_percent = 25 };
    const plan = quotaPlan(0, 8, opts);
    var risk: usize = 0;
    var shallow: usize = 0;
    for (plan[0..8]) |class| {
        risk += @intFromBool(class == .risk);
        shallow += @intFromBool(class == .shallow);
    }
    try std.testing.expectEqual(@as(usize, 2), risk);
    try std.testing.expectEqual(@as(usize, 2), shallow);
    // Off is the shipped draw: no class is pinned, so `trainingStartState` reads the same rng.
    try std.testing.expect(!opts.start_quota);
    try std.testing.expect(opts.start_class == null);
}

/// What a batch reports back to the CLI: the score of the last game (the historical return of
/// `trainBatch`/`trainBatchOpts`) plus the moves the whole batch played. The moves are what the serial
/// loop adds to `total_moves`; without them the `par` path printed `0 moves`, which read as
/// "par trains nothing".
pub const BatchOutcome = struct {
    score: u32,
    moves: u64,
    /// Index (within this batch) and move count of the first game that hit `Options.move_cap`;
    /// null when every game ended normally. One pathological game stalls the whole batch, so the CLI
    /// must stop on this instead of waiting for the other games.
    capped_game: ?usize = null,
    capped_moves: u32 = 0,
    /// (#336) The first unfinished timed-out game and its diagnostic partial result. Its whole batch
    /// is rejected before the merge, so no gradient from that batch reaches the caller's net.
    timed_out_game: ?usize = null,
    timed_out_score: u32 = 0,
    timed_out_moves: u32 = 0,
    timed_out_max_tile: core.Tile = 0,
};

fn mergeDiag(dst: *Diag, src: *const Diag) void {
    for (0..3) |e| for (0..3) |k| {
        dst.stats[e][k].count += src.stats[e][k].count;
        dst.stats[e][k].abs_err += src.stats[e][k].abs_err;
        dst.stats[e][k].drop += src.stats[e][k].drop;
    };
    for (0..tile_buckets) |t| {
        dst.tiles[t].count += src.tiles[t].count;
        dst.tiles[t].abs_err += src.tiles[t].abs_err;
    }
}

/// Runs `games` (<= max_threads) self-play games in parallel from the same starting net, then sets
/// `net` to net_start + (1/games) * sum_i (net_after_i - net_start), summed in game order.
/// Each game i uses `trainingSeed(seed, first_game + i)`, so the result is the same for any thread count.
pub fn trainBatch(net: *Net, seed: u64, first_game: usize, games: usize, lr: f64, diag: ?*Diag) BatchOutcome {
    return trainBatchOpts(net, seed, first_game, games, lr, diag, .{}) catch unreachable;
}

fn validateBatchOptions(opts: Options) OptionsError!void {
    try validateOptions(opts);
    if (opts.popart != null) return error.PopArtRequiresPlainTd1;
}

/// `trainBatch` with options: every game trains with `trainGameOpts(.., opts)`, so any stateless
/// variant (`backward`, `replay`, `sym`, `symlam`, `nstep`) batches the same way `base` does.
/// Refuses a shaped run that the per-move path cannot implement. Refuses PopArt because
/// its EMA state is serial-only.
pub fn trainBatchOpts(net: *Net, seed: u64, first_game: usize, games: usize, lr: f64, diag: ?*Diag, opts: Options) OptionsError!BatchOutcome {
    try validateBatchOptions(opts);
    std.debug.assert(games >= 1 and games <= parallel.max_threads);
    // the priority buffer is cross-game state shared by pointer: batching it would be a data race
    std.debug.assert(opts.priority == null);
    std.debug.assert(opts.per_move_adam == null);
    std.debug.assert(opts.temporal_coherence == null);
    // The batch copies live on the heap: a `-Dline-head` Net carries a 512 KiB table and eight of
    // them on the main stack overflow macOS's 8 MiB stack.
    const units = std.heap.page_allocator.alloc(BatchGame, games) catch @panic("out of memory");
    defer std.heap.page_allocator.free(units);
    // the per-game nets train with plain SGD; Adam acts once on the merged gradient below
    var thread_opts = opts;
    thread_opts.adam = null;
    // a batch applies one step: the per-game nets accumulate the gradient, and the merge below
    // caps that single step. Capping inside the games would cap 8 sub-steps instead of one.
    thread_opts.step_clip = 0;
    parallel.map(BatchGame, units, BatchGameCtx{
        .net = net,
        .seed = seed,
        .first_game = first_game,
        .lr = lr,
        .want_diag = diag != null,
        .opts = thread_opts,
        .classes = if (thread_opts.start_quota) quotaPlan(first_game, games, thread_opts) else @splat(.opening),
    }, runBatchGame);

    var moves: u64 = 0;
    var capped_game: ?usize = null;
    var capped_moves: u32 = 0;
    var timed_out_game: ?usize = null;
    var timed_out_score: u32 = 0;
    var timed_out_moves: u32 = 0;
    var timed_out_max_tile: core.Tile = 0;
    for (units, 0..) |u, i| {
        moves += u.moves;
        if (u.timed_out and timed_out_game == null) {
            timed_out_game = i;
            timed_out_score = u.score;
            timed_out_moves = u.moves;
            timed_out_max_tile = u.max_tile;
        }
        if (u.capped and !u.timed_out and capped_game == null) {
            capped_game = i;
            capped_moves = u.moves;
        }
    }
    const outcome: BatchOutcome = .{
        .score = units[games - 1].score,
        .moves = moves,
        .capped_game = capped_game,
        .capped_moves = capped_moves,
        .timed_out_game = timed_out_game,
        .timed_out_score = timed_out_score,
        .timed_out_moves = timed_out_moves,
        .timed_out_max_tile = timed_out_max_tile,
    };
    if (timed_out_game != null) return outcome;

    const out_w = std.mem.bytesAsSlice(f64, std.mem.asBytes(net));
    if (opts.adam == null and opts.grad_clip <= 0 and opts.step_clip <= 0) {
        const first = std.mem.bytesAsSlice(f64, std.mem.asBytes(&units[0].net));
        const n: f64 = @floatFromInt(games);
        const scale = opts.batch_scale / n;
        for (out_w, 0..) |*o, k| {
            const start = o.*;
            var delta = first[k] - start;
            for (units[1..games]) |*u| {
                const after = std.mem.bytesAsSlice(f64, std.mem.asBytes(&u.net));
                delta += after[k] - start;
            }
            o.* = start + delta * scale;
        }
        if (diag) |d| for (units) |u| mergeDiag(d, &u.diag);
        return outcome;
    }
    const start = net.*;
    const start_w = std.mem.bytesAsSlice(f64, std.mem.asBytes(&start));
    const first = std.mem.bytesAsSlice(f64, std.mem.asBytes(&units[0].net));
    for (out_w, first, start_w) |*o, v, s| o.* = v - s;
    for (units[1..games]) |*u| {
        const after = std.mem.bytesAsSlice(f64, std.mem.asBytes(&u.net));
        for (out_w, after, start_w) |*o, v, s| o.* += v - s;
    }
    const n: f64 = @floatFromInt(games);
    const scale = opts.batch_scale / n;
    for (out_w, start_w) |*o, s| o.* = s + o.* * scale;
    if (opts.adam) |state| {
        // The merge above is `-lr * (summed batch gradient)`, so dividing by `lr` gives Adam the gradient;
        // `start` is the net the games played with, and the optimizer step is applied to it.
        var grad: Net = undefined;
        const inv = -1 / lr;
        for (flat(&grad), flatConst(net), start_w) |*g, merged, s| g.* = (merged - s) * inv;
        net.* = start;
        applyAdam(net, &grad, state, opts.adam_lr);
    } else if (opts.grad_clip > 0 or opts.step_clip > 0) {
        clipMergedDelta(out_w, start_w, opts);
    }
    if (diag) |d| for (units) |u| mergeDiag(d, &u.diag);
    return outcome;
}

/// Bound the single step `trainBatchOpts` applies: `grad_clip` scales the whole delta down to
/// that L2 norm (source and target of the step, so the comparison is on `dw` alone), then `step_clip`
/// caps every element. Both 0 (the default) leaves the merged delta untouched, bit for bit.
fn clipMergedDelta(merged: []f64, start: []const f64, opts: Options) void {
    if (opts.grad_clip > 0) {
        var norm2: f64 = 0;
        for (merged, start) |m, s| norm2 += (m - s) * (m - s);
        const norm = @sqrt(norm2);
        const scale: f64 = if (norm > opts.grad_clip) opts.grad_clip / norm else 1;
        for (merged, start) |*m, s| m.* = s + (m.* - s) * scale;
    }
    if (opts.step_clip > 0) {
        for (merged, start) |*m, s| m.* = s + std.math.clamp(m.* - s, -opts.step_clip, opts.step_clip);
    }
}

/// Weight file: 8-byte magic, u32 version, u32 endianness marker (all little-endian), then the f64 weights as little-endian.
pub const file_magic = "2048-NN\x00";
pub const file_version: u32 = 1;
const endian_marker: u32 = 0x01020304;
const header_len = 16;

/// The caller's own error names for the three header words, so `error.BadWeightMagic` and
/// `error.BadQuantMagic` stay distinct while the check itself is written once.
const HeaderErrors = struct { magic: anyerror, version: anyerror, endian: anyerror };

/// `bytes` starts with the 8-byte `magic` or else `err` — all `Dump` and `Teachers` need.
fn checkMagic(bytes: []const u8, magic: []const u8, err: anyerror) !void {
    if (!std.mem.eql(u8, bytes[0..8], magic)) return err;
}

/// The header every weight file shares (little endian): 8-byte magic, u32 version, u32 endianness
/// marker. `errs` names the three failures so each format keeps its own error values.
fn checkVersionedHeader(bytes: []const u8, magic: []const u8, version: u32, errs: HeaderErrors) !void {
    try checkMagic(bytes, magic, errs.magic);
    if (std.mem.readInt(u32, bytes[8..12], .little) != version) return errs.version;
    if (std.mem.readInt(u32, bytes[12..16], .little) != endian_marker) return errs.endian;
}

pub const file_len = header_len + @sizeOf(Net);

/// Staged weight file: the same header with its own 8-byte magic and `stage_count` weight blocks.
pub const staged_file_magic = "2048-MS\x00";
pub const staged_file_len = header_len + @sizeOf(Net) * stage_count;

/// One frozen base net plus one terminal-specific output head (`w3/b3` only).
pub const tail_head_file_magic = "2048-TH\x00";
pub const tail_head_file_len = header_len + @sizeOf(Net) + @sizeOf([h2_size]f64) + @sizeOf(f64);

fn writeWeights(w: *blob.Writer, net: *const Net) void {
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(net))) |weight| w.writeF64(weight);
}

fn readWeights(r: *blob.Reader) !Net {
    var net: Net = undefined;
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(&net))) |*weight| weight.* = try r.readF64();
    return net;
}

pub fn encode(net: *const Net) [file_len]u8 {
    var out: [file_len]u8 = undefined;
    @memcpy(out[0..8], file_magic);
    std.mem.writeInt(u32, out[8..12], file_version, .little);
    std.mem.writeInt(u32, out[12..16], endian_marker, .little);
    var w = blob.Writer.init(out[header_len..]);
    writeWeights(&w, net);
    return out;
}

/// `fnv1a` over the weight file `encode` produces, so a pool can record which net played it and a
/// caller can pin the hash it expects (`GAME2048_REQUIRE_POOL_HASH`).
pub fn weightsHash(net: *const Net) u64 {
    const bytes = encode(net);
    return fnv1a64(&bytes);
}

fn fnv1a64(bytes: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (bytes) |byte| {
        hash ^= byte;
        hash *%= 0x100000001b3;
    }
    return hash;
}

/// Diagnostic: how many times `parse` ran on this thread (87 tests assert weights are
/// parsed once per thread, not once per move).
pub threadlocal var parse_count: usize = 0;

pub fn parse(bytes: []const u8) !Net {
    var net: Net = undefined;
    try parseInto(bytes, &net);
    return net;
}

/// `parse` writing into the caller's slot: a `-Dline-head` Net is ~800 KiB, so returning one by value
/// puts several copies on the 8 MiB main stack and crashes inside the loader.
pub fn parseInto(bytes: []const u8, net: *Net) !void {
    parse_count += 1;
    // A `-Dline-head` build also reads the plain MLP file (the shipped warm start) and leaves the
    // table zero, so every candidate starts from exactly the control's value function.
    const plain_len = header_len + @sizeOf(Net) - @sizeOf(LineWeights) - @sizeOf(RelWeights) - @sizeOf(CornerWeights) - @sizeOf(BlockWeights);
    if (comptime (line_head or rel_input or corner_head or block_head)) {
        if (bytes.len == plain_len) {
            try checkVersionedHeader(bytes, file_magic, file_version, .{
                .magic = error.BadWeightMagic,
                .version = error.UnsupportedWeightVersion,
                .endian = error.WrongWeightEndianness,
            });
            @memset(std.mem.asBytes(net), 0);
            var r = blob.Reader.init(bytes[header_len..]);
            const weights = std.mem.bytesAsSlice(f64, std.mem.asBytes(net));
            const plain_weights = (plain_len - header_len) / @sizeOf(f64);
            for (weights[0..plain_weights]) |*weight| weight.* = try r.readF64();
            return;
        }
    }
    if (bytes.len != file_len) return error.WrongWeightFileSize;
    try checkVersionedHeader(bytes, file_magic, file_version, .{
        .magic = error.BadWeightMagic,
        .version = error.UnsupportedWeightVersion,
        .endian = error.WrongWeightEndianness,
    });
    var r = blob.Reader.init(bytes[header_len..]);
    for (std.mem.bytesAsSlice(f64, std.mem.asBytes(net))) |*weight| weight.* = try r.readF64();
}

pub fn save(net: *const Net, io: std.Io, path: []const u8) !void {
    const bytes = encode(net);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &bytes });
}

pub fn load(net: *Net, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(file_len + 1));
    defer gpa.free(bytes);
    try parseInto(bytes, net);
}

/// Source width the widen expansion reads by default: the shipped file's 128/32.
pub const widen_h1_default: u32 = 128;
pub const widen_h2_default: u32 = 32;

/// Number of f64 weights in a narrow file of this width, in `Net` field order.
pub fn narrowLen(h1: u32, h2: u32) usize {
    return @as(usize, input_count) * h1 + h1 + @as(usize, h2) * h1 + h2 + h2 + 1 + @as(usize, feature_count) * h1;
}

/// net2wider (#498): expand a narrow file into this build's width, so a wider net can start where the
/// shipped one left off instead of from random weights (from-scratch capacity lost by 16x, #452).
///
/// Every extra unit is a copy of an existing one with its outgoing weight halved, and the source's
/// outgoing weight is halved with it. The function is unchanged because ReLU is positively homogeneous:
/// `0.5 * (w . h) + 0.5 * (w . h) == w . h`, so the widened net reproduces the narrow one exactly and
/// the fine-tuning starts on the same value surface with more room to move.
pub fn widen(src: []const f64, h1: u32, h2: u32) !Net {
    if (h1 > h1_size or h2 > h2_size) return error.WidenTooWide;
    // Each extra unit duplicates one of the source's, so the source must have at least that many.
    if (h1_size - h1 > h1 or h2_size - h2 > h2) return error.WidenTooWide;
    if (src.len != narrowLen(h1, h2)) return error.WrongWeightFileSize;
    const extra1 = h1_size - h1;
    const extra2 = h2_size - h2;
    var net: Net = std.mem.zeroes(Net);
    var at: usize = 0;
    for (0..input_count) |a| {
        for (0..h1) |j| net.w1[a][j] = src[at + j];
        for (0..extra1) |k| net.w1[a][h1 + k] = net.w1[a][k];
        at += h1;
    }
    for (0..h1) |j| net.b1[j] = src[at + j];
    for (0..extra1) |k| net.b1[h1 + k] = net.b1[k];
    at += h1;
    for (0..h2) |b| {
        for (0..h1) |j| net.w2[b][j] = src[at + j];
        for (0..extra1) |k| {
            net.w2[b][k] *= 0.5;
            net.w2[b][h1 + k] = net.w2[b][k];
        }
        at += h1;
    }
    // Layer-2 units copy their incoming row, so a wide net has the pairs its outgoing split expects.
    for (0..extra2) |k| net.w2[h2 + k] = net.w2[k];
    for (0..h2) |b| net.b2[b] = src[at + b];
    for (0..extra2) |k| net.b2[h2 + k] = net.b2[k];
    at += h2;
    for (0..h2) |b| net.w3[b] = src[at + b];
    at += h2;
    net.b3 = src[at];
    at += 1;
    for (0..feature_count) |f| {
        for (0..h1) |j| net.wf[f][j] = src[at + j];
        for (0..extra1) |k| {
            net.wf[f][k] *= 0.5;
            net.wf[f][h1 + k] = net.wf[f][k];
        }
        at += h1;
    }
    for (0..extra2) |k| {
        net.w3[k] *= 0.5;
        net.w3[h2 + k] = net.w3[k];
    }
    return net;
}

/// `widen` straight from a narrow weight file (same header, narrower payload).
pub fn loadWidened(io: std.Io, gpa: std.mem.Allocator, path: []const u8, h1: u32, h2: u32) !Net {
    const len = narrowLen(h1, h2);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(header_len + len * 8 + 1));
    defer gpa.free(bytes);
    if (bytes.len != header_len + len * 8) return error.WrongWeightFileSize;
    try checkVersionedHeader(bytes, file_magic, file_version, .{
        .magic = error.BadWeightMagic,
        .version = error.UnsupportedWeightVersion,
        .endian = error.WrongEndianness,
    });
    const vals = try gpa.alloc(f64, len);
    defer gpa.free(vals);
    for (vals, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u64, bytes[header_len + i * 8 ..][0..8], .little));
    return widen(vals, h1, h2);
}

pub fn flat(net: *Net) []f64 {
    return std.mem.bytesAsSlice(f64, std.mem.asBytes(net)[0..@sizeOf(Net)]);
}

pub fn flatConst(net: *const Net) []const f64 {
    return std.mem.bytesAsSlice(f64, std.mem.asBytes(net)[0..@sizeOf(Net)]);
}

/// TD with function approximation can diverge: on the 128/32 net the weights reached 1e86 (and 6,334 NaN)
/// somewhere between 100,000 and 300,000 games on training seed 2. A half-day `par` run that ends in
/// a NaN net wastes the whole run and, worse, overwrites the last good checkpoint, so training checks this
/// every few games and stops instead of saving (`main` reports `diverged at N games`).
pub fn weightsFinite(net: *const Net) bool {
    for (flatConst(net)) |w| {
        if (!std.math.isFinite(w) or @abs(w) > 1e6) return false;
    }
    return true;
}

// ---- quantized weights ----
//
// A second file format next to the f32 one, for shipping: the same 18,561 weights as int16 with one
// step per block (`w ≈ q * step`), 148,504 B -> 37,170 B. The f32 format is untouched and stays the
// default evaluation path; nothing here is reachable from `parse`/`forward`.

/// Weight blocks that share one step, in `Net` field order. `b3` gets its own block because it is an
/// order of magnitude larger than `w3` and would otherwise cost `w3` 13x its resolution.
pub const quant_block_count = 6 + @as(usize, @intFromBool(feature_count > 0)) + @as(usize, @intFromBool(corner_head));
/// Activations that cross a layer boundary, each with its own step: hidden layer 1 and 2.
pub const quant_activation_count = 2;

pub const quant_magic = "2048-NQ1";
pub const quant_version: u32 = 1;
/// magic + version + endian marker + one f32 per block and per activation step.
pub const quant_header_len = 16 + (quant_block_count + quant_activation_count) * @sizeOf(f32);
/// `Net` holds 18,561 f64 weights (256x64 + 64 + 32x64 + 32 + 32 + 1).
pub const weight_count = @sizeOf(Net) / @sizeOf(f64);
pub const quant_file_len = quant_header_len + weight_count * @sizeOf(i16);

const Block = struct { offset: usize, len: usize };

/// A block of `Net` as element offsets into its flat weight array. `QPayload` mirrors the fields in the
/// same order, so the same offsets index the i16 payload.
fn blockOf(comptime field: []const u8) Block {
    return .{
        .offset = @offsetOf(Net, field) / @sizeOf(f64),
        .len = @sizeOf(@FieldType(Net, field)) / @sizeOf(f64),
    };
}

pub const quant_blocks = blk: {
    var blocks: [quant_block_count]Block = undefined;
    var n: usize = 0;
    for ([_][]const u8{ "w1", "b1", "w2", "b2", "w3", "b3" }) |field| {
        blocks[n] = blockOf(field);
        n += 1;
    }
    if (feature_count > 0) {
        blocks[n] = blockOf("wf");
        n += 1;
    }
    if (corner_head) {
        blocks[n] = blockOf("corner");
        n += 1;
    }
    break :blk blocks;
};

/// The corner table as i16, matching `Net.corner` (zero length when the build has no corner head).
const CornerPayload = if (corner_head) [corner_len]i16 else [0]i16;

/// The i16 mirror of `Net`, field for field. `extern` keeps the layout raw, so the payload in the file
/// is these bytes little-endian (2 B per weight instead of 8).
pub const QPayload = extern struct {
    w1: [input_count][h1_size]i16,
    b1: [h1_size]i16,
    w2: [h2_size][h1_size]i16,
    b2: [h2_size]i16,
    w3: [h2_size]i16,
    b3: i16,
    /// zero-length unless the build sets `-Dfeat`, so the shipped layout is unchanged.
    wf: [feature_count][h1_size]i16,
    /// The corner-2x2 pattern table; zero length unless the build has the corner head.
    corner: CornerPayload,
};

/// int16 weights plus the steps that turn them back into values: `w ≈ q * steps[block]`,
/// `activation ≈ q * a_steps[layer]`.
pub const Quantized = struct {
    q: QPayload = std.mem.zeroes(QPayload),
    steps: [quant_block_count]f64 = @splat(0),
    a_steps: [quant_activation_count]f64 = @splat(0),
};

/// Step for one block: `max|w| / 32767`, so the block's largest weight lands on the i16 limit. 0 for an
/// all-zero block, which then reads back as zeros.
fn blockStep(values: []const f64) f64 {
    var max: f64 = 0;
    for (values) |w| max = @max(max, @abs(w));
    return max / 32767;
}

/// `q = round(w / step)`, clamped to +-32767 (the step already puts `max|w|` on the limit, so the clamp
/// only catches the `max|w|/32767 * 32767 < max|w|` edge of the float division).
fn quantizeBlock(values: []const f64, step: f64, out: []i16) void {
    if (step == 0) return @memset(out, 0);
    for (values, 0..) |w, i| out[i] = @intFromFloat(@round(std.math.clamp(w / step, -32767, 32767)));
}

/// Worst-case activation of hidden layer 1 over every board: a board lights up 16 rows, so per hidden
/// unit the bound is `b1[i]` plus the 16 largest rows of column `i`. (Slightly loose: the 16 largest
/// rows may name the same cell twice, which no board does.) Deterministic and computed from the
/// weights alone, unlike a bound sampled from boards.
fn activationBound1(net: *const Net) f64 {
    var bound: f64 = 0;
    for (0..h1_size) |i| {
        var positive: [input_count]f64 = undefined;
        var n: usize = 0;
        for (0..input_count) |row| {
            const w = net.w1[row][i];
            if (w > 0) {
                positive[n] = w;
                n += 1;
            }
        }
        var sum = @max(net.b1[i], 0);
        for (0..@min(core.BoardCellCount, n)) |_| {
            var best: usize = 0;
            for (0..n) |k| if (positive[k] > positive[best]) {
                best = k;
            };
            sum += positive[best];
            positive[best] = -1; // removed: every remaining entry came in positive
        }
        bound = @max(bound, sum);
    }
    return bound;
}

/// Worst-case activation of hidden layer 2: `b2[j]` plus every positive `w2[j][i]` at the layer-1 bound.
/// Loose by construction (all 64 hidden units cannot peak at once), but ~1e-2 absolute on the value —
/// see `docs/solver-history.md`.
fn activationBound2(net: *const Net, a1_bound: f64) f64 {
    var bound: f64 = 0;
    for (0..h2_size) |j| {
        var sum = net.b2[j];
        for (0..h1_size) |i| sum += @max(net.w2[j][i], 0) * a1_bound;
        bound = @max(bound, sum);
    }
    return bound;
}

/// `Net` -> `Quantized`: every block gets `step = max|w| / 32767` and `q = round(w / step)`; the
/// hidden activations get the worst-case bound of the layer that produces them as their step, so they
/// fit i16 without clamping a reachable value.
pub fn quantize(net: *const Net) Quantized {
    var q = Quantized{};
    const values = flatConst(net);
    const qvalues = std.mem.bytesAsSlice(i16, std.mem.asBytes(&q.q));
    for (quant_blocks, 0..) |block, b| {
        const block_values = values[block.offset..][0..block.len];
        q.steps[b] = blockStep(block_values);
        quantizeBlock(block_values, q.steps[b], qvalues[block.offset..][0..block.len]);
    }
    const a1_bound = activationBound1(net);
    q.a_steps[0] = a1_bound / 32767;
    q.a_steps[1] = activationBound2(net, a1_bound) / 32767;
    return q;
}

/// Write the quantized weights back into an f32 net, so the rounding can be A/B'd with the same
/// evaluation code (`w = q * step` loses at most half a step per block).
pub fn dequantize(q: *const Quantized, net: *Net) void {
    const qvalues = std.mem.bytesAsSlice(i16, std.mem.asBytes(&q.q));
    const values = flat(net);
    for (quant_blocks, 0..) |block, b| {
        for (block.offset..block.offset + block.len) |i| {
            values[i] = @as(f64, @floatFromInt(qvalues[i])) * q.steps[b];
        }
    }
}

/// File layout (all little endian): 8-byte magic `2048-NQ1`, u32 version, u32 endianness
/// marker, one f32 step per block (`w1 b1 w2 b2 w3 b3`), one f32 step per activation (`a1 a2`), then
/// the 18,561 i16 weights in `Net` field order.
pub fn encodeQuantized(q: *const Quantized) [quant_file_len]u8 {
    var out: [quant_file_len]u8 = undefined;
    var w = blob.Writer.init(&out);
    blob.writeHeader(&w, quant_magic, quant_version);
    for (q.steps) |step| w.writeF32(@floatCast(step));
    for (q.a_steps) |step| w.writeF32(@floatCast(step));
    for (std.mem.bytesAsSlice(i16, std.mem.asBytes(&q.q))) |value| w.writeI16(value);
    return out;
}

pub fn parseQuantized(bytes: []const u8) !Quantized {
    if (bytes.len != quant_file_len) return error.WrongQuantFileSize;
    var r = blob.Reader.init(bytes);
    try blob.readHeader(&r, quant_magic, quant_version, .{
        .magic = error.BadQuantMagic,
        .version = error.UnsupportedQuantVersion,
        .endian = error.WrongQuantEndianness,
    });
    var q = Quantized{};
    for (&q.steps) |*step| step.* = @floatCast(try r.readF32());
    for (&q.a_steps) |*step| step.* = @floatCast(try r.readF32());
    for (std.mem.bytesAsSlice(i16, std.mem.asBytes(&q.q))) |*value| value.* = try r.readI16();
    return q;
}

pub fn saveQuantized(q: *const Quantized, io: std.Io, path: []const u8) !void {
    const bytes = encodeQuantized(q);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &bytes });
}

pub fn loadQuantized(q: *Quantized, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(quant_file_len + 1));
    defer gpa.free(bytes);
    q.* = try parseQuantized(bytes);
}

/// ReLU followed by re-quantization to i16: `round(max(z, 0) / step)`, clamped to the i16 range.
fn quantizeActivation(z: f64, step: f64) i16 {
    if (!(z > 0) or step == 0) return 0; // `!(z > 0)` also catches NaN; a zero step is an all-zero net
    return @intFromFloat(@min(@round(z / step), 32767));
}

/// Afterstate value from the quantized net. Same arithmetic as `forward`, with int16 weights:
/// each hidden layer multiplies i16 x i16 into i32 and sums in i64 — the steps are ~1e-4, so the
/// accumulated integers reach 1e9 and an i32 sum would overflow — then the layer's step is applied
/// once, at the activation, and the activation is re-quantized with its own step for the next layer.
pub fn forwardQuantized(q: *const Quantized, board: Board) f64 {
    const s = q.steps;
    var h1: [h1_size]i16 = undefined;
    for (0..h1_size) |i| {
        var acc: i32 = 0;
        for (0..core.BoardCellCount) |cell| {
            const row = cell * levels + levelOf(board[cell / core.BoardSize][cell % core.BoardSize]);
            acc += q.q.w1[row][i];
        }
        const z = @as(f64, @floatFromInt(acc)) * s[0] + @as(f64, @floatFromInt(q.q.b1[i])) * s[1];
        h1[i] = quantizeActivation(z, q.a_steps[0]);
    }
    var h2: [h2_size]i16 = undefined;
    for (0..h2_size) |j| {
        var acc: i64 = 0;
        for (0..h1_size) |i| acc += @as(i32, q.q.w2[j][i]) * @as(i32, h1[i]);
        const z = @as(f64, @floatFromInt(acc)) * (q.a_steps[0] * s[2]) +
            @as(f64, @floatFromInt(q.q.b2[j])) * s[3];
        h2[j] = quantizeActivation(z, q.a_steps[1]);
    }
    var acc: i64 = 0;
    for (0..h2_size) |j| acc += @as(i32, q.q.w3[j]) * @as(i32, h2[j]);
    var out = @as(f64, @floatFromInt(acc)) * (q.a_steps[1] * s[4]) +
        @as(f64, @floatFromInt(q.q.b3)) * s[5];
    if (comptime corner_head) {
        var cacc: i64 = 0;
        for (cornerCodes(board)) |code| cacc += q.q.corner[code];
        out += @as(f64, @floatFromInt(cacc)) * s[quant_block_count - 1];
    }
    return out;
}

/// f32 copy of the same weights (#348). The point is traffic: one leaf reads ~24 KiB instead of
/// ~48 KiB, and wasm gets an f32x4 first-layer accumulate. Training stays f64 (`Net`); this is a
/// shipping artefact, written by `zig build nn-f32`.
pub const Net32 = extern struct {
    w1: [input_count][h1_size]f32,
    b1: [h1_size]f32,
    w2: [h2_size][h1_size]f32,
    b2: [h2_size]f32,
    w3: [h2_size]f32,
    b3: f32,
    wf: [feature_count][h1_size]f32,
    wrel: RelWeights32,
    line: LineWeights32,
    corner: CornerWeights32,
    block: BlockWeights32,
};

/// f32 evaluation twin of `TailHead`; the base and terminal head are narrowed once when loaded.
pub const TailHead32 = extern struct {
    base: Net32,
    terminal_w3: [h2_size]f32,
    terminal_b3: f32,

    pub fn initFrom(self: *TailHead32, tail: *const TailHead) void {
        self.base = toF32(&tail.base);
        for (0..h2_size) |j| self.terminal_w3[j] = @floatCast(tail.terminal_w3[j]);
        self.terminal_b3 = @floatCast(tail.terminal_b3);
    }

    pub fn forward(self: *const TailHead32, board: Board) f64 {
        if (!usesTerminalHead(board)) return forwardF32(&self.base, board);
        return forwardF32Head(&self.base, board, &self.terminal_w3, self.terminal_b3);
    }

    pub fn forwardLeaf(self: *const TailHead32, board: Board, cache: *Cache) f64 {
        if (!usesTerminalHead(board)) return forwardLeafF32(&self.base, board, cache);
        return forwardLeafF32Head(&self.base, board, cache, &self.terminal_w3, self.terminal_b3);
    }
};

/// Narrow the trained f64 weights once, at conversion time.
pub fn toF32(net: *const Net) Net32 {
    var out: Net32 = std.mem.zeroes(Net32);
    for (0..input_count) |r| for (0..h1_size) |i| {
        out.w1[r][i] = @floatCast(net.w1[r][i]);
    };
    for (0..h1_size) |i| out.b1[i] = @floatCast(net.b1[i]);
    for (0..h2_size) |j| {
        for (0..h1_size) |i| out.w2[j][i] = @floatCast(net.w2[j][i]);
        out.b2[j] = @floatCast(net.b2[j]);
        out.w3[j] = @floatCast(net.w3[j]);
    }
    out.b3 = @floatCast(net.b3);
    for (0..feature_count) |k| for (0..h1_size) |i| {
        out.wf[k][i] = @floatCast(net.wf[k][i]);
    };
    if (comptime rel_input) {
        for (0..input_count) |r| for (0..h1_size) |i| {
            out.wrel[r][i] = @floatCast(net.wrel[r][i]);
        };
    }
    if (comptime line_head) {
        for (0..line_len) |k| out.line[k] = @floatCast(net.line[k]);
    }
    if (comptime corner_head) {
        for (0..corner_len) |k| out.corner[k] = @floatCast(net.corner[k]);
    }
    if (comptime block_head) {
        for (0..block_len) |k| out.block[k] = @floatCast(net.block[k]);
    }
    return out;
}

/// Each lane adds its own row slice, so the four f32 lanes stay independent (no reassociation
/// across lanes, and the tail is scalar).
fn accumulateRowsSimdF32(dst: []f32, src: []const f32) void {
    const V = @Vector(4, f32);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const a: V = dst[i..][0..4].*;
        const b: V = src[i..][0..4].*;
        dst[i..][0..4].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

/// f32x4 dot product: the vector lanes keep their own partial sums, the tail is scalar.
fn dotSimdF32(a: []const f32, b: []const f32) f32 {
    const V = @Vector(4, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 4 <= a.len) : (i += 4) {
        const x: V = a[i..][0..4].*;
        const y: V = b[i..][0..4].*;
        acc += x * y;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Afterstate value from the f32 net: the same arithmetic as `forward`, in f32. `-Dnn-simd` picks
/// the f32x4 accumulate for the first layer and the f32x4 dot for the second.
pub fn forwardF32(net: *const Net32, board: Board) f64 {
    return forwardF32Head(net, board, &net.w3, net.b3);
}

fn forwardF32Head(net: *const Net32, board: Board, w3: []const f32, b3: f32) f64 {
    return forwardF32HeadImpl(net, board, width.simd, w3, b3);
}

fn forwardF32Impl(net: *const Net32, board: Board, comptime simd: bool) f64 {
    return forwardF32HeadImpl(net, board, simd, &net.w3, net.b3);
}

fn forwardF32HeadImpl(net: *const Net32, board: Board, comptime simd: bool, w3: []const f32, b3: f32) f64 {
    var z1: [h1_size]f32 = net.b1;
    for (0..core.BoardCellCount) |cell| {
        const row = cell * levels + levelOf(board[cell / core.BoardSize][cell % core.BoardSize]);
        if (comptime simd) {
            accumulateRowsSimdF32(&z1, &net.w1[row]);
        } else {
            for (0..h1_size) |i| z1[i] += net.w1[row][i];
        }
    }
    if (comptime rel_input) {
        const rows = relRowsOf(board);
        for (rows) |row| {
            if (comptime simd) {
                accumulateRowsSimdF32(&z1, &net.wrel[row]);
            } else {
                for (0..h1_size) |i| z1[i] += net.wrel[row][i];
            }
        }
    }
    if (comptime feature_count > 0) {
        const feat = features(board);
        for (feat, 0..) |f, k| {
            if (f == 0) continue;
            const fk: f32 = @floatCast(f);
            for (0..h1_size) |i| z1[i] += net.wf[k][i] * fk;
        }
    }
    var a1: [h1_size]f32 = undefined;
    for (0..h1_size) |i| a1[i] = act32(z1[i]);

    var out: f32 = b3;
    for (0..h2_size) |j| {
        var z: f32 = net.b2[j];
        if (comptime simd) {
            z += dotSimdF32(&net.w2[j], &a1);
        } else {
            for (0..h1_size) |i| z += net.w2[j][i] * a1[i];
        }
        out += w3[j] * act32(z);
    }
    if (comptime line_head) out += lineSumF32(net, board);
    if (comptime corner_head) out += cornerSumF32(net, board);
    if (comptime block_head) out += blockSumF32(net, board);
    return out;
}

/// The f32 twin of `dotLeaf`: four independent f32x4 accumulators, merged at the end. One
/// accumulator serializes 128 FMAs into one chain, which costs far more than the arithmetic.
fn dotLeafF32(a: []const f32, b: []const f32) f32 {
    const V = @Vector(4, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var acc2: V = @splat(0);
    var acc3: V = @splat(0);
    var acc4: V = @splat(0);
    var acc5: V = @splat(0);
    var acc6: V = @splat(0);
    var acc7: V = @splat(0);
    // `h1_size` is a comptime 128, so the row is one fully unrolled pass of 32 lanes: no loop
    // bound to test, no induction variable, and eight independent accumulator chains.
    comptime std.debug.assert(h1_size % 32 == 0);
    inline for (0..h1_size / 32) |chunk| {
        const base = chunk * 32;
        acc0 += @as(V, a[base..][0..4].*) * @as(V, b[base..][0..4].*);
        acc1 += @as(V, a[base + 4 ..][0..4].*) * @as(V, b[base + 4 ..][0..4].*);
        acc2 += @as(V, a[base + 8 ..][0..4].*) * @as(V, b[base + 8 ..][0..4].*);
        acc3 += @as(V, a[base + 12 ..][0..4].*) * @as(V, b[base + 12 ..][0..4].*);
        acc4 += @as(V, a[base + 16 ..][0..4].*) * @as(V, b[base + 16 ..][0..4].*);
        acc5 += @as(V, a[base + 20 ..][0..4].*) * @as(V, b[base + 20 ..][0..4].*);
        acc6 += @as(V, a[base + 24 ..][0..4].*) * @as(V, b[base + 24 ..][0..4].*);
        acc7 += @as(V, a[base + 28 ..][0..4].*) * @as(V, b[base + 28 ..][0..4].*);
    }
    var i: usize = h1_size;
    var acc = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
    while (i + 4 <= a.len) : (i += 4) {
        acc += @as(V, a[i..][0..4].*) * @as(V, b[i..][0..4].*);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// The f32 leaf's second layer: four outputs at a time, so one loaded `a1` chunk feeds four dot
/// products instead of one. Two accumulators per output keep every chain short; the measured
/// win comes from halving the loads, the multiply count is unchanged.
fn layer2LeafF32(net: *const Net32, a1: []const f32) f32 {
    return layer2LeafF32Head(net, a1, &net.w3, net.b3);
}

fn layer2LeafF32Head(net: *const Net32, a1: []const f32, w3: []const f32, b3: f32) f32 {
    @setFloatMode(.optimized);
    const V = @Vector(4, f32);
    comptime std.debug.assert(h1_size % 8 == 0 and h2_size % 8 == 0);
    var out: f32 = b3;
    // WebAssembly has no FMA instruction: `@mulAdd` lowers to a software emulation there, so the
    // wasm target uses the plain multiply-add (the f32 leaf otherwise runs ~4.6x slower than f64).
    const leaf_fma = comptime @import("builtin").target.cpu.arch != .wasm32;
    inline for (0..h2_size / 8) |group| {
        const j = group * 8;
        var acc_a: [8]V = @splat(@splat(0));
        var acc_b: [8]V = @splat(@splat(0));
        var i: usize = 0;
        while (i + 8 <= h1_size) : (i += 8) {
            const a_first = @as(V, a1[i..][0..4].*);
            const a_second = @as(V, a1[i + 4 ..][0..4].*);
            inline for (0..8) |k| {
                if (comptime leaf_fma) {
                    acc_a[k] = @mulAdd(V, a_first, @as(V, net.w2[j + k][i..][0..4].*), acc_a[k]);
                    acc_b[k] = @mulAdd(V, a_second, @as(V, net.w2[j + k][i + 4 ..][0..4].*), acc_b[k]);
                } else {
                    acc_a[k] += a_first * @as(V, net.w2[j + k][i..][0..4].*);
                    acc_b[k] += a_second * @as(V, net.w2[j + k][i + 4 ..][0..4].*);
                }
            }
        }
        while (i + 4 <= h1_size) : (i += 4) {
            const a_next = @as(V, a1[i..][0..4].*);
            inline for (0..8) |k| {
                if (comptime leaf_fma) {
                    acc_a[k] = @mulAdd(V, a_next, @as(V, net.w2[j + k][i..][0..4].*), acc_a[k]);
                } else {
                    acc_a[k] += a_next * @as(V, net.w2[j + k][i..][0..4].*);
                }
            }
        }
        inline for (0..8) |k| {
            out += w3[j + k] * act32(net.b2[j + k] + @reduce(.Add, acc_a[k] + acc_b[k]));
        }
    }
    return out;
}

/// The f32 leaf's first layer: the 16 one-hot rows summed chunk-wise, four rows per accumulator,
/// exactly the shape of `layer1Leaf`.
fn layer1LeafF32(net: *const Net32, rows: *const [core.BoardCellCount]usize, z1: *[h1_size]f32) void {
    layer1LeafF32Into(net, rows, z1, false);
}

/// `layer1LeafF32` with the activation folded into the store (`relu`): the leaf then writes `a1`
/// straight from the accumulators instead of writing `z1` and reading it back for the ReLU, which
/// is one pass over the 128 hidden values inside the hottest loop in the program. Off when the net
/// takes global features, because those are added to `z1` before the activation.
fn layer1LeafF32Into(net: *const Net32, rows: *const [core.BoardCellCount]usize, out: *[h1_size]f32, comptime relu: bool) void {
    @setFloatMode(.optimized);
    const V = @Vector(4, f32);
    const rows_per_lane = core.BoardCellCount / 4;
    for (0..h1_size / 4) |chunk| {
        const c = chunk * 4;
        var acc: [4]V = .{ net.b1[c..][0..4].*, @splat(0), @splat(0), @splat(0) };
        inline for (0..rows_per_lane) |k| {
            inline for (0..4) |lane| {
                acc[lane] += @as(V, net.w1[rows[k + rows_per_lane * lane]][c..][0..4].*);
            }
        }
        const z = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        out[c..][0..4].* = if (comptime relu) @max(z, @as(V, @splat(0))) else z;
    }
}
/// Bench-only switch (#422): when a table is installed, `forwardLeafF32` reads the pair LUT instead of
/// `w1`. Null in every build that does not install one, so the shipped search is unchanged.
var pair_lut_table: ?[]const f32 = null;
/// The net `pair_lut_table` was built from. `forwardLeafF32` only reads it for that net, so a
/// process holding two f32 nets (`pairw` / `pairleaf` / `pairesn`) never feeds one net from the
/// other's first layer.
var pair_lut_net: ?*const Net32 = null;

pub fn setPairLutTable(table: ?[]const f32, net: ?*const Net32) void {
    pair_lut_table = table;
    pair_lut_net = net;
}

/// Afterstate value from the f32 net with the leaf's arithmetic (four accumulators, chunked first
/// layer): what a `-Dnn-f32` search pays per leaf. Same function as `forwardF32` to f32 rounding.
pub fn forwardLeafF32(net: *const Net32, board: Board, cache: *Cache) f64 {
    if (comptime !rel_input) if (pair_lut_table) |table| {
        if (pair_lut_net) |owner| if (owner == net) return forwardLeafF32PairLut(net, table, board);
    };
    return forwardLeafF32Head(net, board, cache, &net.w3, net.b3);
}

fn forwardLeafF32Head(net: *const Net32, board: Board, cache: *Cache, w3: []const f32, b3: f32) f64 {
    return forwardLeafF32HeadImpl(net, board, cache, true, w3, b3);
}

/// Two-cell first-layer LUT (#422): the f32 leaf's first layer is a sum of sixteen one-hot weight
/// rows, and the eight horizontally adjacent cell pairs each choose one row out of 256, so the sums
/// can be precomputed per pair. The table is `pairs * 256 * h1_size * 4 B` = 1 MiB at the default
/// width against the 256 KiB `w1` it replaces: half the adds and half the loads, four times the
/// working set. Opt-in and bench-only until `bench-forward` says the halves pay for the traffic.
pub const pair_lut_pairs = core.BoardCellCount / 2;
pub const pair_lut_len = levels * levels;
pub const pair_lut_floats = pair_lut_pairs * pair_lut_len * h1_size;

/// The table `forwardLeafF32PairLut` reads: `[pair][levelOf(a) | levelOf(b) << 4][hidden]`.
pub fn buildPairLut(alloc: std.mem.Allocator, net: *const Net32) ![]f32 {
    const table = try alloc.alloc(f32, pair_lut_floats);
    fillPairLut(table, net);
    return table;
}

/// Fill `table` (exactly `pair_lut_floats` long) from the net's first layer.
pub fn fillPairLut(table: []f32, net: *const Net32) void {
    std.debug.assert(table.len == pair_lut_floats);
    for (0..pair_lut_pairs) |pair| {
        for (0..pair_lut_len) |value| {
            const lo_row = 2 * pair * levels + (value & (levels - 1));
            const hi_row = (2 * pair + 1) * levels + (value >> 4);
            const dst = table[(pair * pair_lut_len + value) * h1_size ..][0..h1_size];
            for (0..h1_size) |h| dst[h] = net.w1[lo_row][h] + net.w1[hi_row][h];
        }
    }
}

/// The search's own table (#422): filled once from the shipped net and left installed, so every f32
/// leaf reads it. It is static, so a `-Dnn-pair-lut=false` build does not carry the 1 MiB at all.
pub const pair_lut = width.pair_lut;
var pair_lut_static: [pair_lut_floats]f32 = undefined;
pub fn installPairLut(net: *const Net32) void {
    fillPairLut(&pair_lut_static, net);
    setPairLutTable(&pair_lut_static, net);
}

/// `forwardLeafF32` with the first layer read from `buildPairLut`'s table. Same second layer and same
/// activation, so only the first-layer summation order (and its rounding) differs.
pub fn forwardLeafF32PairLut(net: *const Net32, table: []const f32, board: Board) f64 {
    @setFloatMode(.optimized);
    const V = @Vector(4, f32);
    std.debug.assert(table.len == pair_lut_floats);
    // The eight pair indices depend only on the board: compute them once instead of per hidden chunk.
    var pair_vals: [pair_lut_pairs]usize = undefined;
    inline for (0..pair_lut_pairs) |pair| pair_vals[pair] = pairLevel(board, pair);
    var a1: [h1_size]f32 = undefined;
    for (0..h1_size / 4) |chunk| {
        const c = chunk * 4;
        var acc: [4]V = .{ net.b1[c..][0..4].*, @splat(0), @splat(0), @splat(0) };
        inline for (0..4) |lane| {
            // Two pairs per lane, the same 4-lane shape `layer1LeafF32Into` uses for its 16 rows.
            inline for (0..pair_lut_pairs / 4) |k| {
                const pair = lane + 4 * k;
                const value = pair_vals[pair];
                acc[lane] += @as(V, table[(pair * pair_lut_len + value) * h1_size + c ..][0..4].*);
            }
        }
        const z = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        a1[c..][0..4].* = @max(z, @as(V, @splat(0)));
    }
    var out = layer2LeafF32Head(net, &a1, &net.w3, net.b3);
    if (comptime line_head) out += lineSumF32(net, board);
    if (comptime corner_head) out += cornerSumF32(net, board);
    if (comptime block_head) out += blockSumF32(net, board);
    return out;
}

/// The table index of pair `pair`: the two cells' levels, low nibble first.
fn pairLevel(board: Board, pair: usize) usize {
    const a = board[(2 * pair) / core.BoardSize][(2 * pair) % core.BoardSize];
    const b = board[(2 * pair + 1) / core.BoardSize][(2 * pair + 1) % core.BoardSize];
    return levelOf(a) | (levelOf(b) << 4);
}

/// (#429) Two leaves per call: the first layers of two boards share one loop, each board keeping its
/// own four accumulators, so the two boards' weight rows interleave and the pipeline has twice the
/// independent work per iteration. Every per-board operation is the one `layer1LeafF32Into` performs,
/// in the same order, so the pair equals two separate leaves to the last rounding — the only question
/// is whether the added independent work covers the loop's latency.
pub fn forwardLeafF32Pair(net: *const Net32, board_a: Board, board_b: Board) [2]f64 {
    @setFloatMode(.optimized);
    const V = @Vector(4, f32);
    const rows_per_lane = core.BoardCellCount / 4;
    var rows_a: [core.BoardCellCount]usize = undefined;
    var rows_b: [core.BoardCellCount]usize = undefined;
    for (0..core.BoardCellCount) |cell| {
        const row = cell / core.BoardSize;
        const col = cell % core.BoardSize;
        rows_a[cell] = cell * levels + levelOf(board_a[row][col]);
        rows_b[cell] = cell * levels + levelOf(board_b[row][col]);
    }
    var a1_a: [h1_size]f32 = undefined;
    var a1_b: [h1_size]f32 = undefined;
    for (0..h1_size / 4) |chunk| {
        const c = chunk * 4;
        var acc_a: [4]V = .{ net.b1[c..][0..4].*, @splat(0), @splat(0), @splat(0) };
        var acc_b: [4]V = acc_a;
        inline for (0..rows_per_lane) |k| {
            inline for (0..4) |lane| {
                const row = k + rows_per_lane * lane;
                acc_a[lane] += @as(V, net.w1[rows_a[row]][c..][0..4].*);
                acc_b[lane] += @as(V, net.w1[rows_b[row]][c..][0..4].*);
            }
        }
        const z_a = (acc_a[0] + acc_a[1]) + (acc_a[2] + acc_a[3]);
        const z_b = (acc_b[0] + acc_b[1]) + (acc_b[2] + acc_b[3]);
        a1_a[c..][0..4].* = @max(z_a, @as(V, @splat(0)));
        a1_b[c..][0..4].* = @max(z_b, @as(V, @splat(0)));
    }
    var out_a: f32 = layer2LeafF32Head(net, &a1_a, &net.w3, net.b3);
    var out_b: f32 = layer2LeafF32Head(net, &a1_b, &net.w3, net.b3);
    if (comptime line_head) {
        out_a += lineSumF32(net, board_a);
        out_b += lineSumF32(net, board_b);
    }
    if (comptime corner_head) {
        out_a += cornerSumF32(net, board_a);
        out_b += cornerSumF32(net, board_b);
    }
    if (comptime block_head) {
        out_a += blockSumF32(net, board_a);
        out_b += blockSumF32(net, board_b);
    }
    return .{ out_a, out_b };
}

/// `forwardLeafF32` with the second layer laid out either four outputs at a time (`batched`) or
/// one output per `dotLeafF32` call. Only the microbenchmark asks for the second shape: it times
/// both in one process, so the two layouts are compared under the same clock.
pub fn forwardLeafF32Rows(net: *const Net32, board: Board, cache: *Cache) f64 {
    return forwardLeafF32HeadImpl(net, board, cache, false, &net.w3, net.b3);
}

fn forwardLeafF32HeadImpl(net: *const Net32, board: Board, cache: *Cache, comptime batched: bool, w3: []const f32, b3: f32) f64 {
    for (0..core.BoardCellCount) |cell| {
        const value = board[cell / core.BoardSize][cell % core.BoardSize];
        cache.rows[cell] = cell * levels + levelOf(value);
    }
    var a1: [h1_size]f32 = undefined;
    if (comptime feature_count == 0 and !rel_input) {
        layer1LeafF32Into(net, &cache.rows, &a1, true);
    } else {
        var z1: [h1_size]f32 = undefined;
        layer1LeafF32(net, &cache.rows, &z1);
        if (comptime rel_input) {
            const rel_rows = relRowsOf(board);
            for (rel_rows) |row| accumulateRowsSimdF32(&z1, &net.wrel[row]);
        }
        if (comptime feature_count > 0) {
            cache.feat = features(board);
            for (cache.feat, 0..) |f, k| {
                if (f == 0) continue;
                const fk: f32 = @floatCast(f);
                for (0..h1_size) |i| z1[i] += net.wf[k][i] * fk;
            }
        }
        for (0..h1_size) |i| a1[i] = act32(z1[i]);
    }

    if (comptime batched) {
        var out = layer2LeafF32Head(net, &a1, w3, b3);
        if (comptime line_head) out += lineSumF32(net, board);
        if (comptime corner_head) out += cornerSumF32(net, board);
        if (comptime block_head) out += blockSumF32(net, board);
        return out;
    }
    var out: f32 = b3;
    for (0..h2_size) |j| {
        const z = net.b2[j] + dotLeafF32(&net.w2[j], &a1);
        out += w3[j] * act32(z);
    }
    if (comptime line_head) out += lineSumF32(net, board);
    if (comptime corner_head) out += cornerSumF32(net, board);
    if (comptime block_head) out += blockSumF32(net, board);
    return out;
}

/// f32 weight file (#348): the same 16-byte header with its own magic, then `Net32`'s bytes.
pub const f32_file_magic = "2048-NF\x00";
pub const f32_file_len = header_len + @sizeOf(Net32);

pub fn encodeF32(net: *const Net32) [f32_file_len]u8 {
    var out: [f32_file_len]u8 = undefined;
    @memcpy(out[0..8], f32_file_magic);
    std.mem.writeInt(u32, out[8..12], file_version, .little);
    std.mem.writeInt(u32, out[12..16], endian_marker, .little);
    var w = blob.Writer.init(out[header_len..]);
    for (std.mem.bytesAsSlice(f32, std.mem.asBytes(net))) |weight| w.writeF32(weight);
    return out;
}

pub fn decodeF32(bytes: []const u8) !Net32 {
    if (bytes.len != f32_file_len) return error.WrongWeightFileSize;
    try checkVersionedHeader(bytes, f32_file_magic, file_version, .{
        .magic = error.BadWeightMagic,
        .version = error.UnsupportedWeightVersion,
        .endian = error.WrongWeightEndianness,
    });
    var net: Net32 = undefined;
    var r = blob.Reader.init(bytes[header_len..]);
    for (std.mem.bytesAsSlice(f32, std.mem.asBytes(&net))) |*weight| weight.* = try r.readF32();
    return net;
}

pub fn saveF32(net: *const Net32, io: std.Io, path: []const u8) !void {
    const bytes = encodeF32(net);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &bytes });
}

pub fn loadF32(net: *Net32, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(f32_file_len + 1));
    defer gpa.free(bytes);
    net.* = try decodeF32(bytes);
}

fn lossOf(net: *const Net, board: Board, target: f64) f64 {
    var cache: Cache = .{};
    const d = forward(net, board, &cache) - target;
    return 0.5 * d * d;
}

pub const sample_board: Board = .{
    .{ 2, 0, 0, 0 },
    .{ 0, 4, 0, 0 },
    .{ 0, 0, 0, 0 },
    .{ 0, 0, 0, 8 },
};

/// Scalar and vector values agree to rounding, not bit-for-bit: the second layer's dot keeps four
/// independent lane sums and adds them at the end for the ~3.8x faster leaf. Values are unit-scale,
/// so 1e-9 is far above the reassociation error (~1e-16) and far below a policy-relevant change.
fn expectClose(expected: f64, actual: f64) !void {
    try std.testing.expectApproxEqAbs(expected, actual, 1e-9);
}

test "SIMD input accumulation preserves scalar order and handles odd lengths (#317)" {
    var scalar = [_]f64{ 1.0, -2.0, 1e-12, 4.0, -5.0 };
    var vector = scalar;
    const rows = [_][5]f64{
        .{ 0.1, 0.2, 0.3, 0.4, 0.5 },
        .{ -0.5, 0.4, -0.3, 0.2, -0.1 },
        .{ 1e-14, -1e-14, 2e-14, 3e-14, 4e-14 },
    };
    for (rows) |row| {
        for (&scalar, row) |*x, y| x.* += y;
        accumulateRowsSimd(&vector, &row);
    }
    try std.testing.expectEqualSlices(f64, &scalar, &vector);
}

test "SIMD input forward matches scalar activations on varied boards (#317)" {
    var prng = std.Random.DefaultPrng.init(317);
    const rng = prng.random();
    var init_rng = std.Random.DefaultPrng.init(318);
    const net = Net.init(init_rng.random());
    for (0..128) |_| {
        var board: Board = undefined;
        for (&board) |*row| for (row) |*tile| {
            const level = rng.uintLessThan(u5, 17);
            tile.* = if (level == 0) 0 else @as(u32, 1) << level;
        };
        var scalar: Cache = .{};
        var vector: Cache = .{};
        const a = forwardImpl(&net, board, &scalar, .scalar, .scalar);
        const b = forwardImpl(&net, board, &vector, .simd, .simd);
        try expectClose(a, b);
        try std.testing.expectEqualSlices(usize, &scalar.rows, &vector.rows);
        try std.testing.expectEqualSlices(f64, &scalar.z1, &vector.z1);
        try std.testing.expectEqualSlices(f64, &scalar.a1, &vector.a1);
        for (scalar.z2, vector.z2) |x, y| try expectClose(x, y);
        for (scalar.a2, vector.a2) |x, y| try expectClose(x, y);
    }
}

test "SIMD input forward matches scalar with shipped weights (#317)" {
    if (h1_size != 128 or h2_size != 32 or feature_count != 0) return error.SkipZigTest;
    const net = try parse(@embedFile("nn_weights.bin"));
    var prng = std.Random.DefaultPrng.init(3170);
    for (0..256) |_| {
        var board: Board = undefined;
        for (&board) |*row| for (row) |*tile| {
            const level = prng.random().uintLessThan(u5, 17);
            tile.* = if (level == 0) 0 else @as(u32, 1) << level;
        };
        var scalar: Cache = .{};
        var vector: Cache = .{};
        try expectClose(forwardImpl(&net, board, &scalar, .scalar, .scalar), forwardImpl(&net, board, &vector, .simd, .simd));
        // the first layer is lane-independent and stays bit-identical; only the dot reassociates
        try std.testing.expectEqualSlices(f64, &scalar.z1, &vector.z1);
        for (scalar.z2, vector.z2) |x, y| try expectClose(x, y);
    }
}

test "a paired f32 leaf equals two separate leaves (#429)" {
    if (h1_size != 128 or h2_size != 32 or feature_count != 0) return error.SkipZigTest;
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    setPairLutTable(null, null);
    var prng = std.Random.DefaultPrng.init(4290);
    var cache: Cache = .{};
    for (0..256) |_| {
        var boards: [2]Board = undefined;
        for (&boards) |*board| for (board) |*row| for (row) |*tile| {
            const level = prng.random().uintLessThan(u5, 17);
            tile.* = if (level == 0) 0 else @as(u32, 1) << level;
        };
        const pair = forwardLeafF32Pair(&net32, boards[0], boards[1]);
        // The pair repeats each board's own summation order, so it is bit-identical, not merely close.
        try std.testing.expectEqual(forwardLeafF32(&net32, boards[0], &cache), pair[0]);
        try std.testing.expectEqual(forwardLeafF32(&net32, boards[1], &cache), pair[1]);
    }
}

test "forward gives one finite scalar and is deterministic" {
    var prng = std.Random.DefaultPrng.init(5);
    const net = Net.init(prng.random());
    var a: Cache = .{};
    var b: Cache = .{};
    const first = forward(&net, sample_board, &a);
    try std.testing.expect(std.math.isFinite(first));
    try std.testing.expectEqual(first, forward(&net, sample_board, &b));
    try std.testing.expectEqual(first, b.out);
    // empty board differs from the sample: the input encoding reaches the output
    var empty: Cache = .{};
    try std.testing.expect(forward(&net, std.mem.zeroes(Board), &empty) != first);
}

test "PopArt target-stat update preserves the raw network output (#289)" {
    var rng = std.Random.DefaultPrng.init(289);
    var net = Net.init(rng.random());
    var state: PopArtState = .{};
    var cache: Cache = .{};
    const before = forward(&net, sample_board, &cache);
    const raw_target = 7.5;
    const normalized_target = state.startTrainingUpdate(&net, &cache, raw_target);
    const new_sigma = state.sigma();
    try std.testing.expectApproxEqAbs((before - state.mu) / new_sigma, cache.out, 1e-12);
    try std.testing.expectApproxEqAbs((raw_target - state.mu) / new_sigma, normalized_target, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), state.value_updates);
    try std.testing.expectApproxEqAbs(popart_beta * raw_target, state.mu, 1e-12);
    try std.testing.expectApproxEqAbs(@max((1 - popart_beta) + popart_beta * raw_target * raw_target, state.mu * state.mu + popart_min_variance), state.nu, 1e-12);
    try std.testing.expectApproxEqAbs(popart_beta * before, state.value_mu, 1e-12);
    try std.testing.expectApproxEqAbs(@max((1 - popart_beta) + popart_beta * before * before, state.value_mu * state.value_mu + popart_min_variance), state.value_nu, 1e-12);
    try std.testing.expectApproxEqAbs(@max(state.value_nu - state.value_mu * state.value_mu, popart_min_variance), state.valueVariance(), 1e-12);

    var normalized_cache: Cache = .{};
    const normalized_output = forward(&net, sample_board, &normalized_cache);
    try std.testing.expectApproxEqAbs(before, state.denormalize(normalized_output), 1e-12);
    state.finishTrainingUpdate(&net);
    var restored_cache: Cache = .{};
    try std.testing.expectApproxEqAbs(before, forward(&net, sample_board, &restored_cache), 1e-12);
}

test "PopArt trainStep applies one normalized update and restores raw-value weights (#289)" {
    var rng = std.Random.DefaultPrng.init(290);
    var net = Net.init(rng.random());
    const initial = net;
    var expected = net;
    var state: PopArtState = .{};
    var expected_state: PopArtState = .{};
    var cache: Cache = .{};
    var expected_cache: Cache = .{};
    _ = forward(&expected, sample_board, &expected_cache);
    const normalized_target = expected_state.startTrainingUpdate(&expected, &expected_cache, 7.5);
    trainCapped(&expected, &expected_cache, normalized_target, 0.001, 0);
    expected_state.finishTrainingUpdate(&expected);

    trainStep(&net, &cache, sample_board, 7.5, 0.001, .{ .popart = &state }, &net);
    try std.testing.expectEqualSlices(f64, flatConst(&expected), flatConst(&net));
    try std.testing.expect(!std.mem.eql(f64, flatConst(&initial), flatConst(&net)));
    try std.testing.expectEqual(expected_state.mu, state.mu);
    try std.testing.expectEqual(expected_state.nu, state.nu);
    try std.testing.expectEqual(expected_state.value_mu, state.value_mu);
    try std.testing.expectEqual(expected_state.value_nu, state.value_nu);
    try std.testing.expectEqual(@as(u64, 1), state.updates);
    try std.testing.expectEqual(@as(u64, 1), state.value_updates);
    try std.testing.expect(weightsFinite(&net));
    var verify_cache: Cache = .{};
    try std.testing.expect(std.math.isFinite(forward(&net, sample_board, &verify_cache)));
}

test "PopArt stats sidecar round-trips its versioned state (#289)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/popart.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    const saved = PopArtState{
        .mu = 12.5,
        .nu = 200,
        .updates = 4321,
        .value_mu = 3.25,
        .value_nu = 20,
        .value_updates = 4321,
    };
    try saved.save(io, path);
    var loaded: PopArtState = .{};
    try loaded.load(io, std.testing.allocator, path);
    try std.testing.expectEqual(saved.mu, loaded.mu);
    try std.testing.expectEqual(saved.nu, loaded.nu);
    try std.testing.expectEqual(saved.updates, loaded.updates);
    try std.testing.expectEqual(saved.value_mu, loaded.value_mu);
    try std.testing.expectEqual(saved.value_nu, loaded.value_nu);
    try std.testing.expectEqual(saved.value_updates, loaded.value_updates);
    try std.testing.expectEqual(saved.beta, loaded.beta);
}

test "levelOf maps tiles to log2 levels and clamps large tiles" {
    try std.testing.expectEqual(@as(usize, 0), levelOf(0));
    try std.testing.expectEqual(@as(usize, 1), levelOf(2));
    try std.testing.expectEqual(@as(usize, 11), levelOf(2048));
    try std.testing.expectEqual(@as(usize, levels - 1), levelOf(65536));
}

test "the nine 2x2 block codes are D4-canonical and follow the board dihedral (#new)" {
    try std.testing.expectEqual(blockCanon(1), blockCanon(1 << 4));
    var base = blockCodes(sample_board);
    std.mem.sort(usize, &base, {}, std.sort.asc(usize));
    for (0..symmetry_count) |k| {
        var got = blockCodes(transformBoard(k, sample_board));
        std.mem.sort(usize, &got, {}, std.sort.asc(usize));
        try std.testing.expectEqualSlices(usize, &base, &got);
    }
}

test "a line code is canonical under reversal and the eight codes follow the board dihedral (#new)" {
    try std.testing.expectEqual(lineCode(1, 2, 3, 4), lineCode(4, 3, 2, 1));
    try std.testing.expect(lineCode(1, 2, 3, 4) < lineCode(2, 3, 4, 5));
    const base = lineCodes(sample_board);
    for (0..symmetry_count) |k| {
        var got = lineCodes(transformBoard(k, sample_board));
        var want = base;
        std.mem.sort(usize, &got, {}, std.sort.asc(usize));
        std.mem.sort(usize, &want, {}, std.sort.asc(usize));
        try std.testing.expectEqualSlices(usize, &want, &got);
    }
}

test "the line-head build keeps the plain MLP file readable and zero-fills the table (#new)" {
    // The legacy MLP layout is the struct minus the trailing line table; `parse` accepts both.
    const plain_len = header_len + @sizeOf(Net) - @sizeOf(LineWeights) - @sizeOf(RelWeights) - @sizeOf(CornerWeights) - @sizeOf(BlockWeights);
    const encoded = encode(&std.mem.zeroes(Net));
    const loaded = try parse(encoded[0..@min(encoded.len, plain_len)]);
    if (comptime (line_head or rel_input or corner_head or block_head)) {
        for (loaded.line) |w| try std.testing.expectEqual(@as(f64, 0), w);
        for (loaded.corner) |w| try std.testing.expectEqual(@as(f64, 0), w);
        for (loaded.block) |w| try std.testing.expectEqual(@as(f64, 0), w);
    } else {
        try std.testing.expectEqual(@as(usize, plain_len), encoded.len);
        try std.testing.expectEqual(@as(f64, 0), loaded.b3);
    }
}

test "same seed gives identical weights" {
    var a = std.Random.DefaultPrng.init(9);
    var b = std.Random.DefaultPrng.init(9);
    const net_a = Net.init(a.random());
    const net_b = Net.init(b.random());
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net_a), std.mem.asBytes(&net_b));
}

test "train step matches the numerical gradient" {
    var prng = std.Random.DefaultPrng.init(3);
    var net = Net.init(prng.random());
    var cache: Cache = .{};
    _ = forward(&net, sample_board, &cache);
    const target = 0.7;
    var stepped = net;
    // lr 1: the parameter change equals minus the gradient
    train(&stepped, &cache, target, 1.0);

    const old = flat(&net);
    const new = flat(&stepped);
    const w1_base = @offsetOf(Net, "w1") / @sizeOf(f64);
    const b1_base = @offsetOf(Net, "b1") / @sizeOf(f64);
    const w2_base = @offsetOf(Net, "w2") / @sizeOf(f64);
    const b2_base = @offsetOf(Net, "b2") / @sizeOf(f64);
    const w3_base = @offsetOf(Net, "w3") / @sizeOf(f64);
    const b3_index = @offsetOf(Net, "b3") / @sizeOf(f64);
    // probes: a row for the tile 2 at cell 0 (level 1), the 4 at cell 5, a w1 row not on the board (level 3 at cell 0),
    // and one entry each from b1, w2, b2, w3, b3
    const probes = [_]usize{
        w1_base + 1 * h1_size + 7,
        w1_base + (5 * levels + 2) * h1_size + 3,
        w1_base + 3 * h1_size + 7,
        b1_base + 2,
        w2_base + 2 * h1_size + 5,
        b2_base + 1,
        w3_base + 4,
        b3_index,
    };
    const eps = 1e-6;
    for (probes) |idx| {
        var plus = net;
        var minus = net;
        flat(&plus)[idx] += eps;
        flat(&minus)[idx] -= eps;
        const numeric = (lossOf(&plus, sample_board, target) - lossOf(&minus, sample_board, target)) / (2 * eps);
        const analytic = old[idx] - new[idx];
        try std.testing.expectApproxEqAbs(numeric, analytic, 1e-5);
    }
}

test "the tile step weighting ramps over 4096..8192+ and 0 is the plain step (#499)" {
    var low: Board = @splat(@splat(2));
    low[0][0] = 2048;
    var mid = low;
    mid[0][0] = 4096;
    var high = low;
    high[0][0] = 8192;
    var huge = low;
    huge[0][0] = 16384;
    try std.testing.expectEqual(@as(f64, 0), tileLevel(low));
    try std.testing.expectEqual(@as(f64, 1), tileLevel(mid));
    try std.testing.expectEqual(@as(f64, 2), tileLevel(high));
    try std.testing.expectEqual(@as(f64, 2), tileLevel(huge));
    try std.testing.expectEqual(@as(f64, 0.01), tailWeight(.{}, low, 0.01));
    try std.testing.expectEqual(@as(f64, 0.01), tailWeight(.{ .tile_alpha = 0.5 }, low, 0.01));
    try std.testing.expectApproxEqAbs(@as(f64, 0.015), tailWeight(.{ .tile_alpha = 0.5 }, mid, 0.01), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.02), tailWeight(.{ .tile_alpha = 0.5 }, high, 0.01), 1e-15);
    // The two weightings compose multiplicatively into their sum of shifts.
    try std.testing.expectApproxEqAbs(@as(f64, 0.01 * (1 + 0.5 * (15.0 - 0.0) / 15.0 + 0.5 * 2.0)), tailWeight(.{ .tile_alpha = 0.5, .tail_alpha = 0.5 }, high, 0.01), 1e-15);
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .tile_alpha = 0.5 }));
}

test "the f32 ensemble value is the mean of its nets (#499)" {
    var prng = std.Random.DefaultPrng.init(77);
    var a = Net.init(prng.random());
    var b = Net.init(prng.random());
    const a32 = toF32(&a);
    const b32 = toF32(&b);
    var ptrs = [_]*const Net32{ &a32, &b32 };
    const ens: Ens32 = .{ .nets = &ptrs };
    const got = valueAt(.{ .ens32 = &ens }, sample_board, undefined);
    const want = 0.5 * (forwardF32(&a32, sample_board) + forwardF32(&b32, sample_board));
    try std.testing.expectApproxEqAbs(want, got, 1e-12);
    const single = valueAt(.{ .f32 = &a32 }, sample_board, undefined);
    try std.testing.expectApproxEqAbs(forwardF32(&a32, sample_board), single, 1e-12);
    _ = &a;
    _ = &b;
}

test "one training step reduces loss on a fixed sample" {
    var prng = std.Random.DefaultPrng.init(4);
    var net = Net.init(prng.random());
    const target = 1.5;
    const before = lossOf(&net, sample_board, target);
    var cache: Cache = .{};
    _ = forward(&net, sample_board, &cache);
    train(&net, &cache, target, 0.05);
    try std.testing.expect(lossOf(&net, sample_board, target) < before);
}

test "bestMove returns null on a dead board and a legal move otherwise" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    try std.testing.expectEqual(@as(?Direction, null), bestMove(&net, dead, .greedy));
    try std.testing.expectEqual(@as(?Direction, null), bestMove(&net, dead, .chance));
    const state: GameState = .{ .board = .{
        .{ 2, 2, 4, 8 },
        .{ 16, 32, 64, 128 },
        .{ 256, 512, 1024, 2048 },
        .{ 4096, 8192, 16384, 32768 },
    } };
    var moved = state;
    try std.testing.expect(moved.slide(bestMove(&net, state, .greedy).?).changed);
    try std.testing.expect(moved.slide(bestMove(&net, state, .chance).?).changed);
}

/// Board with a few empties: enough spawns for a 2-ply search to have work to do.
pub const mid_board: GameState = .{ .board = .{
    .{ 2, 4, 8, 16 },
    .{ 0, 2, 0, 4 },
    .{ 8, 0, 2, 0 },
    .{ 0, 16, 0, 32 },
} };

test "deep returns only legal moves and null on a dead board" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    try std.testing.expectEqual(@as(?Direction, null), bestMove(&net, dead, .deep));
    var moved = mid_board;
    try std.testing.expect(moved.slide(bestMove(&net, mid_board, .deep).?).changed);
}

test "deep is deterministic and searches more leaves than chance" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    var chance_stats: Stats = .{};
    var a: Stats = .{};
    var b: Stats = .{};
    _ = bestMoveWithStats(&net, mid_board, .chance, &chance_stats);
    const first = bestMoveWithStats(&net, mid_board, .deep, &a);
    const second = bestMoveWithStats(&net, mid_board, .deep, &b);
    try std.testing.expect(first != null);
    try std.testing.expectEqual(first, second);
    try std.testing.expectEqual(a.leaves, b.leaves);
    try std.testing.expectEqual(a.hits, b.hits);
    try std.testing.expect(a.leaves > chance_stats.leaves);
}

/// Late-game board (4 empties): the unpruned 3-ply tree is cheap enough to compare against the cut.
pub const late_board: GameState = .{ .board = .{
    .{ 2, 4, 8, 16 },
    .{ 32, 64, 128, 0 },
    .{ 2, 4, 8, 0 },
    .{ 4, 2, 0, 0 },
} };

test "independent root scores match the serial search including illegal moves (#319)" {
    var prng = std.Random.DefaultPrng.init(319);
    const net = Net.init(prng.random());
    const boards = [_]Board{
        .{ .{ 2, 4, 8, 16 }, .{ 32, 64, 128, 256 }, .{ 512, 1024, 2048, 4096 }, .{ 8192, 16384, 2, 2 } },
        .{ .{ 2, 4, 2, 4 }, .{ 4, 2, 4, 2 }, .{ 2, 4, 2, 4 }, .{ 4, 2, 4, 2 } },
    };
    for (boards) |board| {
        const state = GameState{ .board = board };
        for ([_]Mode{ .deep, .deep3, .phase_h4, .e4_rec }) |mode| {
            var cache: ValueCache = .{};
            const depth = searchDepth(mode, board, false);
            var search = newSearch(.{ .single = &net }, &cache, null, depth, false, 0);
            const best = rootMove(&search, state, dir_order, null);
            var independent_dir: ?Direction = null;
            var independent_value = -std.math.inf(f64);
            var worker_cache: ValueCache = .{};
            for (dir_order) |dir| {
                const serial_value = rootMoveScore(&search, state, dir);
                const worker_value = scoreRootMove(&net, state, mode, dir, &worker_cache);
                try std.testing.expectEqual(serial_value, worker_value);
                const value = worker_value orelse continue;
                if (independent_dir == null or value > independent_value) {
                    independent_dir = dir;
                    independent_value = value;
                }
            }
            try std.testing.expectEqual(best.dir, independent_dir);
            try std.testing.expectEqual(best.value, independent_value);
        }
    }
}

test "node cache tag separates board, kind, depth and a relevant cprob (#263)" {
    const a = Search.nodeTag(mid_board.board, .value, 3, 0.25, 0);
    var changed = mid_board.board;
    changed[0][0] = 4;
    const b = Search.nodeTag(changed, .value, 3, 0.25, 0);
    try std.testing.expect(a != b);
    try std.testing.expect(a != Search.nodeTag(mid_board.board, .chance, 3, 0.25, 0));
    try std.testing.expect(a != Search.nodeTag(mid_board.board, .value, 2, 0.25, 0));
    try std.testing.expect(a != Search.nodeTag(mid_board.board, .value, 3, 0.5, 0));
    try std.testing.expectEqual(Search.nodeTag(mid_board.board, .value, 2, 0.01, 0), Search.nodeTag(mid_board.board, .value, 2, 0.99, 0));
    try std.testing.expectEqual(Search.nodeTag(mid_board.board, .chance, 1, 0.01, 0), Search.nodeTag(mid_board.board, .chance, 1, 0.99, 0));
    var s1: Search = .{ .vfn = undefined, .cache = undefined, .cutoff = 0, .ply = 2 };
    var s2: Search = .{ .vfn = undefined, .cache = undefined, .cutoff = deep3_cutoff, .ply = 4 };
    try std.testing.expect(Search.nodeTag(mid_board.board, .chance, 1, 1, s1.nodeContext()) != Search.nodeTag(mid_board.board, .chance, 1, 1, s2.nodeContext()));
}

test "node cache collision is a miss, never another board's value (#263)" {
    var table: NodeCache = .{};
    var stats: Stats = .{};
    const wanted = Search.nodeTag(mid_board.board, .value, 3, 0.25, 0);
    const other = Search.nodeTag(late_board.board, .value, 3, 0.25, 0);
    table.entries[NodeCache.slotOfTag(wanted)] = .{ .key = other, .value = 99 };
    try std.testing.expect(table.get(wanted, &stats) == null);
    try std.testing.expectEqual(@as(u64, 1), stats.node_probes);
    try std.testing.expectEqual(@as(u64, 0), stats.node_hits);

    table.put(wanted, .{ .value = 1.5 });
    try std.testing.expectEqual(@as(f64, 1.5), table.get(wanted, &stats).?.value);
    try std.testing.expectEqual(@as(u64, 1), stats.node_hits);
    try std.testing.expect(table.get(Search.nodeTag(mid_board.board, .value, 2, 0.25, 0), &stats) == null);
}

test "node cache slot is 16 bytes and the table size follows the capacity" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(NodeCache.Entry));
    try std.testing.expectEqual(@as(usize, NodeCache.capacity) * 16, @sizeOf(NodeCache));
}

test "node cache keeps the direct-leaf flag (#263/#260)" {
    var table: NodeCache = .{};
    var stats: Stats = .{};
    const key = Search.nodeTag(mid_board.board, .chance, 3, 0.25, 0);
    table.put(key, .{ .value = -0.25, .direct_leaf = true });
    const got = table.get(key, &stats).?;
    try std.testing.expectEqual(@as(f64, -0.25), got.value);
    try std.testing.expect(got.direct_leaf);
}

test "node TT defaults on for 3-ply and never for 2-ply (#266)" {
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var cache: ValueCache = .{};
    const table = sharedNodeCache();
    // a depth no 3-ply search can store, so only a 3-ply search's per-search clear can remove it
    const stale = Search.nodeTag(late_board.board, .value, 200, 1, 0);

    // `.deep` is 2-ply: the default leaves the table alone, exactly as an explicit off would
    table.put(stale, .{ .value = 123 });
    var deep_stats: Stats = .{};
    const deep_move = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &deep_stats, &cache, .{});
    try std.testing.expectEqual(@as(u64, 0), deep_stats.node_probes);
    try std.testing.expectEqual(@as(f64, 123), table.get(stale, &deep_stats).?.value);

    // ... and takes the same path: same move and leaf work, so the 2-ply result is bit-identical
    var off_stats: Stats = .{};
    var off_cache: ValueCache = .{};
    const off_move = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &off_stats, &off_cache, .{ .node_tt = false });
    try std.testing.expectEqual(deep_move, off_move);
    try std.testing.expectEqual(deep_stats.leaves, off_stats.leaves);
    try std.testing.expectEqual(deep_stats.hits, off_stats.hits);

    // `.deep3` is 3-ply: the default clears, probes and hits like `.node_tt = true`
    var deep3_stats: Stats = .{};
    _ = bestMoveWithCacheValueOpts(vfn, mid_board, .deep3, &deep3_stats, &cache, .{});
    try std.testing.expect(deep3_stats.node_probes > 0);
    try std.testing.expect(deep3_stats.node_hits > 0);
    try std.testing.expect(table.get(stale, &deep3_stats) == null);
}

test "node cache withholds a node from a budget-exhausted search (#263)" {
    var prng = std.Random.DefaultPrng.init(263);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var cache: ValueCache = .{};
    var table: NodeCache = .{};
    var search: Search = .{ .vfn = vfn, .cache = &cache, .cutoff = deep3_cutoff, .ply = 3, .nodes = &table };
    search.nodes_left = 3;
    _ = search.value(mid_board, 3, 1);
    try std.testing.expect(search.out_of_budget);
    try std.testing.expect(table.get(Search.nodeTag(mid_board.board, .value, 3, 1, search.nodeContext()), &search.stats) == null);

    // a completed rerun of the same root stores it
    search = .{ .vfn = vfn, .cache = &cache, .cutoff = deep3_cutoff, .ply = 3, .nodes = &table };
    _ = search.value(mid_board, 3, 1);
    try std.testing.expect(!search.out_of_budget);
    try std.testing.expect(table.get(Search.nodeTag(mid_board.board, .value, 3, 1, search.nodeContext()), &search.stats) != null);
}

test "node cache values match a fresh search at the same cprob (#263)" {
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    inline for ([_]struct { depth: u8, cprob: f64 }{
        .{ .depth = 2, .cprob = 0.37 },
        .{ .depth = 3, .cprob = 0.37 },
        .{ .depth = 3, .cprob = 1 },
    }) |case| {
        var plain_leaf: ValueCache = .{};
        var cached_leaf: ValueCache = .{};
        var table: NodeCache = .{};
        var plain: Search = .{ .vfn = vfn, .cache = &plain_leaf, .cutoff = deep3_cutoff, .ply = 3 };
        var cached: Search = .{ .vfn = vfn, .cache = &cached_leaf, .cutoff = deep3_cutoff, .ply = 3, .nodes = &table };
        const want = plain.value(mid_board, case.depth, case.cprob);
        const got = cached.value(mid_board, case.depth, case.cprob);
        try std.testing.expectApproxEqAbs(want, got, 1e-12);
        try std.testing.expectEqual(got, cached.value(mid_board, case.depth, case.cprob));
        try std.testing.expect(cached.stats.node_hits >= 1);
    }
}

test "deep3 keeps the value within 5% of the unpruned 3-ply search" {
    const net = try parse(@embedFile("nn_weights.bin"));
    var cache: ValueCache = .{};
    var full: Search = .{ .vfn = .{ .single = &net }, .cache = &cache };
    var pruned: Search = .{ .vfn = .{ .single = &net }, .cache = &cache, .cutoff = deep3_cutoff };
    const plain = full.value(late_board, 3, 1);
    const cut = pruned.value(late_board, 3, 1);
    try std.testing.expect(@abs(cut - plain) <= 0.05 * @abs(plain));
}

test "shallow fallback tree preserves each spawn probability and shallow-evaluates cut children" {
    const branches = [_]struct { p: f64, cut: bool, deep: f64, shallow: f64 }{
        .{ .p = 0.45, .cut = false, .deep = 10, .shallow = 1 },
        .{ .p = 0.05, .cut = true, .deep = 20, .shallow = 2 },
        .{ .p = 0.45, .cut = false, .deep = 30, .shallow = 3 },
        .{ .p = 0.05, .cut = true, .deep = 40, .shallow = 4 },
    };
    var probabilities: [branches.len]f64 = undefined;
    var values: [branches.len]f64 = undefined;
    var probability_sum: f64 = 0;
    for (branches, 0..) |branch, i| {
        probabilities[i] = branch.p;
        probability_sum += branch.p;
        const depth = spawnBranchDepth(3, branch.cut, true);
        try std.testing.expectEqual(if (branch.cut) @as(u8, 2) else @as(u8, 3), depth);
        values[i] = if (depth == 2) branch.shallow else branch.deep;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1), probability_sum, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 18.3), weightedChanceValue(&values, &probabilities), 1e-12);
    try std.testing.expectEqual(@as(u8, 1), spawnBranchDepth(1, true, true));
    try std.testing.expectEqual(@as(u8, 3), spawnBranchDepth(3, true, false));
}

test "all-cut fallback evaluates every child one ply shallower" {
    const probabilities = [_]f64{ 0.45, 0.05, 0.45, 0.05 };
    const shallow_values = [_]f64{ 1, 2, 3, 4 };
    for (0..probabilities.len) |_| try std.testing.expectEqual(@as(u8, 2), spawnBranchDepth(3, true, true));
    try std.testing.expectApproxEqAbs(@as(f64, 2.1), weightedChanceValue(&shallow_values, &probabilities), 1e-12);
}

test "shallow fallback evaluates actual spawned boards at full and reduced depth" {
    var prng = std.Random.DefaultPrng.init(2610);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    const empties = countEmpty(late_board.board);
    var expected_cache: ValueCache = .{};
    var expected_search: Search = .{ .vfn = vfn, .cache = &expected_cache };

    var recovered_cache: ValueCache = .{};
    var recovered: Search = .{ .vfn = vfn, .cache = &recovered_cache, .cutoff = 0.1, .recover_cut_branches = true };
    var expected: f64 = 0;
    for (0..core.BoardSize) |r| for (0..core.BoardSize) |c| {
        if (late_board.board[r][c] != 0) continue;
        for (spawn_tiles) |spawn| {
            var child = late_board;
            child.board[r][c] = spawn.value;
            const cut = spawn.p / @as(f64, @floatFromInt(empties)) < recovered.cutoff;
            expected += spawn.p / @as(f64, @floatFromInt(empties)) * expected_search.value(child, if (cut) 1 else 2, spawn.p);
        }
    };
    try std.testing.expectApproxEqAbs(expected, recovered.chance(late_board, 2, 1), 1e-10);
}

test "all-cut fallback uses shallow child search and complete local spawn mass" {
    var prng = std.Random.DefaultPrng.init(2611);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    const empties = countEmpty(late_board.board);
    var expected_cache: ValueCache = .{};
    var expected_search: Search = .{ .vfn = vfn, .cache = &expected_cache };
    var recovered_cache: ValueCache = .{};
    var recovered: Search = .{ .vfn = vfn, .cache = &recovered_cache, .cutoff = 1, .recover_cut_branches = true };
    var expected: f64 = 0;
    for (0..core.BoardSize) |r| for (0..core.BoardSize) |c| {
        if (late_board.board[r][c] != 0) continue;
        for (spawn_tiles) |spawn| {
            var child = late_board;
            child.board[r][c] = spawn.value;
            expected += spawn.p / @as(f64, @floatFromInt(empties)) * expected_search.value(child, 1, spawn.p);
        }
    };
    try std.testing.expectApproxEqAbs(expected, recovered.chance(late_board, 2, 1), 1e-10);
}

test "disabled cutoff fallback is identical to deep3 and terminal values remain zero" {
    var prng = std.Random.DefaultPrng.init(261);
    const net = Net.init(prng.random());
    var full_cache: ValueCache = .{};
    var full: Search = .{ .vfn = .{ .single = &net }, .cache = &full_cache, .ply = 3 };
    var recover_cache: ValueCache = .{};
    var recover: Search = .{ .vfn = .{ .single = &net }, .cache = &recover_cache, .ply = 3, .recover_cut_branches = true };
    try std.testing.expectEqual(full.value(mid_board, 3, 1), recover.value(mid_board, 3, 1));

    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    try std.testing.expectEqual(@as(f64, 0), recover.value(dead, 3, 1));
}

test "mass cutoff is off at 0 and full width at 1 (#182)" {
    var prng = std.Random.DefaultPrng.init(182);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    // (a) the phase rows carry no mass cut, so `.deep` / `.deep3` search what they searched before
    for ([_]Mode{ .deep, .deep3, .deep4, .deep3_recover, .phase_h1, .phase_h2, .phase_h3, .phase_h4, .phase_h5, .phase_h4f, .phase_h4c3, .phase_h4c30 }) |mode| {
        try std.testing.expectEqual(@as(f64, 0), phaseDepth(mode, mid_board.board).mass_cutoff);
    }
    var plain_cache: ValueCache = .{};
    var plain: Search = .{ .vfn = vfn, .cache = &plain_cache, .cutoff = deep3_cutoff, .ply = 3 };
    var zero_cache: ValueCache = .{};
    var zero: Search = .{ .vfn = vfn, .cache = &zero_cache, .cutoff = deep3_cutoff, .mass_cutoff = 0, .ply = 3 };
    try std.testing.expectEqual(plain.value(mid_board, 3, 1), zero.value(mid_board, 3, 1));
    // (b) `mass_cutoff = 1` is the full-width spelling (as `full_width_cutoff` is for `cutoff`) and
    // every branch is evaluated, so the value is the `mass_cutoff = 0` one
    try std.testing.expectEqual(@as(f64, 0), searchMassCutoff(1));
    var full_cache: ValueCache = .{};
    var full: Search = .{ .vfn = vfn, .cache = &full_cache, .mass_cutoff = 1, .ply = 2 };
    var off_cache: ValueCache = .{};
    var off: Search = .{ .vfn = vfn, .cache = &off_cache, .ply = 2 };
    try std.testing.expectEqual(off.value(mid_board, 2, 1), full.value(mid_board, 2, 1));
}

test "mass cutoff 0.5 drops the low-probability tail of one chance node (#182)" {
    // `late_board` has 4 empty cells, so its chance node has 8 branches of `0.9/4` and `0.1/4`
    var branches: [max_chance_branches]ChanceBranch = undefined;
    var count: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (late_board.board[r][c] != 0) continue;
            for (spawn_tiles) |spawn| {
                branches[count] = .{ .r = r, .c = c, .tile = spawn.value, .p = spawn.p };
                count += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 8), count);
    var dropped: [max_chance_branches]bool = @splat(false);
    const share = massCutMask(branches[0..count], 0.5, &dropped);
    // the node's total is 4.0, so the limit is 2.0: the four 4s (0.1 each) go first, then one 2 (0.9)
    // still fits at 1.3 and the second one would not (2.2 > 2.0)
    try std.testing.expect(share > 0);
    try std.testing.expect(share <= 0.5);
    try std.testing.expectApproxEqAbs(0.325, share, 1e-12);
    var kept_fours: usize = 0;
    var kept_twos: usize = 0;
    var dropped_twos: usize = 0;
    for (branches[0..count], 0..) |b, i| {
        if (dropped[i]) {
            if (b.tile == 4) continue;
            dropped_twos += 1;
            // the dropped 2 is the first one in board order: the tie-break of equal probabilities
            try std.testing.expectEqual(@as(usize, 0), i);
        } else if (b.tile == 4) kept_fours += 1 else kept_twos += 1;
    }
    // the whole `0.1` tail goes before any `0.9` one, and then exactly one `0.9` fits in the budget
    try std.testing.expectEqual(@as(usize, 0), kept_fours);
    try std.testing.expectEqual(@as(usize, 1), dropped_twos);
    try std.testing.expectEqual(@as(usize, 3), kept_twos);
    // the same cut really moves the searched value: the value leaves drop the whole 4 spawn
    var prng = std.Random.DefaultPrng.init(182);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var off_cache: ValueCache = .{};
    var off: Search = .{ .vfn = vfn, .cache = &off_cache, .ply = 1 };
    var cut_cache: ValueCache = .{};
    var cut: Search = .{ .vfn = vfn, .cache = &cut_cache, .mass_cutoff = 0.5, .ply = 1 };
    try std.testing.expect(off.chance(late_board, 1, 1) != cut.chance(late_board, 1, 1));
}

/// Modes that pick their own depth from the phase table.
pub const phase_modes = [_]Mode{ .phase_h1, .phase_h2, .phase_h3, .phase_h4, .phase_e3, .phase_e4, .top2_e1, .top2_mid3, .e4_rec, .m3rec, .phase_e3w, .phase_e4n, .phase_e34, .phase_e4w, .phase_e4f, .phase_e4c30, .phase_e4c3, .phase_e5n, .phase_e5, .phase_e4_3f, .phase_e4_3t, .phase_h5, .phase_h4f, .phase_h4c3, .phase_h4c30, .phase_h4w, .phase_h5n, .phase_h5z, .phase_h4b };

test "risk weight 0 is the plain expectation, bit for bit (#187)" {
    var prng = std.Random.DefaultPrng.init(187);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    // every existing phase row carries no risk weight, so the phase table is unchanged
    for ([_]Mode{ .deep, .deep3, .deep4, .deep3_recover, .deep_mass, .deep3_mass, .phase_h1, .phase_h2, .phase_h3, .phase_h4, .phase_h5, .phase_h4f, .phase_h4c3, .phase_h4c30 }) |mode| {
        try std.testing.expectEqual(@as(f64, 0), phaseDepth(mode, mid_board.board).risk_weight);
    }
    var plain_cache: ValueCache = .{};
    var plain: Search = .{ .vfn = vfn, .cache = &plain_cache, .ply = 2 };
    var zero_cache: ValueCache = .{};
    var zero: Search = .{ .vfn = vfn, .cache = &zero_cache, .ply = 2, .risk_weight = 0 };
    try std.testing.expectEqual(plain.value(mid_board, 2, 1), zero.value(mid_board, 2, 1));
    // and `chance` at weight 0 is the branch mean recomputed here in the old way, with no tail term
    const chance_value = zero.chance(mid_board, 2, 1);
    var total: f64 = 0;
    var mass: f64 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (mid_board.board[r][c] != 0) continue;
            for (spawn_tiles) |spawn| {
                var child = mid_board;
                child.board[r][c] = spawn.value;
                total += spawn.p * plain.value(child, 2, spawn.p);
                mass += spawn.p;
            }
        }
    }
    try std.testing.expectEqual(total / mass, chance_value);
    try std.testing.expectEqual(total / mass, riskScore(total / mass, &.{ 0, 1 }, &.{ 0.5, 0.5 }, 0));
    // the chosen move is the same as well, not just the value
    var off_stats: Stats = .{};
    var off_cache: ValueCache = .{};
    var default_stats: Stats = .{};
    var default_cache: ValueCache = .{};
    try std.testing.expectEqual(
        bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &default_stats, &default_cache, .{}),
        bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &off_stats, &off_cache, .{ .risk_weight = 0 }),
    );
}

test "risk weight 1 scores a chance node by its CVaR, below its mean (#187)" {
    var prng = std.Random.DefaultPrng.init(1870);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var mean_cache: ValueCache = .{};
    var mean: Search = .{ .vfn = vfn, .cache = &mean_cache, .ply = 2 };
    var cvar_cache: ValueCache = .{};
    var cvar: Search = .{ .vfn = vfn, .cache = &cvar_cache, .ply = 2, .risk_weight = 1 };
    const m = mean.value(mid_board, 2, 1);
    const c = cvar.value(mid_board, 2, 1);
    // the tail mean of a node never beats the node's mean, so CVaR-only scoring can only lower it
    try std.testing.expect(c <= m);
    try std.testing.expect(c < m);
    // per node: the CVaR of a spread node sits strictly below its mean, and equals it when flat
    const even = [_]f64{ 2, 2, 2 };
    const even_p = [_]f64{ 0.9, 0.05, 0.05 };
    try std.testing.expectEqual(@as(f64, 2), downsideRisk(&even, &even_p, risk_alpha));
    const spread = [_]f64{ 0, 10 };
    const spread_p = [_]f64{ 0.9, 0.1 };
    try std.testing.expect(downsideRisk(&spread, &spread_p, risk_alpha) < riskScore(1, &spread, &spread_p, 0));
}

test "risk weight picks the lower-variance move at equal expectation (#187)" {
    // two moves of the same expectation: `narrow` always scores 1, `wide` scores 0 nine times out of
    // ten and 10 on the 4 spawn, so its 90% branch is the whole lower tail
    const narrow_v = [_]f64{ 1, 1 };
    const narrow_p = [_]f64{ 0.9, 0.1 };
    const wide_v = [_]f64{ 0, 10 };
    const wide_p = [_]f64{ 0.9, 0.1 };
    var narrow_total: f64 = 0;
    for (narrow_v, narrow_p) |v, p| narrow_total += v * p;
    var wide_total: f64 = 0;
    for (wide_v, wide_p) |v, p| wide_total += v * p;
    try std.testing.expectApproxEqAbs(narrow_total, wide_total, 1e-12);
    // at weight 0 the two tie: the plain expectation cannot tell them apart
    const narrow_mean = narrow_total;
    const wide_mean = wide_total;
    try std.testing.expectEqual(narrow_mean, riskScore(narrow_mean, &narrow_v, &narrow_p, 0));
    try std.testing.expectApproxEqAbs(
        riskScore(narrow_mean, &narrow_v, &narrow_p, 0),
        riskScore(wide_mean, &wide_v, &wide_p, 0),
        1e-12,
    );
    // above 0 the wide move's tail (0) scores it below the flat one, which has no tail below its mean
    const narrow = riskScore(narrow_mean, &narrow_v, &narrow_p, 0.3);
    const wide = riskScore(wide_mean, &wide_v, &wide_p, 0.3);
    try std.testing.expect(narrow > wide);
    // the tail is the lowest `risk_alpha` of the mass: one of four equal branches is 25%
    const quartile_v = [_]f64{ 3, 1, 4, 2 };
    const quartile_p = [_]f64{ 0.25, 0.25, 0.25, 0.25 };
    try std.testing.expectEqual(@as(f64, 1), downsideRisk(&quartile_v, &quartile_p, risk_alpha));
}

test "phase_h1 equals deep once the board has 8 or more empty cells (#157)" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    // 13 empty cells: phase_h1 takes its 2-ply row, and so does phase_h3 (row boundary 10)
    const open: GameState = .{ .board = sample_board };
    var deep_stats: Stats = .{};
    var h1_stats: Stats = .{};
    var h3_stats: Stats = .{};
    const deep_move = bestMoveWithStats(&net, open, .deep, &deep_stats);
    const h1_move = bestMoveWithStats(&net, open, .phase_h1, &h1_stats);
    const h3_move = bestMoveWithStats(&net, open, .phase_h3, &h3_stats);
    try std.testing.expect(deep_move != null);
    try std.testing.expectEqual(deep_move, h1_move);
    try std.testing.expectEqual(deep_move, h3_move);
    // same ply and no cut: the same search, not just the same move
    try std.testing.expectEqual(deep_stats.leaves, h1_stats.leaves);
    try std.testing.expectEqual(deep_stats.leaves, h3_stats.leaves);
}

test "phase_h2 and phase_h3 equal deep3 on a board with 4 empty cells (#157)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    // 4 empty cells: both cut values keep every spawn branch that matters, so the moves agree
    var deep3_stats: Stats = .{};
    var h2_stats: Stats = .{};
    var h3_stats: Stats = .{};
    const deep3_move = bestMoveWithStats(&net, late_board, .deep3, &deep3_stats);
    const h2_move = bestMoveWithStats(&net, late_board, .phase_h2, &h2_stats);
    const h3_move = bestMoveWithStats(&net, late_board, .phase_h3, &h3_stats);
    try std.testing.expect(deep3_move != null);
    try std.testing.expectEqual(deep3_move, h2_move);
    try std.testing.expectEqual(deep3_move, h3_move);
}

test "spawn sampler is deterministic, bounded and full-width safe (#320)" {
    // four empty cells = eight branches, the same board order `chanceResult` builds
    var branches: [max_chance_branches]ChanceBranch = undefined;
    var count: usize = 0;
    for (0..2) |r| for (0..2) |c| for (spawn_tiles) |spawn| {
        branches[count] = .{ .r = r, .c = c, .tile = spawn.value, .p = spawn.p };
        count += 1;
    };
    const hash = ValueCache.keyOfPolicy(mid_board.board);

    // `keep` at the branch count, and above it, is the full-width search
    for ([_]usize{ count, count + 1, count + 10 }) |keep| {
        var dropped: [max_chance_branches]bool = @splat(false);
        sampleMask(branches[0..count], keep, default_sample_seed, hash, 4, &dropped);
        for (dropped[0..count]) |d| try std.testing.expect(!d);
    }

    // a finite sample keeps exactly `keep` branches, deterministically per seed and node
    for ([_]usize{ 1, 2, 3, 6 }) |keep| {
        var a: [max_chance_branches]bool = @splat(false);
        var b: [max_chance_branches]bool = @splat(false);
        sampleMask(branches[0..count], keep, 7, hash, 4, &a);
        sampleMask(branches[0..count], keep, 7, hash, 4, &b);
        var kept: usize = 0;
        for (a[0..count], b[0..count]) |x, y| {
            try std.testing.expectEqual(x, y);
            if (!x) kept += 1;
        }
        try std.testing.expectEqual(keep, kept);
    }

    // another seed samples another set (the 8-branch case has room to differ)
    var same: [max_chance_branches]bool = @splat(false);
    var other: [max_chance_branches]bool = @splat(false);
    sampleMask(branches[0..count], 2, 7, hash, 4, &same);
    sampleMask(branches[0..count], 2, 8, hash, 4, &other);
    try std.testing.expect(!std.mem.eql(bool, same[0..count], other[0..count]));

    // the mass cut's drops survive the sample
    var cut: [max_chance_branches]bool = @splat(false);
    cut[0] = true;
    sampleMask(branches[0..count], 1, 7, hash, 4, &cut);
    try std.testing.expect(cut[0]);
}

test "spawn sample above a node's width is the plain search (#320)" {
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    // a depth-1 chance node has no deeper chance node, so a sample at or above its branch count
    // (mid_board: 6 empties = 12 branches) must reproduce the unsampled value bit for bit
    var cache: ValueCache = .{};
    var plain: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff };
    var sampled: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff, .sample = 12 };
    const expected = plain.chance(mid_board, 1, 1);
    try std.testing.expectEqual(expected, sampled.chance(mid_board, 1, 1));
    // and exactly that width: one fewer branch is a different (sampled) node
    var narrower: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff, .sample = 11 };
    try std.testing.expect(narrower.chance(mid_board, 1, 1) != expected);
}

test "sample_min_depth 2 keeps the last spawn layer exact (#320)" {
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var cache: ValueCache = .{};
    var plain: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff };
    var sampled: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff, .sample = 2 };
    var last_full: Search = .{ .vfn = vfn, .cache = &cache, .ply = 1, .cutoff = deep3_cutoff, .sample = 2, .sample_min_depth = 2 };
    // a depth-1 chance node sits directly above the leaves; min depth 2 must leave it bit-identical
    const expected = plain.chance(mid_board, 1, 1);
    try std.testing.expectEqual(expected, last_full.chance(mid_board, 1, 1));
    try std.testing.expect(sampled.chance(mid_board, 1, 1) != expected);
    // a depth-2 chance node is inside the sample in both settings, but the layer below it is not
    try std.testing.expect(sampled.chance(mid_board, 2, 1) != plain.chance(mid_board, 2, 1));
    try std.testing.expect(last_full.chance(mid_board, 2, 1) != plain.chance(mid_board, 2, 1));
}

test "phase_e3 and phase_e4 keep 2-ply until 2 empty cells then deepen (#501)" {
    const mid = boardWithEmpties(3);
    const end = boardWithEmpties(2);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e3, mid).ply);
    try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_e3, end).ply);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e4, mid).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4, end).ply);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), phaseDepth(.phase_e3, end).cutoff, 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), phaseDepth(.phase_e4, end).cutoff, 1e-15);
}

test "phase_e3w, phase_e4n and phase_e34 split the endgame at their thresholds (#501)" {
    const three = boardWithEmpties(3);
    const two = boardWithEmpties(2);
    const one = boardWithEmpties(1);
    const four = boardWithEmpties(4);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e3w, four).ply);
    try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_e3w, three).ply);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e4n, two).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4n, one).ply);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e34, four).ply);
    try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_e34, three).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e34, two).ply);
}

test "phase_e4w widens the 4-ply band and phase_e4f drops the endgame cut (#501)" {
    const four = boardWithEmpties(4);
    const three = boardWithEmpties(3);
    const two = boardWithEmpties(2);
    const one = boardWithEmpties(1);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e4w, four).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4w, three).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4w, two).ply);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), phaseDepth(.phase_e4w, three).cutoff, 1e-15);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e4f, three).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4f, two).ply);
    try std.testing.expectApproxEqAbs(@as(f64, 0), phaseDepth(.phase_e4f, two).cutoff, 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.03), phaseDepth(.phase_e4c30, two).cutoff, 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.003), phaseDepth(.phase_e4c3, two).cutoff, 1e-15);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e4c30, three).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4c30, two).ply);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e5n, two).ply);
    try std.testing.expectEqual(@as(u8, 5), phaseDepth(.phase_e5n, one).ply);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e5n, three).ply);
    try std.testing.expectEqual(@as(u8, 5), phaseDepth(.phase_e5, two).ply);
    try std.testing.expectEqual(@as(u8, 2), phaseDepth(.phase_e5, three).ply);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), phaseDepth(.phase_e5n, one).cutoff, 1e-15);
}

test "phase_h4 leaves the earlier schedules alone (#171)" {
    // the phase table is shared, so adding a row must not move where the existing modes switch
    for (0..17) |empties| {
        const board = boardWithEmpties(empties);
        try std.testing.expectEqual(Depth{ .ply = 2, .cutoff = 0 }, phaseDepth(.deep, board));
        try std.testing.expectEqual(Depth{ .ply = 3, .cutoff = deep3_cutoff }, phaseDepth(.deep3, board));
        try std.testing.expectEqual(Depth{ .ply = 3, .cutoff = deep3_cutoff, .recover_cut_branches = true }, phaseDepth(.deep3_recover, board));
        const h1: Depth = if (empties >= 8) .{ .ply = 2, .cutoff = 0 } else .{ .ply = 3, .cutoff = deep3_cutoff };
        try std.testing.expectEqual(h1, phaseDepth(.phase_h1, board));
        const h2: Depth = if (empties >= 8)
            .{ .ply = 2, .cutoff = 0 }
        else if (empties >= 5)
            .{ .ply = 3, .cutoff = deep3_cutoff }
        else
            .{ .ply = 3, .cutoff = phase_tight_cutoff };
        try std.testing.expectEqual(h2, phaseDepth(.phase_h2, board));
        const h3: Depth = if (empties >= 10)
            .{ .ply = 2, .cutoff = 0 }
        else if (empties >= 6)
            .{ .ply = 3, .cutoff = deep3_cutoff }
        else
            .{ .ply = 3, .cutoff = phase_tight_cutoff };
        try std.testing.expectEqual(h3, phaseDepth(.phase_h3, board));
    }
}

test "phase_h4_mass is phase_h4 with the mass cut added (#433)" {
    // Same rows, same plies, same 1e-2 spawn cut: the mass cut is the only difference, so a screen
    // between the two modes measures the chance-mass pruning and nothing else.
    for (0..17) |empties| {
        const board = boardWithEmpties(empties);
        const h4 = phaseDepth(.phase_h4, board);
        const mass = phaseDepth(.phase_h4_mass, board);
        try std.testing.expectEqual(h4.ply, mass.ply);
        try std.testing.expectEqual(h4.cutoff, mass.cutoff);
        try std.testing.expectEqual(mass2_ply_cutoff, mass.mass_cutoff);
        try std.testing.expectEqual(@as(f64, 0), h4.mass_cutoff);
    }
    // and the two rows `phase_h4` matches are still the ones the shipped endgame uses
    const endgame = boardWithEmpties(1);
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_h4, endgame).ply);
    try std.testing.expectEqual(@as(u8, 3), phaseDepth(.phase_h4, boardWithEmpties(4)).ply);
}

test "value cache keeps one entry per board and search depth (#157)" {
    var prng = std.Random.DefaultPrng.init(8);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    const ply2: Depth = .{ .ply = 2, .cutoff = 0 };
    const ply3: Depth = .{ .ply = 3, .cutoff = deep3_cutoff };
    var cache: ValueCache = .{};
    var stats: Stats = .{};
    var scratch: Cache = .{};
    const plain = forwardLeaf(&net, sample_board, &scratch);
    // the leaf itself is depth-free, so both depths give the same number ...
    try std.testing.expectEqual(plain, cache.getValueAtDepth(vfn, sample_board, ply2, &stats));
    try std.testing.expectEqual(plain, cache.getValueAtDepth(vfn, sample_board, ply3, &stats));
    // ... but the 3-ply lookup is a separate entry: a miss, not a hit on the 2-ply value
    try std.testing.expectEqual(@as(u64, 2), stats.leaves);
    try std.testing.expectEqual(@as(u64, 0), stats.hits);
    _ = cache.getValueAtDepth(vfn, sample_board, ply3, &stats);
    try std.testing.expectEqual(@as(u64, 2), stats.leaves);
    try std.testing.expectEqual(@as(u64, 1), stats.hits);
}

test "greedy and chance moves are unchanged by the deep mode" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    // recorded on the pre-#69 code: both modes still route to pickMove / chanceMove
    // re-recorded at : the width change (64 -> 128) moves the random init, and with it the
    // directions this pin recorded on `mid_board` (was `.left` for both at 64/32).
    try std.testing.expectEqual(@as(?Direction, .up), bestMove(&net, mid_board, .greedy));
    try std.testing.expectEqual(@as(?Direction, .down), bestMove(&net, mid_board, .chance));
}

/// Full board without any legal move: the 2-ply search has nothing to score.
pub const dead_board: Board = .{
    .{ 2, 4, 2, 4 },
    .{ 4, 2, 4, 2 },
    .{ 2, 4, 2, 4 },
    .{ 4, 2, 4, 2 },
};

test "deep2 self-play picks the eval's 2-ply move, legally and deterministically (#158)" {
    var prng = std.Random.DefaultPrng.init(6);
    const net = Net.init(prng.random());
    var cache_a: ValueCache = .{};
    var cache_b: ValueCache = .{};
    try std.testing.expectEqual(@as(?Pick, null), pickSearch2Value(.{ .single = &net }, .{ .board = dead_board }, &cache_a, false));

    const first = pickSearch2Value(.{ .single = &net }, mid_board, &cache_a, false).?;
    const second = pickSearch2Value(.{ .single = &net }, mid_board, &cache_b, false).?;
    try std.testing.expectEqual(first.dir, second.dir);
    try std.testing.expectEqual(first.after, second.after);
    try std.testing.expectEqual(first.reward, second.reward);
    var moved = mid_board;
    try std.testing.expect(moved.slide(first.dir).changed);
    try std.testing.expectEqual(first.after, moved.board);
    // the self-play policy and the eval policy must look at the same tree, otherwise compares apples to oranges
    try std.testing.expectEqual(@as(?Direction, first.dir), bestMove(&net, mid_board, .deep));
}

/// Post-spawn board: the spawn left a 2 next to a 2, so the next move merges 4 points. A 1-ply value
/// function sees nothing of it, the 2-ply search does.
const post_spawn_board: Board = .{
    .{ 2, 2, 4, 8 },
    .{ 4, 8, 16, 32 },
    .{ 8, 16, 32, 64 },
    .{ 16, 32, 64, 128 },
};

test "search leaf reward can be omitted without changing intermediate or terminal rewards (#260)" {
    var zero_net = std.mem.zeroes(Net);
    const vfn: Value = .{ .single = &zero_net };
    var plain_cache: ValueCache = .{};
    var omit_cache: ValueCache = .{};
    var plain: Search = .{ .vfn = vfn, .cache = &plain_cache, .ply = 1 };
    var omit: Search = .{ .vfn = vfn, .cache = &omit_cache, .ply = 1, .omit_leaf_reward = true };
    const full: GameState = .{ .board = post_spawn_board };

    // At depth 1, the move's afterstate is the leaf: retain the old r + V(A), or use only V(A).
    try std.testing.expectApproxEqAbs(4 / reward_scale, plain.value(full, 1, 1), 1e-12);
    // #148: the shaped reward is the score delta plus the potential step, and the potential is the
    // empty-cell fraction, so a merge that frees a cell adds `shaping / cells`.
    {
        var before: Board = @splat(@splat(0));
        before[0][0] = 1;
        before[0][1] = 1;
        var after = before;
        after[0][0] = 2;
        after[0][1] = 0;
        // before: 14 empties, afterstate `after`: 15 empties, and the move leads to a spawn, so the
        // potential step is (15 - 1) / 16 - 14 / 16 = 0: a merge that frees one cell and then spawns
        // back into it is potential-neutral.
        try std.testing.expectApproxEqAbs(4 / reward_scale, rewardOf(4, before, after), 1e-12);
        try std.testing.expectApproxEqAbs(4 / reward_scale, rewardOf(4, before, before), 1e-12);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0), omit.value(full, 1, 1), 1e-12);

    // The top-level root uses the same convention rather than bypassing `Search.value`'s flag.
    var root_plain_cache: ValueCache = .{};
    var root_omit_cache: ValueCache = .{};
    var root_plain: Search = .{ .vfn = vfn, .cache = &root_plain_cache, .ply = 0 };
    var root_omit: Search = .{ .vfn = vfn, .cache = &root_omit_cache, .ply = 0, .omit_leaf_reward = true };
    const order = [_]Direction{ .up, .left, .down, .right };
    try std.testing.expectApproxEqAbs(4 / reward_scale, rootMove(&root_plain, full, order, null).value, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), rootMove(&root_omit, full, order, null).value, 1e-12);

    // A full-board chance node continues at the same depth instead of becoming a direct leaf. At the
    // following depth boundary only the last reward is omitted (the earlier reward remains); a
    // terminal board with no legal move is 0.
    const no_spawn = plain.chanceResult(full, 1, 1);
    try std.testing.expect(!no_spawn.direct_leaf);
    var full_plain_cache: ValueCache = .{};
    var full_omit_cache: ValueCache = .{};
    var full_plain: Search = .{ .vfn = vfn, .cache = &full_plain_cache, .ply = 2 };
    var full_omit: Search = .{ .vfn = vfn, .cache = &full_omit_cache, .ply = 2, .omit_leaf_reward = true };
    try std.testing.expect(full_plain.value(full, 2, 1) > full_omit.value(full, 2, 1));
    try std.testing.expectApproxEqAbs(8 / reward_scale, full_plain.value(full, 2, 1) - full_omit.value(full, 2, 1), 1e-12);
    const dead: GameState = .{ .board = dead_board };
    try std.testing.expectEqual(@as(f64, 0), full_plain.value(dead, 2, 1));
    try std.testing.expectEqual(@as(f64, 0), full_omit.value(dead, 2, 1));

    // At depth 3, cutoff=1 prunes every spawn at the first chance node. That direct leaf follows the
    // root move, so the candidate omits exactly that reward just as at a normal depth boundary.
    var cut_plain_cache: ValueCache = .{};
    var cut_omit_cache: ValueCache = .{};
    var cut_plain: Search = .{ .vfn = vfn, .cache = &cut_plain_cache, .ply = 3, .cutoff = 1 };
    var cut_omit: Search = .{ .vfn = vfn, .cache = &cut_omit_cache, .ply = 3, .cutoff = 1, .omit_leaf_reward = true };
    var cut_state = mid_board;
    cut_state.board[0][1] = 2; // give the open board one known merge while retaining its spawn holes
    var best_reward: f64 = 0;
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var moved = cut_state;
        const result = moved.slide(d);
        if (result.changed) best_reward = @max(best_reward, @as(f64, @floatFromInt(result.score_delta)) / reward_scale);
    }
    try std.testing.expect(best_reward > 0);
    try std.testing.expectApproxEqAbs(best_reward, cut_plain.value(cut_state, 3, 1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), cut_omit.value(cut_state, 3, 1), 1e-12);

    // The disabled option follows the identical search path and preserves the baseline move.
    const weights = try parse(@embedFile("nn_weights.bin"));
    var default_cache: ValueCache = .{};
    var explicit_off_cache: ValueCache = .{};
    var default_stats: Stats = .{};
    var explicit_off_stats: Stats = .{};
    const default_move = bestMoveWithCacheValueOpts(.{ .single = &weights }, mid_board, .deep, &default_stats, &default_cache, .{});
    const explicit_off_move = bestMoveWithCacheValueOpts(.{ .single = &weights }, mid_board, .deep, &explicit_off_stats, &explicit_off_cache, .{ .omit_leaf_reward = false });
    try std.testing.expectEqual(default_move, explicit_off_move);
}

test "search2 bootstraps from the post-spawn board, td1 from V of the next afterstate (#158)" {
    // zero net: V is 0 everywhere, so the td1 bootstrap cannot see a single future reward
    const net = std.mem.zeroes(Net);
    const next: Pick = .{ .dir = .left, .after = post_spawn_board, .reward = 0, .value = 0 };
    const spawned: GameState = .{ .board = post_spawn_board };
    const td1 = tdBootstrap(&net, next, spawned, .{ .target = .td1 }, null);
    const search2 = tdBootstrap(&net, next, spawned, .{ .target = .search2 }, null);
    try std.testing.expectEqual(@as(f64, 0), td1);
    // merging the 2s is 4 points / reward_scale, and the 2-ply search starts on this post-spawn board
    try std.testing.expect(search2 >= 4 / reward_scale);
    // same target on a board with no legal move stays 0: the bootstrap is the search of the given board
    const dead_spawned: GameState = .{ .board = dead_board };
    try std.testing.expectEqual(@as(f64, 0), tdBootstrap(&net, next, dead_spawned, .{ .target = .search2 }, null));
    // with the committed weights the two targets also differ on a midgame board
    const weights = try parse(@embedFile("nn_weights.bin"));
    const trained_next: Pick = .{ .dir = .left, .after = mid_board.board, .reward = 0, .value = valueOf(&weights, mid_board.board) };
    const boot1 = tdBootstrap(&weights, trained_next, mid_board, .{ .target = .td1 }, null);
    const boot2 = tdBootstrap(&weights, trained_next, mid_board, .{ .target = .search2 }, null);
    try std.testing.expectEqual(trained_next.value, boot1);
    try std.testing.expect(@abs(boot2 - boot1) > 1e-6);
}

test "search2 target does not double count the last reward (#158)" {
    // Constant value function (a bias only, every weight 0): every afterstate is worth `v`, so the
    // search collapses to the rewards it sums plus one `v` and the expected target is handwritten.
    // Local caches: the shared one is keyed by board alone, and this test brings its own net.
    var net = std.mem.zeroes(Net);
    const v: f64 = 0.25;
    net.b3 = v;
    const vfn: Value = .{ .single = &net };
    // `post_spawn_board` is full, so nothing spawns before its first move: left and right both merge
    // the 2s for 4 points, up and down do not change the board. That is r_t = 4 / reward_scale, and
    // the bootstrap must be that one reward plus V of the afterstate one move past it, r_t + V(A_{t+1}).
    const spawned: GameState = .{ .board = post_spawn_board };
    const r_t = 4 / reward_scale;
    var cache: ValueCache = .{};
    const boot = search2Value(vfn, spawned, &cache, false);
    try std.testing.expectApproxEqAbs(r_t + v, boot, 1e-12);
    // the target of the step is the pending reward in front of it, r_{t-1} + [r_t + V(A_{t+1})]
    const r_prev = 1 / reward_scale;
    try std.testing.expectApproxEqAbs(r_prev + (r_t + v), r_prev + boot, 1e-12);
    // the pre-fix bootstrap, `Search.value` at the same count, also sums one reward whose afterstate
    // the leaf's V already holds: `V(A_{t+1})` would count r_{t+1} twice. The excess is exactly that
    // extra reward, here the best second move, 8 points (the 4s of `post_spawn_board` merged).
    var old_cache: ValueCache = .{};
    var search: Search = .{ .vfn = vfn, .cache = &old_cache };
    const double_counted = search.value(spawned, search2_ply, 1);
    try std.testing.expectApproxEqAbs(8 / reward_scale, double_counted - boot, 1e-12);

    // zero rewards is the leaf: the best V one move away, with no reward added at it
    const weights = try parse(@embedFile("nn_weights.bin"));
    var weight_cache: ValueCache = .{};
    var boot_search: Search = .{ .vfn = .{ .single = &weights }, .cache = &weight_cache };
    const state: GameState = .{ .board = mid_board.board };
    var best_after: f64 = -std.math.inf(f64);
    for ([_]Direction{ .up, .left, .down, .right }) |d| {
        var moved = state;
        if (!moved.slide(d).changed) continue;
        best_after = @max(best_after, valueOf(&weights, moved.board));
    }
    // the assertion is about rewards, not bits: the max over four `valueOf` calls and the search's
    // own forward accumulate in different orders, so compare to 1e-12
    try std.testing.expectApproxEqAbs(best_after, boot_search.bootValue(state, 0, 1), 1e-12);
}

test "search2 target and deep2 pick price with the current weights, not the shared cache (#228)" {
    // A bias-only net is a constant value function, so a target is `search_best_reward + b3` and the
    // difference between two such nets is exactly the bias delta, whatever the board and the spawns.
    var old_net = std.mem.zeroes(Net);
    old_net.b3 = 0.25;
    var new_net = old_net;
    new_net.b3 = 0.5;
    const state: GameState = .{ .board = mid_board.board };

    // `t2`: both calls share one table on purpose. Before the second one answered from the leaves
    // `old_net` had priced, so `after - before` was 0 instead of the bias delta.
    var cache: ValueCache = .{};
    const before = search2Value(.{ .single = &old_net }, state, &cache, false);
    const after = search2Value(.{ .single = &new_net }, state, &cache, false);
    try std.testing.expectApproxEqAbs(0.25, after - before, 1e-12);

    // `p2`: the self-play pick walks the same path (`pickSearch2Value` -> `pickTeacherValue`) on the
    // thread-local table, and a warm table must not change the Pick it returns.
    const shared = sharedValueCache();
    shared.clear();
    const old_pick = pickSearch2Value(.{ .single = &old_net }, state, shared, false).?;
    const new_pick = pickSearch2Value(.{ .single = &new_net }, state, shared, false).?;
    shared.clear();
    const fresh_pick = pickSearch2Value(.{ .single = &new_net }, state, shared, false).?;
    try std.testing.expectEqual(fresh_pick.dir, new_pick.dir);
    try std.testing.expectEqual(fresh_pick.value, new_pick.value);
    try std.testing.expectApproxEqAbs(0.25, new_pick.value - old_pick.value, 1e-12);
}

/// Board hashes of the first `teacher_trace_moves` moves of a game under `opts`, spawned from one rng
/// exactly as the per-move trainer does. Equal traces = the same tiles in the same cells in the same
/// order, so equal spawn sequences.
pub const teacher_trace_moves = 6;

pub fn spawnTrace(net: *const Net, seed: u64, opts: Options) [teacher_trace_moves]u64 {
    var rng = std.Random.DefaultPrng.init(seed);
    const random = rng.random();
    var state = GameState.gameStart(random);
    var trace: [teacher_trace_moves]u64 = @splat(0);
    for (&trace) |*hash| {
        const pick = selfplayPick(.{ .single = net }, state, false, opts.selfplay, opts.teacher, opts.sym_leaf) orelse break;
        _ = state.move(pick.dir, random);
        hash.* = std.hash.Crc32.hash(std.mem.asBytes(&state.board));
    }
    return trace;
}

/// One game of `opts` from a copy of `net` with lr = 0, so the net (and with it the move the policy
/// picks) stays fixed: the game then depends only on the policy and the spawns.
pub fn frozenGame(net: *const Net, seed: u64, opts: Options) GameResult {
    var copy = net.*;
    var rng = std.Random.DefaultPrng.init(seed);
    return trainGameOpts(&copy, rng.random(), 0, null, opts) catch unreachable;
}

test "value cache returns the forward value and counts leaf evaluations" {
    var prng = std.Random.DefaultPrng.init(8);
    const net = Net.init(prng.random());
    var cache: ValueCache = .{};
    var stats: Stats = .{};
    var scratch: Cache = .{};
    const plain = forwardLeaf(&net, sample_board, &scratch);
    try std.testing.expectEqual(plain, cache.get(&net, sample_board, &stats));
    try std.testing.expectEqual(@as(u64, 1), stats.leaves);
    try std.testing.expectEqual(@as(u64, 0), stats.hits);
    try std.testing.expectEqual(plain, cache.get(&net, sample_board, &stats));
    try std.testing.expectEqual(@as(u64, 1), stats.leaves);
    try std.testing.expectEqual(@as(u64, 1), stats.hits);
}

test "value cache slot collision drops the entry, never returns a wrong value (#88)" {
    var prng = std.Random.DefaultPrng.init(8);
    const net = Net.init(prng.random());
    // deterministic pair of distinct boards (valid power-of-two tiles) sharing one cache slot; the
    // exponents are spread over all sixteen cells so the board pool covers the slot space, which
    // keeps the test independent of which key function the cache happens to use
    var boards: [1024]Board = undefined;
    for (&boards, 0..) |*board, i| {
        board.* = @splat(@splat(0));
        const bits: u64 = @as(u64, @intCast(i)) *% 0x9e3779b97f4a7c15;
        for (0..4) |r| for (0..4) |c| {
            const exponent: u6 = @truncate((bits >> @intCast((r * 4 + c) * 3)) & 0x7);
            board.*[r][c] = std.math.shl(core.Tile, 1, 1 + exponent);
        };
    }
    var pair: ?[2]Board = null;
    search: for (0..boards.len) |i| {
        for (i + 1..boards.len) |j| {
            const ka = ValueCache.keyOfDepth(boards[i], leaf_depth);
            const kb = ValueCache.keyOfDepth(boards[j], leaf_depth);
            if (ka != kb and (ka & (ValueCache.capacity - 1)) == (kb & (ValueCache.capacity - 1))) {
                pair = .{ boards[i], boards[j] };
                break :search;
            }
        }
    }
    try std.testing.expect(pair != null);
    const a_board = pair.?[0];
    const b_board = pair.?[1];
    var cache: ValueCache = .{};
    var stats: Stats = .{};
    var scratch: Cache = .{};
    const va = forwardLeaf(&net, a_board, &scratch);
    const vb = forwardLeaf(&net, b_board, &scratch);
    try std.testing.expectEqual(va, cache.get(&net, a_board, &stats));
    try std.testing.expectEqual(@as(u64, 1), stats.leaves);
    // the colliding slot must be treated as a miss: a fresh evaluation, never board a's value
    try std.testing.expectEqual(vb, cache.get(&net, b_board, &stats));
    try std.testing.expectEqual(@as(u64, 2), stats.leaves);
    // board a's entry was dropped by the collision and is recomputed correctly
    try std.testing.expectEqual(va, cache.get(&net, a_board, &stats));
    try std.testing.expectEqual(@as(u64, 3), stats.leaves);
}

test "death reward is the scaled -1 per move instead of the score delta (#101)" {
    var net = std.mem.zeroes(Net);
    const state = GameState{ .board = .{ .{ 2, 2, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } } };
    const scored = pickMove(&net, state, false).?;
    try std.testing.expectEqual(Direction.left, scored.dir);
    try std.testing.expectApproxEqAbs(@as(f64, 4) / reward_scale, scored.reward, 1e-12);
    const death = pickMove(&net, state, true).?;
    try std.testing.expectEqual(@as(f64, -1) / reward_scale, death.reward);
}

/// Mean and standard error live in `stats.zig` so the n-tuple runner and the shared eval row use
/// the same arithmetic.
pub const MeanErr = eval_stats.MeanErr;
pub const meanStderr = eval_stats.meanStderr;

/// Linear correlation of two equal-length samples; 0 when either is constant.
pub fn pearson(xs: []const f64, ys: []const f64) f64 {
    std.debug.assert(xs.len == ys.len);
    if (xs.len < 2) return 0;
    const n: f64 = @floatFromInt(xs.len);
    var sx: f64 = 0;
    var sy: f64 = 0;
    for (xs, ys) |x, y| {
        sx += x;
        sy += y;
    }
    const mx = sx / n;
    const my = sy / n;
    var cov: f64 = 0;
    var vx: f64 = 0;
    var vy: f64 = 0;
    for (xs, ys) |x, y| {
        const dx = x - mx;
        const dy = y - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if (vx == 0 or vy == 0) return 0;
    return cov / @sqrt(vx * vy);
}

test "pearson gives the linear correlation of two samples (#101)" {
    const xs = [_]f64{ 1, 2, 3, 4 };
    const ys = [_]f64{ 2, 4, 6, 8 };
    try std.testing.expectApproxEqAbs(@as(f64, 1), pearson(&xs, &ys), 1e-12);
    const down = [_]f64{ 8, 6, 4, 2 };
    try std.testing.expectApproxEqAbs(@as(f64, -1), pearson(&xs, &down), 1e-12);
    const steady = [_]f64{ 3, 3, 3, 3 };
    try std.testing.expectEqual(@as(f64, 0), pearson(&xs, &steady));
}

test "weight file header round trips" {
    var prng = std.Random.DefaultPrng.init(21);
    const net = Net.init(prng.random());
    const bytes = encode(&net);
    try std.testing.expectEqualStrings("2048-NN\x00", bytes[0..8]);
    const back = try parse(&bytes);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net), std.mem.asBytes(&back));
}

test "parse rejects bad magic" {
    var prng = std.Random.DefaultPrng.init(21);
    var bytes = encode(&Net.init(prng.random()));
    bytes[0] ^= 0xff;
    try std.testing.expectError(error.BadWeightMagic, parse(&bytes));
}

test "parse rejects wrong version" {
    var prng = std.Random.DefaultPrng.init(21);
    var bytes = encode(&Net.init(prng.random()));
    std.mem.writeInt(u32, bytes[8..12], 2, .little);
    try std.testing.expectError(error.UnsupportedWeightVersion, parse(&bytes));
}

test "parse rejects wrong endianness marker" {
    var prng = std.Random.DefaultPrng.init(21);
    var bytes = encode(&Net.init(prng.random()));
    std.mem.writeInt(u32, bytes[12..16], 0x04030201, .little);
    try std.testing.expectError(error.WrongWeightEndianness, parse(&bytes));
}

test "parse rejects wrong size" {
    var prng = std.Random.DefaultPrng.init(21);
    const bytes = encode(&Net.init(prng.random()));
    try std.testing.expectError(error.WrongWeightFileSize, parse(bytes[0 .. bytes.len - 1]));
    try std.testing.expectError(error.WrongWeightFileSize, parse(&bytes ++ [_]u8{0}));
}

test "embedded weights file parses" {
    _ = try parse(@embedFile("nn_weights.bin"));
}

test "quantized file is 48 B of header plus 2 B per weight (#170)" {
    // 37,057 = 256*128 + 128 + 32*128 + 32 + 32 + 1: the 128/32 shipped net of (18,561 at 64/32);
    // a corner-head build adds the corner table (34,816 entries).
    const mlp_weights: usize = 37_057;
    try std.testing.expectEqual(mlp_weights + corner_len, weight_count);
    try std.testing.expectEqual(weight_count * @sizeOf(i16), @sizeOf(QPayload));
    try std.testing.expectEqual(@as(usize, 48) + quant_header_len - 48, quant_header_len);
    try std.testing.expectEqual(quant_header_len + weight_count * @sizeOf(i16), quant_file_len);
    // the i16 payload indexes the same element offsets as `Net`'s fields
    for (quant_blocks, 0..) |block, b| {
        if (b > 0) try std.testing.expectEqual(quant_blocks[b - 1].offset + quant_blocks[b - 1].len, block.offset);
    }
}

test "encodeQuantized writes the int16 weight layout byte for byte (#302)" {
    var q = Quantized{};
    for (&q.steps, 0..) |*step, b| {
        const scale: f64 = @floatFromInt(@as(u32, 1) << @as(u5, @intCast(b)));
        step.* = 0.5 * scale;
    }
    q.a_steps = .{ 32, 64 };
    for (std.mem.bytesAsSlice(i16, std.mem.asBytes(&q.q)), 0..) |*value, i| {
        value.* = @intCast(@as(i32, @intCast(i % 2001)) - 1000);
    }

    const bytes = encodeQuantized(&q);
    // magic, version, endianness marker, one step per block (0.5 * 2^b), then a1/a2 (32, 64)
    var want: [quant_header_len]u8 = undefined;
    @memcpy(want[0..16], &[_]u8{
        '2', '0', '4', '8', '-', 'N', 'Q', '1',
        1,   0,   0,   0,   4,   3,   2,   1,
    });
    var at: usize = 16;
    for (0..quant_block_count) |b| {
        std.mem.writeInt(u32, want[at..][0..4], @bitCast(@as(f32, 0.5 * @as(f32, @floatFromInt(@as(u32, 1) << @as(u5, @intCast(b)))))), .little);
        at += 4;
    }
    for ([_]f32{ 32, 64 }) |step| {
        std.mem.writeInt(u32, want[at..][0..4], @bitCast(step), .little);
        at += 4;
    }
    try std.testing.expectEqualSlices(u8, &want, bytes[0..quant_header_len]);
    // the payload starts with -1000, then -999, as i16 little endian
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x18, 0xfc, 0x19, 0xfc, 0x1a, 0xfc, 0x1b, 0xfc }, bytes[quant_header_len..][0..8]);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings("054a3d63031d0c46de4901002ce8650a6571f94cff4bdbe3437b506048325709", &hex);
}

test "the f32 file is half the f64 block and round-trips every weight (#348)" {
    // every weight at 4 B instead of 8 B, plus the same 16 B header.
    try std.testing.expectEqual(weight_count * @sizeOf(f32) + 16, f32_file_len);
    // same header, half the payload: 16 + 4 B/weight here, 16 + 8 B/weight in `Net`.
    try std.testing.expectEqual(header_len + @sizeOf(Net), file_len);
    try std.testing.expectEqual(header_len + @sizeOf(Net32), f32_file_len);
    // 8 B per weight in `Net` become 4 B in `Net32`, so the payload halves exactly.
    try std.testing.expectEqual(header_len + @sizeOf(Net), 2 * (header_len + @sizeOf(Net32)) - header_len);

    const net = try parse(@embedFile("nn_weights.bin"));
    const narrowed = toF32(&net);
    const back = try decodeF32(&encodeF32(&narrowed));
    try std.testing.expectEqualSlices(
        f32,
        std.mem.bytesAsSlice(f32, std.mem.asBytes(&narrowed)),
        std.mem.bytesAsSlice(f32, std.mem.asBytes(&back)),
    );

    // Narrowing is the only loss: every weight is the f64 one rounded to f32.
    const wide_values = flatConst(&net);
    const narrow_values = std.mem.bytesAsSlice(f32, std.mem.asBytes(&back));
    try std.testing.expectEqual(wide_values.len, narrow_values.len);
    for (wide_values, narrow_values) |w, n| {
        try std.testing.expectEqual(@as(f32, @floatCast(w)), n);
    }
}

test "forwardF32 agrees with forward on every board of a game (#348)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    var prng = std.Random.DefaultPrng.init(9000);
    const rng = prng.random();
    var cache: Cache = .{};
    var worst: f64 = 0;
    var boards: usize = 0;
    for (0..2) |_| {
        var state = core.GameState.gameStart(rng);
        while (!state.isGameOver()) {
            const want = forward(&net, state.board, &cache);
            const got = forwardF32(&net32, state.board);
            // f32 sums 256 row additions and a 128-term dot; 1e-3 is 1e-4 of a typical value.
            worst = @max(worst, @abs(got - want));
            if (comptime width.simd) {
                // The f32x4 lanes keep separate partial sums, so the vector and scalar f32 paths
                // differ by rounding only.
                worst = @max(worst, @abs(forwardF32Impl(&net32, state.board, false) - got));
            }
            const dir = bestMoveValue(.{ .single = &net }, state, .greedy) orelse break;
            _ = state.move(dir, rng);
            boards += 1;
        }
    }
    try std.testing.expect(boards > 100);
    try std.testing.expect(worst < 1e-3);
}

test "the pair LUT leaf matches forwardLeafF32 on every board of a game (#422)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const table = try buildPairLut(arena.allocator(), &net32);
    var prng = std.Random.DefaultPrng.init(9001);
    const rng = prng.random();
    var cache: Cache = .{};
    var worst: f64 = 0;
    var boards: usize = 0;
    for (0..2) |_| {
        var state = core.GameState.gameStart(rng);
        while (!state.isGameOver()) {
            const want = forwardLeafF32(&net32, state.board, &cache);
            const got = forwardLeafF32PairLut(&net32, table, state.board);
            // The pair sums round differently from the 16-row sum, so this is the same f32-rounding
            // agreement `forwardLeafF32` keeps with `forwardF32`, not bit equality.
            worst = @max(worst, @abs(got - want));
            const dir = bestMoveValue(.{ .single = &net }, state, .greedy) orelse break;
            _ = state.move(dir, rng);
            boards += 1;
        }
    }
    try std.testing.expect(boards > 100);
    // Worst over the 5,610 boards of these two games: 1.335e-5 (`nn.test` run of 2026-12-10), which
    // is f32 rounding from summing 8 pair rows instead of 16 single rows, not a different function.
    try std.testing.expect(worst < 1e-4);
}

test "a pair LUT installed for one f32 net leaves another net's leaf alone" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    // A second net in the same process (what `pairw` holds): perturb a first-layer bias so its leaf
    // differs from the owner's. Without the owner check the LUT of `net32` would evaluate `other`
    // with the wrong first-layer weights and its value would silently jump.
    var other = net32;
    for (&other.w1) |*row| row[0] += 4.0;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const table = try buildPairLut(arena.allocator(), &net32);
    var board: Board = std.mem.zeroes(Board);
    board[0][0] = 1024;
    board[0][1] = 512;
    board[1][0] = 256;
    board[2][3] = 128;
    board[3][3] = 64;
    var cache: Cache = .{};
    const want = forwardLeafF32(&other, board, &cache);
    setPairLutTable(table, &net32);
    defer setPairLutTable(null, null);
    try std.testing.expectEqual(want, forwardLeafF32(&other, board, &cache));
    // The owner still reads its table (same function as before the owner check).
    try std.testing.expectEqual(forwardLeafF32PairLut(&net32, table, board), forwardLeafF32(&net32, board, &cache));
    // And the wrong table really would have moved the other net's leaf (the bug this guards).
    try std.testing.expect(@abs(forwardLeafF32PairLut(&other, table, board) - want) > 1e-3);
}

test "the pair LUT is one row per pair value (#422)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const table = try buildPairLut(arena.allocator(), &net32);
    try std.testing.expectEqual(pair_lut_floats, table.len);
    try std.testing.expectEqual(@as(usize, 8 * 256 * 128), pair_lut_floats);
    // Every entry is the sum of the two rows the pair value names.
    for (0..pair_lut_pairs) |pair| {
        for (0..pair_lut_len) |value| {
            const lo = 2 * pair * levels + (value & (levels - 1));
            const hi = (2 * pair + 1) * levels + (value >> 4);
            const row = table[(pair * pair_lut_len + value) * h1_size ..][0..h1_size];
            for (0..h1_size) |h| try std.testing.expectEqual(net32.w1[lo][h] + net32.w1[hi][h], row[h]);
        }
    }
}

test "forwardLeafF32 agrees with forwardF32 on every board of a game" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const net32 = toF32(&net);
    var prng = std.Random.DefaultPrng.init(9000);
    const rng = prng.random();
    var cache: Cache = .{};
    var worst: f64 = 0;
    var boards: usize = 0;
    for (0..2) |_| {
        var state = core.GameState.gameStart(rng);
        while (!state.isGameOver()) {
            const want = forwardF32(&net32, state.board);
            const got = forwardLeafF32(&net32, state.board, &cache);
            // The leaf reassociates (four accumulators, chunked first layer), so it matches to
            // f32 rounding rather than bit-for-bit: 1e-3 stays 1e-4 of a typical value.
            worst = @max(worst, @abs(got - want));
            const dir = bestMoveValue(.{ .single = &net }, state, .greedy) orelse break;
            _ = state.move(dir, rng);
            boards += 1;
        }
    }
    try std.testing.expect(boards > 100);
    try std.testing.expect(worst < 1e-3);
}

test "quantized round trip keeps every weight within its block step (#170)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const q = quantize(&net);
    const back = try parseQuantized(&encodeQuantized(&q));
    var requantized: Net = undefined;
    dequantize(&back, &requantized);

    const before = flatConst(&net);
    const after = flatConst(&requantized);
    for (quant_blocks, 0..) |block, b| {
        // the step the block was quantized with, recomputed from the f32 weights it came from
        const step = blockStep(before[block.offset..][0..block.len]);
        try std.testing.expectApproxEqRel(step, back.steps[b], 1e-6);
        for (block.offset..block.offset + block.len) |i| {
            const delta = @abs(before[i] - after[i]);
            try std.testing.expect(delta <= step); // max|w| / 32767: the contract of the format
            // what round actually costs. The step is taken from the f32 weights, so the observed
            // ratio reaches 0.5003 x step; the slack is f32 round-off, not a broken contract.
            try std.testing.expect(delta <= step / 2 + step * 1e-3);
        }
    }
    // the activation steps are real steps, not the zero default
    try std.testing.expect(back.a_steps[0] > 0 and back.a_steps[1] > 0);
}

test "quantized inference of a constant net matches the f32 net within 1e-2 (#170)" {
    var net = std.mem.zeroes(Net);
    for (&net.w1, 0..) |*row, r| for (row, 0..) |*w, i| {
        w.* = @as(f64, @floatFromInt((r * 7 + i * 3) % 11)) * 0.01 - 0.05;
    };
    for (&net.b1, 0..) |*b, i| b.* = @as(f64, @floatFromInt(i % 5)) * 0.02 - 0.04;
    for (&net.w2, 0..) |*row, j| for (row, 0..) |*w, i| {
        w.* = @as(f64, @floatFromInt((j * 5 + i) % 7)) * 0.02 - 0.06;
    };
    for (&net.b2, 0..) |*b, j| b.* = @as(f64, @floatFromInt(j % 3)) * 0.03;
    for (&net.w3, 0..) |*w, j| w.* = @as(f64, @floatFromInt(j % 4)) * 0.05 - 0.07;
    net.b3 = 0.25;
    const q = quantize(&net);

    const empty: Board = @splat(@splat(0));
    var cache: Cache = .{};
    try std.testing.expectApproxEqAbs(forward(&net, empty, &cache), forwardQuantized(&q, empty), 1e-2);

    var board: Board = @splat(@splat(0));
    board[0][0] = 2;
    board[0][1] = 4;
    board[1][0] = 8;
    board[2][2] = 256;
    board[3][3] = 1024;
    try std.testing.expectApproxEqAbs(forward(&net, board, &cache), forwardQuantized(&q, board), 1e-2);
}

test "parseQuantized rejects a foreign magic, another version and a short file (#170)" {
    var prng = std.Random.DefaultPrng.init(7);
    const q = quantize(&Net.init(prng.random()));
    const full = encodeQuantized(&q);

    var bytes = full;
    bytes[0] ^= 0xff;
    try std.testing.expectError(error.BadQuantMagic, parseQuantized(&bytes));

    bytes = full;
    std.mem.writeInt(u32, bytes[8..12], quant_version + 1, .little);
    try std.testing.expectError(error.UnsupportedQuantVersion, parseQuantized(&bytes));

    bytes = full;
    std.mem.writeInt(u32, bytes[12..16], 0x04030201, .little);
    try std.testing.expectError(error.WrongQuantEndianness, parseQuantized(&bytes));

    try std.testing.expectError(error.WrongQuantFileSize, parseQuantized(full[0 .. quant_file_len - 1]));
    // the f32 weights are not a quantized file: the length alone rules them out
    try std.testing.expectError(error.WrongQuantFileSize, parseQuantized(@embedFile("nn_weights.bin")));
}

test "emptyBucket splits empty-cell counts into 0..3, 4..7, 8+" {
    try std.testing.expectEqual(@as(usize, 0), emptyBucket(0));
    try std.testing.expectEqual(@as(usize, 0), emptyBucket(3));
    try std.testing.expectEqual(@as(usize, 1), emptyBucket(4));
    try std.testing.expectEqual(@as(usize, 1), emptyBucket(7));
    try std.testing.expectEqual(@as(usize, 2), emptyBucket(8));
    try std.testing.expectEqual(@as(usize, 2), emptyBucket(16));
}

test "distBucket splits moves left into last 10, 11..30, earlier" {
    try std.testing.expectEqual(@as(usize, 0), distBucket(0));
    try std.testing.expectEqual(@as(usize, 0), distBucket(9));
    try std.testing.expectEqual(@as(usize, 1), distBucket(10));
    try std.testing.expectEqual(@as(usize, 1), distBucket(29));
    try std.testing.expectEqual(@as(usize, 2), distBucket(30));
    try std.testing.expectEqual(@as(usize, 2), distBucket(500));
}

test "Diag.add accumulates count, abs error and signed drop per bucket" {
    var diag: Diag = .{};
    diag.add(2, 5, 0.5, -0.25);
    diag.add(3, 7, 0.25, 0.25);
    diag.add(9, 5, 1.0, 0);
    const near = diag.stats[0][0];
    try std.testing.expectEqual(@as(u64, 2), near.count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), near.abs_err, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), near.drop, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), diag.stats[2][0].count);
    try std.testing.expectEqual(@as(u64, 0), diag.stats[1][1].count);
}

test "Diag push and finish bucket each step by moves to game over" {
    var diag: Diag = .{};
    // 35 steps in one game: step i has 34 - i moves left
    for (0..35) |_| diag.push(boardWithEmpties(0), 1.0, 0);
    diag.finish();
    try std.testing.expectEqual(@as(u64, 10), diag.stats[0][0].count);
    try std.testing.expectEqual(@as(u64, 20), diag.stats[0][1].count);
    try std.testing.expectEqual(@as(u64, 5), diag.stats[0][2].count);
    try std.testing.expectApproxEqAbs(@as(f64, 35), diag.stats[0][0].abs_err + diag.stats[0][1].abs_err + diag.stats[0][2].abs_err, 1e-12);
}

test "learningPhaseOf separates opening middle and terminal by max tile only" {
    var board: Board = @splat(@splat(0));
    board[0][0] = 2;
    try std.testing.expectEqual(LearningPhase.opening, learningPhaseOf(board));
    board[0][0] = 1024;
    try std.testing.expectEqual(LearningPhase.middle, learningPhaseOf(board));
    board[0][0] = 4096;
    try std.testing.expectEqual(LearningPhase.middle, learningPhaseOf(board));
    board[0][0] = 8192;
    try std.testing.expectEqual(LearningPhase.terminal, learningPhaseOf(board));
    board[0][0] = 65536;
    try std.testing.expectEqual(LearningPhase.terminal, learningPhaseOf(board));
}

test "phase probe reports zero policy disagreement for identical values" {
    const net = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(net);
    net.* = std.mem.zeroes(Net);
    const spawns = try std.testing.allocator.alloc(Spawn, 20_000);
    defer std.testing.allocator.free(spawns);
    var tape = Tape.initRecord(spawns);
    var rng = std.Random.DefaultPrng.init(4);
    var phase: PhaseAgreement = .{};
    _ = playTapedPhaseProbeValueOpts(
        .{ .single = net },
        .{ .single = net },
        rng.random(),
        .greedy,
        &tape,
        .{},
        &phase,
    );
    for (0..learning_phase_count) |i| {
        try std.testing.expectEqual(@as(u64, 0), phase.disagree[i]);
    }
    try std.testing.expect(phase.compared[0] > 0);
}

test "tileBucket splits the max tile into <=256, 512, 1024, 2048, 4096 and 8192+" {
    try std.testing.expectEqual(@as(usize, 0), tileBucket(0));
    try std.testing.expectEqual(@as(usize, 0), tileBucket(256));
    try std.testing.expectEqual(@as(usize, 1), tileBucket(512));
    try std.testing.expectEqual(@as(usize, 2), tileBucket(1024));
    try std.testing.expectEqual(@as(usize, 3), tileBucket(2048));
    try std.testing.expectEqual(@as(usize, 4), tileBucket(4096));
    try std.testing.expectEqual(@as(usize, 5), tileBucket(8192));
    try std.testing.expectEqual(@as(usize, 5), tileBucket(65536));
}

test "Diag tile table counts steps and |err| per max tile bucket" {
    var diag: Diag = .{};
    var small: Board = @splat(@splat(0));
    small[0][0] = 256;
    var mid: Board = @splat(@splat(0));
    mid[3][2] = 4096;
    var deep: Board = @splat(@splat(0));
    deep[1][1] = 8192;
    // hand-computed: two steps at 256 (errors 0.5 + 0.25), one at 4096 (1.0), three at 8192+ (0.1 + 0.2 + 0.3)
    diag.push(small, 0.5, 0);
    diag.push(small, 0.25, 0);
    diag.push(mid, 1.0, 0);
    diag.push(deep, 0.1, 0);
    diag.push(deep, 0.2, 0);
    diag.push(deep, 0.3, 0);
    try std.testing.expectEqual(@as(u64, 2), diag.tiles[0].count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), diag.tiles[0].abs_err, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), diag.tiles[3].count);
    try std.testing.expectEqual(@as(u64, 1), diag.tiles[4].count);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), diag.tiles[4].abs_err, 1e-12);
    try std.testing.expectEqual(@as(u64, 3), diag.tiles[5].count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), diag.tiles[5].abs_err, 1e-12);
    // the empty-cell table still sees the same six steps (15 empties each, no finish yet)
    try std.testing.expectEqual(@as(u64, 0), diag.stats[2][0].count);
    diag.finish();
    try std.testing.expectEqual(@as(u64, 6), diag.stats[2][0].count);
}

test "Dump keeps only afterstates at or above dump_min_tile" {
    var dump: Dump = .{};
    var shallow: Board = @splat(@splat(0));
    shallow[0][0] = 2048;
    var deep: Board = @splat(@splat(0));
    deep[2][1] = dump_min_tile;
    dump.offer(shallow, 0);
    try std.testing.expectEqual(@as(usize, 0), dump.len);
    dump.offer(deep, 0);
    try std.testing.expectEqual(@as(usize, 1), dump.len);
    try std.testing.expectEqual(deep, dump.boardAt(0));
}

test "risk Dump accepts reachable low-space 2048 4096 and 8192 checkpoints" {
    var dump: Dump = .{};
    var spacious: Board = @splat(@splat(0));
    spacious[0][0] = 2048;
    dump.offerRisk(spacious, 0);
    try std.testing.expectEqual(@as(usize, 0), dump.len);

    var tight_2048: Board = @splat(@splat(2));
    tight_2048[0][0] = 2048;
    tight_2048[3][3] = 0;
    dump.offerRisk(tight_2048, 0);
    var tight_4096 = tight_2048;
    tight_4096[0][0] = 4096;
    tight_4096[0][1] = 2048;
    dump.offerRisk(tight_4096, 0);
    var tight_8192 = tight_4096;
    tight_8192[0][0] = 8192;
    tight_8192[0][1] = 4096;
    dump.offerRisk(tight_8192, 0);

    try std.testing.expectEqual(@as(usize, 3), dump.len);
    try std.testing.expectEqual([_]usize{ 1, 1, 1 }, dump.risk_counts);
    try std.testing.expectEqual(@as(?usize, 0), riskBucket(tight_2048));
    try std.testing.expectEqual(@as(?usize, 1), riskBucket(tight_4096));
    try std.testing.expectEqual(@as(?usize, 2), riskBucket(tight_8192));

    var seen: [risk_bucket_count]bool = undefined;
    @memset(&seen, false);
    var prng = std.Random.DefaultPrng.init(392);
    for (0..128) |_| {
        const board = dump.drawRisk(prng.random(), null);
        seen[riskBucket(board).?] = true;
    }
    try std.testing.expectEqual([_]bool{ true, true, true }, seen);
}

/// A board with `empties` empty cells and `max` in the last cell, for the shallow-class tests.
fn shallowFixture(empties: usize, max: core.Tile) Board {
    var board: Board = @splat(@splat(2));
    for (0..empties) |cell| board[cell / core.BoardSize][cell % core.BoardSize] = 0;
    board[core.BoardSize - 1][core.BoardSize - 1] = max;
    return board;
}

test "the mid pool keeps the first boards at the cap and samples the run with the reservoir (#413)" {
    const feed = struct {
        /// `count` boards of the mid band: `first` while the cap has room, then the cycling `late`
        /// boards, which is what a real recording does (the band keeps producing boards past the cap).
        fn run(buffer: *Dump, count: usize, first: Board) void {
            for (0..count) |i| {
                if (i < mid_cap) {
                    buffer.offerShallow(first, 0);
                } else {
                    // overwrite occupied cells, so the board stays in the mid band (7 empties)
                    var late = first;
                    late[3][0] = @as(core.Tile, 4) << @intCast(i % 4);
                    late[3][1] = @as(core.Tile, 4) << @intCast((i / 4) % 4);
                    buffer.offerShallow(late, 0);
                }
            }
        }
    };
    const opening = shallowFixture(7, 2048);
    try std.testing.expect(isMidStart(opening));
    const offers = 5 * mid_cap;

    // ~1.2 MB each, so the buffers live on the heap rather than in this test's frame
    const capped = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(capped);
    capped.* = .{};
    const sampled = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(sampled);
    sampled.* = .{};

    pool_reservoir = false;
    defer pool_reservoir = false;
    feed.run(capped, offers, opening);
    try std.testing.expectEqual(mid_cap, capped.mid_count);
    try std.testing.expectEqual(@as(u64, 0), capped.mid_trace.replaced);
    // the pool froze where the cap filled: the last position it changed was the cap's own board
    try std.testing.expectEqual(@as(u64, mid_cap - 1), capped.mid_trace.last_seen);
    try std.testing.expectEqual(@as(u64, offers - mid_cap), capped.mid_dropped);
    var late_kept: usize = 0;
    for (capped.mid_entries[0..capped.mid_count]) |entry| {
        if (!std.mem.eql(u8, &entry, &encodeBoard(opening))) late_kept += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), late_kept);

    pool_reservoir = true;
    feed.run(sampled, offers, opening);
    try std.testing.expectEqual(mid_cap, sampled.mid_count);
    try std.testing.expect(sampled.mid_trace.replaced > 0);
    // the pool kept changing to the end of the recording instead of freezing at the cap
    try std.testing.expectEqual(@as(u64, offers - 1), sampled.mid_trace.last_seen);
    late_kept = 0;
    for (sampled.mid_entries[0..sampled.mid_count]) |entry| {
        if (!std.mem.eql(u8, &entry, &encodeBoard(opening))) late_kept += 1;
    }
    // Boards from past the cap reach the pool. A given board always maps to the same slot, so the 16
    // cycling boards can only take 16 slots — which is the point: the decision is the board's, not the
    // order it arrived in.
    try std.testing.expect(late_kept > 0 and late_kept <= 16);

    // the same recording reproduces the same pool, which is what lets a seed mean something
    const first_bytes = try std.testing.allocator.dupe(u8, std.mem.sliceAsBytes(sampled.mid_entries[0..sampled.mid_count]));
    defer std.testing.allocator.free(first_bytes);
    sampled.* = .{};
    feed.run(sampled, offers, opening);
    try std.testing.expectEqualSlices(u8, first_bytes, std.mem.sliceAsBytes(sampled.mid_entries[0..sampled.mid_count]));

    // a pool that never fills is bit-identical with the option on or off
    const short_on = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(short_on);
    short_on.* = .{};
    feed.run(short_on, 8, opening);
    pool_reservoir = false;
    const short_off = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(short_off);
    short_off.* = .{};
    feed.run(short_off, 8, opening);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(short_on.mid_entries[0..short_on.mid_count]), std.mem.sliceAsBytes(short_off.mid_entries[0..short_off.mid_count]));
}

test "the risk reservoir points every bucket slot at its own entry (#413)" {
    pool_reservoir = true;
    defer pool_reservoir = false;
    const buffer = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(buffer);
    buffer.* = .{};
    // 5 empties and max tile 4096: the middle bucket, and distinct boards once the cap is past
    for (0..risk_bucket_cap + 500) |i| {
        var board: Board = @splat(@splat(2));
        board[3][0] = 0;
        board[3][1] = 0;
        board[3][2] = 0;
        board[3][3] = 0;
        board[2][3] = 0;
        board[0][0] = 4096;
        board[1][2] = @as(core.Tile, 2) << @intCast(i % 10);
        buffer.offerRisk(board, 0);
    }
    try std.testing.expectEqual(risk_bucket_cap, buffer.risk_counts[1]);
    try std.testing.expect(buffer.risk_trace[1].replaced > 0);
    try std.testing.expectEqual(@as(u64, 0), buffer.risk_trace[0].seen);
    // every slot of the bucket holds a board of that bucket, and no two slots share an entry
    var taken: [risk_bucket_cap]bool = @splat(false);
    for (buffer.risk_entry[1][0..risk_bucket_cap]) |entry| {
        try std.testing.expect(!taken[entry]);
        taken[entry] = true;
        try std.testing.expectEqual(@as(?usize, 1), riskBucket(buffer.boardAt(entry)));
    }
    // the trailer is built by re-bucketing the entries, so it has to agree with the replaced pool
    try std.testing.expectEqual(@as(u32, risk_bucket_cap), buffer.entryBuckets()[1]);
}

test "shallow class is max tile 512..1024 with 9..=13 empties" {
    try std.testing.expect(isShallowStart(shallowFixture(12, 512)));
    try std.testing.expect(isShallowStart(shallowFixture(9, 1024)));
    try std.testing.expect(isShallowStart(shallowFixture(13, 1024)));
    try std.testing.expect(!isShallowStart(shallowFixture(8, 1024)));
    try std.testing.expect(!isShallowStart(shallowFixture(14, 1024)));
    try std.testing.expect(!isShallowStart(shallowFixture(12, 2048)));
    try std.testing.expect(!isShallowStart(shallowFixture(12, 256)));
    var opening_rng = std.Random.DefaultPrng.init(1);
    try std.testing.expect(!isShallowStart(GameState.gameStart(opening_rng.random()).board));
}

test "shallow Dump draws only its own class and stays disjoint from the risk pool" {
    var dump: Dump = .{};
    var risk_board: Board = @splat(@splat(2));
    risk_board[0][0] = 2048;
    risk_board[core.BoardSize - 1][core.BoardSize - 1] = 0;
    const shallow_board = shallowFixture(12, 1024);
    dump.offerRisk(risk_board, 0);
    dump.offerShallow(shallow_board, 0);
    dump.offerShallow(risk_board, 0);
    try std.testing.expectEqual(@as(usize, 1), dump.shallow_count);
    try std.testing.expectEqual([_]usize{ 1, 0, 0 }, dump.risk_counts);

    var prng = std.Random.DefaultPrng.init(4100);
    for (0..64) |_| {
        const drawn = dump.drawShallow(prng.random(), null);
        try std.testing.expect(isShallowStart(drawn));
        try std.testing.expectEqual(shallow_board, drawn);
    }
    for (0..64) |_| try std.testing.expectEqual(risk_board, dump.drawRisk(prng.random(), null));
    try std.testing.expectEqual(@as(u64, 128), dump.draws.load(.monotonic));
}

test "shallow pool round trips in its own file and rejects the risk dump" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/shallow.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);
    const risk_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/risk.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(risk_path);

    var dump: Dump = .{};
    const a = shallowFixture(12, 512);
    const b = shallowFixture(9, 1024);
    dump.offerShallow(a, 0);
    dump.offerShallow(b, 0);
    var risk_board: Board = @splat(@splat(2));
    risk_board[0][0] = 4096;
    risk_board[core.BoardSize - 1][core.BoardSize - 1] = 0;
    dump.offerRisk(risk_board, 0);
    try std.testing.expectEqual(@as(usize, 2), dump.shallow_count);
    try std.testing.expectEqual(@as(usize, 1), dump.len);
    try dump.saveShallow(io, std.testing.allocator, path);
    try dump.save(io, std.testing.allocator, risk_path);

    var loaded: Dump = .{};
    try loaded.loadShallow(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(usize, 2), loaded.shallow_count);
    try std.testing.expectEqual(a, decodeBoard(&loaded.shallow_entries[0]));
    try std.testing.expectEqual(b, decodeBoard(&loaded.shallow_entries[1]));
    // The risk pool is untouched by the shallow file: it still parses as its own buffer.
    var risk_loaded: Dump = .{};
    try risk_loaded.load(io, std.testing.allocator, risk_path);
    try std.testing.expectEqual(@as(usize, 1), risk_loaded.len);
    try std.testing.expectEqual([_]usize{ 0, 1, 0 }, risk_loaded.risk_counts);
    try std.testing.expectError(error.BadDumpMagic, loaded.loadShallow(io, std.testing.allocator, risk_path));
}

test "mid class is max tile 512..2048 with 7..=8 empties and never overlaps shallow" {
    try std.testing.expect(isMidStart(shallowFixture(7, 512)));
    try std.testing.expect(isMidStart(shallowFixture(8, 1024)));
    try std.testing.expect(isMidStart(shallowFixture(8, 2048)));
    try std.testing.expect(!isMidStart(shallowFixture(6, 1024)));
    try std.testing.expect(!isMidStart(shallowFixture(9, 1024)));
    try std.testing.expect(!isMidStart(shallowFixture(8, 4096)));
    try std.testing.expect(!isMidStart(shallowFixture(8, 256)));
    for (0..16) |empties| {
        const board = shallowFixture(empties, 1024);
        try std.testing.expect(!(isMidStart(board) and isShallowStart(board)));
    }
}

test "mid checkpoints get their own slots and mix into the shallow draw" {
    var dump: Dump = .{};
    const shallow_board = shallowFixture(12, 1024);
    const deeper_board = shallowFixture(8, 2048);
    dump.offerShallow(shallow_board, 0);
    dump.offerShallow(deeper_board, 0);
    try std.testing.expectEqual(@as(usize, 1), dump.shallow_count);
    try std.testing.expectEqual(@as(usize, 1), dump.mid_count);
    try std.testing.expectEqual(deeper_board, decodeBoard(&dump.mid_entries[0]));

    var prng = std.Random.DefaultPrng.init(4200);
    var shallow_hits: usize = 0;
    var mid_hits: usize = 0;
    for (0..64) |_| {
        const drawn = dump.drawShallow(prng.random(), null);
        if (isMidStart(drawn)) mid_hits += 1 else shallow_hits += 1;
        try std.testing.expect(isMidStart(drawn) or isShallowStart(drawn));
    }
    try std.testing.expect(shallow_hits > 0 and mid_hits > 0);
    try std.testing.expectEqual(@as(u64, 64), dump.draws.load(.monotonic));
}

test "shallow file round trips both halves and still reads a shallow-only file" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/both.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);
    const old_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/old.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(old_path);

    var dump: Dump = .{};
    const a = shallowFixture(12, 512);
    const b = shallowFixture(8, 2048);
    dump.offerShallow(a, 0);
    dump.offerShallow(b, 0);
    try dump.saveShallow(io, std.testing.allocator, path);

    var loaded: Dump = .{};
    try loaded.loadShallow(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(usize, 1), loaded.shallow_count);
    try std.testing.expectEqual(@as(usize, 1), loaded.mid_count);
    try std.testing.expectEqual(a, decodeBoard(&loaded.shallow_entries[0]));
    try std.testing.expectEqual(b, decodeBoard(&loaded.mid_entries[0]));

    // A file written before the deeper half existed still loads, with no mid entries.
    var shallow_only: Dump = .{};
    shallow_only.offerShallow(a, 0);
    var old_bytes: [dump_header_len + dump_entry_len]u8 = undefined;
    var w = blob.Writer.init(&old_bytes);
    w.raw(shallow_magic);
    w.writeU32(1);
    w.raw(std.mem.sliceAsBytes(shallow_only.shallow_entries[0..1]));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = old_path, .data = &old_bytes });
    var old_loaded: Dump = .{};
    try old_loaded.loadShallow(io, std.testing.allocator, old_path);
    try std.testing.expectEqual(@as(usize, 1), old_loaded.shallow_count);
    try std.testing.expectEqual(@as(usize, 0), old_loaded.mid_count);
}

test "shallow starts are opt-in and the off path keeps the rng stream" {
    var buffer: Dump = .{};
    buffer.offerShallow(shallowFixture(12, 1024), 0);
    const plain: Options = .{};
    const off: Options = .{ .shallow_dump = &buffer };
    const on: Options = .{ .shallow_dump = &buffer, .shallow_percent = 100 };

    var base = std.Random.DefaultPrng.init(77);
    var disabled = std.Random.DefaultPrng.init(77);
    var shallow_rng = std.Random.DefaultPrng.init(77);
    for (0..32) |_| {
        const expected = trainingStartState(base.random(), plain, null);
        const dropped = trainingStartState(disabled.random(), off, null);
        try std.testing.expectEqual(expected.board, dropped.board);
        try std.testing.expectEqual(expected.score, dropped.score);
        // One spawn never raises the max tile, so a shallow start stays below 2048 but is not an opening.
        const started = trainingStartState(shallow_rng.random(), on, null);
        const max = core.maxTile(started.board);
        try std.testing.expect(max >= 512 and max < 2048);
    }
}

test "mixed starts split one draw into risk then shallow then opening" {
    var buffer: Dump = .{};
    var risk_board: Board = @splat(@splat(2));
    risk_board[0][0] = 2048;
    risk_board[core.BoardSize - 1][core.BoardSize - 1] = 0;
    buffer.offerRisk(risk_board, 0);
    buffer.offerShallow(shallowFixture(12, 1024), 0);
    const opts: Options = .{ .dump = &buffer, .risk_restart = true, .restart_percent = 40, .shallow_dump = &buffer, .shallow_percent = 20 };
    const games = 4000;
    var risk: usize = 0;
    var shallow: usize = 0;
    var opening: usize = 0;
    var prng = std.Random.DefaultPrng.init(4242);
    for (0..games) |_| {
        const max = core.maxTile(trainingStartState(prng.random(), opts, null).board);
        if (max >= 2048) {
            risk += 1;
        } else if (max >= 512) {
            shallow += 1;
        } else {
            opening += 1;
        }
    }
    try std.testing.expectEqual(games, risk + shallow + opening);
    // 40 / 20 / 40 percent of 4000 draws; allow +-3 games of binomial noise.
    try std.testing.expect(@abs(@as(i64, @intCast(risk)) - 1600) < 120);
    try std.testing.expect(@abs(@as(i64, @intCast(shallow)) - 800) < 120);
    try std.testing.expect(@abs(@as(i64, @intCast(opening)) - 1600) < 120);
}

test "the start census files each start by band, max tile and empty cells (#414)" {
    start_stats = true;
    defer {
        start_stats = false;
        resetStartStats();
    }
    resetStartStats();
    var board: Board = @splat(@splat(2));
    board[0][0] = 4096;
    board[core.BoardSize - 1] = @splat(0);
    recordStart(board, .risk);
    recordStart(board, .risk);
    try std.testing.expectEqual(@as(u64, 2), startCellCount(.risk, 4096, core.BoardSize));
    try std.testing.expectEqual(@as(u64, 0), startCellCount(.risk, 4096, core.BoardSize - 1));
    try std.testing.expectEqual(@as(u64, 0), startCellCount(.risk, 8192, core.BoardSize));
    try std.testing.expectEqual(@as(u64, 2), startBandTotal(.risk));
    try std.testing.expectEqual(@as(u64, 2), startTotal());
    // A start the mix did not ask for is not counted at all.
    start_stats = false;
    recordStart(board, .opening);
    try std.testing.expectEqual(@as(u64, 0), startBandTotal(.opening));
}

test "the start census does not move the start stream (#414)" {
    var buffer: Dump = .{};
    var risk_board: Board = @splat(@splat(2));
    risk_board[0][0] = 2048;
    risk_board[core.BoardSize - 1][0] = 0;
    buffer.offerRisk(risk_board, 0);
    buffer.offerShallow(shallowFixture(12, 1024), 0);
    const opts: Options = .{ .dump = &buffer, .risk_restart = true, .restart_percent = 70, .shallow_dump = &buffer, .shallow_percent = 30 };
    var expected: [64]Board = undefined;
    var quiet = std.Random.DefaultPrng.init(99);
    start_stats = false;
    for (&expected) |*board| board.* = trainingStartState(quiet.random(), opts, null).board;
    start_stats = true;
    defer {
        start_stats = false;
        resetStartStats();
    }
    resetStartStats();
    var counted = std.Random.DefaultPrng.init(99);
    for (expected) |board| try std.testing.expectEqual(board, trainingStartState(counted.random(), opts, null).board);
    try std.testing.expectEqual(@as(u64, 64), startTotal());
    // The 70/30 split files into the three non-opening bands and nothing is left uncounted.
    try std.testing.expectEqual(@as(u64, 0), startBandTotal(.opening));
    try std.testing.expect(startBandTotal(.shallow) + startBandTotal(.mid) > 0);
}

test "the deep-draw counters separate a redraw from the fallback (#414)" {
    var buffer: Dump = .{};
    var low: Board = @splat(@splat(2));
    low[0][0] = 2048;
    low[core.BoardSize - 1] = @splat(0);
    buffer.offerRisk(low, 0);
    start_stats = true;
    defer {
        start_stats = false;
        risk_min_tile = 0;
        resetStartStats();
    }
    resetStartStats();
    risk_min_tile = 4096;
    var prng = std.Random.DefaultPrng.init(5);
    // The pool holds no board above 2048, so every draw exhausts the tries and falls back: one start,
    // eight redraws, one fallback, and the run still begins instead of looping.
    _ = buffer.drawRisk(prng.random(), null);
    try std.testing.expectEqual(@as(u64, 1), start_risk_draws.load(.monotonic));
    try std.testing.expectEqual(@as(u64, risk_min_tries), start_risk_redraws.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 1), start_risk_fallbacks.load(.monotonic));
}

test "Dump writes the header and log2 cells, and load reads them back byte for byte" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/dump.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var dump: Dump = .{};
    // board 0: 4096 at (0,0), empty elsewhere except a 2 at (3,3)
    var first: Board = @splat(@splat(0));
    first[0][0] = 4096;
    first[3][3] = 2;
    // board 1: 8192 at (1,2) and 128 at (2,0)
    var second: Board = @splat(@splat(0));
    second[1][2] = 8192;
    second[2][0] = 128;
    dump.offer(first, 0);
    dump.offer(second, 0);
    try dump.save(io, std.testing.allocator, path);

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(dump_header_len + 2 * dump_entry_len, bytes.len);
    try std.testing.expectEqualStrings(dump_magic, bytes[0..8]);
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, bytes[8..12], .little));
    // log2 of the tile, row-major: 4096 -> 12 at cell 0, 2 -> 1 at cell 15
    try std.testing.expectEqual(@as(u8, 12), bytes[dump_header_len + 0]);
    try std.testing.expectEqual(@as(u8, 0), bytes[dump_header_len + 1]);
    try std.testing.expectEqual(@as(u8, 1), bytes[dump_header_len + 15]);
    // 8192 -> 13 at cell 6 (1,2), 128 -> 7 at cell 8 (2,0)
    try std.testing.expectEqual(@as(u8, 13), bytes[dump_header_len + 16 + 6]);
    try std.testing.expectEqual(@as(u8, 7), bytes[dump_header_len + 16 + 8]);

    var loaded: Dump = .{};
    try loaded.load(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(usize, 2), loaded.len);
    try std.testing.expectEqual(@as(u64, 0), loaded.dropped);
    try std.testing.expectEqual(first, loaded.boardAt(0));
    try std.testing.expectEqual(second, loaded.boardAt(1));
}

test "Dump encodes the fixed boards to the same bytes as before the refactor" {
    var dump: Dump = .{};
    var first: Board = @splat(@splat(0));
    first[0][0] = 4096;
    first[3][3] = 2;
    var second: Board = @splat(@splat(0));
    second[1][2] = 8192;
    second[2][0] = 128;
    dump.append(first);
    dump.append(second);

    // `2048-DMP`, count 2, then 12 at cell 0 and 1 at cell 15 of the first board, 13 at cell 6 and
    // 7 at cell 8 of the second (log2, row-major) — recorded before the cursor refactor.
    const golden = [_]u8{
        0x32, 0x30, 0x34, 0x38, 0x2d, 0x44, 0x4d, 0x50, 0x02, 0x00, 0x00, 0x00,
        0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0d, 0x00,
        0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    var bytes: [golden.len]u8 = undefined;
    dump.encodeInto(&bytes);
    try std.testing.expectEqualSlices(u8, &golden, &bytes);
}

test "encodeBoard and decodeBoard round-trip every tile a board can hold" {
    var full: Board = undefined;
    for (0..core.BoardCellCount) |cell| {
        full[cell / core.BoardSize][cell % core.BoardSize] = @as(core.Tile, 2) << @intCast(cell);
    }
    try std.testing.expectEqual(full, decodeBoard(&encodeBoard(full)));

    var holes: Board = @splat(@splat(0));
    holes[0][0] = 1 << 17;
    holes[1][2] = 8192;
    holes[2][0] = 128;
    holes[3][3] = 2;
    try std.testing.expectEqual(holes, decodeBoard(&encodeBoard(holes)));
}

test "Dump parse rejects a wrong magic and a truncated file" {
    var dump: Dump = .{};
    var bytes: [dump_header_len]u8 = @splat(0);
    @memcpy(bytes[0..8], "2048-XXX");
    try std.testing.expectError(error.BadDumpMagic, dump.parse(&bytes));
    @memcpy(bytes[0..8], dump_magic);
    std.mem.writeInt(u32, bytes[8..12], 1, .little);
    try std.testing.expectError(error.WrongDumpFileSize, dump.parse(&bytes));
    try std.testing.expectError(error.DumpTooShort, dump.parse("2048"));
    std.mem.writeInt(u32, bytes[8..12], @intCast(dump_cap + 1), .little);
    try std.testing.expectError(error.DumpTooLarge, dump.parse(&bytes));
}

test "a v2 pool carries its provenance and a v1 pool still reads" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const v2_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/v2.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(v2_path);
    const v1_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/v1.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(v1_path);

    // 4096 with one empty cell: the deep bucket the record's own counts have to report.
    var board: Board = @splat(@splat(2));
    board[0][0] = 4096;
    board[3][3] = 0;

    var dump: Dump = .{};
    dump.offer(board, 0);
    dump.dropped = 3;
    dump.recorder = .{ .weights_hash = 0x0123456789abcdef, .train_seed = 7, .variant = "riskdump", .games = 5000 };
    try dump.save(io, std.testing.allocator, v2_path);

    // The 16-byte entries stay in front; the record is a trailer with its own magic.
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, v2_path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(dump_header_len + dump_entry_len + provenance_len, bytes.len);
    try std.testing.expectEqualStrings(provenance_magic, bytes[dump_header_len + dump_entry_len ..][0..provenance_magic.len]);

    var loaded: Dump = .{};
    try loaded.load(io, std.testing.allocator, v2_path);
    try std.testing.expectEqual(@as(usize, 1), loaded.len);
    try std.testing.expectEqual(board, loaded.boardAt(0));
    const record = loaded.provenance.?;
    try std.testing.expectEqual(@as(u64, 0x0123456789abcdef), record.weights_hash);
    try std.testing.expectEqual(@as(u64, 7), record.train_seed);
    try std.testing.expectEqual(@as(u64, 5000), record.games);
    try std.testing.expectEqual(@as(u64, 3), record.dropped);
    try std.testing.expectEqualStrings("riskdump", std.mem.sliceTo(&record.variant, 0));
    try std.testing.expectEqual(@as(u32, dump_min_tile), record.dump_min_tile);
    try std.testing.expectEqual(@as(u32, risk_min_tile), record.risk_min_tile);
    try std.testing.expectEqual(@as(u32, risk_max_empties), record.risk_max_empties);
    try std.testing.expectEqual([_]u32{ 0, 1, 0 }, record.buckets);

    // A pool recorded before the trailer existed is still a v1 pool: the same bytes, no record.
    var plain: Dump = .{};
    plain.offer(board, 0);
    try plain.save(io, std.testing.allocator, v1_path);
    const plain_bytes = try std.Io.Dir.cwd().readFileAlloc(io, v1_path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(plain_bytes);
    try std.testing.expectEqual(dump_header_len + dump_entry_len, plain_bytes.len);
    var plain_loaded: Dump = .{};
    try plain_loaded.load(io, std.testing.allocator, v1_path);
    try std.testing.expectEqual(@as(usize, 1), plain_loaded.len);
    try std.testing.expectEqual(board, plain_loaded.boardAt(0));
    try std.testing.expect(plain_loaded.provenance == null);
}

test "a broken provenance record is a read error" {
    var board: Board = @splat(@splat(2));
    board[0][0] = 4096;
    board[3][3] = 0;
    var dump: Dump = .{};
    dump.offer(board, 0);
    dump.recorder = .{ .weights_hash = 1, .train_seed = 2, .variant = "dump", .games = 3 };

    const v1_len = dump_header_len + dump_entry_len;
    var bytes: [v1_len + provenance_len]u8 = undefined;
    dump.encodeInto(bytes[0..v1_len]);
    try dump.encodeProvenance(dump.recorder.?, bytes[v1_len..]);

    var loaded: Dump = .{};
    try loaded.parse(&bytes);
    try std.testing.expectEqual(@as(u64, 1), loaded.provenance.?.weights_hash);

    // Truncated record, and trailing bytes that are not a record at all.
    try std.testing.expectError(error.WrongDumpFileSize, loaded.parse(bytes[0 .. bytes.len - 1]));
    try std.testing.expectError(error.WrongDumpFileSize, loaded.parse(bytes[0 .. v1_len + 4]));

    var bad_magic = bytes;
    bad_magic[v1_len] ^= 0xff;
    try std.testing.expectError(error.BadProvenanceMagic, loaded.parse(&bad_magic));

    var bad_version = bytes;
    std.mem.writeInt(u32, bad_version[v1_len + 8 ..][0..4], provenance_version + 1, .little);
    try std.testing.expectError(error.UnsupportedProvenanceVersion, loaded.parse(&bad_version));

    var bad_entry = bytes;
    std.mem.writeInt(u32, bad_entry[v1_len + 12 ..][0..4], provenance_entry_version + 1, .little);
    try std.testing.expectError(error.UnsupportedEntryVersion, loaded.parse(&bad_entry));

    var bad_variant = bytes;
    @memset(bad_variant[bytes.len - provenance_variant_len ..], 'x');
    try std.testing.expectError(error.BadProvenanceVariant, loaded.parse(&bad_variant));

    // A label the fixed field cannot hold is refused at write time, never truncated into the file.
    const too_long: [provenance_variant_len]u8 = @splat('x');
    dump.recorder = .{ .weights_hash = 1, .train_seed = 2, .variant = &too_long, .games = 3 };
    try std.testing.expectError(error.VariantTooLong, dump.encodeProvenance(dump.recorder.?, bytes[v1_len..]));
}

test "the pool hash check accepts the expected hash and refuses another one" {
    const record: Provenance = .{
        .weights_hash = 0xdeadbeefcafe1234,
        .train_seed = 1,
        .games = 2,
        .dropped = 0,
        .dump_min_tile = 4096,
        .risk_min_tile = 0,
        .risk_max_empties = 6,
        .buckets = .{ 0, 0, 0 },
        .variant = @splat(0),
    };
    try std.testing.expect(poolHashAccepted(record, 0xdeadbeefcafe1234));
    try std.testing.expect(!poolHashAccepted(record, 0xdeadbeefcafe1235));
    // A v1 pool shows no hash at all, so a demanded one is never met.
    try std.testing.expect(!poolHashAccepted(null, 0xdeadbeefcafe1234));

    try std.testing.expectEqual(@as(?u64, 0xdeadbeefcafe1234), parsePoolHash("deadbeefcafe1234"));
    try std.testing.expectEqual(@as(?u64, 0xdeadbeefcafe1234), parsePoolHash("0xDEADBEEFCAFE1234"));
    try std.testing.expectEqual(@as(?u64, null), parsePoolHash(""));
    try std.testing.expectEqual(@as(?u64, null), parsePoolHash("game2048"));
}

test "the caller's requirement decides which pools may be used (#416)" {
    var record: Provenance = std.mem.zeroes(Provenance);
    record.weights_hash = 0xdeadbeefcafe1234;

    const unset = poolRequirement(null);
    try std.testing.expect(unset.hash == null and !unset.invalid);
    try std.testing.expect(!poolRefused(record, unset));
    try std.testing.expect(!poolRefused(null, unset));

    const demanded = poolRequirement("0xDEADBEEFCAFE1234");
    try std.testing.expectEqual(@as(?u64, 0xdeadbeefcafe1234), demanded.hash);
    try std.testing.expect(!demanded.invalid);
    try std.testing.expect(!poolRefused(record, demanded));
    // A v1 pool shows no hash, so a demanded one is never met.
    try std.testing.expect(poolRefused(null, demanded));
    try std.testing.expect(poolRefused(record, poolRequirement("deadbeefcafe1235")));

    // A value that is not a hash can never be met, so it refuses every pool instead of reading as
    // "no requirement".
    for ([_][]const u8{ "", "0x", "game2048" }) |text| {
        const unusable = poolRequirement(text);
        try std.testing.expect(unusable.hash == null and unusable.invalid);
        try std.testing.expect(poolRefused(record, unusable));
        try std.testing.expect(poolRefused(null, unusable));
    }
}

test "the weights hash is fnv1a over the encoded weight file" {
    try std.testing.expectEqual(@as(u64, 0xcbf29ce484222325), fnv1a64(""));
    try std.testing.expectEqual(@as(u64, 0xaf63dc4c8601ec8c), fnv1a64("a"));
    try std.testing.expectEqual(@as(u64, 0x85944171f73967e8), fnv1a64("foobar"));

    var net: Net = std.mem.zeroes(Net);
    const bytes = encode(&net);
    const first = weightsHash(&net);
    try std.testing.expectEqual(fnv1a64(&bytes), first);
    net.w1[0][0] = 1;
    try std.testing.expect(first != weightsHash(&net));
}

test "restart starts on a stored deep board with one fresh spawn, deterministically" {
    var dump: Dump = .{};
    var stored: Board = @splat(@splat(0));
    stored[0][0] = dump_min_tile;
    dump.append(stored);

    var rng_a = std.Random.DefaultPrng.init(5);
    var rng_b = std.Random.DefaultPrng.init(5);
    const a = restartState(rng_a.random(), &dump, false, null);
    const b = restartState(rng_b.random(), &dump, false, null);
    try std.testing.expectEqual(@as(u32, 0), a.score); // the dump has no score, only deltas matter
    try std.testing.expectEqual(a.board, b.board); // same seed -> same spawn
    try std.testing.expectEqual(@as(u64, 2), dump.draws.load(.monotonic));
    // exactly one spawn on top of the stored board
    try std.testing.expectEqual(dump_min_tile, core.maxTile(a.board));
    var tiles: usize = 0;
    for (a.board) |row| for (row) |v| {
        if (v != 0) tiles += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), tiles);
}

test "restart percentage keeps zero on-policy and bounds the mixed path" {
    try std.testing.expect(!shouldRestart(0, 0));
    try std.testing.expect(!shouldRestart(25, 25));
    try std.testing.expect(shouldRestart(25, 24));
    try std.testing.expect(shouldRestart(100, 99));
}

test "n-step window closes the oldest step with n rewards plus the closing value" {
    var window = NStepWindow.init(2);
    const a = boardWithEmpties(2);
    const b = boardWithEmpties(3);
    const c = boardWithEmpties(4);
    try std.testing.expectEqual(@as(?NStepWindow.Done, null), window.push(.{ .after = a, .reward = 0.1 }, 0.5));
    try std.testing.expectEqual(@as(?NStepWindow.Done, null), window.push(.{ .after = b, .reward = 0.2 }, 0.7));
    // third step fills the window: step a closes with 0.1 + 0.2 + V(c)
    const done = window.push(.{ .after = c, .reward = 0.3 }, 1.25).?;
    try std.testing.expectEqual(a, done.after);
    try std.testing.expectApproxEqAbs(@as(f64, 1.55), done.target, 1e-12);
}

test "n-step window finish flushes the pending steps with truncated returns" {
    var window = NStepWindow.init(4);
    const a = boardWithEmpties(2);
    const b = boardWithEmpties(3);
    const c = boardWithEmpties(4);
    _ = window.push(.{ .after = a, .reward = 0.5 }, 0);
    _ = window.push(.{ .after = b, .reward = 0.25 }, 0);
    _ = window.push(.{ .after = c, .reward = 1.0 }, 0);
    // game over: V(terminal) = 0, so each remaining step gets the rewards that follow it
    const f0 = window.nextFinish().?;
    try std.testing.expectEqual(a, f0.after);
    try std.testing.expectApproxEqAbs(@as(f64, 1.75), f0.target, 1e-12);
    const f1 = window.nextFinish().?;
    try std.testing.expectEqual(b, f1.after);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), f1.target, 1e-12);
    const f2 = window.nextFinish().?;
    try std.testing.expectEqual(c, f2.after);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), f2.target, 1e-12);
    try std.testing.expectEqual(@as(?NStepWindow.Done, null), window.nextFinish());
}

test "nstep > 1 rejects the mix shapes it cannot feed (#438)" {
    try std.testing.expectError(error.NStepNeedsPlainTd1, validateOptions(.{ .restart_percent = 40, .nstep = 4, .distill_only = true }));
    try std.testing.expectError(error.NStepNeedsPlainTd1, validateOptions(.{ .restart = true, .dump = undefined, .nstep = 4, .distill_only = true }));
}

test "a fresh sweep trace applies the plain TD(0) step whatever lambda is (#300)" {
    // `trainTrace` accumulates `lambda * trace + grad`, so a zeroed trace starts at the gradient itself:
    // the replay sweep's first step (and a `replay_k = 1` sweep) is the TD(0) step up to associativity.
    var init_rng = std.Random.DefaultPrng.init(14);
    const start_net = Net.init(init_rng.random());
    var plain = start_net;
    var lam = start_net;
    var cache_a: Cache = .{};
    var cache_b: Cache = .{};
    var trace: Net = std.mem.zeroes(Net);
    _ = forward(&plain, sample_board, &cache_a);
    _ = forward(&lam, sample_board, &cache_b);
    train(&plain, &cache_a, 0.7, 0.01);
    trainTrace(&lam, &cache_b, 0.7, 0.01, &trace, 0.7);
    for (flat(&plain), flat(&lam)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-15);
}

// A frozen target must be the only source of the bootstrap value; otherwise the regression
// target still moves with the live weights and the variant measures nothing.
test "bootstrapValue reads the frozen target net while the live net is the default" {
    var init_rng = std.Random.DefaultPrng.init(11);
    const live = Net.init(init_rng.random());
    var target = live;
    target.b3 += 1; // `forward` adds b3 once, so the two values differ by exactly one
    var game_rng = std.Random.DefaultPrng.init(12);
    const state = GameState.gameStart(game_rng.random());
    const pick = pickMove(&live, state, false).?;

    const frozen = bootstrapValue(&live, .{ .target_net = &target }, pick.after);
    try std.testing.expectEqual(valueOf(&target, pick.after), frozen);
    try std.testing.expectApproxEqAbs(valueOf(&live, pick.after) + 1, frozen, 1e-12);
    try std.testing.expectEqual(valueOf(&live, pick.after), bootstrapValue(&live, .{}, pick.after));
}

test "priority sampling gives the uniform share plus the |err|^alpha share" {
    var pr: Priority = .{};
    // entry 0 has a large error, entries 1..3 have none: weights 4^0.5 = 2 vs (1e-3)^0.5 each
    pr.len = 4;
    pr.items[0].err = 4;
    for (pr.items[1..4]) |*e| e.err = 0;
    var rng = std.Random.DefaultPrng.init(7);
    const draws = 40000;
    var hits: usize = 0;
    for (0..draws) |_| {
        if (pr.sample(rng.random()) == 0) hits += 1;
    }
    // expected: 0.5 * 1/4 + 0.5 * w0 / (w0 + 3 * w_small), w0 = 2, w_small = sqrt(eps)
    const w_small = @sqrt(Priority.err_floor);
    const expected = 0.5 * 0.25 + 0.5 * 2.0 / (2.0 + 3 * w_small);
    const share = @as(f64, @floatFromInt(hits)) / draws;
    try std.testing.expectApproxEqAbs(expected, share, 0.01);
}

test "the start-mix trainer feeds the priority buffer, and off stays the shipped path (#438)" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(0));
    board[0][0] = 8192;
    board[0][1] = 4096;
    board[0][2] = 2048;
    board[0][3] = 1024;
    board[1][0] = 512;
    board[1][1] = 256;
    board[1][2] = 128;
    board[1][3] = 64;
    board[2][0] = 32;
    board[2][1] = 16;
    board[2][2] = 8;
    dump.offerRisk(board, 0);

    const mix: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump };
    var buffer: Priority = .{};
    var with_replay: Options = mix;
    with_replay.priority = &buffer;

    var off_a: Net = std.mem.zeroes(Net);
    var off_b: Net = std.mem.zeroes(Net);
    var on: Net = std.mem.zeroes(Net);
    var rng_a = std.Random.DefaultPrng.init(438);
    var rng_b = std.Random.DefaultPrng.init(438);
    var rng_on = std.Random.DefaultPrng.init(438);
    _ = try trainGameOpts(&off_a, rng_a.random(), 0.003, null, mix);
    _ = try trainGameOpts(&off_b, rng_b.random(), 0.003, null, mix);
    const played = try trainGameOpts(&on, rng_on.random(), 0.003, null, with_replay);

    try std.testing.expect(played.moves > 0);
    // The mix game pushes one entry per update, so the buffer the sampler reads is the mix's own stream.
    try std.testing.expect(buffer.len > 0);
    // Off is the shipped path: the same seed trains the same weights it always did.
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&off_a), std.mem.asBytes(&off_b));
    // On, the `m` extra updates at the end of the game move the weights off the plain mix's.
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&on), std.mem.asBytes(&off_a)));
}

/// Board with exactly `empties` empty cells (zeros first), for the midgame sampler tests.
pub fn boardWithEmpties(empties: usize) Board {
    var b: Board = undefined;
    var i: usize = 0;
    for (&b) |*row| for (row) |*v| {
        v.* = if (i < empties) 0 else 2;
        i += 1;
    };
    return b;
}

test "midgame sampling only returns entries with 4..7 empty cells" {
    var pr: Priority = .{};
    const empties = [_]usize{ 0, 2, 3, 4, 5, 6, 7, 8, 12, 16 };
    for (empties, 0..) |e, i| pr.items[i].after = boardWithEmpties(e);
    pr.len = empties.len;
    var rng = std.Random.DefaultPrng.init(7);
    var seen: [4]bool = @splat(false);
    for (0..1000) |_| {
        const n = countEmpty(pr.items[pr.sampleMidgame(rng.random())].after);
        try std.testing.expect(n >= 4 and n <= 7);
        seen[n - 4] = true;
    }
    for (seen) |hit| try std.testing.expect(hit);
}

test "midgame sampling falls back to the whole buffer when no 4..7 entry exists" {
    var pr: Priority = .{};
    const empties = [_]usize{ 0, 1, 2, 3, 8, 9 };
    for (empties, 0..) |e, i| pr.items[i].after = boardWithEmpties(e);
    pr.len = empties.len;
    var rng = std.Random.DefaultPrng.init(7);
    var hits: [6]usize = @splat(0);
    for (0..6000) |_| hits[pr.sampleMidgame(rng.random())] += 1;
    for (hits) |h| try std.testing.expect(h > 0);
}

test "midmix sampling mixes the uniform share with the weighted 4..7 share" {
    var pr: Priority = .{};
    // 0 and 1 are midgame entries (err 4 and 0), 2 and 3 are not: only the uniform share can hit those.
    pr.items[0] = .{ .after = boardWithEmpties(5), .reward = 0, .next = undefined, .terminal = false, .err = 4 };
    pr.items[1] = .{ .after = boardWithEmpties(5), .reward = 0, .next = undefined, .terminal = false, .err = 0 };
    pr.items[2] = .{ .after = boardWithEmpties(2), .reward = 0, .next = undefined, .terminal = false, .err = 0 };
    pr.items[3] = .{ .after = boardWithEmpties(12), .reward = 0, .next = undefined, .terminal = false, .err = 0 };
    pr.len = 4;
    var rng = std.Random.DefaultPrng.init(7);
    const draws = 40000;
    var hits: [4]usize = @splat(0);
    for (0..draws) |_| hits[pr.sampleMidmix(rng.random())] += 1;
    const w_small = @sqrt(Priority.err_floor);
    // entry 0: 0.5 * 1/4 + 0.5 * 2 / (2 + w_small); entries 2..3: 0.5 * 1/4
    const p0 = 0.5 * 0.25 + 0.5 * 2.0 / (2.0 + w_small);
    const p_outside = 0.5 * 0.25;
    try std.testing.expectApproxEqAbs(p0, @as(f64, @floatFromInt(hits[0])) / draws, 0.01);
    try std.testing.expectApproxEqAbs(p_outside, @as(f64, @floatFromInt(hits[2])) / draws, 0.01);
    try std.testing.expectApproxEqAbs(p_outside, @as(f64, @floatFromInt(hits[3])) / draws, 0.01);
}

test "midmix weighted branch only returns entries with 4..7 empty cells" {
    var pr: Priority = .{ .uniform_share = 0 };
    const empties = [_]usize{ 0, 4, 5, 6, 7, 8, 16 };
    for (empties, 0..) |e, i| pr.items[i] = .{ .after = boardWithEmpties(e), .reward = 0, .next = undefined, .terminal = false, .err = @floatFromInt(i) };
    pr.len = empties.len;
    var rng = std.Random.DefaultPrng.init(7);
    var seen: [4]bool = @splat(false);
    for (0..1000) |_| {
        const n = countEmpty(pr.items[pr.sampleMidmix(rng.random())].after);
        try std.testing.expect(n >= 4 and n <= 7);
        seen[n - 4] = true;
    }
    for (seen) |hit| try std.testing.expect(hit);
}

test "midmix sampling falls back to the whole buffer when no 4..7 entry exists" {
    var pr: Priority = .{ .uniform_share = 0 };
    const empties = [_]usize{ 0, 1, 2, 3, 8, 9 };
    for (empties, 0..) |e, i| pr.items[i] = .{ .after = boardWithEmpties(e), .reward = 0, .next = undefined, .terminal = false, .err = 0 };
    pr.len = empties.len;
    var rng = std.Random.DefaultPrng.init(7);
    var hits: [6]usize = @splat(0);
    for (0..6000) |_| hits[pr.sampleMidmix(rng.random())] += 1;
    for (hits) |h| try std.testing.expect(h > 0);
}

test "temporal coherence scales a weight's step by |E| / A, and by 0 before it ever moved (#439)" {
    try std.testing.expectEqual(@as(f64, 0), TemporalCoherence.scaleOf(0, 0));
    try std.testing.expectEqual(@as(f64, 1), TemporalCoherence.scaleOf(2, 2));
    try std.testing.expectEqual(@as(f64, 1), TemporalCoherence.scaleOf(-3, 3));
    try std.testing.expectEqual(@as(f64, 0), TemporalCoherence.scaleOf(0, 2));
    try std.testing.expectEqual(@as(f64, 0.5), TemporalCoherence.scaleOf(1, 2));
    try std.testing.expectEqual(@as(f64, 0.25), TemporalCoherence.scaleOf(-1, 4));
}

test "the first step under temporal coherence moves nothing and the second is the plain step (#439)" {
    var init_rng = std.Random.DefaultPrng.init(439);
    const base = Net.init(init_rng.random());
    var cache: Cache = .{};
    _ = forward(&base, sample_board, &cache);

    var state = try TemporalCoherence.init(std.testing.allocator);
    defer state.deinit(std.testing.allocator);
    var tc = base;
    trainCappedTc(&tc, &cache, 1.0, 1.0, 0, &state);
    // Every scale was 0, so the net is where it started and the step is recorded instead.
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&base), std.mem.asBytes(&tc));
    var moved: usize = 0;
    for (state.absolute) |a| {
        if (a != 0) moved += 1;
    }
    try std.testing.expect(moved > 0);
    // A weight that moved once has |E| == A, so its next step lands in full: the plain step, bit for bit.
    var plain = tc;
    train(&plain, &cache, 1.0, 1.0);
    trainCappedTc(&tc, &cache, 1.0, 1.0, 0, &state);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&tc));
}

test "a game under temporal coherence stays finite and replays from its seed (#439)" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(0));
    board[0][0] = 8192;
    board[0][1] = 4096;
    board[0][2] = 2048;
    board[0][3] = 1024;
    board[1][0] = 512;
    board[1][1] = 256;
    board[1][2] = 128;
    board[1][3] = 64;
    board[2][0] = 32;
    board[2][1] = 16;
    board[2][2] = 8;
    dump.offerRisk(board, 0);

    var state_a = try TemporalCoherence.init(std.testing.allocator);
    defer state_a.deinit(std.testing.allocator);
    var state_b = try TemporalCoherence.init(std.testing.allocator);
    defer state_b.deinit(std.testing.allocator);
    var net_a: Net = std.mem.zeroes(Net);
    var net_b: Net = std.mem.zeroes(Net);
    var rng_a = std.Random.DefaultPrng.init(439);
    var rng_b = std.Random.DefaultPrng.init(439);
    const opts_a: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump, .temporal_coherence = &state_a };
    const opts_b: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump, .temporal_coherence = &state_b };
    const played = try trainGameOpts(&net_a, rng_a.random(), 0.003, null, opts_a);
    _ = try trainGameOpts(&net_b, rng_b.random(), 0.003, null, opts_b);
    try std.testing.expect(played.moves > 0);
    try std.testing.expect(weightsFinite(&net_a));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net_a), std.mem.asBytes(&net_b));
}

test "per-move Adam's moments match a dense Adam, and an untouched weight never moves (#430)" {
    var init_rng = std.Random.DefaultPrng.init(430);
    var net = Net.init(init_rng.random());
    var cache: Cache = .{};
    _ = forward(&net, sample_board, &cache);

    var state = try PerMoveAdam.init(std.testing.allocator, 1e-3);
    defer state.deinit(std.testing.allocator);
    const dense_m = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(dense_m);
    const dense_v = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(dense_v);
    @memset(dense_m, 0);
    @memset(dense_v, 0);

    const lr = 0.01;
    const prev_m = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(prev_m);
    const prev_v = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(prev_v);
    for (0..4) |step| {
        _ = forward(&net, sample_board, &cache);
        const before = net;
        @memcpy(prev_m, state.m);
        @memcpy(prev_v, state.v);
        state.save(&net, cache.rows);
        trainCappedInner(&net, &cache, 1.0 + @as(f64, @floatFromInt(step)), lr, 0);
        // The dense reference sees every weight's gradient, zero where the plain step did not move it.
        for (0..weight_count) |k| {
            const g = -(flatConst(&net)[k] - flatConst(&before)[k]) / lr;
            dense_m[k] = PerMoveAdam.beta1 * dense_m[k] + (1 - PerMoveAdam.beta1) * g;
            dense_v[k] = PerMoveAdam.beta2 * dense_v[k] + (1 - PerMoveAdam.beta2) * g * g;
        }
        state.apply(&net, lr);
        var touched: usize = 0;
        for (0..weight_count) |k| {
            if (state.last[k] == state.steps) {
                // A weight this update moved carries the decay of every step since its last one, so its
                // moments are the dense Adam's.
                touched += 1;
                try std.testing.expectApproxEqAbs(dense_m[k], state.m[k], 1e-12);
                try std.testing.expectApproxEqAbs(dense_v[k], state.v[k], 1e-12);
            } else {
                // A weight with no gradient keeps its moments and its value until an update moves it.
                try std.testing.expectEqual(prev_m[k], state.m[k]);
                try std.testing.expectEqual(prev_v[k], state.v[k]);
                try std.testing.expectEqual(flatConst(&before)[k], flatConst(&net)[k]);
            }
        }
        try std.testing.expect(touched > 0);
        // A `w1` row the board's tiles do not touch is one of the weights that never moves.
        const untouched = blockOf("w1").offset + (0 * levels + 1) * h1_size;
        try std.testing.expectEqual(@as(u32, 0), state.last[untouched]);
    }
}

test "a game under per-move Adam stays finite and replays from its seed (#430)" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(0));
    board[0][0] = 8192;
    board[0][1] = 4096;
    board[0][2] = 2048;
    board[0][3] = 1024;
    board[1][0] = 512;
    board[1][1] = 256;
    board[1][2] = 128;
    board[1][3] = 64;
    board[2][0] = 32;
    board[2][1] = 16;
    board[2][2] = 8;
    dump.offerRisk(board, 0);

    var state_a = try PerMoveAdam.init(std.testing.allocator, 1e-4);
    defer state_a.deinit(std.testing.allocator);
    var state_b = try PerMoveAdam.init(std.testing.allocator, 1e-4);
    defer state_b.deinit(std.testing.allocator);
    var net_a: Net = std.mem.zeroes(Net);
    var net_b: Net = std.mem.zeroes(Net);
    var rng_a = std.Random.DefaultPrng.init(430);
    var rng_b = std.Random.DefaultPrng.init(430);
    const opts_a: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump, .per_move_adam = &state_a };
    const opts_b: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump, .per_move_adam = &state_b };
    const played = try trainGameOpts(&net_a, rng_a.random(), 0.003, null, opts_a);
    _ = try trainGameOpts(&net_b, rng_b.random(), 0.003, null, opts_b);
    try std.testing.expect(played.moves > 0);
    try std.testing.expect(weightsFinite(&net_a));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net_a), std.mem.asBytes(&net_b));
}

test "per-move Adam is refused with a normalized target or a lambda trace (#430)" {
    var state = try PerMoveAdam.init(std.testing.allocator, 1e-4);
    defer state.deinit(std.testing.allocator);
    var popart_state: PopArtState = .{};
    try validateOptions(.{ .per_move_adam = &state });
    try std.testing.expectError(error.PerMoveAdamNeedsPlainStep, validateOptions(.{ .per_move_adam = &state, .popart = &popart_state }));
    try std.testing.expectError(error.PerMoveAdamNeedsPlainStep, validateOptions(.{ .per_move_adam = &state, .lambda = 0.7 }));
}

test "endGame writes a game's final score onto the entries it recorded (#417)" {
    var dump: Dump = .{};
    var first: Board = @splat(@splat(2));
    first[0][0] = dump_min_tile;
    first[3][3] = 0;
    dump.offer(first, 1_000);
    dump.endGame(150_000);
    try std.testing.expectEqual(@as(u32, 150_000), dump.final[0]);

    var second: Board = @splat(@splat(2));
    second[0][0] = dump_min_tile;
    second[2][2] = 0;
    dump.offer(second, 2_000);
    // The second game's entries are not the first game's, so they carry no final score yet.
    try std.testing.expectEqual(@as(u32, 0), dump.final[1]);
    dump.endGame(180_000);
    try std.testing.expectEqual(@as(u32, 150_000), dump.final[0]);
    try std.testing.expectEqual(@as(u32, 180_000), dump.final[1]);

    // A mid-depth board of the third game gets that game's score in its own array.
    var shallow: Board = @splat(@splat(0));
    shallow[0][0] = 512;
    shallow[0][1] = 256;
    shallow[0][2] = 128;
    dump.offerShallow(shallow, 3_000);
    dump.endGame(120_000);
    try std.testing.expectEqual(@as(usize, 1), dump.shallow_count);
    try std.testing.expectEqual(@as(u32, 120_000), dump.shallow_final[0]);
}

test "the final-score sidecar round trips, and a sidecar of another pool is ignored (#417)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/pool.dmp", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var dump: Dump = .{};
    var board: Board = @splat(@splat(2));
    board[0][0] = dump_min_tile;
    board[3][3] = 0;
    dump.offer(board, 1_000);
    dump.endGame(150_000);
    try dump.save(io, std.testing.allocator, path);

    var loaded: Dump = .{};
    try loaded.load(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(u32, 150_000), loaded.final[0]);
    try std.testing.expectEqual(@as(u32, 1_000), loaded.banked[0]);

    // A pool with another entry count reads the same sidecar as zero, not as a shifted score.
    var other: Dump = .{};
    other.len = 2;
    other.loadFinal(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(u32, 0), other.final[0]);
    try std.testing.expectEqual(@as(u32, 0), other.final[1]);
}

test "a pool draw reports the banked and final scores of the board it returned (#417)" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(2));
    board[0][0] = 8192;
    board[3][3] = 0;
    dump.offerRisk(board, 40_000);
    dump.endGame(150_000);

    var rng = std.Random.DefaultPrng.init(417);
    var info: DrawInfo = .{};
    const drawn = dump.drawRisk(rng.random(), &info);
    try std.testing.expectEqual(board, drawn);
    try std.testing.expectEqual(board, info.drawn);
    try std.testing.expectEqual(@as(u32, 40_000), info.banked);
    try std.testing.expectEqual(@as(u32, 150_000), info.final);
    // 110,000 points of return in `reward_scale` units, and 0 for a pool with no final score.
    try std.testing.expectEqual(@as(f64, 110), mcTarget(info));
    try std.testing.expectEqual(@as(f64, 0), mcTarget(.{}));

    // The default path draws the same board and reports nothing.
    var plain = std.Random.DefaultPrng.init(417);
    try std.testing.expectEqual(board, dump.drawRisk(plain.random(), null));
}

test "the Monte-Carlo mix moves the drawn start and stays reproducible (#417)" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(2));
    board[0][0] = 8192;
    board[3][3] = 0;
    dump.offerRisk(board, 40_000);
    dump.endGame(150_000);

    const base: Options = .{ .restart_percent = 100, .risk_restart = true, .dump = &dump };
    var mixed: Options = base;
    mixed.mc_mix = 100;

    var off: Net = std.mem.zeroes(Net);
    var on: Net = std.mem.zeroes(Net);
    var again: Net = std.mem.zeroes(Net);
    var rng_off = std.Random.DefaultPrng.init(417);
    var rng_on = std.Random.DefaultPrng.init(417);
    var rng_again = std.Random.DefaultPrng.init(417);
    _ = try trainGameOpts(&off, rng_off.random(), 0.003, null, base);
    const played = try trainGameOpts(&on, rng_on.random(), 0.003, null, mixed);
    _ = try trainGameOpts(&again, rng_again.random(), 0.003, null, mixed);
    try std.testing.expect(played.moves > 0);
    try std.testing.expect(weightsFinite(&on));
    // The mix is one extra update on the drawn board, so the weights leave the plain run's...
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&on), std.mem.asBytes(&off)));
    // ...and the same seed reproduces it.
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&on), std.mem.asBytes(&again));
}

test "the touched-weights pass matches a full scan of the net (#502)" {
    var init_rng = std.Random.DefaultPrng.init(502);
    const base = Net.init(init_rng.random());
    var net_a = base;
    var net_b = base;
    var cache_a: Cache = .{};
    var cache_b: Cache = .{};

    var state = try TemporalCoherence.init(std.testing.allocator);
    defer state.deinit(std.testing.allocator);
    const dense_signed = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(dense_signed);
    const dense_absolute = try std.testing.allocator.alloc(f64, weight_count);
    defer std.testing.allocator.free(dense_absolute);
    @memset(dense_signed, 0);
    @memset(dense_absolute, 0);

    for (0..4) |step| {
        _ = forward(&net_a, sample_board, &cache_a);
        _ = forward(&net_b, sample_board, &cache_b);
        const before = net_b;
        state.save(&net_a, cache_a.rows);
        trainCappedInner(&net_a, &cache_a, 1.0 + @as(f64, @floatFromInt(step)), 0.01, 0);
        trainCappedInner(&net_b, &cache_b, 1.0 + @as(f64, @floatFromInt(step)), 0.01, 0);
        // The reference scans every weight, including the `w1` rows this board never touches.
        for (flat(&net_b), flatConst(&before), dense_signed, dense_absolute) |*w, start, *e, *a| {
            const delta = w.* - start;
            const scale = TemporalCoherence.scaleOf(e.*, a.*);
            if (scale != 1) w.* = start + delta * scale;
            e.* += delta;
            a.* += @abs(delta);
        }
        state.apply(&net_a);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&net_a), std.mem.asBytes(&net_b));
        for (0..weight_count) |k| {
            try std.testing.expectEqual(dense_signed[k], state.signed[k]);
            try std.testing.expectEqual(dense_absolute[k], state.absolute[k]);
        }
    }
}

test "clamp bounds the TD target (#234)" {
    try std.testing.expectEqual(@as(f64, 7), clampTarget(7, .{}));
    try std.testing.expectEqual(@as(f64, -7), clampTarget(-7, .{ .clamp = 200 }));
    try std.testing.expectEqual(@as(f64, 200), clampTarget(1e6, .{ .clamp = 200 }));
    try std.testing.expectEqual(@as(f64, -200), clampTarget(-1.685e86, .{ .clamp = 200 }));
}

test "step clip cuts every element of one SGD step (#246)" {
    var init_rng = std.Random.DefaultPrng.init(246);
    const base = Net.init(init_rng.random());
    var cache: Cache = .{};
    _ = forward(&base, sample_board, &cache);
    // lr 1 makes the step equal to the gradient, so the clip threshold is a real fraction of it
    var plain = base;
    train(&plain, &cache, 1.0, 1.0);
    var biggest: f64 = 0;
    for (flat(&plain), flatConst(&base)) |a, b| biggest = @max(biggest, @abs(a - b));
    try std.testing.expect(biggest > 1e-6);

    const cap = biggest / 2;
    var capped = base;
    trainCapped(&capped, &cache, 1.0, 1.0, cap);
    var hit = false;
    for (flat(&capped), flatConst(&base)) |a, b| {
        const moved = @abs(a - b);
        try std.testing.expect(moved <= cap * (1 + 1e-12));
        if (moved >= cap * (1 - 1e-9)) hit = true;
    }
    try std.testing.expect(hit);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain), std.mem.asBytes(&capped)));
}

test "weightsFinite rejects a diverged net (#234)" {
    var prng = std.Random.DefaultPrng.init(31);
    var net = Net.init(prng.random());
    try std.testing.expect(weightsFinite(&net));
    net.b3 = std.math.nan(f64);
    try std.testing.expect(!weightsFinite(&net));
    net.b3 = 2e6; // finite but far past anything training reaches (the shipped net's max is 27)
    try std.testing.expect(!weightsFinite(&net));
    net.b3 = 1.685e86; // what seed 2 actually reached (#234)
    try std.testing.expect(!weightsFinite(&net));
    net.b3 = 0;
    try std.testing.expect(weightsFinite(&net));
}

test "Adam normalises a unit gradient to one lr-sized step per weight (#231)" {
    var init_rng = std.Random.DefaultPrng.init(91);
    var net = Net.init(init_rng.random());
    const before = net;
    var g = std.mem.zeroes(Net);
    for (flat(&g)) |*x| x.* = 1;
    var state: Adam = .{};
    applyAdam(&net, &g, &state, 0.01);
    // first step: `m_hat = v_hat = 1` for a unit gradient, so every weight moves by exactly `lr`
    for (flat(&net), flatConst(&before)) |w, s| try std.testing.expectApproxEqAbs(s - 0.01, w, 1e-6);
    // a zero gradient then moves on the momentum alone, by less than the last step but not nothing
    var zero = std.mem.zeroes(Net);
    const before2 = net;
    applyAdam(&net, &zero, &state, 0.01);
    for (flat(&net), flatConst(&before2)) |w, s| try std.testing.expectApproxEqAbs(s - 0.0067, w, 1e-3);
}

test "game time limits are deterministic at their boundaries (#336)" {
    const start = clockNow();
    try std.testing.expect(!gameTimeLimitReached(start, null));
    try std.testing.expect(gameTimeLimitReached(start, 0));
    try std.testing.expect(!gameTimeLimitReached(start, std.math.maxInt(u64)));
}

test "the exclusive value convention prices an afterstate without its own move's reward (#499)" {
    var init_rng = std.Random.DefaultPrng.init(499);
    const start = Net.init(init_rng.random());
    // A board whose greedy move merges now, and the board one spawn later with a different reward.
    const board: Board = .{
        .{ 2, 2, 4, 8 },
        .{ 4, 8, 16, 32 },
        .{ 8, 16, 32, 64 },
        .{ 16, 32, 64, 128 },
    };
    const state: GameState = .{ .board = board };
    var spawn_rng = std.Random.DefaultPrng.init(7);
    const p = pickMoveValue(.{ .single = &start }, state, false).?;
    var spawned = state;
    _ = spawned.slideTrusted(p.dir);
    _ = spawned.spawnRandomTile(spawn_rng.random());
    const next = pickMoveValue(.{ .single = &start }, spawned, false).?;
    try std.testing.expect(p.reward != next.reward);

    const v_before = valueOf(&start, p.after);
    const v_next = valueOf(&start, next.after);
    const inclusive_target = p.reward + v_next;
    const exclusive_target = next.reward + v_next;

    var inclusive = start;
    var exclusive = start;
    var cache: Cache = undefined;
    var trace: Net = undefined;
    var rng_a = std.Random.DefaultPrng.init(11);
    var rng_b = std.Random.DefaultPrng.init(11);
    _ = tdUpdate(&inclusive, &cache, p, next, spawned, 0.01, rng_a.random(), .{}, &trace);
    _ = tdUpdate(&exclusive, &cache, p, next, spawned, 0.01, rng_b.random(), .{ .value_exclusive = true }, &trace);
    // each step moves the afterstate's own value toward its convention's target
    try std.testing.expect(@abs(valueOf(&inclusive, p.after) - inclusive_target) < @abs(v_before - inclusive_target));
    try std.testing.expect(@abs(valueOf(&exclusive, p.after) - exclusive_target) < @abs(v_before - exclusive_target));

    // a terminal transition has no next move, so the exclusive target is 0 and not the reward
    var terminal = start;
    var rng_c = std.Random.DefaultPrng.init(11);
    _ = tdTerminalUpdate(&terminal, &cache, p, spawned, 0.01, rng_c.random(), .{ .value_exclusive = true }, &trace);
    try std.testing.expect(@abs(valueOf(&terminal, p.after)) < @abs(v_before));
}

test "the off-policy afterstates train the moves the greedy pick did not take (#499)" {
    var init_rng = std.Random.DefaultPrng.init(499);
    const start = Net.init(init_rng.random());
    var plain = start;
    var rng = std.Random.DefaultPrng.init(500);
    _ = try trainGameOpts(&plain, rng.random(), 0.003, null, .{});
    // scale 0 is the historical path: the same seed reproduces the same weights bit for bit.
    var again = start;
    var rng_again = std.Random.DefaultPrng.init(500);
    _ = try trainGameOpts(&again, rng_again.random(), 0.003, null, .{});
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&again));
    // a positive scale moves the weights and leaves them finite.
    var off = start;
    var rng_off = std.Random.DefaultPrng.init(500);
    _ = try trainGameOpts(&off, rng_off.random(), 0.003, null, .{ .offpolicy_scale = 0.25 });
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&plain), std.mem.asBytes(&off)));
    try std.testing.expect(weightsFinite(&off));
}

test "a zero time limit rejects an unfinished game on every training path (#336)" {
    var init_rng = std.Random.DefaultPrng.init(336);
    const start = Net.init(init_rng.random());
    inline for (.{ @as(Options, .{}), @as(Options, .{ .backward = true }), @as(Options, .{ .replay_k = 3 }), @as(Options, .{ .nstep = 4 }) }) |variant| {
        var net = start;
        var opts: Options = variant;
        opts.game_time_limit_ns = 0;
        var rng = std.Random.DefaultPrng.init(337);
        const game = try trainGameOpts(&net, rng.random(), 0.003, null, opts);
        try std.testing.expect(game.capped);
        try std.testing.expect(game.timed_out);
        try std.testing.expectEqual(@as(u32, 0), game.moves);
        try std.testing.expectEqual(@as(u32, 0), game.score);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&start), std.mem.asBytes(&net));
    }
}

test "a zero time limit rejects unfinished evaluation games (#336)" {
    var init_rng = std.Random.DefaultPrng.init(336);
    const net = Net.init(init_rng.random());
    const opts: Options = .{ .game_time_limit_ns = 0 };
    var rng = std.Random.DefaultPrng.init(337);
    const plain = playValueOpts(.{ .single = &net }, rng.random(), .greedy, opts);
    try std.testing.expect(plain.timed_out);
    try std.testing.expectEqual(@as(u32, 0), plain.moves);
    try std.testing.expect(plain.max_tile <= 4);

    var spawns: [100]Spawn = undefined;
    var tape = Tape.initRecord(&spawns);
    const taped = playTapedValueOpts(.{ .single = &net }, rng.random(), .greedy, &tape, opts);
    try std.testing.expect(taped.timed_out);
    try std.testing.expectEqual(@as(u32, 0), taped.moves);
    try std.testing.expect(taped.max_tile <= 4);
}

test "a timed-out parallel batch does not merge unfinished games (#336)" {
    var init_rng = std.Random.DefaultPrng.init(336);
    const start = Net.init(init_rng.random());
    var net = start;
    const out = try trainBatchOpts(&net, 337, 0, 4, 0.003, null, .{ .game_time_limit_ns = 0 });
    try std.testing.expectEqual(@as(?usize, 0), out.timed_out_game);
    try std.testing.expectEqual(@as(?usize, null), out.capped_game);
    try std.testing.expectEqual(@as(u32, 0), out.timed_out_score);
    try std.testing.expectEqual(@as(u32, 0), out.timed_out_moves);
    try std.testing.expectEqual(@as(u64, 0), out.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&start), std.mem.asBytes(&net));
}

test "a zero time limit also applies to staged training (#336)" {
    var rng = std.Random.DefaultPrng.init(336);
    const staged = try std.testing.allocator.create(Staged);
    defer std.testing.allocator.destroy(staged);
    Staged.initInto(staged, rng.random());
    const before = try std.testing.allocator.create(Staged);
    defer std.testing.allocator.destroy(before);
    before.* = staged.*;
    const game = trainGameStagedOpts(staged, rng.random(), 0.003, .{ .game_time_limit_ns = 0 });
    try std.testing.expect(game.capped);
    try std.testing.expect(game.timed_out);
    try std.testing.expectEqual(@as(u32, 0), game.moves);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(before), std.mem.asBytes(staged));
}

test "the 8 dihedral transforms are distinct for a non-symmetric board and compose back to identity" {
    const board: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 2, 0, 4, 0 },
        .{ 0, 8, 0, 16 },
    };
    const boards: [symmetry_count]Board = .{ transformBoard(0, board), transformBoard(1, board), transformBoard(2, board), transformBoard(3, board), transformBoard(4, board), transformBoard(5, board), transformBoard(6, board), transformBoard(7, board) };
    for (boards, 0..) |a, i| for (boards[i + 1 ..]) |b| {
        try std.testing.expect(!std.meta.eql(a, b));
    };
    // every transform has order 1, 2 or 4, so applying it 8 times is the identity
    for (0..symmetry_count) |k| {
        var b = board;
        for (0..8) |_| b = transformBoard(k, b);
        try std.testing.expectEqual(board, b);
    }
    // composition of two transforms is again one of the 8 (cell-index permutation group)
    for (0..symmetry_count) |a| for (0..symmetry_count) |b| for (0..core.BoardCellCount) |cell| {
        const composed = symmetryMap(a, symmetryMap(b, cell));
        var found = false;
        for (0..symmetry_count) |c| if (symmetryMap(c, cell) == composed) {
            found = true;
        };
        try std.testing.expect(found);
    };
}

test "forward on a transformed board equals forward with transformed weights" {
    var init_rng = std.Random.DefaultPrng.init(5);
    const net = Net.init(init_rng.random());
    var base_cache: Cache = .{};
    const base_value = forward(&net, sample_board, &base_cache);
    for (0..symmetry_count) |k| {
        // rotate the input rows the same way, then the two views of one position must agree
        var turned = net;
        for (0..core.BoardCellCount) |cell| for (0..levels) |level| {
            const to = symmetryMap(k, cell);
            turned.w1[to * levels + level] = net.w1[cell * levels + level];
        };
        var cache: Cache = .{};
        // same sum, different accumulation order: equal up to float noise
        try std.testing.expectApproxEqAbs(base_value, forward(&turned, transformBoard(k, sample_board), &cache), 1e-9);
    }
}

test "rsym rotates only the input and base draws nothing (#271)" {
    const board: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 2, 0, 4, 0 },
        .{ 0, 8, 0, 16 },
    };
    var prng = std.Random.DefaultPrng.init(271);
    const rng = prng.random();
    var seen: [symmetry_count]bool = @splat(false);
    for (0..256) |_| {
        const sym = updateSym(rng, .{ .rsym = true });
        try std.testing.expectEqual(@as(?usize, null), sym.next);
        const trained = symBoard(board, sym.after);
        var found = false;
        for (0..symmetry_count) |k| if (std.meta.eql(trained, transformBoard(k, board))) {
            seen[k] = true;
            found = true;
        };
        try std.testing.expect(found);
    }
    // 256 uniform draws over 8 transforms hit every orientation (no realistic chance of a miss)
    for (seen) |hit| try std.testing.expect(hit);
    // base returns the stored afterstate and consumes no rng, so two identical streams stay aligned
    var a = std.Random.DefaultPrng.init(271);
    var b = std.Random.DefaultPrng.init(271);
    try std.testing.expectEqual(board, symBoard(board, updateSym(a.random(), .{}).after));
    _ = updateSym(b.random(), .{});
    try std.testing.expectEqual(a.random().int(u64), b.random().int(u64));
}

test "rtgt trains the same transform's afterstate and next board (#273)" {
    const board: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 2, 0, 4, 0 },
        .{ 0, 8, 0, 16 },
    };
    const next_board: Board = .{
        .{ 4, 2, 0, 8 },
        .{ 16, 8, 4, 2 },
        .{ 0, 0, 16, 4 },
        .{ 2, 8, 0, 2 },
    };
    const FixedK = struct {
        k: usize,

        fn fill(self: *@This(), buf: []u8) void {
            // `uintLessThan(usize, 8)` is `(x * 8) >> 64`, so `k << 61` selects exactly k.
            const x: u64 = @as(u64, @intCast(self.k)) << 61;
            var bytes: [8]u8 = undefined;
            std.mem.writeInt(u64, &bytes, x, .little);
            for (buf, 0..) |*byte, i| byte.* = bytes[i % bytes.len];
        }
    };
    const NoCall = struct {
        fn fill(_: *@This(), _: []u8) void {
            @panic("rng should not be called");
        }
    };
    var init_rng = std.Random.DefaultPrng.init(273);
    const start = Net.init(init_rng.random());
    const reward = 12 / reward_scale;
    const spawned: GameState = .{ .board = next_board, .score = 0 };
    const next: Pick = .{ .dir = .left, .after = next_board, .reward = 0, .value = valueOf(&start, next_board) };
    const p: Pick = .{ .dir = .up, .after = board, .reward = reward, .value = 0 };
    const lr = 0.003;

    for (0..symmetry_count) |k| {
        var source = FixedK{ .k = k };
        var got = start;
        var got_cache: Cache = .{};
        var got_trace: Net = std.mem.zeroes(Net);
        const got_target = tdUpdate(&got, &got_cache, p, next, spawned, lr, std.Random.init(&source, FixedK.fill), .{ .rtgt = true }, &got_trace);

        const want_target = reward + valueOf(&start, transformBoard(k, next_board));
        var want = start;
        var want_cache: Cache = .{};
        var want_trace: Net = std.mem.zeroes(Net);
        trainStep(&want, &want_cache, transformBoard(k, board), want_target, lr, .{}, &want_trace);

        try std.testing.expectEqual(want_target, got_target);
        try std.testing.expectEqual(want, got);
    }

    // k = 0 is the untransformed update, i.e. base's one step; base must not draw
    var zero = FixedK{ .k = 0 };
    var got = start;
    var got_cache: Cache = .{};
    var got_trace: Net = std.mem.zeroes(Net);
    const got_target = tdUpdate(&got, &got_cache, p, next, spawned, lr, std.Random.init(&zero, FixedK.fill), .{ .rtgt = true }, &got_trace);
    var none = NoCall{};
    var base = start;
    var base_cache: Cache = .{};
    var base_trace: Net = std.mem.zeroes(Net);
    const base_target = tdUpdate(&base, &base_cache, p, next, spawned, lr, std.Random.init(&none, NoCall.fill), .{}, &base_trace);
    try std.testing.expectEqual(base_target, got_target);
    try std.testing.expectEqual(base, got);
}

test "rtgt rotates a terminal input but leaves its target at the reward (#273)" {
    const board: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 2, 0, 4, 0 },
        .{ 0, 8, 0, 16 },
    };
    const FixedK = struct {
        k: usize,

        fn fill(self: *@This(), buf: []u8) void {
            const x: u64 = @as(u64, @intCast(self.k)) << 61;
            var bytes: [8]u8 = undefined;
            std.mem.writeInt(u64, &bytes, x, .little);
            for (buf, 0..) |*byte, i| byte.* = bytes[i % bytes.len];
        }
    };
    var init_rng = std.Random.DefaultPrng.init(273);
    const start = Net.init(init_rng.random());
    const reward = 12 / reward_scale;
    const p: Pick = .{ .dir = .up, .after = board, .reward = reward, .value = 0 };
    const spawned: GameState = .{ .board = board, .score = 0 };
    const lr = 0.003;

    for (0..symmetry_count) |k| {
        var source = FixedK{ .k = k };
        var got = start;
        var got_cache: Cache = .{};
        var got_trace: Net = std.mem.zeroes(Net);
        const got_target = tdTerminalUpdate(&got, &got_cache, p, spawned, lr, std.Random.init(&source, FixedK.fill), .{ .rtgt = true }, &got_trace);

        var want = start;
        var want_cache: Cache = .{};
        var want_trace: Net = std.mem.zeroes(Net);
        trainStep(&want, &want_cache, transformBoard(k, board), reward, lr, .{}, &want_trace);

        try std.testing.expectEqual(reward, got_target);
        try std.testing.expectEqual(want, got);
    }
}

test "sym_leaf=false keeps the single-forward leaf and its own cache entry (#178)" {
    var prng = std.Random.DefaultPrng.init(178);
    const net = Net.init(prng.random());
    var scratch: Cache = .{};
    const plain = forwardLeaf(&net, sample_board, &scratch);
    var cache: ValueCache = .{};
    // the default search is the pre-#178 one: one forward pass, the same value as before
    var search: Search = .{ .vfn = .{ .single = &net }, .cache = &cache, .ply = 2 };
    try std.testing.expectEqual(plain, search.leaf(sample_board));
    try std.testing.expectEqual(@as(u64, 1), search.stats.leaves);
    // the averaged leaf is another value: a miss, not a hit on the single-forward entry
    search.sym_leaf = true;
    _ = search.leaf(sample_board);
    try std.testing.expectEqual(@as(u64, 2), search.stats.leaves);
    try std.testing.expectEqual(@as(u64, 0), search.stats.hits);
    // and the plain entry is still returned as a hit
    search.sym_leaf = false;
    try std.testing.expectEqual(plain, search.leaf(sample_board));
    try std.testing.expectEqual(@as(u64, 2), search.stats.leaves);
    try std.testing.expectEqual(@as(u64, 1), search.stats.hits);
    // the option-carrying entry points default to the same move as the pre-#178 ones
    var stats_a: Stats = .{};
    var stats_b: Stats = .{};
    var cache_a: ValueCache = .{};
    var cache_b: ValueCache = .{};
    const plain_move = bestMoveWithCache(&net, mid_board, .deep, &stats_a, &cache_a);
    const opts_move = bestMoveWithCacheValueOpts(.{ .single = &net }, mid_board, .deep, &stats_b, &cache_b, .{});
    try std.testing.expectEqual(plain_move, opts_move);
    try std.testing.expectEqual(stats_a.leaves, stats_b.leaves);
}

test "sym_leaf averages the 8 dihedral transforms of the leaf (#178)" {
    var prng = std.Random.DefaultPrng.init(1178);
    const net = Net.init(prng.random());
    var cache: ValueCache = .{};
    var search: Search = .{ .vfn = .{ .single = &net }, .cache = &cache, .ply = 2, .sym_leaf = true };
    const got = search.leaf(mid_board.board);
    // expected: the 8 transformed boards, forwarded one by one
    var total: f64 = 0;
    for (0..symmetry_count) |k| {
        var c: Cache = .{};
        total += forward(&net, transformBoard(k, mid_board.board), &c);
    }
    try std.testing.expectApproxEqAbs(total / @as(f64, @floatFromInt(symmetry_count)), got, 1e-12);
    // one leaf, not eight: the averaging is inside the leaf counter
    try std.testing.expectEqual(@as(u64, 1), search.stats.leaves);
}

test "sym_leaf of a dihedrally symmetric board equals one forward (#178)" {
    var prng = std.Random.DefaultPrng.init(2178);
    const net = Net.init(prng.random());
    // constant on each D4 orbit (corners, edges, inner 2x2), so all 8 transforms leave it alone
    const symmetric: Board = .{
        .{ 2, 4, 4, 2 },
        .{ 4, 8, 8, 4 },
        .{ 4, 8, 8, 4 },
        .{ 2, 4, 4, 2 },
    };
    for (0..symmetry_count) |k| try std.testing.expectEqual(symmetric, transformBoard(k, symmetric));
    var cache: ValueCache = .{};
    var search: Search = .{ .vfn = .{ .single = &net }, .cache = &cache, .ply = 2, .sym_leaf = true };
    var scratch: Cache = .{};
    try std.testing.expectApproxEqAbs(forward(&net, symmetric, &scratch), search.leaf(symmetric), 1e-12);
}

/// one short game under an `id_budget`, with its move sequence and its leaf count. The value
/// cache lives for the whole game, exactly as in `playWithOptsValue`.
const IdGame = struct {
    moves: [64]Direction = undefined,
    len: usize = 0,
    leaves: u64 = 0,
};

fn playIdGame(vfn: Value, seed: u64, budget: usize, max_moves: usize) IdGame {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var state = GameState.gameStart(rng);
    var cache: ValueCache = .{};
    var out: IdGame = .{};
    while (out.len < max_moves) {
        var stats: Stats = .{};
        const dir = bestMoveWithCacheValueOpts(vfn, state, .deep, &stats, &cache, .{ .id_budget = budget }) orelse break;
        out.moves[out.len] = dir;
        out.len += 1;
        out.leaves += stats.leaves;
        _ = state.move(dir, rng);
    }
    return out;
}

test "id_budget picks the same moves at the same seed and budget (#183)" {
    var prng = std.Random.DefaultPrng.init(1183);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    // same seed, same budget, twice: the move order and the leaf counts match exactly (no wall clock,
    // no rng inside the search)
    const a = playIdGame(vfn, 183, 5_000, 6);
    const b = playIdGame(vfn, 183, 5_000, 6);
    try std.testing.expect(a.len > 0);
    try std.testing.expectEqualSlices(Direction, a.moves[0..a.len], b.moves[0..b.len]);
    try std.testing.expectEqual(a.leaves, b.leaves);
}

test "id_budget 0 still returns a legal move (#183)" {
    var prng = std.Random.DefaultPrng.init(2183);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var stats: Stats = .{};
    var cache: ValueCache = .{};
    const dir = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &stats, &cache, .{ .id_budget = 0 }) orelse
        return error.TestUnexpectedResult;
    // the fallback spends nothing and the move is legal
    try std.testing.expectEqual(@as(u64, 0), stats.leaves);
    var next = mid_board;
    try std.testing.expect(next.slide(dir).changed);
    // and a dead board still answers null, budget or not
    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    var dead_cache: ValueCache = .{};
    try std.testing.expectEqual(@as(?Direction, null), bestMoveWithCacheValueOpts(vfn, dead, .deep, &stats, &dead_cache, .{ .id_budget = 0 }));
}

test "id_budget adopts a monotonically deeper ply as the budget grows (#183)" {
    var prng = std.Random.DefaultPrng.init(3183);
    const net = Net.init(prng.random());
    const vfn: Value = .{ .single = &net };
    var previous: u8 = 0;
    var deepest: u8 = 0;
    // a fresh cache per budget: what a budget buys must not depend on an earlier run's entries
    for ([_]usize{ 0, 200, 2_000, 20_000 }) |budget| {
        var stats: Stats = .{};
        var cache: ValueCache = .{};
        const got = deepMoveId(vfn, mid_board, &stats, &cache, null, phaseDepth(.deep, mid_board.board), budget, false, null, 0, null);
        try std.testing.expect(got.ply >= previous);
        try std.testing.expectEqual(got.leaves, stats.leaves);
        previous = got.ply;
        deepest = @max(deepest, got.ply);
    }
    // 20k leaves is more than one 2-ply tree here, so at least one iteration completed
    try std.testing.expect(deepest >= 2);
}

test "TD(lambda) trace on a two-step sequence applies the eligibility-weighted update" {
    var init_rng = std.Random.DefaultPrng.init(13);
    const start_net = Net.init(init_rng.random());
    const board1 = sample_board;
    const board2: Board = .{
        .{ 0, 2, 0, 0 },
        .{ 4, 0, 0, 8 },
        .{ 0, 0, 16, 0 },
        .{ 0, 0, 0, 32 },
    };
    const target1: f64 = 0.5;
    const target2: f64 = 1.0;
    const lr: f64 = 0.01;
    const lambda: f64 = 0.7;

    var net = start_net;
    var trace: Net = std.mem.zeroes(Net);
    var cache: Cache = .{};

    var g1: Net = undefined;
    var d1: f64 = undefined;
    _ = forward(&net, board1, &cache);
    g1 = gradOf(&net, &cache);
    d1 = cache.out - target1;
    trainTrace(&net, &cache, target1, lr, &trace, lambda);

    // second step: eligibility is lambda * grad1 + grad2 (gamma = 1)
    var g2: Net = undefined;
    var d2: f64 = undefined;
    _ = forward(&net, board2, &cache);
    g2 = gradOf(&net, &cache);
    d2 = cache.out - target2;
    trainTrace(&net, &cache, target2, lr, &trace, lambda);

    const w0 = flat(@constCast(&start_net));
    const w = flat(&net);
    const p1 = flat(&g1);
    const p2 = flat(&g2);
    for (w0, w, p1, p2) |start, got, grad1, grad2| {
        const expected = start - lr * d1 * grad1 - lr * d2 * (lambda * grad1 + grad2);
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }
}

test "lambda=0 trace update matches the plain TD(0) step" {
    var init_rng = std.Random.DefaultPrng.init(14);
    const start_net = Net.init(init_rng.random());
    var a = start_net;
    var b = start_net;
    var trace: Net = std.mem.zeroes(Net);
    var cache_a: Cache = .{};
    var cache_b: Cache = .{};
    _ = forward(&a, sample_board, &cache_a);
    _ = forward(&b, sample_board, &cache_b);
    train(&a, &cache_a, 0.7, 0.01);
    trainTrace(&b, &cache_b, 0.7, 0.01, &trace, 0);
    // Same update, but `train` applies it once per active row while the trace accumulates duplicates,
    // so the two differ only by float associativity.
    for (flat(&a), flat(&b)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-15);
}

test "one symmetry step equals eight separate transformed TD(0) steps" {
    var init_rng = std.Random.DefaultPrng.init(15);
    const start_net = Net.init(init_rng.random());
    var together = start_net;
    var manual = start_net;
    var cache: Cache = .{};
    var trace: Net = std.mem.zeroes(Net);
    trainStep(&together, &cache, sample_board, 0.9, 0.001, .{ .symmetry = true }, &trace);
    for (0..symmetry_count) |k| {
        var c: Cache = .{};
        _ = forward(&manual, transformBoard(k, sample_board), &c);
        train(&manual, &c, 0.9, 0.001);
    }
    for (flat(&manual), flat(&together)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-15);
}

/// Unclipped averaged symmetry gradient of one afterstate: mean over the 8 transforms of
/// (V(k) - target) * grad V(k), every transform evaluated on the same (unmodified) `net`.
/// Test-only, deliberately not shared with `trainSymBatch` so the tests compare two computations.
fn avgSymGrad(net: *const Net, after: Board, target: f64) Net {
    var g = std.mem.zeroes(Net);
    var cache: Cache = .{};
    for (0..symmetry_count) |k| {
        const v = forward(net, transformBoard(k, after), &cache);
        const step = gradOf(net, &cache);
        for (flat(&g), flat(@constCast(&step))) |*acc, x| acc.* += (v - target) * x;
    }
    for (flat(&g)) |*acc| acc.* /= @as(f64, @floatFromInt(symmetry_count));
    return g;
}

test "one symbatch step equals the averaged symmetry gradient applied once" {
    var init_rng = std.Random.DefaultPrng.init(16);
    var start = Net.init(init_rng.random());
    var batched = start;
    var cache: Cache = .{};
    var trace: Net = std.mem.zeroes(Net);
    trainStep(&batched, &cache, sample_board, 0.4, 0.01, .{ .sym_batch = true }, &trace);

    var g = avgSymGrad(&start, sample_board, 0.4);
    for (flat(&batched), flat(&start), flat(&g)) |got, w0, grad| try std.testing.expectApproxEqAbs(w0 - 0.01 * grad, got, 1e-15);
}

test "one symbatch step differs from the eight sequential symmetry steps" {
    var init_rng = std.Random.DefaultPrng.init(17);
    const start = Net.init(init_rng.random());
    var batched = start;
    var sequential = start;
    var cache: Cache = .{};
    var trace: Net = std.mem.zeroes(Net);
    trainStep(&batched, &cache, sample_board, 0.4, 0.01, .{ .sym_batch = true }, &trace);
    trainStep(&sequential, &cache, sample_board, 0.4, 0.01, .{ .symmetry = true }, &trace);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&batched), std.mem.asBytes(&sequential)));
    for (flat(&batched)) |w| try std.testing.expect(std.math.isFinite(w));
}

test "a large averaged gradient is clipped to the module norm" {
    var init_rng = std.Random.DefaultPrng.init(18);
    var start = Net.init(init_rng.random());
    var batched = start;
    var cache: Cache = .{};
    var trace: Net = std.mem.zeroes(Net);
    const target: f64 = 100;
    trainStep(&batched, &cache, sample_board, target, 0.001, .{ .sym_batch = true }, &trace);

    var g = avgSymGrad(&start, sample_board, target);
    var g2: f64 = 0;
    for (flat(&g)) |x| g2 += x * x;
    try std.testing.expect(@sqrt(g2) > 10 * sym_batch_clip);

    var d2: f64 = 0;
    for (flat(&start), flat(&batched)) |w0, w| {
        const delta = w - w0;
        d2 += delta * delta;
    }
    try std.testing.expectApproxEqRel(0.001 * sym_batch_clip, @sqrt(d2), 1e-12);
}

test "scaleInit multiplies the initial weights by the scale (#107)" {
    var rng_a = std.Random.DefaultPrng.init(7);
    const plain = Net.init(rng_a.random());
    var rng_b = std.Random.DefaultPrng.init(7);
    var optimistic = Net.init(rng_b.random());
    scaleInit(&optimistic, 4);
    try std.testing.expectEqual(plain.w1[3][5] * 4, optimistic.w1[3][5]);
    try std.testing.expectEqual(plain.w2[0][1] * 4, optimistic.w2[0][1]);
    try std.testing.expectEqual(plain.w3[2] * 4, optimistic.w3[2]);
    try std.testing.expect(optimistic.b1[0] == plain.b1[0]);
}

fn heapTailHead(allocator: std.mem.Allocator, base: *const Net) !*TailHead {
    const self = try allocator.create(TailHead);
    self.initFrom(base);
    return self;
}

test "TailHead switches at 8192 and starts equal to the base output" {
    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    base.b3 = 0.25;
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);

    var board: Board = @splat(@splat(0));
    board[0][0] = 4096;
    try std.testing.expect(!usesTerminalHead(board));
    var base_cache: Cache = .{};
    try std.testing.expectEqual(forward(base, board, &base_cache), tail.forward(board));
    board[0][0] = 8192;
    try std.testing.expect(usesTerminalHead(board));
    try std.testing.expectEqual(forward(base, board, &base_cache), tail.forward(board));
}

test "TailHead.train changes only the terminal output head" {
    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    base.b2[0] = 1;
    const pristine = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(pristine);
    pristine.* = base.*;
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);
    const opening_before = tail.terminal_b3;

    var opening: Board = @splat(@splat(0));
    opening[0][0] = 512;
    _ = tail.train(opening, null, 1, 0.1);
    try std.testing.expectEqual(opening_before, tail.terminal_b3);

    var terminal: Board = @splat(@splat(0));
    terminal[0][0] = 8192;
    const before = tail.forward(terminal);
    const err = tail.train(terminal, null, 1, 0.1);
    try std.testing.expectApproxEqAbs(@as(f64, 1) - before, err, 1e-12);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(pristine), std.mem.asBytes(&tail.base));
    try std.testing.expect(tail.terminal_b3 != opening_before);
    try std.testing.expect(tail.terminal_w3[0] != 0);
    var cache: Cache = .{};
    try std.testing.expectEqual(forward(base, opening, &cache), tail.forward(opening));
}

test "tail-head game training starts from risk dump but keeps the trunk frozen" {
    var dump: Dump = .{};
    var board: Board = @splat(@splat(2));
    board[0][0] = 8192;
    board[3][3] = 0;
    dump.offerRisk(board, 0);
    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);
    var rng = std.Random.DefaultPrng.init(41);
    const result = try trainGameTailHeadOpts(tail, rng.random(), 0.003, null, .{
        .restart_percent = 100,
        .risk_restart = true,
        .dump = &dump,
    });
    try std.testing.expect(result.moves > 0);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(base), std.mem.asBytes(&tail.base));
    try std.testing.expect(tail.terminal_b3 != 0);
    var cache: Cache = .{};
    var opening: Board = @splat(@splat(0));
    opening[0][0] = 1024;
    try std.testing.expectEqual(forward(base, opening, &cache), tail.forward(opening));
}

test "tail-head weights round trip and stay separate from the single-net file" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/tail.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);
    tail.terminal_w3[3] = 0.5;
    tail.terminal_b3 = -0.25;
    try tail.saveFile(io, std.testing.allocator, path);
    const loaded = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(loaded);
    try loaded.loadFile(io, std.testing.allocator, path);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&tail.base), std.mem.asBytes(&loaded.base));
    try std.testing.expectEqualSlices(f64, &tail.terminal_w3, &loaded.terminal_w3);
    try std.testing.expectEqual(tail.terminal_b3, loaded.terminal_b3);

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(tail_head_file_len + 1));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, tail_head_file_len), bytes.len);
    try std.testing.expectEqualStrings("2048-TH\x00", bytes[0..8]);
    try std.testing.expectError(error.WrongWeightFileSize, parse(bytes));
}

test "TailHead32 evaluation follows the same terminal selector" {
    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    base.b3 = 0.125;
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);
    tail.terminal_b3 = 0.5;
    const narrow = try std.testing.allocator.create(TailHead32);
    defer std.testing.allocator.destroy(narrow);
    narrow.initFrom(tail);

    var opening: Board = @splat(@splat(0));
    opening[0][0] = 2048;
    var terminal = opening;
    terminal[0][1] = 8192;
    var cache: Cache = .{};
    try std.testing.expectApproxEqAbs(valueAt(.{ .tail_head = tail }, opening, &cache), valueAt(.{ .tail_head32 = narrow }, opening, &cache), 1e-5);
    try std.testing.expectApproxEqAbs(valueAt(.{ .tail_head = tail }, terminal, &cache), valueAt(.{ .tail_head32 = narrow }, terminal, &cache), 1e-5);
}

test "bestMove accepts TailHead values" {
    const base = try std.testing.allocator.create(Net);
    defer std.testing.allocator.destroy(base);
    base.* = std.mem.zeroes(Net);
    const tail = try heapTailHead(std.testing.allocator, base);
    defer std.testing.allocator.destroy(tail);
    var state = GameState.initEmpty();
    state.board[0][0] = 8192;
    try std.testing.expect(bestMoveValue(.{ .tail_head = tail }, state, .greedy) != null);
}

test "stageOfEmpties maps empty-cell counts to the 7 stages" {
    const cases = [_]struct { empties: usize, stage: usize }{
        .{ .empties = 0, .stage = 0 },
        .{ .empties = 2, .stage = 0 },
        .{ .empties = 3, .stage = 1 },
        .{ .empties = 4, .stage = 1 },
        .{ .empties = 5, .stage = 2 },
        .{ .empties = 6, .stage = 2 },
        .{ .empties = 7, .stage = 3 },
        .{ .empties = 8, .stage = 3 },
        .{ .empties = 9, .stage = 4 },
        .{ .empties = 10, .stage = 4 },
        .{ .empties = 11, .stage = 5 },
        .{ .empties = 12, .stage = 5 },
        .{ .empties = 13, .stage = 6 },
        .{ .empties = 16, .stage = 6 },
    };
    for (cases) |c| try std.testing.expectEqual(c.stage, stageOfEmpties(c.empties));
    try std.testing.expectEqual(@as(usize, 7), stage_count);
    // out-of-range empties clamp to the last stage instead of indexing past `nets`
    try std.testing.expectEqual(@as(usize, 6), stageOfEmpties(17));
}

/// `Staged` is `stage_count` (7) nets — ~2 MB at the 128/32 default of — so it has to live on the
/// heap: the test runner and `main` stacks overflowed once the shipped width doubled.
pub fn heapStaged(allocator: std.mem.Allocator, rng: std.Random) !*Staged {
    const self = try allocator.create(Staged);
    Staged.initInto(self, rng);
    return self;
}

test "Staged.forward reads the net of the board's own stage" {
    var prng = std.Random.DefaultPrng.init(11);
    const staged = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(staged);
    const full = boardWithEmpties(16); // stage 6
    const dense = boardWithEmpties(1); // stage 0
    const full_before = staged.forward(full);
    const dense_before = staged.forward(dense);
    // b3 is added straight to the output, so bumping one stage's b3 shifts only that stage.
    // SIMD lane reduction can differ from scalar addition by one ulp, so test the contract, not bits.
    staged.nets[0].b3 += 1;
    try std.testing.expectApproxEqAbs(full_before, staged.forward(full), 1e-12);
    try std.testing.expectApproxEqAbs(dense_before + 1, staged.forward(dense), 1e-12);
}

test "Staged.train updates only the destination afterstate's stage" {
    var prng = std.Random.DefaultPrng.init(13);
    const staged = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(staged);
    const after = boardWithEmpties(16); // stage 6, the net that gets the step
    const next = boardWithEmpties(1); // stage 0, read for the target only
    // the 7-net copy also has to be heap allocated (14 MB of stack otherwise)
    const pristine = try std.testing.allocator.create(Staged);
    defer std.testing.allocator.destroy(pristine);
    @memcpy(std.mem.asBytes(pristine), std.mem.asBytes(staged));
    const before = staged.forward(after);
    const err = staged.train(after, next, 0.5, 0.01);
    const target = 0.5 + pristine.forward(next);
    try std.testing.expectApproxEqAbs(target - before, err, 1e-12);
    for (staged.nets, pristine.nets, 0..) |a, b, k| {
        const changed = !std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
        try std.testing.expectEqual(k == 6, changed);
    }
    // the step moves V(after) toward the target
    try std.testing.expect(@abs(staged.forward(after) - target) < @abs(before - target));
}

test "Staged.train with a terminal step uses the reward alone" {
    var prng = std.Random.DefaultPrng.init(15);
    const staged = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(staged);
    const after = boardWithEmpties(4); // stage 1
    const before = staged.forward(after);
    const err = staged.train(after, null, -1, 0.01);
    try std.testing.expectApproxEqAbs(-1 - before, err, 1e-12);
}

test "staged weights round trip and stay separate from the single-net file" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/mstd.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var prng = std.Random.DefaultPrng.init(17);
    const staged = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(staged);
    try staged.saveFile(io, std.testing.allocator, path);
    const loaded = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(loaded);
    try loaded.loadFile(io, std.testing.allocator, path);
    for (staged.nets, loaded.nets) |a, b| try std.testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));

    // the staged file is its own format, so the single-net reader still rejects it
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(staged_file_len + 1));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, staged_file_len), bytes.len);
    try std.testing.expectEqualStrings("2048-MS\x00", bytes[0..8]);
    try std.testing.expectError(error.WrongWeightFileSize, parse(bytes));

    // and the staged reader rejects a single-net file
    const single_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/net.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(single_path);
    try save(&Net.init(prng.random()), io, single_path);
    try std.testing.expectError(error.WrongWeightFileSize, loaded.loadFile(io, std.testing.allocator, single_path));
}

test "bestMove and play accept the staged value" {
    var prng = std.Random.DefaultPrng.init(29);
    const staged = try heapStaged(std.testing.allocator, prng.random());
    defer std.testing.allocator.destroy(staged);
    const value: Value = .{ .staged = staged };
    const dead: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    try std.testing.expectEqual(@as(?Direction, null), bestMoveValue(value, dead, .greedy));
    var rng = std.Random.DefaultPrng.init(31);
    const result = playValue(value, rng.random(), .greedy);
    try std.testing.expect(result.moves > 0);
}

/// One recorded game's tape: 8192 spawns × 8 bytes per `Spawn` = 64 KiB since .
const tape_capacity = 8192;

test "spawn tape records and replays the same game" {
    var prng = std.Random.DefaultPrng.init(37);
    const net = Net.init(prng.random());
    const value: Value = .{ .single = &net };

    // recording draws a uniform number per spawn instead of an index out of the hole count, so it
    // no longer reproduces `playValue`'s game byte for byte; what has to hold is that the tape *is* the
    // game, i.e. a replay of it is identical whatever rng the replay starts from.
    var buf: [tape_capacity]Spawn = undefined;
    var rec_rng = std.Random.DefaultPrng.init(1234);
    var tape = Tape.initRecord(&buf);
    const recorded = playTapedValue(value, rec_rng.random(), .greedy, &tape);
    try std.testing.expect(recorded.moves > 0);
    // one spawn per move plus the two start tiles (one less when the board fills on the last move)
    try std.testing.expect(tape.len <= recorded.moves + 2 and tape.len >= recorded.moves + 1);

    // and a replay from a *different* rng seed is the same game: the tape, not the rng, drives the spawns
    var replay_rng = std.Random.DefaultPrng.init(99);
    var replay_tape = Tape.initReplay(buf[0..tape.len]);
    const replayed = playTapedValue(value, replay_rng.random(), .greedy, &replay_tape);
    try std.testing.expectEqual(recorded.score, replayed.score);
    try std.testing.expectEqual(recorded.moves, replayed.moves);
    try std.testing.expectEqual(recorded.board, replayed.board);
    try std.testing.expectEqual(tape.len, replay_tape.cursor);
}

test "tape replay takes the recorded slot among the empty cells (#235, #237)" {
    // A board whose first empty cell in row-major order is (0,2): the old code placed the replayed tile
    // there whenever the recorded cell was taken, which is the bias remove.
    var state = core.GameState.initEmpty();
    state.board[0][0] = 2;
    state.board[0][1] = 2;
    state.board[1][0] = 4;
    // 13 holes left; ask for the 4th (index 3)
    var spawns = [_]Spawn{Spawn.at(Spawn.pickFor(3, 13), 4)};
    var tape = Tape.initReplay(&spawns);
    var prng = std.Random.DefaultPrng.init(7);
    try std.testing.expect(tape.spawn(&state, prng.random()));
    // empties are (0,2), (0,3), (1,1), (1,2), ... so slot 3 is (1,2)
    try std.testing.expectEqual(@as(core.Tile, 0), state.board[0][2]);
    try std.testing.expectEqual(@as(core.Tile, 0), state.board[0][3]);
    try std.testing.expectEqual(@as(core.Tile, 0), state.board[1][1]);
    try std.testing.expectEqual(@as(core.Tile, 4), state.board[1][2]);
    // the same number on a board with one hole left still lands, in that hole
    var spawns2 = [_]Spawn{Spawn.at(Spawn.pickFor(3, 13), 2)};
    var tape2 = Tape.initReplay(&spawns2);
    var small = core.GameState.initEmpty();
    for (0..core.BoardSize) |row| for (0..core.BoardSize) |col| {
        if (!(row == 2 and col == 3)) small.board[row][col] = 2;
    };
    try std.testing.expect(tape2.spawn(&small, prng.random()));
    try std.testing.expectEqual(@as(core.Tile, 2), small.board[2][3]);
}

test "common random picks give each board an almost-uniform hole (#237)" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Spawn));
    // For floor(p*n/2^32), hole k owns integer picks [ceil(k*2^32/n), ceil((k+1)*2^32/n)).
    // Check each bucket's endpoints and size for every possible hole count on a 4x4 board.
    const universe: u64 = @as(u64, 1) << 32;
    var n: usize = 1;
    while (n <= 16) : (n += 1) {
        var total: u64 = 0;
        var min_width: u64 = universe;
        var max_width: u64 = 0;
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const count: u64 = @intCast(n);
            const lo = ((@as(u64, @intCast(k)) * universe) + count - 1) / count;
            const hi = ((@as(u64, @intCast(k + 1)) * universe) + count - 1) / count;
            try std.testing.expectEqual(k, Spawn.slotFor(@intCast(lo), n));
            try std.testing.expectEqual(k, Spawn.slotFor(@intCast(hi - 1), n));
            const bucket_width = hi - lo;
            total += bucket_width;
            min_width = @min(min_width, bucket_width);
            max_width = @max(max_width, bucket_width);
        }
        try std.testing.expectEqual(universe, total);
        try std.testing.expect(max_width - min_width <= 1);
    }

    // If A has 4 holes and B has 2, the four equal-sized A buckets pair into two equal-sized B buckets.
    var lower: usize = 0;
    var upper: usize = 0;
    for (0..4) |a_slot| {
        const pick = Spawn.pickFor(a_slot, 4);
        switch (Spawn.slotFor(pick, 2)) {
            0 => lower += 1,
            1 => upper += 1,
            else => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expectEqual(@as(usize, 2), lower);
    try std.testing.expectEqual(@as(usize, 2), upper);
}

test "recording with no tape capacity does not change the game or rng (#237)" {
    var init_rng = std.Random.DefaultPrng.init(37);
    const net = Net.init(init_rng.random());
    const value: Value = .{ .single = &net };

    var empty: [0]Spawn = .{};
    var enough: [tape_capacity]Spawn = undefined;
    var no_capacity_rng = std.Random.DefaultPrng.init(77);
    var enough_capacity_rng = std.Random.DefaultPrng.init(77);
    var no_capacity = Tape.initRecord(&empty);
    var enough_capacity = Tape.initRecord(&enough);
    const short = playTapedValue(value, no_capacity_rng.random(), .greedy, &no_capacity);
    const recorded = playTapedValue(value, enough_capacity_rng.random(), .greedy, &enough_capacity);

    try std.testing.expectEqual(recorded, short);
    try std.testing.expectEqual(@as(usize, 0), no_capacity.len);
    try std.testing.expect(enough_capacity.len > 0);
    try std.testing.expectEqual(no_capacity_rng.random().int(u64), enough_capacity_rng.random().int(u64));
}

test "recording preserves the raw common pick across different hole counts (#237)" {
    const ByteStream = struct {
        bytes: [5]u8,
        cursor: usize = 0,

        fn fill(self: *@This(), output: []u8) void {
            for (output) |*byte| {
                byte.* = self.bytes[self.cursor];
                self.cursor += 1;
            }
        }
    };

    const picks = [_]u32{ 0x7000_0000, 0x9000_0000 };
    var a_slots: [2]usize = undefined;
    var b_slots: [2]usize = undefined;
    for (picks, 0..) |pick, i| {
        // A has 3 holes and B has 2. These picks select the same A hole but different B holes.
        var state_a = GameState.initEmpty();
        for (0..core.BoardSize) |row| for (0..core.BoardSize) |col| {
            if (!(row == 0 and col < 3)) state_a.board[row][col] = 2;
        };
        const bytes = [_]u8{
            @truncate(pick),
            @truncate(pick >> 8),
            @truncate(pick >> 16),
            @truncate(pick >> 24),
            27, // bounded tile-value draw returns 1 and spawns a 2
        };
        var source = ByteStream{ .bytes = bytes };
        const rng = std.Random.init(&source, ByteStream.fill);
        var spawns: [1]Spawn = undefined;
        var record = Tape.initRecord(&spawns);
        try std.testing.expect(record.spawn(&state_a, rng));
        try std.testing.expectEqual(@as(usize, 1), record.len);
        try std.testing.expectEqual(pick, spawns[0].pick);
        a_slots[i] = Spawn.slotFor(spawns[0].pick, 3);

        var state_b = GameState.initEmpty();
        for (0..core.BoardSize) |row| for (0..core.BoardSize) |col| {
            if (!(row == 0 and col < 2)) state_b.board[row][col] = 2;
        };
        var replay = Tape.initReplay(&spawns);
        var replay_rng = std.Random.DefaultPrng.init(9);
        try std.testing.expect(replay.spawn(&state_b, replay_rng.random()));
        b_slots[i] = Spawn.slotFor(spawns[0].pick, 2);
        try std.testing.expectEqual(@as(core.Tile, 2), state_b.board[0][b_slots[i]]);
    }
    try std.testing.expectEqual(a_slots[0], a_slots[1]);
    try std.testing.expect(a_slots[0] == 1);
    try std.testing.expect(b_slots[0] != b_slots[1]);
}

test "pairStats gives the paired mean and standard error over games" {
    const diffs = [_]f64{ 100, 200, 300 };
    const r = pairStats(&diffs);
    try std.testing.expectEqual(@as(usize, 3), r.games);
    try std.testing.expectApproxEqAbs(@as(f64, 200), r.mean, 1e-12);
    // sample variance 10,000 over 3 games: stderr = sqrt(10,000 / 3)
    try std.testing.expectApproxEqAbs(@sqrt(10000.0 / 3.0), r.stderr, 1e-12);
    try std.testing.expectEqual(@as(usize, 3), r.better);
    try std.testing.expectEqual(@as(usize, 0), r.worse);

    // signs: B wins on one game, loses on two, ties on one and does not count it
    const signed = [_]f64{ -5000, 2500, -1000, 0 };
    const s = pairStats(&signed);
    try std.testing.expectApproxEqAbs(@as(f64, -875), s.mean, 1e-12);
    try std.testing.expectEqual(@as(usize, 1), s.better);
    try std.testing.expectEqual(@as(usize, 2), s.worse);

    // an empty run has no statistics and must not divide by zero
    const none = pairStats(&.{});
    try std.testing.expectEqual(@as(usize, 0), none.games);
    try std.testing.expectEqual(@as(f64, 0), none.mean);
    try std.testing.expectEqual(@as(f64, 0), none.stderr);
}

test "Teachers round-trips boards and targets through the file format (#175)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/teachers.tch", .{tmp.sub_path});
    defer std.testing.allocator.free(path);

    var board_a: Board = @splat(@splat(0));
    board_a[0][0] = 4096;
    board_a[3][3] = 512;
    var board_b: Board = @splat(@splat(0));
    board_b[1][2] = 8192;
    board_b[1][3] = 2;
    const teachers = try std.testing.allocator.create(Teachers);
    defer std.testing.allocator.destroy(teachers);
    teachers.* = .{};
    teachers.append(board_a, 1.5);
    teachers.append(board_b, -0.25);
    try teachers.save(io, std.testing.allocator, path);

    var back = try std.testing.allocator.create(Teachers);
    defer std.testing.allocator.destroy(back);
    back.* = .{};
    try back.load(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(usize, 2), back.len);
    try std.testing.expectEqual(board_a, back.boardAt(0));
    try std.testing.expectEqual(board_b, back.boardAt(1));
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), back.targetAt(0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, -0.25), back.targetAt(1), 1e-6);

    // header, then 20 bytes per entry
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1 << 20));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(teacher_header_len + 2 * teacher_entry_len, bytes.len);
    try std.testing.expectEqualStrings(teacher_magic, bytes[0..8]);
}

test "Teachers encodes the fixed boards and targets to the same bytes as before the refactor" {
    const teachers = try std.testing.allocator.create(Teachers);
    defer std.testing.allocator.destroy(teachers);
    teachers.* = .{};
    var board_a: Board = @splat(@splat(0));
    board_a[0][0] = 4096;
    board_a[3][3] = 512;
    var board_b: Board = @splat(@splat(0));
    board_b[1][2] = 8192;
    board_b[1][3] = 2;
    teachers.append(board_a, 1.5);
    teachers.append(board_b, -0.25);

    // magic, count 2, then each 16-byte log2 board with the f32 target after it — recorded before the
    // cursor refactor (1.5 = 0x3fc00000, -0.25 = 0xbe800000).
    const golden = [_]u8{
        0x32, 0x30, 0x34, 0x38, 0x2d, 0x54, 0x43, 0x48, 0x02, 0x00, 0x00, 0x00,
        0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0xc0, 0x3f, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x0d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x80, 0xbe,
    };
    var bytes: [golden.len]u8 = undefined;
    teachers.encodeInto(&bytes);
    try std.testing.expectEqualSlices(u8, &golden, &bytes);
}

/// `Teachers` is ~40 MB (32 dumps), so tests heap allocate it, like `nn_main` does.
pub fn testTeachers() !*Teachers {
    const t = try std.testing.allocator.create(Teachers);
    t.* = .{};
    return t;
}

test "Teachers parse rejects a wrong magic, a truncated file and an oversized count (#175)" {
    const buffer = try testTeachers();
    defer std.testing.allocator.destroy(buffer);
    var bytes: [teacher_header_len + teacher_entry_len]u8 = @splat(0);
    @memcpy(bytes[0..8], "2048-XXX");
    try std.testing.expectError(error.BadTeacherMagic, buffer.parse(&bytes));
    @memcpy(bytes[0..8], teacher_magic);
    std.mem.writeInt(u32, bytes[8..12], 1, .little);
    try std.testing.expectError(error.WrongTeacherFileSize, buffer.parse(bytes[0 .. bytes.len - 1]));
    std.mem.writeInt(u32, bytes[8..12], @intCast(teacher_cap + 1), .little);
    try std.testing.expectError(error.TeacherTooLarge, buffer.parse(&bytes));
}

test "computeTeachers prices each stored afterstate with one spawn (#175)" {
    var prng = std.Random.DefaultPrng.init(71);
    const rng = prng.random();
    const net = Net.init(rng);
    var dump: Dump = .{};
    var deep: Board = @splat(@splat(0));
    deep[0][0] = 4096;
    deep[0][1] = 4096;
    dump.append(deep);
    var pass_a = std.Random.DefaultPrng.init(73);
    const buffer = try testTeachers();
    defer std.testing.allocator.destroy(buffer);
    computeTeachers(&net, buffer, &dump, pass_a.random(), .deep3);
    try std.testing.expectEqual(@as(usize, 1), buffer.len);
    // the sample's input is the stored afterstate itself: `V` is only ever consumed on afterstates, so
    // the spawn belongs to the target's search and not to the board the gradient sees
    try std.testing.expectEqual(deep, buffer.boardAt(0));
    // ... and the target is priced one spawn deeper than the input board
    var priced = GameState{ .board = deep, .score = 0 };
    var pass_c = std.Random.DefaultPrng.init(73);
    _ = priced.spawnRandomTile(pass_c.random());
    try std.testing.expectApproxEqAbs(
        teacherValue(.{ .single = &net }, priced, .deep3, false),
        buffer.targetAt(0),
        1e-6,
    );
    // the same seed reproduces the same pass
    const again = try testTeachers();
    defer std.testing.allocator.destroy(again);
    var pass_b = std.Random.DefaultPrng.init(73);
    computeTeachers(&net, again, &dump, pass_b.random(), .deep3);
    try std.testing.expectEqual(buffer.boardAt(0), again.boardAt(0));
    try std.testing.expectApproxEqAbs(buffer.targetAt(0), again.targetAt(0), 1e-12);
}

/// test scorers: +1 for an afterstate that kept a tile in the top-left cell (the `left` move of
/// `post_spawn_board`), 0 otherwise.
fn rerankPrefersLeft(board: Board) f64 {
    return if (board[0][0] != 0) 1 else 0;
}

/// test scorer: +1 for an afterstate whose top-left cell is empty (the `right` move).
fn rerankPrefersRight(board: Board) f64 {
    return if (board[0][0] == 0) 1 else 0;
}

test "rerank = null keeps the plain 2-ply argmax (#189)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &net };
    var plain_stats: Stats = .{};
    var plain_cache: ValueCache = .{};
    const plain = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &plain_stats, &plain_cache, .{});
    try std.testing.expect(plain != null);
    // the explicit null and the plain default are the same move, with the same search work
    var null_stats: Stats = .{};
    var null_cache: ValueCache = .{};
    const nulled = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &null_stats, &null_cache, .{ .rerank = null });
    try std.testing.expectEqual(plain, nulled);
    try std.testing.expectEqual(plain_stats.leaves, null_stats.leaves);
    try std.testing.expectEqual(bestMove(&net, mid_board, .deep), nulled);
}

test "rerank with margin 0 and weight 0 keeps the plain 2-ply argmax (#189)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &net };
    var plain_stats: Stats = .{};
    var plain_cache: ValueCache = .{};
    const plain = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &plain_stats, &plain_cache, .{});
    // margin 0 is only the exact tie, weight 0 is inert: neither may change the move
    var zero_stats: Stats = .{};
    var zero_cache: ValueCache = .{};
    const zero = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &zero_stats, &zero_cache, .{
        .rerank = .{ .margin = 0, .weight = 0, .score = &rerankPrefersRight },
    });
    try std.testing.expectEqual(plain, zero);
    // a margin that covers every move is still inert while the weight is 0
    var wide_stats: Stats = .{};
    var wide_cache: ValueCache = .{};
    const wide = bestMoveWithCacheValueOpts(vfn, mid_board, .deep, &wide_stats, &wide_cache, .{
        .rerank = .{ .margin = 1e9, .weight = 0, .score = &rerankPrefersRight },
    });
    try std.testing.expectEqual(plain, wide);
    // and no extra search work: the rerank re-scores afterstates, it never touches the tree
    try std.testing.expectEqual(plain_stats.leaves, wide_stats.leaves);
}

test "rerank activation waits for max tile 8192 (#391)" {
    var board_low = std.mem.zeroes(Board);
    board_low[0][0] = 4096;
    var board_high = board_low;
    board_high[0][1] = 8192;
    const rerank: Rerank = .{
        .margin = 0.05,
        .weight = 0.2,
        .score = &rerankPrefersRight,
        .min_max_tile = 8192,
    };
    try std.testing.expect(!rerank.active(board_low));
    try std.testing.expect(rerank.active(board_high));
}

test "rerank flips a near tie when the foreign score prefers the second move (#189)" {
    // zero net: every afterstate is worth 0, so the 2-ply value of a move is its reward plus the
    // rewards of the tree below it. `post_spawn_board` is full and its `left` and `right` afterstates
    // are mirror images, so the two values tie (up to float noise) — a gap far inside any margin.
    const net = std.mem.zeroes(Net);
    const vfn: Value = .{ .single = &net };
    const state: GameState = .{ .board = post_spawn_board };
    var gap_cache: ValueCache = .{};
    var gap_search: Search = .{ .vfn = vfn, .cache = &gap_cache, .ply = 2 };
    var left_state = state;
    const left_moved = left_state.slide(.left);
    var right_state = state;
    const right_moved = right_state.slide(.right);
    try std.testing.expect(left_moved.changed and right_moved.changed);
    const left_value = @as(f64, @floatFromInt(left_moved.score_delta)) / reward_scale + gap_search.chance(left_state, 2, 1);
    const right_value = @as(f64, @floatFromInt(right_moved.score_delta)) / reward_scale + gap_search.chance(right_state, 2, 1);
    const margin: f64 = 0.05;
    try std.testing.expect(@abs(left_value - right_value) <= margin);

    // the plain search picks one of the two; the rerank then lets the foreign score decide, so each
    // scorer wins its own move and the two reranks disagree (the NN alone cannot)
    var base_cache: ValueCache = .{};
    var base_stats: Stats = .{};
    const base = bestMoveWithCacheValueOpts(vfn, state, .deep, &base_stats, &base_cache, .{});
    try std.testing.expect(base == .left or base == .right);
    var left_cache: ValueCache = .{};
    var left_stats: Stats = .{};
    const flipped_left = bestMoveWithCacheValueOpts(vfn, state, .deep, &left_stats, &left_cache, .{
        .rerank = .{ .margin = margin, .weight = 1, .score = &rerankPrefersLeft },
    });
    var right_cache: ValueCache = .{};
    var right_stats: Stats = .{};
    const flipped_right = bestMoveWithCacheValueOpts(vfn, state, .deep, &right_stats, &right_cache, .{
        .rerank = .{ .margin = margin, .weight = 1, .score = &rerankPrefersRight },
    });
    try std.testing.expectEqual(@as(?Direction, .left), flipped_left);
    try std.testing.expectEqual(@as(?Direction, .right), flipped_right);
    try std.testing.expectEqual(@as(u64, 1), left_stats.rerank_checks);
    try std.testing.expectEqual(@as(u64, 1), right_stats.rerank_checks);
    try std.testing.expectEqual(@as(u64, 1), left_stats.rerank_changes + right_stats.rerank_changes);
    // a margin strictly below the gap never reranks: the plain pick survives both scorers
    const tight_margin = @abs(left_value - right_value) - 1;
    var tight_left_cache: ValueCache = .{};
    var tight_left_stats: Stats = .{};
    const tight_left = bestMoveWithCacheValueOpts(vfn, state, .deep, &tight_left_stats, &tight_left_cache, .{
        .rerank = .{ .margin = tight_margin, .weight = 1, .score = &rerankPrefersLeft },
    });
    var tight_right_cache: ValueCache = .{};
    var tight_right_stats: Stats = .{};
    const tight_right = bestMoveWithCacheValueOpts(vfn, state, .deep, &tight_right_stats, &tight_right_cache, .{
        .rerank = .{ .margin = tight_margin, .weight = 1, .score = &rerankPrefersRight },
    });
    try std.testing.expectEqual(base, tight_left);
    try std.testing.expectEqual(base, tight_right);
}

test "the teacher cap holds 32 dumps and appendBuffer merges two passes (#207)" {
    try std.testing.expectEqual(32 * dump_cap, teacher_cap);
    const gpa = std.testing.allocator;
    const a = try gpa.create(Teachers);
    defer gpa.destroy(a);
    const b = try gpa.create(Teachers);
    defer gpa.destroy(b);
    a.len = 2;
    a.targets[0] = 1.5;
    a.targets[1] = -2.0;
    b.len = 3;
    b.targets[0] = 10;
    b.targets[1] = 20;
    b.targets[2] = 30;
    try std.testing.expectEqual(@as(usize, 0), a.appendBuffer(b));
    try std.testing.expectEqual(@as(usize, 5), a.len);
    try std.testing.expectApproxEqAbs(@as(f32, 10), a.targets[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 30), a.targets[4], 1e-6);
    // overflowing the cap keeps the first `teacher_cap` samples and reports the rest
    a.len = teacher_cap - 1;
    try std.testing.expectEqual(@as(usize, 2), a.appendBuffer(b));
    try std.testing.expectEqual(teacher_cap, a.len);
}

test "a teacher file may hold more than one dump worth of samples (#207)" {
    const count = dump_cap + 10;
    const len = teacher_header_len + count * teacher_entry_len;
    const bytes = try std.testing.allocator.alloc(u8, len);
    defer std.testing.allocator.free(bytes);
    @memset(bytes, 0);
    @memcpy(bytes[0..8], teacher_magic);
    std.mem.writeInt(u32, bytes[8..12], @intCast(count), .little);
    const t = try std.testing.allocator.create(Teachers);
    defer std.testing.allocator.destroy(t);
    try t.parse(bytes);
    try std.testing.expectEqual(count, t.len);
}

test "global features are normalised and describe the board (#226)" {
    const empty: Board = std.mem.zeroes(Board);
    const f0 = featureValues(empty);
    try std.testing.expectEqual(@as(f64, 1), f0[0]);
    try std.testing.expectEqual(@as(f64, 0), f0[1]);
    try std.testing.expectEqual(@as(f64, 1), f0[2]);
    try std.testing.expectEqual(@as(f64, 1), f0[3]);
    try std.testing.expectEqual(@as(f64, 0), f0[4]);
    try std.testing.expectEqual(@as(f64, 0), f0[5]);

    // the max tile in a corner is the one signal the one-hot input cannot place cheaply
    var corner: Board = std.mem.zeroes(Board);
    corner[0][0] = 2048;
    const f1 = featureValues(corner);
    try std.testing.expectEqual(@as(f64, 1), f1[4]);
    try std.testing.expect(f1[0] < f0[0]);
    try std.testing.expect(f1[1] > 0.7);

    var middle: Board = std.mem.zeroes(Board);
    middle[1][1] = 2048;
    try std.testing.expectEqual(@as(f64, 0), featureValues(middle)[4]);

    // a monotone row is smoother than an alternating one
    var mono: Board = std.mem.zeroes(Board);
    mono[0] = .{ 2, 4, 8, 16 };
    var rough: Board = std.mem.zeroes(Board);
    rough[0] = .{ 2, 1024, 4, 2048 };
    try std.testing.expect(featureValues(mono)[3] > featureValues(rough)[3]);

    // every feature stays inside 0..1 for an arbitrary mid-game board
    var mid: Board = std.mem.zeroes(Board);
    mid[0] = .{ 4, 8, 2, 2 };
    mid[1] = .{ 512, 16, 4, 0 };
    mid[2] = .{ 64, 8, 128, 2 };
    mid[3] = .{ 1024, 32, 2, 4 };
    for (featureValues(mid)) |f| try std.testing.expect(f >= 0 and f <= 1);
}

test "empty-cell potential has the #277 endpoints and scale" {
    try std.testing.expectEqual(@as(f64, 0), shapePotential(boardWithEmpties(0), 1));
    try std.testing.expectEqual(@as(f64, 1), shapePotential(boardWithEmpties(15), 1));
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), shapePotential(boardWithEmpties(3), 1), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), shapePotential(boardWithEmpties(3), 1.25), 1e-15);
}

test "shaped non-terminal and terminal targets follow the potential formula (#277)" {
    var init_rng = std.Random.DefaultPrng.init(277);
    var net = Net.init(init_rng.random());
    var cache: Cache = .{};
    var trace = net;
    var rng = std.Random.DefaultPrng.init(278);
    const c = 0.75;
    const p: Pick = .{ .dir = .left, .after = boardWithEmpties(8), .reward = 0.25, .value = 1 };
    const next: Pick = .{ .dir = .right, .after = boardWithEmpties(5), .reward = 0.5, .value = 3.5 };
    const spawned: GameState = .{ .board = boardWithEmpties(6) };

    // : reward + Phi(next.after) - Phi(p.after) + V(next.after), with V = next.value on td1/greedy1.
    const want_nonterminal = p.reward + shapePotential(next.after, c) - shapePotential(p.after, c) + next.value;
    const got_nonterminal = tdUpdate(&net, &cache, p, next, spawned, 0, rng.random(), .{ .shape_c = c }, &trace);
    try std.testing.expectApproxEqAbs(want_nonterminal, got_nonterminal, 1e-12);

    // The terminal afterstate has no next board: its potential is 0, leaving reward - Phi(p.after).
    const want_terminal = p.reward - shapePotential(p.after, c);
    const got_terminal = tdTerminalUpdate(&net, &cache, p, spawned, 0, rng.random(), .{ .shape_c = c }, &trace);
    try std.testing.expectApproxEqAbs(want_terminal, got_terminal, 1e-12);
}

test "shape_c zero keeps the raw reward bit-identical (#277)" {
    var init_rng = std.Random.DefaultPrng.init(277);
    var net = Net.init(init_rng.random());
    var cache: Cache = .{};
    var trace = net;
    var rng = std.Random.DefaultPrng.init(279);
    const p: Pick = .{ .dir = .left, .after = boardWithEmpties(8), .reward = 0.25, .value = 1 };
    const next: Pick = .{ .dir = .right, .after = boardWithEmpties(5), .reward = 0.5, .value = 3.5 };
    const spawned: GameState = .{ .board = boardWithEmpties(6) };

    const plain = tdUpdate(&net, &cache, p, next, spawned, 0, rng.random(), .{}, &trace);
    const zero = tdUpdate(&net, &cache, p, next, spawned, 0, rng.random(), .{ .shape_c = 0 }, &trace);
    try std.testing.expectEqual(plain, zero);
    try std.testing.expectEqual(p.reward + next.value, zero);

    const plain_terminal = tdTerminalUpdate(&net, &cache, p, spawned, 0, rng.random(), .{}, &trace);
    const zero_terminal = tdTerminalUpdate(&net, &cache, p, spawned, 0, rng.random(), .{ .shape_c = 0 }, &trace);
    try std.testing.expectEqual(plain_terminal, zero_terminal);
    try std.testing.expectEqual(p.reward, zero_terminal);
}

test "PopArt refuses mixed training variants and stays opt-in (#289)" {
    var state: PopArtState = .{};
    const adam = try std.testing.allocator.create(Adam);
    defer std.testing.allocator.destroy(adam);
    adam.* = .{};
    try validateOptions(.{});
    try validateOptions(.{ .popart = &state });
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateOptions(.{ .popart = &state, .lambda = 0.7 }));
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateOptions(.{ .popart = &state, .step_clip = 1 }));
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateOptions(.{ .popart = &state, .adam = adam }));
    // a search-only field (the spawn sampler) is inert on this path, so it is refused, not ignored
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateOptions(.{ .popart = &state, .sample = 2 }));
    // (#437) `search2` is the one other target PopArt normalizes; anything else on top of it is still refused.
    try validateOptions(.{ .popart = &state, .target = .search2 });
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateOptions(.{ .popart = &state, .target = .search2, .clamp = 200 }));
    // Per-game safety bounds do not alter an update, and stay allowed with PopArt.
    try validateOptions(.{ .popart = &state, .move_cap = 500, .game_time_limit_ns = 0 });
    try std.testing.expectError(error.PopArtRequiresPlainTd1, validateBatchOptions(.{ .popart = &state }));
}

/// `V(board)` = number of empty cells: one hidden unit sums the level-0 input rows and the output reads
/// that unit alone, so the expected-spawn values below are hand-computable integers.
fn emptyCountNet() Net {
    var net = std.mem.zeroes(Net);
    for (0..core.BoardCellCount) |cell| net.w1[cell * levels][0] = 1;
    net.w2[0][0] = 1;
    net.w3[0] = 1;
    return net;
}

test "expected spawn prices both tiles of the greedy 1-ply reply (#321)" {
    const net = emptyCountNet();
    // One empty cell at (0,0), where a 2 spawn merges with (1,0) (up or down, 4 points) and a 4 spawn
    // merges with (0,1) (left or right, 8 points). No other pair merges, and V counts empty cells, so
    // the greedy reply is `4/1000 + 1` and `8/1000 + 1` and the cell is certain.
    const after = Board{
        .{ 0, 4, 8, 16 },
        .{ 2, 32, 64, 128 },
        .{ 8, 64, 128, 256 },
        .{ 16, 128, 256, 512 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 0.9 * (0.004 + 1) + 0.1 * (0.008 + 1)), expectedSpawnValue(&net, after, 0), 1e-12);

    // The pending reward is added once, on top of the expectation, and the sampled continuation is
    // ignored: `next` is a board no move of `after` reaches.
    var trainable = net;
    var cache: Cache = .{};
    var trace = std.mem.zeroes(Net);
    const p: Pick = .{ .dir = .left, .after = after, .reward = 0.25, .value = 0 };
    const next: Pick = .{ .dir = .up, .after = boardWithEmpties(0), .reward = 9, .value = 9 };
    var rng = std.Random.DefaultPrng.init(321);
    const target = tdUpdate(&trainable, &cache, p, next, .{ .board = boardWithEmpties(9) }, 0, rng.random(), .{ .expected_spawn = true }, &trace);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25 + 1.0044), target, 1e-12);
}

test "expected spawn prices the alive spawns a terminal move still had (#321)" {
    const net = emptyCountNet();
    // The game died on the 2 spawn: the board below with a 2 at (3,3) is full and has no pair, so the
    // sampled terminal target is the reward alone. The 4 spawn merges with (3,2) for 8 points and leaves
    // one empty cell behind (V = 1), so its 0.1 share is `0.008 + 1`.
    const after = Board{
        .{ 8, 16, 32, 64 },
        .{ 128, 256, 512, 1024 },
        .{ 8, 16, 32, 64 },
        .{ 128, 256, 4, 0 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 0.9 * 0 + 0.1 * (0.008 + 1)), expectedSpawnValue(&net, after, 0), 1e-12);

    var cache: Cache = .{};
    var trace = std.mem.zeroes(Net);
    const p: Pick = .{ .dir = .up, .after = after, .reward = 0.016, .value = 0 };
    var rng = std.Random.DefaultPrng.init(321);
    var trainable = net;
    const expected = tdTerminalUpdate(&trainable, &cache, p, .{ .board = after }, 0, rng.random(), .{ .expected_spawn = true }, &trace);
    try std.testing.expectApproxEqAbs(@as(f64, 0.016 + 0.1008), expected, 1e-12);
    // the sampled path is unchanged: the reward alone
    var plain = net;
    try std.testing.expectEqual(@as(f64, 0.016), tdTerminalUpdate(&plain, &cache, p, .{ .board = after }, 0, rng.random(), .{}, &trace));
}

test "expected spawn ignores the sampled continuation and draws no tile (#321)" {
    const net = emptyCountNet();
    const after = Board{
        .{ 0, 4, 8, 16 },
        .{ 2, 32, 64, 128 },
        .{ 8, 64, 128, 256 },
        .{ 16, 128, 256, 512 },
    };
    const p: Pick = .{ .dir = .left, .after = after, .reward = 0.004, .value = 0 };
    var cache: Cache = .{};
    var trace = std.mem.zeroes(Net);
    var used = std.Random.DefaultPrng.init(11);
    var fresh = std.Random.DefaultPrng.init(11);
    var a = net;
    var b = net;
    // Two targets of the same step: only the sampled continuation and its board differ.
    const left: Pick = .{ .dir = .left, .after = boardWithEmpties(4), .reward = 0.5, .value = 2 };
    const right: Pick = .{ .dir = .right, .after = boardWithEmpties(6), .reward = -1, .value = -3 };
    const first = tdUpdate(&a, &cache, p, left, .{ .board = boardWithEmpties(4) }, 0, used.random(), .{ .expected_spawn = true }, &trace);
    const second = tdUpdate(&b, &cache, p, right, .{ .board = boardWithEmpties(6) }, 0, used.random(), .{ .expected_spawn = true }, &trace);
    try std.testing.expectEqual(first, second);
    // The enumeration read the net only, so the game's spawn rng is exactly where the seed left it.
    try std.testing.expectEqual(fresh.random().int(u64), used.random().int(u64));
}

/// The greedy 1-ply reply of a post-spawn board, re-derived from the policy the sampled target uses.
fn greedyReplyValue(net: *const Net, state: GameState) f64 {
    const pick = pickMove(net, state, false) orelse return 0;
    return pick.reward + pick.value;
}

test "expected spawn averages every spawn outcome with weights that sum to one (#321)" {
    var init_rng = std.Random.DefaultPrng.init(321);
    const net = Net.init(init_rng.random());
    const board = Board{
        .{ 2, 4, 8, 0 },
        .{ 16, 32, 64, 0 },
        .{ 128, 256, 512, 1024 },
        .{ 4, 8, 16, 32 },
    };
    // Reference: two cells at 1/2 each, the tile at 0.9/0.1, the greedy reply as the branch value.
    // Any weight that does not normalise to 1 (a missing 1/empties, a doubled cell) moves the sum.
    var total: f64 = 0;
    var empties: f64 = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (board[r][c] != 0) continue;
            empties += 1;
            var child = GameState{ .board = board };
            child.board[r][c] = 2;
            total += 0.9 * greedyReplyValue(&net, child);
            child.board[r][c] = 4;
            total += 0.1 * greedyReplyValue(&net, child);
        }
    }
    try std.testing.expect(empties == 2);
    try std.testing.expectApproxEqRel(total / empties, expectedSpawnValue(&net, board, 0), 1e-12);
}

test "K spawn cells pick one deterministic cell and scale by K (#360)" {
    const net = emptyCountNet();
    var board: [core.BoardCellCount]core.Tile = @splat(0);
    board[0] = 8;
    board[1] = 8;
    board[2] = 4;
    board[3] = 2;
    board[4] = 2;
    board[5] = 4;
    board[6] = 8;
    board[7] = 16;
    board[8] = 16;
    board[9] = 32;
    board[10] = 64;
    board[11] = 128;
    board[12] = 256;
    board[13] = 512;
    var grid: Board = undefined;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| grid[r][c] = board[r * core.BoardSize + c];
    }
    // Two empty cells: K=1 must equal one of the two per-cell averages, K=0 their mean.
    var cell_values: [2]f64 = undefined;
    var n: usize = 0;
    for (0..core.BoardSize) |r| {
        for (0..core.BoardSize) |c| {
            if (grid[r][c] != 0) continue;
            var child = GameState{ .board = grid };
            child.board[r][c] = 2;
            var v = 0.9 * greedyReplyValue(&net, child);
            child.board[r][c] = 4;
            v += 0.1 * greedyReplyValue(&net, child);
            cell_values[n] = v;
            n += 1;
        }
    }
    try std.testing.expect(n == 2);
    const one = expectedSpawnValue(&net, grid, 1);
    try std.testing.expectApproxEqAbs(one, expectedSpawnValue(&net, grid, 1), 0);
    try std.testing.expect(
        std.math.approxEqAbs(f64, one, cell_values[0], 1e-12) or
            std.math.approxEqAbs(f64, one, cell_values[1], 1e-12),
    );
    const both = expectedSpawnValue(&net, grid, 2);
    try std.testing.expectApproxEqAbs((cell_values[0] + cell_values[1]) / 2, both, 1e-12);
}

test "expected spawn target equals the sampled target when the tile cannot matter (#321)" {
    const net = emptyCountNet();
    // One empty cell at (2,0) and no 2 or 4 anywhere, so the drawn tile can only fill that cell and no
    // move can tell the two tiles apart: both branches score the same 8+8 merge in row 0, 0.016 + 1.
    const after = Board{
        .{ 8, 8, 16, 32 },
        .{ 64, 128, 256, 512 },
        .{ 0, 8, 16, 32 },
        .{ 128, 256, 512, 1024 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 0.016 + 1), expectedSpawnValue(&net, after, 0), 1e-12);

    // The sampled path: the game draws the tile, plays the best reply, and bootstraps reward + V.
    var spawned = GameState{ .board = after };
    var rng = std.Random.DefaultPrng.init(321);
    try std.testing.expect(spawned.spawnRandomTile(rng.random()));
    const next = pickMove(&net, spawned, false).?;
    const p: Pick = .{ .dir = .up, .after = after, .reward = 0.004, .value = 0 };
    var trainable = net;
    var cache: Cache = .{};
    var trace = std.mem.zeroes(Net);
    const expected = tdUpdate(&trainable, &cache, p, next, spawned, 0, rng.random(), .{ .expected_spawn = true }, &trace);
    try std.testing.expectApproxEqAbs(@as(f64, 0.004) + next.reward + next.value, expected, 1e-12);
}

test "stratified spawn samples complete cells and preserves fixed child means (#353)" {
    var branches: [8]ChanceBranch = undefined;
    for (0..4) |i| {
        branches[2 * i] = .{ .r = 0, .c = i, .tile = 2, .p = 0.9 };
        branches[2 * i + 1] = .{ .r = 0, .c = i, .tile = 4, .p = 0.1 };
    }
    var sum: f64 = 0;
    for (0..4096) |seed| {
        var mask: [max_chance_branches]bool = @splat(false);
        stratifiedMask(&branches, 1, @intCast(seed), 123, 2, &mask);
        var count: usize = 0;
        for (0..4) |i| {
            try std.testing.expectEqual(mask[2 * i], mask[2 * i + 1]);
            if (!mask[2 * i]) {
                count += 1;
                const value: f64 = @floatFromInt(i);
                sum += 0.9 * value + 0.1 * (value + 10);
            }
        }
        try std.testing.expectEqual(@as(usize, 1), count);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), sum / 4096, 0.04);
    var all: [max_chance_branches]bool = @splat(false);
    stratifiedMask(&branches, 4, 1, 123, 2, &all);
    for (all[0..8]) |dropped| try std.testing.expect(!dropped);
}

test "stratified spawn agrees with full width and is deterministic with a node cache (#353)" {
    const weights = try parse(@embedFile("nn_weights.bin"));
    const vfn: Value = .{ .single = &weights };
    var cache: ValueCache = .{};
    var plain = newSearch(vfn, &cache, null, .{ .ply = 2 }, false, 0);
    var all = newSearch(vfn, &cache, null, .{ .ply = 2, .stratified_cells = 16 }, false, 0);
    try std.testing.expectEqual(plain.chance(mid_board, 1, 1), all.chance(mid_board, 1, 1));
    var nodes: NodeCache = .{};
    var first = newSearch(vfn, &cache, &nodes, .{ .ply = 2, .stratified_cells = 1 }, false, 0);
    const value = first.chance(mid_board, 2, 1);
    var second = newSearch(vfn, &cache, null, .{ .ply = 2, .stratified_cells = 1 }, false, 0);
    try std.testing.expectEqual(value, second.chance(mid_board, 2, 1));
    try std.testing.expect(std.math.isFinite(value));
}

test "expected spawn is opt-in and refuses variants it would silently ignore (#321)" {
    var pr: Priority = .{};
    var target_net = emptyCountNet();
    try validateOptions(.{});
    // a search-only field (the spawn sampler) is inert on this path, so it is refused, not ignored
    try validateOptions(.{ .expected_spawn = true });
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .sample = 2 }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .backward = true }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .replay_k = 30 }));
    // The start mix only picks a start board, so it composes with the expected-spawn target (#470);
    // a policy or update change still does not.
    var mix_buffer: Dump = .{};
    try validateOptions(.{ .expected_spawn = true, .restart_percent = 70, .shallow_percent = 30, .dump = &mix_buffer, .shallow_dump = &mix_buffer });
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .restart_percent = 70, .selfplay = .deep2 }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .priority = &pr }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .target_net = &target_net }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .nstep = 4 }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .target = .search2 }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .selfplay = .deep2 }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .death = true }));
    try std.testing.expectError(error.ExpectedSpawnRequiresPlainTd1, validateOptions(.{ .expected_spawn = true, .lambda = 0.7 }));
    // Per-game safety bounds do not alter an update, and the target is stateless per game, so `par`
    // batches it like `base`.
    try validateOptions(.{ .expected_spawn = true, .move_cap = 500, .game_time_limit_ns = 0 });
    try validateBatchOptions(.{ .expected_spawn = true });
}

test "drawRisk refuses deep starts below the requested tile (#486)" {
    var buffer: Dump = std.mem.zeroes(Dump);
    // `offerRisk` only takes boards with 4..6 empty cells, so the fixture keeps five empty.
    var low: Board = @splat(@splat(2));
    low[0][0] = 4096;
    low[3][0] = 0;
    low[3][1] = 0;
    low[3][2] = 0;
    low[3][3] = 0;
    low[2][3] = 0;
    var high: Board = low;
    high[0][0] = 8192;
    // 4096 and 8192 with five empty cells: the pool buckets by max tile, so they differ (1 and 2).
    try std.testing.expect(riskBucket(low) != null and riskBucket(high) != null);
    buffer.offerRisk(low, 0);
    buffer.offerRisk(high, 0);
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    risk_min_tile = 0;
    defer risk_min_tile = 0;
    var saw_low = false;
    for (0..64) |_| {
        if (core.maxTile(buffer.drawRisk(rng, null)) == 4096) saw_low = true;
    }
    try std.testing.expect(saw_low);
    risk_min_tile = 8192;
    for (0..64) |_| {
        try std.testing.expectEqual(@as(core.Tile, 8192), core.maxTile(buffer.drawRisk(rng, null)));
    }
}

test "drawShallow takes the half weights and never draws a zero half (#483)" {
    var buffer: Dump = .{};
    // The shallow half wants max 512..1024 with 9..13 empties, the mid half 1024..2048 with 7..8.
    var board: Board = @splat(@splat(0));
    board[0][0] = 512;
    board[0][1] = 2;
    board[0][2] = 4;
    buffer.offerShallow(board, 0);
    buffer.offerShallow(board, 0);
    board = @splat(@splat(2));
    board[0][0] = 1024;
    board[3] = @splat(0);
    board[2][0] = 0;
    board[2][1] = 0;
    board[2][2] = 0;
    buffer.offerShallow(board, 0);
    try std.testing.expect(buffer.shallow_count > 0);
    try std.testing.expect(buffer.mid_count > 0);

    var prng = std.Random.DefaultPrng.init(3);
    const saved = shallow_half_weights;
    defer shallow_half_weights = saved;

    shallow_half_weights = .{ 1, 0 };
    for (0..64) |_| {
        const drawn = buffer.drawShallow(prng.random(), null);
        try std.testing.expectEqual(@as(core.Tile, 512), drawn[0][0]);
    }
    shallow_half_weights = .{ 0, 1 };
    for (0..64) |_| {
        const drawn = buffer.drawShallow(prng.random(), null);
        try std.testing.expectEqual(@as(core.Tile, 1024), drawn[0][0]);
    }
    // `1,1` keeps the historical single draw over both halves.
    shallow_half_weights = .{ 1, 1 };
    var seen_shallow = false;
    var seen_mid = false;
    for (0..64) |_| {
        const drawn = buffer.drawShallow(prng.random(), null);
        if (drawn[0][0] == 512) seen_shallow = true else seen_mid = true;
    }
    try std.testing.expect(seen_shallow and seen_mid);
}

test "drawRisk honours the bucket weights and stays uniform by default" {
    var buffer: Dump = .{};
    // One board per deep bucket, each with a single empty cell so `riskBucket` accepts it.
    var board: Board = @splat(@splat(2));
    board[3][3] = 0;
    board[0][0] = 2048;
    buffer.offerRisk(board, 0);
    board = @splat(@splat(2));
    board[3][3] = 0;
    board[0][0] = 4096;
    buffer.offerRisk(board, 0);
    board = @splat(@splat(2));
    board[3][3] = 0;
    board[0][0] = 8192;
    buffer.offerRisk(board, 0);
    try std.testing.expectEqual(@as(usize, 3), buffer.risk_counts[0] + buffer.risk_counts[1] + buffer.risk_counts[2]);
}

test "rungBoards picks one rung out of every pool class (#494)" {
    var buffer: Dump = .{};
    // Shallow half: max 1024 with 13 empty cells.
    var shallow: Board = @splat(@splat(0));
    shallow[0][0] = 1024;
    shallow[0][1] = 2;
    shallow[0][2] = 4;
    buffer.offerShallow(shallow, 0);
    // Mid half: max 2048 with 8 empty cells.
    var mid: Board = @splat(@splat(2));
    mid[0][0] = 2048;
    mid[3] = @splat(0);
    mid[2][0] = 0;
    mid[2][1] = 0;
    mid[2][2] = 0;
    mid[2][3] = 0;
    buffer.offerShallow(mid, 0);
    // Deep pool: 4096 and 8192 with five empty cells (buckets 1 and 2).
    var deep: Board = @splat(@splat(2));
    deep[0][0] = 4096;
    deep[3][0] = 0;
    deep[3][1] = 0;
    deep[3][2] = 0;
    deep[3][3] = 0;
    deep[2][3] = 0;
    var deeper: Board = deep;
    deeper[0][0] = 8192;
    // A board that already holds 16384 must not be admitted as a rung-8192 start (#412).
    var over: Board = deep;
    over[0][0] = 16384;
    buffer.offerRisk(deep, 0);
    buffer.offerRisk(deeper, 0);
    buffer.offerRisk(over, 0);

    var out: [8]Board = undefined;
    try std.testing.expectEqual(@as(usize, 1), buffer.rungBoards(1024, &out, null, .{}));
    try std.testing.expectEqual(@as(usize, 1), buffer.rungBoards(2048, &out, null, .{}));
    try std.testing.expectEqual(@as(usize, 1), buffer.rungBoards(4096, &out, null, .{}));
    try std.testing.expectEqual(@as(usize, 1), buffer.rungBoards(8192, &out, null, .{}));
    try std.testing.expectEqual(@as(usize, 0), buffer.rungBoards(512, &out, null, .{}));
    // Exact tile only: the 4096 board is not a rung-8192 start, the 16384 board is a rung-16384 one.
    try std.testing.expectEqual(@as(core.Tile, 8192), core.maxTile(out[0]));
    try std.testing.expectEqual(@as(usize, 1), buffer.rungBoards(16384, &out, null, .{}));
    try std.testing.expectEqual(@as(core.Tile, 16384), core.maxTile(out[0]));
}

test "start_board plays from that board instead of the opening (#494)" {
    var net: Net = std.mem.zeroes(Net);
    var prng = std.Random.DefaultPrng.init(3);
    const full = playValueOpts(.{ .single = &net }, prng.random(), .greedy, .{});
    // Two empty cells: the game can only run until the board fills.
    var board: Board = @splat(@splat(2));
    board[3][3] = 0;
    board[3][2] = 0;
    var prng2 = std.Random.DefaultPrng.init(3);
    const res = playValueOpts(.{ .single = &net }, prng2.random(), .greedy, .{ .start_board = board });
    // The rung game is the tail of a game, so it is strictly shorter than the full one at this seed.
    try std.testing.expect(res.moves < full.moves);
    try std.testing.expect(res.moves > 0);
    try std.testing.expect(core.maxTile(res.board) >= 2);
}

test "a taped game from start_board replays the same spawns and score" {
    var net: Net = std.mem.zeroes(Net);
    var board: Board = @splat(@splat(2));
    board[3][3] = 0;
    board[3][2] = 0;
    board[0][0] = 8;
    var buf: [4096]Spawn = undefined;
    var tape = Tape.initRecord(&buf);
    var prng_a = std.Random.DefaultPrng.init(41);
    const a = playTapedValueOpts(.{ .single = &net }, prng_a.random(), .greedy, &tape, .{ .start_board = board });
    try std.testing.expect(a.moves > 0 and a.moves < 4000);
    // The tape holds one spawn per move played (no opening draws), so side B sees identical tiles.
    try std.testing.expect(tape.len <= a.moves);
    var replay = Tape.initReplay(buf[0..tape.len]);
    var prng_b = std.Random.DefaultPrng.init(42);
    const b = playTapedValueOpts(.{ .single = &net }, prng_b.random(), .greedy, &replay, .{ .start_board = board });
    try std.testing.expectEqual(a.score, b.score);
    try std.testing.expectEqual(a.moves, b.moves);
    try std.testing.expectEqual(a.board, b.board);
}

test "the play result records the move each target first stood on the board (#410)" {
    var net: Net = std.mem.zeroes(Net);
    var prng = std.Random.DefaultPrng.init(11);
    const result = playValueOpts(.{ .single = &net }, prng.random(), .greedy, .{});
    // A game's reaches are a prefix: it cannot hold 8192 without having held 4096 first. The slots that
    // are inside `max_tile` are therefore the reached ones, and they are ascending and inside the game.
    var reached = std.mem.zeroes([reach_slot_count]bool);
    for (reach_targets, 0..) |target, slot| reached[slot] = result.max_tile >= target;
    var previous: u32 = 0;
    for (reached, 0..) |hit, slot| {
        if (!hit) continue;
        try std.testing.expect(result.reach_moves[slot] >= previous);
        try std.testing.expect(result.reach_moves[slot] <= result.moves);
        previous = result.reach_moves[slot];
    }
    // 8192 is the slot the post-8192 split is built on, so the two must name the same move.
    if (result.max_tile >= 8192) {
        const slot_8192 = std.mem.indexOfScalar(core.Tile, &reach_targets, 8192).?;
        try std.testing.expectEqual(result.moves - result.reach_moves[slot_8192], result.post_8192_moves);
    }
}

test "the stop-at-tile option ends the game at its target and keeps the reach slots (#418)" {
    var net: Net = std.mem.zeroes(Net);
    var full_prng = std.Random.DefaultPrng.init(11);
    const full = playValueOpts(.{ .single = &net }, full_prng.random(), .greedy, .{});
    try std.testing.expect(!full.stopped_early);
    // Stop at the tile this very game ended on: the same seed replays the same game, so the run has
    // to end at the first move whose board held it.
    var stopped_prng = std.Random.DefaultPrng.init(11);
    const stopped = playValueOpts(.{ .single = &net }, stopped_prng.random(), .greedy, .{ .stop_at_tile = full.max_tile });
    try std.testing.expect(stopped.stopped_early);
    try std.testing.expect(stopped.max_tile >= full.max_tile);
    try std.testing.expect(stopped.moves <= full.moves);
    try std.testing.expectEqual(core.maxTile(stopped.board), stopped.max_tile);
    // The option breaks the loop at the top, before that move draws anything, so the reaches below the
    // catch tile are the full game's reaches: a stopped trace can be paired with a complete one.
    for (reach_targets, 0..) |target, slot| {
        if (full.max_tile < target) continue;
        try std.testing.expectEqual(full.reach_moves[slot], stopped.reach_moves[slot]);
    }
    // A stop that lands before the game over is strictly shorter, otherwise it caught the last move.
    if (std.mem.indexOfScalar(core.Tile, &reach_targets, full.max_tile)) |slot| {
        if (full.moves > full.reach_moves[slot]) try std.testing.expect(stopped.moves < full.moves);
    } else {
        try std.testing.expect(stopped.moves < full.moves);
    }
}

test "a start board that already holds the stop tile ends at move 0 (#418)" {
    var net: Net = std.mem.zeroes(Net);
    // #412/#410: a rung board already holds its rung, so the first `observe` files every target up to
    // it at move 0 and the stop fires before any move - the same "0 means already there" the trace's
    // `sb=` disambiguates.
    const board: Board = .{
        .{ 4096, 2, 0, 0 },
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    var prng = std.Random.DefaultPrng.init(5);
    const result = playValueOpts(.{ .single = &net }, prng.random(), .greedy, .{ .start_board = board, .stop_at_tile = 4096 });
    try std.testing.expect(result.stopped_early);
    try std.testing.expectEqual(@as(u32, 0), result.moves);
    try std.testing.expectEqual(@as(u32, 0), result.reach_moves[0]);
    try std.testing.expectEqual(@as(u32, 0), result.reach_moves[1]);
}

test "a start board that already holds the target records move 0, not a reach in play (#410)" {
    var net: Net = std.mem.zeroes(Net);
    // A rung board already holds its rung, so `observe` sees 4096 at move 0 and files both lower targets
    // there. That is why a trace also carries `best=` and `sb=`: 0 alone cannot say "never reached".
    const board: Board = .{
        .{ 4096, 2, 0, 0 },
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    var prng = std.Random.DefaultPrng.init(5);
    const result = playValueOpts(.{ .single = &net }, prng.random(), .greedy, .{ .start_board = board });
    try std.testing.expectEqual(@as(u32, 0), result.reach_moves[0]);
    try std.testing.expectEqual(@as(u32, 0), result.reach_moves[1]);
    // 8192 is never handed out at move 0 here, so when the game did build it the slot is a real move.
    if (result.max_tile >= 8192) try std.testing.expect(result.reach_moves[2] > 0);
}

test "a parallel batch of runs matches the serial loop with the root pool on (#432)" {
    const net = try parse(@embedFile("nn_weights.bin"));
    // A nearly full board plus one sampled spawn per chance node keeps a move at a few dozen leaves,
    // so a whole game is a few hundred root searches: the pool's own path, at a price a unit test pays.
    var board: Board = @splat(@splat(0));
    board[0] = .{ 512, 256, 128, 64 };
    board[1] = .{ 32, 16, 8, 4 };
    board[2] = .{ 2, 4, 2, 0 };
    board[3] = .{ 0, 2, 0, 0 };
    const Ctx = struct {
        net: *const Net,
        opts: Options,
        seed: u64,

        fn run(c: @This(), r: usize) [2]PlayResult {
            var prng = std.Random.DefaultPrng.init(c.seed + r);
            var games: [2]PlayResult = undefined;
            for (&games) |*game| game.* = playValueOpts(.{ .single = c.net }, prng.random(), .deep, c.opts);
            return games;
        }
    };
    const ctx: Ctx = .{ .net = &net, .opts = .{ .start_board = board, .sample = 1 }, .seed = 7 };

    // the reference: one thread, pool off (the test default)
    var serial: [4][2]PlayResult = undefined;
    for (&serial, 0..) |*games, r| games.* = ctx.run(r);

    root_pool_enabled = true;
    defer {
        root_pool_enabled = false;
        closeRootPool();
    }
    var batch: [4][2]PlayResult = undefined;
    parallel.map([2]PlayResult, &batch, ctx, Ctx.run);
    // `ensureRootPool` is the pool path's own entry, so this is what says the batch really used it
    try std.testing.expect(root_pool_ready);

    for (serial, batch) |want, got| {
        for (want, got) |w, g| {
            try std.testing.expectEqual(w.score, g.score);
            try std.testing.expectEqual(w.moves, g.moves);
            try std.testing.expectEqual(w.max_tile, g.max_tile);
        }
    }
}

test "a pool round trips the score banked before each board, and an older pool reads no score (#409)" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/banked.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(path);
    const bare = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/bare.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(bare);

    var deep: core.Board = @splat(@splat(2));
    deep[0][0] = 8192;
    // 7 empty cells is the deep half of the mid band, 12 is the shallow half.
    var mid = shallowFixture(7, 1024);
    mid[3][0] = 1024;
    var shallow = shallowFixture(12, 512);
    shallow[2][1] = 512;

    const buffer = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(buffer);
    buffer.* = .{};
    buffer.offer(deep, 150_000);
    buffer.offerShallow(mid, 90_500);
    buffer.offerShallow(shallow, 12_250);
    try buffer.save(io, std.testing.allocator, path);
    const halves = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/halves.bin", .{tmp.sub_path});
    defer std.testing.allocator.free(halves);
    try buffer.saveShallow(io, std.testing.allocator, halves);

    const loaded = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(loaded);
    loaded.* = .{};
    try loaded.load(io, std.testing.allocator, path);
    try std.testing.expectEqual(@as(u32, 150_000), loaded.bankedAt(0));
    // The two shallow halves live in their own file, so their scores travel in its sidecar.
    try loaded.loadShallow(io, std.testing.allocator, halves);
    try std.testing.expectEqual(@as(u32, 90_500), loaded.mid_banked[0]);
    try std.testing.expectEqual(buffer.shallow_banked[0], loaded.shallow_banked[0]);
    // The dump itself is unchanged by the sidecar: the same bytes load with a sidecar present or not.
    try std.testing.expectEqual(@as(usize, 1), loaded.len);
    try std.testing.expectEqual(@as(usize, 1), loaded.shallow_count);
    try std.testing.expectEqual(@as(usize, 1), loaded.mid_count);

    // A pool written before this change has no sidecar, so every score reads 0 instead of garbage.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bare, .data = &[_]u8{} });
    try buffer.save(io, std.testing.allocator, bare);
    const bare_side = try std.fmt.allocPrint(std.testing.allocator, "{s}.banked", .{bare});
    defer std.testing.allocator.free(bare_side);
    try std.Io.Dir.cwd().deleteFile(io, bare_side);
    const older = try std.testing.allocator.create(Dump);
    defer std.testing.allocator.destroy(older);
    older.* = .{};
    try older.load(io, std.testing.allocator, bare);
    try std.testing.expectEqual(@as(u32, 0), older.bankedAt(0));

    // The rung eval reads the same score beside the board it starts from.
    var boards: [4]core.Board = undefined;
    var scores: [4]u32 = undefined;
    const found = older.rungBoards(8192, &boards, &scores, .{});
    try std.testing.expectEqual(@as(usize, 1), found);
    try std.testing.expectEqual(deep, boards[0]);
    try std.testing.expectEqual(@as(u32, 0), scores[0]);
    var timed: [4]core.Board = undefined;
    var timed_scores: [4]u32 = undefined;
    const timed_found = loaded.rungBoards(8192, &timed, &timed_scores, .{});
    try std.testing.expectEqual(@as(usize, 1), timed_found);
    try std.testing.expectEqual(@as(u32, 150_000), timed_scores[0]);
}

test "top2_e1 schedule runs 2-ply at 2 empties and top-2 4-ply at 1 empty" {
    var b2: core.Board = undefined;
    for (0..4) |r| for (0..4) |c| {
        b2[r][c] = @as(core.Tile, 1) << @as(u5, @intCast((r * 4 + c) % 12 + 1));
    };
    b2[0][0] = 0;
    b2[0][1] = 0;
    const d2 = phaseDepth(.top2_e1, b2);
    try std.testing.expectEqual(@as(u8, 2), d2.ply);
    try std.testing.expectEqual(@as(usize, 0), d2.root_topk);
    b2[0][1] = 16;
    const d1 = phaseDepth(.top2_e1, b2);
    try std.testing.expectEqual(@as(u8, 4), d1.ply);
    try std.testing.expectEqual(@as(usize, 2), d1.root_topk);
    // phase_e4's own schedule is untouched
    try std.testing.expectEqual(@as(u8, 4), phaseDepth(.phase_e4, b2).ply);
    try std.testing.expectEqual(@as(usize, 0), phaseDepth(.phase_e4, b2).root_topk);
    const weights = try parse(@embedFile("nn_weights.bin"));
    try std.testing.expect(scoreRootMove(&weights, .{ .board = b2 }, .top2_e1, .left, sharedValueCache()) == null);
}

test "top2_mid3 schedule: 2-ply >=7, top-2 3-ply at 3-6, top-2 4-ply at <=2" {
    const d7 = phaseDepth(.top2_mid3, boardWithEmpties(7));
    try std.testing.expectEqual(@as(u8, 2), d7.ply);
    try std.testing.expectEqual(@as(usize, 0), d7.root_topk);
    const d6 = phaseDepth(.top2_mid3, boardWithEmpties(6));
    try std.testing.expectEqual(@as(u8, 3), d6.ply);
    try std.testing.expectEqual(@as(usize, 2), d6.root_topk);
    try std.testing.expectApproxEqAbs(@as(f64, 2e-2), d6.cutoff, 1e-12);
    const d2 = phaseDepth(.top2_mid3, boardWithEmpties(2));
    try std.testing.expectEqual(@as(u8, 4), d2.ply);
    try std.testing.expectEqual(@as(usize, 2), d2.root_topk);
}
