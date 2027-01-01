//! Endgame oracle probe: how far can an exact expectimax read from a crowded board, and what do
//! the shipped policies (2-ply `deep`, row74 `e4_rec`, row77 `e4_rec_all_norm`) choose against it?
//!
//! usage: oracle [pool] [max_empties=1] [samples=12] [depth=6|exact] [cap=2000000] [seed=1]
//!   pool         risk/shard dump of afterstates (default /tmp/game2048-risk-v2.dmp)
//!   max_empties  keep pool boards with at most this many empty cells (default 1)
//!   samples      how many of the kept boards to probe, spread evenly across the pool (default 12)
//!   depth        own moves read by the bounded oracle, or `exact` (default 6)
//!   cap          node cap per solve; over it the board is reported unresolved (default 2000000)
//!   seed         spawn seed for the one tile added to each afterstate (default 1)
//!
//! For each probed afterstate `a` the probe prints one CSV row to stdout:
//!   a player-turn state `b` is made by spawning one tile on `a`; the oracle solves the root move
//!   values of `b` (depth or exact, full-width spawns) and each policy picks a move on the same `b`.
//!   `*_regret` is `best_value - value[picked]` in score points (0 = the oracle's move).
//!   `v_net` is the shipped net's leaf value of `a` in score points (V * reward_scale) and `v_oracle`
//!   the oracle's afterstate value of `a` at the same depth (so bounded rows measure how much of the
//!   read the leaf already carries; `exact` rows measure the net's error against truth).
//! Summary lines go to stderr. Boards are probed in parallel (GAME2048_THREADS sets the limit);
//! each board's result depends only on its own seed `seed + k`, so thread count changes nothing.

const std = @import("std");
const core = @import("core");
const nn = @import("nn");
const solver = @import("solver");
const oracle = @import("oracle");
const parallel = @import("parallel");

const Board = core.Board;
const Direction = core.Direction;

const usage =
    \\usage: oracle [pool] [max_empties=1] [samples=12] [depth=6|exact] [cap=2000000] [seed=1]
    \\
    \\  pool         risk/shard dump of afterstates (default /tmp/game2048-risk-v2.dmp)
    \\  max_empties  keep pool boards with at most this many empty cells (default 1)
    \\  samples      how many kept boards to probe, spread evenly across the pool (default 12)
    \\  depth        own moves read by the bounded oracle, or `exact` (default 6)
    \\  cap          node cap per solve; over it the board is reported unresolved (default 2000000)
    \\  seed         spawn seed for the one tile added to each afterstate (default 1)
    \\
;

const Options = struct {
    pool: []const u8 = "/tmp/game2048-risk-v2.dmp",
    max_empties: u8 = 1,
    samples: usize = 12,
    depth: u16 = 6,
    cap: u64 = 2_000_000,
    seed: u64 = 1,
};

const policies = [_]struct { name: []const u8, mode: nn.Mode }{
    .{ .name = "deep", .mode = .deep },
    .{ .name = "e4_rec", .mode = .e4_rec },
    .{ .name = "row77", .mode = .e4_rec_all_norm },
};

fn emptiesOf(board: Board) u8 {
    var n: u8 = 0;
    for (board) |row| for (row) |tile| {
        if (tile == 0) n += 1;
    };
    return n;
}

fn dirIndex(d: Direction) usize {
    return switch (d) {
        .up => 0,
        .left => 1,
        .down => 2,
        .right => 3,
    };
}

fn dirByIndex(k: usize) Direction {
    return switch (k) {
        0 => .up,
        1 => .left,
        2 => .down,
        else => .right,
    };
}

const Spawned = struct { board: Board, tile: core.Tile };

fn spawnOne(rng: std.Random, board: Board) Spawned {
    var cells: [16][2]usize = undefined;
    var n: usize = 0;
    for (board, 0..) |row, r| for (row, 0..) |tile, c| {
        if (tile == 0) {
            cells[n] = .{ r, c };
            n += 1;
        }
    };
    if (n == 0) return .{ .board = board, .tile = 0 };
    const k = rng.uintLessThan(usize, n);
    const tile: core.Tile = if (rng.uintLessThan(u32, 10) == 0) 4 else 2;
    var out = board;
    out[cells[k][0]][cells[k][1]] = tile;
    return .{ .board = out, .tile = tile };
}

const LeafCtx = struct {
    vfn: nn.Value,
    cache: nn.Cache = .{},
};

fn leafFn(ctx: ?*anyopaque, board: oracle.Board) f64 {
    const c: *LeafCtx = @ptrCast(@alignCast(ctx.?));
    return nn.valueAt(c.vfn, oracle.unpack(board), &c.cache) * nn.reward_scale;
}

/// The probe's per-board outcome in score points; `resolved_*` is false when the oracle aborted.
const Probe = struct {
    index: usize = 0,
    empties: u8 = 0,
    max_tile: core.Tile = 0,
    legal: u8 = 0,
    spawned: core.Tile = 0,
    resolved_after: bool = false,
    resolved_root: bool = false,
    nodes_after: u64 = 0,
    nodes_root: u64 = 0,
    v_net: f64 = 0,
    v_oracle: f64 = std.math.nan(f64),
    best_dir: ?Direction = null,
    best_value: f64 = 0,
    dirs: [policies.len]?Direction = @splat(null),
    regrets: [policies.len]f64 = @splat(std.math.nan(f64)),
};

const Work = struct {
    boards: []const core.Board,
    opts: Options,
    n_take: usize,

    fn boardIndex(self: Work, k: usize) usize {
        return (k * self.boards.len) / self.n_take;
    }

    fn run(self: Work, k: usize) Probe {
        const board = self.boards[self.boardIndex(k)];
        const vfn = solver.nnValue();
        var leaf: LeafCtx = .{ .vfn = vfn };
        // page_allocator, not the process gpa: workers run on several threads.
        var sw = oracle.Solver.init(std.heap.page_allocator);
        defer sw.deinit();
        sw.leaf_fn = leafFn;
        sw.leaf_ctx = &leaf;

        var out: Probe = .{
            .index = self.boardIndex(k),
            .empties = emptiesOf(board),
            .max_tile = core.maxTile(board),
        };
        const a_packed = oracle.pack(board);
        out.v_net = nn.valueAt(vfn, board, &leaf.cache) * nn.reward_scale;

        // 1) afterstate value of `a` (the net's leaf domain)
        sw.reset(self.opts.cap);
        const v_after = sw.afterstateValue(a_packed, self.opts.depth);
        out.nodes_after = sw.nodes;
        out.resolved_after = !sw.aborted;
        if (out.resolved_after) out.v_oracle = v_after;

        // 2) one spawn to reach a player-turn state, then the root move comparison
        var srng = std.Random.DefaultPrng.init(self.opts.seed +% @as(u64, @intCast(k)));
        const sp = spawnOne(srng.random(), board);
        out.spawned = sp.tile;
        const b_packed = oracle.pack(sp.board);
        out.legal = oracle.legalMoves(b_packed);
        if (out.legal == 0) return out;

        sw.reset(self.opts.cap);
        var vals: [4]?f64 = .{ null, null, null, null };
        sw.rootMoveValues(b_packed, self.opts.depth, &vals);
        out.nodes_root = sw.nodes;
        out.resolved_root = !sw.aborted;
        if (!out.resolved_root) return out;

        var best: f64 = -std.math.inf(f64);
        var best_idx: ?usize = null;
        for (vals, 0..) |v, i| {
            const val = v orelse continue;
            if (val > best) {
                best = val;
                best_idx = i;
            }
        }
        if (best_idx) |i| {
            out.best_value = best;
            out.best_dir = dirByIndex(i);
        }

        const state = core.GameState{ .board = sp.board, .score = 0 };
        inline for (policies, 0..) |p, pi| {
            out.dirs[pi] = nn.bestMoveValue(vfn, state, p.mode);
            if (out.dirs[pi]) |d| {
                const vi = vals[dirIndex(d)] orelse std.math.nan(f64);
                out.regrets[pi] = best - vi;
            }
        }
        return out;
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();
    var opts: Options = .{};
    if (args.next()) |t| opts.pool = t;
    if (args.next()) |t| opts.max_empties = std.fmt.parseInt(u8, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "max_empties must be a number" });
        return;
    };
    if (args.next()) |t| opts.samples = std.fmt.parseInt(usize, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "samples must be a number" });
        return;
    };
    if (args.next()) |t| {
        opts.depth = if (std.mem.eql(u8, t, "exact"))
            oracle.exact
        else
            std.fmt.parseInt(u16, t, 10) catch {
                std.debug.print("{s}\n{s}\n", .{ usage, "depth must be a number or `exact`" });
                return;
            };
    }
    if (args.next()) |t| opts.cap = std.fmt.parseInt(u64, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "cap must be a number" });
        return;
    };
    if (args.next()) |t| opts.seed = std.fmt.parseInt(u64, t, 10) catch {
        std.debug.print("{s}\n{s}\n", .{ usage, "seed must be a number" });
        return;
    };
    if (init.environ_map.get("GAME2048_THREADS")) |t| {
        parallel.thread_limit = std.fmt.parseInt(usize, t, 10) catch parallel.thread_limit;
    }

    var dump: nn.Dump = .{};
    try dump.load(init.io, allocator, opts.pool);

    // Keep every pool board (all rungs, all three pools) with empties <= max_empties.
    const buf_len = 200_000;
    const raw = try allocator.alloc(Board, buf_len);
    defer allocator.free(raw);
    var kept = std.ArrayList(Board).empty;
    defer kept.deinit(allocator);
    var rung_counts: [4]usize = @splat(0);
    const rungs = [_]core.Tile{ 1024, 2048, 4096, 8192 };
    for (rungs, 0..) |rung, ri| {
        const found = dump.rungBoards(rung, raw, null, .{});
        rung_counts[ri] = found;
        for (raw[0..found]) |board| {
            if (emptiesOf(board) > opts.max_empties) continue;
            if (core.maxTile(board) > 32768) continue; // beyond the packed 4-bit level
            try kept.append(allocator, board);
        }
    }
    std.debug.print(
        "pool {s}: rungs 1024/2048/4096/8192+ = {d}/{d}/{d}/{d}; kept (empties<={d}) = {d}\n",
        .{ opts.pool, rung_counts[0], rung_counts[1], rung_counts[2], rung_counts[3], opts.max_empties, kept.items.len },
    );
    if (kept.items.len == 0) {
        std.debug.print("error: no pool board with empties <= {d}\n", .{opts.max_empties});
        return;
    }

    nn.root_pool_enabled = false;
    const n_take = @min(opts.samples, kept.items.len);
    const depth_text = if (opts.depth == oracle.exact) "exact" else "bounded";
    std.debug.print(
        "oracle: depth={s} cap={d} samples={d} of {d}\n",
        .{ depth_text, opts.cap, n_take, kept.items.len },
    );

    const results = try allocator.alloc(Probe, n_take);
    defer allocator.free(results);
    const start = std.Io.Clock.awake.now(init.io);
    parallel.map(Probe, results, Work{ .boards = kept.items, .opts = opts, .n_take = n_take }, Work.run);
    const wall_s = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds())) / 1e9;

    var buf: [4096]u8 = undefined;
    var outf = std.Io.File.stdout().writer(init.io, &buf);
    const w = &outf.interface;
    try w.print(
        "index,empties,max_tile,legal,spawn_tile,resolved_after,resolved_root,nodes_after,nodes_root,v_net,v_oracle,v_ratio,best_dir,best_value,deep_dir,deep_regret,e4_rec_dir,e4_rec_regret,row77_dir,row77_regret\n",
        .{},
    );

    const Agg = struct {
        name: []const u8,
        n: usize = 0,
        agree: usize = 0,
        worse: usize = 0,
        regret_sum: f64 = 0,
        regret_max: f64 = 0,
        rel_sum: f64 = 0,
        counts: [4]usize = @splat(0),
    };
    var agg: [policies.len]Agg = undefined;
    for (policies, 0..) |p, i| agg[i] = .{ .name = p.name };

    var resolved_root: usize = 0;
    var resolved_after: usize = 0;
    var ratio_sum: f64 = 0;
    var ratio_n: usize = 0;
    var nodes_root_sum: u64 = 0;
    var nodes_after_sum: u64 = 0;

    for (results) |r| {
        try w.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d:.4},{d:.4},", .{
            r.index,
            r.empties,
            r.max_tile,
            r.legal,
            r.spawned,
            @intFromBool(r.resolved_after),
            @intFromBool(r.resolved_root),
            r.nodes_after,
            r.nodes_root,
            r.v_net,
            r.v_oracle,
        });
        if (r.resolved_after and r.v_net != 0) {
            try w.print("{d:.4},", .{r.v_oracle / r.v_net});
        } else {
            try w.print("nan,", .{});
        }
        try w.print("{s},{d:.4}", .{ if (r.best_dir) |d| @tagName(d) else "none", r.best_value });
        for (policies, 0..) |_, pi| {
            try w.print(",{s},{d:.4}", .{ if (r.dirs[pi]) |d| @tagName(d) else "none", r.regrets[pi] });
        }
        try w.print("\n", .{});

        if (r.resolved_after) {
            resolved_after += 1;
            nodes_after_sum += r.nodes_after;
            if (r.v_net != 0) {
                ratio_sum += r.v_oracle / r.v_net;
                ratio_n += 1;
            }
        }
        if (!r.resolved_root) continue;
        resolved_root += 1;
        nodes_root_sum += r.nodes_root;
        for (policies, 0..) |_, pi| {
            const d = r.dirs[pi] orelse continue;
            agg[pi].n += 1;
            agg[pi].counts[dirIndex(d)] += 1;
            agg[pi].regret_sum += r.regrets[pi];
            agg[pi].regret_max = @max(agg[pi].regret_max, r.regrets[pi]);
            if (r.best_value != 0) agg[pi].rel_sum += r.regrets[pi] / r.best_value;
            if (r.regrets[pi] <= 1e-9) agg[pi].agree += 1 else agg[pi].worse += 1;
        }
    }
    try w.flush();

    std.debug.print(
        "summary: samples={d} resolved_after={d}/{d} resolved_root={d}/{d} wall={d:.2}s depth={s} cap={d} threads={d}\n",
        .{ n_take, resolved_after, n_take, resolved_root, n_take, wall_s, depth_text, opts.cap, parallel.thread_limit },
    );
    if (resolved_after > 0) {
        std.debug.print(
            "nodes: after mean={d:.0} root mean={d:.0}\n",
            .{ @as(f64, @floatFromInt(nodes_after_sum)) / @as(f64, @floatFromInt(resolved_after)), @as(f64, @floatFromInt(nodes_root_sum)) / @as(f64, @floatFromInt(@max(resolved_root, 1))) },
        );
    }
    if (ratio_n > 0) {
        std.debug.print("v_oracle/v_net: mean={d:.4} over {d} boards\n", .{ ratio_sum / @as(f64, @floatFromInt(ratio_n)), ratio_n });
    }
    for (agg) |a| {
        if (a.n == 0) continue;
        std.debug.print(
            "policy {s}: agree {d}/{d} ({d:.1}%) worse={d} mean_regret={d:.1} max={d:.1} mean_rel={d:.4} dirs up/left/down/right = {d}/{d}/{d}/{d}\n",
            .{
                a.name,
                a.agree,
                a.n,
                @as(f64, @floatFromInt(a.agree)) * 100.0 / @as(f64, @floatFromInt(a.n)),
                a.worse,
                a.regret_sum / @as(f64, @floatFromInt(a.n)),
                a.regret_max,
                a.rel_sum / @as(f64, @floatFromInt(a.n)),
                a.counts[0],
                a.counts[1],
                a.counts[2],
                a.counts[3],
            },
        );
    }
}
