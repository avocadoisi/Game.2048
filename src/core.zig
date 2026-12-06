const std = @import("std");

pub const BoardSize: usize = 4;
pub const BoardCellCount: usize = BoardSize * BoardSize;

/// u32 (not u16): a merge of two 32768 tiles produces 65536, which overflowed u16.
pub const Tile = u32;
pub const Board = [BoardSize][BoardSize]Tile;

pub const Direction = enum {
    up,
    left,
    down,
    right,

    pub fn parse(name: []const u8) ?Direction {
        return std.meta.stringToEnum(Direction, name);
    }
};

pub const MoveResult = struct {
    changed: bool,
    spawned: bool,
    score_delta: u32,
};

pub const MergeResult = struct {
    line: [BoardSize]Tile,
    changed: bool,
    score_delta: u32,
};

pub const SpawnError = error{
    OutOfBounds,
    Occupied,
    InvalidValue,
};

pub const Position = struct {
    row: usize,
    col: usize,
};

pub const GameState = struct {
    board: Board = std.mem.zeroes(Board),
    score: u32 = 0,

    pub fn initEmpty() GameState {
        return .{};
    }

    pub fn gameStart(rng: anytype) GameState {
        var state = GameState.initEmpty();
        _ = state.spawnRandomTile(rng);
        _ = state.spawnRandomTile(rng);
        return state;
    }

    pub fn move(self: *GameState, direction: Direction, rng: anytype) MoveResult {
        var result = self.slide(direction);
        result.spawned = result.changed and self.spawnRandomTile(rng);
        return result;
    }

    /// Slide and merge without spawning a tile (used by search). The direction is comptime-known in
    /// the worker, so the per-cell index mapping folds to constants instead of eight `switch` reads
    /// per line: the search slides four directions for every board it visits.
    pub fn slide(self: *GameState, direction: Direction) MoveResult {
        return switch (direction) {
            inline else => |d| self.slideOne(d),
        };
    }

    fn slideOne(self: *GameState, comptime direction: Direction) MoveResult {
        return self.slideImpl(false, direction);
    }

    /// Slide for a board whose tiles are all powers of two, which is every board the search builds
    /// (`spawnRandomTile` adds 2 or 4 and merges only double). Skips the per-cell power-of-two test
    /// that `slide` keeps for callers holding arbitrary tile values.
    pub fn slideTrusted(self: *GameState, direction: Direction) MoveResult {
        return switch (direction) {
            inline else => |d| self.slideTrustedOne(d),
        };
    }

    fn slideTrustedOne(self: *GameState, comptime direction: Direction) MoveResult {
        return self.slideImpl(true, direction);
    }

    fn slideImpl(self: *GameState, comptime trusted: bool, comptime direction: Direction) MoveResult {
        // Two passes over the four lines on purpose: packing all four keys first leaves four
        // independent table loads for the second pass, and a line merge is dominated by the load
        // (`row_table` is 192 KiB, so it comes from L2). Doing pack-merge-write per line instead
        // serialises each load behind the previous write.
        var keys: [BoardSize]u16 = undefined;
        var dirty: u32 = 0;
        inline for (0..BoardSize) |line_index| {
            var key: u16 = 0;
            inline for (0..BoardSize) |offset| {
                const p = cellAt(direction, line_index, offset);
                const value = self.board[p.row][p.col];
                if (comptime trusted) {
                    std.debug.assert(value == 0 or std.math.isPowerOfTwo(value));
                } else {
                    dirty |= value & (value -% 1);
                }
                const exp: u16 = @as(u4, @truncate(@ctz(value)));
                key |= exp << @intCast(offset * 4);
            }
            keys[line_index] = key;
        }
        // A tile that is not a power of two, or one above 32768, cannot come from the table.
        if (comptime !trusted) {
            if (dirty != 0) return self.slideGeneralOne(direction);
        }
        inline for (keys) |key| {
            if (rowOverflows(key)) return self.slideGeneralOne(direction);
        }

        var changed = false;
        var score_delta: u32 = 0;
        inline for (0..BoardSize) |line_index| {
            const key = keys[line_index];
            const bytes = row_table[key];
            const row: u16 = @as(u16, bytes[0]) | (@as(u16, bytes[1]) << 8);
            const first: u8 = bytes[2] & 0xf;
            const second: u8 = bytes[2] >> 4;
            inline for (0..BoardSize) |offset| {
                const exp: u4 = @truncate(row >> @intCast(offset * 4));
                const p = cellAt(direction, line_index, offset);
                self.board[p.row][p.col] = if (exp == 0) 0 else @as(Tile, 1) << exp;
            }
            changed = changed or (row != key);
            // `1 << exp` with the exp == 0 slot subtracted back out: no branch for "no merge here".
            score_delta += ((@as(u32, 1) << @intCast(first)) - @intFromBool(first == 0)) +
                ((@as(u32, 1) << @intCast(second)) - @intFromBool(second == 0));
        }

        self.score += score_delta;
        return .{ .changed = changed, .spawned = false, .score_delta = score_delta };
    }

    /// One line of a slide: whether the table changed it and the points its merges scored.
    pub const LineMerge = struct { changed: bool = false, score_delta: u32 = 0 };

    /// The four slides of one board, one entry per direction in `up`, `left`, `down`, `right` order.
    pub const SlideAll = struct {
        states: [4]GameState = undefined,
        results: [4]MoveResult = undefined,
        /// The per-line outcomes the direction's slide produced, in that direction's line order.
        lines: [4][BoardSize]LineMerge = undefined,
        /// The score of the board that was slid.
        score: u32 = 0,
        /// The board's own line keys, rows walked left and columns walked up, as `slideAll` packed
        /// them. A patched line needs one of them plus the nibble of the spawned cell, which is
        /// cheaper than packing the four cells again.
        rows: [BoardSize]u16 = undefined,
        cols: [BoardSize]u16 = undefined,

        /// The four children of a board that differs from the slid one by a single cell: only the
        /// line holding that cell can differ from the slide above, so its merge is redone and the
        /// other lines are taken over as they are. The search spawns one tile into an afterstate and
        /// then slides the result four ways, which is exactly this case.
        pub fn patch(self: *const SlideAll, base: Board, r: usize, c: usize, tile: Tile, out: *[4]GameState) [4]MoveResult {
            if (tile & (tile -% 1) != 0) {
                // Not a power of two: the caller is not the spawn path, so do the plain four slides.
                var child = GameState{ .board = base, .score = self.score };
                var ignored: [4][BoardSize]LineMerge = undefined;
                return child.slideAllInto(out, &ignored, null);
            }
            var results: [4]MoveResult = undefined;
            inline for ([_]Direction{ .up, .left, .down, .right }, 0..) |direction, k| {
                const line_index = switch (direction) {
                    .up, .down => c,
                    .left, .right => r,
                };
                // The afterstate leaves the spawned cell empty, so the line's packed key differs
                // from the slid board's own key by that one nibble: add it instead of packing the
                // four cells again.
                const slid_key = switch (direction) {
                    .up => self.cols[line_index],
                    .left => self.rows[line_index],
                    .down => reverseKey(self.cols[line_index]),
                    .right => reverseKey(self.rows[line_index]),
                };
                const offset: usize = switch (direction) {
                    .up => r,
                    .left => c,
                    .down => BoardSize - 1 - r,
                    .right => BoardSize - 1 - c,
                };
                const exp: u16 = @as(u4, @truncate(@ctz(tile)));
                const shift: u4 = @intCast(offset * 4);
                // Replace that nibble: the search always spawns into an empty cell, but the API
                // also takes a cell that already holds a tile, and the mask makes both cases exact.
                const key = (slid_key & ~(@as(u16, 0xf) << shift)) | (exp << shift);
                const merged = mergeKey(key);
                var changed: bool = merged.changed;
                var score_delta: u32 = merged.score_delta;
                inline for (0..BoardSize) |other| {
                    if (other != line_index) {
                        changed = changed or self.lines[k][other].changed;
                        score_delta += self.lines[k][other].score_delta;
                    }
                }
                out[k] = self.states[k];
                inline for (0..BoardSize) |cell| {
                    const p = cellAt(direction, line_index, cell);
                    out[k].board[p.row][p.col] = merged.line[cell];
                }
                out[k].score = self.score + score_delta;
                results[k] = .{ .changed = changed, .spawned = false, .score_delta = score_delta };
            }
            return results;
        }
    };

    /// The four slides of one board at once.
    ///
    /// A line and the same line walked the other way have nibble-reversed keys, so `down` and
    /// `right` need no cell-to-exponent pass of their own: the search slides every board it visits
    /// in all four directions, and this halves the packing work a slide pays.
    pub fn slideAll(self: *const GameState) SlideAll {
        var out: [4]GameState = undefined;
        var all: SlideAll = .{ .score = self.score };
        all.results = self.slideAllInto(&out, &all.lines, &all);
        all.states = out;
        return all;
    }

    fn slideAllInto(self: *const GameState, out: *[4]GameState, lines: *[4][BoardSize]LineMerge, keys: ?*SlideAll) [4]MoveResult {
        var rows: [BoardSize]u16 = undefined;
        var cols: [BoardSize]u16 = undefined;
        var dirty: u32 = 0;
        inline for (0..BoardSize) |line_index| {
            var row_key: u16 = 0;
            var col_key: u16 = 0;
            inline for (0..BoardSize) |offset| {
                const h = cellAt(.left, line_index, offset);
                const v = cellAt(.up, line_index, offset);
                const row_value = self.board[h.row][h.col];
                const col_value = self.board[v.row][v.col];
                dirty |= row_value & (row_value -% 1);
                dirty |= col_value & (col_value -% 1);
                row_key |= @as(u16, @as(u4, @truncate(@ctz(row_value)))) << @intCast(offset * 4);
                col_key |= @as(u16, @as(u4, @truncate(@ctz(col_value)))) << @intCast(offset * 4);
            }
            rows[line_index] = row_key;
            cols[line_index] = col_key;
        }
        if (keys) |all| {
            all.rows = rows;
            all.cols = cols;
        }
        if (dirty != 0) return self.slideAllSlow(out, lines);
        var results: [4]MoveResult = undefined;
        inline for ([_]Direction{ .up, .left, .down, .right }, 0..) |direction, k| {
            const keys_ = switch (direction) {
                .up => cols,
                .left => rows,
                .down => reverseLineKeys(&cols),
                .right => reverseLineKeys(&rows),
            };
            inline for (keys_) |key| {
                if (rowOverflows(key)) return self.slideAllSlow(out, lines);
            }
            out[k] = self.*;
            results[k] = writeSlides(&out[k], direction, keys_, &lines[k]);
        }
        return results;
    }

    /// `slideAll` for a board holding a tile the table cannot encode: every direction on the general
    /// path, which rebuilds the lines it needs.
    fn slideAllSlow(self: *const GameState, out: *[4]GameState, lines: *[4][BoardSize]LineMerge) [4]MoveResult {
        var results: [4]MoveResult = undefined;
        inline for ([_]Direction{ .up, .left, .down, .right }, 0..) |direction, k| {
            out[k] = self.*;
            results[k] = out[k].slideTrustedOne(direction);
            for (0..BoardSize) |line_index| {
                lines[k][line_index] = .{ .changed = results[k].changed, .score_delta = results[k].score_delta };
            }
        }
        return results;
    }

    /// Merges the packed keys of one direction into `target`'s cells and answers whether anything
    /// moved. `target` must already hold this board, so a line the table leaves alone keeps its
    /// cells.
    fn writeSlides(target: *GameState, comptime direction: Direction, keys: [BoardSize]u16, lines: *[BoardSize]LineMerge) MoveResult {
        var changed = false;
        var score_delta: u32 = 0;
        inline for (0..BoardSize) |line_index| {
            const key = keys[line_index];
            const bytes = row_table[key];
            const row: u16 = @as(u16, bytes[0]) | (@as(u16, bytes[1]) << 8);
            const first: u8 = bytes[2] & 0xf;
            const second: u8 = bytes[2] >> 4;
            inline for (0..BoardSize) |offset| {
                const exp: u4 = @truncate(row >> @intCast(offset * 4));
                const p = cellAt(direction, line_index, offset);
                target.board[p.row][p.col] = if (exp == 0) 0 else @as(Tile, 1) << exp;
            }
            const line_score = ((@as(u32, 1) << @intCast(first)) - @intFromBool(first == 0)) +
                ((@as(u32, 1) << @intCast(second)) - @intFromBool(second == 0));
            lines[line_index] = .{ .changed = row != key, .score_delta = line_score };
            changed = changed or (row != key);
            score_delta += line_score;
        }
        target.score += score_delta;
        return .{ .changed = changed, .spawned = false, .score_delta = score_delta };
    }

    /// The same four lines walked the other way: nibble 0 becomes the far cell, so `down` and
    /// `right` keys come from the `up` and `left` ones for four shifts and three masks.
    /// One line's key walked the other way: nibble `i` of the answer is nibble `3 - i` of the input.
    fn reverseKey(key: u16) u16 {
        return (key << 12) | ((key & 0x0f00) >> 4) | ((key & 0x00f0) << 4) | (key >> 12);
    }

    fn reverseLineKeys(keys: *const [BoardSize]u16) [BoardSize]u16 {
        var out: [BoardSize]u16 = undefined;
        for (keys, 0..) |key, i| out[i] = reverseKey(key);
        return out;
    }

    /// The general slide, for a board holding a tile the table cannot encode.
    fn slideGeneralOne(self: *GameState, comptime direction: Direction) MoveResult {
        var changed = false;
        var score_delta: u32 = 0;
        for (0..BoardSize) |line_index| {
            var line: [BoardSize]Tile = undefined;
            for (&line, 0..) |*cell, offset| {
                const p = cellAt(direction, line_index, offset);
                cell.* = self.board[p.row][p.col];
            }
            const merged = mergeLine(line);
            for (merged.line, 0..) |value, offset| {
                const p = cellAt(direction, line_index, offset);
                self.board[p.row][p.col] = value;
            }
            changed = changed or merged.changed;
            score_delta += merged.score_delta;
        }
        self.score += score_delta;
        return .{ .changed = changed, .spawned = false, .score_delta = score_delta };
    }

    pub fn moveUp(self: *GameState, rng: anytype) MoveResult {
        return self.move(.up, rng);
    }

    pub fn moveLeft(self: *GameState, rng: anytype) MoveResult {
        return self.move(.left, rng);
    }

    pub fn moveDown(self: *GameState, rng: anytype) MoveResult {
        return self.move(.down, rng);
    }

    pub fn moveRight(self: *GameState, rng: anytype) MoveResult {
        return self.move(.right, rng);
    }

    pub fn spawnRandomTile(self: *GameState, rng: anytype) bool {
        var empties: [BoardCellCount]Position = undefined;
        var empty_count: usize = 0;

        for (0..BoardSize) |row| {
            for (0..BoardSize) |col| {
                if (self.board[row][col] == 0) {
                    empties[empty_count] = .{ .row = row, .col = col };
                    empty_count += 1;
                }
            }
        }

        if (empty_count == 0) return false;

        const pos = empties[rng.uintLessThan(usize, empty_count)];
        const value: Tile = if (rng.uintLessThan(u8, 10) == 0) 4 else 2;
        self.board[pos.row][pos.col] = value;
        return true;
    }

    pub fn spawnAt(self: *GameState, pos: Position, value: Tile) SpawnError!void {
        if (pos.row >= BoardSize or pos.col >= BoardSize) return error.OutOfBounds;
        if (self.board[pos.row][pos.col] != 0) return error.Occupied;
        if (value != 2 and value != 4) return error.InvalidValue;

        self.board[pos.row][pos.col] = value;
    }

    /// True when `slide(direction)` would change the board. Does not modify the state.
    pub fn canSlide(self: GameState, direction: Direction) bool {
        return switch (direction) {
            inline else => |d| self.canSlideOne(d),
        };
    }

    fn canSlideOne(self: GameState, comptime direction: Direction) bool {
        for (0..BoardSize) |line_index| {
            var line: [BoardSize]Tile = undefined;
            for (&line, 0..) |*cell, offset| {
                const p = cellAt(direction, line_index, offset);
                cell.* = self.board[p.row][p.col];
            }
            if (mergeLine(line).changed) return true;
        }
        return false;
    }

    pub fn isGameOver(self: GameState) bool {
        for (0..BoardSize) |row| {
            for (0..BoardSize) |col| {
                const value = self.board[row][col];
                if (value == 0) return false;
                if (row + 1 < BoardSize and self.board[row + 1][col] == value) return false;
                if (col + 1 < BoardSize and self.board[row][col + 1] == value) return false;
            }
        }
        return true;
    }
};

/// Positions remembered for undo, newest last (issue #369). A ring, so remembering a move never
/// allocates or shifts: once `depth` states are held, the oldest is forgotten, which is exactly the
/// "20 steps back, older boards may be dropped" contract of the UI.
pub const History = struct {
    /// Steps the pages offer. 20 states are 20 * 68 B = 1.4 KB, small enough to keep in wasm memory.
    pub const depth: usize = 20;

    states: [depth]GameState = undefined,
    /// Index of the oldest remembered state.
    first: usize = 0,
    /// Remembered states, `0..depth`.
    count: usize = 0,

    pub fn clear(self: *History) void {
        self.first = 0;
        self.count = 0;
    }

    /// Remember `state` as the position that a following `pop` goes back to.
    pub fn push(self: *History, state: GameState) void {
        if (self.count < depth) {
            self.states[(self.first + self.count) % depth] = state;
            self.count += 1;
            return;
        }
        self.states[self.first] = state;
        self.first = (self.first + 1) % depth;
    }

    /// Remove and return the newest remembered state; null when there is nothing left to undo.
    pub fn pop(self: *History) ?GameState {
        if (self.count == 0) return null;
        self.count -= 1;
        return self.states[(self.first + self.count) % depth];
    }
};

pub fn gameStart(rng: anytype) GameState {
    return GameState.gameStart(rng);
}

pub fn moveUp(state: *GameState, rng: anytype) MoveResult {
    return state.moveUp(rng);
}

pub fn moveLeft(state: *GameState, rng: anytype) MoveResult {
    return state.moveLeft(rng);
}

pub fn moveDown(state: *GameState, rng: anytype) MoveResult {
    return state.moveDown(rng);
}

pub fn moveRight(state: *GameState, rng: anytype) MoveResult {
    return state.moveRight(rng);
}

pub fn spawn(state: *GameState, rng: anytype) bool {
    return state.spawnRandomTile(rng);
}

/// Number of empty (0) cells. Board predicates live in core so the solver's spawn samplers,
/// its diagnostics and the play loops do not each carry their own scan.
pub fn countEmpty(board: Board) usize {
    var n: usize = 0;
    for (board) |row| for (row) |value| {
        if (value == 0) n += 1;
    };
    return n;
}

/// Largest tile on the board; 0 when the board is empty.
pub fn maxTile(board: Board) Tile {
    var best: Tile = 0;
    for (board) |row| for (row) |value| {
        best = @max(best, value);
    };
    return best;
}

/// Slide tiles toward index 0 and merge each equal pair once (left-to-right).
/// Uses a precomputed table when every tile is a power of two the table can encode; otherwise the
/// general path (`mergeLineSlow`) runs, so odd tile values still behave the same.
pub fn mergeLine(line: [BoardSize]Tile) MergeResult {
    // Packing has no branch: `@ctz(0)` is 32, whose low nibble is 0, so an empty cell lands in the
    // key as 0 exactly as the explicit zero case did. `dirty` collects "not a power of two" with a
    // subtraction and an OR per cell; a tile whose exponent does not fit four bits (65536 and up)
    // is caught by `rowOverflows` instead.
    var key: u16 = 0;
    var dirty: u32 = 0;
    inline for (line, 0..) |value, i| {
        dirty |= value & (value -% 1);
        const exp: u16 = @as(u4, @truncate(@ctz(value)));
        key |= exp << @intCast(i * 4);
    }
    if (dirty != 0) return mergeLineSlow(line);
    return mergeKey(key);
}

/// The table lookup for a packed line key whose tiles are all powers of two. Kept apart from
/// `mergeLine` so `GameState.slide` can pack the key while reading the board and never build the
/// four-tile line: the slide runs ~24k times per searched move.
inline fn mergeKey(key: u16) MergeResult {
    if (rowOverflows(key)) return mergeLineSlow(lineFromKey(key));
    const bytes = row_table[key];
    const row: u16 = @as(u16, bytes[0]) | (@as(u16, bytes[1]) << 8);
    const first: u8 = bytes[2] & 0xf;
    const second: u8 = bytes[2] >> 4;
    var merged: [BoardSize]Tile = undefined;
    inline for (&merged, 0..) |*cell, i| {
        const exp: u4 = @truncate(row >> @intCast(i * 4));
        cell.* = if (exp == 0) 0 else @as(Tile, 1) << exp;
    }
    // `1 << exp` with the exp == 0 slot subtracted back out: no branch for "no merge here".
    const score_delta = ((@as(u32, 1) << @intCast(first)) - @intFromBool(first == 0)) +
        ((@as(u32, 1) << @intCast(second)) - @intFromBool(second == 0));
    return .{ .line = merged, .changed = row != key, .score_delta = score_delta };
}

const RowTables = struct {
    /// rows[key] packs one row into 3 little-endian bytes:
    /// - bits 0..15: merged line as 4 nibbles of log2 tile values (0 = empty);
    /// - bits 16..19: exponent of the first merged tile (0 = no merge);
    /// - bits 20..23: exponent of the second merged tile (0 = no merge).
    /// A 4-cell row merges at most twice, so the two exponents recover
    /// `score_delta` exactly as `1 << exp` each. Three bytes, not four: the table is indexed at
    /// random and 192 KiB already overflows L1, so widening every entry to a word measured slower.
    rows: [65536][3]u8,
    /// Set for keys whose merge produces a tile above 32768: its exponent (16)
    /// does not fit a nibble, so `mergeLine` takes `mergeLineSlow` for them.
    overflow: [65536 / 8]u8,
};

/// row_table[key]: key packs 4 nibbles of log2 tile values, offset 0 in the low nibble.
const row_table: [65536][3]u8 = row_tables.rows;
/// row_overflow[key >> 3] bit (key & 7): true for the keys the table cannot hold.
const row_overflow: [65536 / 8]u8 = row_tables.overflow;

/// The bit `row_overflow` uses for `key`.
inline fn overflowBit(key: u16) u8 {
    return @as(u8, 1) << @truncate(key);
}

inline fn rowOverflows(key: u16) bool {
    return (row_overflow[key >> 3] & overflowBit(key)) != 0;
}

const row_tables: RowTables = blk: {
    @setEvalBranchQuota(1_000_000_000);
    var t: RowTables = .{ .rows = std.mem.zeroes([65536][3]u8), .overflow = @splat(0) };
    for (0..65536) |key| {
        var line: [BoardSize]Tile = undefined;
        var packed_line: [BoardSize]Tile = @splat(0);
        var count: usize = 0;
        for (&line, 0..) |*cell, i| {
            const exp: u4 = @truncate(key >> @intCast(i * 4));
            cell.* = if (exp == 0) 0 else @as(Tile, 1) << exp;
            if (cell.* != 0) {
                packed_line[count] = cell.*;
                count += 1;
            }
        }
        const merged = mergeLineSlow(line);
        var row: u16 = 0;
        var ok = true;
        for (merged.line, 0..) |value, i| {
            const exp: u16 = if (value == 0) 0 else @ctz(value);
            if (exp > 15) {
                ok = false;
            } else {
                row |= exp << @intCast(i * 4);
            }
        }
        // Merged exponents in merge order (0 = no merge at that slot).
        var exps: [2]u8 = .{ 0, 0 };
        var read: usize = 0;
        while (read < count) {
            const value = packed_line[read];
            if (read + 1 < count and packed_line[read + 1] == value) {
                const exp: u16 = @ctz(value * 2);
                if (exp > 15 or exps[exps.len - 1] != 0) {
                    ok = false;
                } else if (exps[0] == 0) {
                    exps[0] = @intCast(exp);
                } else {
                    exps[1] = @intCast(exp);
                }
                read += 2;
            } else {
                read += 1;
            }
        }
        if (ok) {
            var score: u32 = 0;
            for (exps) |exp| {
                if (exp != 0) score += @as(u32, 1) << @intCast(exp);
            }
            std.debug.assert(score == merged.score_delta);
            t.rows[key] = .{ @truncate(row), @truncate(row >> 8), exps[0] | (exps[1] << 4) };
        } else {
            t.overflow[key >> 3] |= overflowBit(@intCast(key));
        }
    }
    break :blk t;
};

/// The four tiles a packed key describes; only called on the slow path, where every tile is a power
/// of two the table cannot encode.
fn lineFromKey(key: u16) [BoardSize]Tile {
    var line: [BoardSize]Tile = undefined;
    for (&line, 0..) |*cell, i| {
        const exp: u4 = @truncate(key >> @intCast(i * 4));
        cell.* = if (exp == 0) 0 else @as(Tile, 1) << exp;
    }
    return line;
}

fn mergeLineSlow(line: [BoardSize]Tile) MergeResult {
    var packed_tiles: [BoardSize]Tile = @splat(0);
    var count: usize = 0;
    for (line) |value| {
        if (value != 0) {
            packed_tiles[count] = value;
            count += 1;
        }
    }

    var merged: [BoardSize]Tile = @splat(0);
    var score_delta: u32 = 0;
    var read: usize = 0;
    var write: usize = 0;
    while (read < count) : (write += 1) {
        const value = packed_tiles[read];
        if (read + 1 < count and packed_tiles[read + 1] == value) {
            merged[write] = value * 2;
            score_delta += value * 2;
            read += 2;
        } else {
            merged[write] = value;
            read += 1;
        }
    }

    return .{
        .line = merged,
        .changed = !std.mem.eql(Tile, &line, &merged),
        .score_delta = score_delta,
    };
}

/// Where the tiles that changed came from, for the UI's per-cell animation: `spawn` is the cell the
/// new tile appeared in (`BoardCellCount` when the move spawned nothing) and `merges` has a bit set
/// for every cell that is the result of two tiles merging.
pub const MergeHint = struct {
    spawn: u32 = BoardCellCount,
    merges: u32 = 0,
};

/// Classify one applied move into "this cell is a merge result" and "this cell is the new spawn".
///
/// The slide itself is table-driven and does not keep the merge positions, and putting that in its
/// inner loop would cost the search: this walks the lines a second time instead, which is fine for
/// the one call per human move. `after` must be the board after the slide *and* the spawn.
pub fn classifyMove(before: Board, after: Board, direction: Direction) MergeHint {
    // `cellAt` needs the direction at comptime, so each direction gets its own instantiation.
    return switch (direction) {
        inline else => |d| classifyMoveOne(before, after, d),
    };
}

fn classifyMoveOne(before: Board, after: Board, comptime direction: Direction) MergeHint {
    var hint = MergeHint{};
    // Replay the slide, keeping the merge positions the table cannot report.
    var slid = before;
    inline for (0..BoardSize) |line| {
        // Vacated cells go first: a merge compares neighbours in the packed line, not on the board.
        var dense: [BoardSize]Tile = @splat(0);
        var kept: usize = 0;
        for (0..BoardSize) |offset| {
            const p = cellAt(direction, line, offset);
            const value = before[p.row][p.col];
            if (value != 0) {
                dense[kept] = value;
                kept += 1;
            }
        }
        var output: [BoardSize]Tile = @splat(0);
        var put: usize = 0;
        var read: usize = 0;
        while (read < kept) {
            if (read + 1 < kept and dense[read + 1] == dense[read]) {
                output[put] = dense[read] * 2;
                const p = cellAt(direction, line, put);
                hint.merges |= @as(u32, 1) << @intCast(p.row * BoardSize + p.col);
                read += 2;
            } else {
                output[put] = dense[read];
                read += 1;
            }
            put += 1;
        }
        for (0..BoardSize) |offset| {
            const p = cellAt(direction, line, offset);
            slid[p.row][p.col] = output[offset];
        }
    }
    // The spawn is the cell that differs from the replayed slide. A 4 that came from a merge is
    // already in `slid`, so only the freshly placed tile shows up here.
    for (0..BoardSize) |row| {
        for (0..BoardSize) |col| {
            if (after[row][col] != slid[row][col]) hint.spawn = @intCast(row * BoardSize + col);
        }
    }
    return hint;
}

/// Board cell for the `offset`-th cell of a line, where offset 0 is the cell
/// the tiles slide toward (left column, right column, top row, bottom row).
pub fn cellAt(comptime direction: Direction, line_index: usize, offset: usize) Position {
    const far = BoardSize - 1 - offset;
    return switch (direction) {
        .left => .{ .row = line_index, .col = offset },
        .right => .{ .row = line_index, .col = far },
        .up => .{ .row = offset, .col = line_index },
        .down => .{ .row = far, .col = line_index },
    };
}

const SequenceRng = struct {
    values: []const usize,
    index: usize = 0,

    pub fn uintLessThan(self: *SequenceRng, comptime T: type, upper: T) T {
        std.debug.assert(self.index < self.values.len);
        const raw = self.values[self.index];
        self.index += 1;
        return @intCast(raw % @as(usize, upper));
    }
};

const NoCallRng = struct {
    pub fn uintLessThan(_: *NoCallRng, comptime T: type, _: T) T {
        @panic("rng should not be called");
    }
};

fn countTiles(board: Board) usize {
    var count: usize = 0;
    for (board) |row| {
        for (row) |value| {
            if (value != 0) count += 1;
        }
    }
    return count;
}

test "mergeLine merges each pair once" {
    const merged = mergeLine(.{ 2, 2, 2, 2 });
    try std.testing.expectEqual([BoardSize]Tile{ 4, 4, 0, 0 }, merged.line);
    try std.testing.expect(merged.changed);
    try std.testing.expectEqual(@as(u32, 8), merged.score_delta);
}

test "mergeLine does not chain a new merge onto an existing one" {
    const merged = mergeLine(.{ 2, 2, 4, 0 });
    try std.testing.expectEqual([BoardSize]Tile{ 4, 4, 0, 0 }, merged.line);
    try std.testing.expectEqual(@as(u32, 4), merged.score_delta);
}

test "mergeLine compacts gaps without merging" {
    const merged = mergeLine(.{ 0, 2, 0, 4 });
    try std.testing.expectEqual([BoardSize]Tile{ 2, 4, 0, 0 }, merged.line);
    try std.testing.expect(merged.changed);
    try std.testing.expectEqual(@as(u32, 0), merged.score_delta);
}

test "mergeLine reports unchanged for packed non-mergeable line" {
    const merged = mergeLine(.{ 2, 4, 8, 0 });
    try std.testing.expect(!merged.changed);
    try std.testing.expectEqual(@as(u32, 0), merged.score_delta);
}

test "mergeLine of empty line is unchanged" {
    const merged = mergeLine(.{ 0, 0, 0, 0 });
    try std.testing.expectEqual([BoardSize]Tile{ 0, 0, 0, 0 }, merged.line);
    try std.testing.expect(!merged.changed);
}

test "mergeLine does not overflow when tile reaches 65536" {
    const merged = mergeLine(.{ 32768, 32768, 0, 0 });
    try std.testing.expectEqual([BoardSize]Tile{ 65536, 0, 0, 0 }, merged.line);
    try std.testing.expectEqual(@as(u32, 65536), merged.score_delta);
}

test "moveLeft merges line vectors and then spawns" {
    var game = GameState{
        .board = .{
            .{ 2, 0, 2, 0 },
            .{ 0, 0, 0, 0 },
            .{ 2, 2, 4, 0 },
            .{ 0, 0, 0, 0 },
        },
        .score = 0,
    };

    var rng = SequenceRng{ .values = &[_]usize{ 0, 1 } };
    const result = game.moveLeft(&rng);

    const expected_board: Board = .{
        .{ 4, 2, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 4, 4, 0, 0 },
        .{ 0, 0, 0, 0 },
    };

    try std.testing.expectEqual(expected_board, game.board);
    try std.testing.expect(result.changed);
    try std.testing.expect(result.spawned);
    try std.testing.expectEqual(@as(u32, 8), result.score_delta);
    try std.testing.expectEqual(@as(u32, 8), game.score);
}

test "classifyMove's merge mask explains the whole score of a slide (#380)" {
    // Property check: over random boards and all four directions, the cells the mask names hold
    // exactly the tiles that were created by a merge, so their sum is the slide's score delta.
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const random = prng.random();
    for (0..200) |_| {
        var game = GameState{};
        for (0..BoardSize) |row| {
            for (0..BoardSize) |col| {
                const roll = random.intRangeAtMost(u8, 0, 5);
                game.board[row][col] = if (roll < 2) 0 else @as(Tile, 1) << @intCast(roll);
            }
        }
        const before = game.board;
        inline for (std.enums.values(Direction)) |direction| {
            var slid_game = GameState{ .board = before };
            const slid = slid_game.slide(direction);
            const hint = classifyMove(before, slid_game.board, direction);
            var merged_total: u32 = 0;
            for (0..BoardSize) |row| {
                for (0..BoardSize) |col| {
                    const bit = @as(u32, 1) << @intCast(row * BoardSize + col);
                    if (hint.merges & bit == 0) continue;
                    merged_total += slid_game.board[row][col];
                }
            }
            try std.testing.expectEqual(slid.score_delta, merged_total);
            // No spawn happened, so the board equals the replay and there is nothing to point at.
            try std.testing.expectEqual(@as(u32, BoardCellCount), hint.spawn);
        }
    }
}

test "classifyMove marks the merged cell and the cell the spawn landed in (#379)" {
    const before: Board = .{
        .{ 2, 2, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const after: Board = .{
        .{ 4, 0, 0, 0 },
        .{ 0, 0, 0, 2 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const hint = classifyMove(before, after, .left);
    try std.testing.expectEqual(@as(u32, 1), hint.merges);
    try std.testing.expectEqual(@as(u32, 7), hint.spawn);
}

test "classifyMove keeps a slide separate from a merge (#379)" {
    const before: Board = .{
        .{ 0, 2, 4, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const after: Board = .{
        .{ 2, 4, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 2 },
    };
    const hint = classifyMove(before, after, .left);
    try std.testing.expectEqual(@as(u32, 0), hint.merges);
    try std.testing.expectEqual(@as(u32, 15), hint.spawn);
}

test "classifyMove merges a triple once, like the slide does (#379)" {
    const before: Board = .{
        .{ 2, 2, 2, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const after: Board = .{
        .{ 4, 2, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    const hint = classifyMove(before, after, .left);
    try std.testing.expectEqual(@as(u32, 1), hint.merges);
    try std.testing.expectEqual(@as(u32, BoardCellCount), hint.spawn);
}

test "classifyMove reads the merge positions along the direction (#379)" {
    const before: Board = .{
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 8, 0, 0, 8 },
    };
    const after: Board = .{
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 16 },
    };
    const hint = classifyMove(before, after, .right);
    try std.testing.expectEqual(@as(u32, 1) << 15, hint.merges);
    try std.testing.expectEqual(@as(u32, BoardCellCount), hint.spawn);
}

test "moveLeft does not spawn on unchanged board" {
    const board_before: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 512, 1024, 2, 4 },
        .{ 8, 16, 32, 64 },
    };

    var game = GameState{ .board = board_before, .score = 100 };
    var rng = NoCallRng{};
    const result = game.moveLeft(&rng);

    try std.testing.expect(!result.changed);
    try std.testing.expect(!result.spawned);
    try std.testing.expectEqual(@as(u32, 0), result.score_delta);
    try std.testing.expectEqual(@as(u32, 100), game.score);
    try std.testing.expectEqual(board_before, game.board);
}

test "moveUp slides and merges toward the top row" {
    var game = GameState{ .board = .{
        .{ 2, 0, 0, 0 },
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 4, 0, 0, 0 },
    } };
    var rng = SequenceRng{ .values = &[_]usize{ 0, 0 } };
    _ = game.moveUp(&rng);

    try std.testing.expectEqual(@as(Tile, 4), game.board[0][0]);
    try std.testing.expectEqual(@as(Tile, 4), game.board[1][0]);
    try std.testing.expectEqual(@as(Tile, 0), game.board[2][0]);
    try std.testing.expectEqual(@as(Tile, 0), game.board[3][0]);
}

test "moveDown slides and merges toward the bottom row" {
    var game = GameState{ .board = .{
        .{ 2, 0, 0, 0 },
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 4, 0, 0, 0 },
    } };
    // after the move column 0 is {0,0,4,4}; the spawn lands in the first empty cell (0,0)
    var rng = SequenceRng{ .values = &[_]usize{ 0, 1 } };
    _ = game.moveDown(&rng);

    try std.testing.expectEqual(@as(Tile, 2), game.board[0][0]);
    try std.testing.expectEqual(@as(Tile, 0), game.board[1][0]);
    try std.testing.expectEqual(@as(Tile, 4), game.board[2][0]);
    try std.testing.expectEqual(@as(Tile, 4), game.board[3][0]);
}

test "moveRight slides and merges toward the right column" {
    var game = GameState{ .board = .{
        .{ 2, 2, 0, 4 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    // after the move row 0 is {0,0,4,4}; spawn of 2 lands in first empty cell (0,0)
    var rng = SequenceRng{ .values = &[_]usize{ 0, 1 } };
    const result = game.moveRight(&rng);

    try std.testing.expectEqual([BoardSize]Tile{ 2, 0, 4, 4 }, game.board[0]);
    try std.testing.expect(result.changed);
    try std.testing.expectEqual(@as(u32, 4), result.score_delta);
}

test "move spawns into a cell freed by a merge" {
    var game = GameState{ .board = .{
        .{ 2, 4, 8, 16 },
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 32, 64, 128, 256 },
    } };
    // moveUp merges every column pair: 8 tiles remain, rows 2-3 are empty.
    // rng index 0 -> first empty (2,0); value roll 1 -> 2.
    var rng = SequenceRng{ .values = &[_]usize{ 0, 1 } };
    const result = game.moveUp(&rng);

    try std.testing.expect(result.changed);
    try std.testing.expect(result.spawned);
    try std.testing.expectEqual(@as(Tile, 2), game.board[2][0]);
    try std.testing.expectEqual(@as(usize, 9), countTiles(game.board));
}

test "spawnRandomTile returns false on full board" {
    var game = GameState{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };
    var rng = NoCallRng{};
    try std.testing.expect(!game.spawnRandomTile(&rng));
}

test "spawnRandomTile picks the rng-chosen empty cell and spawns 4 on a 1-in-10 roll" {
    var game = GameState{ .board = .{
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    // empties in row-major order: (0,1)(0,2)(0,3)(1,0)...; index 1 -> (0,2)
    // value roll 0 -> 4
    var rng = SequenceRng{ .values = &[_]usize{ 1, 0 } };
    try std.testing.expect(game.spawnRandomTile(&rng));
    try std.testing.expectEqual(@as(Tile, 4), game.board[0][2]);
}

test "spawnAt rejects out of bounds, occupied, and invalid values" {
    var game = GameState{ .board = .{
        .{ 2, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    try std.testing.expectError(error.OutOfBounds, game.spawnAt(.{ .row = 4, .col = 0 }, 2));
    try std.testing.expectError(error.Occupied, game.spawnAt(.{ .row = 0, .col = 0 }, 2));
    try std.testing.expectError(error.InvalidValue, game.spawnAt(.{ .row = 1, .col = 1 }, 8));
    try game.spawnAt(.{ .row = 1, .col = 1 }, 4);
    try std.testing.expectEqual(@as(Tile, 4), game.board[1][1]);
}

test "Direction.parse accepts only the four direction names" {
    try std.testing.expectEqual(Direction.up, Direction.parse("up").?);
    try std.testing.expectEqual(Direction.right, Direction.parse("right").?);
    try std.testing.expectEqual(@as(?Direction, null), Direction.parse("w"));
    try std.testing.expectEqual(@as(?Direction, null), Direction.parse(""));
}

test "gameStart spawns two deterministic tiles" {
    var rng = SequenceRng{ .values = &[_]usize{ 0, 1, 0, 1 } };
    const game = GameState.gameStart(&rng);

    const expected_board: Board = .{
        .{ 2, 2, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };

    try std.testing.expectEqual(expected_board, game.board);
    try std.testing.expectEqual(@as(usize, 2), countTiles(game.board));
    try std.testing.expectEqual(@as(u32, 0), game.score);
}

test "same seed reproduces the same game" {
    var a = std.Random.DefaultPrng.init(12345);
    var b = std.Random.DefaultPrng.init(12345);
    var ga = GameState.gameStart(a.random());
    var gb = GameState.gameStart(b.random());
    for ([_]Direction{ .left, .up, .right, .down, .left }) |d| {
        _ = ga.move(d, a.random());
        _ = gb.move(d, b.random());
    }
    try std.testing.expectEqual(ga.board, gb.board);
    try std.testing.expectEqual(ga.score, gb.score);
}

test "isGameOver detects playable and terminal boards" {
    const terminal: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
    } };

    const playable: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 2, 4, 8 },
        .{ 16, 32, 64, 128 },
    } };

    try std.testing.expect(terminal.isGameOver());
    try std.testing.expect(!playable.isGameOver());
}

test "isGameOver is false while an empty cell remains" {
    const state: GameState = .{ .board = .{
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 2 },
        .{ 2, 4, 2, 4 },
        .{ 4, 2, 4, 0 },
    } };
    try std.testing.expect(!state.isGameOver());
}

test "slide merges like move but never spawns" {
    var game = GameState{ .board = .{
        .{ 2, 0, 2, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    const result = game.slide(.left);

    try std.testing.expectEqual([BoardSize]Tile{ 4, 0, 0, 0 }, game.board[0]);
    try std.testing.expect(result.changed);
    try std.testing.expect(!result.spawned);
    try std.testing.expectEqual(@as(u32, 4), result.score_delta);
    try std.testing.expectEqual(@as(u32, 4), game.score);
}

test "slide takes the general path for tiles the table cannot encode" {
    var odd = GameState{ .board = .{
        .{ 3, 3, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    const odd_result = odd.slide(.left);

    try std.testing.expectEqual([BoardSize]Tile{ 6, 0, 0, 0 }, odd.board[0]);
    try std.testing.expect(odd_result.changed);
    try std.testing.expectEqual(@as(u32, 6), odd_result.score_delta);

    var big = GameState{ .board = .{
        .{ 32768, 32768, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    } };
    const big_result = big.slide(.left);

    try std.testing.expectEqual([BoardSize]Tile{ 65536, 0, 0, 0 }, big.board[0]);
    try std.testing.expect(big_result.changed);
    try std.testing.expectEqual(@as(u32, 65536), big_result.score_delta);
}

test "slide and slideTrusted agree on every line key, overflow rows included" {
    for (0..65536) |key| {
        var row_board: Board = std.mem.zeroes(Board);
        var col_board: Board = std.mem.zeroes(Board);
        for (0..BoardSize) |i| {
            const exp: u4 = @truncate(key >> @intCast(i * 4));
            const tile: Tile = if (exp == 0) 0 else @as(Tile, 1) << exp;
            row_board[0][i] = tile;
            col_board[i][0] = tile;
        }
        const cases = [_]struct { board: Board, direction: Direction }{
            .{ .board = row_board, .direction = .left },
            .{ .board = row_board, .direction = .right },
            .{ .board = col_board, .direction = .up },
            .{ .board = col_board, .direction = .down },
        };
        for (cases) |case| {
            var general = GameState{ .board = case.board, .score = 7 };
            var trusted = general;
            const general_result = general.slide(case.direction);
            const trusted_result = trusted.slideTrusted(case.direction);
            try std.testing.expectEqual(general_result.changed, trusted_result.changed);
            try std.testing.expectEqual(general_result.score_delta, trusted_result.score_delta);
            try std.testing.expectEqual(general.board, trusted.board);
            try std.testing.expectEqual(general.score, trusted.score);
        }
    }
}

test "mergeLine table matches the general path for every key, overflow rows included" {
    for (0..65536) |key| {
        var line: [BoardSize]Tile = undefined;
        for (&line, 0..) |*cell, i| {
            const exp: u4 = @truncate(key >> @intCast(i * 4));
            cell.* = if (exp == 0) 0 else @as(Tile, 1) << exp;
        }
        const fast = mergeLine(line);
        const slow = mergeLineSlow(line);
        try std.testing.expectEqual(slow.line, fast.line);
        try std.testing.expectEqual(slow.changed, fast.changed);
        try std.testing.expectEqual(slow.score_delta, fast.score_delta);
        // The bitset must hold exactly the keys the 3-byte entry cannot encode:
        // a merge above 32768 has exponent 16, which is not a nibble.
        var overflow = false;
        for (slow.line) |value| {
            if (value != 0 and @ctz(value) > 15) overflow = true;
        }
        try std.testing.expectEqual(overflow, rowOverflows(@intCast(key)));
    }
}

test "row table is 3 bytes per key plus an 8 KiB overflow bitset" {
    try std.testing.expectEqual(@as(usize, 65536), row_table.len);
    try std.testing.expectEqual(@as(usize, 196_608), @sizeOf(@TypeOf(row_table)));
    try std.testing.expectEqual(@as(usize, 8_192), @sizeOf(@TypeOf(row_overflow)));
}

test "mergeLine falls back for tiles the table cannot hold" {
    const big = mergeLine(.{ 65536, 65536, 3, 0 });
    try std.testing.expectEqual([BoardSize]Tile{ 131072, 3, 0, 0 }, big.line);
    try std.testing.expectEqual(@as(u32, 131072), big.score_delta);
    const odd = mergeLine(.{ 3, 3, 0, 0 });
    try std.testing.expectEqual([BoardSize]Tile{ 6, 0, 0, 0 }, odd.line);
}

test "countEmpty and maxTile on an empty, a full and an equal-maximum board" {
    const empty: Board = std.mem.zeroes(Board);
    try std.testing.expectEqual(@as(usize, BoardCellCount), countEmpty(empty));
    try std.testing.expectEqual(@as(Tile, 0), maxTile(empty));

    const full: Board = .{
        .{ 2, 4, 8, 16 },
        .{ 32, 64, 128, 256 },
        .{ 512, 1024, 2048, 4096 },
        .{ 2, 4, 8, 16 },
    };
    try std.testing.expectEqual(@as(usize, 0), countEmpty(full));
    try std.testing.expectEqual(@as(Tile, 4096), maxTile(full));

    // two cells share the maximum: maxTile must return it, not depend on the scan order
    const tie: Board = .{
        .{ 2048, 0, 0, 0 },
        .{ 0, 0, 0, 2048 },
        .{ 0, 512, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    try std.testing.expectEqual(@as(usize, 13), countEmpty(tie));
    try std.testing.expectEqual(@as(Tile, 2048), maxTile(tie));
}

test "slideAll matches the four single slides on every board of a game" {
    var rng = std.Random.DefaultPrng.init(9000);
    var state = GameState.gameStart(rng.random());
    var boards: usize = 0;
    for (0..400) |_| {
        const all = state.slideAll();
        const directions = [_]Direction{ .up, .left, .down, .right };
        for (directions, 0..) |d, k| {
            var single = state;
            const moved = single.slideTrusted(d);
            try std.testing.expectEqual(moved.changed, all.results[k].changed);
            try std.testing.expectEqual(moved.score_delta, all.results[k].score_delta);
            try std.testing.expectEqual(single.score, all.states[k].score);
            try std.testing.expectEqual(single.board, all.states[k].board);
            // the patched children of a one-cell edit must be the slides of that board
            const cell = rng.random().uintLessThan(usize, BoardCellCount);
            const tile: Tile = if (rng.random().boolean()) 2 else 4;
            var patched: [4]GameState = undefined;
            const patched_results = all.patch(state.board, cell / BoardSize, cell % BoardSize, tile, &patched);
            var edited = state;
            edited.board[cell / BoardSize][cell % BoardSize] = tile;
            const expected = edited.slideAll();
            for (directions, 0..) |_, j| {
                try std.testing.expectEqual(expected.results[j].changed, patched_results[j].changed);
                try std.testing.expectEqual(expected.results[j].score_delta, patched_results[j].score_delta);
                try std.testing.expectEqual(expected.states[j].score, patched[j].score);
                try std.testing.expectEqual(expected.states[j].board, patched[j].board);
            }
        }
        boards += 1;
        // keep the walk moving: play a random direction and spawn
        var played = false;
        for (0..16) |_| {
            const d = directions[rng.random().uintLessThan(usize, 4)];
            var next = state;
            if (next.slide(d).changed) {
                _ = next.spawnRandomTile(rng.random());
                state = next;
                played = true;
                break;
            }
        }
        if (!played) break;
    }
    // A single random direction per move is much worse play than the search's best-of-four, so the
    // walk dies early; forty boards still cover empties, merges and the patched one-cell edit.
    try std.testing.expect(boards > 40);
}

test "canSlide matches slide(...).changed without changing the board" {
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    for (0..20_000) |_| {
        var board: Board = undefined;
        for (&board) |*row| {
            for (row) |*cell| {
                cell.* = if (rng.uintLessThan(u8, 3) == 0) 0 else @as(Tile, 1) << @intCast(1 + rng.uintLessThan(u8, 10));
            }
        }
        const state = GameState{ .board = board, .score = 5 };
        for ([_]Direction{ .up, .left, .down, .right }) |d| {
            var copy = state;
            try std.testing.expectEqual(copy.slide(d).changed, state.canSlide(d));
        }
        try std.testing.expectEqual(board, state.board);
    }
}

test "history pops the pushes newest first" {
    var history: History = .{};
    try std.testing.expect(history.pop() == null); // nothing to undo yet
    history.push(.{ .score = 1 });
    history.push(.{ .score = 2 });
    try std.testing.expectEqual(@as(u32, 2), history.pop().?.score);
    try std.testing.expectEqual(@as(u32, 1), history.pop().?.score);
    try std.testing.expect(history.pop() == null);
}

test "history forgets the oldest state once it holds depth" {
    var history: History = .{};
    for (0..History.depth + 5) |i| history.push(.{ .score = @intCast(i) });
    try std.testing.expectEqual(History.depth, history.count);
    // the five oldest are gone, so the last of the `depth` undos lands on score 5
    var last: u32 = 0;
    for (0..History.depth) |_| last = history.pop().?.score;
    try std.testing.expectEqual(@as(u32, 5), last);
    try std.testing.expectEqual(@as(usize, 0), history.count);
}

test "history clear drops every remembered state" {
    var history: History = .{};
    history.push(.{ .score = 7 });
    history.clear();
    try std.testing.expectEqual(@as(usize, 0), history.count);
    try std.testing.expect(history.pop() == null);
}
