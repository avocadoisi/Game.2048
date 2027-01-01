const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const core_mod = b.addModule("core", .{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
    });

    const game_limit_mod = b.addModule("game_limit", .{
        .root_source_file = b.path("ai/solver/game_limit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = core_mod }},
    });

    // Width of the value MLP: the hidden layers are compile-time sized, so a capacity sweep is a
    // build option instead of three edited copies (`zig build nn -Dh1=32 -Dh2=16`).
    const h1_width = b.option(u32, "h1", "hidden layer 1 width (default 128, #233)") orelse 128;
    const h2_width = b.option(u32, "h2", "hidden layer 2 width (default 32, #233)") orelse 32;
    // Hand-engineered global features on top of the one-hot board: 0 (default) keeps today's
    // 256-input net and file format, 1..6 adds that many of `nn.featureNames` to the input layer.
    const feat_count = b.option(u32, "feat", "global board features 0..6 (default 0)") orelse 0;
    const nn_simd = b.option(bool, "nn-simd", "experiment with SIMD first-layer accumulation (#317)") orelse false;
    // Shared row/column pattern table on the value output (a new board evaluation): 8 four-cell lines
    // (4 rows + 4 columns) look up one 16^4 table, canonicalised under reversal. Off by default so the
    // shipped net, file format and wasm build are unchanged; its own weight file carries the table.
    const nn_line_head = b.option(bool, "line-head", "add the shared row/column pattern table head to the value net (default false)") orelse false;
    // Level-relative input block: a second one-hot per cell over `max level - level` (empty = last
    // row), so the layout of the top tiles is encoded independently of the absolute tile level.
    const nn_rel_input = b.option(bool, "rel-input", "add the level-relative/top-tile layout input block to the value net (default false)") orelse false;
    // Corner-2x2 block pattern head: one shared table over the four corner 2x2 blocks (corner cell
    // anchored, canonical under the diagonal swap), added to the value output. The learned form of
    // the "high tiles clustered in a corner block" evaluation.
    const nn_corner_head = b.option(bool, "corner-head", "add the shared corner 2x2 pattern table head to the value net (default true)") orelse true;
    // 2x2 block head: one shared 16^4 table over all nine 2x2 blocks, each canonical under the full
    // D4 symmetry of the square. Generalises the corner-2x2 head to every block position.
    const nn_block_head = b.option(bool, "block-head", "add the shared all-nine 2x2 block pattern table head to the value net (default false)") orelse false;
    // Leaky-ReLU slope for the value MLP. 0 (default) is the plain ReLU the shipped net was trained
    // with, so the default build and the weight files are unchanged; a positive slope keeps the
    // 32-wide second layer from dying, which is one candidate explanation for its capacity ceiling.
    const nn_leaky = b.option(f64, "leaky", "leaky-ReLU slope for the value net (default 0 = ReLU)") orelse 0;
    // Evaluate the net from f32 weights instead of f64 (#348). The search is unchanged: only the
    // leaf arithmetic and the bytes it reads differ. On by default because the f32 leaf is 1.4x
    // faster per move at the same score, and the browser module already shipped f32; `-Dnn-f32=false`
    // restores the f64 reference (and the exact numbers in docs/solver-history.md).
    const nn_f32 = b.option(bool, "nn-f32", "evaluate the net from f32 weights (#348)") orelse true;
    // Install the pair LUT in the leaf (#422): the first layer's 8 pair rows come from a 1 MiB table
    // indexed by the two cells' levels, built once from the net. 1.14x per move on native at the same
    // moves; the cost is 1 MiB of static memory, which the browser module pays at instantiate.
    const nn_pair_lut = b.option(bool, "nn-pair-lut", "install the pair LUT in the leaf (#422, 1 MiB, 1.14x per move)") orelse true;
    // Quantized int16 leaf (`ai/solver/qleaf.zig`): replaces the f32 leaf's first two layers with an
    // i16 pair LUT and an i16*i16->i32 dot. About 1.25x faster leaf at a mean |dV| of 0.005 and ~2%
    // different search moves; default off until the paired full-game check is in.
    const nn_qleaf = b.option(bool, "nn-qleaf", "use the quantized int16 leaf for the f32 search leaf (default true)") orelse true;
    // Reward shaping (#148): potential-based shaping on the empty-cell count, gamma = 1. 0 (default)
    // is the shipped reward, so the default build and every measured number stay unchanged.
    const nn_shaping = b.option(f64, "shaping", "reward shaping weight on the empty-cell potential (default 0)") orelse 0;
    const nn_step_bonus = b.option(f64, "step", "flat bonus per move, in reward_scale units (default 0)") orelse 0;
    // The full-game / training regression tests are the slow part of `zig build test`. The
    // pre-push gate passes -Dslow-tests=false to skip them; CI keeps the default (true) and runs
    // everything. A skipped test returns error.SkipZigTest, so the fast tier still compiles the
    // same binary and runs every cheap unit test.
    const slow_tests = b.option(bool, "slow-tests", "run the slow full-game/training regression tests (default true; pre-push passes false)") orelse true;

    const width_opts = b.addOptions();
    width_opts.addOption(u32, "h1", h1_width);
    width_opts.addOption(u32, "h2", h2_width);
    width_opts.addOption(u32, "feat", feat_count);
    width_opts.addOption(bool, "simd", nn_simd);
    width_opts.addOption(bool, "line_head", nn_line_head);
    width_opts.addOption(bool, "rel_input", nn_rel_input);
    width_opts.addOption(bool, "corner_head", nn_corner_head);
    width_opts.addOption(bool, "block_head", nn_block_head);
    width_opts.addOption(f64, "leaky", nn_leaky);
    width_opts.addOption(bool, "f32_weights", nn_f32);
    width_opts.addOption(bool, "pair_lut", nn_pair_lut);
    width_opts.addOption(bool, "qleaf", nn_qleaf);
    width_opts.addOption(f64, "shaping", nn_shaping);
    width_opts.addOption(f64, "step", nn_step_bonus);
    width_opts.addOption(bool, "slow_tests", slow_tests);

    // The browser module always ships the f32 leaf with f32x4 lanes (#348): on V8 that is 1.4x fewer
    // ms/move than f64 with the same moves and 1.2 KB fewer bytes, and f64 SIMD gains nothing. Native
    // builds keep the flags, so `-Dnn-f32 -Dnn-simd` still reproduce the measurement.
    const wasm_width_opts = b.addOptions();
    wasm_width_opts.addOption(u32, "h1", h1_width);
    wasm_width_opts.addOption(u32, "h2", h2_width);
    wasm_width_opts.addOption(u32, "feat", feat_count);
    wasm_width_opts.addOption(bool, "simd", true);
    wasm_width_opts.addOption(bool, "line_head", false);
    wasm_width_opts.addOption(bool, "rel_input", false);
    wasm_width_opts.addOption(bool, "corner_head", nn_corner_head);
    wasm_width_opts.addOption(bool, "block_head", false);
    wasm_width_opts.addOption(f64, "leaky", nn_leaky);
    wasm_width_opts.addOption(bool, "f32_weights", true);
    wasm_width_opts.addOption(bool, "pair_lut", nn_pair_lut);
    wasm_width_opts.addOption(bool, "qleaf", nn_qleaf);
    wasm_width_opts.addOption(f64, "shaping", nn_shaping);
    wasm_width_opts.addOption(f64, "step", nn_step_bonus);
    wasm_width_opts.addOption(bool, "slow_tests", slow_tests);

    // One module per options step, shared by `nn` and `qleaf` (both read nn_width).
    const nn_width_mod = width_opts.createModule();
    const wasm_nn_width_mod = wasm_width_opts.createModule();

    const parallel_mod = b.addModule("parallel", .{
        .root_source_file = b.path("ai/solver/parallel.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Shared eval aggregation. A named module, not a relative import: `nn` is a module and
    // the CLIs are separate roots, and Zig refuses to put one file in both modules.
    const stats_mod = b.addModule("stats", .{
        .root_source_file = b.path("ai/solver/stats.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Cursor over little-endian bytes, shared by the file formats.
    const blob_mod = b.addModule("blob", .{
        .root_source_file = b.path("ai/solver/blob.zig"),
        .target = target,
        .optimize = optimize,
    });

    const nn_mod = b.addModule("nn", .{
        .root_source_file = b.path("ai/solver/nn.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
            .{ .name = "game_limit", .module = game_limit_mod },
            .{ .name = "parallel", .module = parallel_mod },
            .{ .name = "stats", .module = stats_mod },
            .{ .name = "blob", .module = blob_mod },
            .{ .name = "nn_width", .module = nn_width_mod },
        },
    });

    // Quantized leaf (i16 pair LUT + i16/i32 dot) for the f32 search leaf; own module so `nn`'s
    // compile time is unchanged. `-Dnn-qleaf` switches the solver / wasm / nn eval onto it.
    const qleaf_mod = b.addModule("qleaf", .{
        .root_source_file = b.path("ai/solver/qleaf.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
            .{ .name = "nn", .module = nn_mod },
            .{ .name = "nn_width", .module = nn_width_mod },
        },
    });

    // The learned-representation net (#131): its own module so the shipped MLP, the f32/quantized
    // leaves and the wasm build keep compiling unchanged.
    const conv_mod = b.addModule("conv", .{
        .root_source_file = b.path("ai/solver/conv.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
        },
    });

    const ntuple_mod = b.addModule("ntuple", .{
        .root_source_file = b.path("ai/solver/ntuple.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
            .{ .name = "blob", .module = blob_mod },
            .{ .name = "game_limit", .module = game_limit_mod },
        },
    });

    const ntuple_quant_exe = b.addExecutable(.{
        .name = "ntuple-quant",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/ntuple_quant.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "ntuple", .module = ntuple_mod },
            },
        }),
    });
    b.installArtifact(ntuple_quant_exe);
    const run_ntuple_quant = b.addRunArtifact(ntuple_quant_exe);
    run_ntuple_quant.addPassthruArgs();
    const ntuple_quant_step = b.step("ntuple-quant", "Quantize an n-tuple table to int16 (#129)");
    ntuple_quant_step.dependOn(&run_ntuple_quant.step);

    const solver_mod = b.addModule("solver", .{
        .root_source_file = b.path("ai/solver/solver.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
            .{ .name = "game_limit", .module = game_limit_mod },
            .{ .name = "nn", .module = nn_mod },
            .{ .name = "ntuple", .module = ntuple_mod },
            .{ .name = "qleaf", .module = qleaf_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "game-2048",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
            },
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    // Run steps depend on their own executable only. Depending on `b.getInstallStep` made
    // `zig build nn -- 2000 ...` recompile every other artifact first (game-2048, solve, ranking,
    // ...) because the install step pulls all of them; a one-minute training run paid a full
    // ReleaseFast rebuild of the whole set. `zig build` (the default step) still installs everything.
    // forwards `zig build run -- <args>` to the app (replaces removed `b.args`)
    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run the CLI app");
    run_step.dependOn(&run_cmd.step);

    const test_filters: []const []const u8 = if (b.option([]const u8, "test-filter", "only run tests whose name contains this substring")) |f| &.{f} else &.{};
    const core_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = core_mod,
    });
    const run_core_tests = b.addRunArtifact(core_tests);

    const exe_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const solver_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = solver_mod,
    });
    const bench_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const run_bench_tests = b.addRunArtifact(bench_tests);
    const run_solver_tests = b.addRunArtifact(solver_tests);

    const solve_exe = b.addExecutable(.{
        .name = "solve",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const solve_cmd = b.addRunArtifact(solve_exe);
    solve_cmd.addPassthruArgs();

    const solve_step = b.step("solve", "Run the solver and report game statistics");
    solve_step.dependOn(&solve_cmd.step);

    // Tests live in bitboard.zig, so it is a module (and its own test root) rather than a file
    // imported by bb_main: `zig test` only runs the tests of the root file.
    const bitboard_mod = b.addModule("bitboard", .{
        .root_source_file = b.path("ai/solver/bitboard.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
            .{ .name = "solver", .module = solver_mod },
        },
    });

    const bb_exe = b.addExecutable(.{
        .name = "bb",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/bb_main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "bitboard", .module = bitboard_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const bb_cmd = b.addRunArtifact(bb_exe);
    bb_cmd.addPassthruArgs();

    const bb_step = b.step("bb", "Run the packed bitboard expectimax (#349)");
    bb_step.dependOn(&bb_cmd.step);

    // Exact / bounded endgame oracle on packed boards (probe for the endgame V error).
    const oracle_mod = b.addModule("oracle", .{
        .root_source_file = b.path("ai/solver/oracle.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = core_mod },
        },
    });

    const oracle_exe = b.addExecutable(.{
        .name = "oracle",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/oracle_main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "oracle", .module = oracle_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const oracle_cmd = b.addRunArtifact(oracle_exe);
    oracle_cmd.addPassthruArgs();

    const oracle_step = b.step("oracle", "Probe an exact/bounded endgame expectimax against the shipped policies");
    oracle_step.dependOn(&oracle_cmd.step);

    const oracle_tests = b.addTest(.{ .filters = test_filters, .root_module = oracle_mod });
    const run_oracle_tests = b.addRunArtifact(oracle_tests);

    const ranking_exe = b.addExecutable(.{
        .name = "ranking",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/ranking.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const ranking_cmd = b.addRunArtifact(ranking_exe);
    ranking_cmd.addPassthruArgs();

    const ranking_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = ranking_exe.root_module,
    });
    const run_ranking_tests = b.addRunArtifact(ranking_tests);

    const ranking_step = b.step("ranking", "Compare policies and print JSON ranking");
    ranking_step.dependOn(&ranking_cmd.step);

    const parallel_tests = b.addTest(.{ .filters = test_filters, .root_module = parallel_mod });
    const run_parallel_tests = b.addRunArtifact(parallel_tests);

    const evalab_exe = b.addExecutable(.{
        .name = "evalab",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/evalab.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const evalab_cmd = b.addRunArtifact(evalab_exe);
    evalab_cmd.addPassthruArgs();

    const evalab_tests = b.addTest(.{ .filters = test_filters, .root_module = evalab_exe.root_module });
    const run_evalab_tests = b.addRunArtifact(evalab_tests);

    const evalab_step = b.step("evalab", "Compare evaluation variants (path shape, anchor, extra terms) on the same seeds");
    evalab_step.dependOn(&evalab_cmd.step);

    const probe_exe = b.addExecutable(.{
        .name = "probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/probe.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "ntuple", .module = ntuple_mod },
            },
        }),
    });
    const probe_cmd = b.addRunArtifact(probe_exe);
    probe_cmd.addPassthruArgs();

    const probe_tests = b.addTest(.{ .filters = test_filters, .root_module = probe_exe.root_module });
    const run_probe_tests = b.addRunArtifact(probe_tests);

    const probe_step = b.step("probe", "Score one tile multiset on probe board shapes with snake / nn / n-tuple evaluations");
    probe_step.dependOn(&probe_cmd.step);

    const corner_exit_exe = b.addExecutable(.{
        .name = "corner-exit",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/corner_exit.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    const corner_exit_cmd = b.addRunArtifact(corner_exit_exe);
    corner_exit_cmd.addPassthruArgs();

    const corner_exit_tests = b.addTest(.{ .filters = test_filters, .root_module = corner_exit_exe.root_module });
    const run_corner_exit_tests = b.addRunArtifact(corner_exit_tests);

    const corner_exit_step = b.step("corner-exit", "Census corner exits at 8192+ and pair alternative policy branches from the same seeds");
    corner_exit_step.dependOn(&corner_exit_cmd.step);

    const nn_tests = b.addTest(.{ .filters = test_filters, .root_module = nn_mod });
    const run_nn_tests = b.addRunArtifact(nn_tests);

    // The slow full-game / training regression tests are a separate root: `zig build test` then
    // compiles and runs only the cheap ones, and `test-slow` runs these.
    const nn_slow_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/nn_slow_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "parallel", .module = parallel_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    const run_nn_slow_tests = b.addRunArtifact(nn_slow_tests);
    b.step("test-slow", "Run the slow full-game / training regression tests only").dependOn(&run_nn_slow_tests.step);

    const stats_tests = b.addTest(.{ .filters = test_filters, .root_module = stats_mod });
    const run_stats_tests = b.addRunArtifact(stats_tests);

    const blob_tests = b.addTest(.{ .filters = test_filters, .root_module = blob_mod });
    const run_blob_tests = b.addRunArtifact(blob_tests);

    const nn_exe = b.addExecutable(.{
        .name = "nn",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/nn_main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "qleaf", .module = qleaf_mod },
                .{ .name = "game_limit", .module = game_limit_mod },
                .{ .name = "parallel", .module = parallel_mod },
                .{ .name = "stats", .module = stats_mod },
            },
        }),
    });
    const nn_cmd = b.addRunArtifact(nn_exe);
    nn_cmd.addPassthruArgs();

    const nn_diag_exe = b.addExecutable(.{
        .name = "nn-diag",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/nn_diag.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    const nn_diag_cmd = b.addRunArtifact(nn_diag_exe);
    nn_diag_cmd.addPassthruArgs();
    const nn_diag_step = b.step("nn-diag", "Diagnose whether deeper search values predict realised scores (#356)");
    nn_diag_step.dependOn(&nn_diag_cmd.step);

    const nn_main_tests = b.addTest(.{ .filters = test_filters, .root_module = nn_exe.root_module });
    const run_nn_main_tests = b.addRunArtifact(nn_main_tests);

    const nn_step = b.step("nn", "Train the value MLP (TD(0) self-play) and evaluate it against expectimax depth 2");
    nn_step.dependOn(&nn_cmd.step);

    const nn_install = b.addInstallArtifact(nn_exe, .{});
    b.step("nn-bin", "Install zig-out/bin/nn without running it").dependOn(&nn_install.step);

    const conv_exe = b.addExecutable(.{
        .name = "conv",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/conv_main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "conv", .module = conv_mod },
            },
        }),
    });
    const conv_cmd = b.addRunArtifact(conv_exe);
    conv_cmd.addPassthruArgs();

    const conv_tests = b.addTest(.{ .filters = test_filters, .root_module = conv_mod });
    const run_conv_tests = b.addRunArtifact(conv_tests);

    const conv_step = b.step("conv", "Train the learned-representation (conv) value net by TD(0) self-play");
    conv_step.dependOn(&conv_cmd.step);

    const endgame_exe = b.addExecutable(.{
        .name = "endgame",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/endgame.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const endgame_cmd = b.addRunArtifact(endgame_exe);
    endgame_cmd.addPassthruArgs();

    const endgame_step = b.step("endgame", "Survey endgame start boards: shape features and tail score per board");
    endgame_step.dependOn(&endgame_cmd.step);

    const diag_exe = b.addExecutable(.{
        .name = "diag-play",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/diag_play.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "ntuple", .module = ntuple_mod },
            },
        }),
    });
    const diag_cmd = b.addRunArtifact(diag_exe);
    diag_cmd.addPassthruArgs();

    const diag_step = b.step("diag-play", "Play games with the shipped policy and print one CSV row per move (#152)");
    diag_step.dependOn(&diag_cmd.step);

    const forward_bench = b.addExecutable(.{
        .name = "bench-forward",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/bench_forward.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    b.step("bench-forward", "Measure shipped NN forward inference").dependOn(&b.addRunArtifact(forward_bench).step);

    // int8 / int16 hidden→output dot kernels against the f32 one (#425).
    const int8_bench = b.addExecutable(.{
        .name = "bench-int8",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/bench_int8.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "qleaf", .module = qleaf_mod },
            },
        }),
    });
    b.step("bench-int8", "Measure int8/int16 NN dot kernels").dependOn(&b.addRunArtifact(int8_bench).step);

    // The bench's own tests (quantisation round-trip, accumulator headroom); not part of `test`/gate.
    const int8_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/bench_int8.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
                .{ .name = "qleaf", .module = qleaf_mod },
            },
        }),
    });
    b.step("test-int8", "Test the int8/int16 dot kernels").dependOn(&b.addRunArtifact(int8_tests).step);

    // The int16 file is a shipping artefact: write it where you like, do not commit it.
    const nn_quant_exe = b.addExecutable(.{
        .name = "nn-quant",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/nn_quant.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    const nn_quant_cmd = b.addRunArtifact(nn_quant_exe);
    nn_quant_cmd.addPassthruArgs();
    const nn_quant_step = b.step("nn-quant", "Quantize the value net to int16 and measure the error (#170)");
    nn_quant_step.dependOn(&nn_quant_cmd.step);

    // The f32 file is the #348 experiment: same weights, half the bytes, `Value.f32` instead of `Value.single`.
    const nn_f32_exe = b.addExecutable(.{
        .name = "nn-f32",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/nn_f32.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "nn", .module = nn_mod },
            },
        }),
    });
    const nn_f32_cmd = b.addRunArtifact(nn_f32_exe);
    nn_f32_cmd.addPassthruArgs();
    const nn_f32_step = b.step("nn-f32", "Write the f32 value net and measure its speed and accuracy (#348)");
    nn_f32_step.dependOn(&nn_f32_cmd.step);

    const ntuple_tests = b.addTest(.{ .filters = test_filters, .root_module = ntuple_mod });
    const run_ntuple_tests = b.addRunArtifact(ntuple_tests);

    const ntuple_exe = b.addExecutable(.{
        .name = "ntuple",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/ntuple_main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "ntuple", .module = ntuple_mod },
                .{ .name = "game_limit", .module = game_limit_mod },
                .{ .name = "parallel", .module = parallel_mod },
                .{ .name = "stats", .module = stats_mod },
            },
        }),
    });
    const ntuple_cmd = b.addRunArtifact(ntuple_exe);
    ntuple_cmd.addPassthruArgs();

    const ntuple_main_tests = b.addTest(.{ .filters = test_filters, .root_module = ntuple_exe.root_module });
    const run_ntuple_main_tests = b.addRunArtifact(ntuple_main_tests);

    const ntuple_step = b.step("ntuple", "Train the n-tuple TD value function and evaluate it against expectimax depth 2");
    ntuple_step.dependOn(&ntuple_cmd.step);

    const ga_exe = b.addExecutable(.{
        .name = "ga-rl",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/ga_rl.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core_mod },
                .{ .name = "solver", .module = solver_mod },
            },
        }),
    });
    const ga_cmd = b.addRunArtifact(ga_exe);
    ga_cmd.addPassthruArgs();

    const ga_step = b.step("ga-rl", "Evolve evaluation weights with a GA and compare on holdout seeds");
    ga_step.dependOn(&ga_cmd.step);

    const ga_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = ga_exe.root_module,
    });
    const run_ga_tests = b.addRunArtifact(ga_tests);

    const tune_exe = b.addExecutable(.{
        .name = "tune",
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/tune.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "solver", .module = solver_mod },
                .{ .name = "parallel", .module = parallel_mod },
            },
        }),
    });
    const tune_cmd = b.addRunArtifact(tune_exe);
    tune_cmd.addPassthruArgs();

    const tune_tests = b.addTest(.{ .filters = test_filters, .root_module = tune_exe.root_module });
    const run_tune_tests = b.addRunArtifact(tune_tests);

    const tune_step = b.step("tune", "Optimise the evaluation weights with CMA-ES");
    tune_step.dependOn(&tune_cmd.step);

    const cmaes_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("ai/solver/cmaes.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_cmaes_tests = b.addRunArtifact(cmaes_tests);

    // WASM build for static hosting: `zig build wasm -Doptimize=ReleaseFast`
    // `simd128` is the browser's baseline vector extension (every evergreen browser since
    // 2021) and the net's `@Vector` dots lower to real v128 ops instead of scalar lane
    // shuffling. `bulk_memory` gives memcpy/memset their instructions, which the compiled
    // value cache leans on. Zig's generic wasm32 CPU enables neither, so ask for them.
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{ .simd128, .bulk_memory }),
    });
    const wasm_core_mod = b.addModule("core-wasm", .{
        .root_source_file = b.path("src/core.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_game_limit_mod = b.addModule("game_limit-wasm", .{
        .root_source_file = b.path("ai/solver/game_limit.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = wasm_core_mod }},
    });
    const wasm_parallel_mod = b.addModule("parallel-wasm", .{
        .root_source_file = b.path("ai/solver/parallel.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_blob_mod = b.addModule("blob-wasm", .{
        .root_source_file = b.path("ai/solver/blob.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_nn_mod = b.addModule("nn-wasm", .{
        .root_source_file = b.path("ai/solver/nn.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = wasm_core_mod },
            .{ .name = "game_limit", .module = wasm_game_limit_mod },
            .{ .name = "parallel", .module = wasm_parallel_mod },
            .{ .name = "blob", .module = wasm_blob_mod },
            .{ .name = "nn_width", .module = wasm_nn_width_mod },
        },
    });
    const wasm_ntuple_mod = b.addModule("ntuple-wasm", .{
        .root_source_file = b.path("ai/solver/ntuple.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = wasm_core_mod },
            .{ .name = "blob", .module = wasm_blob_mod },
            .{ .name = "game_limit", .module = wasm_game_limit_mod },
        },
    });
    const qleaf_wasm_mod = b.addModule("qleaf-wasm", .{
        .root_source_file = b.path("ai/solver/qleaf.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = wasm_core_mod },
            .{ .name = "nn", .module = wasm_nn_mod },
            .{ .name = "nn_width", .module = wasm_nn_width_mod },
        },
    });
    const wasm_solver_mod = b.addModule("solver-wasm", .{
        .root_source_file = b.path("ai/solver/solver.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "core", .module = wasm_core_mod },
            .{ .name = "game_limit", .module = wasm_game_limit_mod },
            .{ .name = "nn", .module = wasm_nn_mod },
            .{ .name = "ntuple", .module = wasm_ntuple_mod },
            .{ .name = "qleaf", .module = qleaf_wasm_mod },
        },
    });
    // Which policies the browser module ships is deploy config, not code: the list lives in
    // `wasm.policies` next to this file and `src/wasm.zig` parses it at compile time.
    // `@embedFile` makes editing that file rebuild the module, and the parse (with its
    // "unknown policy" / "needs the n-tuple table" errors) stays in one place.
    const wasm_options = b.addOptions();
    wasm_options.addOption([]const u8, "policies", @embedFile("wasm.policies"));

    const wasm_exe = b.addExecutable(.{
        .name = "game2048",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .strip = true,
            .imports = &.{
                .{ .name = "core", .module = wasm_core_mod },
                .{ .name = "solver", .module = wasm_solver_mod },
                .{ .name = "options", .module = wasm_options.createModule() },
            },
        }),
    });
    // No `_start`: JS instantiates and calls the exports directly; memory is exported.
    wasm_exe.entry = .disabled;
    wasm_exe.import_memory = false;
    wasm_exe.rdynamic = true;
    wasm_exe.export_memory = true;

    const install_wasm = b.addInstallFileWithDir(wasm_exe.getEmittedBin(), .{ .custom = "web" }, "game2048.wasm");
    const install_static_html = b.addInstallFileWithDir(b.path("src/web/index.static.html"), .{ .custom = "web" }, "index.html");
    // The measured scores of every ranked policy: the static page draws the same numbers the server
    // page does, instead of a second copy of them per policy in the module (`python3 -m http.server`
    // serves it, `scripts/deploy-pages.sh` publishes it).
    const install_ranking = b.addInstallFileWithDir(b.path("src/web/ranking.json"), .{ .custom = "web" }, "ranking.json");

    const wasm_step = b.step("wasm", "Build the WebAssembly module and static site into zig-out/web");
    wasm_step.dependOn(&install_wasm.step);
    wasm_step.dependOn(&install_static_html.step);
    wasm_step.dependOn(&install_ranking.step);
    wasm_step.dependOn(&b.addInstallFileWithDir(b.path("src/web/search-workers.mjs"), .{ .custom = "web" }, "search-workers.mjs").step);
    wasm_step.dependOn(&b.addInstallFileWithDir(b.path("src/web/solver-worker.mjs"), .{ .custom = "web" }, "solver-worker.mjs").step);
    wasm_step.dependOn(&b.addInstallFileWithDir(b.path("src/web/board-view.mjs"), .{ .custom = "web" }, "board-view.mjs").step);

    // Per-target test steps: `zig build test` compiles all 19 targets in Debug (5-10 min), which is
    // too slow to verify one module and makes an agent look hung. These build one target only.
    const bb_tests = b.addTest(.{ .filters = test_filters, .root_module = bitboard_mod });
    const run_bb_tests = b.addRunArtifact(bb_tests);

    const test_step = b.step("test", "Run every fast unit test");
    const targets = [_]struct { name: []const u8, run: *std.Build.Step.Run }{
        .{ .name = "core", .run = run_core_tests },
        .{ .name = "exe", .run = run_exe_tests },
        .{ .name = "solver", .run = run_solver_tests },
        .{ .name = "bench", .run = run_bench_tests },
        .{ .name = "nn", .run = run_nn_tests },
        .{ .name = "conv", .run = run_conv_tests },
        .{ .name = "stats", .run = run_stats_tests },
        .{ .name = "blob", .run = run_blob_tests },
        .{ .name = "nn-main", .run = run_nn_main_tests },
        .{ .name = "ntuple", .run = run_ntuple_tests },
        .{ .name = "ntuple-main", .run = run_ntuple_main_tests },
        .{ .name = "parallel", .run = run_parallel_tests },
        .{ .name = "ga", .run = run_ga_tests },
        .{ .name = "tune", .run = run_tune_tests },
        .{ .name = "cmaes", .run = run_cmaes_tests },
        .{ .name = "ranking", .run = run_ranking_tests },
        .{ .name = "evalab", .run = run_evalab_tests },
        .{ .name = "probe", .run = run_probe_tests },
        .{ .name = "corner-exit", .run = run_corner_exit_tests },
        .{ .name = "bb", .run = run_bb_tests },
        .{ .name = "oracle", .run = run_oracle_tests },
    };
    for (targets) |t| {
        b.step(b.fmt("test-{s}", .{t.name}), b.fmt("Run the {s} unit tests only", .{t.name})).dependOn(&t.run.step);
        test_step.dependOn(&t.run.step);
    }
}
