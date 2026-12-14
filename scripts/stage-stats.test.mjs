// Run with `node scripts/stage-stats.test.mjs` (or `node --test scripts/stage-stats.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("./stage-stats.py", import.meta.url));

// Eight start boards, as the FNV-1a hash `nn_main.zig` appends to every trace line. Strings, because
// a 64-bit hash does not fit a JS number.
const BOARDS = [
  "14695981039346656037",
  "10723151780242499891",
  "3383624361195022005",
  "15973307447239525311",
  "8401053258411553613",
  "12161962204891937339",
  "2819483954838377661",
  "7713412389029132753",
];

// The control ends on these tiles and the candidate on the next row: six boards only the candidate
// reaches 8192 on and none the other way round, so b = 6, c = 0 over n = 8.
const CTRL_BEST = [8192, 4096, 4096, 4096, 4096, 4096, 4096, 4096];
const CAND_BEST = [8192, 8192, 8192, 8192, 8192, 8192, 8192, 4096];
const EXPECTED =
  "stage target=8192 n=8 cand=0.8750 ctrl=0.1250 diff=+0.7500 se=0.1531 p=0.0312 better=6 worse=0 verdict=pass";

// The two lines the script prints: the binary verdict (unchanged since #495) and the moves endpoint
// (#410) that comes after it.
function verdictLine(stdout) {
  return stdout.trim().split("\n")[0];
}

function movesLineOf(stdout) {
  return stdout.trim().split("\n")[1] ?? "";
}

// The third line is the score endpoint (#409): `total=` paired across boards, so a rung's tail score
// is compared with the banked score of its start board added back.
function scoreLineOf(stdout) {
  return stdout.trim().split("\n")[2] ?? "";
}

// `sb` is the max tile of the board the game started from, below the 8192 target of the fixtures
// below unless a test asks for a start that already holds it. `r<target>=` is the move the target first
// stood on the board, 600 moves for every doubling above it: a game that ends on a higher tile reached
// the target earlier, and a game that started at or above the target never reached it in play.
function lines(
  best,
  {
    index = best.map((_, i) => i),
    boards = BOARDS,
    sb = best.map(() => 4096),
    stop = best.map(() => 0),
    banked = best.map(() => 100000),
  } = {},
) {
  const moves = best.map((_, k) => 5000 + k);
  const reach = (tile, k) =>
    tile >= 2 && best[k] >= tile && sb[k] < tile
      ? ` r${tile}=${moves[k] - 600 * (Math.log2(best[k]) - Math.log2(tile))}`
      : ` r${tile}=0`;
  return best.map(
    (tile, k) =>
      `trace i=${index[k]} best=${tile} score=${tile * 100} moves=${moves[k]} h=${boards[k]} sb=${sb[k]}` +
      [2048, 4096, 8192, 16384].map((target) => reach(target, k)).join("") +
      ` stop=${stop[k]} banked=${banked[k]} total=${banked[k] + best[k] * 100}`,
  );
}

function trace(dir, name, rows) {
  const path = join(dir, name);
  writeFileSync(path, `${rows.join("\n")}\n`);
  return path;
}

function run(args) {
  const result = spawnSync("python3", [script, ...args], { encoding: "utf8" });
  return {
    status: result.status,
    stdout: result.stdout ?? "",
    stderr: result.stderr ?? "",
  };
}

function pair(dir, candRows, ctrlRows, extra = []) {
  const cand = trace(dir, "cand.trace", candRows);
  const ctrl = trace(dir, "ctrl.trace", ctrlRows);
  return run([...extra, "--target", "8192", cand, ctrl]);
}

test("two traces with the same RANGES pair board by board and give the numbers index pairing gives", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const byHash = pair(dir, lines(CAND_BEST), lines(CTRL_BEST));
  assert.equal(byHash.status, 0, byHash.stderr);
  assert.equal(verdictLine(byHash.stdout), EXPECTED);

  const byIndex = pair(dir, lines(CAND_BEST), lines(CTRL_BEST), [
    "--by",
    "index",
  ]);
  assert.equal(byIndex.status, 0, byIndex.stderr);
  assert.equal(verdictLine(byIndex.stdout), EXPECTED);
});

test("pairing does not depend on the order of the lines in a trace", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const reversed = lines(CAND_BEST).reverse();
  const byHash = pair(dir, reversed, lines(CTRL_BEST));
  assert.equal(byHash.status, 0, byHash.stderr);
  assert.equal(verdictLine(byHash.stdout), EXPECTED);
});

test("a trace recorded with a different RANGES layout is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // The same eight boards, but the game index of each board moved by half the run: pairing on `i`
  // would silently compare board k against board k + 4.
  const shifted = lines(CAND_BEST, { index: [4, 5, 6, 7, 0, 1, 2, 3] });
  const result = pair(dir, shifted, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.equal(result.stdout.trim(), "");
  assert.match(
    result.stderr,
    /h=\d+ is game i=4 in .*cand\.trace but i=0 in .*ctrl\.trace/,
  );
});

test("a board only one side played is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const extra = [
    ...lines(CAND_BEST),
    "trace i=8 best=8192 score=819200 moves=5008 h=12345678901234567890",
  ];
  const result = pair(dir, extra, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(
    result.stderr,
    /1 start board\(s\) are on one side only.*h=12345678901234567890 is in .*cand\.trace only/,
  );
});

test("a board played twice inside one trace is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const repeated = [
    ...lines(CAND_BEST),
    "trace i=8 best=8192 score=819200 moves=5008 h=14695981039346656037",
  ];
  const result = pair(dir, repeated, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(
    result.stderr,
    /cand\.trace: h=14695981039346656037 appears twice \(i=0 and i=8\)/,
  );
});

test("the same board at a different game index is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const swapped = lines(CAND_BEST, { index: [1, 0, 2, 3, 4, 5, 6, 7] });
  const result = pair(dir, swapped, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(
    result.stderr,
    /h=\d+ is game i=1 in .*cand\.trace but i=0 in .*ctrl\.trace/,
  );
});

test("a trace recorded before h= existed still pairs with --by index and is refused by default", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const legacy = (best) =>
    best.map(
      (tile, i) =>
        `trace i=${i} best=${tile} score=${tile * 100} moves=${5000 + i}`,
    );
  const cand = trace(dir, "cand.trace", legacy(CAND_BEST));
  const ctrl = trace(dir, "ctrl.trace", legacy(CTRL_BEST));

  const byIndex = run(["--by", "index", "--target", "8192", cand, ctrl]);
  assert.equal(byIndex.status, 0, byIndex.stderr);
  assert.equal(verdictLine(byIndex.stdout), EXPECTED);

  const byHash = run(["--target", "8192", cand, ctrl]);
  assert.notEqual(byHash.status, 0, "expected a non-zero exit");
  assert.match(byHash.stderr, /no h= start board hash.*--by index/);
});

// The rung-8192 stage targets 16384, and a rung board is any pool board whose max tile is at or above
// the rung, so the pool can hand out a start that already holds the target.
test("a start board that already holds the target is not a reach (#412)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const sb = [16384, 16384, 8192, 8192];
  const cand = trace(
    dir,
    "cand.trace",
    lines([16384, 16384, 16384, 8192], { sb }),
  );
  const ctrl = trace(
    dir,
    "ctrl.trace",
    lines([16384, 16384, 8192, 8192], { sb }),
  );

  const result = run(["--target", "16384", cand, ctrl]);
  assert.equal(result.status, 0, result.stderr);
  // The two automatic games count for neither arm, so only the third board is a reach: without `sb`
  // the candidate would be 3/4 and the control 2/4.
  assert.equal(
    verdictLine(result.stdout),
    "stage target=16384 n=4 cand=0.2500 ctrl=0.0000 diff=+0.2500 se=0.2165 p=1.0000 better=1 worse=0 verdict=pass",
  );
  assert.match(
    result.stderr,
    /2 game\(s\) in .*cand\.trace started at or above target 16384/,
  );
  assert.match(
    result.stderr,
    /2 game\(s\) in .*ctrl\.trace started at or above target 16384/,
  );
});

test("a trace without sb= still counts on best alone and says the start boards are unknown (#412)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const legacy = (best) =>
    best.map(
      (tile, i) =>
        `trace i=${i} best=${tile} score=${tile * 100} moves=${5000 + i}`,
    );
  const cand = trace(dir, "cand.trace", legacy(CAND_BEST));
  const ctrl = trace(dir, "ctrl.trace", legacy(CTRL_BEST));

  const byIndex = run(["--by", "index", "--target", "8192", cand, ctrl]);
  assert.equal(byIndex.status, 0, byIndex.stderr);
  assert.equal(verdictLine(byIndex.stdout), EXPECTED);
  assert.match(
    byIndex.stderr,
    /8 game\(s\) in .*cand\.trace have no sb= start board max tile/,
  );
  assert.match(
    byIndex.stderr,
    /8 game\(s\) in .*ctrl\.trace have no sb= start board max tile/,
  );
});

// Same eight boards, every arm reaching 8192, but the candidate gets there sooner: `reach` is the move
// the target first stood on the board, and the arms end at the same length so the whole-length reading
// would see no difference at all.
function reachRows(reach) {
  return reach.map(
    (r8192, k) =>
      `trace i=${k} best=8192 score=819200 moves=6000 h=${BOARDS[k]} sb=4096 ` +
      `r2048=${Math.round(r8192 / 4)} r4096=${Math.round(r8192 / 2)} r8192=${r8192} r16384=0`,
  );
}

test("the moves endpoint compares the games both arms reached on, in moves (#410)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const cand = reachRows([150, 180, 190, 220, 260, 300, 350, 400]);
  const ctrl = reachRows([180, 200, 260, 300, 340, 380, 420, 500]);
  const result = pair(dir, cand, ctrl, ["--horizons", "200,400,600"]);
  assert.equal(result.status, 0, result.stderr);
  // The binary verdict is what #410 was written against: every game reaches, so it says nothing.
  assert.match(
    verdictLine(result.stdout),
    /cand=1\.0000 ctrl=1\.0000 .* verdict=flat$/,
  );
  assert.equal(
    movesLineOf(result.stdout),
    "stage moves-to-target=8192 pairs=8 both=8 cand_median=240 ctrl_median=320 median_diff=-75 " +
      "faster=8 slower=0 ties=0 p=0.0078 censored=0/0 reach200=0.3750/0.2500 reach400=1.0000/0.7500 " +
      "reach600=1.0000/1.0000",
  );
});

test("a game that never reached the target is censored, not dropped (#410)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // The candidate never builds 8192, so it has no reach time to pair: counting it as a long game would
  // be a made-up number, dropping it would compare different sets of boards.
  const result = pair(
    dir,
    lines([4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]),
    lines(CAND_BEST),
    ["--horizons", "200,400,600"],
  );
  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    movesLineOf(result.stdout),
    "stage moves-to-target=8192 pairs=8 both=0 cand_median=- ctrl_median=- median_diff=- faster=0 " +
      "slower=0 ties=0 p=1.0000 censored=8/1 reach200=0.0000/0.0000 reach400=0.0000/0.0000 " +
      "reach600=0.0000/0.0000",
  );
});

test("a trace without the reach field falls back to the game's length and says so (#410)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const legacy = (moves) =>
    CAND_BEST.map(
      (tile, k) =>
        `trace i=${k} best=${tile} score=${tile * 100} moves=${moves[k]} h=${BOARDS[k]} sb=4096`,
    );
  const cand = trace(
    dir,
    "cand.trace",
    legacy(CAND_BEST.map((_, k) => 5000 + 2 * k)),
  );
  const ctrl = trace(
    dir,
    "ctrl.trace",
    legacy(CAND_BEST.map((_, k) => 5400 + 2 * k)),
  );
  const result = run([
    "--horizons",
    "200,400,600",
    "--target",
    "8192",
    cand,
    ctrl,
  ]);
  assert.equal(result.status, 0, result.stderr);
  assert.match(
    result.stderr,
    /7 game\(s\) in .*cand\.trace have no r8192= reach field/,
  );
  assert.equal(
    movesLineOf(result.stdout),
    "stage moves-to-target=8192 pairs=8 both=7 cand_median=5006 ctrl_median=5406 median_diff=-400 " +
      "faster=7 slower=0 ties=0 p=0.0156 censored=1/1 reach200=0.0000/0.0000 reach400=0.0000/0.0000 " +
      "reach600=0.0000/0.0000",
  );
});

test("the default horizons are the control's own quartiles, so the columns can separate (#410)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // A rung-2048 stage hands out 4096 around move 900, so a fixed 200/400/600 reads 0/0 for every net.
  // The control's quartiles (400 / 600 / 700 here) always split the distribution instead.
  const ctrl = reachRows([200, 300, 400, 500, 600, 700, 800, 900]);
  const cand = reachRows([100, 200, 300, 400, 500, 600, 700, 800]);
  const result = pair(dir, cand, ctrl);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    movesLineOf(result.stdout),
    "stage moves-to-target=8192 pairs=8 both=8 cand_median=450 ctrl_median=550 median_diff=-100 " +
      "faster=8 slower=0 ties=0 p=0.0078 censored=0/0 reach25=0.5000/0.3750 reach50=0.7500/0.6250 " +
      "reach75=0.8750/0.7500",
  );
});

test("a trace whose games end at the target says so, and the verdict does not move (#418)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // `scripts/stage-eval.sh` now sets GAME2048_STOP_AT_TILE, so a current trace has stop=1 on every
  // game that reached the target. The reach fields and the pairs are unchanged, nothing else is.
  const stopped = pair(
    dir,
    lines(CAND_BEST, { stop: CAND_BEST.map((tile) => (tile >= 8192 ? 1 : 0)) }),
    lines(CTRL_BEST, { stop: CTRL_BEST.map((tile) => (tile >= 8192 ? 1 : 0)) }),
  );
  assert.equal(stopped.status, 0, stopped.stderr);
  assert.equal(verdictLine(stopped.stdout), EXPECTED);
  assert.match(
    stopped.stderr,
    /candidate: 7 of 8 game\(s\) .* ended at the target \(stop=1\)/,
  );
  assert.match(
    stopped.stderr,
    /control: 1 of 8 game\(s\) .* ended at the target \(stop=1\)/,
  );
});

test("a trace with no stop= field is read as a complete game (#418)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const noField = (best) =>
    lines(best).map((line) => line.replace(/ stop=\d+$/, ""));
  const result = pair(dir, noField(CAND_BEST), noField(CTRL_BEST));
  assert.equal(result.status, 0, result.stderr);
  assert.equal(verdictLine(result.stdout), EXPECTED);
  assert.doesNotMatch(result.stderr, /stop=1/);
});

test("the score endpoint pairs the whole game, banked score included (#409)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // Same tiles both sides: only the score moves, so the reach verdict stays flat while the score line
  // separates. The banked score is what a rung game cannot count for itself.
  const ctrl = lines(CTRL_BEST, { banked: CTRL_BEST.map(() => 100000) });
  const cand = lines(CTRL_BEST, { banked: CTRL_BEST.map(() => 103000) });
  const result = pair(dir, cand, ctrl);
  assert.equal(result.status, 0);
  // Neither arm gains a board here (the tiles are identical), so the reach verdict cannot move.
  assert.match(verdictLine(result.stdout), /cand=0\.1250 ctrl=0\.1250 diff=\+0\.0000/);
  const score = scoreLineOf(result.stdout);
  assert.match(score, /score-to-target=8192 pairs=8 cand_mean=563800\.0 ctrl_mean=560800\.0/);
  assert.match(score, /mean_diff=\+3000\.0 diff_pct=\+0\.53% median_diff=\+3000\.0 better=8 worse=0 ties=0 p=0\.0078/);
});

test("a trace without total= falls back to the tail score, and says nothing it cannot know (#409)", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const strip = (rows) => rows.map((row) => row.replace(/ banked=\d+ total=\d+/, ""));
  const ctrl = strip(lines(CTRL_BEST));
  const cand = strip(lines(CTRL_BEST, { index: CTRL_BEST.map((_, i) => i) }));
  const result = pair(dir, cand, ctrl);
  assert.equal(result.status, 0);
  // No banked score in either trace: the tail is compared with the tail, which a rung cannot read as
  // a whole game's score, so the line still prints and the difference is 0 rather than a guess.
  assert.match(scoreLineOf(result.stdout), /pairs=8 .*mean_diff=\+0\.0 diff_pct=\+0\.00%/);
});

// (#420) The early-fail boundary a look has to beat. Two looks make the first one very hard to fail on
// (.0056) and put the stage's whole 5% on the last; four looks push the first down to 9e-5. The shape is
// what stops a group-sequential stop from spending the error a fixed-sample verdict was priced with.
test("the O'Brien-Fleming boundary spends the error late", () => {
  const twoFirst = Number(run(["--obf", "2", "1", "5"]).stdout.trim());
  const twoLast = Number(run(["--obf", "2", "2", "5"]).stdout.trim());
  const fourFirst = Number(run(["--obf", "4", "1", "5"]).stdout.trim());
  const fourLast = Number(run(["--obf", "4", "4", "5"]).stdout.trim());
  assert.ok(Math.abs(twoFirst - 0.005575) < 1e-5, `two-look first boundary ${twoFirst}`);
  assert.ok(Math.abs(twoLast - 0.05) < 1e-6, `two-look last boundary ${twoLast}`);
  assert.ok(fourFirst < twoFirst / 10, `four-look first boundary ${fourFirst} should be far below ${twoFirst}`);
  assert.ok(Math.abs(fourLast - 0.05) < 1e-6, `four-look last boundary ${fourLast}`);
});

test("the boundary scales with the stage's own error", () => {
  const five = Number(run(["--obf", "3", "1", "5"]).stdout.trim());
  const one = Number(run(["--obf", "3", "1", "1"]).stdout.trim());
  assert.ok(one < five / 10, `a 1% stage must be far stricter at look 1: ${one} vs ${five}`);
});

test("a look outside the stage is refused", () => {
  const out = run(["--obf", "2", "3", "5"]);
  assert.notEqual(out.status, 0);
  assert.match(out.stderr, /must be within 1\.\.2/);
});

test("the trace mode still demands a target", () => {
  const out = run([]);
  assert.notEqual(out.status, 0);
  assert.match(out.stderr, /--target is required/);
});
