// Run with `node scripts/stage-stats.test.mjs` (or `node --test scripts/stage-stats.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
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

function lines(best, { index = best.map((_, i) => i), boards = BOARDS } = {}) {
  return best.map(
    (tile, k) => `trace i=${index[k]} best=${tile} score=${tile * 100} moves=${5000 + k} h=${boards[k]}`,
  );
}

function trace(dir, name, rows) {
  const path = join(dir, name);
  writeFileSync(path, `${rows.join("\n")}\n`);
  return path;
}

function run(args) {
  try {
    return { status: 0, stdout: execFileSync("python3", [script, ...args], { stdio: "pipe" }).toString() };
  } catch (thrown) {
    return {
      status: thrown.status,
      stdout: thrown.stdout?.toString() ?? "",
      stderr: thrown.stderr?.toString() ?? "",
    };
  }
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
  assert.equal(byHash.stdout.trim(), EXPECTED);

  const byIndex = pair(dir, lines(CAND_BEST), lines(CTRL_BEST), ["--by", "index"]);
  assert.equal(byIndex.status, 0, byIndex.stderr);
  assert.equal(byIndex.stdout.trim(), EXPECTED);
});

test("pairing does not depend on the order of the lines in a trace", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const reversed = lines(CAND_BEST).reverse();
  const byHash = pair(dir, reversed, lines(CTRL_BEST));
  assert.equal(byHash.status, 0, byHash.stderr);
  assert.equal(byHash.stdout.trim(), EXPECTED);
});

test("a trace recorded with a different RANGES layout is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  // The same eight boards, but the game index of each board moved by half the run: pairing on `i`
  // would silently compare board k against board k + 4.
  const shifted = lines(CAND_BEST, { index: [4, 5, 6, 7, 0, 1, 2, 3] });
  const result = pair(dir, shifted, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.equal(result.stdout.trim(), "");
  assert.match(result.stderr, /h=\d+ is game i=4 in .*cand\.trace but i=0 in .*ctrl\.trace/);
});

test("a board only one side played is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const extra = [...lines(CAND_BEST), "trace i=8 best=8192 score=819200 moves=5008 h=12345678901234567890"];
  const result = pair(dir, extra, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(result.stderr, /1 start board\(s\) are on one side only.*h=12345678901234567890 is in .*cand\.trace only/);
});

test("a board played twice inside one trace is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const repeated = [...lines(CAND_BEST), "trace i=8 best=8192 score=819200 moves=5008 h=14695981039346656037"];
  const result = pair(dir, repeated, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(result.stderr, /cand\.trace: h=14695981039346656037 appears twice \(i=0 and i=8\)/);
});

test("the same board at a different game index is refused", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const swapped = lines(CAND_BEST, { index: [1, 0, 2, 3, 4, 5, 6, 7] });
  const result = pair(dir, swapped, lines(CTRL_BEST));
  assert.notEqual(result.status, 0, "expected a non-zero exit");
  assert.match(result.stderr, /h=\d+ is game i=1 in .*cand\.trace but i=0 in .*ctrl\.trace/);
});

test("a trace recorded before h= existed still pairs with --by index and is refused by default", () => {
  const dir = mkdtempSync(join(tmpdir(), "stage-stats-"));
  const legacy = (best) => best.map((tile, i) => `trace i=${i} best=${tile} score=${tile * 100} moves=${5000 + i}`);
  const cand = trace(dir, "cand.trace", legacy(CAND_BEST));
  const ctrl = trace(dir, "ctrl.trace", legacy(CTRL_BEST));

  const byIndex = run(["--by", "index", "--target", "8192", cand, ctrl]);
  assert.equal(byIndex.status, 0, byIndex.stderr);
  assert.equal(byIndex.stdout.trim(), EXPECTED);

  const byHash = run(["--target", "8192", cand, ctrl]);
  assert.notEqual(byHash.status, 0, "expected a non-zero exit");
  assert.match(byHash.stderr, /no h= start board hash.*--by index/);
});
