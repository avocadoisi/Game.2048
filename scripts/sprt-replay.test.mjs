// Run with `node scripts/sprt-replay.test.mjs` (or `node --test scripts/*.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("./sprt-replay.py", import.meta.url));

// One `pair` line as `pairrow` prints it: both arms' scores for the same game, then the difference.
// The board and move counts are not read by the replay, so they only have to be plausible.
function pairLine(i, a, b) {
  return `pair ${i}: A=${a} (3000) B=${b} (3000) diff=${a - b}\n`;
}

function series(diffs) {
  return diffs.map((d, i) => pairLine(i, 150000 + d, 150000)).join("");
}

function run(logs, args = []) {
  const dir = mkdtempSync(join(tmpdir(), "sprt-"));
  const paths = [];
  for (const [name, text] of Object.entries(logs)) {
    const path = join(dir, name);
    writeFileSync(path, text);
    paths.push(path);
  }
  const out = spawnSync("python3", [script, ...paths, ...args], { encoding: "utf8" });
  assert.equal(out.status, 0, out.stderr);
  return out.stdout;
}

// A clear loss: every game is 80k-120k behind, which is the shape of the confirmed losers the issue
// counts (greedy against 2-ply is the real one this was replayed from).
const LOSER = Array.from({ length: 60 }, (_, i) => -(80000 + ((i * 7919) % 40000)));

test("a clear loser stops at the floor and saves the rest of the budget", () => {
  const out = run({ "lose.log": series(LOSER) }, ["--delta1", "4000"]);
  assert.match(out, /cand worse/);
  // MIN_GAMES is 20: the LLR is far past the boundary long before that, but a stop on three games is
  // not a sample of the tape.
  assert.match(out, /lose\.log\s+60\s+-100,9\d\d\s+cand worse\s+n=20\s+40/);
});

test("a self-comparison never stops and reads as a tie", () => {
  const out = run({ "self.log": series(Array.from({ length: 60 }, () => 0)) });
  assert.match(out, /self\.log\s+60\s+0\s+tie\s+no/);
});

// A mean of +1.2k at a 22k spread, which is the shape of the real 2-ply vs 2-ply + mass cutoff
// series (#441): the low-probability tail of the score distribution is what makes a tie look wide.
const NEAR = [
  19934, -26831, -12494, 8510, -19226, -342, 4683, -15521, -25080, 4977, 20964, -11839, -5573, 34013, -10077, -9183,
  49182, -29521, 17029, -38972, -10839, 31173, 25528, -16922, -7973, 2704, -24062, 12144, 45651, -26004, -38530, 6864,
  -1282, 37186, -2107, 87, -2717, -18712, 14560, -25381, 24429, 1267, 11172, -9955, -17303, 37105, 10470, 25240, 4842,
  53332, 8250, -19496, 16470, 9605, -45322, -1218, 20703, 17123, -5688, -23152,
];

test("a near tie reaches the cap undecided at delta1 4000 and false-fails at 8000", () => {
  const near = NEAR;
  const out4 = run({ "near.log": series(near) }, ["--delta1", "4000"]);
  assert.match(out4, /near\.log\s+60\s+1,\d\d\d\s+cand better\s+no/);
  // With a delta1 of 8k the same series is declared a loser: the boundary tests "worse by 8k or more"
  // against "0", so a 1k gain at a 40k spread reads as a loss. This is why the issue pins delta1 to
  // the measured noise floor.
  const out8 = run({ "near.log": series(near) }, ["--delta1", "8000"]);
  assert.match(out8, /cand better\s+n=\d\d/);
});
