// Run with `node scripts/stage-stats.test.mjs` (or `node --test scripts/*.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("./stage-stats.py", import.meta.url));

function run(args) {
  return spawnSync("python3", [script, ...args], { encoding: "utf8" });
}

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
