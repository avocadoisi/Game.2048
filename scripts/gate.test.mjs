// `scripts/gate.sh` is the only thing that decides what CI runs, so which stages `all` calls is a
// contract: dropping one would stop running those tests without failing anything.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const gate = await readFile(new URL("./gate.sh", import.meta.url), "utf8");
const lines = (text) => text.split("\n").map((line) => line.trim()).filter(Boolean);

function branch(name) {
  const match = gate.match(new RegExp(`\n  ${name}\\)\n([\\s\\S]*?)\n    ;;`));
  assert.ok(match, `gate.sh has no '${name})' branch`);
  return lines(match[1]);
}

function body(name) {
  const match = gate.match(new RegExp(`\n${name}\\(\\) \\{\n([\\s\\S]*?)\n\\}`));
  assert.ok(match, `gate.sh has no ${name}() function`);
  return match[1];
}

test("all runs format, lint, the fast suite, the slow tier and the node tests", () => {
  const all = branch("all");
  for (const call of ["format check", "lint", "test_gate", "test_slow_gate", "test_node_gate"]) {
    assert.ok(all.includes(call), `all does not call ${call}`);
  }
});

test("the node tests run after the wasm build they read", () => {
  const all = branch("all");
  assert.ok(all.indexOf("wasm_gate") >= 0, "all does not build the wasm module");
  assert.ok(all.indexOf("wasm_gate") < all.indexOf("test_node_gate"), "test-node runs before the wasm build");
  assert.match(body("wasm_gate"), /zig build wasm -Doptimize=ReleaseFast/);
});

test("the slow tier runs the slow tests instead of skipping them", () => {
  const slow = body("test_slow_gate");
  assert.match(slow, /zig build test-slow/);
  assert.ok(!slow.includes("-Dslow-tests=false"), "test-slow would skip every slow test");
});

test("test-node runs every node test and refuses to run without the wasm module", () => {
  const node = body("test_node_gate");
  assert.match(node, /node --test scripts\/\*\.test\.mjs/);
  assert.match(node, /node scripts\/wasm-sequence\.mjs/);
  assert.match(node, /zig-out\/web\/game2048\.wasm/);
  assert.match(node, /exit 1/, "a missing wasm module must fail, not skip");
});

test("push stays on the fast tier", () => {
  const push = branch("push");
  assert.ok(push.includes("test_fast_gate"));
  assert.ok(!push.includes("test_slow_gate"), "pre-push must not run the slow tier");
});
