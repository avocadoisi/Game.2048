// The move the shipped policy picks on every fixed board, as a golden file.
//
//   node .auto/wasm-moves.mjs           # compare against .auto/wasm-moves.golden
//   node .auto/wasm-moves.mjs --write   # rewrite the golden (only for a deliberate change)
//
// This is the correctness gate for the wasm latency campaign: a change that only makes
// the search cheaper must not move the chosen direction on any of these boards. A deeper
// or shallower search that keeps the strength check green but silently reshapes the move
// choice shows up here as a diff on the first board it touches.
import { readFileSync, writeFileSync } from "node:fs";

const GOLDEN = ".auto/wasm-moves.golden";
const ALGO = 2; // nn3e, the shipped browser policy

const { boards } = JSON.parse(readFileSync(".auto/wasm-boards.json", "utf8"));
const live = boards.filter((b) => b.empties > 0);
const stride = Math.max(1, Math.floor(live.length / 64));
const picked = [];
for (let i = 0; i < live.length && picked.length < 64; i += stride) picked.push(live[i]);

const wasm = await WebAssembly.instantiate(readFileSync("zig-out/web/game2048.wasm"), {});
const x = wasm.instance.exports;
const view = () => new Uint32Array(x.memory.buffer, x.board_ptr(), 16);
x.init(1000, 0);

const lines = picked.map((b) => {
  view().set(b.cells);
  return `${b.move},${b.empties},${x.solve(ALGO, 0)}`;
});
const got = `${lines.join("\n")}\n`;

if (process.argv.includes("--write")) {
  writeFileSync(GOLDEN, got);
  process.stdout.write(`wrote ${GOLDEN} (${lines.length} boards)\n`);
} else {
  const want = readFileSync(GOLDEN, "utf8");
  const a = want.trim().split("\n");
  const b = got.trim().split("\n");
  const diffs = a.map((l, i) => [l, b[i]]).filter(([l, r]) => l !== r);
  if (diffs.length > 0) {
    for (const [want1, got1] of diffs.slice(0, 8)) process.stdout.write(`  golden ${want1} -> now ${got1}\n`);
    process.stdout.write(`FAIL: ${diffs.length}/${a.length} boards changed their move\n`);
    process.exit(1);
  }
  process.stdout.write(`OK: ${a.length}/${a.length} boards keep the golden move\n`);
}
