// Fixed-work latency benchmark for the bundled wasm: the primary metric of the
// browser-UX campaign. Replays a committed board list (`.auto/wasm-boards.json`,
// see `.auto/gen-boards.mjs`) and times `solve(algo, 0)` on each board.
//
//   node .auto/wasm-bench.mjs [algo] [repeats]
//
// Why a fixed board list: the page's real cost is ~40 minutes per game, which cannot
// be an experiment loop, and timing a *live* game would let a search change alter the
// boards it is measured on. Here the work is identical before and after the change.
//
// The boards are spread evenly by move index, so their empty-count mix matches what a
// real game spends its moves in (the endgame dominates), instead of an artificial
// 50/50 mix of start and end positions.
import { readFileSync } from "node:fs";

const ALGO = Number(process.argv[2] ?? 2); // 2 = nn3e, the shipped browser policy
// The board count is FIXED: the mean depends on which boards are picked (a single tight
// endgame position can be 10x the midgame), so a different NB would not be comparable.
const NB = 24;
const REPEATS = Number(process.argv[3] ?? 3);

const { boards } = JSON.parse(readFileSync(".auto/wasm-boards.json", "utf8"));
const live = boards.filter((b) => b.empties > 0);
const stride = Math.max(1, Math.floor(live.length / NB));
const picked = [];
for (let i = 0; i < live.length && picked.length < NB; i += stride) picked.push(live[i]);

const wasm = await WebAssembly.instantiate(readFileSync("zig-out/web/game2048.wasm"), {});
const x = wasm.instance.exports;
const view = () => new Uint32Array(x.memory.buffer, x.board_ptr(), 16);

x.init(1000, 0);
const setBoard = (cells) => {
  view().set(cells);
};

// Warm the JIT on real boards before any timing: the first solves are 3x slower.
for (const b of picked.slice(0, 3)) {
  setBoard(b.cells);
  x.solve(ALGO, 0);
}

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

const perBoard = [];
for (const b of picked) {
  setBoard(b.cells);
  const dir = x.solve(ALGO, 0);
  if (dir < 0) throw new Error(`algo ${ALGO} found no legal move on move ${b.move} (empties ${b.empties})`);
  const times = [];
  for (let r = 0; r < REPEATS; r += 1) {
    setBoard(b.cells);
    const t0 = process.hrtime.bigint();
    x.solve(ALGO, 0);
    times.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  // The median is the primary: it is what earlier runs of this campaign recorded. The min is
  // noise-robust (the box is shared, and a loaded neighbour inflates every sample), so it is
  // emitted next to it and is the number to trust when the two disagree a lot.
  perBoard.push({ move: b.move, empties: b.empties, ms: median(times), min: Math.min(...times) });
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const all = perBoard.map((p) => p.ms);
const tight = perBoard.filter((p) => p.empties <= 2).map((p) => p.ms);
const mid = perBoard.filter((p) => p.empties > 2 && p.empties <= 6).map((p) => p.ms);

for (const p of perBoard) process.stdout.write(`  move ${String(p.move).padStart(4)} empties ${String(p.empties).padStart(2)}  ${p.ms.toFixed(1)} ms\n`);
process.stdout.write(`  boards ${perBoard.length}, repeats ${REPEATS}, midgame=${mean(mid).toFixed(1)} ms (${mid.length}), <=2 empties=${mean(tight).toFixed(1)} ms (${tight.length})\n`);
process.stdout.write(`METRIC wasm_ms_per_move=${mean(all).toFixed(1)}\n`);
process.stdout.write(`METRIC wasm_min_ms=${mean(perBoard.map((p) => p.min)).toFixed(1)}\n`);
process.stdout.write(`METRIC wasm_midgame_ms=${mean(mid).toFixed(1)}\n`);
process.stdout.write(`METRIC wasm_tight_ms=${mean(tight).toFixed(1)}\n`);
