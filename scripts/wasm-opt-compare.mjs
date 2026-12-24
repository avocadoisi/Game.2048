// Compare the plain Zig wasm build against the wasm-opt build: sizes (raw and gzip),
// identical moves/scores/boards on seeded games, and a reference timing of `solve`.
// Usage: node scripts/wasm-opt-compare.mjs <plain.wasm> <opt.wasm>
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

const [plainPath, optPath] = process.argv.slice(2);
if (!plainPath || !optPath) throw new Error("usage: node scripts/wasm-opt-compare.mjs <plain.wasm> <opt.wasm>");

const plainBytes = readFileSync(plainPath);
const optBytes = readFileSync(optPath);
const plainGz = gzipSync(plainBytes, { level: 9 }).length;
const optGz = gzipSync(optBytes, { level: 9 }).length;
const sizePct = ((optBytes.length - plainBytes.length) / plainBytes.length * 100).toFixed(1);
console.log(`size: plain ${plainBytes.length} B (gzip ${plainGz} B) -> wasm-opt ${optBytes.length} B (gzip ${optGz} B), diff ${optBytes.length - plainBytes.length} B (${sizePct}%)`);

const plain = (await WebAssembly.instantiate(plainBytes, {})).instance.exports;
const opt = (await WebAssembly.instantiate(optBytes, {})).instance.exports;
const text = (w, ptr, len) => new TextDecoder().decode(new Uint8Array(w.memory.buffer, ptr, len));
const names = Array.from({ length: plain.algo_count() }, (_, i) => text(plain, plain.algo_name(i), plain.algo_name_len(i)));
assert.equal(opt.algo_count(), names.length, "algo_count differs after wasm-opt");

const seeds = [1000, 9000];
const cap = 300;
let plainMs = 0;
let optMs = 0;

for (let algo = 0; algo < names.length; algo++) {
  for (const seed of seeds) {
    plain.init(seed, 0);
    opt.init(seed, 0);
    let moves = 0;
    for (let step = 0; step < cap; step++) {
      const t0 = performance.now();
      const dirA = plain.solve(algo, 0);
      plainMs += performance.now() - t0;

      const t1 = performance.now();
      const dirB = opt.solve(algo, 0);
      optMs += performance.now() - t1;

      assert.equal(dirB, dirA, `${names[algo]} seed=${seed} move ${moves}: direction changed (${dirA} -> ${dirB})`);
      if (dirA < 0) break;
      const resA = plain.move(dirA);
      const resB = opt.move(dirB);
      assert.equal(resB, resA, `${names[algo]} seed=${seed} move ${moves}: move result changed`);
      assert.equal(opt.score(), plain.score(), `${names[algo]} seed=${seed} move ${moves}: score changed`);
      const boardA = new Uint32Array(plain.memory.buffer, plain.board_ptr(), 16);
      const boardB = new Uint32Array(opt.memory.buffer, opt.board_ptr(), 16);
      assert.deepEqual(Array.from(boardB), Array.from(boardA), `${names[algo]} seed=${seed} move ${moves}: board changed`);
      moves++;
      if (resA === 2) break;
    }
    console.log(`match ${names[algo]} seed=${seed}: ${moves} moves, score=${plain.score()}, best=${plain.best_tile()}`);
  }
}
console.log(`solve time (reference, shared CI runner): plain ${plainMs.toFixed(0)} ms vs wasm-opt ${optMs.toFixed(0)} ms (${((optMs - plainMs) / plainMs * 100).toFixed(1)}%)`);
console.log("all compared games match between plain wasm and wasm-opt wasm");
