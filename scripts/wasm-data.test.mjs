// Run after `zig build wasm -Doptimize=ReleaseFast`.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const bytes = await readFile(new URL("../zig-out/web/game2048.wasm", import.meta.url));

function sectionPayload(buf, wantedId) {
  let offset = 8;
  const readLeb = () => {
    let value = 0;
    let shift = 0;
    let byte = 0;
    do {
      byte = buf[offset++];
      value += (byte & 0x7f) * 2 ** shift;
      shift += 7;
    } while (byte & 0x80);
    return value;
  };
  while (offset < buf.length) {
    const id = buf[offset++];
    const size = readLeb();
    if (id === wantedId) return buf.subarray(offset, offset + size);
    offset += size;
  }
  return null;
}

test("empty cache sentinels stay out of the wasm data section", async (t) => {
  // ValueCache (1 MiB, key = maxInt(u64)) and NodeCache (768 KiB, cells = 0xff) start full of
  // non-zero sentinel bytes. If they are used as static initialisers (or TLS templates), those
  // bytes land in the data section and are copied into every main/worker wasm instance.
  // Without them, only the shipped weights (~296 KB), row_table (~200 KiB) and small tables remain.
  const data = sectionPayload(bytes, 11);
  assert.ok(data !== null, "wasm has no data section");
  let nonzero = 0;
  let run = 0;
  let maxZeroRun = 0;
  for (const b of data) {
    if (b === 0) {
      run += 1;
      if (run > maxZeroRun) maxZeroRun = run;
    } else {
      nonzero += 1;
      run = 0;
    }
  }
  const dataSize = data.length;
  const limit = 1.25 * 1024 * 1024;
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const pages = instance.exports.memory.buffer.byteLength / 65536;
  t.diagnostic(`wasm file ${bytes.length} B, data section ${dataSize} B (nonzero ${nonzero}, maxZeroRun ${maxZeroRun}), initial memory ${pages} pages (${pages * 65536} B)`);
  assert.ok(
    dataSize < limit,
    `wasm data section is ${dataSize} B (nonzero ${nonzero}, maxZeroRun ${maxZeroRun}), expected < ${limit} B`,
  );
});
