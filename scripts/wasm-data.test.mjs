// Run after `zig build wasm -Doptimize=ReleaseFast`.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const bytes = await readFile(new URL("../zig-out/web/game2048.wasm", import.meta.url));

function sectionPayloadSize(buf, wantedId) {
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
    if (id === wantedId) return size;
    offset += size;
  }
  return 0;
}

test("empty cache sentinels stay out of the wasm data section", async (t) => {
  // ValueCache (1 MiB, key = maxInt(u64)) and NodeCache (768 KiB, cells = 0xff) start full of
  // non-zero sentinel bytes. If they are used as static initialisers, those 1.75 MiB land in the
  // data section and are copied into every main/worker wasm instance at instantiate time.
  // Without them, only the shipped weights (~296 KB), row_table (~200 KiB) and small tables remain.
  const dataSize = sectionPayloadSize(bytes, 11);
  const limit = 1.25 * 1024 * 1024;
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const pages = instance.exports.memory.buffer.byteLength / 65536;
  t.diagnostic(`wasm file ${bytes.length} B, data section ${dataSize} B, initial memory ${pages} pages (${pages * 65536} B)`);
  assert.ok(dataSize > 0, "wasm has no data section");
  assert.ok(
    dataSize < limit,
    `wasm data section is ${dataSize} B (expected < ${limit} B); static caches must be zero-initialised in BSS and cleared on first use`,
  );
});
