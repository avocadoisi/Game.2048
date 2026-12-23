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

test("uninitialised cache tables stay out of the wasm data section", async (t) => {
  const data = sectionPayload(bytes, 11);
  assert.ok(data !== null, "wasm has no data section");
  let emptyKeyRuns = 0;
  for (let i = 0; i + 8 <= data.length; i++) {
    if (data[i] === 0xff && data[i + 1] === 0xff && data[i + 2] === 0xff && data[i + 3] === 0xff &&
      data[i + 4] === 0xff && data[i + 5] === 0xff && data[i + 6] === 0xff && data[i + 7] === 0xff) {
      emptyKeyRuns += 1;
      i += 7;
    }
  }
  const dataSize = data.length;
  const limit = 1.25 * 1024 * 1024;
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const pages = instance.exports.memory.buffer.byteLength / 65536;
  t.diagnostic(`wasm file ${bytes.length} B, data section ${dataSize} B, empty_key runs ${emptyKeyRuns}, initial memory ${pages} pages (${pages * 65536} B)`);
  assert.ok(dataSize < limit, `wasm data section is ${dataSize} B (expected < ${limit} B)`);
  assert.ok(emptyKeyRuns < 100, `wasm data section holds ${emptyKeyRuns} maxInt(u64) sentinels; cache tables must start uninitialised in BSS and be filled by a clear loop on first use`);
});
