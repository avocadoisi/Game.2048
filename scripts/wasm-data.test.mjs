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

function describeSegments(data) {
  let offset = 0;
  const leb = () => {
    let value = 0;
    let shift = 0;
    let byte = 0;
    do {
      byte = data[offset++];
      value += (byte & 0x7f) * 2 ** shift;
      shift += 7;
    } while (byte & 0x80);
    return value;
  };
  const sleb = () => {
    let value = 0;
    let shift = 0;
    let byte = 0;
    do {
      byte = data[offset++];
      value += (byte & 0x7f) * 2 ** shift;
      shift += 7;
    } while (byte & 0x80);
    if (shift < 32 && (byte & 0x40)) value -= 2 ** shift;
    return value;
  };
  const count = leb();
  const segments = [];
  for (let i = 0; i < count; i++) {
    const flags = leb();
    let addr = null;
    if (flags === 0) {
      offset += 1; // 0x41 i32.const
      addr = sleb();
      offset += 1; // 0x0b end
    } else if (flags === 2) {
      const memoryIndex = leb();
      offset += 1;
      addr = sleb() + memoryIndex * 0;
      offset += 1;
    }
    const size = leb();
    const seg = data.subarray(offset, offset + size);
    offset += size;
    let nonzero = 0;
    for (const b of seg) if (b !== 0) nonzero++;
    const hex = (start, len) => Buffer.from(seg.subarray(start, start + len)).toString("hex");
    segments.push({
      i,
      flags,
      addr,
      size,
      nonzero,
      head: hex(0, 32),
      mid: hex(Math.max(0, (size >> 1) - 16), 32),
    });
  }
  return segments;
}

test("empty cache sentinels stay out of the wasm data section", async (t) => {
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
  t.diagnostic(`segments: ${JSON.stringify(describeSegments(data))}`);
  const blocks = [];
  for (let start = 0; start < data.length; start += 65536) {
    let nz = 0;
    const end = Math.min(start + 65536, data.length);
    for (let i = start; i < end; i++) if (data[i] !== 0) nz++;
    blocks.push(nz);
  }
  let ff8 = 0;
  for (let i = 0; i + 8 <= data.length; i++) {
    if (data[i] === 0xff && data[i + 1] === 0xff && data[i + 2] === 0xff && data[i + 3] === 0xff &&
      data[i + 4] === 0xff && data[i + 5] === 0xff && data[i + 6] === 0xff && data[i + 7] === 0xff) {
      ff8 += 1;
      i += 7;
    }
  }
  const weights = await readFile(new URL("../ai/solver/nn_weights.bin", import.meta.url));
  t.diagnostic(`64KiB block nonzero counts: ${blocks.join(",")} | ff8 runs: ${ff8} | nn_weights.bin (${weights.length} B) file offset: ${bytes.indexOf(weights.subarray(16, 4112))}`);
  assert.ok(
    dataSize < limit,
    `wasm data section is ${dataSize} B (nonzero ${nonzero}, maxZeroRun ${maxZeroRun}), expected < ${limit} B`,
  );
});
