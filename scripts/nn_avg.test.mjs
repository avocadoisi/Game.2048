// Run with `node scripts/nn_avg.test.mjs` (or `node --test scripts/nn_avg.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("./nn_avg.py", import.meta.url));
const HEADER = 16;

// `ai/solver/nn.zig`: 8-byte magic, u32 version, u32 endian marker, then the f64 weights.
function weightFile(dir, name, values) {
  const header = Buffer.alloc(HEADER);
  header.write("2048-NN\0", 0, "latin1");
  header.writeUInt32LE(1, 8);
  header.writeUInt32LE(0x01020304, 12);
  const payload = Buffer.alloc(values.length * 8);
  values.forEach((value, i) => payload.writeDoubleLE(value, i * 8));
  const path = join(dir, name);
  writeFileSync(path, Buffer.concat([header, payload]));
  return path;
}

test("the average of two weight files is the element-wise mean, bit for bit", () => {
  const dir = mkdtempSync(join(tmpdir(), "nn-avg-"));
  const a = [0.1, -2.5, 1e-3, 12345.678, Math.PI, 3, -0.75];
  const b = [0.7, 4.25, -1e-3, -0.5, Math.E, -1, 0.125];
  const first = weightFile(dir, "a.bin", a);
  const second = weightFile(dir, "b.bin", b);
  const out = join(dir, "out.bin");
  execFileSync("python3", [script, out, first, second], { stdio: "pipe" });

  const bytes = readFileSync(out);
  assert.equal(bytes.length, HEADER + a.length * 8);
  assert.deepEqual(bytes.subarray(0, HEADER), readFileSync(first).subarray(0, HEADER));
  const expected = Buffer.alloc(a.length * 8);
  a.forEach((x, i) => expected.writeDoubleLE((x + b[i]) / 2, i * 8));
  const actual = bytes.subarray(HEADER);
  const at = expected.findIndex((byte, i) => byte !== actual[i]);
  assert.ok(at < 0, `weight ${Math.floor(at / 8)} differs: ${actual.toString("hex")} != ${expected.toString("hex")}`);
});

test("files of different sizes are rejected", () => {
  const dir = mkdtempSync(join(tmpdir(), "nn-avg-"));
  const first = weightFile(dir, "a.bin", [1, 2, 3]);
  const second = weightFile(dir, "b.bin", [1, 2]);
  let error;
  try {
    execFileSync("python3", [script, join(dir, "out.bin"), first, second], { stdio: "pipe" });
  } catch (thrown) {
    error = thrown;
  }
  assert.ok(error, "expected a non-zero exit");
  assert.match(error.stderr.toString(), /size 32 != 40/);
});
