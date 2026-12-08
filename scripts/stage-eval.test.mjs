// Run with `node scripts/stage-eval.test.mjs` (or `node --test scripts/stage-eval.test.mjs`).
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("./stage-eval.sh", import.meta.url));

// A fake `zig` that plays no game: one call prints one deterministic eval log, derived from its argv,
// the env and the weights file. The weights file is a reach pattern — board k reaches the target when
// its k-th character is 1 — so a test picks the paired numbers by writing the file. SHIM_SALT flips
// every bit of the control arm only, which is how a replayed control is told apart from a restored one.
const SHIM = `#!/usr/bin/env bash
set -euo pipefail
logdir=\${SHIM_LOG_DIR:?}
if [ "\${1:-}" = version ]; then
  echo "\${SHIM_ZIG_VERSION:-0.17.1-shim}"
  exit 0
fi
nn=()
seen=0
for arg in "$@"; do
  if [ "$arg" = -- ]; then seen=1; continue; fi
  if [ "$seen" = 1 ]; then nn+=("$arg"); fi
done
eval_games=\${nn[1]}
eval_seed=\${nn[2]}
ranges=\${nn[4]}
weights=\${nn[7]}
pool=\${nn[10]}
rung=\${GAME2048_EVAL_RUNG:-1024}
salt=0
if [ -n "\${SHIM_SALT_CONTROL:-}" ] && [ "$weights" = "$SHIM_SALT_CONTROL" ]; then salt=\${SHIM_SALT:-0}; fi
printf 'call weights=%s rung=%s games=%s seed=%s ranges=%s salt=%s\\n' \\
  "$weights" "$rung" "$eval_games" "$eval_seed" "$ranges" "$salt" >> "$logdir/calls"
pattern=\$(tr -d '[:space:]' < "$weights")
poolfp=\$(shasum -a 256 "$pool" | cut -c1-8)
target=\$((rung * 2))
n=\$((eval_games * ranges))
reach=0
{
  for ((k = 0; k < n; k++)); do
    if [ "\${SHIM_NO_TRACE:-0}" != 0 ]; then break; fi
    bit=\${pattern:\$((k % \${#pattern})):1}
    if [ "$salt" != 0 ]; then
      if [ "$bit" = 1 ]; then bit=0; else bit=1; fi
    fi
    best=\$rung
    if [ "$bit" = 1 ]; then best=\$target; reach=\$((reach + 1)); fi
    h=\$(((rung + eval_seed * 7919 + k * 104729 + 16#\$poolfp) % 4611686018427387903))
    echo "trace i=\$((eval_seed + k)) best=\$best score=\$((best * 100 + k)) moves=\$((5000 + k)) h=\$h sb=\$rung"
  done
  echo "pool provenance: shim pool=\$poolfp salt=\$salt"
  echo "nn 2-ply avg score=\$((reach * 1000)).0 avg moves=5000.0 reach4096=\$reach/\$n reach8192=0/\$n elapsed=1.0 s"
} >> "$logdir/out-\$(basename "$weights").log"
cat "$logdir/out-\$(basename "$weights").log"
`;

// 8 games at rung 2048: the control reaches 4096 on 3 boards, the candidate on 5, so b = 2, c = 0.
const CTRL_PATTERN = "11100000";
const CAND_PATTERN = "11111000";
const POOL = "pool-v1\n";
const STATS =
  "2048->4096 target=4096 n=8 cand=0.6250 ctrl=0.3750 diff=+0.2500 se=0.1531 p=0.5000 better=2 worse=0 verdict=pass";

function rig() {
  const dir = mkdtempSync(join(tmpdir(), "stage-eval-"));
  const bin = join(dir, "bin");
  mkdirSync(bin);
  const zig = join(bin, "zig");
  writeFileSync(zig, SHIM);
  chmodSync(zig, 0o755);
  const rigged = {
    dir,
    control: join(dir, "control.bin"),
    candidate: join(dir, "candidate.bin"),
    pool: join(dir, "pool.dmp"),
    root: join(dir, "cache"),
  };
  writeFileSync(rigged.control, CTRL_PATTERN);
  writeFileSync(rigged.candidate, CAND_PATTERN);
  writeFileSync(rigged.pool, POOL);
  return rigged;
}

let runs = 0;

// One stage-eval.sh run on the rig: `env` overrides the defaults, `write` rewrites an input file first
// and `root` points at another store.
function run(rigged, { env = {}, write = {}, root = rigged.root } = {}) {
  for (const [path, content] of Object.entries(write)) writeFileSync(rigged[path], content);
  const logDir = join(rigged.dir, `run-${(runs += 1)}`);
  mkdirSync(logDir);
  const result = spawnSync("bash", [script, rigged.candidate, rigged.control, rigged.pool], {
    encoding: "utf8",
    env: {
      ...process.env,
      PATH: `${join(rigged.dir, "bin")}:${process.env.PATH}`,
      SHIM_LOG_DIR: logDir,
      SHIM_SALT_CONTROL: rigged.control,
      STAGE_CACHE_DIR: root,
      STAGES: "2048:8",
      RANGES: "2",
      SEED: "29960",
      ...env,
    },
  });
  const stdout = result.stdout ?? "";
  const calls = join(logDir, "calls");
  const controlLog = join(logDir, `out-${basename(rigged.control)}.log`);
  return {
    status: result.status,
    stdout,
    stderr: result.stderr ?? "",
    cache: stdout.split("\n").filter((line) => line.startsWith("control cache:")),
    stats: stdout.split("\n").filter((line) => / target=\d+ /.test(line)),
    calls: existsSync(calls) ? readFileSync(calls, "utf8").split("\n").filter(Boolean) : [],
    controlLog: existsSync(controlLog) ? readFileSync(controlLog, "utf8") : null,
  };
}

function controlCalls(result, rigged) {
  return result.calls.filter((call) => call.includes(`weights=${rigged.control} `));
}

function keyOf(result) {
  const line = result.cache.find((entry) => /^control cache: (hit|miss) /.test(entry));
  assert.ok(line, `no cache line in:\n${result.stdout}`);
  return line.split(" ")[3];
}

function traceOf(log) {
  return log
    .split("\n")
    .filter((line) => line.startsWith("trace "))
    .join("\n");
}

test("the same conditions hit the store: the control is not replayed and the statistics are identical", () => {
  const rigged = rig();
  const fresh = run(rigged);
  assert.equal(fresh.status, 0, fresh.stderr);
  assert.deepEqual(fresh.stats, [STATS]);
  assert.deepEqual(fresh.cache, [`control cache: miss ${keyOf(fresh)} (no stored control)`]);
  assert.equal(controlCalls(fresh, rigged).length, 1);

  // The salt would flip every board of a replayed control, so identical statistics with salt=1 mean
  // the statistics came from the stored log.
  const hit = run(rigged, { env: { SHIM_SALT: "1" } });
  assert.equal(hit.status, 0, hit.stderr);
  assert.deepEqual(hit.stats, [STATS]);
  assert.match(hit.cache[0], /^control cache: hit \w+ \(saved \d+ s\)$/);
  assert.equal(controlCalls(hit, rigged).length, 0, "the control played games on a hit");
  assert.equal(hit.calls.length, 1, "only the candidate is evaluated on a hit");
  assert.match(hit.stdout, /pool provenance: shim pool=\w+ salt=0/);
  assert.match(hit.stdout, /^control cache summary: 1 hit\(s\), 0 miss\(es\), saved \d+ s$/m);

  const entry = join(rigged.root, keyOf(fresh));
  assert.equal(readFileSync(join(entry, "log"), "utf8"), fresh.controlLog);
  assert.equal(traceOf(readFileSync(join(entry, "log"), "utf8")), traceOf(fresh.controlLog));
});

test("every element of the key that changes is a miss that names the element", () => {
  const cases = [
    { what: "control weights", reason: "control_sha256", write: { control: "11110000" } },
    { what: "pool", reason: "pool_sha256", write: { pool: "pool-v2\n" } },
    { what: "zig version", reason: "eval_executable", env: { SHIM_ZIG_VERSION: "0.17.2-shim" } },
    { what: "rung", reason: "rung", env: { STAGES: "4096:8" } },
    { what: "games", reason: "games", env: { STAGES: "2048:16" } },
    { what: "seed", reason: "seed", env: { SEED: "29961" } },
    { what: "ranges", reason: "ranges", env: { RANGES: "4" } },
    { what: "an env knob of the eval", reason: "ambient_env", env: { GAME2048_THREADS: "3" } },
  ];
  const rigged = rig();
  const stored = run(rigged);
  assert.equal(stored.status, 0, stored.stderr);
  cases.forEach(({ what, reason, ...change }, index) => {
    // The paths are part of the key, so every case measures the store the base run left behind.
    const root = join(rigged.dir, `case-${index}`);
    cpSync(rigged.root, root, { recursive: true });
    writeFileSync(rigged.control, CTRL_PATTERN);
    writeFileSync(rigged.pool, POOL);
    const changed = run(rigged, { ...change, root });
    assert.equal(changed.status, 0, `${what}: ${changed.stderr}`);
    assert.deepEqual(
      changed.cache,
      [`control cache: miss ${keyOf(changed)} (${reason} differs)`],
      `${what} was reused`,
    );
    assert.equal(controlCalls(changed, rigged).length, 1, `${what}: the control was not replayed`);
  });
});

test("a truncated entry is a miss and is never restored", () => {
  const rigged = rig();
  const stored = run(rigged);
  assert.equal(stored.status, 0, stored.stderr);
  const key = keyOf(stored);
  const entry = join(rigged.root, key);
  const log = readFileSync(join(entry, "log"), "utf8");
  writeFileSync(join(entry, "log"), log.split("\n").slice(0, 4).join("\n"));

  const again = run(rigged);
  // A restored half trace would not pair with the candidate's 8 boards, so a clean run means the
  // truncated bytes never reached the statistics.
  assert.equal(again.status, 0, again.stderr);
  assert.deepEqual(again.stats, [STATS]);
  assert.deepEqual(again.cache, [`control cache: miss ${key} (entry ${key} is incomplete (log))`]);
  assert.equal(controlCalls(again, rigged).length, 1, "the control was not replayed");
  assert.equal(readFileSync(join(entry, "log"), "utf8"), again.controlLog, "the entry was not rebuilt");
});

test("an eval that recorded no trace fails the run and stores nothing", () => {
  const rigged = rig();
  const broken = run(rigged, { env: { SHIM_NO_TRACE: "1" } });
  assert.notEqual(broken.status, 0, "an empty trace has to fail the run");
  assert.equal(existsSync(rigged.root), false, "a broken eval was stored");

  const again = run(rigged);
  assert.equal(again.status, 0, again.stderr);
  assert.deepEqual(again.cache, [`control cache: miss ${keyOf(again)} (no stored control)`]);
});

test("CACHE=0 replays the control and stores nothing", () => {
  const rigged = rig();
  const fresh = run(rigged, { env: { CACHE: "0" } });
  assert.equal(fresh.status, 0, fresh.stderr);
  assert.deepEqual(fresh.stats, [STATS]);
  assert.deepEqual(fresh.cache, ["control cache: off (CACHE=0, fresh run)"]);
  assert.equal(existsSync(rigged.root), false, "CACHE=0 wrote an entry");
  assert.equal(controlCalls(fresh, rigged).length, 1);

  const stored = run(rigged);
  assert.equal(stored.status, 0, stored.stderr);
  const entry = join(rigged.root, keyOf(stored));
  const replayed = run(rigged, { env: { CACHE: "0" } });
  assert.equal(replayed.status, 0, replayed.stderr);
  assert.deepEqual(replayed.stats, [STATS]);
  assert.deepEqual(replayed.cache, ["control cache: off (CACHE=0, fresh run)"]);
  assert.equal(controlCalls(replayed, rigged).length, 1, "CACHE=0 reused a stored control");
  assert.equal(readFileSync(join(entry, "log"), "utf8"), stored.controlLog, "CACHE=0 rewrote an entry");
});

test("the full-game stage caches its own control, separately from the rung stages", () => {
  const rigged = rig();
  const fresh = run(rigged, { env: { FULL: "1" } });
  assert.equal(fresh.status, 0, fresh.stderr);
  assert.deepEqual(
    fresh.cache.map((line) => line.replace(/ \w+ \(/, " (")),
    ["control cache: miss (no stored control)", "control cache: miss (rung differs)"],
  );
  assert.equal(controlCalls(fresh, rigged).length, 2);

  const hit = run(rigged, { env: { FULL: "1", SHIM_SALT: "1" } });
  assert.equal(hit.status, 0, hit.stderr);
  assert.deepEqual(hit.stats, [STATS]);
  assert.match(hit.cache[0], /^control cache: hit \w+ \(saved \d+ s\)$/);
  assert.match(hit.cache[1], /^control cache: hit \w+ \(saved \d+ s\)$/);
  assert.equal(controlCalls(hit, rigged).length, 0);
  assert.match(hit.stdout, /^full\s+320\s+200000\.0\s+120000\.0/m);
});
