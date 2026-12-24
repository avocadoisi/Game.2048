import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createBoardRenderer, setText } from "../src/web/board-view.mjs";

function makeHarness() {
  const stats = { created: 0, classWrites: 0, textWrites: 0, addCalls: 0, reflows: 0, clears: 0 };
  const cells = [];
  const grid = {
    appendChild(el) { cells.push(el); },
    get offsetWidth() { stats.reflows += 1; return 400; },
  };
  Object.defineProperty(grid, "innerHTML", {
    set(value) {
      if (value !== "") throw new Error("unexpected innerHTML write: " + value);
      stats.clears += 1;
      cells.length = 0;
    },
  });
  const doc = {
    createElement() {
      stats.created += 1;
      let className = "";
      let textContent = "";
      const el = {
        classList: {
          add(m) {
            stats.addCalls += 1;
            const list = className ? className.split(" ") : [];
            if (!list.includes(m)) list.push(m);
            className = list.join(" ");
          },
        },
      };
      Object.defineProperty(el, "className", {
        get() { return className; },
        set(v) { stats.classWrites += 1; className = v; },
      });
      Object.defineProperty(el, "textContent", {
        get() { return textContent; },
        set(v) { stats.textWrites += 1; textContent = v; },
      });
      return el;
    },
  };
  const resetStats = () => {
    for (const key of Object.keys(stats)) stats[key] = 0;
  };
  return { grid, doc, cells, stats, resetStats };
}

const ZEROS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

test("board cells are created once and untouched when nothing changes", () => {
  const h = makeHarness();
  const { render } = createBoardRenderer(h.grid, h.doc);
  const board = [2, 4, 0, 0, 0, 8, 0, 0, 0, 0, 128, 0, 0, 0, 0, 2];
  render(board, 16, 0);
  assert.equal(h.cells.length, 16);
  assert.equal(h.stats.created, 16);
  assert.equal(h.cells[0].className, "cell v2");
  assert.equal(h.cells[10].className, "cell big");
  assert.equal(h.cells[2].textContent, "");
  assert.equal(h.cells[0].textContent, "2");

  h.resetStats();
  render(board, 16, 0);
  assert.deepEqual(h.stats, { created: 0, classWrites: 0, textWrites: 0, addCalls: 0, reflows: 0, clears: 0 });
  assert.equal(h.cells.length, 16);
});

test("motion classes match merge/spawn/change priority and share one reflow", () => {
  const h = makeHarness();
  const { render } = createBoardRenderer(h.grid, h.doc);
  const before = [...ZEROS];
  render(before, 16, 0);

  h.resetStats();
  const after = [...before];
  after[0] = 4; // merged (merge bit 0)
  after[1] = 2; // spawned (also flagged in merges, spawn wins or merge wins per priority)
  after[5] = 2; // plain change
  const mergeMask = (1 << 0) | (1 << 1);
  render(after, 1, mergeMask);

  assert.equal(h.cells[0].className, "cell v4 merged");
  assert.equal(h.cells[1].className, "cell v2 merged"); // merge takes priority over spawn, same as before
  assert.equal(h.cells[5].className, "cell v2 changed");
  assert.equal(h.cells[2].className, "cell");
  assert.equal(h.stats.created, 0);
  assert.equal(h.stats.clears, 0);
  assert.equal(h.stats.reflows, 1);
  assert.equal(h.stats.addCalls, 3);
});

test("spawn hint also applies to fresh 2 or 4 cells only", () => {
  const h = makeHarness();
  const { render } = createBoardRenderer(h.grid, h.doc);
  render(ZEROS, 16, 0);
  const board = [...ZEROS];
  board[3] = 2;
  render(board, 3, 0);
  assert.equal(h.cells[3].className, "cell v2 spawned");

  h.resetStats();
  render(board, 3, 0);
  // Same board values: no changed cell, so no animation class and no reflow on repeated render.
  assert.equal(h.stats.reflows, 0);
  assert.equal(h.cells[3].className, "cell v2");
});

test("repeated spawn on the same cell keeps class clean and restarts", () => {
  const h = makeHarness();
  const { render } = createBoardRenderer(h.grid, h.doc);
  render(ZEROS, 16, 0);
  const a = [...ZEROS]; a[6] = 2;
  render(a, 6, 0);
  const b = [...a]; b[7] = 4;
  render(b, 7, 0);
  const c = [...b]; c[6] = 4;
  render(c, 6, 0);
  assert.equal(h.cells[6].className, "cell v4 spawned");
  assert.ok(!h.cells[6].className.includes("spawned spawned"));
  assert.ok(h.stats.reflows >= 1);
});

test("setText writes only when value changes", () => {
  const h = makeHarness();
  const el = h.doc.createElement();
  setText(el, 42);
  setText(el, 42);
  assert.equal(h.stats.textWrites, 1);
  setText(el, "");
  assert.equal(el.textContent, "");
  assert.equal(h.stats.textWrites, 2);
});

test("reset drops previous-board hints like New game and Undo, reusing the same DOM cells", () => {
  const h = makeHarness();
  const view = createBoardRenderer(h.grid, h.doc);
  view.render(ZEROS, 16, 0);
  const b = [...ZEROS]; b[4] = 2;
  view.render(b, 4, 0);
  assert.equal(h.cells[4].className, "cell v2 spawned");

  view.reset();
  const next = [...ZEROS]; next[0] = 2;
  view.render(next, 0, 0);
  assert.equal(h.cells[0].className, "cell v2");
  assert.equal(h.cells[4].className, "cell");
  assert.equal(h.stats.created, 16);
});

test("index.static.html does not reference the removed previousBoard binding", () => {
  const html = readFileSync(new URL("../src/web/index.static.html", import.meta.url), "utf8");
  assert.ok(!html.includes("previousBoard"), "index.static.html still references previousBoard outside board-view.mjs");
  assert.ok(html.includes("boardView.reset()"), "New game / Undo must reset the board view hints");
});

test("every relative module imported by index.static.html exists and is installed by build.zig", () => {
  const html = readFileSync(new URL("../src/web/index.static.html", import.meta.url), "utf8");
  const build = readFileSync(new URL("../build.zig", import.meta.url), "utf8");
  const imports = [...html.matchAll(/from\s+["'](\.\/[^"']+\.mjs)["']/g)].map((m) => m[1]);
  assert.ok(imports.length >= 2, "expected module imports in index.static.html");
  for (const rel of imports) {
    assert.ok(existsSync(new URL("../src/web/" + rel.slice(2), import.meta.url)), `${rel} is missing in src/web`);
    assert.ok(build.includes(`b.path("src/web/${rel.slice(2)}")`), `build.zig does not install ${rel}`);
  }
});
