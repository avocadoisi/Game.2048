export function setText(el, value) {
  const text = String(value);
  if (el.textContent !== text) el.textContent = text;
}

export function createBoardRenderer(grid, doc = document) {
  const cells = [];
  grid.innerHTML = "";
  for (let i = 0; i < 16; i++) {
    const el = doc.createElement("div");
    grid.appendChild(el);
    cells.push(el);
  }
  let previousBoard = null;

  const render = (board, spawn, merges) => {
    const firstPaint = previousBoard === null;
    const restart = [];
    for (let i = 0; i < 16; i++) {
      const v = board[i];
      const el = cells[i];
      const baseCls = v === 0 ? "cell" : "cell " + (v > 64 ? "big" : "v" + v);
      if (el.className !== baseCls) el.className = baseCls;
      setText(el, v === 0 ? "" : v);
      if (firstPaint) continue;
      const changed = previousBoard[i] !== v && v !== 0;
      const merged = changed && (merges & (1 << i)) !== 0;
      const spawned = changed && i === spawn;
      const motion = merged ? "merged" : spawned ? "spawned" : changed ? "changed" : "";
      if (motion) restart.push([el, motion]);
    }
    if (restart.length > 0) {
      void grid.offsetWidth;
      for (const [el, motion] of restart) el.classList.add(motion);
    }
    previousBoard = Array.from(board);
  };

  return { render, reset: () => { previousBoard = null; } };
}
