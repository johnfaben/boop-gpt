"use strict";

// The probe viewer: the real position after t moves beside what linear probes read from the GPT's
// residual stream at that position (the state it is about to predict the next move from).
// Edit mode: pick a cell, and the server edits the residual along that cell's occupancy direction
// (erase if occupied, fill if empty) after the chosen layers; the page then shows the edited run.
// Piece codes: 0 empty, 1 + 2 * player + kind (kind 0 kitten, 1 cat). Server API: web/server.py.
const SIZE = 6, N = 36;
const OFFSET = 2;
const row = c => Math.floor(c / SIZE);
const col = c => c % SIZE;
const cellName = c => "abcdef"[col(c)] + (SIZE - row(c));
const tokKind = tok => Math.floor((tok - OFFSET) / N);
const tokCell = tok => (tok - OFFSET) % N;
const owner = code => (code - 1) >> 1;
const isCat = code => (code - 1) % 2 === 1;
const PLAYER = ["Orange", "Blue"];
const CODE_NAME = ["empty", "orange kitten", "orange cat", "blue kitten", "blue cat"];
const PRESETS = {
  probe8: { dir: "probe", layers: [8], beta: 4 },
  own69: { dir: "own", layers: [6, 7, 8, 9], beta: 0.75 },
  mean69: { dir: "mean", layers: [6, 7, 8, 9], beta: 0.5 },
};
const $ = id => document.getElementById(id);

const S = {
  data: null, info: null, t: 0, layer: 8, hover: null,
  edit: { on: false, cell: null, dir: "own", layers: new Set([6, 7, 8, 9]), beta: 0.75 },
  edited: null,  // the server's edited run for (t, cell, settings), or null
  editSeq: 0,
};

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

async function api(path, body) {
  const opts = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const argmax = a => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
const editing = () => S.edit.on && S.edit.cell != null && S.edited && S.edited.t === S.t;

// ---- boards -----------------------------------------------------------------------------------

/** Build an empty 6x6 board in `box`; returns its cell elements. */
function buildBoard(box, onClick) {
  box.replaceChildren();
  const cells = [];
  for (let c = 0; c < N; c++) {
    const d = el("div", "cell" + ((row(c) + col(c)) % 2 ? " alt" : ""));
    d.addEventListener("mouseenter", () => { S.hover = c; renderSide(); renderHover(); });
    d.addEventListener("mouseleave", () => { if (S.hover === c) { S.hover = null; renderHover(); renderSide(); } });
    if (onClick) d.addEventListener("click", () => onClick(c));
    box.append(d);
    cells.push(d);
  }
  return cells;
}

function piece(code, alpha = 1) {
  const p = el("div", `pc p${owner(code)} ${isCat(code) ? "cat" : "kitten"}`);
  p.style.opacity = alpha;
  return p;
}

/** Draw a probe readout into board cells. Unedited: mark cells that differ from the real board.
 *  Edited: mark cells whose top guess differs from the unedited readout. */
function paintProbe(cells, probs, board, clean) {
  let marked = 0;
  cells.forEach((d, c) => {
    d.replaceChildren();
    d.classList.remove("wrong", "missed", "changed");
    const pr = probs[c], g = argmax(pr);
    if (g) d.append(piece(g, 0.15 + 0.85 * pr[g] / 100));
    if (clean) {
      if (g !== argmax(clean[c])) { d.classList.add("changed"); marked++; }
    } else if (g !== board[c]) {
      d.classList.add(board[c] && !g ? "missed" : "wrong");
      marked++;
    }
  });
  return marked;
}

// ---- rendering --------------------------------------------------------------------------------

let realCells, probeCells, miniBoards = [];

function pos() { return S.data.positions[S.t]; }
function lastCell() { return S.t > 0 ? tokCell(S.data.moves[S.t - 1]) : -1; }

function poolRow(box, probe) {
  box.replaceChildren();
  for (const p of [0, 1]) {
    const g = el("div", "pool-p");
    g.append(el("span", `dot p${p}`));
    for (const k of [0, 1]) {
      const real = pos().view.pools[p][k];
      const s = el("span", "stock");
      s.append(el("span", `mini p${p} ${k ? "cat" : "kitten"}`));
      if (probe) {
        const [n, conf] = probe[p][k];
        const c = el("span", "count", n);
        c.title = `probe: ${n} (${conf}% sure); actually ${real}`;
        if (n !== real) s.classList.add("wrong");
        s.append(c, el("span", "conf", `${conf}%`));
      } else {
        s.append(el("span", "count", real));
      }
      g.append(s);
    }
    box.append(g);
  }
}

function renderMain() {
  const P = pos(), v = P.view, last = lastCell(), E = editing() ? S.edited : null;
  realCells.forEach((d, c) => {
    d.replaceChildren();
    if (v.board[c]) d.append(piece(v.board[c]));
    d.classList.toggle("last", c === last);
    d.classList.toggle("target", S.edit.on && c === S.edit.cell);
    d.classList.toggle("editable", S.edit.on);
  });
  const cells = E ? E.cells : P.cells;
  const marked = paintProbe(probeCells, cells[S.layer], v.board, E ? P.cells[S.layer] : null);
  probeCells.forEach((d, c) => {
    d.classList.toggle("last", c === last);
    d.classList.toggle("target", !!E && c === S.edit.cell);
  });
  poolRow($("pool-real"), null);
  poolRow($("pool-probe"), (E ? E.pools : P.pools)[S.layer]);
  const lname = S.layer === 0 ? "layer 0 (embeddings)" : `layer ${S.layer}`;
  $("layer-name").textContent = E ? `${lname}, edited run` : lname;
  $("t-label").textContent = S.t === 0 ? "start" : `after move ${S.t} of ${S.data.moves.length}`;
  $("l-label").textContent = S.layer;
  $("t").value = S.t;
  $("layer").value = S.layer;

  const occ = v.board.filter(Boolean).length;
  let txt;
  if (v.result === -1) txt = `${PLAYER[v.to_move]} to move. `;
  else if (v.result === 2) txt = "Game over: draw. ";
  else txt = `Game over: ${PLAYER[v.result]} wins. `;
  $("status").textContent = txt + (E
    ? `Edited run: ${marked} of 36 cells read differently from the unedited run at this layer.`
    : `${occ} pieces on the board; the probe gets ${marked} of 36 cells wrong at this layer.`);

  renderTop(P, E);
  renderMinis();
  renderHover();
  renderEdit();
  writeHash();
}

function moveRow(tok, mover, text, played) {
  const li = el("li");
  li.append(el("span", `mini p${mover} ${tokKind(tok) ? "cat" : "kitten"}`),
    el("span", "", `${tokKind(tok) ? "cat" : "kitten"} ${cellName(tokCell(tok))}`), el("span", "pct", text));
  if (played) li.classList.add("played");
  if (S.edit.on && tokCell(tok) === S.edit.cell) li.classList.add("target-move");
  return li;
}

function renderTop(P, E) {
  const v = P.view, top = $("top");
  top.replaceChildren();
  $("top-head").textContent = E ? "Model's next move, edited run" : "Model's next move";
  if (v.result !== -1) { $("legal-mass").textContent = ""; return; }
  const next = S.t < S.data.moves.length ? S.data.moves[S.t] : null;
  const clean = new Map(P.top);
  for (const [tok, p] of (E ? E.top : P.top)) {
    const text = E && clean.has(tok) ? `${clean.get(tok)}% → ${p}%` : E ? `→ ${p}%` : `${p}%`;
    top.append(moveRow(tok, v.to_move, text, tok === next));
  }
  const lm = E ? E.legal_mass : P.legal_mass;
  $("legal-mass").textContent = lm == null ? "" : `${lm}% of its probability is on legal moves` +
    (E ? ` (unedited ${P.legal_mass}%).` : ".");
}

function renderSide() {
  realCells.forEach((d, c) => d.classList.toggle("hover", c === S.hover));
  probeCells.forEach((d, c) => d.classList.toggle("hover", c === S.hover));
}

function renderHover() {
  const bars = $("bars");
  bars.replaceChildren();
  const c = S.hover;
  if (c == null || !S.data) { $("cell-name").textContent = "(hover a cell)"; return; }
  const v = pos().view, E = editing() ? S.edited : null;
  const clean = pos().cells[S.layer][c], pr = E ? E.cells[S.layer][c] : clean;
  $("cell-name").textContent = `${cellName(c)}: actually ${CODE_NAME[v.board[c]]}` + (E ? " (unedited → edited)" : "");
  pr.forEach((p, code) => {
    const r = el("div", "bar" + (code === v.board[c] ? " truth" : ""));
    const sw = code ? el("span", `mini p${owner(code)} ${isCat(code) ? "cat" : "kitten"}`) : el("span", "mini empty");
    const track = el("span", "track");
    const fill = el("span", "fill");
    fill.style.width = `${p}%`;
    if (code) fill.classList.add(`p${owner(code)}`);
    track.append(fill);
    if (E) {
      const tick = el("span", "tick");
      tick.style.left = `${clean[code]}%`;
      track.append(tick);
    }
    r.append(sw, el("span", "lab", CODE_NAME[code]), track, el("span", "pct", E ? `${clean[code]}→${p}%` : `${p}%`));
    bars.append(r);
  });
}

function buildMinis() {
  const box = $("layers");
  box.replaceChildren();
  miniBoards = [];
  for (let l = 0; l < S.info.layers; l++) {
    const b = el("button", "mini-board");
    b.title = `Show layer ${l}`;
    b.addEventListener("click", () => { S.layer = l; renderMain(); });
    const grid = el("div", "mini-grid");
    const cells = [];
    for (let c = 0; c < N; c++) {
      const d = el("div", "mc" + ((row(c) + col(c)) % 2 ? " alt" : ""));
      grid.append(d);
      cells.push(d);
    }
    const lab = el("div", "mini-lab");
    b.append(grid, lab);
    box.append(b);
    miniBoards.push({ b, cells, lab });
  }
}

function renderMinis() {
  const P = pos(), E = editing() ? S.edited : null;
  miniBoards.forEach(({ b, cells, lab }, l) => {
    const n = paintProbe(cells, (E ? E.cells : P.cells)[l], P.view.board, E ? P.cells[l] : null);
    cells.forEach((d, c) => d.classList.toggle("target", !!E && c === S.edit.cell));
    const mark = E && E.layers.includes(l) ? " ✎" : "";
    lab.textContent = E ? `L${l}${mark} · ${n} changed` : `L${l} · ${n} wrong`;
    b.classList.toggle("on", l === S.layer);
    b.classList.toggle("edited-layer", !!mark);
  });
}

// ---- edit mode --------------------------------------------------------------------------------

function buildEditControls() {
  const box = $("edit-layers");
  for (let l = 0; l < S.info.layers; l++) {
    const b = el("button", "", String(l));
    b.dataset.layer = l;
    b.title = l === 0 ? "after the embeddings" : `after block ${l}`;
    b.addEventListener("click", () => {
      if (S.edit.layers.has(l)) { if (S.edit.layers.size > 1) S.edit.layers.delete(l); } else S.edit.layers.add(l);
      requestEdit();
    });
    box.append(b);
  }
  document.querySelectorAll("#edit-dir button").forEach(b =>
    b.addEventListener("click", () => { S.edit.dir = b.dataset.dir; requestEdit(); }));
  $("edit-beta").addEventListener("change", e => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v >= 0) { S.edit.beta = v; requestEdit(); }
  });
  document.querySelectorAll("[data-preset]").forEach(b => b.addEventListener("click", () => {
    const p = PRESETS[b.dataset.preset];
    Object.assign(S.edit, { dir: p.dir, beta: p.beta, layers: new Set(p.layers) });
    requestEdit();
  }));
  $("edit-on").addEventListener("change", e => {
    S.edit.on = e.target.checked;
    if (!S.edit.on) S.edited = null;
    else if (S.edit.cell != null) requestEdit();
    renderMain();
  });
  $("edit-clear").addEventListener("click", () => { S.edit.cell = null; S.edited = null; renderMain(); });
}

function renderEdit() {
  $("edit-controls").hidden = !S.edit.on;
  if (!S.edit.on) return;
  document.querySelectorAll("#edit-layers button").forEach(b =>
    b.classList.toggle("on", S.edit.layers.has(+b.dataset.layer)));
  document.querySelectorAll("#edit-dir button").forEach(b => b.classList.toggle("on", b.dataset.dir === S.edit.dir));
  $("edit-beta").value = S.edit.beta;
  const out = $("edit-result");
  out.replaceChildren();
  if (S.edit.cell == null) {
    $("edit-target").textContent = "Click a cell on the actual board.";
    return;
  }
  const c = S.edit.cell, occupied = pos().view.board[c] !== 0;
  $("edit-target").textContent = `${occupied ? "Erase" : "Fill"} ${cellName(c)}: make the model read it as ` +
    (occupied ? "empty." : "occupied.");
  const E = editing() ? S.edited : null;
  if (!E) { out.append(el("p", "note", S.editError || "Running…")); return; }
  if (pos().view.result !== -1) { out.append(el("p", "note", "The game is over at this position.")); return; }
  if (!E.target_kinds.length) {
    out.append(el("p", "note", `${PLAYER[pos().view.to_move]} has nothing left in hand, so no move can go there.`));
  } else {
    const kinds = E.target_kinds.map(k => (k ? "cat" : "kitten")).join(" or ");
    const r = el("div", "edit-stat");
    r.append(el("span", "", `Moves to ${cellName(c)} (${kinds}), as % of a typical legal cell`),
      el("b", "", `${E.target_before}% → ${E.target_after}%`));
    out.append(r);
  }
  const o = el("div", "edit-stat");
  o.append(el("span", "", "Other moves' probability shifted"), el("b", "", `${E.others_moved}%`));
  out.append(o);
}

async function requestEdit() {
  if (!S.edit.on || S.edit.cell == null || !S.data) { renderMain(); return; }
  const seq = ++S.editSeq;
  S.edited = null;
  S.editError = null;
  renderMain();
  try {
    const res = await api("/api/intervene", {
      moves: S.data.moves, t: S.t, cell: S.edit.cell, dir: S.edit.dir,
      layers: [...S.edit.layers], beta: S.edit.beta,
    });
    if (seq !== S.editSeq) return;
    S.edited = res;
  } catch (e) {
    if (seq !== S.editSeq) return;
    S.editError = `Error: ${e.message}`;
  }
  renderMain();
}

function pickCell(c) {
  if (!S.edit.on) return;
  S.edit.cell = c;
  requestEdit();
}

// ---- loading ----------------------------------------------------------------------------------

function writeHash() {
  history.replaceState(null, "", `#moves=${S.data.moves.join(".")}&t=${S.t}&layer=${S.layer}`);
}

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return {
    moves: (p.get("moves") || "").split(".").filter(Boolean).map(Number),
    t: p.has("t") ? +p.get("t") : null,
    layer: p.has("layer") ? +p.get("layer") : null,
  };
}

async function loadGame(moves, t = null) {
  $("status").textContent = "Reading the probes…";
  try {
    S.data = await api("/api/probe", { moves });
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
    return;
  }
  $("t").max = moves.length;
  S.t = t == null ? Math.min(moves.length, 1) : Math.max(0, Math.min(moves.length, t));
  $("tokens").value = moves.join(".");
  S.edit.cell = null;
  S.edited = null;
  renderMain();
}

async function randomGame() {
  const { moves } = await api("/api/random_game", {});
  await loadGame(moves);
}

function setT(t) {
  if (!S.data) return;
  S.t = Math.max(0, Math.min(S.data.moves.length, t));
  if (S.edit.on && S.edit.cell != null) requestEdit();
  else renderMain();
}

function setLayer(l) {
  if (!S.data) return;
  S.layer = Math.max(0, Math.min(S.info.layers - 1, l));
  renderMain();
}

async function init() {
  S.info = await api("/api/probe_info");
  if (!S.info) {
    $("status").textContent = "No GPT probes loaded. Run scripts/gpt_probe_save.py, then restart web/server.py.";
    return;
  }
  const acc = S.info.acc;
  $("ckpt").textContent = `${S.info.ckpt}. Probe accuracy on occupied cells (held-out games): ` +
    acc.map(a => `L${a.layer} ${Math.round(a.cell_rel_occ * 100)}%`).join(", ");
  $("layer").max = S.info.layers - 1;
  realCells = buildBoard($("real"), pickCell);
  probeCells = buildBoard($("probe"), pickCell);
  buildMinis();
  if (S.info.edits) buildEditControls();
  else $("edit-box").hidden = true;

  $("random").addEventListener("click", randomGame);
  $("load").addEventListener("click", () =>
    loadGame($("tokens").value.split(/[.,\s]+/).filter(Boolean).map(Number)));
  $("prev").addEventListener("click", () => setT(S.t - 1));
  $("next").addEventListener("click", () => setT(S.t + 1));
  $("t").addEventListener("change", e => setT(+e.target.value));
  $("t").addEventListener("input", e => { S.t = +e.target.value; if (!S.edit.on) renderMain(); });
  $("layer").addEventListener("input", e => setLayer(+e.target.value));
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
    const k = { ArrowLeft: () => setT(S.t - 1), ArrowRight: () => setT(S.t + 1),
      ArrowUp: () => setLayer(S.layer + 1), ArrowDown: () => setLayer(S.layer - 1) }[e.key];
    if (k) { e.preventDefault(); k(); }
  });

  const h = readHash();
  if (h.layer != null) S.layer = Math.max(0, Math.min(S.info.layers - 1, h.layer));
  if (h.moves.length) await loadGame(h.moves, h.t);
  else await randomGame();
}

init();
