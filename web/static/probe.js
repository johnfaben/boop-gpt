"use strict";

// The probe viewer: the real position after t moves beside what linear probes read from the GPT's
// residual stream at that position (the state it is about to predict the next move from).
// Piece codes: 0 empty, 1 + 2 * player + kind (kind 0 kitten, 1 cat). Server API: web/server.py.
const SIZE = 6, N = 36, OFFSET = 2;
const row = c => Math.floor(c / SIZE);
const col = c => c % SIZE;
const cellName = c => "abcdef"[col(c)] + (SIZE - row(c));
const tokKind = tok => Math.floor((tok - OFFSET) / N);
const tokCell = tok => (tok - OFFSET) % N;
const owner = code => (code - 1) >> 1;
const isCat = code => (code - 1) % 2 === 1;
const PLAYER = ["Orange", "Blue"];
const CODE_NAME = ["empty", "orange kitten", "orange cat", "blue kitten", "blue cat"];
const $ = id => document.getElementById(id);

const S = { data: null, info: null, t: 0, layer: 6, hover: null };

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

// ---- boards -----------------------------------------------------------------------------------

/** Build an empty 6x6 board in `box`; returns its cell elements. */
function buildBoard(box, interactive) {
  box.replaceChildren();
  const cells = [];
  for (let c = 0; c < N; c++) {
    const d = el("div", "cell" + ((row(c) + col(c)) % 2 ? " alt" : ""));
    if (interactive) {
      d.addEventListener("mouseenter", () => { S.hover = c; renderSide(); renderHover(); });
      d.addEventListener("mouseleave", () => { if (S.hover === c) { S.hover = null; renderHover(); renderSide(); } });
    }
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

/** Fill a board's cells. probs: per cell [5] percentages, or null for the real board. */
function paint(cells, board, probs, last, hover) {
  cells.forEach((d, c) => {
    d.replaceChildren();
    d.classList.toggle("last", c === last);
    d.classList.toggle("hover", c === hover);
    d.classList.remove("wrong", "missed");
    if (!probs) {
      if (board[c]) d.append(piece(board[c]));
      return;
    }
    const pr = probs[c], g = argmax(pr);
    if (g) d.append(piece(g, 0.15 + 0.85 * pr[g] / 100));
    if (g !== board[c]) d.classList.add(board[c] && !g ? "missed" : "wrong");
  });
}

// ---- rendering --------------------------------------------------------------------------------

let realCells, probeCells, miniBoards = [];

function pos() { return S.data.positions[S.t]; }

function lastCell() {
  return S.t > 0 ? tokCell(S.data.moves[S.t - 1]) : -1;
}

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
  const P = pos(), v = P.view, last = lastCell();
  paint(realCells, v.board, null, last, S.hover);
  paint(probeCells, v.board, P.cells[S.layer], last, S.hover);
  poolRow($("pool-real"), null);
  poolRow($("pool-probe"), P.pools[S.layer]);
  $("layer-name").textContent = S.layer === 0 ? "layer 0 (embeddings)" : `layer ${S.layer}`;
  $("t-label").textContent = S.t === 0 ? "start" : `after move ${S.t} of ${S.data.moves.length}`;
  $("l-label").textContent = S.layer;
  $("t").value = S.t;
  $("layer").value = S.layer;

  const wrong = P.cells[S.layer].filter((pr, c) => argmax(pr) !== v.board[c]).length;
  const occ = v.board.filter(Boolean).length;
  const st = $("status");
  let txt;
  if (v.result === -1) txt = `${PLAYER[v.to_move]} to move. `;
  else if (v.result === 2) txt = "Game over: draw. ";
  else txt = `Game over: ${PLAYER[v.result]} wins. `;
  st.textContent = txt + `${occ} pieces on the board; the probe gets ${wrong} of 36 cells wrong at this layer.`;

  const top = $("top");
  top.replaceChildren();
  if (v.result === -1) {
    for (const [tok, p] of P.top) {
      const li = el("li");
      li.append(el("span", `mini p${v.to_move} ${tokKind(tok) ? "cat" : "kitten"}`),
        el("span", "", `${tokKind(tok) ? "cat" : "kitten"} ${cellName(tokCell(tok))}`), el("span", "pct", `${p}%`));
      if (S.t < S.data.moves.length && S.data.moves[S.t] === tok) li.classList.add("played");
      top.append(li);
    }
    $("legal-mass").textContent = P.legal_mass == null ? "" : `${P.legal_mass}% of its probability is on legal moves.`;
  } else {
    $("legal-mass").textContent = "";
  }
  renderMinis();
  renderHover();
  writeHash();
}

function renderSide() {
  realCells.forEach((d, c) => d.classList.toggle("hover", c === S.hover));
  probeCells.forEach((d, c) => d.classList.toggle("hover", c === S.hover));
}

function renderHover() {
  const bars = $("bars");
  bars.replaceChildren();
  const c = S.hover;
  if (c == null) {
    $("cell-name").textContent = "(hover a cell)";
    return;
  }
  const v = pos().view, pr = pos().cells[S.layer][c];
  $("cell-name").textContent = `${cellName(c)}: actually ${CODE_NAME[v.board[c]]}`;
  pr.forEach((p, code) => {
    const r = el("div", "bar" + (code === v.board[c] ? " truth" : ""));
    const sw = code ? el("span", `mini p${owner(code)} ${isCat(code) ? "cat" : "kitten"}`) : el("span", "mini empty");
    const track = el("span", "track");
    const fill = el("span", "fill");
    fill.style.width = `${p}%`;
    if (code) fill.classList.add(`p${owner(code)}`);
    track.append(fill);
    r.append(sw, el("span", "lab", CODE_NAME[code]), track, el("span", "pct", `${p}%`));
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
  const P = pos(), board = P.view.board;
  miniBoards.forEach(({ b, cells, lab }, l) => {
    let wrong = 0;
    cells.forEach((d, c) => {
      const pr = P.cells[l][c], g = argmax(pr);
      d.replaceChildren();
      if (g) d.append(piece(g, 0.15 + 0.85 * pr[g] / 100));
      d.classList.toggle("wrong", g !== board[c]);
      wrong += g !== board[c];
    });
    lab.textContent = `L${l} · ${wrong} wrong`;
    b.classList.toggle("on", l === S.layer);
  });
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
  S.t = t == null ? Math.min(moves.length, 20) : Math.max(0, Math.min(moves.length, t));
  $("tokens").value = moves.join(".");
  renderMain();
}

async function randomGame() {
  const { moves } = await api("/api/random_game", {});
  await loadGame(moves);
}

function step(dt) {
  if (!S.data) return;
  S.t = Math.max(0, Math.min(S.data.moves.length, S.t + dt));
  renderMain();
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
  realCells = buildBoard($("real"), true);
  probeCells = buildBoard($("probe"), true);
  buildMinis();

  $("random").addEventListener("click", randomGame);
  $("load").addEventListener("click", () =>
    loadGame($("tokens").value.split(/[.,\s]+/).filter(Boolean).map(Number)));
  $("prev").addEventListener("click", () => step(-1));
  $("next").addEventListener("click", () => step(1));
  $("t").addEventListener("input", e => { S.t = +e.target.value; renderMain(); });
  $("layer").addEventListener("input", e => setLayer(+e.target.value));
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
    const k = { ArrowLeft: () => step(-1), ArrowRight: () => step(1),
      ArrowUp: () => setLayer(S.layer + 1), ArrowDown: () => setLayer(S.layer - 1) }[e.key];
    if (k) { e.preventDefault(); k(); }
  });

  const h = readHash();
  if (h.layer != null) S.layer = Math.max(0, Math.min(S.info.layers - 1, h.layer));
  if (h.moves.length) await loadGame(h.moves, h.t);
  else await randomGame();
}

init();
