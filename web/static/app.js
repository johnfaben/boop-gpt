"use strict";

// Move tokens, piece codes and cells follow RULES.md and boop/engine.py:
// token = 2 + kind * 36 + cell (kind 0 kitten, 1 cat); code = 1 + 2 * player + kind; cell = row * 6 + col.
const SIZE = 6, N = 36, OFFSET = 2;
const DIRS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
const row = c => Math.floor(c / SIZE);
const col = c => c % SIZE;
const owner = code => (code - 1) >> 1;
const isCat = code => (code - 1) % 2 === 1;
const tokKind = tok => Math.floor((tok - OFFSET) / N);
const tokCell = tok => (tok - OFFSET) % N;
const cellName = c => "abcdef"[col(c)] + (SIZE - row(c));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const T_MOVE = reduced ? 0 : 280;
const $ = id => document.getElementById(id);

const S = {
  agents: [],
  agent: null,      // opponent id
  human: 0,         // the player you are: 0 moves first
  moves: [],        // move tokens so far
  log: [],          // per move: {tok, trace, by, think_ms}
  view: null,       // the server's view of the current position
  kind: 0,          // the piece type you will place
  busy: false,      // a request or an animation is under way
  thinking: false,  // the opponent is choosing a move
  game: 0,          // bumped on every new game / undo, so stale replies are dropped
  hover: null,      // cell under the mouse
  error: null,
};
const pieceEls = new Map(); // cell -> piece element
let ghost = null;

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

const agentName = () => (S.agents.find(a => a.id === S.agent) || { name: S.agent }).name;
const humanTurn = () => S.view && S.view.result === -1 && S.view.to_move === S.human;

// ---- pieces ---------------------------------------------------------------------------------

function setPos(e, r, c) {
  e.style.setProperty("--r", r);
  e.style.setProperty("--c", c);
}

function makePiece(code, cell) {
  const e = el("div", `piece p${owner(code)} ${isCat(code) ? "cat" : "kitten"}`);
  e.dataset.code = code;
  e.append(el("i"));
  setPos(e, row(cell), col(cell));
  $("pieces").append(e);
  return e;
}

/** Make the piece elements match the board (fresh: rebuild them all). */
function renderPieces(board, fresh = false) {
  if (fresh) {
    $("pieces").replaceChildren();
    pieceEls.clear();
    ghost = null;
  }
  for (const [cell, e] of [...pieceEls]) {
    if (board[cell] !== +e.dataset.code) {
      e.remove();
      pieceEls.delete(cell);
    }
  }
  board.forEach((code, cell) => {
    if (code && !pieceEls.has(cell)) pieceEls.set(cell, makePiece(code, cell));
  });
  const win = new Set(S.view ? S.view.win_cells : []);
  for (const [cell, e] of pieceEls) {
    e.classList.remove("grad", "gone", "enter");
    e.classList.toggle("win", win.has(cell));
  }
}

/** Play out a move's trace on the board: placement, pushes, graduations, automatic graduation. */
async function animate(tr, game) {
  const live = () => game === S.game;
  const placed = makePiece(tr.place.code, tr.place.cell);
  placed.classList.add("enter");
  pieceEls.set(tr.place.cell, placed);
  placed.getBoundingClientRect(); // so the scale-in transition runs
  placed.classList.remove("enter");
  await sleep(200);
  if (!live()) return;

  if (tr.pushes.length) {
    const r0 = row(tr.place.cell), c0 = col(tr.place.cell);
    const moving = tr.pushes.map(p => ({ p, e: pieceEls.get(p.from) }));
    moving.forEach(({ p }) => pieceEls.delete(p.from));
    for (const { p, e } of moving) {
      if (!e) continue;
      if (p.to === null) { // off the board: slide out and fade
        const r = row(p.from), c = col(p.from);
        setPos(e, r + Math.sign(r - r0), c + Math.sign(c - c0));
        e.classList.add("gone");
        setTimeout(() => e.remove(), T_MOVE + 60);
      } else {
        setPos(e, row(p.to), col(p.to));
        pieceEls.set(p.to, e);
      }
    }
    await sleep(T_MOVE + 40);
    if (!live()) return;
  }

  const removals = tr.graduations.map(g => g.cells);
  if (tr.auto) removals.push([tr.auto.cell]);
  for (const cells of removals) {
    const els = cells.map(c => pieceEls.get(c)).filter(Boolean);
    els.forEach(e => e.classList.add("grad"));
    await sleep(reduced ? 0 : 480);
    if (!live()) return;
    els.forEach(e => e.classList.add("gone"));
    cells.forEach(c => pieceEls.delete(c));
    await sleep(T_MOVE);
    els.forEach(e => e.remove());
    if (!live()) return;
  }
}

// ---- hover preview: what would move if you placed here -------------------------------------

function showPreview() {
  clearPreview();
  const c = S.hover, v = S.view;
  if (c === null || S.busy || !humanTurn() || !v.legal.includes(OFFSET + S.kind * N + c)) return;
  const code = 1 + 2 * S.human + S.kind;
  ghost = makePiece(code, c);
  ghost.classList.add("ghost");
  const board = v.board.slice();
  board[c] = code;
  for (const [dr, dc] of DIRS) {
    const r = row(c) + dr, cc = col(c) + dc;
    if (r < 0 || r >= SIZE || cc < 0 || cc >= SIZE) continue;
    const n = r * SIZE + cc;
    if (!board[n] || (S.kind === 0 && isCat(board[n]))) continue; // a kitten can't push a cat
    const r2 = r + dr, c2 = cc + dc;
    const off = r2 < 0 || r2 >= SIZE || c2 < 0 || c2 >= SIZE;
    if (!off && board[r2 * SIZE + c2]) continue; // blocked: no chain pushes
    const e = pieceEls.get(n);
    if (!e) continue;
    e.style.setProperty("--dx", dc * 0.28);
    e.style.setProperty("--dy", dr * 0.28);
    e.classList.add(off ? "falling" : "nudge");
  }
}

function clearPreview() {
  if (ghost) ghost.remove();
  ghost = null;
  for (const e of pieceEls.values()) {
    e.classList.remove("nudge", "falling");
    e.style.removeProperty("--dx");
    e.style.removeProperty("--dy");
  }
}

// ---- rendering ------------------------------------------------------------------------------

function buildCells() {
  const cells = $("cells");
  for (let c = 0; c < N; c++) {
    const d = el("div", "cell" + ((row(c) + col(c)) % 2 ? " alt" : ""));
    d.addEventListener("click", () => humanMove(c));
    d.addEventListener("mouseenter", () => { S.hover = c; showPreview(); });
    d.addEventListener("mouseleave", () => { if (S.hover === c) { S.hover = null; clearPreview(); } });
    cells.append(d);
  }
}

function renderCells() {
  const v = S.view;
  const canPlay = !S.busy && humanTurn();
  const last = S.moves.length ? tokCell(S.moves[S.moves.length - 1]) : -1;
  [...$("cells").children].forEach((d, c) => {
    d.classList.toggle("playable", canPlay && v.legal.includes(OFFSET + S.kind * N + c));
    d.classList.toggle("last", c === last);
  });
}

function poolNode(p, mine) {
  const v = S.view;
  const box = document.createDocumentFragment();
  const who = el("div", "who");
  who.append(el("span", `dot p${p}`), el("span", "name", mine ? "You" : agentName()));
  if (v.result === -1 && v.to_move === p) who.append(el("span", "turn", mine ? "to move" : S.thinking ? "thinking" : "to move"));
  box.append(who);
  for (const kind of [0, 1]) {
    const n = v.pools[p][kind];
    const s = el(mine ? "button" : "div", "stock");
    s.append(el("span", `mini p${p} ${kind ? "cat" : "kitten"}`), el("span", "count", n),
      el("span", "label", kind ? (n === 1 ? "cat" : "cats") : (n === 1 ? "kitten" : "kittens")));
    if (mine) {
      s.title = kind ? "Place a cat (C)" : "Place a kitten (K)";
      s.disabled = n === 0;
      s.classList.toggle("selected", S.kind === kind && n > 0);
      s.addEventListener("click", () => setKind(kind));
    }
    box.append(s);
  }
  return box;
}

function renderPools() {
  $("pool-them").replaceChildren(poolNode(1 - S.human, false));
  $("pool-you").replaceChildren(poolNode(S.human, true));
}

function fmtTime(ms) {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function resultText(v) {
  if (v.result === 2) return `Draw: no winner after ${v.max_moves} moves.`;
  const youWon = v.result === S.human;
  const winner = youWon ? "You win" : `${agentName()} wins`;
  if (v.win_kind === "three_cats") return `${winner}: three cats in a row.`;
  if (v.win_kind === "eight_cats") return `${winner}: all eight pieces on the board are cats.`;
  if (v.win_kind === "opp_three_cats") {
    return youWon ? `${winner}: ${agentName()}'s boop lined up three of your cats.`
      : `${winner}: your boop lined up three of its cats.`;
  }
  return `${winner}.`;
}

function renderStatus() {
  const st = $("status"), v = S.view;
  st.className = "status";
  if (S.error) {
    st.textContent = `Error: ${S.error}`;
    return;
  }
  if (!v) {
    st.textContent = "Loading...";
    return;
  }
  if (v.result !== -1) {
    st.classList.add("over");
    st.textContent = resultText(v);
    return;
  }
  if (S.thinking) {
    st.replaceChildren(el("span", "thinking", `${agentName()} is thinking`));
    return;
  }
  if (v.to_move !== S.human) {
    st.textContent = "";
    return;
  }
  const last = S.log[S.log.length - 1];
  let text = "Your move.";
  if (last && (S.moves.length - 1) % 2 !== S.human) {
    const kind = tokKind(last.tok) ? "a cat" : "a kitten";
    const time = last.think_ms != null ? ` (${fmtTime(last.think_ms)})` : "";
    const where = `${kind} on ${cellName(tokCell(last.tok))}`;
    // after a reload or undo, who played the move isn't known: the opponent may have changed since
    text = last.by ? `${last.by} placed ${where}${time}. Your move.` : `Last move: ${where}. Your move.`;
  }
  st.textContent = text;
}

function renderMoves() {
  const list = $("moves");
  if (!S.log.length) {
    list.replaceChildren(el("li", "empty", "No moves yet."));
    return;
  }
  const items = [];
  S.log.forEach((m, i) => {
    if (i % 2 === 0) items.push(el("li", "n", `${i / 2 + 1}.`));
    const p = i % 2;
    const li = el("li", "m");
    li.title = `token ${m.tok}`;
    li.append(el("span", `mini p${p} ${tokKind(m.tok) ? "cat" : "kitten"}`), el("span", null, cellName(tokCell(m.tok))));
    for (const g of (m.trace ? m.trace.graduations : [])) {
      const star = el("span", "tag", "★");
      star.style.color = `var(--p${g.player})`;
      star.title = g.player === p ? "graduated three pieces" : "graduated three of the opponent's pieces";
      li.append(star);
    }
    items.push(li);
  });
  if (S.log.length % 2) items.push(el("li"));
  list.replaceChildren(...items);
  list.scrollTop = list.scrollHeight;
}

function render() {
  if (S.view && humanTurn() && S.view.pools[S.human][S.kind] === 0) S.kind = 1 - S.kind;
  if (S.view) {
    renderCells();
    renderPools();
  }
  renderStatus();
  renderMoves();
  document.querySelectorAll("#side button").forEach(b => b.classList.toggle("on", +b.dataset.side === S.human));
  $("undo").disabled = !S.moves.some((_, i) => i % 2 === S.human);
  const a = S.agents.find(x => x.id === S.agent);
  $("blurb").textContent = a ? a.blurb : "";
}

// ---- game flow ------------------------------------------------------------------------------

function writeHash() {
  const h = `side=${S.human}&agent=${encodeURIComponent(S.agent)}&moves=${S.moves.join(".")}`;
  history.replaceState(null, "", "#" + h);
  $("probe-link").href = `probe.html#moves=${S.moves.join(".")}&t=${S.moves.length}`;
}

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return {
    side: p.get("side"),
    agent: p.get("agent"),
    moves: (p.get("moves") || "").split(".").filter(Boolean).map(Number),
  };
}

/** Show the position after `moves` (no animation), then let the opponent move if it is its turn. */
async function load(moves) {
  const game = ++S.game;
  S.busy = true;
  S.thinking = false;
  S.error = null;
  let out;
  try {
    out = await api("/api/state", { moves });
  } catch (e) {
    if (game !== S.game) return;
    S.busy = false;
    if (moves.length) return load([]); // e.g. a stale link: start afresh
    S.error = e.message;
    return render();
  }
  if (game !== S.game) return;
  S.moves = moves.slice();
  S.log = out.traces.map((trace, i) => ({ tok: moves[i], trace, by: null, think_ms: null }));
  S.view = out.view;
  clearPreview();
  renderPieces(S.view.board, true);
  writeHash();
  S.busy = false;
  render();
  maybeAgentTurn();
}

async function applyMove(out, game, by) {
  S.moves.push(out.move);
  S.log.push({ tok: out.move, trace: out.trace, by, think_ms: out.think_ms });
  renderCells();
  renderMoves();
  if (out.trace && !reduced) await animate(out.trace, game);
  if (game !== S.game) return;
  S.view = out.view;
  renderPieces(out.view.board);
  writeHash();
}

async function humanMove(cell) {
  if (S.busy || !humanTurn()) return;
  const tok = OFFSET + S.kind * N + cell;
  if (!S.view.legal.includes(tok)) return;
  const game = S.game;
  S.busy = true;
  clearPreview();
  try {
    const out = await api("/api/move", { moves: S.moves, move: tok });
    if (game !== S.game) return;
    await applyMove(out, game, "You");
  } catch (e) {
    if (game !== S.game) return;
    S.error = e.message;
  }
  if (game !== S.game) return;
  S.busy = false;
  render();
  maybeAgentTurn();
}

async function maybeAgentTurn() {
  const v = S.view;
  if (S.busy || !v || v.result !== -1 || v.to_move === S.human) return;
  const game = S.game, by = agentName();
  S.busy = S.thinking = true;
  render();
  try {
    const [out] = await Promise.all([
      api("/api/move", { moves: S.moves, agent: S.agent }),
      sleep(reduced ? 0 : 350), // so that even an instant reply reads as a turn
    ]);
    if (game !== S.game) return;
    S.thinking = false;
    renderPools();
    renderStatus();
    await applyMove(out, game, by);
  } catch (e) {
    if (game !== S.game) return;
    S.error = e.message;
  }
  if (game !== S.game) return;
  S.busy = S.thinking = false;
  render();
  if (S.hover !== null) showPreview();
}

function undo() {
  const m = S.moves.slice();
  while (m.length && (m.length - 1) % 2 !== S.human) m.pop(); // the opponent's replies
  if (!m.length) return;
  m.pop(); // your last move
  load(m);
}

function setKind(kind) {
  if (!S.view || S.view.pools[S.human][kind] === 0) return;
  S.kind = kind;
  renderPools();
  renderCells();
  if (S.hover !== null) showPreview();
}

async function init() {
  buildCells();
  render();
  let agents;
  try {
    ({ agents } = await api("/api/agents"));
  } catch (e) {
    S.error = `can't reach the server (${e.message})`;
    return render();
  }
  S.agents = agents;
  const sel = $("agent");
  const groups = new Map();
  for (const a of agents) {
    if (!groups.has(a.group)) {
      const g = el("optgroup");
      g.label = a.group;
      groups.set(a.group, g);
      sel.append(g);
    }
    groups.get(a.group).append(new Option(a.name, a.id));
  }
  const h = readHash();
  const fallback = (agents.find(a => a.id.endsWith(":100")) || agents.find(a => a.id === "mcts1600") || agents[0]).id;
  S.agent = agents.some(a => a.id === h.agent) ? h.agent : fallback;
  S.human = h.side === "1" ? 1 : 0;
  sel.value = S.agent;

  sel.addEventListener("change", () => {
    S.agent = sel.value;
    writeHash();
    render();
    maybeAgentTurn();
  });
  document.querySelectorAll("#side button").forEach(b => b.addEventListener("click", () => {
    S.human = +b.dataset.side;
    load([]);
  }));
  $("new").addEventListener("click", () => load([]));
  $("undo").addEventListener("click", undo);
  $("copy").addEventListener("click", async () => {
    await navigator.clipboard.writeText(JSON.stringify(S.moves));
    $("copy").textContent = "Copied";
    setTimeout(() => { $("copy").textContent = "Copy tokens"; }, 1200);
  });
  document.addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("select, input, textarea")) return;
    const k = e.key.toLowerCase();
    if (k === "k") setKind(0);
    else if (k === "c") setKind(1);
    else if (k === "u") undo();
  });
  load(h.moves);
}

init();
