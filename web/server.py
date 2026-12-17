"""A local web app for playing Boop against the project's agents.

    .venv/Scripts/python web/server.py                 # then open http://127.0.0.1:8000
    .venv/Scripts/python web/server.py --port 8080 --model runs/smoke/latest.pt

Opponents: the built-in players from boop/fast.py (random, greedy, lookahead, MCTS) and every
AlphaZero-style network in models/ (plus any --model), at a few search sizes.

The server keeps no game state: the page sends the whole move list with every request and the
server replays it with the fast engine. Standard library only (http.server), no extra packages.

API (JSON):
    GET  /api/agents                     -> list of opponents
    POST /api/state {moves}              -> the position after the moves: {view, traces}
    POST /api/move  {moves, move}        -> the human's move played: {move, trace, view}
    POST /api/move  {moves, agent}       -> the agent's move played:  {move, trace, view, think_ms}
    GET  /api/probe_info                 -> the GPT and probes loaded for the probe viewer (or null)
    POST /api/random_game                -> {moves}: a fresh game of random legal moves
    POST /api/probe {moves}              -> per position: the real board and what the probes read
    POST /api/intervene {moves, t, cell, layers, dir, beta}   (dir: probe / own / mean)
                                         -> the probe readout and next-move distribution at position
                                            t after editing cell's occupancy (erase / fill)

The probe viewer (probe.html) needs a GPT checkpoint (--gpt) and its saved probes
(scripts/gpt_probe_save.py writes probes_rel.pt next to the checkpoint).

A trace lists what a move did, step by step, so the page can animate it: the placed piece, each
push (to a cell, or off the board), the lines that graduated and any automatic graduation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT))

from boop import fast  # noqa: E402
from boop.engine import MAX_MOVES, MOVE_OFFSET, N_CELLS, SIZE, WINDOWS  # noqa: E402

DIRS8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


# ---- positions --------------------------------------------------------------------------------

def replay(moves: list[int]) -> np.ndarray:
    """The fast-engine state after the given move tokens. Raises ValueError on an illegal move."""
    s = fast.new_state()
    buf = np.empty(2 * N_CELLS, np.int64)
    for i, tok in enumerate(moves):
        n = fast.legal_moves(s, buf)
        if int(tok) not in buf[:n]:
            raise ValueError(f"move {i + 1} ({tok}) is not legal")
        fast.play(s, int(tok), MAX_MOVES)
    return s


def legal(s: np.ndarray) -> list[int]:
    buf = np.empty(2 * N_CELLS, np.int64)
    return [int(t) for t in buf[:fast.legal_moves(s, buf)]]


def win_cells(s: np.ndarray) -> list[int]:
    """Cells to highlight at the end of a game: the winning line of cats, or all eight cats."""
    r = int(s[fast.RESULT])
    if r not in (0, 1):
        return []
    cat = 2 + 2 * r
    if fast.WIN_KINDS[s[fast.WIN_KIND]] == "eight_cats":
        return [c for c in range(N_CELLS) if s[c] == cat]
    for w in WINDOWS:
        if all(s[c] == cat for c in w):
            return list(w)
    return []


def view(s: np.ndarray) -> dict:
    return {
        "board": [int(v) for v in s[:N_CELLS]],
        "pools": [[int(s[fast.POOL]), int(s[fast.POOL + 1])], [int(s[fast.POOL + 2]), int(s[fast.POOL + 3])]],
        "to_move": int(s[fast.TO_MOVE]),
        "n_moves": int(s[fast.N_MOVES]),
        "result": int(s[fast.RESULT]),
        "win_kind": fast.WIN_KINDS[s[fast.WIN_KIND]],
        "win_cells": win_cells(s),
        "legal": legal(s),
        "max_moves": MAX_MOVES,
    }


def trace_move(s: np.ndarray, tok: int) -> tuple[np.ndarray, dict | None]:
    """Play tok from s (not modified). Returns the new state and the steps of the move:
    {place: {cell, code}, pushes: [{from, to (None = off the board)}], graduations: [{player,
    cells}], auto: {player, cell} or None}. The steps are recomputed here, following RULES.md,
    and checked against the fast engine's result; the trace is None if they disagree."""
    s2 = s.copy()
    fast.play(s2, tok, MAX_MOVES)
    kind, cell = divmod(tok - MOVE_OFFSET, N_CELLS)
    p, q = int(s[fast.TO_MOVE]), 1 - int(s[fast.TO_MOVE])
    board = [int(v) for v in s[:N_CELLS]]
    board[cell] = 1 + 2 * p + kind
    before = board.copy()
    pushes, off_q = [], 0
    r0, c0 = divmod(cell, SIZE)
    for dr, dc in DIRS8:
        r, c = r0 + dr, c0 + dc
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            continue
        n, v = r * SIZE + c, before[r * SIZE + c]
        if v == 0 or (kind == 0 and (v - 1) % 2 == 1):  # empty, or a kitten can't push a cat
            continue
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < SIZE and 0 <= c2 < SIZE):
            pushes.append({"from": n, "to": None})
            board[n] = 0
            off_q += (v - 1) // 2 == q
        elif before[r2 * SIZE + c2] == 0:
            pushes.append({"from": n, "to": r2 * SIZE + c2})
            board[n] = 0
            board[r2 * SIZE + c2] = v
    after = [int(v) for v in s2[:N_CELLS]]
    removed = [c for c in range(N_CELLS) if board[c] != 0 and after[c] == 0]
    # automatic graduation of the next player's lowest kitten when their pool is empty (RULES.md)
    auto = None
    if s2[fast.RESULT] == fast.ONGOING and not s2[fast.GRAD_OPP]:
        if s[fast.POOL + 2 * q] + s[fast.POOL + 2 * q + 1] + off_q == 0:
            kittens = [c for c in removed if board[c] == 1 + 2 * q]
            if kittens:
                auto = {"player": q, "cell": kittens[0]}
    grads = []
    for who in (p, q):
        cells = [c for c in removed if (board[c] - 1) // 2 == who and not (auto and c == auto["cell"])]
        if cells:
            grads.append({"player": who, "cells": cells})
    for c in removed:
        board[c] = 0
    ok = board == after and all(len(g["cells"]) == 3 for g in grads) and len(grads) == (
        int(s2[fast.GRAD_MOVER]) + int(s2[fast.GRAD_OPP]))
    trace = {"place": {"cell": cell, "code": before[cell]}, "pushes": pushes, "graduations": grads, "auto": auto}
    return s2, trace if ok else None


# ---- agents -----------------------------------------------------------------------------------

@dataclass
class Agent:
    id: str
    name: str
    group: str
    blurb: str
    pick: Callable[[np.ndarray], int]

    def info(self) -> dict:
        return {"id": self.id, "name": self.name, "group": self.group, "blurb": self.blurb}


def builtin(name: str, label: str, group: str, blurb: str) -> Agent:
    pid = fast.player_id(name)
    return Agent(name, label, group, blurb, lambda s: int(fast.choose(s.copy(), pid, MAX_MOVES)))


def network_agents(path: Path) -> list[Agent]:
    from boop.az.net import inference_net, load
    from boop.az.play import choose_moves

    net = inference_net(load(path))
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(path)
    group = f"AlphaZero-style network ({rel})"

    def picker(sims):
        def pick(s):
            return int(choose_moves(net, [s.copy()], sims, slots=1)[0])
        return pick

    out = [Agent(f"{rel}:1", "Network policy, no search", group,
                 "Plays the network's top move straight from its policy (one evaluation per move).", picker(1))]
    for sims, note in ((100, "under 0.3 s a move"), (400, "up to about 1 s a move"), (1600, "2-4 s a move")):
        out.append(Agent(f"{rel}:{sims}", f"Network + {sims} simulations", group,
                         f"PUCT search guided by the network, {sims} simulations per move ({note}).", picker(sims)))
    return out


def make_agents(models: list[Path]) -> list[Agent]:
    h, m = "Heuristics", "MCTS (random rollouts)"
    agents = [
        builtin("random", "Random", h, "Uniformly random legal moves. Elo 0 (the anchor)."),
        builtin("greedy", "Greedy", h, "Wins if it can, never hands you three cats, likes graduating its own "
                                       "lines. Elo about 270."),
        builtin("lookahead", "Lookahead", h, "Greedy, and also avoids moves that let you win next turn. "
                                             "Elo about 750."),
        builtin("mcts400", "MCTS 400", m, "400 simulations a move. Elo about 870."),
        builtin("mcts1600", "MCTS 1600", m, "1600 simulations a move. Elo about 1370."),
        builtin("mcts6400", "MCTS 6400", m, "6400 simulations a move (about 0.5 s). Beat MCTS 1600 182-18."),
    ]
    for path in models:
        agents += network_agents(path)
    return agents


# ---- probe viewer -----------------------------------------------------------------------------

class Prober:
    """A GPT and its per-layer linear probes (relative board and pools), read at every position."""

    def __init__(self, ckpt: Path, probes: Path):
        import torch
        from boop import gpt
        self.torch, self.gpt = torch, gpt
        self.model = gpt.load(str(ckpt)).eval()
        P = torch.load(probes, weights_only=False)
        self.P = {k: P[k].float() for k in ("cell_W", "cell_b", "pool_W", "pool_b", "dir_mean", "dir_probe")
                  if k in P}
        if "dir_mean" in self.P:
            # The part of each cell's mean difference not shared by all 36 cells. The shared part is
            # mostly game stage, and causes most of the side effects (scripts/gpt_intervene_confound.py).
            m = self.P["dir_mean"]
            u = torch.nn.functional.normalize(m.mean(1, keepdim=True), dim=-1)
            self.P["dir_own"] = m - (m * u).sum(-1, keepdim=True) * u
        self.layers = int(P["layers"])
        try:
            rel = ckpt.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(ckpt)
        self.info = {"ckpt": rel, "layers": self.layers, "acc": P["acc"], "edits": "dir_probe" in P}
        self.lock = __import__("threading").Lock()

    def read(self, moves: list[int]) -> dict:
        torch = self.torch
        s, states = fast.new_state(), []
        states.append(s.copy())
        for i, tok in enumerate(moves):
            if tok not in legal(s):
                raise ValueError(f"move {i + 1} ({tok}) is not legal")
            s = s.copy()
            fast.play(s, tok, MAX_MOVES)
            states.append(s.copy())
        x = torch.tensor([[self.gpt.BOS] + list(moves)], dtype=torch.long)
        with self.lock, torch.no_grad():
            logits, resid = self.model(x, return_resid=True)
            R = torch.stack([r[0] for r in resid])                      # (L+1, T, d)
            cell = (torch.einsum("ltd,lkd->ltk", R, self.P["cell_W"]) + self.P["cell_b"][:, None])
            cell = cell.view(self.layers, -1, N_CELLS, 5).softmax(-1)    # relative classes
            pool = (torch.einsum("ltd,lkd->ltk", R, self.P["pool_W"]) + self.P["pool_b"][:, None])
            pool = pool.view(self.layers, -1, 4, 9).softmax(-1)
            nxt = logits[0].softmax(-1)                                  # (T, vocab)
        positions = []
        for t, st in enumerate(states):
            m = int(st[fast.TO_MOVE])
            # relative (empty, my kit, my cat, their kit, their cat) -> piece codes 0..4
            order = [0, 1, 2, 3, 4] if m == 0 else [0, 3, 4, 1, 2]
            c = cell[:, t][..., order]                                   # (L+1, 36, 5) by code
            pl = pool[:, t] if m == 0 else pool[:, t][:, [2, 3, 0, 1]]   # p0 kit, p0 cat, p1 kit, p1 cat
            pv, pp = pl.max(-1)
            lg = legal(st)
            nt = nxt[t]
            top = torch.topk(nt[MOVE_OFFSET:MOVE_OFFSET + 2 * N_CELLS], 5)
            v = view(st)
            v.pop("legal")
            positions.append({
                "view": v,
                "cells": (c * 100).round().int().tolist(),             # [layer][cell][code] in %
                # [layer][player][kind] -> [count, confidence %]
                "pools": [[[[int(pp[l, 2 * p + k]), round(float(pv[l, 2 * p + k]) * 100)] for k in (0, 1)]
                           for p in (0, 1)] for l in range(self.layers)],
                "top": [[int(i) + MOVE_OFFSET, round(float(p) * 100, 1)] for p, i in zip(top.values, top.indices)],
                "legal_mass": round(float(nt[lg].sum()) * 100, 1) if lg else None,
            })
        return {"moves": moves, "positions": positions}

    def _readout(self, R: "torch.Tensor", m: int) -> tuple[list, list]:
        """Probe readout of residual rows R (L+1, d) for one position, mover m: cells
        [layer][cell][code] in % and pools [layer][player][kind] -> [count, %]."""
        einsum = self.torch.einsum
        cell = einsum("ld,lkd->lk", R, self.P["cell_W"]) + self.P["cell_b"]
        cell = cell.view(self.layers, N_CELLS, 5).softmax(-1)[..., [0, 1, 2, 3, 4] if m == 0 else [0, 3, 4, 1, 2]]
        pool = (einsum("ld,lkd->lk", R, self.P["pool_W"]) + self.P["pool_b"]).view(self.layers, 4, 9).softmax(-1)
        if m == 1:
            pool = pool[:, [2, 3, 0, 1]]
        pv, pp = pool.max(-1)
        return ((cell * 100).round().int().tolist(),
                [[[[int(pp[l, 2 * p + k]), round(float(pv[l, 2 * p + k]) * 100)] for k in (0, 1)]
                  for p in (0, 1)] for l in range(self.layers)])

    def intervene(self, body: dict) -> dict:
        """Edit the residual at position t along cell c's occupancy direction, after each listed
        layer (erase if c is occupied, fill if empty), and read the probes and the next-move
        distribution from the edited run. beta = 1 moves the class-mean gap (see gpt_intervene.py)."""
        torch = self.torch
        moves = [int(x) for x in body["moves"]]
        t, c = int(body["t"]), int(body["cell"])
        beta = float(body.get("beta", 1.0))
        kind = body.get("dir", "probe")
        layers = sorted({int(x) for x in body.get("layers", [5])})
        if not (0 <= t <= len(moves)) or not (0 <= c < N_CELLS):
            raise ValueError("bad position or cell")
        if kind not in ("probe", "mean", "own") or not layers or not all(0 <= la < self.layers for la in layers):
            raise ValueError("bad direction or layers")
        if f"dir_{kind}" not in self.P:
            raise ValueError("these probes have no edit directions: rerun scripts/gpt_probe_save.py")
        s = fast.new_state()
        for tok in moves[:t]:
            fast.play(s, tok, MAX_MOVES)
        m = int(s[fast.TO_MOVE])
        sign = -1.0 if s[c] else 1.0
        D = self.P[f"dir_{kind}"]
        x_in = torch.tensor([[self.gpt.BOS] + moves[:t]], dtype=torch.long)
        with self.lock, torch.no_grad():
            logits, resid = self.model(x_in, return_resid=True)
            L0 = layers[0]
            x = resid[L0].clone()
            edited = [r[0, t] for r in resid[:L0]]
            for la in range(L0, self.layers):
                if la > L0:
                    x = self.model.blocks[la - 1](x)
                if la in layers:
                    x[0, t] += sign * beta * D[la, c]
                edited.append(x[0, t].clone())
            new_logits = self.model.head(self.model.ln(x))[0, t]
            cells, pools = self._readout(torch.stack(edited), m)
            p0, p1 = logits[0, t].softmax(-1), new_logits.softmax(-1)
        lg = legal(s)
        n_cells = len({(tok - MOVE_OFFSET) % N_CELLS for tok in lg})
        kinds = [k for k in (0, 1) if s[fast.POOL + 2 * m + k] > 0]
        target = [MOVE_OFFSET + k * N_CELLS + c for k in kinds]

        def stats(p):
            typical = float(p[lg].sum()) / n_cells if n_cells else 0.0
            pt = float(p[target].sum()) if target else 0.0
            return pt, (round(100 * pt / typical, 1) if typical else None)

        (pt0, r0), (pt1, r1) = stats(p0), stats(p1)
        mask = torch.ones_like(p0, dtype=torch.bool)
        mask[target] = False
        q0, q1 = p0[mask] / p0[mask].sum(), p1[mask] / p1[mask].sum()
        top = torch.topk(p1[MOVE_OFFSET:MOVE_OFFSET + 2 * N_CELLS], 5)
        return {
            "t": t, "cell": c, "op": "erase" if sign < 0 else "fill", "layers": layers, "dir": kind, "beta": beta,
            "cells": cells, "pools": pools,
            "top": [[int(i) + MOVE_OFFSET, round(float(p) * 100, 1)] for p, i in zip(top.values, top.indices)],
            "legal_mass": round(float(p1[lg].sum()) * 100, 1) if lg else None,
            "target_kinds": kinds,
            "target_before": r0, "target_after": r1,
            "others_moved": round(float((q0 - q1).abs().sum()) * 50, 1),
        }


def random_game() -> dict:
    pid, s, moves = fast.player_id("random"), fast.new_state(), []
    while s[fast.RESULT] == fast.ONGOING:
        tok = int(fast.choose(s.copy(), pid, MAX_MOVES))
        fast.play(s, tok, MAX_MOVES)
        moves.append(tok)
    return {"moves": moves}


# ---- HTTP -------------------------------------------------------------------------------------

STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


def _worker_init():
    # Searches one position at a time: one thread each for torch and Numba's parallel loops is
    # about 3x faster than the defaults. These settings are per thread, hence the worker thread.
    import numba
    import torch
    torch.set_num_threads(1)
    numba.set_num_threads(1)


class App:
    def __init__(self, agents: list[Agent], prober: Prober | None = None):
        self.prober = prober
        self.agents = {a.id: a for a in agents}
        self.order = [a.id for a in agents]
        # every agent move runs on this one thread, so searches never overlap
        self.worker = ThreadPoolExecutor(1, initializer=_worker_init)

    def pick(self, agent: Agent, s: np.ndarray) -> int:
        return self.worker.submit(agent.pick, s).result()

    def agent_list(self) -> list[dict]:
        return [self.agents[i].info() for i in self.order]

    def state(self, body: dict) -> dict:
        s, traces = fast.new_state(), []
        for i, tok in enumerate(self._moves(body)):
            if tok not in legal(s):
                raise ValueError(f"move {i + 1} ({tok}) is not legal")
            s, trace = trace_move(s, tok)
            traces.append(trace)
        return {"view": view(s), "traces": traces}

    def move(self, body: dict) -> dict:
        s = replay(self._moves(body))
        if s[fast.RESULT] != fast.ONGOING:
            raise ValueError("the game is over")
        think_ms = None
        if body.get("move") is not None:
            tok = int(body["move"])
            if tok not in legal(s):
                raise ValueError(f"move {tok} is not legal here")
        else:
            agent = self.agents.get(body.get("agent"))
            if agent is None:
                raise ValueError(f"unknown agent {body.get('agent')!r}")
            t0 = time.perf_counter()
            tok = self.pick(agent, s)
            think_ms = round((time.perf_counter() - t0) * 1000)
        s2, trace = trace_move(s, tok)
        return {"move": tok, "trace": trace, "view": view(s2), "think_ms": think_ms}

    def intervene(self, body: dict) -> dict:
        if self.prober is None:
            raise ValueError("no GPT probes loaded (start the server with --gpt)")
        return self.prober.intervene(body)

    def probe(self, body: dict) -> dict:
        if self.prober is None:
            raise ValueError("no GPT probes loaded (start the server with --gpt)")
        return self.prober.read(self._moves(body))

    @staticmethod
    def _moves(body: dict) -> list[int]:
        moves = body.get("moves", [])
        if not isinstance(moves, list) or not all(isinstance(t, int) for t in moves):
            raise ValueError("moves must be a list of move tokens")
        return moves


def handler_for(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter than the default: errors only
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path == "/api/agents":
                return self._json(200, {"agents": app.agent_list()})
            if path == "/api/probe_info":
                return self._json(200, app.prober.info if app.prober else None)
            name = "index.html" if path == "/" else path.lstrip("/")
            f = (STATIC / name).resolve()
            if f.parent != STATIC or f.suffix not in STATIC_TYPES or not f.is_file():
                return self._json(404, {"error": "not found"})
            self._send(200, f.read_bytes(), STATIC_TYPES[f.suffix])

        do_HEAD = do_GET

        def do_POST(self):
            routes = {"/api/state": app.state, "/api/move": app.move, "/api/probe": app.probe,
                      "/api/intervene": app.intervene,
                      "/api/random_game": lambda body: random_game()}
            fn = routes.get(self.path)
            if fn is None:
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                self._json(200, fn(body))
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", action="append", default=[],
                    help="a network checkpoint (.pt) to add as an opponent; models/*.pt are always included")
    ap.add_argument("--gpt", default="runs/gpt_r12x512_c/final.pt",
                    help="GPT checkpoint for the probe viewer (needs probes_rel.pt beside it)")
    ap.add_argument("--probes", default=None, help="saved probes (default: probes_rel.pt next to --gpt)")
    a = ap.parse_args()

    models = sorted((ROOT / "models").glob("*.pt")) + [Path(m) for m in a.model]
    t0 = time.time()
    print("loading agents and compiling...", flush=True)
    prober = None
    gpt_path = ROOT / a.gpt
    probes = Path(a.probes) if a.probes else gpt_path.with_name("probes_rel.pt")
    if gpt_path.is_file() and probes.is_file():
        prober = Prober(gpt_path, probes)
        print(f"probe viewer: {prober.info['ckpt']} with {probes.name}", flush=True)
    else:
        print(f"probe viewer off: need {gpt_path} and {probes}", flush=True)
    app = App(make_agents(models), prober)
    s = fast.new_state()
    for agent in app.agents.values():  # warm up: Numba compilation (cached on disk), network tracing
        if not agent.id.endswith(":1600"):
            app.pick(agent, s)
    trace_move(s, MOVE_OFFSET)
    print(f"{len(app.agents)} opponents ready in {time.time() - t0:.1f}s", flush=True)

    server = ThreadingHTTPServer((a.host, a.port), handler_for(app))
    print(f"play at http://{a.host}:{a.port}  (Ctrl+C to stop)", flush=True)
    if prober:
        print(f"probe viewer at http://{a.host}:{a.port}/probe.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
