"""The web app's move traces (web/server.py), which the page uses to animate moves."""
import importlib.util
import sys
from pathlib import Path

import pytest

from boop import fast
from boop.engine import MAX_MOVES, N_CELLS

_spec = importlib.util.spec_from_file_location("web_server", Path(__file__).resolve().parents[1] / "web" / "server.py")
server = importlib.util.module_from_spec(_spec)
sys.modules["web_server"] = server
_spec.loader.exec_module(server)


def apply_trace(board, trace):
    """Rebuild the board after a move from its trace alone, the way the page animates it."""
    b = list(board)
    b[trace["place"]["cell"]] = trace["place"]["code"]
    moved = {p["from"]: b[p["from"]] for p in trace["pushes"]}
    for p in trace["pushes"]:
        b[p["from"]] = 0
    for p in trace["pushes"]:
        if p["to"] is not None:
            b[p["to"]] = moved[p["from"]]
    for g in trace["graduations"]:
        for c in g["cells"]:
            b[c] = 0
    if trace["auto"]:
        b[trace["auto"]["cell"]] = 0
    return b


@pytest.mark.parametrize("players", [(fast.RANDOM, fast.RANDOM), (fast.LOOKAHEAD, fast.LOOKAHEAD)])
def test_traces_rebuild_every_board(players):
    moves, length, _ = fast.generate(*players, 300, 7, MAX_MOVES)
    seen = {"push": 0, "off": 0, "grad": 0, "auto": 0}
    for g in range(len(length)):
        s = fast.new_state()
        for tok in moves[g, :length[g]]:
            s2, trace = server.trace_move(s, int(tok))
            assert trace is not None
            assert apply_trace(s[:N_CELLS], trace) == [int(v) for v in s2[:N_CELLS]]
            seen["push"] += len(trace["pushes"])
            seen["off"] += sum(p["to"] is None for p in trace["pushes"])
            seen["grad"] += len(trace["graduations"])
            seen["auto"] += trace["auto"] is not None
            s = s2
    assert all(seen.values()), seen  # every kind of step happened at least once


def test_replay_and_view():
    moves, length, result = fast.generate(fast.RANDOM, fast.RANDOM, 1, 3, MAX_MOVES)
    tokens = [int(t) for t in moves[0, :length[0]]]
    v = server.view(server.replay(tokens))
    assert v["result"] == result[0] and v["legal"] == []
    assert v["win_cells"]
    with pytest.raises(ValueError):
        server.replay(tokens[:1] + tokens[:1])  # the same cell twice


def test_api_moves():
    app = server.App([server.builtin("lookahead", "Lookahead", "h", "")])
    out = app.move({"moves": [], "move": 2 + 14})
    assert out["move"] == 16 and out["view"]["board"][14] == 1 and out["view"]["to_move"] == 1
    out = app.move({"moves": [16], "agent": "lookahead"})
    assert out["move"] in server.legal(server.replay([16]))
    with pytest.raises(ValueError):
        app.move({"moves": [16], "move": 16})
    with pytest.raises(ValueError):
        app.move({"moves": [], "agent": "nobody"})
    out = app.state({"moves": [16, 20]})
    assert len(out["traces"]) == 2 and out["view"]["n_moves"] == 2
    with pytest.raises(ValueError):
        app.state({"moves": [16, 16]})
