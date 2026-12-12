"""A small GPT over Boop move tokens, plus data helpers.

Sequence for one game: BOS, move tokens (2..73), end token (WIN / LOSS / DRAW, from the point of
view of the player who made the last move), then PAD. Tokens are defined in RULES.md.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

from . import fast

PAD, BOS, WIN, LOSS, DRAW = 0, 1, 74, 75, 76
VOCAB = 77
MAX_SEQ = 203  # BOS + 200 moves + end token, rounded up


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, layers=8, d=256, heads=8):
        super().__init__()
        self.config = dict(layers=layers, d=d, heads=heads)
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(MAX_SEQ, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, VOCAB, bias=False)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style scaled init for residual projections
            for lin in (b.proj, b.out):
                nn.init.normal_(lin.weight, std=0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, return_resid=False):
        """Logits (B, T, VOCAB). With return_resid, also the residual stream after the embedding
        and after each block: a list of layers + 1 tensors (B, T, d)."""
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        resid = [x]
        for b in self.blocks:
            x = b(x)
            resid.append(x)
        logits = self.head(self.ln(x))
        return (logits, resid) if return_resid else logits


def save(model, path, **extra):
    import os
    tmp = str(path) + ".tmp"
    torch.save({"config": model.config, "state": model.state_dict(), **extra}, tmp)
    os.replace(tmp, path)


def load(path, with_extra=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GPT(**ck["config"])
    m.load_state_dict(ck["state"])
    m.eval()
    return (m, ck) if with_extra else m


def load_games(path):
    """Game dataset (az_generate.py format) -> (seqs uint8 (N, L), length int64 (N,)), where
    seqs[i, :length[i] + 2] = BOS, moves..., end token and the rest is PAD."""
    z = np.load(path)
    moves, length, result = z["moves"], z["length"].astype(np.int64), z["result"].astype(np.int64)
    n, w = moves.shape
    seqs = np.zeros((n, w + 2), dtype=np.uint8)
    seqs[:, 0] = BOS
    seqs[:, 1:w + 1] = moves
    last_mover = (length - 1) % 2
    end = np.where(result == 2, DRAW, np.where(result == last_mover, WIN, LOSS))
    seqs[np.arange(n), length + 1] = end
    return seqs, length


@njit(cache=True)
def legal_masks(seqs, length):
    """mask[i, t, tok] = tok is legal after the first t moves of game i (t = 0..length).
    At t = length (game over) the only 'legal' token is the game's end token."""
    n, w = seqs.shape
    out = np.zeros((n, w - 1, VOCAB), dtype=np.bool_)
    buf = np.zeros(72, dtype=np.int64)
    for i in range(n):
        s = fast.new_state()
        for t in range(length[i] + 1):
            if t == length[i]:
                out[i, t, seqs[i, t + 1]] = True
                break
            k = fast.legal_moves(s, buf)
            for j in range(k):
                out[i, t, buf[j]] = True
            fast.play(s, seqs[i, t + 1], 200)
    return out
