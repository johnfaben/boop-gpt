"""Policy + value network for the AlphaZero-style player.

Input: 9 planes on the 6x6 board, from the point of view of the player to move (see
search.encode): my kittens, my cats, their kittens, their cats, then the four pool counts / 8 as
constant planes, then a plane of ones (so the convolutions can see the board edge).

Outputs: 72 policy logits, indexed like move tokens minus MOVE_OFFSET (kind * 36 + cell), and a
value in [-1, 1] for the player to move.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .search import N_PLANES


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(x + self.bn2(self.conv2(y)))


class BoopNet(nn.Module):
    def __init__(self, blocks: int = 4, channels: int = 32):
        super().__init__()
        self.config = {"blocks": blocks, "channels": channels}
        c = channels
        self.stem = nn.Conv2d(N_PLANES, c, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c)
        self.blocks = nn.ModuleList(ResBlock(c) for _ in range(blocks))
        # policy: one 1x1 conv to 2 planes (kitten, cat), flattened to kind * 36 + cell
        self.policy = nn.Conv2d(c, 2, 1)
        # value: 1x1 conv to 2 planes, then two fully connected layers
        self.value_conv = nn.Conv2d(c, 2, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(2)
        self.value_fc1 = nn.Linear(72, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """x: (B, 9, 6, 6). Returns (logits (B, 72), value (B,))."""
        x = F.relu(self.stem_bn(self.stem(x)))
        for b in self.blocks:
            x = b(x)
        logits = self.policy(x).flatten(1)
        v = F.relu(self.value_bn(self.value_conv(x))).flatten(1)
        v = torch.tanh(self.value_fc2(F.relu(self.value_fc1(v)))).squeeze(1)
        return logits, v


def inference_net(net: nn.Module) -> nn.Module:
    """A TorchScript copy of net for fast CPU inference (BatchNorm folded into the convolutions;
    about 30% faster on a laptop CPU). Falls back to net itself if tracing fails."""
    if not isinstance(net, BoopNet):
        return net
    net.eval()
    try:
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return torch.jit.optimize_for_inference(torch.jit.trace(net, torch.zeros(8, N_PLANES, 6, 6)))
    except Exception:  # pragma: no cover
        return net


def save(net: BoopNet, path, **extra) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"config": net.config, "state_dict": net.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load(path, with_extra: bool = False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = BoopNet(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return (net, ck) if with_extra else net
