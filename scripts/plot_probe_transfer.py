"""Draw docs/probe_transfer.png from the output of gpt_probe_transfer.py."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "runs/gpt_r8x512_c/probe_transfer.json"))
cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#86b6ef", "#2a78d6", "#0d366b"])
whole = (np.array(r["occ"]) + np.array(r["empty"])) / 2
panels = [("Mine or theirs?", "accuracy on occupied cells (chance ≈ 0.5)", np.array(r["owner"]), 0.5),
          ("Which piece, or empty?", "mean of occupied- and empty-cell accuracy", whole, 0.5),
          ("Same direction?", "cosine, mine − theirs mean difference", np.array(r["cos_mean"]), 0.0)]
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor="#fcfcfb", layout="constrained")
for ax, (title, sub, M, lo) in zip(axes, panels):
    n = len(M)
    ax.pcolormesh(M, cmap=cmap, vmin=lo, vmax=1, edgecolors="#fcfcfb", linewidth=2)
    for i in range(n):
        for j in range(n):
            ax.text(j + .5, i + .5, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if (M[i, j] - lo) / (1 - lo) > .55 else "#0b0b0b")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks(np.arange(n) + .5, range(n))
    ax.set_yticks(np.arange(n) + .5, range(n))
    ax.tick_params(length=0, colors="#52514e")
    ax.spines[:].set_visible(False)
    ax.set_title(f"{title}\n", loc="left", fontsize=14, color="#0b0b0b", fontweight="bold")
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=10, color="#52514e")
    cos = lo == 0.0
    ax.set_xlabel("layer" if cos else "tested on layer", color="#52514e")
    ax.set_ylabel("layer" if cos else "probe fitted on layer", color="#52514e")
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "docs/probe_transfer.png", dpi=130)
