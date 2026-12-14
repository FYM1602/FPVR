"""Create print-size PointMaze U-Maze figures from the saved five-seed data."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent

METHODS = ("sac", "fpvr", "sr", "sp", "etd")
HEATMAP_METHODS = ("fpvr", "sp", "sr", "sac", "etd")
LABEL = {"sac": "SAC", "fpvr": "FPVR", "sr": "SR", "sp": "SP", "etd": "ETD"}

plt.rcParams["pdf.fonttype"] = 42


def heatmaps():
    with np.load(ROOT / "umaze_counts.npz") as arrays:
        all_counts = {m:arrays[m].mean(axis=0) for m in METHODS}
    free = all_counts["fpvr"] > 0
    # Coordinates in points for a seven-inch, two-column figure.
    width, height = 504, 106
    fig = plt.figure(figsize=(width / 72, height / 72))
    side, bottom = 66, 24
    for index, m in enumerate(HEATMAP_METHODS):
        left = (23, 116, 214, 312, 410)[index]
        ax = fig.add_axes([left / width, bottom / height, side / width, side / height])
        counts = all_counts[m]
        display = np.full(counts.shape, np.nan)
        display[free] = counts[free]
        ax.set_facecolor("#999999")
        im = ax.imshow(display, cmap="hot", interpolation="nearest")
        ax.set_xticks([0,5,10,15])
        ax.set_yticks([0,5,10,15])
        ax.set_title(LABEL[m], fontsize=8.8, pad=3)
        ax.set_xlabel("Fine-bin column", fontsize=7.4, labelpad=1.5)
        if index == 0:
            ax.set_ylabel("Fine-bin row", fontsize=7.4, labelpad=1.5)
        ax.tick_params(labelsize=6.6, length=2, pad=1, labelleft=index == 0, left=index == 0)
        cax = fig.add_axes([(left + side + 2) / width, bottom / height, 3.5 / width, side / height])
        cb = fig.colorbar(im, cax=cax)
        tick_step = {"fpvr":500,"sp":2000,"sr":2500,"sac":2000,"etd":1000}[m]
        cb.set_ticks(np.arange(tick_step, np.nanmax(display)+.01, tick_step))
        cb.ax.tick_params(labelsize=6.6, length=1.5, pad=1)
    fig.savefig(ROOT / "pointmaze_umaze_heatmaps.pdf", facecolor="white", dpi=360)
    plt.close(fig)

if __name__ == "__main__":
    heatmaps()
