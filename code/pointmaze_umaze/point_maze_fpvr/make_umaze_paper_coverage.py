"""Redraw PointMaze-U-Maze coverage with the paper's two-panel style.

The input is a completed ``coverage_benchmark.py`` comparison directory.  The
statistics are read from the saved per-seed arrays; no curve is smoothed or
rescaled.  Axes, reset markers, labels, and uncertainty bands match the
PointMaze figure used in the manuscript.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = ("sac", "fpvr", "sr", "sp", "etd")
LABELS = {"sac": "SAC (policy entropy only)", "fpvr": "FPVR", "sr": "SR", "sp": "SP", "etd": "ETD"}
COLORS = {"sac": "#ff7f0e", "fpvr": "#2ca02c", "sr": "#d62728", "sp": "#9467bd", "etd": "#8c564b"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("comparison_dir", type=Path)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    summary = json.loads((args.comparison_dir / "summary.json").read_text())
    if summary.get("env_name") != "PointMaze_UMaze-v3":
        raise ValueError(f"expected PointMaze_UMaze-v3, got {summary.get('env_name')}")
    methods = [m for m in METHODS if m in summary.get("method_order", [])]
    if not methods:
        raise ValueError("no supported methods in summary")
    reset = int(summary.get("periodic_reset_interval_steps", 20000))
    fig, (ax_cum, ax_win) = plt.subplots(1, 2, figsize=(12.0, 3.9))
    for method in methods:
        rows = [r for r in summary["results"] if r["method"] == method]
        cum = np.stack([np.load(Path(r["run_dir"]) / "coverage_cumulative.npy") for r in rows])
        win = np.stack([np.load(Path(r["run_dir"]) / "coverage_windowed.npy") for r in rows])
        x = np.arange(cum.shape[1])
        color = COLORS[method]
        label = LABELS[method]
        for ax, arr in ((ax_cum, cum), (ax_win, win)):
            mean, std = arr.mean(0), arr.std(0)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
            ax.plot(x, mean, color=color, lw=1.8, label=label)
    if reset > 0:
        for step in range(reset, int(cum.shape[1]), reset):
            ax_win.axvline(step, color="darkred", ls="--", alpha=0.65, lw=0.9)
    for ax in (ax_cum, ax_win):
        # Keep the manuscript's PointMaze axis contract (0--100k steps and
        # 0--750 unique fine bins), even if U-Maze saturates earlier.
        ax.set_xlim(0, 100000)
        ax.set_ylim(0, 750)
        ax.set_xlabel("Environment Step")
        ax.set_ylabel("Unique Bins Visited")
        ax.grid(alpha=0.28)
    ax_cum.set_title("Cumulative Coverage Comparison")
    ax_win.set_title("Windowed Coverage Comparison")
    ax_cum.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    output = args.output or (args.comparison_dir / "pointmaze_umaze_coverage.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
