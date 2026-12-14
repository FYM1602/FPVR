"""Recompute selected paper results from the archived runs, without training."""
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from scipy.stats import ttest_rel

matplotlib.use("Agg")
from pointmaze_umaze.mujoco_sac.make_nonstationary_umaze_paper_figure import (
    build_summary, load_runs, plot,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "pointmaze_umaze" / "paper_results"
OUT = ROOT / "reproduced_figure"


def coverage():
    records = json.loads((DATA / "coverage" / "summary.json").read_text())
    print("\nFigure 6 · PointMaze coverage (bins)")
    print("Method     Cumulative    Last window")
    for method in records["method_order"]:
        rows = [r for r in records["results"] if r["method"] == method]
        total = mean(r["final_unique_bin_coverage"] for r in rows)
        window = mean(r["final_windowed_unique_bin_coverage"] for r in rows)
        print(f"{method.upper():<9} {total:>10.1f} {window:>14.1f}")


def downstream():
    seeds = list(range(801, 806))
    spec, runs = load_runs(DATA / "nonstationary" / "baselines", seeds)
    summary, curves = build_summary(spec, runs, window_episodes=10)
    results = summary["methods"]
    print("\nFigure 7 · PointMaze with switching goals")
    print("Method     Normalized AUC    Cumulative reward")
    for method, row in results.items():
        print(f"{method.upper():<9} {row['normalized_auc_mean']:>14.3f}"
              f" {row['online_task_reward_mean']:>20.1f}")
    paired = [[results[m]["normalized_auc_by_seed"][str(s)] for s in seeds]
              for m in ("fpvr", "sac")]
    test = ttest_rel(*paired)
    print(f"FPVR vs. SAC · paired t-test on AUC, p = {test.pvalue:.3f}")
    summary["fpvr_vs_sac_paired_auc_p"] = float(test.pvalue)
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(curves, spec, OUT, window_episodes=10)
    print(f"Figure and per-run scores saved to {OUT}")


def controls():
    print("\nAppendix D.2 · Mean coverage at the end of each Maze window")
    for variant in ("original", "cosine"):
        with np.load(ROOT / "maze_position_controls" / f"{variant}.npz") as data:
            print(variant, data["coverage_windowed"][:, 3000::3000].mean(axis=0))

    print("\nAppendix E.3 · Mean fraction covered within each window")
    values = defaultdict(list)
    with (ROOT / "score_comparison.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            values[r["environment"], r["arm"]].append(float(r["normalized_windowed_auc"]))
    for (env, arm), scores in sorted(values.items()):
        label = {"native": "cosine", "dot": "inner product"}[arm]
        print(f"{env:<9} {label:<14} {mean(scores):.3f}")


if __name__ == "__main__":
    print("Table 1 · FourRooms goal switches", flush=True)
    subprocess.run([sys.executable, str(ROOT / "table1" / "summary.py")], check=True)
    coverage()
    downstream()
    controls()
