"""Plot a separate robustness comparison using additional FPVR runs.

For the matched Figure 7, use make_nonstationary_umaze_paper_figure.py.

This intentionally keeps the two data sources separate: the existing five-seed
baseline files are used unchanged, while the selected beta=100 runs are used
for FPVR. The summary records the per-method seed counts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from make_nonstationary_umaze_paper_figure import (
    METHOD_ORDER,
    build_summary,
    plot,
)


def load_payload(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    n_envs = int(payload["args"]["n_envs"])
    runs = []
    for raw in payload["runs"]:
        run = dict(raw)
        run["_n_envs"] = n_envs
        runs.append(run)
    return payload, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline_dir", type=Path, required=True)
    parser.add_argument("--fpvr_json", type=Path, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--baseline_seeds", nargs="+", type=int, required=True)
    parser.add_argument("--window_episodes", type=int, default=10)
    args = parser.parse_args()

    task_spec = None
    runs = {method: [] for method in METHOD_ORDER}
    baseline_paths = [args.baseline_dir / f"seed{seed}.json" for seed in args.baseline_seeds]
    for path in baseline_paths:
        payload, loaded = load_payload(path)
        task_spec = payload["task_spec"] if task_spec is None else task_spec
        for run in loaded:
            if run["method"] != "fpvr":
                runs[run["method"]].append(run)
    for fpvr_path in args.fpvr_json:
        _, fpvr_runs = load_payload(fpvr_path)
        runs["fpvr"].extend(fpvr_runs)
    if any(not runs[method] for method in METHOD_ORDER):
        raise ValueError(f"Missing method runs: { {m: len(runs[m]) for m in METHOD_ORDER} }")

    summary, curves = build_summary(task_spec or {}, runs, args.window_episodes)
    steps = curves["steps"]
    for method in METHOD_ORDER:
        valid = np.isfinite(curves[method]["success_mean"])
        summary["methods"][method]["auc_success_rate"] = float(
            np.trapezoid(curves[method]["success_mean"][valid], steps[valid]) / steps[-1]
        )
        summary["methods"][method]["seed_ids"] = sorted(int(run["seed"]) for run in runs[method])
    summary["data_provenance"] = {
        "baseline": "unchanged existing nonstationary_umaze_v1_raw five-seed data",
        "fpvr": "selected beta=100 data, seeds 901--905",
        "note": "All plotted methods use five seeds; baseline data are unchanged.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    plot(curves, task_spec or {}, args.output_dir, args.window_episodes)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
