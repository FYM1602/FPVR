"""Create the main-paper success-rate figure for the hidden-goal U-Maze run.

The sparse reward is binary and ends an episode because the task uses
``continuing_task=False``.  We therefore reconstruct each completed episode
from the logged reward events, the four interleaved environments, and the
300-step truncation horizon, then plot the rolling mean episodic return
(equivalently, online task success rate).  The script never re-evaluates a
policy or alters experiment data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ("fpvr", "sac", "sr", "sp", "etd")
LABELS = {"fpvr": "FPVR", "sac": "SAC", "sr": "SR", "sp": "SP", "etd": "ETD"}
COLORS = {"fpvr": "#0067A3", "sac": "#C14A0B", "sr": "#008166", "sp": "#9D4E87", "etd": "#303238"}


def invariant_task_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Remove only the seed-dependent initial endpoint schedule."""
    return {key: value for key, value in spec.items() if key != "goal_schedule"}


def load_runs(input_dir: Path, expected_seeds: list[int]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    paths = sorted(input_dir.glob("seed*.json"))
    if not paths:
        raise FileNotFoundError(f"No seed*.json files found in {input_dir}")
    task_spec: dict[str, Any] | None = None
    runs: dict[str, list[dict[str, Any]]] = {method: [] for method in METHOD_ORDER}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        spec = payload["task_spec"]
        if task_spec is None:
            task_spec = spec
        elif invariant_task_spec(spec) != invariant_task_spec(task_spec):
            raise ValueError(f"Task specification mismatch in {path}")
        n_envs = int(payload["args"]["n_envs"])
        for raw_run in payload["runs"]:
            run = dict(raw_run)
            run["_n_envs"] = n_envs
            method = run["method"]
            if method not in runs:
                raise ValueError(f"Unexpected method {method!r} in {path}")
            runs[method].append(run)
    for method, method_runs in runs.items():
        found = sorted(int(run["seed"]) for run in method_runs)
        if found != sorted(expected_seeds):
            raise ValueError(f"{method} has seeds {found}; expected {sorted(expected_seeds)}")
    return task_spec or {}, runs


def completed_episode_outcomes(run: dict[str, Any], max_episode_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Recover terminal global steps and binary returns for every completed episode.

    The training loop steps environments in index order.  For environment ``i``,
    local transition ``ell`` has global index ``n_envs * (ell - 1) + i + 1``.
    A logged reward is a successful terminal transition; absent rewards end an
    episode only through the documented 300-step truncation.
    """
    n_envs = int(run["_n_envs"])
    total_steps = int(run["steps"])
    if total_steps % n_envs:
        raise ValueError("Total global transitions must be divisible by n_envs")
    local_horizon = total_steps // n_envs
    successes_by_env: list[list[int]] = [[] for _ in range(n_envs)]
    for event in run["nonstationary_metrics"]["reward_events"]:
        global_step = int(event["global_step"])
        env_index = int(event["env_index"])
        if not 0 <= env_index < n_envs or (global_step - env_index - 1) % n_envs:
            raise ValueError(f"Invalid global-step/env-index pair: {event}")
        local_step = (global_step - env_index - 1) // n_envs + 1
        successes_by_env[env_index].append(local_step)

    endings: list[int] = []
    returns: list[float] = []
    for env_index, success_steps in enumerate(successes_by_env):
        success_steps.sort()
        success_index = 0
        episode_start = 1
        while episode_start <= local_horizon:
            timeout_step = min(episode_start + max_episode_steps - 1, local_horizon)
            while success_index < len(success_steps) and success_steps[success_index] < episode_start:
                raise ValueError("A success event occurs before its reconstructed episode start")
            successful = success_index < len(success_steps) and success_steps[success_index] <= timeout_step
            # A success always completes an episode, including in the final
            # partially observed 300-step block.  An unfinished final block
            # without a success is not an episode return and is omitted.
            if not successful and timeout_step == local_horizon and timeout_step - episode_start + 1 < max_episode_steps:
                break
            terminal_local_step = success_steps[success_index] if successful else timeout_step
            if successful:
                success_index += 1
            endings.append(n_envs * (terminal_local_step - 1) + env_index + 1)
            returns.append(float(successful))
            episode_start = terminal_local_step + 1
        if success_index != len(success_steps):
            raise ValueError("A logged success does not fit in a reconstructed completed episode")
    order = np.argsort(endings)
    return np.asarray(endings, dtype=int)[order], np.asarray(returns, dtype=float)[order]


def rolling_success_rate(run: dict[str, Any], steps: np.ndarray, window_episodes: int, max_episode_steps: int) -> np.ndarray:
    ending_steps, returns = completed_episode_outcomes(run, max_episode_steps)
    completed = np.searchsorted(ending_steps, steps, side="right")
    cumulative_returns = np.concatenate(([0.0], np.cumsum(returns)))
    rate = np.full(len(steps), np.nan, dtype=float)
    for index, count in enumerate(completed):
        if count:
            start = max(0, int(count) - window_episodes)
            rate[index] = (cumulative_returns[count] - cumulative_returns[start]) / (count - start)
    return rate


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = np.sum(np.isfinite(values), axis=0)
    total = np.nansum(values, axis=0)
    mean = np.divide(total, count, out=np.full(values.shape[1], np.nan), where=count > 0)
    squared = np.nansum((values - mean) ** 2, axis=0)
    std = np.sqrt(np.divide(squared, count - 1, out=np.zeros(values.shape[1]), where=count > 1))
    return mean, std


def build_summary(
    task_spec: dict[str, Any], runs: dict[str, list[dict[str, Any]]], window_episodes: int
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    interval = int(task_spec["goal_switch_interval_env_steps"])
    horizon = interval * len(task_spec["goal_schedule"])
    max_episode_steps = int(task_spec["max_episode_steps"])
    steps = np.arange(1_250, horizon + 1, 250, dtype=int)
    curves: dict[str, dict[str, np.ndarray]] = {}
    methods: dict[str, Any] = {}
    for method in METHOD_ORDER:
        method_runs = sorted(runs[method], key=lambda row: row["seed"])
        success_rates = np.asarray(
            [rolling_success_rate(run, steps, window_episodes, max_episode_steps) for run in method_runs]
        )
        rewards = np.asarray(
            [run["nonstationary_metrics"]["online_task_reward_sum"] for run in method_runs], dtype=float
        )
        # Integrate the plotted checkpoints and divide by the total transition budget.
        # The first plotted point follows the initial episode horizon in all four slots.
        areas = ((success_rates[:, 1:] + success_rates[:, :-1]) * np.diff(steps) / 2).sum(axis=1)
        auc = areas / horizon
        delays = []
        recovery_rates = []
        for run in method_runs:
            metric = run["nonstationary_metrics"]
            post_switch = metric["intervals"][1:]
            delays.append(
                np.mean([interval if row["first_reward_delay"] is None else row["first_reward_delay"] for row in post_switch])
            )
            recovery_rates.append(metric["post_switch_recovery_rate"])
        success_mean, success_std = mean_std(success_rates)
        curves[method] = {
            "success_mean": success_mean,
            "success_std": success_std,
        }
        methods[method] = {
            "n_seeds": len(method_runs),
            "normalized_auc_mean": float(auc.mean()),
            "normalized_auc_by_seed": {str(run["seed"]): float(a) for run, a in zip(method_runs, auc)},
            "online_task_reward_mean": float(rewards.mean()),
            "online_task_reward_std": float(rewards.std(ddof=1)),
            "post_switch_first_reward_delay_mean": float(np.mean(delays)),
            "post_switch_first_reward_delay_std": float(np.std(delays, ddof=1)),
            "post_switch_recovery_rate_mean": float(np.mean(recovery_rates)),
            "post_switch_recovery_rate_std": float(np.std(recovery_rates, ddof=1)),
            "final_rolling_success_rate_mean": float(success_mean[-1]),
            "final_rolling_success_rate_std": float(success_std[-1]),
            "per_seed_online_task_reward": {str(run["seed"]): float(reward) for run, reward in zip(method_runs, rewards)},
        }
    return {
        "task_spec": task_spec,
        "metrics": {
            "online_task_reward": "Total logged extrinsic rewards over 50,000 environment transitions.",
            "online_success_rate": (
                f"Mean binary episodic return over the latest {window_episodes} completed episodes; "
                "reconstructed exactly from reward terminals and 300-step truncations."
            ),
            "post_switch_recovery": "Fraction of target switches with at least one reward.",
            "unrecovered_switch_delay": "Capped at one 10,000-step target interval for the delay summary.",
        },
        "methods": methods,
    }, {"steps": steps, **curves}


def plot(curves: dict[str, Any], task_spec: dict[str, Any], output_dir: Path, window_episodes: int) -> None:
    """Use the camera-ready Figure 7 layout and show bands for FPVR and SAC."""
    steps = curves["steps"]
    interval = int(task_spec["goal_switch_interval_env_steps"])
    styles = {"fpvr": "-", "sac": "--", "sr": "-.", "sp": ":", "etd": (0, (5, 1.7, 1.3, 1.7))}
    with plt.rc_context({"pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.31, 1.53))
        fig.subplots_adjust(left=.145, right=.97, top=.81, bottom=.23)
        for method in METHOD_ORDER:
            mean = curves[method]["success_mean"]
            std = curves[method]["success_std"]
            if method in ("fpvr", "sac"):
                ax.fill_between(
                    steps / 1000, np.maximum(0, mean - std), np.minimum(1, mean + std),
                    color=COLORS[method], alpha=.125, lw=0,
                )
            ax.plot(
                steps / 1000, mean, label=LABELS[method], color=COLORS[method],
                ls=styles[method], lw=1.32 if method in ("fpvr", "sac") else .92,
                zorder=4 if method == "fpvr" else 3,
            )
        for switch in range(interval, int(steps[-1]), interval):
            ax.axvline(switch / 1000, c="0.48", ls=(0, (2, 3)), lw=.55, zorder=1)
        ax.legend(
            loc="lower center", bbox_to_anchor=(.50, 1.035), ncol=5, frameon=False,
            fontsize=6.8, handlelength=1.55, handletextpad=.32, columnspacing=.63,
            borderaxespad=0,
        )
        ax.set(xlim=(0, steps[-1] / 1000), ylim=(0, 1.015),
               xticks=np.arange(0, steps[-1] + 1, interval) / 1000, yticks=(0, .25, .5, .75, 1))
        ax.set_xlabel("Environment transitions (thousands)", fontsize=7.2, labelpad=2)
        ax.set_ylabel("Online success rate", fontsize=7.2, labelpad=2)
        ax.tick_params(labelsize=6.8, length=2.1, pad=2)
        ax.grid(axis="y", c="0.92", lw=.55)
        ax.spines[["top", "right"]].set_visible(False)
        for suffix in ("pdf", "png"):
            fig.savefig(output_dir / f"nonstationary_umaze_success_rate.{suffix}", facecolor="white", dpi=350)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--expected_seeds", nargs="+", type=int, default=[801, 802, 803, 804, 805])
    parser.add_argument("--window_episodes", type=int, default=10)
    args = parser.parse_args()
    task_spec, runs = load_runs(args.input_dir, args.expected_seeds)
    if args.window_episodes <= 0:
        raise ValueError("window_episodes must be positive")
    summary, curves = build_summary(task_spec, runs, args.window_episodes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    plot(curves, task_spec, args.output_dir, args.window_episodes)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
