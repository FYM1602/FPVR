"""Coverage benchmark for PointMaze exploration methods."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from coverage_utils import FineGridCoverageTracker
from etd_ppo_runner import ETDPPORunner
from fpvr_ac import FPVRACReplayBuffer, FPVRConditionedAC
from intrinsic_sac import IntrinsicSACExplorer
from train_fpvr_ac import (
    apply_episode_length_override,
    infer_observation_slice,
    parse_init_position_arg,
    reset_env_with_optional_init,
    validate_init_position,
)

import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(THIS_DIR)
MUJOCO_SAC_DIR = os.path.join(WORKSPACE_ROOT, "mujoco_sac")
if MUJOCO_SAC_DIR not in sys.path:
    sys.path.insert(0, MUJOCO_SAC_DIR)

from envs import get_obs_act_specs, is_robotics_env_name, make_env
from replay_buffer import ReplayBuffer


METHOD_ORDER = ("random", "sac", "fpvr", "sr", "sp", "etd")
METHOD_COLORS = {
    "random": "C0",
    "sac": "C1",
    "fpvr": "C2",
    "sr": "C3",
    "sp": "C4",
    "etd": "C5",
}
METHOD_DISPLAY_NAMES = {
    "random": "RANDOM",
    "sac": "SAC (policy entropy only)",
    "fpvr": "FPVR",
    "sr": "SR",
    "sp": "SP",
    "etd": "ETD",
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark PointMaze exploration coverage across random/SAC/FPVR/SR/SP/ETD.")
    p.add_argument("--env_name", type=str, default="PointMaze_Large-v3")
    p.add_argument("--reward_type", type=str, default="dense", choices=["dense", "sparse"])
    p.add_argument("--num_seeds", type=int, default=5, help="Number of benchmark rounds; runs all methods once per seed.")
    p.add_argument("--base_seed", type=int, default=123, help="Seed offset. Actual seeds are base_seed + i.")
    p.add_argument("--comparison_name", type=str, default="point_maze_coverage_benchmark")
    p.add_argument("--save_dir", type=str, default="point_maze_fpvr/comparisons")
    p.add_argument(
        "--methods",
        nargs="+",
        default=list(METHOD_ORDER),
        choices=list(METHOD_ORDER),
        help="Exploration strategies to run for this benchmark.",
    )
    p.add_argument("--episode_length", type=int, default=100000, help="Environment steps per method run.")
    p.add_argument(
        "--init_position",
        nargs="*",
        default=[1, 1],
        help="Initial maze cell index. Use None for environment-default random reset, or pass two integers: --init_position ROW COL",
    )
    p.add_argument("--bin_per_cell", type=int, default=4, help="Number of fine bins per original cell side.")
    p.add_argument(
        "--periodic_reset_interval_steps",
        type=int,
        default=20000,
        help="Reset the per-window unique-bin count every N env steps to measure local exploration efficiency (0 disables).",
    )

    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--feature_dim", type=int, default=256)
    p.add_argument("--buffer_capacity", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_starts", type=int, default=100)
    p.add_argument("--utd_ratio", type=int, default=1)
    p.add_argument("--log_interval", type=int, default=2000)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--critic_lr", type=float, default=3e-4)
    p.add_argument("--alpha_lr", type=float, default=3e-4)
    p.add_argument("--intrinsic_lr", type=float, default=1e-3)
    p.add_argument("--init_alpha", type=float, default=0.2)
    p.add_argument("--gamma_q", type=float, default=0.99)
    p.add_argument("--gamma_sf", type=float, default=0.5)
    p.add_argument("--sac_tau", type=float, default=0.005)
    p.add_argument("--target_tau", type=float, default=0.005)
    p.add_argument("--dynamics_aux_coef", type=float, default=1.0)
    p.add_argument("--etd_pair_discount", type=float, default=0.99)
    p.add_argument("--etd_reward_clip", type=float, default=1.0)
    p.add_argument("--etd_reward_norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--etd_reward_norm_mode",
        type=str,
        default="std_only",
        choices=["none", "center", "std_only"],
        help="How to normalize ETD intrinsic rewards before PPO updates.",
    )
    p.add_argument(
        "--etd_reward_obs_space",
        type=str,
        default="xy",
        choices=["xy", "observation"],
        help="Observation space used by TDD reward; policy still consumes observation-only inputs.",
    )
    p.add_argument(
        "--etd_memory_reset_interval_steps",
        type=int,
        default=2000,
        help="Reset ETD episodic memory and policy GRU state every N env steps; 0 disables pseudo-episode resets.",
    )
    p.add_argument("--etd_rollout_steps", type=int, default=512)
    p.add_argument("--etd_n_epochs", type=int, default=4)
    p.add_argument("--etd_model_n_epochs", type=int, default=4)
    p.add_argument("--etd_clip_range", type=float, default=0.2)
    p.add_argument("--etd_clip_range_vf", type=float, default=0.0,
                   help="Set <= 0 to disable PPO value clipping for ETD.")
    p.add_argument("--etd_ent_coef", type=float, default=0.0)
    p.add_argument("--etd_pg_coef", type=float, default=1.0)
    p.add_argument("--etd_vf_coef", type=float, default=0.5)
    p.add_argument("--etd_gae_lambda", type=float, default=0.95)
    p.add_argument("--etd_target_kl", type=float, default=0.0,
                   help="Set <= 0 to disable PPO early stopping by KL for ETD.")
    p.add_argument("--etd_gru_layers", type=int, default=1)
    p.add_argument("--etd_model_features_dim", type=int, default=128)
    p.add_argument("--etd_latent_dim", type=int, default=64)
    p.add_argument("--etd_tdd_aggregate_fn", type=str, default="min", choices=["min", "quantile10", "knn"])
    p.add_argument("--etd_tdd_energy_fn", type=str, default="mrn_pot", choices=["l2", "cos", "dot", "mrn", "mrn_pot"])
    p.add_argument("--etd_tdd_loss_fn", type=str, default="infonce_backward", choices=["infonce", "infonce_backward", "infonce_symmetric"])
    p.add_argument("--etd_tdd_logsumexp_coef", type=float, default=0.1)
    p.add_argument("--etd_max_grad_norm", type=float, default=0.5)
    p.add_argument("--fpvr_lambda_c", type=float, default=0.9)
    p.add_argument("--fpvr_whitening_update_every", type=int, default=200)
    p.add_argument("--fpvr_whitening_buffer_capacity", type=int, default=10000)
    p.add_argument("--fpvr_whitening_ema_alpha", type=float, default=0.001)
    p.add_argument("--fpvr_whitening_eps", type=float, default=1e-10)
    p.add_argument("--fpvr_whitening_sample_size", type=int, default=2048)
    p.add_argument("--intrinsic_beta", type=float, default=0.1)
    p.add_argument("--intrinsic_eps", type=float, default=1e-6)
    p.add_argument(
        "--sac_alpha_min",
        type=float,
        default=0.05,
        help="Lower bound on SAC entropy coefficient for the pure `sac` baseline.",
    )
    p.add_argument("--xy_only", action="store_true",
                   help="Use xy-only positional features for FPVR only; SR/SP/ETD always use observation-only inputs without goal information.")
    return p


def parse_args(argv=None):
    args = build_arg_parser().parse_args(argv)
    args.init_position = parse_init_position_arg(args.init_position)
    args.methods = tuple(args.methods)
    if args.num_seeds <= 0:
        raise ValueError("--num_seeds must be positive.")
    if args.episode_length <= 0:
        raise ValueError("--episode_length must be positive.")
    if args.bin_per_cell <= 0:
        raise ValueError("--bin_per_cell must be positive.")
    if args.periodic_reset_interval_steps < 0:
        raise ValueError("--periodic_reset_interval_steps must be non-negative.")
    if not (0.0 <= args.etd_pair_discount <= 1.0):
        raise ValueError("--etd_pair_discount must be in [0, 1].")
    if args.etd_reward_clip < 0.0:
        raise ValueError("--etd_reward_clip must be non-negative.")
    if args.etd_memory_reset_interval_steps < 0:
        raise ValueError("--etd_memory_reset_interval_steps must be non-negative.")
    if args.etd_rollout_steps <= 0:
        raise ValueError("--etd_rollout_steps must be positive.")
    if args.etd_n_epochs <= 0 or args.etd_model_n_epochs <= 0:
        raise ValueError("--etd_n_epochs and --etd_model_n_epochs must be positive.")
    if args.etd_gru_layers != 1:
        raise ValueError("Current PointMaze PPO ETD port supports --etd_gru_layers=1 only.")
    if args.etd_model_features_dim <= 0 or args.etd_latent_dim <= 0:
        raise ValueError("--etd_model_features_dim and --etd_latent_dim must be positive.")
    if args.etd_max_grad_norm <= 0.0:
        raise ValueError("--etd_max_grad_norm must be positive.")
    if args.sac_alpha_min < 0.0:
        raise ValueError("--sac_alpha_min must be non-negative.")
    if not args.etd_reward_norm:
        args.etd_reward_norm_mode = "none"
    args.etd_clip_range_vf = None if args.etd_clip_range_vf <= 0.0 else float(args.etd_clip_range_vf)
    args.etd_target_kl = None if args.etd_target_kl <= 0.0 else float(args.etd_target_kl)
    return args


def build_comparison_dir(args) -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    comparison_name = args.comparison_name.replace(" ", "_")
    comparison_dir = os.path.join(args.save_dir, f"{timestamp}__{comparison_name}")
    os.makedirs(comparison_dir, exist_ok=True)
    return comparison_dir


def build_method_dir(comparison_dir: str, seed: int, method: str) -> str:
    method_dir = os.path.join(comparison_dir, f"seed_{int(seed):03d}", method)
    os.makedirs(method_dir, exist_ok=True)
    return method_dir


def dump_config(path: str, payload: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def make_pointmaze_env(args):
    reward_type = args.reward_type if is_robotics_env_name(args.env_name) else None
    env = make_env(args.env_name, reward_type=reward_type, render_mode=None)
    env = apply_episode_length_override(env, args.episode_length)
    return env


def reset_fixed_env(env, seed: int | None, fixed_init_position):
    obs, info = reset_env_with_optional_init(env, fixed_init_position, seed=seed)
    return np.asarray(obs, dtype=np.float32), info


def select_observation_only(obs: np.ndarray, observation_start: int, observation_dim: int) -> np.ndarray:
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    return obs_arr[observation_start:observation_start + observation_dim].astype(np.float32, copy=False)


def maybe_log(method: str, step: int, total_steps: int, tracker: FineGridCoverageTracker, metrics: dict | None, reset_count: int):
    if metrics:
        metric_str = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float))
    else:
        metric_str = ""
    periodic_reset_count = 0
    if tracker.periodic_reset_interval_steps > 0:
        periodic_reset_count = int(step) // int(tracker.periodic_reset_interval_steps) + 1
    parts = [
        f"[{method}]",
        f"step={step}/{total_steps}",
        f"coverage={len(tracker.visited_bins)}",
        f"windowed_coverage={tracker.windowed_coverage_values[-1] if tracker.windowed_coverage_values else 0}",
        f"resets={periodic_reset_count}",
        f"env_resets={reset_count}",
    ]
    if metric_str:
        parts.append(metric_str)
    print("  ".join(parts))


def summarize_interval(values: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float32)
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
    }


def save_method_summary(method_dir: str, payload: dict):
    with open(os.path.join(method_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _lighten(color, amount: float = 0.5):
    try:
        import matplotlib.colors as mc
        import colorsys

        c = mc.cnames.get(color, color)
        c = colorsys.rgb_to_hls(*mc.to_rgb(c))
        return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])
    except Exception:
        return color


def display_method_name(method: str) -> str:
    return METHOD_DISPLAY_NAMES.get(str(method).lower(), str(method))


def build_tracker(args, env, method_dir: str) -> FineGridCoverageTracker:
    return FineGridCoverageTracker(
        env,
        args.bin_per_cell,
        coverage_interval_steps=0,
        output_dir=method_dir,
        periodic_reset_interval_steps=args.periodic_reset_interval_steps,
        save_plots=False,
        save_snapshots=False,
    )


def get_fine_grid_free_mask(args) -> np.ndarray:
    env = make_pointmaze_env(args)
    try:
        maze = getattr(env.unwrapped, "maze", None)
        maze_map = getattr(maze, "maze_map", None) if maze is not None else None
        if maze is None or maze_map is None:
            raise ValueError("PointMaze maze metadata is unavailable; cannot build free-mask.")
        maze_array = np.asarray(maze_map, dtype=np.int32)
        return np.repeat(
            np.repeat(maze_array == 0, int(args.bin_per_cell), axis=0),
            int(args.bin_per_cell),
            axis=1,
        )
    finally:
        env.close()


def save_aggregated_plots(comparison_dir: str, method_results: list[dict], method_order: tuple[str, ...], periodic_reset_interval_steps: int, free_mask: np.ndarray):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[Compare] Failed to import matplotlib for aggregate plots: {exc}")
        return

    grouped: dict[str, list[dict]] = {method: [] for method in method_order}
    for row in method_results:
        grouped.setdefault(row["method"], []).append(row)

    for method in method_order:
        rows = grouped.get(method, [])
        if not rows:
            continue
        method_label = display_method_name(method)

        cumulative_curves = []
        windowed_curves = []
        visit_counts = []
        for row in rows:
            cumulative_curves.append(np.load(os.path.join(row["run_dir"], "coverage_cumulative.npy")).astype(np.float32))
            windowed_curves.append(np.load(os.path.join(row["run_dir"], "coverage_windowed.npy")).astype(np.float32))
            visit_counts.append(np.load(os.path.join(row["run_dir"], "visit_counts.npy")).astype(np.float32))

        # Per-seed cumulative coverage plot
        for row, curve in zip(rows, cumulative_curves):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            x = np.arange(curve.shape[0], dtype=np.int64)
            ax.plot(x, curve, color=METHOD_COLORS.get(method, "C0"), linewidth=2.0)
            ax.set_title(f"{method_label} Cumulative Coverage (seed={int(row['seed'])})")
            ax.set_xlabel("Environment Step")
            ax.set_ylabel("Unique Bins Visited")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(row["run_dir"], "coverage_cumulative.png"), dpi=160)
            plt.close(fig)

        cumulative_stack = np.stack(cumulative_curves, axis=0)
        cumulative_mean = cumulative_stack.mean(axis=0)
        cumulative_std = cumulative_stack.std(axis=0)
        x_cum = np.arange(cumulative_mean.shape[0], dtype=np.int64)
        color = METHOD_COLORS.get(method, "C0")
        band_color = _lighten(color, amount=0.85)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.fill_between(
            x_cum,
            cumulative_mean - cumulative_std,
            cumulative_mean + cumulative_std,
            color=band_color,
            alpha=0.3,
            linewidth=0.0,
        )
        ax.plot(x_cum, cumulative_mean, color=color, linewidth=2.4, label=method_label)
        ax.set_title(f"{method_label} Cumulative Coverage")
        ax.set_xlabel("Environment Step")
        ax.set_ylabel("Unique Bins Visited")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(comparison_dir, f"{method}_coverage_cumulative.png"), dpi=160)
        plt.close(fig)

        curve_stack = np.stack(windowed_curves, axis=0)
        mean_curve = curve_stack.mean(axis=0)
        std_curve = curve_stack.std(axis=0)
        x = np.arange(mean_curve.shape[0], dtype=np.int64)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=band_color, alpha=0.3, linewidth=0.0)
        ax.plot(x, mean_curve, color=color, linewidth=2.4, label=method_label)
        if periodic_reset_interval_steps > 0:
            for reset_step in range(periodic_reset_interval_steps, mean_curve.shape[0], periodic_reset_interval_steps):
                ax.axvline(reset_step, color="darkred", linestyle="--", alpha=0.7, linewidth=1.2)
        ax.set_title(f"{method_label} Windowed Coverage")
        ax.set_xlabel("Environment Step")
        ax.set_ylabel("Unique Bins Since Last Reset")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(comparison_dir, f"{method}_coverage_windowed.png"), dpi=160)
        plt.close(fig)

        mean_counts = np.mean(np.stack(visit_counts, axis=0), axis=0)
        display = np.full(mean_counts.shape, np.nan, dtype=np.float32)
        display[free_mask] = mean_counts[free_mask]
        fig, ax = plt.subplots(figsize=(8, 6))
        wall_overlay = np.zeros((*mean_counts.shape, 4), dtype=np.float32)
        wall_overlay[~free_mask] = np.array([0.6, 0.6, 0.6, 1.0], dtype=np.float32)
        ax.imshow(wall_overlay, interpolation="nearest")
        im = ax.imshow(display, cmap="hot", interpolation="nearest")
        ax.set_title(f"{method_label} Mean Visit Count Heatmap")
        ax.set_xlabel("Fine Bin Column")
        ax.set_ylabel("Fine Bin Row")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Visit Count")
        fig.tight_layout()
        fig.savefig(os.path.join(comparison_dir, f"{method}_visit_heatmap.png"), dpi=160)
        plt.close(fig)

    available_methods = [method for method in method_order if grouped.get(method)]
    if len(available_methods) <= 1:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in available_methods:
        rows = grouped[method]
        curve_stack = np.stack(
            [np.load(os.path.join(row["run_dir"], "coverage_cumulative.npy")).astype(np.float32) for row in rows],
            axis=0,
        )
        mean_curve = curve_stack.mean(axis=0)
        std_curve = curve_stack.std(axis=0)
        x = np.arange(mean_curve.shape[0], dtype=np.int64)
        color = METHOD_COLORS.get(method, "C0")
        band_color = _lighten(color, amount=0.88)
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=band_color, alpha=0.18, linewidth=0.0)
        ax.plot(x, mean_curve, color=color, linewidth=2.4, label=display_method_name(method))
    ax.set_title("Cumulative Coverage Comparison")
    ax.set_xlabel("Environment Step")
    ax.set_ylabel("Unique Bins Visited")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(comparison_dir, "coverage_cumulative_comparison.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in available_methods:
        rows = grouped[method]
        curve_stack = np.stack(
            [np.load(os.path.join(row["run_dir"], "coverage_windowed.npy")).astype(np.float32) for row in rows],
            axis=0,
        )
        mean_curve = curve_stack.mean(axis=0)
        std_curve = curve_stack.std(axis=0)
        x = np.arange(mean_curve.shape[0], dtype=np.int64)
        color = METHOD_COLORS.get(method, "C0")
        band_color = _lighten(color, amount=0.88)
        ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=band_color, alpha=0.18, linewidth=0.0)
        ax.plot(x, mean_curve, color=color, linewidth=2.4, label=display_method_name(method))
    if periodic_reset_interval_steps > 0:
        max_steps = max(int(row["episode_length"]) for row in method_results) if method_results else 0
        for reset_step in range(periodic_reset_interval_steps, max_steps + 1, periodic_reset_interval_steps):
            ax.axvline(reset_step, color="darkred", linestyle="--", alpha=0.6, linewidth=1.0)
    ax.set_title("Windowed Coverage Comparison")
    ax.set_xlabel("Environment Step")
    ax.set_ylabel("Unique Bins Since Last Reset")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(comparison_dir, "coverage_windowed_comparison.png"), dpi=160)
    plt.close(fig)


def run_random_walk(args, seed: int, method_dir: str) -> dict:
    env = make_pointmaze_env(args)
    fixed_init_position, fixed_init_cell = validate_init_position(env, args.init_position)
    tracker = build_tracker(args, env, method_dir)
    obs, _ = reset_fixed_env(env, seed=seed, fixed_init_position=fixed_init_position)
    tracker.record(obs[:2], step=0)
    reset_count = 0

    for step in range(1, args.episode_length + 1):
        action = env.action_space.sample()
        next_obs, _, terminated, truncated, _ = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        tracker.record(next_obs[:2], step=step)
        if terminated or truncated:
            reset_count += 1
            if step < args.episode_length:
                obs, _ = reset_fixed_env(env, seed=None, fixed_init_position=fixed_init_position)
                tracker.record(obs[:2], step=step)
        if args.log_interval > 0 and step % args.log_interval == 0:
            maybe_log("RandomWalk", step, args.episode_length, tracker, metrics=None, reset_count=reset_count)

    tracker.finalize(args.episode_length)
    env.close()
    result = {
        "method": "random",
        "seed": int(seed),
        "episode_length": int(args.episode_length),
        "final_unique_bin_coverage": int(len(tracker.visited_bins)),
        "final_windowed_unique_bin_coverage": int(tracker.windowed_coverage_values[-1] if tracker.windowed_coverage_values else 0),
        "total_visits": int(tracker.counts.sum()),
        "reset_count": int(reset_count),
        "init_cell": list(fixed_init_cell) if fixed_init_cell is not None else None,
        "run_dir": method_dir,
    }
    save_method_summary(method_dir, result)
    return result


def run_fpvr(args, seed: int, method_dir: str) -> dict:
    env = make_pointmaze_env(args)
    fixed_init_position, fixed_init_cell = validate_init_position(env, args.init_position)
    tracker = build_tracker(args, env, method_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs_dim, act_dim = get_obs_act_specs(env)
    observation_start, observation_dim = infer_observation_slice(env, obs_dim)
    action_low, action_high = env.action_space.low, env.action_space.high

    agent = FPVRConditionedAC(
        obs_dim=obs_dim,
        act_dim=act_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
        fpvr_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        actor_lr=args.actor_lr,
        psi_lr=args.intrinsic_lr,
        alpha_lr=args.alpha_lr,
        gamma=args.gamma_sf,
        psi_tau=args.target_tau,
        init_alpha=args.init_alpha,
        lambda_c=args.fpvr_lambda_c,
        whitening_update_every=args.fpvr_whitening_update_every,
        whitening_buffer_capacity=args.fpvr_whitening_buffer_capacity,
        whitening_ema_alpha=args.fpvr_whitening_ema_alpha,
        whitening_eps=args.fpvr_whitening_eps,
        whitening_sample_size=args.fpvr_whitening_sample_size,
        observation_start=observation_start,
        observation_dim=observation_dim,
        xy_only=args.xy_only,
        no_zca_whitening=False,
    )
    replay = FPVRACReplayBuffer(obs_dim=obs_dim, phi_dim=args.feature_dim, act_dim=act_dim, capacity=args.buffer_capacity)

    obs, _ = reset_fixed_env(env, seed=seed, fixed_init_position=fixed_init_position)
    tracker.record(obs[:2], step=0)
    phi_raw = agent.feature_module.encode_obs_raw(obs).squeeze(0)
    agent.feature_module.update_whitening_phi_buffer(phi_raw)
    phi = agent.feature_module.apply_whitening(phi_raw.unsqueeze(0)).squeeze(0)
    c_raw = torch.zeros(args.feature_dim, dtype=torch.float32, device=device)
    c_mass = torch.zeros(1, dtype=torch.float32, device=device)
    c = agent.memory_to_c(c_raw.unsqueeze(0), c_mass).squeeze(0)

    last_metrics: dict = {}
    reset_count = 0
    for step in range(1, args.episode_length + 1):
        with torch.no_grad():
            action_env_t, action_norm_t, _ = agent.sample_action(
                obs,
                phi.unsqueeze(0),
                c.unsqueeze(0),
                deterministic=False,
            )
        action_env = action_env_t.squeeze(0).cpu().numpy()
        action_norm = action_norm_t.squeeze(0).cpu().numpy()

        next_obs, _, terminated, truncated, _ = env.step(action_env)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        tracker.record(next_obs[:2], step=step)
        done = bool(terminated or truncated)

        next_phi_raw_store = agent.feature_module.encode_obs_raw(next_obs).squeeze(0)
        next_c_raw_store, next_c_mass_store = agent.update_memory(c_raw, c_mass, phi_raw)
        if done:
            next_c_raw_store = torch.zeros_like(c_raw)
            next_c_mass_store = torch.zeros_like(c_mass)

        replay.store(
            obs,
            c_raw.detach().cpu().numpy(),
            float(c_mass.item()),
            action_norm,
            next_obs,
            next_c_raw_store.detach().cpu().numpy(),
            float(next_c_mass_store.item()),
            float(done),
        )

        if step >= args.learning_starts and len(replay) >= args.batch_size:
            for _ in range(args.utd_ratio):
                batch = replay.sample(args.batch_size, device=device)
                last_metrics = agent.update(batch)

        if done:
            reset_count += 1
            if step < args.episode_length:
                obs, _ = reset_fixed_env(env, seed=None, fixed_init_position=fixed_init_position)
                tracker.record(obs[:2], step=step)
                phi_raw = agent.feature_module.encode_obs_raw(obs).squeeze(0)
                agent.feature_module.update_whitening_phi_buffer(phi_raw)
                c_raw = torch.zeros_like(c_raw)
                c_mass = torch.zeros_like(c_mass)
            else:
                obs = next_obs
        else:
            obs = next_obs
            phi_raw = next_phi_raw_store
            agent.feature_module.update_whitening_phi_buffer(phi_raw)
            c_raw = next_c_raw_store
            c_mass = next_c_mass_store

        phi = agent.feature_module.apply_whitening(phi_raw.unsqueeze(0)).squeeze(0)
        c = agent.memory_to_c(c_raw.unsqueeze(0), c_mass).squeeze(0)

        if args.log_interval > 0 and step % args.log_interval == 0:
            maybe_log("FPVR", step, args.episode_length, tracker, last_metrics, reset_count)

    tracker.finalize(args.episode_length)
    env.close()
    result = {
        "method": "fpvr",
        "seed": int(seed),
        "episode_length": int(args.episode_length),
        "final_unique_bin_coverage": int(len(tracker.visited_bins)),
        "final_windowed_unique_bin_coverage": int(tracker.windowed_coverage_values[-1] if tracker.windowed_coverage_values else 0),
        "total_visits": int(tracker.counts.sum()),
        "reset_count": int(reset_count),
        "init_cell": list(fixed_init_cell) if fixed_init_cell is not None else None,
        "last_metrics": last_metrics,
        "run_dir": method_dir,
    }
    save_method_summary(method_dir, result)
    return result


def run_intrinsic_sac(args, seed: int, method_dir: str, kind: str) -> dict:
    env = make_pointmaze_env(args)
    fixed_init_position, fixed_init_cell = validate_init_position(env, args.init_position)
    tracker = build_tracker(args, env, method_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs_dim, act_dim = get_obs_act_specs(env)
    observation_start, observation_dim = infer_observation_slice(env, obs_dim)
    action_low, action_high = env.action_space.low, env.action_space.high

    agent = IntrinsicSACExplorer(
        kind=kind,
        obs_dim=observation_dim,
        act_dim=act_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
        hidden_dim=args.hidden_dim,
        feature_dim=args.feature_dim,
        sac_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        intrinsic_lr=args.intrinsic_lr,
        gamma_q=args.gamma_q,
        gamma_sf=args.gamma_sf,
        sac_tau=args.sac_tau,
        target_tau=args.target_tau,
        init_alpha=args.init_alpha,
        alpha_min=args.sac_alpha_min if kind == "sac" else 0.0,
        beta=args.intrinsic_beta,
        reward_eps=args.intrinsic_eps,
        aux_coef=args.dynamics_aux_coef,
    )
    buffer = ReplayBuffer(obs_dim=observation_dim, act_dim=act_dim, capacity=args.buffer_capacity)

    obs_full, _ = reset_fixed_env(env, seed=seed, fixed_init_position=fixed_init_position)
    obs = select_observation_only(obs_full, observation_start, observation_dim)
    tracker.record(obs[:2], step=0)
    last_metrics: dict = {}
    reset_count = 0
    for step in range(1, args.episode_length + 1):
        action_env, action_norm = agent.sample_action(obs)
        next_obs_full, _, terminated, truncated, _ = env.step(action_env)
        next_obs_full = np.asarray(next_obs_full, dtype=np.float32)
        next_obs = select_observation_only(next_obs_full, observation_start, observation_dim)
        tracker.record(next_obs[:2], step=step)
        done = bool(terminated or truncated)
        intrinsic_reward = agent.intrinsic_reward(obs, action_norm, next_obs)
        buffer.store(obs, action_norm, intrinsic_reward, next_obs, float(done), fpvr_penalty=0.0)

        if step >= args.learning_starts and len(buffer) >= args.batch_size:
            last_metrics = agent.update(buffer, batch_size=args.batch_size, utd_ratio=args.utd_ratio)

        if done:
            reset_count += 1
            if step < args.episode_length:
                obs_full, _ = reset_fixed_env(env, seed=None, fixed_init_position=fixed_init_position)
                obs = select_observation_only(obs_full, observation_start, observation_dim)
                tracker.record(obs[:2], step=step)
            else:
                obs = next_obs
        else:
            obs = next_obs

        if args.log_interval > 0 and step % args.log_interval == 0:
            maybe_log(kind.upper(), step, args.episode_length, tracker, last_metrics, reset_count)

    tracker.finalize(args.episode_length)
    env.close()
    result = {
        "method": kind,
        "seed": int(seed),
        "episode_length": int(args.episode_length),
        "final_unique_bin_coverage": int(len(tracker.visited_bins)),
        "final_windowed_unique_bin_coverage": int(tracker.windowed_coverage_values[-1] if tracker.windowed_coverage_values else 0),
        "total_visits": int(tracker.counts.sum()),
        "reset_count": int(reset_count),
        "init_cell": list(fixed_init_cell) if fixed_init_cell is not None else None,
        "last_metrics": last_metrics,
        "run_dir": method_dir,
    }
    save_method_summary(method_dir, result)
    return result


def run_etd(args, seed: int, method_dir: str) -> dict:
    env = make_pointmaze_env(args)
    fixed_init_position, fixed_init_cell = validate_init_position(env, args.init_position)
    tracker = build_tracker(args, env, method_dir)
    runner = ETDPPORunner(
        env=env,
        tracker=tracker,
        args=args,
        seed=seed,
        fixed_init_position=fixed_init_position,
        fixed_init_cell=fixed_init_cell,
        select_observation_only=select_observation_only,
        reset_fixed_env=reset_fixed_env,
        maybe_log=maybe_log,
        save_method_summary=save_method_summary,
        method_dir=method_dir,
    )
    return runner.run()


def main(argv=None):
    args = parse_args(argv)
    comparison_dir = build_comparison_dir(args)
    dump_config(os.path.join(comparison_dir, "config.json"), vars(args))

    all_results: list[dict] = []
    for seed_idx in range(args.num_seeds):
        seed = int(args.base_seed) + seed_idx
        print(f"[Compare] Starting seed={seed}")
        for method in args.methods:
            method_dir = build_method_dir(comparison_dir, seed, method)
            method_cfg = {**vars(args), "seed": seed, "method": method}
            dump_config(os.path.join(method_dir, "config.json"), method_cfg)
            print(f"[Compare] Running method={method} seed={seed}")
            if method == "random":
                result = run_random_walk(args, seed, method_dir)
            elif method == "fpvr":
                result = run_fpvr(args, seed, method_dir)
            elif method == "etd":
                result = run_etd(args, seed, method_dir)
            else:
                result = run_intrinsic_sac(args, seed, method_dir, kind=method)
            all_results.append(result)

    free_mask = get_fine_grid_free_mask(args)
    save_aggregated_plots(
        comparison_dir,
        all_results,
        method_order=args.methods,
        periodic_reset_interval_steps=args.periodic_reset_interval_steps,
        free_mask=free_mask,
    )

    summary = {
        "comparison_dir": comparison_dir,
        "env_name": args.env_name,
        "num_seeds": int(args.num_seeds),
        "method_order": list(args.methods),
        "periodic_reset_interval_steps": int(args.periodic_reset_interval_steps),
        "results": all_results,
    }
    dump_config(os.path.join(comparison_dir, "summary.json"), summary)
    print(f"[Compare] Finished benchmark. Summary saved to {os.path.join(comparison_dir, 'summary.json')}")


if __name__ == "__main__":
    main()

