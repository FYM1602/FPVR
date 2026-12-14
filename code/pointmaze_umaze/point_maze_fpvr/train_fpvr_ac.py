"""Train pure FPVR-conditioned actor-critic on PointMaze."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from coverage_utils import FineGridCoverageTracker
from fpvr_ac import FPVRACReplayBuffer, FPVRConditionedAC


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(THIS_DIR)
MUJOCO_SAC_DIR = os.path.join(WORKSPACE_ROOT, "mujoco_sac")
SHARED_MODULE_NAME = "_point_maze_shared_mujoco_sac_train_fpvr_ac"

if MUJOCO_SAC_DIR not in sys.path:
    sys.path.insert(0, MUJOCO_SAC_DIR)

from envs import ObsNormalizer, get_obs_act_specs, is_robotics_env_name, make_env


def _load_shared_train_module():
    cached = sys.modules.get(SHARED_MODULE_NAME)
    if cached is not None:
        return cached

    train_path = os.path.join(MUJOCO_SAC_DIR, "train.py")
    spec = importlib.util.spec_from_file_location(SHARED_MODULE_NAME, train_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared training module from {train_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[SHARED_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


_shared_train = _load_shared_train_module()


def parse_init_position_arg(raw_value):
    if raw_value is None:
        return None
    if isinstance(raw_value, str):
        raw_items = [raw_value]
    else:
        raw_items = list(raw_value)
    if len(raw_items) == 0:
        return None
    if len(raw_items) == 1 and str(raw_items[0]).strip().lower() == "none":
        return None
    if len(raw_items) != 2:
        raise ValueError("--init_position must be None or exactly two integers: ROW COL")
    try:
        return (int(raw_items[0]), int(raw_items[1]))
    except ValueError as exc:
        raise ValueError("--init_position must be None or exactly two integers: ROW COL") from exc


def build_arg_parser(add_help: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure FPVR-conditioned actor-critic for PointMaze exploration.",
        add_help=add_help,
    )
    p.add_argument("--env_name", type=str, default="PointMaze_UMaze-v3")
    p.add_argument("--reward_type", type=str, default="dense", choices=["dense", "sparse"])
    p.add_argument("--normalize_obs", action="store_true",
                   help="Apply running observation normalization before frozen phi encoding.")
    p.add_argument(
        "--init_position",
        nargs="*",
        default=(1,1),
        help="Initial maze cell index. Use None for environment-default random reset, or pass two integers: --init_position ROW COL",
    )
    p.add_argument("--bin_per_cell", type=int, default=4,
                   help="Number of fine coverage bins per original maze cell side.")
    p.add_argument("--coverage_interval_steps", type=int, default=1000,
                   help="Save cumulative unique-bin coverage snapshots every N env steps (0 disables snapshots).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_envs", type=int, default=1,
                   help="Currently only single-environment training is supported.")

    p.add_argument("--total_timesteps", type=int, default=1_000_000)
    p.add_argument("--episode_length", type=int, default=10000000,
                   help="Override max episode steps. Default None uses the environment's built-in limit.")
    p.add_argument("--buffer_capacity", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_starts", type=int, default=5_000)
    p.add_argument("--utd_ratio", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--psi_tau", type=float, default=0.005)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--fpvr_dim", type=int, default=256)
    p.add_argument("--fpvr_lambda_c", type=float, default=0.9)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--psi_lr", type=float, default=1e-3)
    p.add_argument("--alpha_lr", type=float, default=3e-4)
    p.add_argument("--init_alpha", type=float, default=0.2)
    p.add_argument("--xy_only", action="store_true",
                   help="Use xy-only positional features for FPVR phi/c while keeping psi/actor conditioned on observation-only input.")
    p.add_argument("--no_zca_whitening", action="store_true",
                   help="Disable whitening and use raw frozen phi features directly.")
    p.add_argument("--fpvr_whitening_update_every", type=int, default=200)
    p.add_argument("--fpvr_whitening_buffer_capacity", type=int, default=10000)
    p.add_argument("--fpvr_whitening_ema_alpha", type=float, default=0.001)
    p.add_argument("--fpvr_whitening_eps", type=float, default=1e-10)
    p.add_argument("--fpvr_whitening_sample_size", type=int, default=2048)

    p.add_argument("--log_interval", type=int, default=5000)
    p.add_argument("--save_every", type=int, default=200000)
    p.add_argument("--save_dir", type=str, default="point_maze_fpvr/runs")
    p.add_argument("--run_name", type=str, default="fpvr_ac_run")

    p.add_argument("--gif_interval_steps", type=int, default=20000,
                   help="Record a GIF every N env steps (0=disable).")
    p.add_argument("--gif_length", type=int, default=500)
    p.add_argument("--gif_fps", type=int, default=30)
    p.add_argument("--gif_stop_on_done", action="store_true",
                   help="End a GIF clip immediately when the environment reaches done.")
    p.add_argument("--visit_heatmap_interval_steps", type=int, default=5000,
                   help="Save cumulative XY visit-count heatmaps every N env steps (0=disable).")
    p.add_argument("--mujoco_gl", type=str, default="auto", choices=["auto", "egl", "osmesa", "glfw"])
    return p


def parse_args(argv=None):
    args = build_arg_parser().parse_args(argv)
    args.init_position = parse_init_position_arg(args.init_position)
    if args.episode_length is not None and int(args.episode_length) <= 0:
        raise ValueError("--episode_length must be a positive integer.")
    if int(args.bin_per_cell) <= 0:
        raise ValueError("--bin_per_cell must be a positive integer.")
    if int(args.coverage_interval_steps) < 0:
        raise ValueError("--coverage_interval_steps must be >= 0.")
    return args


def build_run_paths(args) -> tuple[str, str, str]:
    if not hasattr(args, "run_timestamp"):
        args.run_timestamp = time.strftime("%Y%m%d_%H%M%S")
    env_tag = _shared_train.sanitize_name(args.env_name)
    run_tag = _shared_train.sanitize_name(args.run_name)
    run_dir_name = f"{args.run_timestamp}__{env_tag}__fpvr_ac__{run_tag}"
    run_dir = os.path.join(args.save_dir, run_dir_name)
    model_dir = os.path.join(run_dir, "models")
    gif_dir = os.path.join(run_dir, "gifs")
    return run_dir, model_dir, gif_dir


def build_visit_heatmap_dir(run_dir: str) -> str:
    return os.path.join(run_dir, "heatmaps")


def build_coverage_dir(run_dir: str) -> str:
    return os.path.join(run_dir, "coverage")


def infer_observation_slice(env, flat_obs_dim: int) -> tuple[int, int]:
    space = getattr(env.unwrapped, "observation_space", None)
    if isinstance(space, gym.spaces.Dict) and "observation" in space.spaces:
        offset = 0
        for key, subspace in space.spaces.items():
            dim = int(np.prod(subspace.shape))
            if key == "observation":
                return offset, dim
            offset += dim
    return 0, int(flat_obs_dim)


def maybe_build_visit_tracker(env):
    maze = getattr(env.unwrapped, "maze", None)
    maze_map = getattr(maze, "maze_map", None) if maze is not None else None
    if maze is None or maze_map is None:
        return None

    maze_array = np.asarray(maze_map, dtype=np.int32)
    return {
        "maze": maze,
        "maze_map": maze_array,
        "counts": np.zeros_like(maze_array, dtype=np.int64),
        "free_mask": maze_array == 0,
    }


def validate_init_position(env, init_position: tuple[int, int] | None):
    if init_position is None:
        return None, None
    maze = getattr(env.unwrapped, "maze", None)
    maze_map = getattr(maze, "maze_map", None) if maze is not None else None
    if maze is None or maze_map is None:
        raise ValueError("This environment does not expose maze metadata needed for --init_position.")

    row, col = int(init_position[0]), int(init_position[1])
    maze_array = np.asarray(maze_map)
    if not (0 <= row < maze_array.shape[0] and 0 <= col < maze_array.shape[1]):
        raise ValueError(f"--init_position {(row, col)} maps outside the maze grid.")
    if maze_array[row, col] == 1:
        raise ValueError(
            f"--init_position {(row, col)} maps to wall cell (row={row}, col={col})."
        )
    xy = np.asarray(maze.cell_rowcol_to_xy((row, col)), dtype=np.float32)
    return xy, (row, col)


def reset_env_with_optional_init(env, fixed_init_position: np.ndarray | None, seed: int | None = None):
    obs, info = env.reset(seed=seed)
    if fixed_init_position is None:
        return obs, info

    unwrapped = env.unwrapped
    point_env = unwrapped.point_env
    qpos = point_env.data.qpos.ravel().copy()
    qvel = point_env.data.qvel.ravel().copy()
    qpos[:2] = fixed_init_position
    point_env.set_state(qpos, qvel)
    unwrapped.reset_pos = fixed_init_position.copy()
    point_obs, _ = point_env._get_obs()
    obs_dict = unwrapped._get_obs(point_obs)
    info = dict(info)
    info["success"] = bool(np.linalg.norm(obs_dict["achieved_goal"] - unwrapped.goal) <= 0.45)
    if hasattr(env, "observation"):
        obs = env.observation(obs_dict)
    else:
        obs = obs_dict
    return obs, info


def record_xy_visit(tracker, xy) -> bool:
    if tracker is None:
        return False
    try:
        row, col = tracker["maze"].cell_xy_to_rowcol(np.asarray(xy, dtype=np.float32))
        row = int(row)
        col = int(col)
    except Exception:
        return False

    counts = tracker["counts"]
    if 0 <= row < counts.shape[0] and 0 <= col < counts.shape[1]:
        counts[row, col] += 1
        return True
    return False


def save_visit_heatmap(tracker, png_path: str, npy_path: str):
    np.save(npy_path, tracker["counts"])
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[Heatmap] Failed to import matplotlib: {exc}")
        return

    counts = tracker["counts"].astype(np.float32)
    display = np.full_like(counts, np.nan, dtype=np.float32)
    display[tracker["free_mask"]] = counts[tracker["free_mask"]]

    fig, ax = plt.subplots(figsize=(8, 6))
    wall_overlay = np.zeros((*tracker["maze_map"].shape, 4), dtype=np.float32)
    wall_overlay[tracker["maze_map"] == 1] = np.array([0.6, 0.6, 0.6, 1.0], dtype=np.float32)
    ax.imshow(wall_overlay, interpolation="nearest")
    im = ax.imshow(display, cmap="hot", interpolation="nearest")
    ax.set_title("PointMaze Visit Count Heatmap")
    ax.set_xlabel("Maze Column")
    ax.set_ylabel("Maze Row")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Visit Count")
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)


def save_checkpoint(path, agent: FPVRConditionedAC, obs_normalizer: ObsNormalizer | None, step: int, args):
    payload = {
        "fpvr_ac": agent.state_dict(),
        "step": step,
        "args": vars(args),
        "obs_normalizer": obs_normalizer.state_dict() if obs_normalizer else None,
    }
    torch.save(payload, path)


def apply_episode_length_override(env, episode_length: int | None):
    if episode_length is None:
        return env

    max_steps = int(episode_length)
    wrapper = env
    while True:
        if isinstance(wrapper, gym.wrappers.TimeLimit):
            wrapper._max_episode_steps = max_steps
            if getattr(wrapper, "spec", None) is not None:
                wrapper.spec.max_episode_steps = max_steps
            return env
        if not hasattr(wrapper, "env"):
            break
        wrapper = wrapper.env

    return gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)


def run_training(args) -> dict:
    if int(args.n_envs) != 1:
        raise ValueError("FPVR-conditioned AC currently supports only n_envs=1.")

    _shared_train.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _shared_train.maybe_start_virtual_display(args)
    _shared_train.configure_mujoco_gl_for_gif(args)
    gif_enabled = args.gif_interval_steps > 0 and _shared_train.can_enable_gif_capture()
    render_mode = "rgb_array" if gif_enabled else None

    print(f"[Info] env={args.env_name}  n_envs=1  device={device}")
    if args.xy_only:
        print(
            "[Info] FPVR AC xy_only enabled: "
            "phi/c use observation[:2], psi uses observation-only input, actor uses observation-only input + c_t."
        )
    if args.no_zca_whitening:
        print("[Info] FPVR AC no_zca_whitening enabled: actor/critic use raw phi features.")
    if args.normalize_obs:
        print("[Info] Observation normalization enabled.")

    run_dir, model_dir, gif_dir = build_run_paths(args)
    heatmap_dir = build_visit_heatmap_dir(run_dir)
    coverage_dir = build_coverage_dir(run_dir)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(gif_dir, exist_ok=True)
    if args.visit_heatmap_interval_steps > 0:
        os.makedirs(heatmap_dir, exist_ok=True)

    reward_type = args.reward_type if is_robotics_env_name(args.env_name) else None
    env = make_env(args.env_name, reward_type=reward_type, render_mode=render_mode)
    env = apply_episode_length_override(env, args.episode_length)
    obs_dim, act_dim = get_obs_act_specs(env)
    observation_start, observation_dim = infer_observation_slice(env, obs_dim)
    action_low, action_high = env.action_space.low, env.action_space.high
    fixed_init_position, fixed_init_cell = validate_init_position(env, args.init_position)
    coverage_tracker = FineGridCoverageTracker(
        env,
        args.bin_per_cell,
        args.coverage_interval_steps,
        coverage_dir,
    )
    visit_tracker = maybe_build_visit_tracker(env)
    if args.visit_heatmap_interval_steps > 0:
        if visit_tracker is None:
            print("[Heatmap] Disabled: maze metadata unavailable for this environment.")
        else:
            print(f"[Heatmap] Enabled: saving cumulative visit heatmaps every {args.visit_heatmap_interval_steps} steps.")
    print(
        "[Coverage] Enabled: "
        f"bin_per_cell={int(args.bin_per_cell)}  "
        f"snapshot_interval={int(args.coverage_interval_steps)}"
    )
    if fixed_init_position is not None:
        print(
            "[Info] Fixed init_position enabled: "
            f"cell=({fixed_init_cell[0]}, {fixed_init_cell[1]}) -> "
            f"xy=({fixed_init_position[0]:.3f}, {fixed_init_position[1]:.3f})"
        )
    if args.episode_length is not None:
        print(f"[Info] Episode length override enabled: {int(args.episode_length)} steps")

    agent = FPVRConditionedAC(
        obs_dim=obs_dim,
        act_dim=act_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
        fpvr_dim=args.fpvr_dim,
        hidden_dim=args.hidden_dim,
        actor_lr=args.actor_lr,
        psi_lr=args.psi_lr,
        alpha_lr=args.alpha_lr,
        gamma=args.gamma,
        psi_tau=args.psi_tau,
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
        no_zca_whitening=args.no_zca_whitening,
    )
    replay = FPVRACReplayBuffer(obs_dim=obs_dim, phi_dim=args.fpvr_dim, act_dim=act_dim, capacity=args.buffer_capacity)
    obs_normalizer = ObsNormalizer(obs_dim) if args.normalize_obs else None

    obs_raw, _ = reset_env_with_optional_init(env, fixed_init_position, seed=args.seed)
    obs_raw = np.asarray(obs_raw, dtype=np.float32)
    coverage_tracker.record(obs_raw[:2], step=0)
    record_xy_visit(visit_tracker, obs_raw[:2])
    if obs_normalizer is not None:
        obs_normalizer.update(obs_raw)
        obs = obs_normalizer.normalize(obs_raw)
    else:
        obs = obs_raw.astype(np.float32)

    phi_raw = agent.feature_module.encode_obs_raw(obs).squeeze(0)
    agent.feature_module.update_whitening_phi_buffer(phi_raw)
    phi = agent.feature_module.apply_whitening(phi_raw.unsqueeze(0)).squeeze(0)
    c_raw = torch.zeros(args.fpvr_dim, dtype=torch.float32, device=device)
    c_mass = torch.zeros(1, dtype=torch.float32, device=device)
    c = agent.memory_to_c(c_raw.unsqueeze(0), c_mass).squeeze(0)

    episode_return = 0.0
    episode_length = 0
    completed_returns: list[float] = []
    completed_lengths: list[int] = []

    next_gif_step = int(args.gif_interval_steps) if args.gif_interval_steps > 0 else None
    next_heatmap_step = int(args.visit_heatmap_interval_steps) if args.visit_heatmap_interval_steps > 0 else None
    gif_frames: list = []
    gif_active = False
    gif_count = 0
    gif_idx = 0

    next_save_step = int(args.save_every) if args.save_every > 0 else None
    next_log_step = int(args.log_interval)
    global_step = 0
    t_start = time.time()
    last_metrics: dict = {}

    while global_step < args.total_timesteps:
        if gif_enabled and next_gif_step is not None and not gif_active and global_step >= next_gif_step:
            gif_active = True
            gif_frames = []
            gif_count = 0
            gif_idx += 1
            print(f"[GIF] Start recording clip #{gif_idx} at step {global_step}")
            frame0, gif_enabled = _shared_train.try_render_frame(env, gif_enabled)
            if isinstance(frame0, np.ndarray):
                gif_frames.append(frame0.copy())
            if not gif_enabled:
                gif_active = False
                gif_frames = []
                gif_count = 0
                next_gif_step = None
                print("[GIF] Recording aborted immediately because first frame capture failed.")

        with torch.no_grad():
            action_env_t, action_norm_t, _ = agent.sample_action(
                obs,
                phi.unsqueeze(0),
                c.unsqueeze(0),
                deterministic=False,
            )
        action_env = action_env_t.squeeze(0).cpu().numpy()
        action_norm = action_norm_t.squeeze(0).cpu().numpy()

        next_obs_raw_step, reward, terminated, truncated, _ = env.step(action_env)
        done = bool(terminated or truncated)
        next_obs_for_buffer = np.asarray(next_obs_raw_step, dtype=np.float32)
        coverage_tracker.record(next_obs_for_buffer[:2], step=global_step + 1)
        record_xy_visit(visit_tracker, next_obs_for_buffer[:2])

        if gif_active:
            frame, gif_enabled = _shared_train.try_render_frame(env, gif_enabled)
            if isinstance(frame, np.ndarray):
                gif_frames.append(frame.copy())
            if not gif_enabled:
                gif_active = False
                gif_frames = []
                gif_count = 0
                next_gif_step = None

        episode_return += float(reward)
        episode_length += 1

        if obs_normalizer is not None:
            obs_normalizer.update(next_obs_for_buffer)
            next_obs_for_buffer_n = obs_normalizer.normalize(next_obs_for_buffer)
        else:
            next_obs_for_buffer_n = next_obs_for_buffer.astype(np.float32)

        next_phi_raw_store = agent.feature_module.encode_obs_raw(next_obs_for_buffer_n).squeeze(0)
        next_c_raw_store, next_c_mass_store = agent.update_memory(c_raw, c_mass, phi_raw)
        if done:
            next_c_raw_store = torch.zeros_like(c_raw)
            next_c_mass_store = torch.zeros_like(c_mass)

        replay.store(
            obs,
            c_raw.detach().cpu().numpy(),
            float(c_mass.item()),
            action_norm,
            next_obs_for_buffer_n,
            next_c_raw_store.detach().cpu().numpy(),
            float(next_c_mass_store.item()),
            float(done),
        )

        if done:
            completed_returns.append(float(episode_return))
            completed_lengths.append(int(episode_length))
            episode_return = 0.0
            episode_length = 0
            next_obs_online_raw, _ = reset_env_with_optional_init(env, fixed_init_position)
            next_obs_online_raw = np.asarray(next_obs_online_raw, dtype=np.float32)
            coverage_tracker.record(next_obs_online_raw[:2], step=global_step + 1)
            record_xy_visit(visit_tracker, next_obs_online_raw[:2])
            if obs_normalizer is not None:
                obs_normalizer.update(next_obs_online_raw)
                next_obs_online = obs_normalizer.normalize(next_obs_online_raw)
            else:
                next_obs_online = next_obs_online_raw.astype(np.float32)
            phi_raw = agent.feature_module.encode_obs_raw(next_obs_online).squeeze(0)
            agent.feature_module.update_whitening_phi_buffer(phi_raw)
            c_raw = torch.zeros_like(c_raw)
            c_mass = torch.zeros_like(c_mass)
        else:
            next_obs_online = next_obs_for_buffer_n
            phi_raw = next_phi_raw_store
            agent.feature_module.update_whitening_phi_buffer(phi_raw)
            c_raw = next_c_raw_store
            c_mass = next_c_mass_store

        obs = next_obs_online.astype(np.float32)
        phi = agent.feature_module.apply_whitening(phi_raw.unsqueeze(0)).squeeze(0)
        c = agent.memory_to_c(c_raw.unsqueeze(0), c_mass).squeeze(0)

        global_step += 1

        if global_step >= args.learning_starts and len(replay) >= args.batch_size:
            for _ in range(args.utd_ratio):
                batch = replay.sample(args.batch_size, device=device)
                last_metrics = agent.update(batch)

        if gif_active:
            gif_count += 1
            done_stop = bool(args.gif_stop_on_done and done)
            if gif_count >= args.gif_length or done_stop:
                path = os.path.join(gif_dir, f"step_{global_step:09d}_{gif_idx:03d}.gif")
                _shared_train.save_gif(gif_frames, path, args.gif_fps)
                gif_active = False
                gif_frames = []
                if next_gif_step is not None:
                    next_gif_step = global_step + args.gif_interval_steps

        if global_step >= next_log_step:
            elapsed = time.time() - t_start
            fps = global_step / max(elapsed, 1e-6)
            parts = [f"step={global_step}", f"fps={fps:.0f}"]
            if completed_returns:
                parts.append(f"ep_return={np.mean(completed_returns):.2f}")
                parts.append(f"ep_len={np.mean(completed_lengths):.0f}")
            if last_metrics:
                parts.append(f"qf={last_metrics.get('q_mean', 0.0):.4f}")
                parts.append(f"psi_loss={last_metrics.get('psi_loss', 0.0):.5f}")
                parts.append(f"alpha={last_metrics.get('alpha', 0.0):.4f}")
                parts.append(f"log_std_mean={last_metrics.get('log_std_mean', 0.0):.4f}")
                parts.append(f"std_mean={last_metrics.get('std_mean', 0.0):.4f}")
                parts.append(f"var_mean={last_metrics.get('var_mean', 0.0):.4f}")
                parts.append(f"c_norm={last_metrics.get('c_norm', 0.0):.4f}")
            parts.append(f"coverage_bins={len(coverage_tracker.visited_bins)}")
            print("[FPVR-AC] " + "  ".join(parts))
            completed_returns.clear()
            completed_lengths.clear()
            next_log_step = global_step + args.log_interval

        while next_heatmap_step is not None and global_step >= next_heatmap_step:
            if visit_tracker is not None:
                png_path = os.path.join(heatmap_dir, f"step_{next_heatmap_step:09d}.png")
                npy_path = os.path.join(heatmap_dir, f"step_{next_heatmap_step:09d}.npy")
                save_visit_heatmap(visit_tracker, png_path, npy_path)
            next_heatmap_step += args.visit_heatmap_interval_steps

        while next_save_step is not None and global_step >= next_save_step:
            ckpt = os.path.join(model_dir, f"checkpoint_{next_save_step}.pt")
            save_checkpoint(ckpt, agent, obs_normalizer, global_step, args)
            next_save_step += args.save_every

    save_checkpoint(os.path.join(run_dir, "final_model.pt"), agent, obs_normalizer, global_step, args)
    if gif_active:
        partial_path = os.path.join(gif_dir, f"step_{global_step:09d}_{gif_idx:03d}_partial.gif")
        _shared_train.save_gif(gif_frames, partial_path, args.gif_fps)
    coverage_tracker.finalize(global_step)
    if visit_tracker is not None and args.visit_heatmap_interval_steps > 0:
        final_png_path = os.path.join(heatmap_dir, f"step_{global_step:09d}_final.png")
        final_npy_path = os.path.join(heatmap_dir, f"step_{global_step:09d}_final.npy")
        save_visit_heatmap(visit_tracker, final_png_path, final_npy_path)
    print(f"FPVR-conditioned AC finished ({global_step} steps). Artifacts: {run_dir}")
    env.close()
    return {
        "run_dir": run_dir,
        "model_dir": model_dir,
        "gif_dir": gif_dir,
        "heatmap_dir": heatmap_dir if args.visit_heatmap_interval_steps > 0 else None,
        "coverage_dir": coverage_dir,
        "global_step": global_step,
        "final_model_path": os.path.join(run_dir, "final_model.pt"),
    }


def main():
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
