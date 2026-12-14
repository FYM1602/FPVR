"""SAC + FPVR training script for MuJoCo continuous-control environments."""
from __future__ import annotations

import atexit
import argparse
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from envs import ObsNormalizer, get_obs_act_specs, is_robotics_env_name, make_env
from fpvr import FPVRModule
from networks import SACGaussianActor
from replay_buffer import ReplayBuffer
from sac import SAC

try:
    import imageio
except Exception:
    imageio = None

_XVFB_PROC = None


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def build_arg_parser(add_help: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAC + FPVR for MuJoCo tasks.", add_help=add_help)
    # Environment
    p.add_argument("--env_name", type=str, default="Ant-v5")
    p.add_argument("--reward_type", type=str, default="dense", choices=["dense", "sparse"],
                   help="Robotics-only; ignored for locomotion envs.")
    p.add_argument("--normalize_obs", action="store_true",
                   help="Running observation normalization (recommended for locomotion).")
    p.add_argument("--n_envs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)

    # SAC
    p.add_argument("--total_timesteps", type=int, default=10_000_000)
    p.add_argument("--buffer_capacity", type=int, default=1_000_000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_starts", type=int, default=1_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--alpha_lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--init_alpha", type=float, default=0.2)
    p.add_argument("--alpha_min", type=float, default=0.0,
                   help="Lower bound for the learned entropy coefficient.")
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--utd_ratio", type=int, default=1,
                   help="Update-to-data ratio: gradient steps per env step.")
    p.add_argument("--her_k", type=int, default=0,
                   help="PointMaze future-goal HER relabels per real transition (0 disables).")
    p.add_argument("--reward_scale", type=float, default=1.0,
                   help="Scale environment and HER rewards used by the SAC critic only.")
    p.add_argument("--success_replay_fraction", type=float, default=0.0,
                   help="Fraction of each update batch drawn from real successful episodes.")
    p.add_argument("--exploration_baseline", choices=["none", "sr", "sp", "etd"], default="none",
                   help="Paper PointMaze exploration mechanism combined with the task SAC learner.")
    p.add_argument("--intrinsic_beta", type=float, default=0.1)
    p.add_argument("--intrinsic_dim", type=int, default=128)
    p.add_argument("--intrinsic_lr", type=float, default=1e-3)
    p.add_argument("--intrinsic_gamma", type=float, default=0.9)
    p.add_argument("--intrinsic_decay_start", type=int, default=10_000)
    p.add_argument("--intrinsic_decay_end", type=int, default=30_000)

    # FPVR
    p.add_argument("--use_fpvr", action="store_true",
                   help="Enable first-order FPVR behavior-policy tilt.")
    p.add_argument("--fpvr_beta", type=float, default=1000,
                   help="Strength of first-order FPVR behavior-policy shift.")
    p.add_argument("--fpvr_beta_decay_start", type=int, default=-1,
                   help="Env step at which linear FPVR beta decay starts (-1 disables).")
    p.add_argument("--fpvr_beta_decay_end", type=int, default=-1,
                   help="Env step at which FPVR beta reaches zero.")
    p.add_argument("--fpvr_only", action="store_true",
                   help="Ignore the actor prior in behavior sampling and use only the FPVR-driven first-order term.")
    p.add_argument("--fpvr_dim", type=int, default=256)
    p.add_argument("--fpvr_lambda_c", type=float, default=0.9)
    p.add_argument("--fpvr_sf_gamma", type=float, default=0.5)
    p.add_argument("--fpvr_sr_lr", type=float, default=1e-3)
    p.add_argument("--fpvr_sr_updates", type=int, default=4,
                   help="SR gradient steps per SAC update cycle.")
    p.add_argument("--fpvr_shift_limit", type=float, default=10.0,
                   help="Max L2 norm of first-order mean shift in pre-squash action space.")
    p.add_argument("--fpvr_whitening_buffer_capacity", type=int, default=100000,
                   help="Capacity of the recent-state buffer used only for FPVR whitening updates.")
    p.add_argument("--xy_only", action="store_true",
                   help="FPVR-only option: build SR/PR features from the first two observation dims (x, y) instead of the full observation.")

    # Logging / saving
    p.add_argument("--log_interval", type=int, default=5000,
                   help="Print metrics every N env steps.")
    p.add_argument("--save_every", type=int, default=1_000_000)
    p.add_argument("--save_dir", type=str, default="mujoco_sac/runs")
    p.add_argument("--run_name", type=str, default="sac_run")

    # GIF
    p.add_argument("--gif_interval_steps", type=int, default=20000,
                   help="Record a GIF every N env steps (0=disable).")
    p.add_argument("--gif_length", type=int, default=500)
    p.add_argument("--gif_fps", type=int, default=30)
    p.add_argument("--gif_stop_on_done", action="store_true",
                   help="End a GIF clip immediately when env 0 reaches done. Disabled by default so short-episode tasks can record multi-episode clips.")
    p.add_argument("--mujoco_gl", type=str, default="auto",
                   choices=["auto", "egl", "osmesa", "glfw"],
                   help="MuJoCo rendering backend to use for GIF capture. 'auto' picks egl on headless Linux.")
    return p


def parse_args(argv=None):
    return build_arg_parser().parse_args(argv)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fpvr_beta_at_step(args, step: int) -> float:
    """Fixed, predeclared exploration-to-exploitation schedule."""
    beta = float(args.fpvr_beta)
    start = int(getattr(args, "fpvr_beta_decay_start", -1))
    end = int(getattr(args, "fpvr_beta_decay_end", -1))
    if start < 0 or end <= start:
        return beta
    if step <= start:
        return beta
    if step >= end:
        return 0.0
    return beta * (1.0 - (float(step) - start) / float(end - start))


def intrinsic_scale_at_step(args, step: int) -> float:
    """Linearly remove task-independent bonuses so the final actor optimizes task reward."""
    start = int(getattr(args, "intrinsic_decay_start", -1))
    end = int(getattr(args, "intrinsic_decay_end", -1))
    if start < 0 or end <= start or step <= start:
        return 1.0
    if step >= end:
        return 0.0
    return float((end - step) / (end - start))


def save_checkpoint(path, sac_agent: SAC, fpvr: FPVRModule | None,
                    obs_normalizer: ObsNormalizer | None, step: int, args):
    payload: dict = {
        "sac": sac_agent.state_dict(),
        "step": step,
        "args": vars(args),
        "obs_normalizer": obs_normalizer.state_dict() if obs_normalizer else None,
    }
    if fpvr is not None:
        payload["fpvr_net"] = fpvr.net.state_dict()
        payload["fpvr_optim"] = fpvr.optim.state_dict()
        payload["fpvr_c_vec"] = fpvr.c_vec.detach().cpu()
        payload["fpvr_running_mean"] = fpvr.running_mean.detach().cpu()
        payload["fpvr_running_cov"] = fpvr.running_cov.detach().cpu()
        payload["fpvr_whitening_matrix"] = fpvr.whitening_matrix.detach().cpu()
        payload["fpvr_whitening_count"] = fpvr.whitening_update_count
    torch.save(payload, path)


def save_gif(frames, path, fps: int):
    if imageio is None:
        print(f"[GIF] imageio not available, cannot save GIF to {path}")
        return
    if len(frames) == 0:
        print(f"[GIF] No frames to save to {path}")
        return
    try:
        arrs = []
        for f in frames:
            f = np.asarray(f)
            if f.dtype != np.uint8:
                f = (f * 255).astype(np.uint8) if f.max() <= 1.0 else f.astype(np.uint8)
            arrs.append(f)
        if arrs:
            imageio.mimsave(path, arrs, fps=int(fps))
            print(f"[GIF] Saved {len(arrs)} frames -> {path}")
        else:
            print(f"[GIF] No valid frames to save to {path}")
    except Exception as e:
        print(f"[GIF] Failed: {e}")


def try_render_frame(env, gif_enabled: bool):
    if not gif_enabled:
        return None, False
    try:
        frame = env.render()
        return frame, True
    except Exception as e:  # pragma: no cover
        print(f"[GIF] Disabling GIF capture because rendering failed: {e}")
        return None, False


def stop_virtual_display():
    global _XVFB_PROC
    if _XVFB_PROC is None:
        return
    try:
        if _XVFB_PROC.poll() is None:
            _XVFB_PROC.terminate()
            _XVFB_PROC.wait(timeout=2.0)
    except Exception:
        try:
            _XVFB_PROC.kill()
        except Exception:
            pass
    finally:
        _XVFB_PROC = None


def maybe_start_virtual_display(args):
    global _XVFB_PROC
    if args.gif_interval_steps <= 0 or os.name == "nt":
        return
    if os.environ.get("DISPLAY", "").strip():
        return

    requested = str(getattr(args, "mujoco_gl", "auto")).strip().lower()
    current = os.environ.get("MUJOCO_GL", "").strip().lower()
    if requested in {"egl", "osmesa"} or current in {"egl", "osmesa"}:
        return

    xvfb_bin = shutil.which("Xvfb")
    if not xvfb_bin:
        return

    for display_id in range(99, 110):
        socket_path = f"/tmp/.X11-unix/X{display_id}"
        if os.path.exists(socket_path):
            continue
        try:
            proc = subprocess.Popen(
                [xvfb_bin, f":{display_id}", "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.2)
            if proc.poll() is None:
                _XVFB_PROC = proc
                os.environ["DISPLAY"] = f":{display_id}"
                if requested == "auto" and not current:
                    os.environ["MUJOCO_GL"] = "glfw"
                atexit.register(stop_virtual_display)
                print(f"[GIF] Started virtual display on DISPLAY=:{display_id}.")
                return
        except Exception:
            continue


def can_enable_gif_capture():
    mujoco_gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    display = os.environ.get("DISPLAY", "").strip()

    if os.name != "nt" and not display and mujoco_gl not in {"egl", "osmesa"}:
        print(
            "[GIF] Disabled before training: no DISPLAY detected and no offscreen "
            "backend selected. Try default auto mode with Xvfb available, or pass "
            "--mujoco_gl egl/osmesa explicitly."
        )
        return False
    return True


def configure_mujoco_gl_for_gif(args):
    if args.gif_interval_steps <= 0:
        return

    requested = str(getattr(args, "mujoco_gl", "auto")).strip().lower()
    current = os.environ.get("MUJOCO_GL", "").strip().lower()
    display = os.environ.get("DISPLAY", "").strip()
    if requested in {"egl", "osmesa", "glfw"}:
        if current != requested:
            os.environ["MUJOCO_GL"] = requested
            print(f"[GIF] Set MUJOCO_GL={requested} from --mujoco_gl.")
        return
    if os.name != "nt" and not display and not current:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ.setdefault("EGL_LOG_LEVEL", "fatal")
        print("[GIF] Headless Linux detected; auto-setting MUJOCO_GL=egl for offscreen rendering.")


def sanitize_name(name: str) -> str:
    text = str(name).strip().replace("\\", "_").replace("/", "_")
    out = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_", "."}:
            out.append(ch)
        else:
            out.append("_")
    cleaned = "".join(out).strip("._")
    return cleaned or "run"


def build_run_paths(args) -> tuple[str, str, str]:
    if not hasattr(args, "run_timestamp"):
        args.run_timestamp = time.strftime("%Y%m%d_%H%M%S")
    env_tag = sanitize_name(args.env_name)
    baseline = str(getattr(args, "exploration_baseline", "none"))
    algo_tag = "sac_fpvr" if args.use_fpvr else (f"sac_{baseline}" if baseline != "none" else "sac")
    run_tag = sanitize_name(args.run_name)
    run_dir_name = f"{args.run_timestamp}__{env_tag}__{algo_tag}__{run_tag}"
    run_dir = os.path.join(args.save_dir, run_dir_name)
    model_dir = os.path.join(run_dir, "models")
    gif_dir = os.path.join(run_dir, "gifs")
    return run_dir, model_dir, gif_dir


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run_training(args, step_callback=None, extra_log_metrics_fn=None) -> dict:
    n_envs = max(1, args.n_envs)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    maybe_start_virtual_display(args)
    configure_mujoco_gl_for_gif(args)
    gif_enabled = args.gif_interval_steps > 0 and can_enable_gif_capture()
    render_mode = "rgb_array" if gif_enabled else None

    print(f"[Info] env={args.env_name}  n_envs={n_envs}  device={device}")
    if args.use_fpvr:
        print(f"[Info] FPVR enabled: beta={args.fpvr_beta}  dim={args.fpvr_dim}")
        if args.xy_only:
            print("[Info] FPVR xy_only enabled: SR/PR features use only obs[:2].")
        if args.fpvr_only:
            print("[Info] FPVR-only behavior mode enabled.")
    else:
        print("[Info] Pure SAC (FPVR disabled).")
    exploration_baseline = str(getattr(args, "exploration_baseline", "none")).lower()
    if args.use_fpvr and exploration_baseline != "none":
        raise ValueError("Use either FPVR or an intrinsic paper baseline, not both.")
    if exploration_baseline != "none":
        print(f"[Info] Task SAC exploration baseline={exploration_baseline} beta={args.intrinsic_beta}")
    if args.normalize_obs:
        print("[Info] Observation normalization enabled.")

    # --- Directories ---
    run_dir, model_dir, gif_dir = build_run_paths(args)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(gif_dir, exist_ok=True)

    # --- Environments ---
    reward_type = args.reward_type if is_robotics_env_name(args.env_name) else None
    envs = [make_env(args.env_name, reward_type=reward_type, render_mode=render_mode)
            for _ in range(n_envs)]
    tmp = envs[0]
    obs_dim, act_dim = get_obs_act_specs(tmp)
    action_low, action_high = tmp.action_space.low, tmp.action_space.high

    # --- Models ---
    actor = SACGaussianActor(obs_dim, act_dim, action_low, action_high,
                             hidden_dim=args.hidden_dim).to(device)
    sac_agent = SAC(actor, obs_dim, act_dim, device,
                    hidden_dim=args.hidden_dim, lr=args.lr, alpha_lr=args.alpha_lr,
                    gamma=args.gamma, tau=args.tau, init_alpha=args.init_alpha,
                    alpha_min=args.alpha_min)

    buffer = ReplayBuffer(
        obs_dim, act_dim, capacity=args.buffer_capacity,
        her_k=args.her_k, her_reward_scale=args.reward_scale, n_envs=n_envs,
        success_replay_fraction=args.success_replay_fraction,
    )

    fpvr: FPVRModule | None = None
    if args.use_fpvr:
        fpvr = FPVRModule(
            obs_dim=obs_dim, act_dim=act_dim, device=device,
            fpvr_dim=args.fpvr_dim, sr_lr=args.fpvr_sr_lr,
            lambda_c=args.fpvr_lambda_c, sf_gamma=args.fpvr_sf_gamma,
            sr_batch_size=args.batch_size,
            sr_update_after=args.learning_starts,
            sr_updates_per_iter=args.fpvr_sr_updates,
            n_envs=n_envs,
            shift_limit=args.fpvr_shift_limit,
            whitening_buffer_capacity=args.fpvr_whitening_buffer_capacity,
            xy_only=args.xy_only,
        )

    intrinsic_module = None
    etd_explorers = []
    if exploration_baseline in {"sr", "sp"}:
        pointmaze_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "point_maze_fpvr"))
        if pointmaze_dir not in sys.path:
            sys.path.insert(0, pointmaze_dir)
        from intrinsic_sac import SPIntrinsicModule, SRIntrinsicModule
        module_cls = SRIntrinsicModule if exploration_baseline == "sr" else SPIntrinsicModule
        intrinsic_module = module_cls(
            obs_dim=obs_dim, act_dim=act_dim, feature_dim=args.intrinsic_dim,
            hidden_dim=args.hidden_dim, device=device, gamma_sf=args.intrinsic_gamma,
            target_tau=args.tau, beta=args.intrinsic_beta, reward_eps=1e-6,
            aux_coef=1.0, lr=args.intrinsic_lr,
        )
    elif exploration_baseline == "etd":
        pointmaze_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "point_maze_fpvr"))
        if pointmaze_dir not in sys.path:
            sys.path.insert(0, pointmaze_dir)
        from etd_explorer import ETDExplorer
        for env_id in range(n_envs):
            explorer = ETDExplorer(
                actor_obs_dim=obs_dim, reward_obs_dim=2, act_dim=act_dim,
                action_low=action_low, action_high=action_high, device=device,
                hidden_dim=args.hidden_dim, feature_dim=args.intrinsic_dim,
                sac_lr=args.lr, alpha_lr=args.alpha_lr, intrinsic_lr=args.intrinsic_lr,
                gamma_q=args.gamma, sac_tau=args.tau, init_alpha=args.init_alpha,
                alpha_min=args.alpha_min, beta=args.intrinsic_beta,
                reward_warmup_steps=args.learning_starts,
            )
            if etd_explorers:
                # Episodic memories and running reward statistics remain per-env,
                # while all environments train one shared ETD representation.
                explorer.distance_model = etd_explorers[0].distance_model
                explorer.distance_optim = etd_explorers[0].distance_optim
            etd_explorers.append(explorer)

    obs_normalizer = ObsNormalizer(obs_dim) if args.normalize_obs else None

    # --- Initial obs ---
    obs_raw = np.stack([envs[i].reset(seed=args.seed + i)[0] for i in range(n_envs)],
                       axis=0).astype(np.float32)
    if step_callback is not None:
        step_callback(obs_raw.copy(), global_step=0, kind="initial")
    if obs_normalizer is not None:
        obs_normalizer.update(obs_raw)
        obs = obs_normalizer.normalize(obs_raw)
    else:
        obs = obs_raw
    if fpvr is not None:
        fpvr.update_whitening_obs_buffer(obs)
    for env_id, explorer in enumerate(etd_explorers):
        explorer.start_episode(obs[env_id], step=0)

    env_ids_np = np.arange(n_envs, dtype=np.int64)
    episode_returns = np.zeros(n_envs, dtype=np.float64)
    episode_lengths = np.zeros(n_envs, dtype=np.int32)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []

    # --- GIF state ---
    next_gif_step = int(args.gif_interval_steps) if args.gif_interval_steps > 0 else None
    gif_frames: list = []
    gif_active = False
    gif_count = 0
    gif_idx = 0

    next_save_step = int(args.save_every) if args.save_every > 0 else None
    next_log_step = int(args.log_interval)
    global_step = 0
    update_count = 0
    t_start = time.time()
    fpvr_shift_mean = 0.0
    fpvr_grad_mean = 0.0
    fpvr_actor_mu_mean = 0.0
    fpvr_shift_ratio_mean = 0.0
    intrinsic_reward_mean = 0.0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    while global_step < args.total_timesteps:
        fpvr_beta_now = fpvr_beta_at_step(args, global_step)
        intrinsic_scale_now = intrinsic_scale_at_step(args, global_step)
        obs_t = torch.from_numpy(obs).float().to(device)
        env_ids_t = torch.from_numpy(env_ids_np).to(device)

        # --- Select actions ---
        if global_step < args.learning_starts:
            # Random exploration during warmup
            action_env_np = np.stack(
                [envs[i].action_space.sample() for i in range(n_envs)], axis=0
            ).astype(np.float32)
            action_env_t = torch.from_numpy(action_env_np).to(device)
            action_norm_t = actor.action_tf.to_normalized(action_env_t)
            fpvr_info = None
        else:
            with torch.no_grad():
                if fpvr is not None:
                    action_env_t, action_norm_t, fpvr_info = fpvr.sample_behavior_action(
                        actor,
                        obs_t,
                        beta=fpvr_beta_now,
                        env_ids=env_ids_t,
                        fpvr_only=args.fpvr_only,
                    )
                else:
                    action_env_t, action_norm_t, _ = actor.sample(obs_t)
                    fpvr_info = None

        action_env_np = action_env_t.cpu().numpy()
        action_norm_np = action_norm_t.cpu().numpy()

        # --- Compute FPVR penalty / features ---
        fpvr_pen_np = np.zeros(n_envs, dtype=np.float32)
        phi_tilde = None
        if fpvr is not None:
            if fpvr_info is None:
                with torch.no_grad():
                    penalty_raw, phi_tilde = fpvr.compute_penalty(
                        obs_t,
                        action_norm_t,
                        env_ids=env_ids_t,
                    )
            else:
                penalty_raw = fpvr_info["penalty"]
                phi_tilde = fpvr_info["phi_tilde"]
                fpvr_shift_mean = float(fpvr_info["shift_norm"].mean().item())
                fpvr_grad_mean = float(fpvr_info["grad_norm"].mean().item())
                fpvr_actor_mu_mean = float(fpvr_info["base_mu_norm"].mean().item())
                fpvr_shift_ratio_mean = float(fpvr_info["shift_ratio"].mean().item())
            fpvr_pen_np = penalty_raw.cpu().numpy()

        # --- GIF start ---
        if gif_enabled and next_gif_step is not None and not gif_active and global_step >= next_gif_step:
            gif_active = True
            gif_frames = []
            gif_count = 0
            gif_idx += 1
            print(f"[GIF] Start recording clip #{gif_idx} at step {global_step}")
            frame0, gif_enabled = try_render_frame(envs[0], gif_enabled)
            if isinstance(frame0, np.ndarray):
                gif_frames.append(frame0.copy())
            if not gif_enabled:
                gif_active = False
                gif_frames = []
                gif_count = 0
                next_gif_step = None
                print("[GIF] Recording aborted immediately because first frame capture failed.")

        # --- Step environments ---
        next_obs_raw = np.zeros_like(obs)
        next_obs_for_buffer = np.zeros_like(obs)
        rewards = np.zeros(n_envs, dtype=np.float32)
        task_rewards = np.zeros(n_envs, dtype=np.float32)
        intrinsic_rewards = np.zeros(n_envs, dtype=np.float32)
        dones = np.zeros(n_envs, dtype=np.float32)
        for i in range(n_envs):
            o2, r, term, trun, _ = envs[i].step(action_env_np[i])
            next_obs_raw[i] = o2
            next_obs_for_buffer[i] = o2
            rewards[i] = r
            task_rewards[i] = r
            done = term or trun
            dones[i] = float(done)
            episode_returns[i] += r
            episode_lengths[i] += 1

            # GIF capture (env 0 only)
            if gif_active and i == 0:
                frame, gif_enabled = try_render_frame(envs[0], gif_enabled)
                if isinstance(frame, np.ndarray):
                    gif_frames.append(frame.copy())
                if not gif_enabled:
                    gif_active = False
                    gif_frames = []
                    gif_count = 0
                    next_gif_step = None

            if done:
                completed_returns.append(float(episode_returns[i]))
                completed_lengths.append(int(episode_lengths[i]))
                episode_returns[i] = 0.0
                episode_lengths[i] = 0
                reset_obs, _ = envs[i].reset()
                next_obs_raw[i] = reset_obs

        if intrinsic_module is not None:
            with torch.no_grad():
                obs_intr_t = torch.from_numpy(obs).float().to(device)
                next_intr_t = torch.from_numpy(next_obs_for_buffer).float().to(device)
                if exploration_baseline == "sr":
                    intrinsic_rewards = intrinsic_module.intrinsic_reward(next_intr_t).cpu().numpy()
                else:
                    intrinsic_rewards = intrinsic_module.intrinsic_reward(
                        obs_intr_t, action_norm_t, next_intr_t
                    ).cpu().numpy()
        elif etd_explorers:
            for env_id, explorer in enumerate(etd_explorers):
                intrinsic_rewards[env_id] = explorer.intrinsic_reward(
                    next_obs_for_buffer[env_id], step=global_step + n_envs
                )
                explorer.append_episode_state(next_obs_for_buffer[env_id], step=global_step + n_envs)
                if dones[env_id] > 0:
                    explorer.reset_episode(next_obs_raw[env_id], step=global_step + n_envs)
        intrinsic_reward_mean = float(np.mean(intrinsic_rewards))

        # --- Normalize ---
        if obs_normalizer is not None:
            obs_normalizer.update(next_obs_for_buffer)
            done_mask = dones.astype(bool)
            if np.any(done_mask):
                obs_normalizer.update(next_obs_raw[done_mask])
            next_obs_for_buffer_n = obs_normalizer.normalize(next_obs_for_buffer)
        else:
            next_obs_for_buffer_n = next_obs_for_buffer
        if fpvr is not None:
            fpvr.update_whitening_obs_buffer(next_obs_for_buffer_n)

        # --- Store transitions ---
        for i in range(n_envs):
            learning_reward = rewards[i] * args.reward_scale + intrinsic_scale_now * intrinsic_rewards[i]
            buffer.store(obs[i], action_norm_np[i], learning_reward,
                         next_obs_for_buffer_n[i], dones[i], fpvr_pen_np[i], env_id=i,
                         success_signal=task_rewards[i])

        # --- Update FPVR c-vec ---
        if fpvr is not None and phi_tilde is not None:
            fpvr.update_c(phi_tilde, env_ids=env_ids_t)
            done_ids = env_ids_np[dones.astype(bool)]
            if len(done_ids) > 0:
                fpvr.reset_c(done_ids)

        global_step += n_envs
        if step_callback is not None:
            step_callback(next_obs_for_buffer.copy(), global_step=global_step, kind="transition")

        # --- Advance obs ---
        obs = obs_normalizer.normalize(next_obs_raw) if obs_normalizer else next_obs_raw.astype(np.float32)

        # --- SAC + FPVR updates ---
        if global_step >= args.learning_starts and len(buffer) >= args.batch_size:
            for _ in range(args.utd_ratio):
                batch = buffer.sample(args.batch_size, device=device)
                sac_metrics = sac_agent.update(batch)
                update_count += 1

            if fpvr is not None and update_count % 4 == 0:
                fpvr.train_sr(
                    buffer,
                    actor,
                    beta=fpvr_beta_now,
                    fpvr_only=args.fpvr_only,
                )
            if intrinsic_module is not None and update_count % 4 == 0:
                intrinsic_metrics = intrinsic_module.update(buffer.sample(args.batch_size, device=device), actor)
                sac_metrics.update(intrinsic_metrics)
            if etd_explorers and update_count % 4 == 0:
                explorer_idx = (update_count // 4) % len(etd_explorers)
                sac_metrics.update(etd_explorers[explorer_idx].update(
                    buffer, batch_size=args.batch_size, utd_ratio=1, update_sac=False
                ))

        # --- GIF ---
        if gif_active:
            gif_count += 1
            done_stop = bool(args.gif_stop_on_done and dones[0] > 0)
            if gif_count >= args.gif_length or done_stop:
                path = os.path.join(gif_dir, f"step_{global_step:09d}_{gif_idx:03d}.gif")
                save_gif(gif_frames, path, args.gif_fps)
                gif_active = False
                gif_frames = []
                if next_gif_step is not None:
                    next_gif_step = global_step + args.gif_interval_steps

        # --- Logging ---
        if global_step >= next_log_step:
            elapsed = time.time() - t_start
            fps = global_step / max(elapsed, 1e-6)
            parts = [f"step={global_step}", f"fps={fps:.0f}"]
            with torch.no_grad():
                obs_log_t = torch.from_numpy(obs).float().to(device)
                _, actor_log_std_t, actor_std_t = actor.dist_params(obs_log_t)
                actor_var_t = actor_std_t.pow(2)
                parts.append(f"log_std_mean={actor_log_std_t.mean().item():.4f}")
                parts.append(f"std_mean={actor_std_t.mean().item():.4f}")
                parts.append(f"var_mean={actor_var_t.mean().item():.4f}")
            if completed_returns:
                parts.append(f"ep_return={np.mean(completed_returns):.2f}")
                parts.append(f"ep_len={np.mean(completed_lengths):.0f}")
            if global_step >= args.learning_starts:
                parts.append(f"q={sac_metrics.get('q_mean', 0):.2f}")
                parts.append(f"alpha={sac_metrics.get('alpha', 0):.4f}")
                parts.append(f"critic_loss={sac_metrics.get('critic_loss', 0):.4f}")
                if fpvr is not None:
                    sr = fpvr.last_stats.get("sr_loss", 0)
                    parts.append(f"sr_loss={sr:.5f}")
                    parts.append(f"fpvr_pen={fpvr_pen_np.mean():.4f}")
                    parts.append(f"fpvr_shift={fpvr_shift_mean:.4f}")
                    parts.append(f"fpvr_grad={fpvr_grad_mean:.4f}")
                    parts.append(f"actor_mu={fpvr_actor_mu_mean:.4f}")
                    parts.append(f"shift_ratio={fpvr_shift_ratio_mean:.4f}")
                    parts.append(f"fpvr_beta={fpvr_beta_now:.2f}")
                if exploration_baseline != "none":
                    parts.append(f"intrinsic_reward={intrinsic_reward_mean:.4f}")
                    parts.append(f"intrinsic_scale={intrinsic_scale_now:.3f}")
            if extra_log_metrics_fn is not None:
                extra_metrics = extra_log_metrics_fn()
                if extra_metrics:
                    for key, value in extra_metrics.items():
                        if isinstance(value, (float, np.floating)):
                            parts.append(f"{key}={float(value):.4f}")
                        elif isinstance(value, (int, np.integer)):
                            parts.append(f"{key}={int(value)}")
                        else:
                            parts.append(f"{key}={value}")
            print("[SAC] " + "  ".join(parts))
            completed_returns.clear()
            completed_lengths.clear()
            next_log_step = global_step + args.log_interval

        # --- Checkpoint ---
        while next_save_step is not None and global_step >= next_save_step:
            ckpt = os.path.join(model_dir, f"checkpoint_{next_save_step}.pt")
            save_checkpoint(ckpt, sac_agent, fpvr, obs_normalizer, global_step, args)
            next_save_step += args.save_every

    # --- Final save ---
    save_checkpoint(os.path.join(run_dir, "final_model.pt"),
                    sac_agent, fpvr, obs_normalizer, global_step, args)
    if gif_active:
        partial_path = os.path.join(gif_dir, f"step_{global_step:09d}_{gif_idx:03d}_partial.gif")
        save_gif(gif_frames, partial_path, args.gif_fps)
    print(f"Training finished ({global_step} steps). Artifacts: {run_dir}")
    for e in envs:
        e.close()
    return {
        "run_dir": run_dir,
        "model_dir": model_dir,
        "gif_dir": gif_dir,
        "global_step": global_step,
        "final_model_path": os.path.join(run_dir, "final_model.pt"),
    }


def main():
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
