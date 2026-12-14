"""PPO-based ETD runner for PointMaze coverage benchmark."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(THIS_DIR)
MUJOCO_SAC_DIR = os.path.join(WORKSPACE_ROOT, "mujoco_sac")
if MUJOCO_SAC_DIR not in sys.path:
    sys.path.insert(0, MUJOCO_SAC_DIR)

from envs import get_obs_act_specs

from etd_ppo_buffer import ETDPPORolloutBuffer
from etd_ppo_policy import RecurrentGaussianActorCritic
from etd_tdd import TDDModel
from train_fpvr_ac import infer_observation_slice, validate_init_position


@dataclass
class ETDPPOConfig:
    rollout_steps: int = 512
    n_epochs: int = 4
    model_n_epochs: int = 4
    clip_range: float = 0.2
    clip_range_vf: float | None = None
    ent_coef: float = 0.0
    pg_coef: float = 1.0
    vf_coef: float = 0.5
    gae_lambda: float = 0.95
    target_kl: float | None = None
    tdd_aggregate_fn: str = "min"
    tdd_energy_fn: str = "mrn_pot"
    tdd_loss_fn: str = "infonce_backward"
    tdd_logsumexp_coef: float = 0.1
    max_grad_norm: float = 0.5
    reward_obs_space: str = "xy"
    reward_norm_mode: str = "std_only"
    memory_reset_interval_steps: int = 2000


class ETDPPORunner:
    def __init__(
        self,
        env,
        tracker,
        args,
        seed: int,
        fixed_init_position,
        fixed_init_cell,
        select_observation_only,
        reset_fixed_env,
        maybe_log,
        save_method_summary,
        method_dir: str,
    ):
        self.env = env
        self.tracker = tracker
        self.args = args
        self.seed = int(seed)
        self.fixed_init_position = fixed_init_position
        self.fixed_init_cell = fixed_init_cell
        self.select_observation_only = select_observation_only
        self.reset_fixed_env = reset_fixed_env
        self.maybe_log = maybe_log
        self.save_method_summary = save_method_summary
        self.method_dir = method_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        obs_dim, act_dim = get_obs_act_specs(env)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.observation_start, self.observation_dim = infer_observation_slice(env, obs_dim)
        self.reward_observation_dim = 2
        self.action_low = env.action_space.low
        self.action_high = env.action_space.high
        self.cfg = ETDPPOConfig(
            rollout_steps=int(getattr(args, "etd_rollout_steps", 512)),
            n_epochs=int(getattr(args, "etd_n_epochs", 4)),
            model_n_epochs=int(getattr(args, "etd_model_n_epochs", 4)),
            clip_range=float(getattr(args, "etd_clip_range", 0.2)),
            clip_range_vf=getattr(args, "etd_clip_range_vf", None),
            ent_coef=float(getattr(args, "etd_ent_coef", 0.0)),
            pg_coef=float(getattr(args, "etd_pg_coef", 1.0)),
            vf_coef=float(getattr(args, "etd_vf_coef", 0.5)),
            gae_lambda=float(getattr(args, "etd_gae_lambda", 0.95)),
            target_kl=getattr(args, "etd_target_kl", None),
            tdd_aggregate_fn=str(getattr(args, "etd_tdd_aggregate_fn", "min")),
            tdd_energy_fn=str(getattr(args, "etd_tdd_energy_fn", "mrn_pot")),
            tdd_loss_fn=str(getattr(args, "etd_tdd_loss_fn", "infonce_backward")),
            tdd_logsumexp_coef=float(getattr(args, "etd_tdd_logsumexp_coef", 0.1)),
            max_grad_norm=float(getattr(args, "etd_max_grad_norm", 0.5)),
            reward_obs_space=str(getattr(args, "etd_reward_obs_space", "xy")),
            reward_norm_mode=str(getattr(args, "etd_reward_norm_mode", "std_only")),
            memory_reset_interval_steps=int(getattr(args, "etd_memory_reset_interval_steps", 2000)),
        )
        if self.cfg.reward_obs_space == "observation":
            self.reward_observation_dim = self.observation_dim
        elif self.cfg.reward_obs_space != "xy":
            raise ValueError(f"Unsupported ETD reward observation space: {self.cfg.reward_obs_space}")

        self.policy = RecurrentGaussianActorCritic(
            obs_dim=self.observation_dim,
            act_dim=self.act_dim,
            action_low=self.action_low,
            action_high=self.action_high,
            hidden_dim=self.args.hidden_dim,
            gru_layers=int(getattr(args, "etd_gru_layers", 1)),
        ).to(self.device)
        self.policy_optim = torch.optim.Adam(self.policy.parameters(), lr=self.args.critic_lr)
        self.tdd = TDDModel(
            obs_dim=self.reward_observation_dim,
            feature_dim=int(getattr(args, "etd_model_features_dim", self.args.feature_dim)),
            latent_dim=int(getattr(args, "etd_latent_dim", 64)),
            hidden_dim=self.args.hidden_dim,
            device=self.device,
            learning_rate=self.args.intrinsic_lr,
            aggregate_fn=self.cfg.tdd_aggregate_fn,
            energy_fn=self.cfg.tdd_energy_fn,
            loss_fn=self.cfg.tdd_loss_fn,
            logsumexp_coef=self.cfg.tdd_logsumexp_coef,
            max_grad_norm=self.cfg.max_grad_norm,
        ).to(self.device)

        self.rollout_buffer = ETDPPORolloutBuffer(
            rollout_steps=self.cfg.rollout_steps,
            actor_obs_dim=self.observation_dim,
            model_obs_dim=self.reward_observation_dim,
            act_dim=self.act_dim,
            hidden_dim=self.args.hidden_dim,
            gamma=float(getattr(self.args, "gamma_q", 0.99)),
            gae_lambda=self.cfg.gae_lambda,
            pair_discount=float(getattr(self.args, "etd_pair_discount", 0.99)),
            int_rew_coef=float(self.args.intrinsic_beta),
            int_rew_norm_mode=self.cfg.reward_norm_mode,
            int_rew_clip=float(getattr(self.args, "etd_reward_clip", 1.0)),
            int_rew_eps=float(self.args.intrinsic_eps),
        )
        self.last_metrics: dict = {}
        self.policy_mem = self.policy.initial_memory(1, self.device)
        self.episodic_obs_history = None
        self.memory_reset_count = 0

    def _select_policy_obs(self, obs_full: np.ndarray) -> np.ndarray:
        return self.select_observation_only(obs_full, self.observation_start, self.observation_dim)

    def _select_reward_obs(self, policy_obs: np.ndarray) -> np.ndarray:
        policy_obs = np.asarray(policy_obs, dtype=np.float32).reshape(-1)
        if self.cfg.reward_obs_space == "xy":
            return policy_obs[:2].astype(np.float32, copy=False)
        return policy_obs.astype(np.float32, copy=False)

    def _reset_env(self, seed: int | None):
        obs_full, _ = self.reset_fixed_env(self.env, seed=seed, fixed_init_position=self.fixed_init_position)
        obs = self._select_policy_obs(obs_full)
        return obs

    def _reset_memory_summary(self):
        self.policy_mem = self.policy.initial_memory(1, self.device)
        self.episodic_obs_history = None
        self.memory_reset_count += 1

    def _train_epoch(self):
        metrics_accum: dict[str, list[float]] = {}
        continue_training = True
        max_epochs = max(self.cfg.n_epochs, self.cfg.model_n_epochs)
        for epoch in range(max_epochs):
            for batch in self.rollout_buffer.get(self.args.batch_size, self.device):
                if epoch < self.cfg.model_n_epochs:
                    tdd_metrics = self.tdd.optimize(batch)
                    for k, v in tdd_metrics.items():
                        metrics_accum.setdefault(k, []).append(float(v))

                if epoch < self.cfg.n_epochs:
                    values, log_prob, entropy, _ = self.policy.evaluate_actions(
                        batch.actor_obs,
                        batch.actions,
                        batch.last_policy_mems,
                    )
                    values = values.flatten()
                    advantages = batch.advantages
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                    ratio = torch.exp(log_prob - batch.old_log_prob)
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range)
                    policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                    clip_fraction = torch.mean((torch.abs(ratio - 1.0) > self.cfg.clip_range).float()).item()

                    if self.cfg.clip_range_vf is None:
                        values_pred = values
                    else:
                        clip_vf = float(self.cfg.clip_range_vf)
                        values_pred = batch.old_values + torch.clamp(values - batch.old_values, -clip_vf, clip_vf)
                    value_loss = F.mse_loss(batch.returns, values_pred)

                    if entropy is None:
                        entropy_loss = torch.mean(log_prob)
                    else:
                        entropy_loss = -torch.mean(entropy)

                    loss = (
                        self.cfg.pg_coef * policy_loss
                        + self.cfg.ent_coef * entropy_loss
                        + self.cfg.vf_coef * value_loss
                    )
                    with torch.no_grad():
                        log_ratio = log_prob - batch.old_log_prob
                        approx_kl_div = torch.mean((torch.exp(log_ratio) - 1.0) - log_ratio).item()
                    if self.cfg.target_kl is not None and approx_kl_div > 1.5 * float(self.cfg.target_kl):
                        continue_training = False
                        break

                    self.policy_optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=self.cfg.max_grad_norm)
                    self.policy_optim.step()

                    step_metrics = {
                        "policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy_loss": float(entropy_loss.item()),
                        "clip_fraction": float(clip_fraction),
                        "approx_kl_div": float(approx_kl_div),
                        "adv_mean": float(advantages.mean().item()),
                        "adv_std": float(advantages.std().item()),
                    }
                    for k, v in step_metrics.items():
                        metrics_accum.setdefault(k, []).append(v)
            if not continue_training:
                break

        summary = {}
        for key, values in metrics_accum.items():
            if values:
                summary[key] = float(np.mean(values))
        return summary

    def run(self) -> dict:
        obs = self._reset_env(seed=self.seed)
        self.tracker.record(obs[:2], step=0)
        global_step = 0
        reset_count = 0
        episode_start = 1.0

        while global_step < self.args.episode_length:
            self.rollout_buffer.reset()
            rollout_steps = min(self.cfg.rollout_steps, self.args.episode_length - global_step)
            self.rollout_buffer.rollout_steps = int(rollout_steps)
            self.rollout_buffer.reset()

            for _ in range(rollout_steps):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    output = self.policy.act(obs_t, self.policy_mem, deterministic=False)
                action_env = output.action_env.squeeze(0).cpu().numpy()
                action_norm = output.action_norm.squeeze(0).cpu().numpy()
                value = float(output.value.squeeze(0).item())
                log_prob = float(output.log_prob.squeeze(0).item())
                last_policy_mem = self.policy_mem.clone()

                next_obs_full, _, terminated, truncated, _ = self.env.step(action_env)
                done = bool(terminated or truncated)
                next_obs_full = np.asarray(next_obs_full, dtype=np.float32)
                next_obs = self._select_policy_obs(next_obs_full)
                reward_obs = self._select_reward_obs(obs)
                next_reward_obs = self._select_reward_obs(next_obs)
                self.tracker.record(next_obs[:2], step=global_step + 1)

                intrinsic_reward_raw, self.episodic_obs_history = self.tdd.get_intrinsic_reward(
                    curr_obs=reward_obs,
                    next_obs=next_reward_obs,
                    obs_history=self.episodic_obs_history,
                )

                self.rollout_buffer.add(
                    actor_obs=obs,
                    model_obs=reward_obs,
                    action=action_norm,
                    reward=0.0,
                    intrinsic_reward_raw=intrinsic_reward_raw,
                    episode_start=episode_start,
                    episode_done=float(done),
                    value=value,
                    log_prob=log_prob,
                    last_policy_mem=last_policy_mem,
                )

                self.policy_mem = output.next_memory.detach()
                global_step += 1
                episode_start = 0.0

                if done:
                    reset_count += 1
                    if global_step < self.args.episode_length:
                        obs = self._reset_env(seed=None)
                        self.tracker.record(obs[:2], step=global_step)
                        self._reset_memory_summary()
                        episode_start = 1.0
                    else:
                        obs = next_obs
                else:
                    obs = next_obs
                    if (
                        self.cfg.memory_reset_interval_steps > 0
                        and global_step > 0
                        and global_step % self.cfg.memory_reset_interval_steps == 0
                    ):
                        # PointMaze episodes are extremely long, so periodically
                        # reset ETD's episodic memory to preserve novelty pressure.
                        self._reset_memory_summary()

                if self.args.log_interval > 0 and global_step % self.args.log_interval == 0 and self.last_metrics:
                    self.maybe_log("ETD", global_step, self.args.episode_length, self.tracker, self.last_metrics, reset_count)

                if global_step >= self.args.episode_length:
                    break

            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                last_value, _ = self.policy.value(obs_t, self.policy_mem)
            self.rollout_buffer.compute_intrinsic_rewards()
            self.rollout_buffer.compute_returns_and_advantage(
                last_value=float(last_value.squeeze(0).item()),
                last_done=1.0 if episode_start > 0.5 else 0.0,
            )
            self.rollout_buffer.compute_future_states()
            self.last_metrics = self._train_epoch()
            self.last_metrics.update(
                {
                    "etd_int_rew_mean": float(np.mean(self.rollout_buffer.intrinsic_rewards[: self.rollout_buffer.pos])),
                    "etd_int_rew_std": float(np.std(self.rollout_buffer.intrinsic_rewards[: self.rollout_buffer.pos])),
                    "etd_int_rew_raw_mean": float(np.mean(self.rollout_buffer.intrinsic_rewards_raw[: self.rollout_buffer.pos])),
                    "etd_memory_resets": float(self.memory_reset_count),
                }
            )

        self.tracker.finalize(self.args.episode_length)
        self.env.close()
        result = {
            "method": "etd",
            "seed": int(self.seed),
            "episode_length": int(self.args.episode_length),
            "final_unique_bin_coverage": int(len(self.tracker.visited_bins)),
            "final_windowed_unique_bin_coverage": int(self.tracker.windowed_coverage_values[-1] if self.tracker.windowed_coverage_values else 0),
            "total_visits": int(self.tracker.counts.sum()),
            "reset_count": int(reset_count),
            "memory_reset_count": int(self.memory_reset_count),
            "init_cell": list(self.fixed_init_cell) if self.fixed_init_cell is not None else None,
            "last_metrics": self.last_metrics,
            "run_dir": self.method_dir,
        }
        self.save_method_summary(self.method_dir, result)
        return result
