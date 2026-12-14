"""Rollout buffer for PPO-based PointMaze ETD."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ETDRolloutBatch:
    actor_obs: torch.Tensor
    model_obs: torch.Tensor
    future_model_obs: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_prob: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    last_policy_mems: torch.Tensor


class RunningMeanStd:
    def __init__(self, eps: float = 1e-4):
        self.count = float(eps)
        self.mean = 0.0
        self.var = 1.0

    def update(self, values: np.ndarray):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        batch_mean = float(values.mean())
        batch_var = float(values.var())
        batch_count = float(values.size)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count

        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * self.count * batch_count / total_count
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = max(new_var, 1e-8)
        self.count = total_count

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, 1e-8)))


class ETDPPORolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        actor_obs_dim: int,
        model_obs_dim: int,
        act_dim: int,
        hidden_dim: int,
        gamma: float,
        gae_lambda: float,
        pair_discount: float,
        int_rew_coef: float,
        int_rew_norm_mode: str,
        int_rew_clip: float,
        int_rew_eps: float = 1e-6,
    ):
        self.rollout_steps = int(rollout_steps)
        self.actor_obs_dim = int(actor_obs_dim)
        self.model_obs_dim = int(model_obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.pair_discount = float(pair_discount)
        self.int_rew_coef = float(int_rew_coef)
        self.int_rew_norm_mode = str(int_rew_norm_mode)
        self.int_rew_clip = float(max(0.0, int_rew_clip))
        self.int_rew_eps = float(int_rew_eps)
        self.int_rew_stats = RunningMeanStd()
        self.reset()

    def reset(self):
        T = self.rollout_steps
        self.actor_obs = np.zeros((T, self.actor_obs_dim), dtype=np.float32)
        self.model_obs = np.zeros((T, self.model_obs_dim), dtype=np.float32)
        self.actions = np.zeros((T, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros(T, dtype=np.float32)
        self.intrinsic_rewards_raw = np.zeros(T, dtype=np.float32)
        self.intrinsic_rewards = np.zeros(T, dtype=np.float32)
        self.episode_starts = np.zeros(T, dtype=np.float32)
        self.episode_dones = np.zeros(T, dtype=np.float32)
        self.values = np.zeros(T, dtype=np.float32)
        self.log_probs = np.zeros(T, dtype=np.float32)
        self.advantages = np.zeros(T, dtype=np.float32)
        self.returns = np.zeros(T, dtype=np.float32)
        self.last_policy_mems = np.zeros((T, 1, self.hidden_dim), dtype=np.float32)
        self.future_model_obs = np.zeros((T, self.model_obs_dim), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(
        self,
        actor_obs: np.ndarray,
        model_obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        intrinsic_reward_raw: float,
        episode_start: float,
        episode_done: float,
        value: float,
        log_prob: float,
        last_policy_mem: torch.Tensor,
    ):
        i = self.pos
        self.actor_obs[i] = np.asarray(actor_obs, dtype=np.float32).reshape(-1)
        self.model_obs[i] = np.asarray(model_obs, dtype=np.float32).reshape(-1)
        self.actions[i] = np.asarray(action, dtype=np.float32).reshape(-1)
        self.rewards[i] = float(reward)
        self.intrinsic_rewards_raw[i] = float(intrinsic_reward_raw)
        self.episode_starts[i] = float(episode_start)
        self.episode_dones[i] = float(episode_done)
        self.values[i] = float(value)
        self.log_probs[i] = float(log_prob)
        self.last_policy_mems[i] = last_policy_mem.detach().cpu().numpy()
        self.pos += 1
        self.full = self.pos >= self.rollout_steps

    def __len__(self) -> int:
        return self.pos

    def compute_intrinsic_rewards(self):
        raw = self.intrinsic_rewards_raw[:self.pos]
        self.int_rew_stats.update(raw)
        rewards = raw.copy()
        if self.int_rew_norm_mode == "center":
            rewards = (rewards - self.int_rew_stats.mean) / (self.int_rew_stats.std + self.int_rew_eps)
        elif self.int_rew_norm_mode == "std_only":
            rewards = rewards / (self.int_rew_stats.std + self.int_rew_eps)
        elif self.int_rew_norm_mode != "none":
            raise ValueError(f"Unsupported ETD reward normalization mode: {self.int_rew_norm_mode}")
        rewards *= self.int_rew_coef
        if self.int_rew_clip > 0.0:
            rewards = np.clip(rewards, -self.int_rew_clip, self.int_rew_clip)
        self.intrinsic_rewards[:self.pos] = rewards.astype(np.float32)

    def compute_returns_and_advantage(self, last_value: float, last_done: float):
        last_gae_lam = 0.0
        for step in reversed(range(self.pos)):
            if step == self.pos - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = float(last_value)
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_value = self.values[step + 1]
            total_reward = self.rewards[step] + self.intrinsic_rewards[step]
            delta = total_reward + self.gamma * next_value * next_non_terminal - self.values[step]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns[:self.pos] = self.advantages[:self.pos] + self.values[:self.pos]

    def compute_future_states(self):
        T = self.pos
        ranges = np.full(T, T, dtype=np.int32)
        last_done = T
        for t in reversed(range(T)):
            ranges[t] = last_done - t - 1
            if self.episode_dones[t] == 1:
                last_done = t

        seeds = np.random.rand(T)
        if self.pair_discount <= 0.0:
            intervals = np.zeros(T, dtype=np.int32)
        elif self.pair_discount >= 1.0:
            intervals = ranges.copy()
        else:
            safe_ranges = np.maximum(ranges, 1)
            intervals = np.log(1 - (1 - self.pair_discount**safe_ranges) * seeds) / np.log(self.pair_discount)
            intervals = np.minimum(np.ceil(intervals).astype(np.int32), ranges)
        intervals = np.clip(intervals, 0, ranges)
        future_indices = np.arange(T) + intervals
        self.future_model_obs[:T] = self.model_obs[future_indices]

    def get(self, batch_size: int, device: torch.device):
        T = self.pos
        batch = min(int(batch_size), T)
        indices = np.random.permutation(T)
        start = 0
        while start < T:
            batch_idx = indices[start:start + batch]
            yield ETDRolloutBatch(
                actor_obs=torch.as_tensor(self.actor_obs[batch_idx], dtype=torch.float32, device=device),
                model_obs=torch.as_tensor(self.model_obs[batch_idx], dtype=torch.float32, device=device),
                future_model_obs=torch.as_tensor(self.future_model_obs[batch_idx], dtype=torch.float32, device=device),
                actions=torch.as_tensor(self.actions[batch_idx], dtype=torch.float32, device=device),
                old_values=torch.as_tensor(self.values[batch_idx], dtype=torch.float32, device=device),
                old_log_prob=torch.as_tensor(self.log_probs[batch_idx], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(self.advantages[batch_idx], dtype=torch.float32, device=device),
                returns=torch.as_tensor(self.returns[batch_idx], dtype=torch.float32, device=device),
                last_policy_mems=torch.as_tensor(self.last_policy_mems[batch_idx], dtype=torch.float32, device=device),
            )
            start += batch
