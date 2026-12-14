"""Minimal recurrent PPO policy for PointMaze ETD."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(THIS_DIR)
MUJOCO_SAC_DIR = os.path.join(WORKSPACE_ROOT, "mujoco_sac")
if MUJOCO_SAC_DIR not in sys.path:
    sys.path.insert(0, MUJOCO_SAC_DIR)

from networks import ActionTransform, LOG_STD_MAX, LOG_STD_MIN, mlp


@dataclass
class PPOActionOutput:
    action_env: torch.Tensor
    action_norm: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    next_memory: torch.Tensor


class RecurrentGaussianActorCritic(nn.Module):
    """Single-step recurrent Gaussian actor-critic with tanh-squashed actions."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hidden_dim: int = 128,
        gru_layers: int = 1,
    ):
        super().__init__()
        if int(gru_layers) != 1:
            raise ValueError("Current PointMaze ETD PPO policy supports gru_layers=1 only.")
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_layers = int(gru_layers)

        self.obs_encoder = mlp([self.obs_dim, hidden_dim, hidden_dim], activation=nn.ReLU)
        self.policy_rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_head = mlp([hidden_dim, hidden_dim, hidden_dim], activation=nn.ReLU)
        self.mu_head = nn.Linear(hidden_dim, self.act_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.act_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

        low_t = torch.as_tensor(action_low, dtype=torch.float32)
        high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.action_tf = ActionTransform(low=low_t, high=high_t)

        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.gru_layers, self.hidden_dim, device=device, dtype=torch.float32)

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, -1.0 + 1e-6, 1.0 - 1e-6)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def _dist_params(self, obs: torch.Tensor, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        if memory.ndim == 2:
            memory = memory.unsqueeze(1)
        hidden_prev = memory[:, 0, :]
        obs_feat = self.obs_encoder(obs)
        hidden = self.policy_rnn(obs_feat, hidden_prev)
        trunk = self.policy_head(hidden)
        mu = self.mu_head(trunk)
        log_std = torch.clamp(self.log_std_head(trunk), LOG_STD_MIN, LOG_STD_MAX)
        value = self.value_head(hidden).squeeze(-1)
        next_memory = hidden.unsqueeze(1)
        return mu, log_std, value, next_memory

    def act(self, obs: torch.Tensor, memory: torch.Tensor, deterministic: bool = False) -> PPOActionOutput:
        mu, log_std, value, next_memory = self._dist_params(obs, memory)
        std = log_std.exp()
        dist = Normal(mu, std)
        u = mu if deterministic else dist.rsample()
        action_norm = torch.tanh(u)
        correction = torch.log(1.0 - action_norm.pow(2) + 1e-6).sum(dim=-1)
        log_prob = dist.log_prob(u).sum(dim=-1) - correction
        action_env = self.action_tf.to_env(action_norm)
        return PPOActionOutput(
            action_env=action_env,
            action_norm=action_norm,
            log_prob=log_prob,
            value=value,
            next_memory=next_memory,
        )

    def evaluate_actions(self, obs: torch.Tensor, action_norm: torch.Tensor, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        mu, log_std, value, next_memory = self._dist_params(obs, memory)
        std = log_std.exp()
        dist = Normal(mu, std)
        u = self._atanh(action_norm)
        correction = torch.log(1.0 - action_norm.pow(2) + 1e-6).sum(dim=-1)
        log_prob = dist.log_prob(u).sum(dim=-1) - correction
        entropy = None
        return value, log_prob, entropy, next_memory

    def value(self, obs: torch.Tensor, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, value, next_memory = self._dist_params(obs, memory)
        return value, next_memory
