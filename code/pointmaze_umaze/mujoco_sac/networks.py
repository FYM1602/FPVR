from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


@dataclass
class ActionTransform:
    low: torch.Tensor
    high: torch.Tensor

    @property
    def scale(self):
        return (self.high - self.low) / 2.0

    @property
    def bias(self):
        return (self.high + self.low) / 2.0

    def to_env(self, action_normalized: torch.Tensor) -> torch.Tensor:
        scale = self.scale.to(action_normalized.device)
        bias = self.bias.to(action_normalized.device)
        return action_normalized * scale + bias

    def to_normalized(self, action_env: torch.Tensor) -> torch.Tensor:
        scale = self.scale.to(action_env.device)
        bias = self.bias.to(action_env.device)
        return (action_env - bias) / (scale + 1e-8)


class SACGaussianActor(nn.Module):
    """Squashed Gaussian actor with state-dependent mean and log_std."""

    def __init__(self, obs_dim: int, act_dim: int, action_low: np.ndarray,
                 action_high: np.ndarray, hidden_dim: int = 256):
        super().__init__()
        self.act_dim = int(act_dim)
        self.body = mlp([obs_dim, hidden_dim, hidden_dim], activation=nn.ReLU)
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

        low_t = torch.as_tensor(action_low, dtype=torch.float32)
        high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.action_tf = ActionTransform(low=low_t, high=high_t)

    def dist_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std, log_std.exp()

    def _dist(self, obs: torch.Tensor) -> Normal:
        mu, _, std = self.dist_params(obs)
        return Normal(mu, std)

    def sample_from_params(self, mu: torch.Tensor, log_std: torch.Tensor):
        """Sample squashed action from explicit Gaussian parameters."""
        std = log_std.exp()
        dist = Normal(mu, std)
        u = dist.rsample()
        a_norm = torch.tanh(u)
        correction = torch.log(1.0 - a_norm.pow(2) + 1e-6).sum(dim=-1)
        logp = dist.log_prob(u).sum(dim=-1) - correction
        return self.action_tf.to_env(a_norm), a_norm, logp, u

    def sample(self, obs: torch.Tensor):
        """Sample action with reparameterization.

        Returns:
            action_env: [B, act_dim] in env action space
            action_norm: [B, act_dim] in [-1, 1] (tanh output)
            logp: [B] log probability with squashing correction
        """
        mu, log_std, _ = self.dist_params(obs)
        action_env, action_norm, logp, _ = self.sample_from_params(mu, log_std)
        return action_env, action_norm, logp

    def sample_k(self, obs: torch.Tensor, k: int):
        """Sample K actions per observation for FPVR candidate selection.

        Returns:
            actions_env: [B, K, act_dim]
            actions_norm: [B, K, act_dim]
            logp: [B, K]
        """
        dist = self._dist(obs)
        u = dist.rsample((k,)).transpose(0, 1)  # [B, K, A]
        a_norm = torch.tanh(u)
        dist_k = Normal(dist.loc.unsqueeze(1), dist.scale.unsqueeze(1))
        correction = torch.log(1.0 - a_norm.pow(2) + 1e-6).sum(dim=-1)
        logp = dist_k.log_prob(u).sum(dim=-1) - correction
        return self.action_tf.to_env(a_norm), a_norm, logp

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action (mean) for evaluation."""
        mu, _, _ = self.dist_params(obs)
        return self.action_tf.to_env(torch.tanh(mu))


class QNetwork(nn.Module):
    """Single Q-network: Q(s, a) -> scalar."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden_dim, hidden_dim, 1], activation=nn.ReLU)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1)).squeeze(-1)


class TwinQNetwork(nn.Module):
    """Twin Q-networks for clipped double-Q learning."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = QNetwork(obs_dim, act_dim, hidden_dim)
        self.q2 = QNetwork(obs_dim, act_dim, hidden_dim)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        return self.q1(obs, action), self.q2(obs, action)

    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, action)
        return torch.min(q1, q2)


class FPVRNetwork(nn.Module):
    """Continuous-action FPVR network: phi(s) in R^D, psi(phi_tilde, a) in R^D."""

    def __init__(self, obs_dim: int, act_dim: int, fpvr_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.fpvr_dim = int(fpvr_dim)
        self.phi_net = mlp([obs_dim, hidden_dim, hidden_dim, fpvr_dim], activation=nn.ReLU)
        self.psi_net = mlp([fpvr_dim + act_dim, hidden_dim, hidden_dim, fpvr_dim], activation=nn.ReLU)

    def phi(self, obs: torch.Tensor) -> torch.Tensor:
        return self.phi_net(obs)

    def psi(self, phi_tilde: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        return self.psi_net(torch.cat([phi_tilde, action_norm], dim=-1))
