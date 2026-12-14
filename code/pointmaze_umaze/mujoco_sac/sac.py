from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks import SACGaussianActor, TwinQNetwork


class SAC:
    """Soft Actor-Critic with automatic entropy tuning.

    SAC always optimizes the original target policy. When FPVR is enabled in
    training, it only tilts the behavior policy used for data collection.
    """

    def __init__(
        self,
        actor: SACGaussianActor,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
        alpha_min: float = 0.0,
    ):
        self.device = device
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.act_dim = int(act_dim)
        self.alpha_min = float(max(0.0, alpha_min))

        self.actor = actor
        self.critic = TwinQNetwork(obs_dim, act_dim, hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # Automatic entropy coefficient (alpha)
        self.target_entropy = float(-act_dim)
        self.log_alpha = nn.Parameter(torch.tensor(float(init_alpha)).log().to(device))
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.clamp(self.log_alpha.exp(), min=self.alpha_min)

    def update(self, batch: dict) -> dict:
        """Run one SAC update step.

        Args:
            batch: dict with keys obs, action, reward, next_obs, done, fpvr_penalty

        Returns:
            dict of scalar metrics for logging
        """
        obs = batch["obs"]
        action = batch["action"]
        reward = batch["reward"]
        next_obs = batch["next_obs"]
        done = batch["done"]

        # ----- Critic update -----
        with torch.no_grad():
            _, next_action_norm, next_logp = self.actor.sample(next_obs)
            q1_targ, q2_targ = self.critic_target(next_obs, next_action_norm)
            q_next = torch.min(q1_targ, q2_targ) - self.alpha.detach() * next_logp
            y = reward + self.gamma * (1.0 - done) * q_next

        # Buffer stores normalized actions directly; no to_normalized needed.
        q1_pred, q2_pred = self.critic(obs, action)
        critic_loss = F.mse_loss(q1_pred, y) + F.mse_loss(q2_pred, y)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # ----- Actor update -----
        _, new_action_norm, logp = self.actor.sample(obs)
        q_new = self.critic.min_q(obs, new_action_norm)
        actor_loss = (self.alpha.detach() * logp - q_new).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # ----- Alpha update -----
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()

        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        # ----- Soft target update -----
        with torch.no_grad():
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(1.0 - self.tau).add_(p.data * self.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(((q1_pred + q2_pred) / 2).mean().item()),
            "logp_mean": float(logp.mean().item()),
        }

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optim": self.alpha_optim.state_dict(),
        }

    def load_state_dict(self, d: dict):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.critic_target.load_state_dict(d["critic_target"])
        self.actor_optim.load_state_dict(d["actor_optim"])
        self.critic_optim.load_state_dict(d["critic_optim"])
        self.log_alpha.data.copy_(d["log_alpha"].to(self.device))
        self.alpha_optim.load_state_dict(d["alpha_optim"])
