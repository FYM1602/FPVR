"""FPVR-conditioned actor-critic for PointMaze exploration."""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(THIS_DIR)
MUJOCO_SAC_DIR = os.path.join(WORKSPACE_ROOT, "mujoco_sac")
if MUJOCO_SAC_DIR not in sys.path:
    sys.path.insert(0, MUJOCO_SAC_DIR)

from networks import ActionTransform, LOG_STD_MAX, LOG_STD_MIN, mlp


class FPVRACReplayBuffer:
    """Replay buffer that stores both slow and fast FPVR variables."""

    def __init__(self, obs_dim: int, phi_dim: int, act_dim: int, capacity: int = 1_000_000):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.phi_dim = int(phi_dim)
        self.act_dim = int(act_dim)

        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.c_raw = np.zeros((self.capacity, phi_dim), dtype=np.float32)
        self.c_mass = np.zeros(self.capacity, dtype=np.float32)
        self.action = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_c_raw = np.zeros((self.capacity, phi_dim), dtype=np.float32)
        self.next_c_mass = np.zeros(self.capacity, dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def store(self, obs, c_raw, c_mass, action, next_obs, next_c_raw, next_c_mass, done: float):
        i = self.ptr
        self.obs[i] = np.asarray(obs, dtype=np.float32).ravel()
        self.c_raw[i] = np.asarray(c_raw, dtype=np.float32).ravel()
        self.c_mass[i] = float(c_mass)
        self.action[i] = np.asarray(action, dtype=np.float32).ravel()
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32).ravel()
        self.next_c_raw[i] = np.asarray(next_c_raw, dtype=np.float32).ravel()
        self.next_c_mass[i] = float(next_c_mass)
        self.done[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idxs]).to(device),
            "c_raw": torch.from_numpy(self.c_raw[idxs]).to(device),
            "c_mass": torch.from_numpy(self.c_mass[idxs]).to(device),
            "action": torch.from_numpy(self.action[idxs]).to(device),
            "next_obs": torch.from_numpy(self.next_obs[idxs]).to(device),
            "next_c_raw": torch.from_numpy(self.next_c_raw[idxs]).to(device),
            "next_c_mass": torch.from_numpy(self.next_c_mass[idxs]).to(device),
            "done": torch.from_numpy(self.done[idxs]).to(device),
        }

    def __len__(self):
        return self.size


class ConditionedGaussianActor(nn.Module):
    """Squashed Gaussian actor over concatenated [phi, c] input."""

    def __init__(self, input_dim: int, act_dim: int, action_low: np.ndarray,
                 action_high: np.ndarray, hidden_dim: int = 256):
        super().__init__()
        self.act_dim = int(act_dim)
        self.body = mlp([input_dim, hidden_dim, hidden_dim], activation=nn.ReLU)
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

    def sample_from_params(self, mu: torch.Tensor, log_std: torch.Tensor):
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        action_norm = torch.tanh(u)
        correction = torch.log(1.0 - action_norm.pow(2) + 1e-6).sum(dim=-1)
        logp = dist.log_prob(u).sum(dim=-1) - correction
        action_env = self.action_tf.to_env(action_norm)
        return action_env, action_norm, logp

    def sample(self, obs: torch.Tensor):
        mu, log_std, _ = self.dist_params(obs)
        return self.sample_from_params(mu, log_std)

    def deterministic(self, obs: torch.Tensor):
        mu, _, _ = self.dist_params(obs)
        action_norm = torch.tanh(mu)
        return self.action_tf.to_env(action_norm), action_norm


class FPVRFeatureBackbone(nn.Module):
    """FPVR feature backbone with decoupled phi and psi inputs."""

    def __init__(
        self,
        phi_input_dim: int,
        psi_input_dim: int,
        act_dim: int,
        fpvr_dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.phi_net = mlp([phi_input_dim, hidden_dim, hidden_dim, fpvr_dim], activation=nn.ReLU)
        self.psi_net = mlp([psi_input_dim + act_dim, hidden_dim, hidden_dim, fpvr_dim], activation=nn.ReLU)

    def phi(self, obs: torch.Tensor) -> torch.Tensor:
        return self.phi_net(obs)

    def psi(self, psi_input: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        return self.psi_net(torch.cat([psi_input, action_norm], dim=-1))


class FPVRFeatureModule(nn.Module):
    """Frozen phi encoder with trainable psi head and optional whitening."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        fpvr_dim: int = 256,
        hidden_dim: int = 256,
        whitening_update_every: int = 50,
        whitening_buffer_capacity: int = 4096,
        whitening_ema_alpha: float = 1e-3,
        whitening_eps: float = 1e-10,
        whitening_sample_size: int = 2048,
        observation_start: int = 0,
        observation_dim: int | None = None,
        xy_only: bool = False,
        no_zca_whitening: bool = False,
    ):
        super().__init__()
        self.device = device
        self.obs_dim = int(obs_dim)
        self.fpvr_dim = int(fpvr_dim)
        self.xy_only = bool(xy_only)
        self.no_zca_whitening = bool(no_zca_whitening)
        self.observation_start = int(observation_start)
        self.observation_dim = int(obs_dim if observation_dim is None else observation_dim)
        if self.observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")
        if self.observation_start < 0 or self.observation_start + self.observation_dim > self.obs_dim:
            raise ValueError(
                f"Invalid observation slice start={self.observation_start}, dim={self.observation_dim}, obs_dim={self.obs_dim}"
            )
        self.fpvr_obs_dim = 2 if self.xy_only else self.obs_dim
        self.psi_obs_dim = self.observation_dim if self.xy_only else self.fpvr_dim
        self.whitening_update_every = int(whitening_update_every)
        self.whitening_buffer_capacity = int(max(0, whitening_buffer_capacity))
        self.whitening_ema_alpha = float(whitening_ema_alpha)
        self.whitening_eps = float(whitening_eps)
        self.whitening_sample_size = int(max(1, whitening_sample_size))

        self.net = FPVRFeatureBackbone(
            phi_input_dim=self.fpvr_obs_dim,
            psi_input_dim=self.psi_obs_dim,
            act_dim=act_dim,
            fpvr_dim=fpvr_dim,
            hidden_dim=hidden_dim,
        ).to(device)
        for p in self.net.phi_net.parameters():
            p.requires_grad_(False)

        self.psi_target_net = copy.deepcopy(self.net.psi_net).to(device)
        for p in self.psi_target_net.parameters():
            p.requires_grad_(False)

        self.running_mean = torch.zeros(fpvr_dim, device=device)
        self.running_cov = torch.eye(fpvr_dim, device=device)
        self.whitening_matrix = torch.eye(fpvr_dim, device=device)
        self.whitening_update_count = 0

        if self.whitening_buffer_capacity > 0:
            self.whitening_phi_buffer = torch.zeros(
                self.whitening_buffer_capacity, self.fpvr_dim, device=device
            )
        else:
            self.whitening_phi_buffer = None
        self.whitening_phi_ptr = 0
        self.whitening_phi_size = 0

    def _select_observation_only(self, obs: torch.Tensor) -> torch.Tensor:
        end = self.observation_start + self.observation_dim
        return obs[..., self.observation_start:end]

    def _select_phi_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.xy_only:
            return obs
        obs_wo_goal = self._select_observation_only(obs)
        if obs_wo_goal.shape[-1] < 2:
            raise ValueError(f"xy_only requires observation dims >= 2, got {obs_wo_goal.shape}")
        return obs_wo_goal[..., :2]

    def select_actor_obs(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        obs_t = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if self.xy_only:
            return self._select_observation_only(obs_t)
        return self.apply_whitening(self.encode_obs_raw(obs_t))

    def select_psi_obs(self, obs: torch.Tensor | np.ndarray, phi: torch.Tensor | None = None) -> torch.Tensor:
        if self.xy_only:
            obs_t = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            return self._select_observation_only(obs_t)
        if phi is None:
            raise ValueError("phi must be provided for psi input when xy_only is disabled.")
        return phi

    @torch.no_grad()
    def encode_obs_raw(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        obs_t = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        selected = self._select_phi_obs(obs_t)
        return self.net.phi(selected)

    @torch.no_grad()
    def update_whitening_phi_buffer(self, phi_batch: torch.Tensor | np.ndarray):
        if self.no_zca_whitening:
            return
        if self.whitening_phi_buffer is None or self.whitening_buffer_capacity <= 0:
            return
        phi_t = torch.as_tensor(phi_batch, device=self.device, dtype=torch.float32)
        if phi_t.ndim == 1:
            phi_t = phi_t.unsqueeze(0)
        if phi_t.numel() == 0:
            return

        if phi_t.shape[0] >= self.whitening_buffer_capacity:
            phi_t = phi_t[-self.whitening_buffer_capacity :]
            self.whitening_phi_buffer.copy_(phi_t)
            self.whitening_phi_ptr = 0
            self.whitening_phi_size = self.whitening_buffer_capacity
            return

        end = self.whitening_phi_ptr + phi_t.shape[0]
        if end <= self.whitening_buffer_capacity:
            self.whitening_phi_buffer[self.whitening_phi_ptr:end] = phi_t
        else:
            first = self.whitening_buffer_capacity - self.whitening_phi_ptr
            self.whitening_phi_buffer[self.whitening_phi_ptr:] = phi_t[:first]
            self.whitening_phi_buffer[: end - self.whitening_buffer_capacity] = phi_t[first:]
        self.whitening_phi_ptr = end % self.whitening_buffer_capacity
        self.whitening_phi_size = min(self.whitening_phi_size + phi_t.shape[0], self.whitening_buffer_capacity)

    @torch.no_grad()
    def refresh_whitening_from_recent_phi(self):
        if self.no_zca_whitening:
            return
        if self.whitening_phi_buffer is None or self.whitening_phi_size <= 0:
            return

        alpha = self.whitening_ema_alpha
        sample_count = min(self.whitening_phi_size, self.whitening_sample_size)
        idxs = torch.randint(0, self.whitening_phi_size, (sample_count,), device=self.device)
        phi_batch = self.whitening_phi_buffer[idxs]
        batch_mean = phi_batch.mean(dim=0)
        centered = phi_batch - batch_mean
        cov = centered.T @ centered / max(1, phi_batch.shape[0])
        self.running_mean = (1.0 - alpha) * self.running_mean + alpha * batch_mean
        self.running_cov = (1.0 - alpha) * self.running_cov + alpha * cov
        if self.whitening_update_count % self.whitening_update_every == 0:
            cov_reg = self.running_cov + self.whitening_eps * torch.eye(self.fpvr_dim, device=self.device)
            u, s, _ = torch.svd(cov_reg)
            inv_sqrt = 1.0 / torch.sqrt(torch.clamp(s, min=1e-12))
            self.whitening_matrix = u @ torch.diag(inv_sqrt) @ u.T
        self.whitening_update_count += 1

    def apply_whitening(self, phi_raw: torch.Tensor) -> torch.Tensor:
        if self.no_zca_whitening:
            return phi_raw
        return (phi_raw - self.running_mean) @ self.whitening_matrix

    def whiten_memory(self, c_raw: torch.Tensor, c_mass: torch.Tensor) -> torch.Tensor:
        if c_mass.ndim == 1:
            c_mass = c_mass.unsqueeze(-1)
        centered = c_raw - c_mass * self.running_mean.unsqueeze(0)
        if self.no_zca_whitening:
            return centered
        return centered @ self.whitening_matrix

    @torch.no_grad()
    def encode_obs(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        phi_raw = self.encode_obs_raw(obs)
        return self.apply_whitening(phi_raw)

    def psi(self, obs: torch.Tensor | np.ndarray, phi: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        psi_obs = self.select_psi_obs(obs, phi=phi)
        return self.net.psi(psi_obs, action_norm)

    def psi_target(self, obs: torch.Tensor | np.ndarray, phi: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        psi_obs = self.select_psi_obs(obs, phi=phi)
        return self.psi_target_net(torch.cat([psi_obs, action_norm], dim=-1))

    @torch.no_grad()
    def soft_update(self, tau: float):
        for p_targ, p in zip(self.psi_target_net.parameters(), self.net.psi_net.parameters()):
            p_targ.data.mul_(1.0 - tau).add_(p.data * tau)


class FPVRConditionedAC:
    """Pure FPVR-driven actor-critic with factorized value Q_F = -<psi, c>."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        device: torch.device,
        fpvr_dim: int = 256,
        hidden_dim: int = 256,
        actor_lr: float = 3e-4,
        psi_lr: float = 1e-3,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        psi_tau: float = 0.005,
        init_alpha: float = 0.2,
        lambda_c: float = 0.9,
        whitening_update_every: int = 50,
        whitening_buffer_capacity: int = 4096,
        whitening_ema_alpha: float = 1e-3,
        whitening_eps: float = 1e-10,
        whitening_sample_size: int = 2048,
        observation_start: int = 0,
        observation_dim: int | None = None,
        xy_only: bool = False,
        no_zca_whitening: bool = False,
    ):
        self.device = device
        self.gamma = float(gamma)
        self.psi_tau = float(psi_tau)
        self.lambda_c = float(lambda_c)
        self.fpvr_dim = int(fpvr_dim)
        self.act_dim = int(act_dim)

        self.feature_module = FPVRFeatureModule(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            fpvr_dim=fpvr_dim,
            hidden_dim=hidden_dim,
            whitening_update_every=whitening_update_every,
            whitening_buffer_capacity=whitening_buffer_capacity,
            whitening_ema_alpha=whitening_ema_alpha,
            whitening_eps=whitening_eps,
            whitening_sample_size=whitening_sample_size,
            observation_start=observation_start,
            observation_dim=observation_dim,
            xy_only=xy_only,
            no_zca_whitening=no_zca_whitening,
        )
        self.actor = ConditionedGaussianActor(
            input_dim=(self.feature_module.observation_dim + fpvr_dim) if xy_only else (2 * fpvr_dim),
            act_dim=act_dim,
            action_low=action_low,
            action_high=action_high,
            hidden_dim=hidden_dim,
        ).to(device)

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.psi_optim = torch.optim.Adam(self.feature_module.net.psi_net.parameters(), lr=psi_lr)

        self.target_entropy = float(-act_dim)
        self.log_alpha = nn.Parameter(torch.tensor(float(init_alpha)).log().to(device))
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.last_stats: dict = {}

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @staticmethod
    def normalize_c(c: torch.Tensor) -> torch.Tensor:
        return F.normalize(c, p=2, dim=-1, eps=1e-8)

    @staticmethod
    def normalize_psi(psi: torch.Tensor) -> torch.Tensor:
        return F.normalize(psi, p=2, dim=-1, eps=1e-8)

    def actor_input(self, obs: torch.Tensor | np.ndarray, phi: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        actor_obs = self.feature_module.select_actor_obs(obs)
        return torch.cat([actor_obs, self.normalize_c(c)], dim=-1)

    def update_c(self, c: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        return self.lambda_c * c + phi

    def update_memory(self, c_raw: torch.Tensor, c_mass: torch.Tensor, phi_raw: torch.Tensor):
        next_c_raw = self.lambda_c * c_raw + phi_raw
        next_c_mass = self.lambda_c * c_mass + 1.0
        return next_c_raw, next_c_mass

    def memory_to_c(self, c_raw: torch.Tensor, c_mass: torch.Tensor) -> torch.Tensor:
        return self.feature_module.whiten_memory(c_raw, c_mass)

    def q_from_psi(self, psi: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        psi_norm = self.normalize_psi(psi)
        c_norm = self.normalize_c(c)
        return -(psi_norm * c_norm).sum(dim=-1)

    def sample_action(self, obs: torch.Tensor | np.ndarray, phi: torch.Tensor, c: torch.Tensor, deterministic: bool = False):
        z = self.actor_input(obs, phi, c)
        if deterministic:
            return self.actor.deterministic(z)
        return self.actor.sample(z)

    def refresh_whitening(self):
        self.feature_module.refresh_whitening_from_recent_phi()

    def update(self, batch: dict) -> dict:
        obs = batch["obs"]
        c_raw = batch["c_raw"]
        c_mass = batch["c_mass"]
        action = batch["action"]
        next_obs = batch["next_obs"]
        next_c_raw = batch["next_c_raw"]
        next_c_mass = batch["next_c_mass"]
        done = batch["done"]

        with torch.no_grad():
            phi_raw = self.feature_module.encode_obs_raw(obs)
            next_phi_raw = self.feature_module.encode_obs_raw(next_obs)

        self.refresh_whitening()
        phi = self.feature_module.apply_whitening(phi_raw)
        next_phi = self.feature_module.apply_whitening(next_phi_raw)
        c = self.memory_to_c(c_raw, c_mass)
        next_c = self.memory_to_c(next_c_raw, next_c_mass)

        # ----- Psi update -----
        with torch.no_grad():
            z_next = self.actor_input(next_obs, next_phi, next_c)
            _, next_action, _ = self.actor.sample(z_next)
            psi_next = self.feature_module.psi_target(next_obs, next_phi, next_action)
            psi_target = phi + self.gamma * (1.0 - done.unsqueeze(1)) * psi_next

        psi_curr = self.feature_module.psi(obs, phi, action)
        psi_loss = F.mse_loss(psi_curr, psi_target)
        self.psi_optim.zero_grad()
        psi_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.feature_module.net.psi_net.parameters(), max_norm=10.0)
        self.psi_optim.step()
        self.feature_module.soft_update(self.psi_tau)

        # ----- Actor update -----
        for p in self.feature_module.net.psi_net.parameters():
            p.requires_grad_(False)
        z = self.actor_input(obs, phi, c)
        _, new_action, logp = self.actor.sample(z)
        q_new = self.q_from_psi(self.feature_module.psi(obs, phi, new_action), c)
        actor_loss = (self.alpha.detach() * logp - q_new).mean()
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()
        for p in self.feature_module.net.psi_net.parameters():
            p.requires_grad_(True)

        # ----- Alpha update -----
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        with torch.no_grad():
            _, actor_log_std_t, actor_std_t = self.actor.dist_params(z)
            actor_var_t = actor_std_t.pow(2)
            c_norm = c.norm(dim=-1).mean()

        self.last_stats = {
            "psi_loss": float(psi_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(q_new.mean().item()),
            "logp_mean": float(logp.mean().item()),
            "log_std_mean": float(actor_log_std_t.mean().item()),
            "std_mean": float(actor_std_t.mean().item()),
            "var_mean": float(actor_var_t.mean().item()),
            "c_norm": float(c_norm.item()),
        }
        return dict(self.last_stats)

    def state_dict(self) -> dict:
        return {
            "feature_net": self.feature_module.net.state_dict(),
            "psi_target_net": self.feature_module.psi_target_net.state_dict(),
            "actor": self.actor.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "psi_optim": self.psi_optim.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optim": self.alpha_optim.state_dict(),
            "running_mean": self.feature_module.running_mean.detach().cpu(),
            "running_cov": self.feature_module.running_cov.detach().cpu(),
            "whitening_matrix": self.feature_module.whitening_matrix.detach().cpu(),
            "whitening_update_count": self.feature_module.whitening_update_count,
        }

