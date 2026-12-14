"""Continuous-control SAC explorers driven by SR/SP intrinsic rewards."""
from __future__ import annotations

import copy
import inspect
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

from networks import SACGaussianActor, mlp
from replay_buffer import ReplayBuffer
from sac import SAC


class AlphaFloorSAC(SAC):
    """Compatibility wrapper that enforces a hard lower bound on alpha."""

    def __init__(self, *args, alpha_min: float = 0.0, **kwargs):
        self.alpha_min = float(max(0.0, alpha_min))
        if "alpha_min" in inspect.signature(SAC.__init__).parameters:
            kwargs["alpha_min"] = self.alpha_min
        super().__init__(*args, **kwargs)
        self.alpha_min = float(max(0.0, getattr(self, "alpha_min", alpha_min)))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.clamp(self.log_alpha.exp(), min=self.alpha_min)

    def update(self, batch: dict) -> dict:
        metrics = super().update(batch)
        if self.alpha_min > 0.0:
            min_log_alpha = float(np.log(max(self.alpha_min, 1e-12)))
            with torch.no_grad():
                self.log_alpha.data.clamp_(min=min_log_alpha)
            metrics["alpha"] = float(self.alpha.item())
        return metrics


class DynamicsFeatureModule(nn.Module):
    """Trainable encoder regularized by one-step dynamics prediction."""

    def __init__(self, obs_dim: int, act_dim: int, feature_dim: int, hidden_dim: int, device: torch.device):
        super().__init__()
        self.device = device
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.feature_dim = int(feature_dim)
        self.encoder = mlp([self.obs_dim, hidden_dim, hidden_dim, feature_dim], activation=nn.ReLU).to(device)
        self.encoder_target = copy.deepcopy(self.encoder).to(device)
        for p in self.encoder_target.parameters():
            p.requires_grad_(False)
        self.forward_model = mlp([feature_dim + self.act_dim, hidden_dim, hidden_dim, self.obs_dim], activation=nn.ReLU).to(device)

    def _to_tensor(self, value: torch.Tensor | np.ndarray) -> torch.Tensor:
        value_t = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        if value_t.ndim == 1:
            value_t = value_t.unsqueeze(0)
        return value_t

    def encode(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        obs_t = self._to_tensor(obs)
        phi = self.encoder(obs_t)
        return F.normalize(phi, p=2, dim=-1, eps=1e-8)

    @torch.no_grad()
    def encode_target(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        obs_t = self._to_tensor(obs)
        phi = self.encoder_target(obs_t)
        return F.normalize(phi, p=2, dim=-1, eps=1e-8)

    def predict_next_obs(self, obs: torch.Tensor | np.ndarray, action: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.encode(obs)
        action_t = self._to_tensor(action)
        pred_next_obs = self.forward_model(torch.cat([phi, action_t], dim=-1))
        return phi, pred_next_obs

    def soft_update(self, tau: float):
        with torch.no_grad():
            for p_targ, p in zip(self.encoder_target.parameters(), self.encoder.parameters()):
                p_targ.data.mul_(1.0 - tau).add_(p.data * tau)


class SRIntrinsicModule(nn.Module):
    """State-only successor representation intrinsic reward module."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        feature_dim: int,
        hidden_dim: int,
        device: torch.device,
        gamma_sf: float,
        target_tau: float,
        beta: float,
        reward_eps: float,
        aux_coef: float = 1.0,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.device = device
        self.gamma_sf = float(gamma_sf)
        self.target_tau = float(target_tau)
        self.beta = float(beta)
        self.reward_eps = float(reward_eps)
        self.aux_coef = float(aux_coef)

        self.feature_model = DynamicsFeatureModule(
            obs_dim=obs_dim,
            act_dim=act_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            device=device,
        ).to(device)
        self.psi_net = mlp([feature_dim, hidden_dim, hidden_dim, feature_dim], activation=nn.ReLU).to(device)
        self.psi_target = copy.deepcopy(self.psi_net).to(device)
        for p in self.psi_target.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.Adam(
            list(self.feature_model.encoder.parameters())
            + list(self.feature_model.forward_model.parameters())
            + list(self.psi_net.parameters()),
            lr=lr,
        )

    @torch.no_grad()
    def intrinsic_reward(self, next_obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        phi_next = self.feature_model.encode_target(next_obs)
        psi_next = self.psi_target(phi_next)
        inv_norm = 1.0 / torch.norm(psi_next, p=1, dim=-1).clamp_min(self.reward_eps)
        return self.beta * inv_norm

    def update(self, batch: dict, actor: SACGaussianActor | None = None) -> dict:
        del actor
        obs = batch["obs"]
        action = batch["action"]
        next_obs = batch["next_obs"]
        done = batch["done"]

        phi, pred_next_obs = self.feature_model.predict_next_obs(obs, action)
        aux_loss = F.mse_loss(pred_next_obs, next_obs)
        with torch.no_grad():
            phi_next_t = self.feature_model.encode_target(next_obs)
            psi_next_t = self.psi_target(phi_next_t)
            target = phi_next_t + self.gamma_sf * (1.0 - done.unsqueeze(1)) * psi_next_t

        psi = self.psi_net(phi)
        sr_loss = F.mse_loss(psi, target)
        total_loss = sr_loss + self.aux_coef * aux_loss
        self.optim.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.feature_model.encoder.parameters())
            + list(self.feature_model.forward_model.parameters())
            + list(self.psi_net.parameters()),
            max_norm=10.0,
        )
        self.optim.step()

        self.feature_model.soft_update(self.target_tau)
        with torch.no_grad():
            for p_targ, p in zip(self.psi_target.parameters(), self.psi_net.parameters()):
                p_targ.data.mul_(1.0 - self.target_tau).add_(p.data * self.target_tau)

        return {
            "sr_loss": float(sr_loss.item()),
            "sr_aux_loss": float(aux_loss.item()),
            "sr_psi_norm_mean": float(torch.norm(psi, p=1, dim=-1).mean().item()),
            "sr_pred_next_mse": float(F.mse_loss(pred_next_obs.detach(), next_obs).item()),
        }


class SPIntrinsicModule(nn.Module):
    """Continuous-action SF/PF intrinsic reward module."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        feature_dim: int,
        hidden_dim: int,
        device: torch.device,
        gamma_sf: float,
        target_tau: float,
        beta: float,
        reward_eps: float,
        aux_coef: float = 1.0,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.device = device
        self.gamma_sf = float(gamma_sf)
        self.target_tau = float(target_tau)
        self.beta = float(beta)
        self.reward_eps = float(reward_eps)
        self.aux_coef = float(aux_coef)

        self.feature_model = DynamicsFeatureModule(
            obs_dim=obs_dim,
            act_dim=act_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            device=device,
        ).to(device)
        self.sf_net = mlp([feature_dim + act_dim, hidden_dim, hidden_dim, feature_dim], activation=nn.ReLU).to(device)
        self.sf_target = copy.deepcopy(self.sf_net).to(device)
        self.pf_net = mlp([feature_dim, hidden_dim, hidden_dim, feature_dim], activation=nn.ReLU).to(device)
        self.pf_target = copy.deepcopy(self.pf_net).to(device)
        for module in (self.sf_target, self.pf_target):
            for p in module.parameters():
                p.requires_grad_(False)
        self.optim = torch.optim.Adam(
            list(self.feature_model.encoder.parameters())
            + list(self.feature_model.forward_model.parameters())
            + list(self.sf_net.parameters())
            + list(self.pf_net.parameters()),
            lr=lr,
        )

    def _sf(self, phi: torch.Tensor, action: torch.Tensor, net: nn.Module) -> torch.Tensor:
        return net(torch.cat([phi, action], dim=-1))

    @torch.no_grad()
    def intrinsic_reward(self, obs: torch.Tensor | np.ndarray, action: torch.Tensor | np.ndarray, next_obs) -> torch.Tensor:
        phi = self.feature_model.encode_target(obs)
        phi_next = self.feature_model.encode_target(next_obs)
        xi_next = self.pf_target(phi_next)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action_t.ndim == 1:
            action_t = action_t.unsqueeze(0)
        psi = self._sf(phi, action_t, self.sf_target)
        inv_xi = 1.0 / torch.norm(xi_next, p=1, dim=-1).clamp_min(self.reward_eps)
        inv_psi = 1.0 / torch.norm(psi, p=1, dim=-1).clamp_min(self.reward_eps)
        return self.beta * (inv_xi - inv_psi)

    def update(self, batch: dict, actor: SACGaussianActor) -> dict:
        obs = batch["obs"]
        action = batch["action"]
        next_obs = batch["next_obs"]
        done = batch["done"]

        phi, pred_next_obs = self.feature_model.predict_next_obs(obs, action)
        phi_next = self.feature_model.encode(next_obs)
        aux_loss = F.mse_loss(pred_next_obs, next_obs)

        psi = self._sf(phi, action, self.sf_net)
        xi_next = self.pf_net(phi_next)

        with torch.no_grad():
            _, next_action_norm, _ = actor.sample(next_obs)
            phi_t = self.feature_model.encode_target(obs)
            phi_next_t = self.feature_model.encode_target(next_obs)
            psi_next_t = self._sf(phi_next_t, next_action_norm, self.sf_target)
            sf_target = phi_t + self.gamma_sf * (1.0 - done.unsqueeze(1)) * psi_next_t
            xi_t = self.pf_target(phi_t)
            pf_target = phi_next_t + self.gamma_sf * (1.0 - done.unsqueeze(1)) * xi_t

        sf_loss = F.mse_loss(psi, sf_target)
        pf_loss = F.mse_loss(xi_next, pf_target)
        total_loss = sf_loss + pf_loss + self.aux_coef * aux_loss

        self.optim.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.feature_model.encoder.parameters())
            + list(self.feature_model.forward_model.parameters())
            + list(self.sf_net.parameters())
            + list(self.pf_net.parameters()),
            max_norm=10.0,
        )
        self.optim.step()

        self.feature_model.soft_update(self.target_tau)
        with torch.no_grad():
            for p_targ, p in zip(self.sf_target.parameters(), self.sf_net.parameters()):
                p_targ.data.mul_(1.0 - self.target_tau).add_(p.data * self.target_tau)
            for p_targ, p in zip(self.pf_target.parameters(), self.pf_net.parameters()):
                p_targ.data.mul_(1.0 - self.target_tau).add_(p.data * self.target_tau)

        return {
            "sp_sf_loss": float(sf_loss.item()),
            "sp_pf_loss": float(pf_loss.item()),
            "sp_aux_loss": float(aux_loss.item()),
            "sp_sf_norm_mean": float(torch.norm(psi, p=1, dim=-1).mean().item()),
            "sp_pf_norm_mean": float(torch.norm(xi_next, p=1, dim=-1).mean().item()),
            "sp_pred_next_mse": float(F.mse_loss(pred_next_obs.detach(), next_obs).item()),
        }


class IntrinsicSACExplorer:
    """SAC agent driven by an intrinsic module or entropy-only reward-free updates."""

    def __init__(
        self,
        kind: str,
        obs_dim: int,
        act_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        device: torch.device,
        hidden_dim: int = 256,
        feature_dim: int = 256,
        sac_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        intrinsic_lr: float = 1e-3,
        gamma_q: float = 0.99,
        gamma_sf: float = 0.97,
        sac_tau: float = 0.005,
        target_tau: float = 0.005,
        init_alpha: float = 0.2,
        alpha_min: float = 0.0,
        beta: float = 0.1,
        reward_eps: float = 1e-6,
        aux_coef: float = 1.0,
    ):
        self.kind = str(kind).lower()
        self.device = device
        self.actor = SACGaussianActor(obs_dim, act_dim, action_low, action_high, hidden_dim=hidden_dim).to(device)
        sac_kwargs = dict(
            actor=self.actor,
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            hidden_dim=hidden_dim,
            lr=sac_lr,
            alpha_lr=alpha_lr,
            gamma=gamma_q,
            tau=sac_tau,
            init_alpha=init_alpha,
        )
        self.sac = AlphaFloorSAC(**sac_kwargs, alpha_min=alpha_min)
        if self.kind == "sr":
            self.intrinsic = SRIntrinsicModule(
                obs_dim=obs_dim,
                act_dim=act_dim,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                device=device,
                gamma_sf=gamma_sf,
                target_tau=target_tau,
                beta=beta,
                reward_eps=reward_eps,
                aux_coef=aux_coef,
                lr=intrinsic_lr,
            )
        elif self.kind == "sp":
            self.intrinsic = SPIntrinsicModule(
                obs_dim=obs_dim,
                act_dim=act_dim,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                device=device,
                gamma_sf=gamma_sf,
                target_tau=target_tau,
                beta=beta,
                reward_eps=reward_eps,
                aux_coef=aux_coef,
                lr=intrinsic_lr,
            )
        elif self.kind == "sac":
            self.intrinsic = None
        else:
            raise ValueError(f"Unsupported intrinsic explorer kind: {kind}")
        self.last_stats: dict = {}

    @torch.no_grad()
    def sample_action(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action_env, action_norm, _ = self.actor.sample(obs_t)
        return action_env.squeeze(0).cpu().numpy(), action_norm.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def intrinsic_reward(self, obs: np.ndarray, action_norm: np.ndarray, next_obs: np.ndarray) -> float:
        if self.kind == "sac":
            return 0.0
        if self.kind == "sr":
            reward_t = self.intrinsic.intrinsic_reward(next_obs)
        else:
            reward_t = self.intrinsic.intrinsic_reward(obs, action_norm, next_obs)
        return float(reward_t.reshape(-1)[0].item())

    def update(self, buffer: ReplayBuffer, batch_size: int, utd_ratio: int = 1) -> dict:
        metrics = {}
        for _ in range(int(utd_ratio)):
            batch = buffer.sample(batch_size, device=self.device)
            intrinsic_metrics = {}
            if self.intrinsic is not None:
                intrinsic_metrics = self.intrinsic.update(batch, self.actor)
            sac_metrics = self.sac.update(batch)
            metrics = {**intrinsic_metrics, **sac_metrics}
        self.last_stats = dict(metrics)
        return dict(metrics)

