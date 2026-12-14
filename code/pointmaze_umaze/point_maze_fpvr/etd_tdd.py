"""PointMaze TDD module adapted from the original PPO ETD implementation."""
from __future__ import annotations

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

from networks import mlp


def mrn_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    d = x.shape[-1]
    x_prefix = x[..., : d // 2]
    x_suffix = x[..., d // 2 :]
    y_prefix = y[..., : d // 2]
    y_suffix = y[..., d // 2 :]
    max_component = torch.max(F.relu(x_prefix - y_prefix), dim=-1).values
    l2_component = torch.sqrt(torch.square(x_suffix - y_suffix).sum(dim=-1) + eps)
    return max_component + l2_component


class TDDModel(nn.Module):
    """Low-dimensional TDD module with episodic embedding history."""

    def __init__(
        self,
        obs_dim: int,
        feature_dim: int,
        latent_dim: int,
        hidden_dim: int,
        device: torch.device,
        learning_rate: float = 3e-4,
        aggregate_fn: str = "min",
        energy_fn: str = "mrn_pot",
        loss_fn: str = "infonce_backward",
        logsumexp_coef: float = 0.1,
        max_grad_norm: float = 0.5,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.device = device
        self.aggregate_fn = str(aggregate_fn)
        self.energy_fn = str(energy_fn)
        self.loss_fn = str(loss_fn)
        self.logsumexp_coef = float(logsumexp_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.knn_k = 10
        self.temperature = 1.0

        self.obs_encoder = mlp([self.obs_dim, hidden_dim, hidden_dim, self.feature_dim], activation=nn.ReLU).to(device)
        self.encoder = mlp([self.feature_dim, hidden_dim, self.latent_dim], activation=nn.ReLU).to(device)
        self.potential_net = mlp([self.feature_dim, hidden_dim, 1], activation=nn.ReLU).to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def encode_base(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_encoder(obs)

    def pairwise_logits(self, curr_obs: torch.Tensor, future_obs: torch.Tensor) -> torch.Tensor:
        curr_base = self.encode_base(curr_obs)
        future_base = self.encode_base(future_obs)
        phi_x = self.encoder(curr_base)
        phi_y = self.encoder(future_base)
        c_y = self.potential_net(future_base)

        if self.energy_fn == "l2":
            logits = -torch.sqrt(((phi_x[:, None] - phi_y[None, :]) ** 2).sum(dim=-1) + 1e-8)
        elif self.energy_fn == "cos":
            x_norm = torch.linalg.norm(phi_x, dim=-1, keepdim=True)
            y_norm = torch.linalg.norm(phi_y, dim=-1, keepdim=True)
            phi_x_norm = (phi_x / x_norm) / self.temperature
            phi_y_norm = phi_y / y_norm
            logits = torch.einsum("ik,jk->ij", phi_x_norm, phi_y_norm)
        elif self.energy_fn == "dot":
            logits = torch.einsum("ik,jk->ij", phi_x, phi_y)
        elif self.energy_fn == "mrn":
            logits = -mrn_distance(phi_x[:, None], phi_y[None, :])
        elif self.energy_fn == "mrn_pot":
            logits = c_y.T - mrn_distance(phi_x[:, None], phi_y[None, :])
        else:
            raise ValueError(f"Unsupported TDD energy_fn: {self.energy_fn}")
        return logits

    def optimize(self, batch) -> dict:
        logits = self.pairwise_logits(batch.model_obs, batch.future_model_obs)
        batch_size = logits.size(0)
        labels = torch.arange(batch_size, device=logits.device)
        eye = torch.eye(batch_size, device=logits.device)

        if self.loss_fn == "infonce":
            contrastive_loss = F.cross_entropy(logits, labels)
        elif self.loss_fn == "infonce_backward":
            contrastive_loss = F.cross_entropy(logits.T, labels)
        elif self.loss_fn == "infonce_symmetric":
            contrastive_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        else:
            raise ValueError(f"Unsupported TDD loss_fn: {self.loss_fn}")

        total_loss = contrastive_loss + self.logsumexp_coef * (torch.logsumexp(logits + 1e-6, dim=1) ** 2).mean()
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            pos = torch.diag(logits).mean()
            neg = torch.mean(logits * (1.0 - eye))
            acc = (torch.argmax(logits, dim=1) == labels).float().mean()
        return {
            "etd_loss": float(total_loss.item()),
            "etd_logits_pos": float(pos.item()),
            "etd_logits_neg": float(neg.item()),
            "etd_accuracy": float(acc.item()),
        }

    @torch.no_grad()
    def get_intrinsic_reward(
        self,
        curr_obs: np.ndarray,
        next_obs: np.ndarray,
        obs_history: list[torch.Tensor] | None,
    ) -> tuple[float, list[torch.Tensor]]:
        curr_obs_t = torch.as_tensor(curr_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        curr_emb = self.encode_base(curr_obs_t)
        next_emb = self.encode_base(next_obs_t)

        if obs_history is None:
            obs_history = [curr_emb.detach(), next_emb.detach()]
        else:
            obs_history = list(obs_history)
            obs_history.append(next_emb.detach())

        hist_embs = torch.cat(obs_history[:-1], dim=0)
        phi_x = self.encoder(hist_embs)
        phi_y = self.encoder(obs_history[-1])

        if self.energy_fn == "l2":
            dists = torch.sqrt(((phi_x[:, None] - phi_y[None, :]) ** 2).sum(dim=-1) + 1e-8).reshape(-1)
        elif self.energy_fn == "cos":
            x_norm = torch.linalg.norm(phi_x, dim=-1, keepdim=True)
            y_norm = torch.linalg.norm(phi_y, dim=-1, keepdim=True)
            phi_x_norm = (phi_x / x_norm) / self.temperature
            phi_y_norm = phi_y / y_norm
            dists = (-torch.einsum("ik,jk->ij", phi_x_norm, phi_y_norm)).reshape(-1)
        elif self.energy_fn == "dot":
            dists = (-torch.einsum("ik,jk->ij", phi_x, phi_y)).reshape(-1)
        elif "mrn" in self.energy_fn:
            dists = mrn_distance(phi_x, phi_y.expand_as(phi_x)).reshape(-1)
        else:
            raise ValueError(f"Unsupported TDD energy_fn: {self.energy_fn}")

        if self.aggregate_fn == "min":
            intrinsic = dists.min().item()
        elif self.aggregate_fn == "quantile10":
            intrinsic = torch.quantile(dists, 0.1).item()
        elif self.aggregate_fn == "knn":
            if len(dists) <= self.knn_k:
                knn_dists = dists
            else:
                knn_dists, _ = torch.topk(dists, self.knn_k, largest=False)
            intrinsic = knn_dists[-1].item()
        else:
            raise ValueError(f"Unsupported TDD aggregate_fn: {self.aggregate_fn}")

        return float(intrinsic), obs_history
