from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from networks import FPVRNetwork, SACGaussianActor
from replay_buffer import ReplayBuffer


class FPVRModule:
    """Off-policy FPVR exploration module for SAC.

    Key differences from the PPO version (manipulation_ppo/fpvr.py):

    * **Shared replay buffer** -- no separate ``TransitionBuffer``.
      SR training samples from the same ``ReplayBuffer`` used by SAC.
    * **Behavior-policy tilt** -- FPVR shapes only the behavior policy used for
      data collection via a first-order Boltzmann approximation around the
      actor's pre-squash Gaussian mean.
    * **No KL coupling** -- ``estimate_kl_actor_vs_fpvr`` is removed entirely.
    * **Frozen phi encoder** -- ``phi(s)`` is treated as a fixed feature map so
      the SR target does not drift due to encoder updates.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        fpvr_dim: int = 128,
        sr_lr: float = 1e-3,
        lambda_c: float = 0.95,
        sf_gamma: float = 0.99,
        sr_coef: float = 1.0,
        whitening_update_every: int = 50,
        sr_batch_size: int = 256,
        sr_update_after: int = 1000,
        sr_updates_per_iter: int = 4,
        n_envs: int = 1,
        shift_limit: float = 1.0,
        whitening_buffer_capacity: int = 4096,
        xy_only: bool = False,
    ):
        self.device = device
        self.obs_dim = int(obs_dim)
        self.xy_only = bool(xy_only)
        self.fpvr_obs_dim = 2 if self.xy_only else self.obs_dim
        self.fpvr_dim = int(fpvr_dim)
        self.act_dim = int(act_dim)
        self.lambda_c = float(lambda_c)
        self.sf_gamma = float(sf_gamma)
        self.sr_coef = float(sr_coef)
        self.whitening_update_every = int(whitening_update_every)
        self.sr_batch_size = int(sr_batch_size)
        self.sr_update_after = int(sr_update_after)
        self.sr_updates_per_iter = int(sr_updates_per_iter)
        self.n_envs = int(max(1, n_envs))
        self.shift_limit = float(shift_limit)
        self.whitening_buffer_capacity = int(max(0, whitening_buffer_capacity))

        self.net = FPVRNetwork(obs_dim=self.fpvr_obs_dim, act_dim=act_dim, fpvr_dim=fpvr_dim).to(device)
        for p in self.net.phi_net.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.Adam(self.net.psi_net.parameters(), lr=sr_lr)

        self.c_vec = torch.zeros(self.n_envs, fpvr_dim, device=device)
        self.running_mean = torch.zeros(fpvr_dim, device=device)
        self.running_cov = torch.eye(fpvr_dim, device=device)
        self.whitening_matrix = torch.eye(fpvr_dim, device=device)
        self.whitening_update_count = 0
        self.last_stats: dict = {}
        if self.whitening_buffer_capacity > 0:
            self.whitening_obs_buffer = torch.zeros(
                self.whitening_buffer_capacity, self.fpvr_obs_dim, device=device
            )
        else:
            self.whitening_obs_buffer = None
        self.whitening_obs_ptr = 0
        self.whitening_obs_size = 0

    # ------------------------------------------------------------------
    # ZCA whitening
    # ------------------------------------------------------------------

    def _update_whitening(self, phi_batch: torch.Tensor):
        with torch.no_grad():
            batch_mean = phi_batch.mean(dim=0)
            centered = phi_batch - batch_mean
            cov = centered.T @ centered / max(1, phi_batch.shape[0])
            ema = 0.01
            self.running_mean = (1.0 - ema) * self.running_mean + ema * batch_mean
            self.running_cov = (1.0 - ema) * self.running_cov + ema * cov
            if self.whitening_update_count % self.whitening_update_every == 0:
                u, s, _ = torch.svd(self.running_cov)
                inv_sqrt = 1.0 / torch.sqrt(torch.clamp(s, min=1e-5))
                self.whitening_matrix = u @ torch.diag(inv_sqrt) @ u.T
            self.whitening_update_count += 1

    def _select_fpvr_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.xy_only:
            return obs
        if obs.shape[-1] < 2:
            raise ValueError(f"xy_only requires obs with at least 2 dims, got {obs.shape}")
        return obs[..., :2]

    @torch.no_grad()
    def update_whitening_obs_buffer(self, obs_batch: torch.Tensor | np.ndarray):
        if self.whitening_obs_buffer is None or self.whitening_buffer_capacity <= 0:
            return
        obs_t = torch.as_tensor(obs_batch, device=self.device, dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if obs_t.numel() == 0:
            return
        obs_t = self._select_fpvr_obs(obs_t)
        if obs_t.shape[1] != self.fpvr_obs_dim:
            raise ValueError(f"Expected fpvr_obs_dim={self.fpvr_obs_dim}, got {obs_t.shape}")

        if obs_t.shape[0] >= self.whitening_buffer_capacity:
            obs_t = obs_t[-self.whitening_buffer_capacity :]
            self.whitening_obs_buffer.copy_(obs_t)
            self.whitening_obs_ptr = 0
            self.whitening_obs_size = self.whitening_buffer_capacity
            return

        end = self.whitening_obs_ptr + obs_t.shape[0]
        if end <= self.whitening_buffer_capacity:
            self.whitening_obs_buffer[self.whitening_obs_ptr:end] = obs_t
        else:
            first = self.whitening_buffer_capacity - self.whitening_obs_ptr
            self.whitening_obs_buffer[self.whitening_obs_ptr:] = obs_t[:first]
            self.whitening_obs_buffer[: end - self.whitening_buffer_capacity] = obs_t[first:]
        self.whitening_obs_ptr = end % self.whitening_buffer_capacity
        self.whitening_obs_size = min(self.whitening_obs_size + obs_t.shape[0], self.whitening_buffer_capacity)

    @torch.no_grad()
    def _refresh_whitening_from_recent_obs(self):
        if self.whitening_obs_buffer is None or self.whitening_obs_size <= 0:
            return
        if self.whitening_obs_size < self.whitening_buffer_capacity:
            obs_batch = self.whitening_obs_buffer[: self.whitening_obs_size]
        else:
            obs_batch = torch.cat(
                [
                    self.whitening_obs_buffer[self.whitening_obs_ptr :],
                    self.whitening_obs_buffer[: self.whitening_obs_ptr],
                ],
                dim=0,
            )
        phi_recent = self.net.phi(obs_batch)
        self._update_whitening(phi_recent.detach())

    def _apply_whitening(self, phi_raw: torch.Tensor) -> torch.Tensor:
        return (phi_raw - self.running_mean) @ self.whitening_matrix

    # ------------------------------------------------------------------
    # c-vector management (per env slot)
    # ------------------------------------------------------------------

    def _env_ids_tensor(self, env_ids, batch_size: int) -> torch.Tensor:
        if env_ids is None:
            if batch_size == self.n_envs:
                return torch.arange(self.n_envs, device=self.device, dtype=torch.long)
            if self.n_envs == 1:
                return torch.zeros(batch_size, device=self.device, dtype=torch.long)
            raise ValueError("env_ids required when batch_size != n_envs and n_envs > 1")
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(batch_size)

    def reset_c(self, env_ids=None):
        with torch.no_grad():
            if env_ids is None:
                self.c_vec.zero_()
                return
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
            self.c_vec[ids] = 0.0

    @torch.no_grad()
    def update_c(self, phi_tilde: torch.Tensor, env_ids=None):
        ids = self._env_ids_tensor(env_ids, phi_tilde.shape[0])
        self.c_vec[ids] = self.lambda_c * self.c_vec[ids] + phi_tilde

    # ------------------------------------------------------------------
    # Penalty computation
    # ------------------------------------------------------------------

    def _normalize_c(self, c_vec: torch.Tensor) -> torch.Tensor:
        return F.normalize(c_vec, p=2, dim=-1, eps=1e-8)

    def _penalty_from_phi_action(
        self,
        phi_tilde: torch.Tensor,
        action_norm: torch.Tensor,
        c_vec: torch.Tensor,
    ) -> torch.Tensor:
        psi = self.net.psi(phi_tilde, action_norm)
        c_norm = self._normalize_c(c_vec)
        psi_norm = F.normalize(psi, p=2, dim=1, eps=1e-8)
        return (psi_norm * c_norm).sum(dim=1)

    def _clip_shift(self, shift: torch.Tensor) -> torch.Tensor:
        if self.shift_limit <= 0:
            return shift
        shift_norm = shift.norm(dim=1, keepdim=True)
        scale = torch.clamp(self.shift_limit / (shift_norm + 1e-8), max=1.0)
        return shift * scale

    @torch.no_grad()
    def compute_penalty(self, obs: torch.Tensor, action_norm: torch.Tensor,
                        env_ids=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw penalty ``cos(psi, c)`` for given (obs, action_norm).

        Args:
            obs: [B, obs_dim]
            action_norm: [B, act_dim]  (tanh-squashed, in [-1, 1])
            env_ids: optional [B] env slot indices

        Returns:
            penalty_raw: [B] cosine similarity in [-1, 1]
            phi_tilde: [B, D] whitened features (for c update)
        """
        ids = self._env_ids_tensor(env_ids, obs.shape[0])
        fpvr_obs = self._select_fpvr_obs(obs)
        phi_raw = self.net.phi(fpvr_obs)
        phi_tilde = self._apply_whitening(phi_raw)
        penalty_raw = self._penalty_from_phi_action(
            phi_tilde.detach(),
            action_norm,
            self.c_vec[ids].detach(),
        )
        return penalty_raw, phi_tilde

    def behavior_dist_params(
        self,
        actor: SACGaussianActor,
        obs: torch.Tensor,
        beta: float,
        env_ids=None,
        c_override: torch.Tensor | None = None,
        fpvr_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """First-order FPVR tilt of the actor's pre-squash Gaussian.

        Returns behavior mean/log_std together with penalty gradient and
        whitened state features.
        """
        # Replay batches do not retain environment-slot ids.  When the caller
        # supplies an explicit c-vector (the SR update uses the mean c), slot
        # lookup is unnecessary and would fail for n_envs > 1.
        ids = None if c_override is not None else self._env_ids_tensor(env_ids, obs.shape[0])
        obs_det = obs.detach()
        fpvr_obs = self._select_fpvr_obs(obs_det)
        with torch.no_grad():
            phi_tilde = self._apply_whitening(self.net.phi(fpvr_obs)).detach()
            mu, log_std, std = actor.dist_params(obs_det)
            mu_det = mu.detach()
            log_std_det = log_std.detach()
            std_det = std.detach()

        u_ref = mu_det.clone().requires_grad_(True)
        c_used = self.c_vec[ids].detach() if c_override is None else c_override.detach()
        penalty = self._penalty_from_phi_action(phi_tilde, torch.tanh(u_ref), c_used)
        grad_u = torch.autograd.grad(penalty.sum(), u_ref, only_inputs=True)[0]

        shift = beta * std_det.pow(2) * grad_u
        shift = self._clip_shift(shift)
        # Default: first-order Boltzmann tilt around the actor mean.
        # fpvr_only=True drops the actor-prior term and keeps only the FPVR-driven shift.
        mu_beh = -shift if fpvr_only else (mu_det - shift)
        return mu_beh, log_std_det, grad_u.detach(), phi_tilde

    @torch.no_grad()
    def sample_behavior_action(
        self,
        actor: SACGaussianActor,
        obs: torch.Tensor,
        beta: float,
        env_ids=None,
        c_override: torch.Tensor | None = None,
        deterministic: bool = False,
        fpvr_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Sample from the first-order FPVR-tilted behavior policy."""
        with torch.enable_grad():
            mu_beh, log_std, grad_u, phi_tilde = self.behavior_dist_params(
                actor,
                obs,
                beta,
                env_ids=env_ids,
                c_override=c_override,
                fpvr_only=fpvr_only,
            )

        if deterministic:
            action_norm = torch.tanh(mu_beh)
            action_env = actor.action_tf.to_env(action_norm)
            logp = None
        else:
            action_env, action_norm, logp, _ = actor.sample_from_params(mu_beh, log_std)

        ids = None if c_override is not None else self._env_ids_tensor(env_ids, obs.shape[0])
        c_used = self.c_vec[ids].detach() if c_override is None else c_override.detach()
        penalty = self._penalty_from_phi_action(phi_tilde, action_norm, c_used)
        base_mu = actor.dist_params(obs.detach())[0].detach()
        shift = mu_beh - base_mu
        base_mu_norm = base_mu.norm(dim=1).detach()
        shift_ratio = shift.norm(dim=1).detach() / (base_mu_norm + 1e-8)
        info = {
            "phi_tilde": phi_tilde.detach(),
            "penalty": penalty.detach(),
            "grad_norm": grad_u.norm(dim=1).detach(),
            "shift_norm": shift.norm(dim=1).detach(),
            "base_mu_norm": base_mu_norm,
            "shift_ratio": shift_ratio,
            "mu_norm": mu_beh.norm(dim=1).detach(),
            "logp": None if logp is None else logp.detach(),
        }
        return action_env, action_norm, info

    # ------------------------------------------------------------------
    # SR training (from shared replay buffer)
    # ------------------------------------------------------------------

    def train_sr(
        self,
        buffer: ReplayBuffer,
        actor: SACGaussianActor,
        beta: float = 1.0,
        fpvr_only: bool = False,
    ) -> float | None:
        """Train successor-feature network from shared replay buffer.

        SR target: psi(s,a) ≈ phi_tilde(s) + gamma * (1-done) * psi(s', a_beh)
        where a_beh comes from the first-order FPVR-tilted behavior policy.
        """
        if len(buffer) < self.sr_update_after:
            return None
        self._refresh_whitening_from_recent_obs()
        losses = []
        for _ in range(self.sr_updates_per_iter):
            batch = buffer.sample(self.sr_batch_size, device=self.device)
            obs = batch["obs"]
            act = batch["action"]
            nxt = batch["next_obs"]
            done = batch["done"]

            fpvr_obs = self._select_fpvr_obs(obs)
            phi_raw = self.net.phi(fpvr_obs)
            phi_tilde = self._apply_whitening(phi_raw)
            psi_curr = self.net.psi(phi_tilde.detach(), act)

            with torch.no_grad():
                fpvr_next_obs = self._select_fpvr_obs(nxt)
                phi_next_raw = self.net.phi(fpvr_next_obs)
                phi_next = self._apply_whitening(phi_next_raw)
                # Replay data mixes env slots, so approximate past redundancy
                # with the mean c-vector when constructing the next behavior action.
                c_mean = self.c_vec.mean(dim=0, keepdim=True).expand(nxt.shape[0], -1)
                _, next_act, _ = self.sample_behavior_action(
                    actor,
                    nxt,
                    beta=beta,
                    c_override=c_mean,
                    deterministic=True,
                    fpvr_only=fpvr_only,
                )
                psi_next = self.net.psi(phi_next.detach(), next_act)

                target = phi_tilde.detach() + self.sf_gamma * (1.0 - done.unsqueeze(1)) * psi_next

            sr_loss = F.mse_loss(psi_curr, target.detach())
            loss = self.sr_coef * sr_loss
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=10.0)
            self.optim.step()
            losses.append(float(sr_loss.item()))

        mean_loss = float(np.mean(losses))
        self.last_stats["sr_loss"] = mean_loss
        return mean_loss
