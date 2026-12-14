import numpy as np
import torch


class ReplayBuffer:
    """Pre-allocated circular replay buffer shared by SAC and FPVR SR training.

    Each transition stores ``(obs, action, reward, next_obs, done, fpvr_penalty)``.
    The ``fpvr_penalty`` field holds the raw FPVR penalty measured under the
    sampled behavior action. It is metadata for logging / FPVR analysis; SAC
    itself still trains on the environment reward only.
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 1_000_000,
                 her_k: int = 0, her_goal_dim: int = 2,
                 her_achieved_start: int = 0, her_desired_start: int = 2,
                 her_threshold: float = 0.45, her_reward_scale: float = 1.0,
                 n_envs: int = 1, success_replay_fraction: float = 0.0,
                 success_capacity: int = 100_000):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)

        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.fpvr_penalty = np.zeros(self.capacity, dtype=np.float32)

        self.her_k = int(max(0, her_k))
        self.her_goal_dim = int(her_goal_dim)
        self.her_achieved_start = int(her_achieved_start)
        self.her_desired_start = int(her_desired_start)
        self.her_threshold = float(her_threshold)
        self.her_reward_scale = float(her_reward_scale)
        self.episodes = [[] for _ in range(max(1, int(n_envs)))]
        self.success_replay_fraction = float(np.clip(success_replay_fraction, 0.0, 1.0))
        self.success_capacity = int(max(1, success_capacity))
        self.success_obs = np.zeros((self.success_capacity, obs_dim), dtype=np.float32)
        self.success_action = np.zeros((self.success_capacity, act_dim), dtype=np.float32)
        self.success_reward = np.zeros(self.success_capacity, dtype=np.float32)
        self.success_next_obs = np.zeros((self.success_capacity, obs_dim), dtype=np.float32)
        self.success_done = np.zeros(self.success_capacity, dtype=np.float32)
        self.success_fpvr_penalty = np.zeros(self.success_capacity, dtype=np.float32)
        self.success_ptr = 0
        self.success_size = 0

        self.ptr = 0
        self.size = 0

    def _store_direct(self, obs, action, reward: float, next_obs, done: float,
                      fpvr_penalty: float = 0.0):
        i = self.ptr
        self.obs[i] = np.asarray(obs, dtype=np.float32).ravel()
        self.action[i] = np.asarray(action, dtype=np.float32).ravel()
        self.reward[i] = float(reward)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32).ravel()
        self.done[i] = float(done)
        self.fpvr_penalty[i] = float(fpvr_penalty)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def store(self, obs, action, reward: float, next_obs, done: float,
              fpvr_penalty: float = 0.0, env_id: int = 0,
              success_signal: float | None = None):
        self._store_direct(obs, action, reward, next_obs, done, fpvr_penalty)
        if self.her_k <= 0 and self.success_replay_fraction <= 0:
            return
        transition = (
            np.asarray(obs, dtype=np.float32).copy(),
            np.asarray(action, dtype=np.float32).copy(),
            float(reward),
            np.asarray(next_obs, dtype=np.float32).copy(),
            float(done),
            float(fpvr_penalty),
            float(reward if success_signal is None else success_signal),
        )
        episode = self.episodes[int(env_id)]
        episode.append(transition)
        if done:
            if any(item[6] > 0 for item in episode):
                for item in episode:
                    self._store_success(*item[:6])
            if self.her_k > 0:
                self._flush_her_episode(episode)
            episode.clear()

    def _store_success(self, obs, action, reward, next_obs, done, fpvr_penalty):
        i = self.success_ptr
        self.success_obs[i] = obs
        self.success_action[i] = action
        self.success_reward[i] = reward
        self.success_next_obs[i] = next_obs
        self.success_done[i] = done
        self.success_fpvr_penalty[i] = fpvr_penalty
        self.success_ptr = (self.success_ptr + 1) % self.success_capacity
        self.success_size = min(self.success_size + 1, self.success_capacity)

    def _flush_her_episode(self, episode):
        """Add future-goal relabels after an episode ends.

        PointMaze flattened observations are ordered as achieved_goal,
        desired_goal, observation.  The configurable slices keep that
        assumption explicit rather than silently applying HER to other tasks.
        """
        if not episode:
            return
        a0 = self.her_achieved_start
        d0 = self.her_desired_start
        dim = self.her_goal_dim
        last = len(episode) - 1
        for i, (obs, action, _reward, next_obs, original_done, penalty, _success_signal) in enumerate(episode):
            future_ids = np.random.randint(i, len(episode), size=self.her_k)
            for future_id in future_ids:
                future_goal = episode[int(future_id)][3][a0:a0 + dim].copy()
                obs_h = obs.copy()
                next_obs_h = next_obs.copy()
                obs_h[d0:d0 + dim] = future_goal
                next_obs_h[d0:d0 + dim] = future_goal
                achieved_next = next_obs_h[a0:a0 + dim]
                reward_h = self.her_reward_scale * float(
                    np.linalg.norm(achieved_next - future_goal) <= self.her_threshold
                )
                done_h = float(bool(reward_h) or (i == last and bool(original_done)))
                self._store_direct(obs_h, action, reward_h, next_obs_h, done_h, penalty)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict:
        n_success = 0
        if self.success_size > 0 and self.success_replay_fraction > 0:
            n_success = min(batch_size, int(round(batch_size * self.success_replay_fraction)))
        n_main = batch_size - n_success
        idxs = np.random.randint(0, self.size, size=n_main)
        obs = self.obs[idxs]
        action = self.action[idxs]
        reward = self.reward[idxs]
        next_obs = self.next_obs[idxs]
        done = self.done[idxs]
        penalty = self.fpvr_penalty[idxs]
        if n_success > 0:
            sidx = np.random.randint(0, self.success_size, size=n_success)
            obs = np.concatenate([obs, self.success_obs[sidx]], axis=0)
            action = np.concatenate([action, self.success_action[sidx]], axis=0)
            reward = np.concatenate([reward, self.success_reward[sidx]], axis=0)
            next_obs = np.concatenate([next_obs, self.success_next_obs[sidx]], axis=0)
            done = np.concatenate([done, self.success_done[sidx]], axis=0)
            penalty = np.concatenate([penalty, self.success_fpvr_penalty[sidx]], axis=0)
            order = np.random.permutation(batch_size)
            obs, action, reward = obs[order], action[order], reward[order]
            next_obs, done, penalty = next_obs[order], done[order], penalty[order]
        return {
            "obs": torch.from_numpy(obs).to(device),
            "action": torch.from_numpy(action).to(device),
            "reward": torch.from_numpy(reward).to(device),
            "next_obs": torch.from_numpy(next_obs).to(device),
            "done": torch.from_numpy(done).to(device),
            "fpvr_penalty": torch.from_numpy(penalty).to(device),
        }

    def __len__(self):
        return self.size
