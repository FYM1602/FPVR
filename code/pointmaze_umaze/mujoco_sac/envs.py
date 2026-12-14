import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation


# ---------------------------------------------------------------------------
# Observation normalization (Welford online algorithm)
# ---------------------------------------------------------------------------

class RunningMeanStd:
    """Track running mean and variance with Welford's online algorithm."""

    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.mean.shape):
            x = x[np.newaxis]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total


class ObsNormalizer:
    """Standalone observation normalizer for single- or multi-env training.

    Call ``update(raw_obs)`` to track statistics, then ``normalize(raw_obs)``
    to obtain zero-mean, unit-variance, clipped observations.  During
    evaluation only ``normalize`` should be called (no ``update``).
    """

    def __init__(self, obs_dim: int, clip: float = 10.0, epsilon: float = 1e-8):
        self.rms = RunningMeanStd(shape=(obs_dim,))
        self.clip = clip
        self.epsilon = epsilon

    def update(self, obs: np.ndarray):
        self.rms.update(obs)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(
            (obs - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon),
            -self.clip,
            self.clip,
        ).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "mean": self.rms.mean.copy(),
            "var": self.rms.var.copy(),
            "count": float(self.rms.count),
        }

    def load_state_dict(self, d: dict):
        self.rms.mean = np.asarray(d["mean"], dtype=np.float64)
        self.rms.var = np.asarray(d["var"], dtype=np.float64)
        self.rms.count = float(d["count"])


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def register_robotics_envs() -> None:
    """Register Gymnasium-Robotics environments (Fetch, Hand, etc.)."""
    import gymnasium_robotics  # type: ignore
    gym.register_envs(gymnasium_robotics)


def is_robotics_env_name(env_name: str) -> bool:
    robotics_prefixes = ("Fetch", "Hand", "PointMaze", "Maze")
    return env_name.startswith(robotics_prefixes)


def make_env(
    env_name: str = "Ant-v5",
    reward_type: str | None = "dense",
    render_mode: str | None = None,
):
    """Create a continuous-control Gymnasium env.

    * Robotics envs (Fetch, Hand, ...) are auto-registered and flattened.
    * Standard MuJoCo envs (Ant, HalfCheetah, ...) are created directly.
    * ``reward_type`` is only forwarded to robotics envs.
    """
    kwargs: dict = {"render_mode": render_mode}

    if is_robotics_env_name(env_name):
        register_robotics_envs()
        if reward_type is not None:
            kwargs["reward_type"] = reward_type

    env = gym.make(env_name, **kwargs)
    if isinstance(env.observation_space, spaces.Dict):
        env = FlattenObservation(env)
    return env


def get_obs_act_specs(env) -> tuple[int, int]:
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    return obs_dim, act_dim
