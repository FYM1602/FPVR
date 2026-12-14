"""Hidden, periodically changing-goal PointMaze U-Maze benchmark.

Unlike a goal-conditioned task, the policy receives only the PointMaze
kinematic observation.  A shared target changes every fixed number of global
environment transitions, including potentially during an episode.  Thus the
transition dynamics are stationary but the task-reward map is piecewise
non-stationary from the agent's observation.

FPVR remains a behavior-policy tilt only: SAC's reward target and actor update
are not changed.  HER is deliberately disabled because the active goal is not
part of the policy observation and changes during training.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from gymnasium import spaces

import train as shared_train


TASK = {
    "name": "umaze_hidden_periodic_goal_v1",
    "env_name": "PointMaze_UMaze-v3",
    # The two endpoints require different behavior from the upper-right reset:
    # one goes left along the top branch, the other goes around the U bend.
    "reset_cell": (1, 3),
    "goal_cells": ((1, 1), (3, 1)),
    "max_episode_steps": 300,
}


def cell_key(cell: tuple[int, int]) -> str:
    return f"{int(cell[0])},{int(cell[1])}"


def make_goal_schedule(seed: int, n_intervals: int) -> list[tuple[int, int]]:
    """Predeclare an alternating endpoint schedule before a run begins."""
    rng = np.random.default_rng(int(seed) + 44_117)
    endpoints = list(TASK["goal_cells"])
    first = endpoints[int(rng.integers(len(endpoints)))]
    schedule = [first]
    for _ in range(1, int(n_intervals)):
        schedule.append(endpoints[1] if schedule[-1] == endpoints[0] else endpoints[0])
    return schedule


@dataclass
class IntervalRecord:
    interval_id: int
    start_step: int
    goal_cell: tuple[int, int]
    first_reward_step: int | None = None
    reward_count: int = 0

    def as_dict(self, end_step: int) -> dict[str, Any]:
        delay = None if self.first_reward_step is None else self.first_reward_step - self.start_step
        return {
            "interval_id": int(self.interval_id),
            "start_step": int(self.start_step),
            "end_step": int(end_step),
            "goal_cell": list(self.goal_cell),
            "goal": cell_key(self.goal_cell),
            "first_reward_step": self.first_reward_step,
            "first_reward_delay": delay,
            "reward_count": int(self.reward_count),
        }


@dataclass
class SwitchController:
    schedule: list[tuple[int, int]]
    switch_interval: int
    total_steps: int = 0
    active_interval: int = 0
    wrappers: list[Any] = field(default_factory=list)
    intervals: list[IntervalRecord] = field(default_factory=list)
    reward_events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.switch_interval <= 0:
            raise ValueError("switch_interval must be positive")
        if len(self.schedule) < 2:
            raise ValueError("A non-stationary task requires at least two schedule entries.")
        self.intervals.append(IntervalRecord(0, 0, tuple(self.schedule[0])))

    @property
    def current_goal(self) -> tuple[int, int]:
        return tuple(self.schedule[self.active_interval])

    def register(self, wrapper: Any) -> None:
        self.wrappers.append(wrapper)
        wrapper.set_hidden_goal(self.current_goal)

    def before_transition(self) -> None:
        """Switch only after an exact multiple of completed global transitions."""
        expected_interval = self.total_steps // self.switch_interval
        if expected_interval <= self.active_interval:
            return
        if expected_interval >= len(self.schedule):
            raise RuntimeError("Schedule exhausted before the requested total step budget.")
        self.active_interval = int(expected_interval)
        record = IntervalRecord(self.active_interval, self.total_steps, self.current_goal)
        self.intervals.append(record)
        for wrapper in self.wrappers:
            wrapper.set_hidden_goal(self.current_goal)

    def after_transition(self, reward: float, env_index: int) -> None:
        self.total_steps += 1
        if float(reward) <= 0.0:
            return
        record = self.intervals[-1]
        record.reward_count += 1
        if record.first_reward_step is None:
            record.first_reward_step = int(self.total_steps)
        self.reward_events.append(
            {
                "global_step": int(self.total_steps),
                "interval_id": int(self.active_interval),
                "goal": cell_key(record.goal_cell),
                "env_index": int(env_index),
                "reward": float(reward),
            }
        )

    def metrics(self) -> dict[str, float | int]:
        current = self.intervals[-1]
        delay = -1 if current.first_reward_step is None else current.first_reward_step - current.start_step
        return {
            "active_switch": int(self.active_interval),
            "active_rewards": int(current.reward_count),
            "active_first_delay": int(delay),
            "total_task_rewards": int(len(self.reward_events)),
        }

    def summary(self, total_steps: int) -> dict[str, Any]:
        records = [record.as_dict(min(total_steps, record.start_step + self.switch_interval)) for record in self.intervals]
        post_switch = records[1:]
        capped = [
            self.switch_interval if row["first_reward_delay"] is None else int(row["first_reward_delay"])
            for row in post_switch
        ]
        return {
            "goal_schedule": [list(goal) for goal in self.schedule],
            "switch_interval": int(self.switch_interval),
            "intervals": records,
            "post_switch_first_reward_delay_mean": float(np.mean(capped)) if capped else None,
            "post_switch_first_reward_delay_std": float(np.std(capped)) if capped else None,
            "post_switch_recovery_rate": float(
                np.mean([row["first_reward_delay"] is not None for row in post_switch])
            ) if post_switch else None,
            "online_task_reward_sum": int(len(self.reward_events)),
            "reward_events": list(self.reward_events),
        }


class HiddenPeriodicGoalPointMaze(gym.Wrapper):
    """Hide desired_goal and allow a shared target to change mid-episode."""

    def __init__(self, env: gym.Env, controller: SwitchController, env_index: int, reset_cell: tuple[int, int]):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("Expected the native PointMaze goal dictionary observation.")
        self.controller = controller
        self.env_index = int(env_index)
        self.reset_cell = tuple(reset_cell)
        self.observation_space = env.observation_space["observation"]

    def set_hidden_goal(self, cell: tuple[int, int]) -> None:
        raw = self.env.unwrapped
        goal = raw.maze.cell_rowcol_to_xy(np.asarray(cell, dtype=np.int64)).copy()
        # The native environment otherwise samples a new goal at reset.  We
        # overwrite it exactly and refresh the MuJoCo target site; desired_goal
        # is never returned by this wrapper.
        raw.goal = goal
        raw.update_target_site_pos()

    @staticmethod
    def _policy_observation(observation: dict) -> np.ndarray:
        return np.asarray(observation["observation"], dtype=np.float32)

    def reset(self, **kwargs):
        options = dict(kwargs.pop("options", {}) or {})
        options["reset_cell"] = self.reset_cell
        observation, info = self.env.reset(options=options, **kwargs)
        self.set_hidden_goal(self.controller.current_goal)
        info = dict(info)
        # Stored for logging only, never present in the policy observation.
        info["active_hidden_goal_cell"] = self.controller.current_goal
        return self._policy_observation(observation), info

    def step(self, action):
        self.controller.before_transition()
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.controller.after_transition(float(reward), self.env_index)
        info = dict(info)
        info["active_hidden_goal_cell"] = self.controller.current_goal
        info["global_task_step"] = self.controller.total_steps
        return self._policy_observation(observation), reward, terminated, truncated, info


def make_hidden_goal_env(task: dict, controller: SwitchController, env_index: int, render_mode=None):
    gym.register_envs(gymnasium_robotics)
    raw = gym.make(
        task["env_name"],
        reward_type="sparse",
        continuing_task=False,
        reset_target=False,
        max_episode_steps=int(task["max_episode_steps"]),
        render_mode=render_mode,
    )
    wrapper = HiddenPeriodicGoalPointMaze(raw, controller, env_index, task["reset_cell"])
    controller.register(wrapper)
    return wrapper


@contextmanager
def patched_task(task: dict, controller: SwitchController):
    original = shared_train.make_env

    def factory(env_name="PointMaze_UMaze-v3", reward_type="sparse", render_mode=None):
        return make_hidden_goal_env(task, controller, len(controller.wrappers), render_mode)

    shared_train.make_env = factory
    try:
        yield
    finally:
        shared_train.make_env = original


def save_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def serializable_task(total_timesteps: int, switch_interval: int, seed: int) -> dict[str, Any]:
    n_intervals = int(np.ceil(total_timesteps / switch_interval))
    return {
        "name": TASK["name"],
        "env_name": TASK["env_name"],
        "policy_observation": "native PointMaze observation only: [x, y, vx, vy]",
        "hidden_goal": True,
        "fixed_reset_cell": list(TASK["reset_cell"]),
        "goal_cells": [list(cell) for cell in TASK["goal_cells"]],
        "goal_schedule": [list(cell) for cell in make_goal_schedule(seed, n_intervals)],
        "goal_switch_interval_env_steps": int(switch_interval),
        "target_changes_within_episode": True,
        "sparse_reward": "1 on entering active target; 0 otherwise",
        "max_episode_steps": int(TASK["max_episode_steps"]),
        "her": False,
    }


def smoke_test(args) -> dict[str, Any]:
    schedule = make_goal_schedule(args.seeds[0], 3)
    controller = SwitchController(schedule, switch_interval=5)
    env = make_hidden_goal_env(TASK, controller, 0)
    observation, info = env.reset(seed=args.seeds[0])
    assert observation.shape == (4,), f"Goal leaked into policy observation: {observation.shape}"
    start_goal = tuple(controller.current_goal)
    for _ in range(7):
        env.step(env.action_space.sample())
    assert controller.active_interval == 1, "Goal did not switch after exactly five transitions."
    assert tuple(controller.current_goal) != start_goal, "Goal switch repeated the same endpoint."
    payload = {
        "policy_observation_shape": list(observation.shape),
        "policy_observation": observation.tolist(),
        "initial_goal": list(start_goal),
        "goal_after_five_completed_steps": list(controller.current_goal),
        "global_steps": controller.total_steps,
        "intervals": controller.summary(controller.total_steps)["intervals"],
        "passed": True,
    }
    env.close()
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(parents=[shared_train.build_arg_parser(add_help=False)])
    parser.add_argument("--methods", nargs="+", choices=["sac", "fpvr", "sr", "sp", "etd"],
                        default=["sac", "fpvr", "sr", "sp", "etd"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[801, 802, 803, 804, 805])
    parser.add_argument("--experiment_dir", default="nonstationary_goal_experiments")
    parser.add_argument("--goal_switch_interval", type=int, default=10_000)
    parser.add_argument("--smoke_test", action="store_true")
    parser.set_defaults(
        reward_type="sparse", n_envs=4, total_timesteps=50_000,
        learning_starts=1_000, utd_ratio=4, her_k=0, reward_scale=10.0,
        success_replay_fraction=0.0, alpha_min=0.05,
        gif_interval_steps=0, save_every=0, log_interval=1_000,
        xy_only=True, fpvr_dim=128, fpvr_beta=100.0,
        fpvr_shift_limit=1.0, fpvr_lambda_c=0.95, fpvr_sf_gamma=0.9,
        fpvr_sr_updates=1, intrinsic_beta=0.1, run_name="nonstationary_hidden_goal_umaze",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.total_timesteps % args.goal_switch_interval != 0:
        raise ValueError("total_timesteps must be divisible by goal_switch_interval for a fixed protocol.")
    n_intervals = args.total_timesteps // args.goal_switch_interval
    root = os.path.abspath(os.path.join(args.experiment_dir, TASK["name"]))
    os.makedirs(root, exist_ok=True)
    if args.smoke_test:
        payload = smoke_test(args)
        with open(os.path.join(root, "smoke_test.json"), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print("[SmokeTest] " + json.dumps(payload, sort_keys=True))
        return

    results: list[dict[str, Any]] = []
    for method in args.methods:
        for seed in args.seeds:
            schedule = make_goal_schedule(seed, n_intervals)
            controller = SwitchController(schedule, switch_interval=args.goal_switch_interval)
            run_args = copy.deepcopy(args)
            run_args.env_name = TASK["env_name"]
            run_args.seed = int(seed)
            run_args.use_fpvr = method == "fpvr"
            run_args.exploration_baseline = method if method in {"sr", "sp", "etd"} else "none"
            run_args.run_name = f"{TASK['name']}_{method}_seed{seed}"
            run_args.save_dir = os.path.join(root, "runs")
            log_history: list[dict[str, Any]] = []

            def extra_metrics() -> dict[str, float | int]:
                metrics = controller.metrics()
                log_history.append({"step": int(controller.total_steps), **metrics})
                return metrics

            print(
                f"[Benchmark] task={TASK['name']} method={method} "
                f"seed={seed} schedule={[cell_key(c) for c in schedule]}"
            )
            with patched_task(TASK, controller):
                train_info = shared_train.run_training(run_args, extra_log_metrics_fn=extra_metrics)
            controller_result = controller.summary(train_info["global_step"])
            row = {
                "method": method,
                "seed": int(seed),
                "steps": int(train_info["global_step"]),
                "task": serializable_task(args.total_timesteps, args.goal_switch_interval, seed),
                "nonstationary_metrics": controller_result,
                "run_dir": train_info["run_dir"],
            }
            results.append(row)
            save_csv(os.path.join(train_info["run_dir"], "nonstationary_training_metrics.csv"), log_history)
            save_csv(os.path.join(train_info["run_dir"], "reward_events.csv"), controller.reward_events)
            with open(os.path.join(train_info["run_dir"], "nonstationary_result.json"), "w", encoding="utf-8") as handle:
                json.dump(row, handle, indent=2)
            print("[BenchmarkResult] " + json.dumps(row, sort_keys=True))

    payload = {
        "task_spec": serializable_task(args.total_timesteps, args.goal_switch_interval, args.seeds[0]),
        "args": vars(args),
        "runs": results,
        "claim_boundary": (
            "Online reward re-discovery after hidden periodic target switches only; "
            "not a claim about asymptotic or deployed target-policy optimality."
        ),
    }
    output = os.path.join(root, "results.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[Benchmark] Saved {output}")


if __name__ == "__main__":
    main()
