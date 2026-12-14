"""Coverage tracking helpers for PointMaze exploration benchmarks."""
from __future__ import annotations

import csv
import json
import os

import numpy as np


class FineGridCoverageTracker:
    """Track cumulative and windowed fine-grid occupancy over a PointMaze layout."""

    def __init__(
        self,
        env,
        bin_per_cell: int,
        coverage_interval_steps: int,
        output_dir: str,
        periodic_reset_interval_steps: int = 0,
        save_plots: bool = True,
        save_snapshots: bool = True,
    ):
        maze = getattr(env.unwrapped, "maze", None)
        maze_map = getattr(maze, "maze_map", None) if maze is not None else None
        if maze is None or maze_map is None:
            raise ValueError("PointMaze maze metadata is unavailable; cannot build coverage tracker.")
        if int(bin_per_cell) <= 0:
            raise ValueError("--bin_per_cell must be a positive integer.")

        self.maze = maze
        self.maze_map = np.asarray(maze_map, dtype=np.int32)
        self.rows, self.cols = self.maze_map.shape
        self.bin_per_cell = int(bin_per_cell)
        self.coverage_interval_steps = int(max(0, coverage_interval_steps))
        self.periodic_reset_interval_steps = int(max(0, periodic_reset_interval_steps))
        self.output_dir = output_dir
        self.coverage_dir = os.path.join(output_dir, "coverage_snapshots")
        self.save_plots = bool(save_plots)
        self.save_snapshots = bool(save_snapshots)

        self.cell_scale = float(getattr(maze, "maze_size_scaling", 1.0))
        self.half_scale = 0.5 * self.cell_scale

        self.counts = np.zeros(
            (self.rows * self.bin_per_cell, self.cols * self.bin_per_cell),
            dtype=np.int64,
        )
        self.free_mask = np.repeat(
            np.repeat(self.maze_map == 0, self.bin_per_cell, axis=0),
            self.bin_per_cell,
            axis=1,
        )

        self.visited_bins: set[tuple[int, int]] = set()
        self.windowed_visited_bins: set[tuple[int, int]] = set()
        self.trajectory_xy: list[tuple[float, float]] = []
        self.trajectory_bins: list[tuple[int, int]] = []
        self.coverage_steps: list[int] = [0]
        self.coverage_values: list[int] = [0]
        self.cumulative_coverage_values: list[int] = []
        self.windowed_coverage_values: list[int] = []
        self.last_saved_coverage_step = -1
        self.last_cumulative_step: int | None = None
        self.last_windowed_step: int | None = None

        os.makedirs(self.output_dir, exist_ok=True)
        if self.coverage_interval_steps > 0 and self.save_snapshots:
            os.makedirs(self.coverage_dir, exist_ok=True)

    def _cell_center_xy(self, row: int, col: int) -> np.ndarray:
        return np.asarray(self.maze.cell_rowcol_to_xy((int(row), int(col))), dtype=np.float32)

    def xy_to_bin(self, xy) -> tuple[int, int] | None:
        xy_arr = np.asarray(xy, dtype=np.float32).reshape(-1)
        if xy_arr.size < 2:
            return None
        row, col = self.maze.cell_xy_to_rowcol(xy_arr[:2])
        row = int(row)
        col = int(col)
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return None

        center = self._cell_center_xy(row, col)
        left = float(center[0] - self.half_scale)
        top = float(center[1] + self.half_scale)
        local_x = (float(xy_arr[0]) - left) / self.cell_scale
        local_y = (top - float(xy_arr[1])) / self.cell_scale
        local_x = min(max(local_x, 0.0), np.nextafter(1.0, 0.0))
        local_y = min(max(local_y, 0.0), np.nextafter(1.0, 0.0))
        sub_col = min(self.bin_per_cell - 1, int(local_x * self.bin_per_cell))
        sub_row = min(self.bin_per_cell - 1, int(local_y * self.bin_per_cell))
        return row * self.bin_per_cell + sub_row, col * self.bin_per_cell + sub_col

    def record(self, xy, step: int):
        xy_arr = np.asarray(xy, dtype=np.float32).reshape(-1)
        if xy_arr.size < 2:
            return
        bin_idx = self.xy_to_bin(xy_arr[:2])
        if bin_idx is None:
            return

        bin_row, bin_col = int(bin_idx[0]), int(bin_idx[1])
        step = int(step)
        self.trajectory_xy.append((float(xy_arr[0]), float(xy_arr[1])))
        self.trajectory_bins.append((bin_row, bin_col))
        self.counts[bin_row, bin_col] += 1
        self.visited_bins.add((bin_row, bin_col))
        self.windowed_visited_bins.add((bin_row, bin_col))

        if self.last_cumulative_step != step:
            self.cumulative_coverage_values.append(len(self.visited_bins))
            self.last_cumulative_step = step

        # Windowed coverage follows visual_gridworld semantics:
        # record one value per environment step (plus step 0), and reset the
        # window *after* recording the boundary step.
        if self.last_windowed_step != step:
            self.windowed_coverage_values.append(len(self.windowed_visited_bins))
            self.last_windowed_step = step
            if self.periodic_reset_interval_steps > 0 and step > 0 and step % self.periodic_reset_interval_steps == 0:
                self.windowed_visited_bins = {(bin_row, bin_col)}

        if step > 0 and self.coverage_interval_steps > 0 and step % self.coverage_interval_steps == 0:
            self.coverage_steps.append(step)
            self.coverage_values.append(len(self.visited_bins))
            if self.save_snapshots:
                self.save_coverage_snapshot(step)

    def finalize(self, total_steps: int):
        total_steps = int(total_steps)
        if self.coverage_steps[-1] != total_steps:
            self.coverage_steps.append(total_steps)
            self.coverage_values.append(len(self.visited_bins))
        expected_points = total_steps + 1
        if len(self.cumulative_coverage_values) == 0:
            self.cumulative_coverage_values = [0] * expected_points
        elif len(self.cumulative_coverage_values) < expected_points:
            self.cumulative_coverage_values.extend(
                [self.cumulative_coverage_values[-1]] * (expected_points - len(self.cumulative_coverage_values))
            )
        elif len(self.cumulative_coverage_values) > expected_points:
            self.cumulative_coverage_values = self.cumulative_coverage_values[:expected_points]
        if len(self.windowed_coverage_values) == 0:
            self.windowed_coverage_values = [0] * expected_points
        elif len(self.windowed_coverage_values) < expected_points:
            self.windowed_coverage_values.extend(
                [self.windowed_coverage_values[-1]] * (expected_points - len(self.windowed_coverage_values))
            )
        elif len(self.windowed_coverage_values) > expected_points:
            self.windowed_coverage_values = self.windowed_coverage_values[:expected_points]
        self.save_summary_metadata(total_steps)
        self.save_trajectory()
        self.save_coverage_curve()
        self.save_windowed_coverage_curve()
        self.save_heatmap()

    def save_summary_metadata(self, total_steps: int):
        payload = {
            "maze_shape": [int(self.rows), int(self.cols)],
            "bin_per_cell": int(self.bin_per_cell),
            "fine_grid_shape": [int(self.counts.shape[0]), int(self.counts.shape[1])],
            "coverage_interval_steps": int(self.coverage_interval_steps),
            "periodic_reset_interval_steps": int(self.periodic_reset_interval_steps),
            "total_steps": int(total_steps),
            "trajectory_points": int(len(self.trajectory_xy)),
            "unique_bins_visited": int(len(self.visited_bins)),
            "cumulative_unique_bins_visited": int(self.cumulative_coverage_values[-1]),
            "windowed_unique_bins_visited": int(self.windowed_coverage_values[-1]),
            "total_visits": int(self.counts.sum()),
        }
        with open(os.path.join(self.output_dir, "coverage_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_trajectory(self):
        trajectory_xy = np.asarray(self.trajectory_xy, dtype=np.float32)
        np.save(os.path.join(self.output_dir, "trajectory.npy"), trajectory_xy)
        trajectory_bins = np.asarray(self.trajectory_bins, dtype=np.int64)
        np.save(os.path.join(self.output_dir, "trajectory_bins.npy"), trajectory_bins)

        csv_path = os.path.join(self.output_dir, "trajectory.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "x", "y", "bin_row", "bin_col"])
            for idx, ((x, y), (bin_row, bin_col)) in enumerate(zip(self.trajectory_xy, self.trajectory_bins)):
                writer.writerow([idx, x, y, bin_row, bin_col])

    def save_coverage_curve(self):
        curve = np.asarray(list(zip(self.coverage_steps, self.coverage_values)), dtype=np.int64)
        np.save(os.path.join(self.output_dir, "coverage_curve.npy"), curve)

        csv_path = os.path.join(self.output_dir, "coverage_curve.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "unique_bin_coverage"])
            for step, value in zip(self.coverage_steps, self.coverage_values):
                writer.writerow([step, value])

        if self.save_plots:
            self._save_curve_plot(
                curve,
                os.path.join(self.output_dir, "coverage_curve.png"),
                title="Cumulative Unique-Bin Coverage",
                ylabel="Unique Bins Visited",
            )

        dense_curve = np.asarray(self.cumulative_coverage_values, dtype=np.int64)
        np.save(os.path.join(self.output_dir, "coverage_cumulative.npy"), dense_curve)
        csv_path_dense = os.path.join(self.output_dir, "coverage_cumulative.csv")
        with open(csv_path_dense, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "unique_bin_coverage"])
            for step, value in enumerate(self.cumulative_coverage_values):
                writer.writerow([step, value])
        if self.save_plots:
            self._save_dense_curve_plot(
                dense_curve,
                os.path.join(self.output_dir, "coverage_cumulative.png"),
                title="Cumulative Unique-Bin Coverage",
                ylabel="Unique Bins Visited",
            )

    def save_windowed_coverage_curve(self):
        curve = np.asarray(self.windowed_coverage_values, dtype=np.int64)
        np.save(os.path.join(self.output_dir, "coverage_windowed.npy"), curve)
        # Backward-compatible alias for the benchmark script naming introduced earlier.
        np.save(os.path.join(self.output_dir, "periodic_reset_curve.npy"), curve)

        csv_path = os.path.join(self.output_dir, "coverage_windowed.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "unique_bin_coverage_since_last_periodic_reset"])
            for step, value in enumerate(self.windowed_coverage_values):
                writer.writerow([step, value])

        if self.save_plots:
            self._save_windowed_coverage_plot(curve, os.path.join(self.output_dir, "coverage_windowed.png"))
            self._save_windowed_coverage_plot(curve, os.path.join(self.output_dir, "periodic_reset_curve.png"))

    def save_coverage_snapshot(self, step: int):
        if int(step) == self.last_saved_coverage_step:
            return
        curve = np.asarray(list(zip(self.coverage_steps, self.coverage_values)), dtype=np.int64)
        np.save(os.path.join(self.coverage_dir, f"step_{int(step):09d}.npy"), curve)
        if self.save_plots:
            self._save_curve_plot(
                curve,
                os.path.join(self.coverage_dir, f"step_{int(step):09d}.png"),
                title="Cumulative Unique-Bin Coverage",
                ylabel="Unique Bins Visited",
            )
        self.last_saved_coverage_step = int(step)

    def save_heatmap(self):
        np.save(os.path.join(self.output_dir, "visit_counts.npy"), self.counts)
        if not self.save_plots:
            return
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[Coverage] Failed to import matplotlib for heatmap: {exc}")
            return

        display = np.full(self.counts.shape, np.nan, dtype=np.float32)
        display[self.free_mask] = self.counts[self.free_mask].astype(np.float32)

        fig, ax = plt.subplots(figsize=(8, 6))
        wall_overlay = np.zeros((*self.counts.shape, 4), dtype=np.float32)
        wall_overlay[~self.free_mask] = np.array([0.6, 0.6, 0.6, 1.0], dtype=np.float32)
        ax.imshow(wall_overlay, interpolation="nearest")
        im = ax.imshow(display, cmap="hot", interpolation="nearest")
        ax.set_title("PointMaze Fine-Bin Visit Count Heatmap")
        ax.set_xlabel("Fine Bin Column")
        ax.set_ylabel("Fine Bin Row")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Visit Count")
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "visit_heatmap.png"), dpi=160)
        plt.close(fig)

    def _save_curve_plot(self, curve: np.ndarray, path: str, title: str, ylabel: str):
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[Coverage] Failed to import matplotlib for coverage plot: {exc}")
            return

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(curve[:, 0], curve[:, 1], linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Environment Step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    def _save_windowed_coverage_plot(self, curve: np.ndarray, path: str):
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[Coverage] Failed to import matplotlib for coverage plot: {exc}")
            return

        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(curve.shape[0], dtype=np.int64)
        ax.plot(x, curve, linewidth=2.0)
        if self.periodic_reset_interval_steps > 0:
            for reset_step in range(self.periodic_reset_interval_steps, curve.shape[0], self.periodic_reset_interval_steps):
                ax.axvline(reset_step, color="darkred", linestyle="--", alpha=0.7, linewidth=1.2)
        ax.set_title("Windowed Unique-Bin Coverage")
        ax.set_xlabel("Environment Step")
        ax.set_ylabel("Unique Bins Since Last Reset")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    def _save_dense_curve_plot(self, curve: np.ndarray, path: str, title: str, ylabel: str):
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[Coverage] Failed to import matplotlib for coverage plot: {exc}")
            return

        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(curve.shape[0], dtype=np.int64)
        ax.plot(x, curve, linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Environment Step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

