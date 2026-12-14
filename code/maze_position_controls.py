"""Run from the code root. Saved arrays include the starting cell at index 0."""
from pathlib import Path
import numpy as np
from visual_minigrid_maze.fpvr_run import run_tabular_fpvr
from visual_minigrid_maze.visual_minigrid import SimpleEnv
from visual_minigrid_maze.config import Config


def main():
    output = Path("maze_position_controls")
    output.mkdir(exist_ok=True)
    cfg = Config()
    for variant in ("original", "cosine"):
        by_seed = []
        for seed in range(1, 11):
            np.random.seed(seed)
            env = SimpleEnv(size=20, render_mode="rgb_array", highlight=False)
            # Position-only agents never read pixels. Keep all MiniGrid transitions.
            env.render = lambda: None
            env.reset(seed=seed)
            run = run_tabular_fpvr(env, 9000, env.action_space.n, 400, cfg.sf_gamma, cfg.beta,
                                   reset_interval=3000, variant=variant)
            env.close()
            by_seed.append(run)
            print(variant, seed, run['coverage_cumulative'][-1], run['coverage_windowed'][-1], flush=True)
        arrays = {k:np.stack([r[k] for r in by_seed]) for k in
                  ("coverage_cumulative", "coverage_windowed", "counts")}
        assert np.all(arrays['counts'].sum(axis=(1, 2)) == 9001)
        assert np.all((arrays['counts'] > 0).sum(axis=(1, 2)) == arrays['coverage_cumulative'][:, -1])
        assert np.all(np.diff(arrays['coverage_cumulative'], axis=1) >= 0)
        np.savez_compressed(output / (variant + ".npz"), seeds=np.arange(1, 11), **arrays)
        for metric in ("coverage_cumulative", "coverage_windowed"):
            print("SUMMARY", variant, metric, arrays[metric][:, 3000::3000].mean(axis=0), flush=True)


if __name__ == '__main__':
    main()
