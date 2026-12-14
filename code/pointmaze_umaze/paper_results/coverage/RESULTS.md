# PointMaze U-Maze reward-free coverage

Environment: `PointMaze_UMaze-v3`; fixed start `(1,1)`; 100,000 environment
steps; 4 fine bins per maze cell side; five seeds (`123`--`127`); windowed
coverage counter reset every 20,000 steps. Curves report mean and one standard
deviation. Extrinsic rewards are ignored.

| Method | Final cumulative unique bins | Last 20k window unique bins |
|---|---:|---:|
| FPVR | 112.0 +/- 0.0 | 112.0 +/- 0.0 |
| ETD | 112.0 +/- 0.0 | 97.8 +/- 14.6 |
| SAC | 110.2 +/- 2.4 | 74.4 +/- 27.4 |
| SP | 106.2 +/- 5.6 | 33.6 +/- 9.8 |
| SR | 110.8 +/- 1.2 | 28.0 +/- 21.2 |

The cumulative metric saturates in the small U-Maze, so it does not separate
FPVR from ETD at 100k. The repeated 20k-window metric is the informative result:
FPVR re-covers all 112 reachable fine bins in every seed and every post-initial
window, while the baselines lose re-coverage efficiency.

This experiment supports a U-Maze reward-free coverage/re-coverage claim. It
does not by itself establish improved sparse-reward return. The reward-free
coverage experiment and downstream task-learning experiment share the U-Maze
geometry but have different purposes and training protocols. The downstream
experiment uses a fixed reset at `(1,3)`, hidden switching targets, four
parallel environments, reward scaling, and no HER or successful-transition
replay.
