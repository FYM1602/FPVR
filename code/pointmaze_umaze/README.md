# PointMaze-UMaze Experiments

This module contains the code for the two PointMaze experiments reported in
the paper:

1. reward-free coverage and repeated re-coverage; and
2. online learning with a hidden, periodically switching sparse reward.

The environment is Gymnasium-Robotics `PointMaze_UMaze-v3`, denoted
**PointMaze-UMaze** in the paper. Run all commands below from this directory.

## Installation

Python 3.10 was used for the experiments. Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

MuJoCo may require a headless rendering backend on a server. For example:

```bash
export MUJOCO_GL=egl
```

## Directory structure

- `point_maze_fpvr/`: reward-free coverage benchmark and coverage plotting.
- `mujoco_sac/`: shared SAC implementation, FPVR behavior-policy tilt,
  non-stationary task, and success-rate plotting.
- `configs/`: the final paper protocols in a compact machine-readable form.
- `paper_results/`: reported summaries and the logged JSON records used to
  reconstruct the non-stationary success-rate figure.
- `third_party/`: license information for the ETD baseline implementation.

## 1. Reward-free coverage

All methods start at cell `(1,1)` and interact for 100,000 steps. Extrinsic
rewards are discarded. Each free maze cell is divided into `4 x 4` bins;
coverage is reported cumulatively and within a 20,000-step window. The five
seeds are 123--127.

```bash
python point_maze_fpvr/coverage_benchmark.py \
  --env_name PointMaze_UMaze-v3 \
  --reward_type dense \
  --methods sac fpvr sr sp etd \
  --num_seeds 5 \
  --base_seed 123 \
  --episode_length 100000 \
  --init_position 1 1 \
  --bin_per_cell 4 \
  --periodic_reset_interval_steps 20000 \
  --hidden_dim 256 \
  --feature_dim 256 \
  --buffer_capacity 100000 \
  --batch_size 256 \
  --learning_starts 100 \
  --actor_lr 3e-4 \
  --intrinsic_lr 1e-3 \
  --gamma_sf 0.5 \
  --target_tau 0.005 \
  --fpvr_lambda_c 0.9 \
  --fpvr_whitening_update_every 200 \
  --fpvr_whitening_buffer_capacity 10000 \
  --xy_only \
  --comparison_name pointmaze_umaze_coverage
```

The command prints the timestamped comparison directory. Recreate the paper
coverage plot with:

```bash
python point_maze_fpvr/make_umaze_paper_coverage.py \
  point_maze_fpvr/comparisons/<timestamp>__pointmaze_umaze_coverage
```

The numerical summary of the reported five-seed run is provided in
`paper_results/coverage/summary.json`.

## 2. Non-stationary sparse-reward learning

Every episode starts at `(1,3)`. The active target is hidden from the policy
and alternates between `(1,1)` and `(3,1)` every 10,000 global transitions,
including switches within an episode. Reaching it gives reward 1 and terminates
the episode; otherwise the reward is zero. Training uses four parallel
environments for 50,000 transitions, an episode horizon of 300, UTD 4, reward
scale 10, no HER, and no successful-transition replay. FPVR uses
`beta=100`, feature width 128, `lambda=0.95`, successor discount 0.9, and a
pre-squash mean-shift limit of 1.0.

Run all five methods with matched seeds 801--805:

```bash
python mujoco_sac/nonstationary_goal_benchmark.py \
  --methods fpvr sac sr sp etd \
  --seeds 801 802 803 804 805 \
  --experiment_dir nonstationary_runs/matched
```

FPVR seeds 901--905 are additional robustness runs. Their records are in
`paper_results/nonstationary/fpvr`.

The benchmark defaults in `nonstationary_goal_benchmark.py` encode the final
protocol above. A fast environment/task check is available via:

```bash
python mujoco_sac/nonstationary_goal_benchmark.py --smoke_test
```

### Recreate the reported success-rate figure

The archived JSON files in `paper_results/nonstationary/baselines`
contain all five methods for each matched seed, including FPVR. They provide
the reward events and episode horizon for reconstructing the rolling success
rate. Recreate Figure 7 with:

```bash
python mujoco_sac/make_nonstationary_umaze_paper_figure.py \
  --input_dir paper_results/nonstationary/baselines \
  --expected_seeds 801 802 803 804 805 \
  --window_episodes 10 \
  --output_dir paper_results/nonstationary/reproduced_figure
```

Lines show five-seed means. The FPVR and SAC bands show one sample standard deviation. The output summary includes the normalized AUC for each seed.
FPVR changes only the behavior action used to populate replay; the SAC task
actor, critics, entropy update, and extrinsic-reward Bellman targets remain
unchanged.

## ETD attribution

The continuous-control ETD baseline is an adaptation of *Episodic Novelty
Through Temporal Distance* (Jiang et al., 2025). Its upstream implementation is
distributed under Apache License 2.0; the license text is included in
`third_party/ETD_APACHE_2.0_LICENSE.txt`.
