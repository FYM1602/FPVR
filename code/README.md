# FPVR experiment guide

[Paper](../paper/FPVR.pdf) · [Supplement](../paper/FPVR-Supplement.pdf) · [Project](../README.md)

Run the commands below from this `code/` directory with Python 3.10 or later. The tabular, image, Atari, and continuous-control experiments have separate entry points. A GPU is useful for training the neural agents. The archived analyses run on CPU.

## Results from the archived observations

The first command uses only the standard library. It averages four switch delays per seed before computing the sample standard deviations and exact paired sign-flip tests with Holm correction.

```bash
python table1/summary.py
```

To reproduce selected results across environments and regenerate the plots, install the analysis dependencies.

```bash
python -m pip install -r requirements-analysis.txt
python reproduce.py
python plot_maze_controls.py
python plot_umaze_heatmaps.py
```

| Paper location | Data and computation |
| --- | --- |
| Table 1 | [Switch delays](table1/switch_delays.csv) and [selected settings](table1/settings.json). A run with no observed success by the cap contributes 40,000 steps. |
| Figure 6 | [Per-run summaries](pointmaze_umaze/paper_results/coverage/summary.json). Compare cumulative coverage with coverage in the final 20,000 steps. |
| Figure 7 | [Matched reward records](pointmaze_umaze/paper_results/nonstationary/baselines/). The script reconstructs completed episodes across four environments, then averages the last ten outcomes at each checkpoint. It integrates each curve by the trapezoidal rule and divides by the 50,000-transition budget. The paired test compares FPVR and SAC on the same five seeds. |
| Appendix D.2 | [Position controls](maze_position_controls/). Both agents observe the same Maze layout for 9,000 steps. |
| Appendix D.4 | [Per-seed fine-bin counts](umaze_counts.npz) for five methods. |
| Appendix E.3 | [Paired scores](score_comparison.csv). The `native` arm uses cosine similarity and `dot` uses the inner product. |

Figure 7 and a JSON summary are saved in `reproduced_figure/`. The other plotting commands write `maze_position_controls/maze_position_controls.pdf` and `pointmaze_umaze_heatmaps.pdf`.

## FourRooms

Install the gridworld dependencies and try a short exploration run.

```bash
python -m pip install numpy matplotlib gymnasium minigrid
python tabular_minigrid_fourrooms/fourrooms_exploration.py \
  --n_seeds 1 --total_steps 300 --coverage_reset_interval 100
```

For the coverage and cover-time experiments in Figure 4 and the SR-target comparison in Appendix E.2, run the following.

```bash
python tabular_minigrid_fourrooms/fourrooms_exploration.py \
  --n_seeds 50 --total_steps 3000 --coverage_reset_interval 1000 --fpvr_sr_target min
python tabular_minigrid_fourrooms/fourrooms_cover_time.py --n_runs 50 --max_steps 30000
python tabular_minigrid_fourrooms/fourrooms_sr_target_test.py --total_steps 3000 --n_seeds 50
```

For the frozen-SR comparison in Appendix E.1, add `--compare_fixed True --fixed_sr_pretrain_steps 30000` to the 3,000-step exploration command. The following command runs the original goal-reaching protocol in Appendix D.1. The separate matched SARSA trace comparison in Table 1 is provided as switch-level data and an analysis script.

```bash
python tabular_minigrid_fourrooms/fourrooms_reward_experiment.py \
  --total_steps 200000 --refresh_k 40000 --eval_every 500 --n_seeds 10
```

## Visual Maze

Install PyTorch alongside the gridworld dependencies. The comparison driver averages the next-state successor features over actions. To select this target in the standalone training script, pass `--sf_target uniform_policy`.

```bash
python -m pip install torch opencv-python pillow
python visual_minigrid_maze/exploration_comparison.py \
  --methods random sr sp fpvr tabular_fpvr --n_seeds 10 \
  --total_steps 9000 --coverage_reset_interval 3000
```

In Figures 4 and 5, the position-based curve labeled *Tabular FPVR* is the norm-weighted reference. Run `python maze_position_controls.py` to regenerate the reference and cosine-control arrays. This rewrites the two files under `maze_position_controls/`. See [visual comparisons](visual_minigrid_maze/README_comparison.md) for the driver options.

## Atari 2600

Use a separate environment with the Atari dependencies and the appropriate ALE game ROMs. The following example selects one of the six games and sets the paper's training budget, seed count, and evaluation settings. This is a full training run.

```bash
python -m pip install -r fpvr_dqn_atari/requirements.txt
python fpvr_dqn_atari/main.py --env_name ALE/MontezumaRevenge-v5 \
  --total_frames 100000000 --num_seeds 10 --eval_episodes 30 --eval_epsilon 0.05 \
  --num_sf_channel 1 --sf_target min_redundancy --policy_type q_bias
```

The SF branch takes the most recent frame. The Q-network takes a four-frame stack. See the [Atari implementation](fpvr_dqn_atari/README.md) and Appendix D.3 for details.

## PointMaze

The [PointMaze guide](pointmaze_umaze/README.md) includes the full commands for reward-free coverage, hidden-goal adaptation, and matched Figure 7 reconstruction. To check the task setup in a fresh environment, run the following.

```bash
cd pointmaze_umaze
python -m pip install -r requirements.txt
python mujoco_sac/nonstationary_goal_benchmark.py --smoke_test
```

The reward-free experiment optimizes a PF-conditioned actor. For sparse rewards, FPVR shifts the SAC behavior policy and leaves the task learning objectives unchanged. Additional FPVR robustness runs are stored [separately](pointmaze_umaze/paper_results/nonstationary/fpvr/).
