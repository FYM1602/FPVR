<h1 align="center">FPVR</h1>
<h3 align="center">Future–Past Visitation Redundancy for Rapid Coverage Exploration in Reinforcement Learning</h3>

<p align="center">
  <strong>AAAI 2027</strong><br>
  Yiming Fei · Lang Qin · Yunpeng Qing · Shibo Zhou<br>
  Mengxiao Zhang · Jiazhuo Li · Rui Yan · Huajin Tang
</p>

<p align="center">
  <a href="paper/FPVR.pdf"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="paper/FPVR-Supplement.pdf"><strong>Supplementary material</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="code/README.md">Experiments</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**Which action leads to places the agent has visited least recently?** FPVR compares the places each action is expected to visit with a fading memory of the route so far. A small overlap favors an action that takes the agent into less familiar territory.

<p align="center">
  <img width="100%" src="assets/fourrooms.jpg" alt="FourRooms trajectory to position (10,10), recent visitation along the path, and predicted occupancy under a random walk">
  <br>
  <em>One location, two views of visitation. The route determines the persistence representation. A continuation policy determines the successor representation.</em>
</p>

For a candidate action $a$, the tabular score is

$$
\mathcal F^{(t)}(s_t,a) =
\frac{\langle \mathbf m(s_t,a),\mathbf c_t\rangle}
{\lVert\mathbf m(s_t,a)\rVert_2\,\lVert\mathbf c_t\rVert_2}.
$$

The successor vector $\mathbf m$ predicts discounted occupancy. The persistence vector $\mathbf c_t$ gives more weight to recent visits. Updating the latter can change the preferred action even when the predictor is frozen. With images or continuous states, FPVR computes the cosine in a whitened feature space. In DQN and SAC, it guides action selection while the task learner keeps its extrinsic reward.

## Quick start

From the repository root, reproduce the FourRooms statistics in **Table 1** with Python alone.

```bash
python code/table1/summary.py
```

To also regenerate **Figure 7** and check the PointMaze coverage scores, Maze position controls, and cosine ablation, run the following in a fresh Python 3.10+ environment. This uses the included observations and runs on CPU.

```bash
python -m pip install -r code/requirements-analysis.txt
python code/reproduce.py
```

The script writes the success-rate plot as PDF and PNG alongside a per-seed JSON summary in `code/reproduced_figure/`. For training commands and environment setup, see the [experiment guide](code/README.md).

## Coverage over time

<p align="center">
  <img width="100%" src="assets/umaze.png" alt="PointMaze U-Maze layout, cumulative coverage, and coverage measured in successive 20,000-step windows">
</p>

In reward-free PointMaze, FPVR and ETD both reach all **112 bins** over 100,000 steps. Resetting only the coverage counter every 20,000 steps reveals how often an agent can cover the maze again. In the last window FPVR reaches all 112 bins in each of five runs, while ETD averages 97.8. [View the run summaries](code/pointmaze_umaze/paper_results/coverage/summary.json).

## Experiment map

| Setting | Question | Implementation | Paper |
| --- | --- | --- | --- |
| FourRooms | How fast does the agent cover the grid and adapt to a moved goal? | [Tabular experiments](code/tabular_minigrid_fourrooms/) · [Switch data](code/table1/) | Fig. 4a–c, Table 1 |
| Visual Maze | How does coverage change with image observations? | [Visual experiments](code/visual_minigrid_maze/) · [Position controls](code/maze_position_controls.py) | Figs. 4d–e, 5 |
| Atari 2600 | How does FPVR guide DQN with mixed Monte Carlo returns? | [FPVR + DQN](code/fpvr_dqn_atari/) | Table 2 |
| PointMaze | How well does the agent revisit the maze and find changing hidden goals? | [Coverage](code/pointmaze_umaze/point_maze_fpvr/) · [SAC](code/pointmaze_umaze/mujoco_sac/) | Figs. 6, 7 |

The [supplement](paper/FPVR-Supplement.pdf) contains the pseudo-count and cover-time proofs (A), a worked illustration (B), training algorithms (C), protocols (D), ablations (E), and limitations (F).

## Citation

```bibtex
@inproceedings{fei2027fpvr,
  title     = {Future--Past Visitation Redundancy for Rapid Coverage Exploration in Reinforcement Learning},
  author    = {Fei, Yiming and Qin, Lang and Qing, Yunpeng and Zhou, Shibo and
               Zhang, Mengxiao and Li, Jiazhuo and Yan, Rui and Tang, Huajin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was supported in part by the National Natural Science Foundation of China under Grant Nos. 62236007, 32441113, and 62676365.

The paper carries the AAAI copyright notice. The PointMaze ETD adaptation includes its [upstream Apache 2.0 license](code/pointmaze_umaze/third_party/ETD_APACHE_2.0_LICENSE.txt) and [attribution](code/pointmaze_umaze/README.md#etd-attribution).
