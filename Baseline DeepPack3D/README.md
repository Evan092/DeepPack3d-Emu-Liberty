# DeepPack3D
**DeepPack3D** is a Python-based 3D bin-packing software optimized for robotic palletization systems. It supports various methods, including reinforcement learning (RL) and heuristic baselines, and provides flexible options for data input and visualization.

<img src="./outputs/0_0_0.jpg" width="200"><img src="./outputs/0_1_0.jpg" width="200"><img src="./outputs/0_44_0.jpg" width="200">

## Features
- Supports multiple methods: Reinforcement Learning (**RL**), Best Lookahead (**BL**), Best Area Fit (**BAF**), Best Shortest Side Fit (**BSSF**), and Best Longest Side Fit (**BLSF**).
- Provides options for data generation, user input, or loading from a file.
- Offers training and testing modes for RL.
- Includes visualization to monitor the packing process.
- GPU-enabled for accelerated RL training and inference.
- Supports headless Unity stability statistics without changing rewards or training.

## Installation
The software runs in **Python 3.10** and **Tensorflow 2.10.0**.

You can refer to Tensorflow official website for the installation guideline.
> https://www.tensorflow.org/install

### From repository
1. Clone the repository:
```bash
git clone https://github.com/zgtcktom/DeepPack3D.git  
cd DeepPack3D
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have a compatible GPU environment if using RL methods.

### From wheel
Alternatively, you can create a distributable package.

1. Creating a wheel
```bash
python setup.py sdist bdist_wheel
```

2. Install wheel
```bash
pip install ./dist/DeepPack3D-0.1.0-py3-none-any.whl
```

3. Run python module
```bash
python -m deeppack3d rl 5 --n_iterations=-1 --data=file --path=./input.txt --verbose=1
```

## Usage
### Command-Line Interface
You can run DeepPack3D directly from the command line:

```bash
python deeppack3d.py <method> <lookahead> [options]
```
#### Example Command:
```bash
python deeppack3d.py bl 5 --n_iterations=-1 --data=file --path=./input.txt --verbose=1
```

#### Arguments:
- `<method>`: Choose the method from `{"rl", "bl", "baf", "bssf", "blsf"}`.
- `<lookahead>`: Set the lookahead value.

#### Options:

- `--data`: Input source (`generated`, `input`, or `file`). 
    - Default: `generated`.
- `--path`: File path (used only if `--data=file`). 
    - Default: `None`.
- `--box_order`: Column order of box lines in `--path` files (`lwh` or `whd`).
    - Default: `lwh`.
- `--iterations` (alias `--n_iterations`): Number of iterations to run. 
    - Default: `100`.
- `--seed`: Global random seed (exploration, replay sampling, and item order unless the seeds below are set). 
    - Default: `None`.
- `--item_seed`: Fixed base seed for each training episode's item order (used only if `--data=file`); episode `n` uses `item_seed + n`, so separate runs see identical sequences. 
    - Default: `None` (unseeded).
- `--eval_seed`: Fixed base seed for each evaluation episode's item order (final evaluation and non-training runs, used only if `--data=file`). 
    - Default: `None` (unseeded).
- `--verbose`: Verbose level (`0` for silent, `1` for standard, `2` for detailed). 
    - Default: `1`.
- `--train`: Enable training mode (used only with `method=rl`). 
    - Default: `False`.
- `--batch_size`: Batch size (used only with `--train`). 
    - Default: `32`.
- `--visualize`: Enable visualization mode. 
    - Default: `False`.
- `--unity`: Path to the Unity headless evaluation executable.
    - Default: `None`.
- `--unity_parallel`: Maximum number of Unity sims running concurrently. At the end of each training iteration, only waits until every sim has started; sims still running finish in the background and are logged when they land. The final evaluation waits for all of them.
    - Default: `1`.
- `--unity_timeout`: Per-episode Unity timeout in seconds.
    - Default: `600`.
- `--unity_level`: `0` disables Unity, `1` runs Unity only on the final greedy evaluation (training runs without it), `2` also runs it on every training iteration. Unity is never used for rewards in the baseline, so this only changes what is logged. 
    - Default: `2`.
- `--output_dir`: Folder for the workbooks, plots, final model, checkpoint and `unity_sims` (created if missing). 
    - Default: the folder containing `deeppack3d.py`.
- `--continue`: Output folder of an earlier training run to resume from (used only with `--train`). Everything is read from and written to that folder, so `--output_dir` is ignored. Iterations continue after the last checkpointed one, `--iterations` is the number of additional iterations, exploration, learning rate and step counter resume at the values for that iteration, and the workbooks are appended to. 
    - Default: `None`.

A training run writes a checkpoint after every iteration: `agent.h5` (online network), `agent_target.h5` (the network that is trained), `agent_optimizer.npz`, `agent_state.json` (written last, it marks the checkpoint complete) and `agent_memory/iteration_NNNN.pkl`, the transitions that iteration added to the replay buffer. The replay buffer is stored one small file per iteration, because the 1,000,000-transition buffer grows to tens of GB. Resuming loads them in order. The random number generator state is not saved, so a resumed run is not bit-identical to an uninterrupted one. If a run stopped after logging an iteration but before checkpointing it, that iteration's log rows are dropped on resume and the iteration is run again.

### Pallet and box input

The normalized file format starts with pallet dimensions in length, width,
height order, followed by a blank line and one box per line. Box columns are
read according to `--box_order`:

- `lwh` (default): length, width, height. Height is the third value.
- `whd`: width, height, depth. Height is the second value. This is the original
    DeepPack3D order, used by the bundled headerless `input.txt`.

```text
1200 1000 1800

260.35 158.75 190.5
228.6 203.2 152.4
```

Pallet and box dimensions are divided by 20 and rounded to integer grid units.
The example pallet therefore becomes an internal `(W, H, D)` bin of
`(60, 90, 50)`. Legacy files without the blank header separator continue to be
read as integer box streams.

The baseline uses `1` grid unit (20 mm) of horizontal clearance between boxes
and `0.5` grid units of vertical clearance. Horizontal clearance may extend past
the pallet edge, so boxes can sit flush with it. Only the supplied orientation
and a rotation around the Y axis are allowed, so boxes cannot be turned onto a
different face. Clearance affects placement feasibility, while utilization and
the original reward equation use physical box dimensions. Unity releases each
box `0.5` grid units above the height where it will physically rest.

### Unity stability baseline

Run a heuristic baseline from this directory with:

```bash
python deeppack3d.py bl 5 \
  --data=file \
  --path=../input.txt \
  --n_iterations=1 \
  --unity=../PackingSim_Linux/PackingSim_Linux.x86_64
```

The same `--unity` option can be used for RL testing or training. Unity is
strictly observational: its results are never added to environment rewards,
episode rewards, replay memory, Q targets, or model updates.

Per-episode inputs and raw Unity results are written to `unity_sims/`. Aggregate
packing and final stability statistics are written to
`baseline_statistics.xlsx`. The raw JSON files remain authoritative for
per-step and per-box stability details. Excel output requires `pandas` and
`openpyxl` from `requirements.txt`.

Training also writes three cumulative workbooks after every completed
iteration, using the same columns as the main project so the two can be
compared directly. Iterations are numbered from 1:

- `training_episodes.xlsx` contains one row per packed bin and episode, with
    `iteration`, `episode`, `bin`, `util_percent`, `items_packed`, `reward`, and
    `n_bins`.
- `training_iterations.xlsx` contains the mean, min, and max utilization,
    item count, and reward of each 100-episode training iteration, plus
    `mean_stability` when Unity is enabled.
- `training_stability.xlsx` contains `iteration`, `episode`, `global_episode`,
    `unity_succeeded`, `unity_reward`, and `stability_score` per episode. It is
    created only when Unity results are available. `unity_reward` is always
    empty because the baseline never uses Unity for rewards.

The episode and iteration workbooks do not require Unity. All three files are
written inside this directory, even when the command is launched from its
parent directory. The detailed per-episode Unity statistics (tilt and motion
scores, tipped, wobbling and unstable box counts, artifact paths) are in
`baseline_statistics.xlsx`.

After the last training iteration, a final greedy evaluation (100 episodes, no
exploration and no training) runs and is logged as iteration `eval` in all three
workbooks, and with mode `eval` in `baseline_statistics.xlsx`.

### Per-episode columns in `training_episodes.xlsx`

Besides `iteration`, `episode`, `bin`, `util_percent`, `items_packed`, `reward`
and `n_bins`, every row of `training_episodes.xlsx` (including the final
`eval` rows) carries:

- Configuration: `implementation`, `method`, `lookahead`, `data`, `path`,
    `box_order`, `grid_size`, `expanded_candidates`, `min_support`, `unity_level`,
    `unity_rewards`, `seed`, `item_seed`, `eval_seed`, `continued_from`.
- Item sequence: `episode_seed` (`item_seed + n` for training, `eval_seed + n`
    for evaluation, empty when unseeded) and `item_order_hash`, a hash of the
    episode's full item order. Equal hashes mean two runs saw the same sequence.
- `runtime_seconds`: wall time of the episode.
- Unity, only on rows whose episodes Unity ran on (`unity_level` 2 for
    training iterations, 1 or 2 for the `eval` rows): `unity_succeeded`,
    `stability_score`, `tilt_stability_score`, `motion_stability_score`,
    `num_boxes`, `tipped_boxes`, `wobbling_boxes`, `unstable_boxes`,
    `mean_tilt_deg`, `max_tilt_deg`, `max_drift` (largest recent drift of any
    box) and `unity_runtime_seconds`.

Run the focused baseline regression tests with:

```bash
python -m unittest discover -s tests -v
```

### Library
You can also import DeepPack3D as a Python library to integrate with other systems or workflows.

Example:
```python
from deeppack3d import deeppack3d

for result in deeppack3d('rl', 5, n_iterations=-1, data='file', path='./input.txt', verbose=0):
	if result is None:
	 	print('new bin')
		continue
	_, (x, y, z), (w, h, d), _ = result
	print(f'placing item ({w}, {h}, {d}) at ({x}, {y}, {z})')
```

## Contributing
Contributions are welcome! Feel free to open issues or submit pull requests to improve the software.

## Citation/Reference
If you find this package useful, please feel free to cite our following work.

Tsang, Y. P., Mo, D. Y., Chung, K. T., & Lee, C. K. M. (2025). A deep reinforcement learning approach for online and concurrent 3D bin packing optimisation with bin replacement strategies. *Computers in Industry*, *164*, 104202. https://doi.org/10.1016/j.compind.2024.104202

## License
This project is licensed under the MIT License. See the LICENSE file for details.
