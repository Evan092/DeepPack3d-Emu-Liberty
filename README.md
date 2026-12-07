# DeepPack3D
**DeepPack3D** is a Python-based 3D bin-packing software optimized for robotic palletization systems. It supports various methods, including reinforcement learning (RL) and heuristic baselines, and provides flexible options for data input and visualization.

<img src="./outputs/bin0/0_0.jpg" width="200"><img src="./outputs/bin0/1_0.jpg" width="200">
<img src="./outputs/bin0/10_0.jpg" width="200"><img src="./outputs/bin0/69_0.jpg" width="200">

## Features
- Supports multiple methods: Reinforcement Learning (**RL**), Best Lookahead (**BL**), Best Area Fit (**BAF**), Best Shortest Side Fit (**BSSF**), and Best Longest Side Fit (**BLSF**).
- Provides options for data generation, user input, or loading from a file.
- Offers training and testing modes for RL.
- Includes visualization to monitor the packing process.
- GPU-enabled for accelerated RL training and inference.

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
- `--box_order`: Column order of box lines in `--path` files: `lwh` (length width height) or `whd` (width height depth). The pallet header line is always length width height.
    - Default: `lwh`.
- `--iterations` (alias `--n_iterations`): Number of iterations to run. 
    - Default: `100`.
- `--continue`: Folder from a previous training run containing `agent.h5`, `agent_memory.pkl` and the `training_*.xlsx` logs (used only with `--train`). Training resumes from them, new iterations are numbered after the last logged one, and logs are appended to the existing xlsx files. Exploration, learning rate, replay-sampling beta and target-sync timing resume at the values for that iteration (the training step count is read from `agent_state.json`, or estimated from the episode log for older saves). The optimizer state (Adam moments, step count and learning rate) is saved to `agent_optimizer.npz` after every iteration; when that file exists it is restored and its learning rate takes precedence over the calculated one, otherwise the optimizer starts empty with the scheduled learning rate. 
    - Default: `None`.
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
- `--expanded_candidates` / `--no-expanded_candidates`: Use four-corner and placed-box placement candidates, or the original single near corner per free split. 
    - Default: expanded.
- `--visualize`: Enable visualization mode. 
    - Default: `False`.
- `--unity`: Path to the Unity headless evaluation executable (`PackingSim_Linux.x86_64`). 
    - Default: `None`.
- `--unity_level`: `0` disables Unity, `1` runs Unity only on the final greedy evaluation (training runs without it), `2` also runs it on every training iteration for logging only, `3` does the same as `2` and also uses its stability rewards for reward shaping. 
    - Default: `2`.
- `--unity_parallel`: Maximum number of Unity sims running concurrently. At the end of each iteration, training only waits until every sim has started; sims still running finish in the background, and their rewards and log columns are filled in when they land. 
    - Default: `6`.
- `--output_dir`: Folder for the model, replay memory, logs, plots and `unity_sims` of a fresh training run (created if missing); a `--continue` run keeps using its own folder. 
    - Default: current directory.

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
- Unity, only on rows whose episodes Unity ran on (`unity_level` 2 or 3 for
    training iterations, 1, 2 or 3 for the `eval` rows): `unity_succeeded`,
    `stability_score`, `tilt_stability_score`, `motion_stability_score`,
    `num_boxes`, `tipped_boxes`, `wobbling_boxes`, `unstable_boxes`,
    `mean_tilt_deg`, `max_tilt_deg`, `max_drift` (largest recent drift of any
    box) and `unity_runtime_seconds`.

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
