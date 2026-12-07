def parse_args():
    import argparse
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('method', metavar='method', 
                        type=str, choices=['rl', 'bl', 'baf', 'bssf', 'blsf'], 
                        help='choose the method from {"rl", "bl", "baf", "bssf", "blsf"}.')
    
    parser.add_argument('lookahead', metavar='lookahead', 
                        type=int,
                        help='choose the lookahead value.')
    
    parser.add_argument('--data', metavar='', 
                        type=str, default='generated', choices=['generated', 'input', 'file'], 
                        help='choose the input source from {"generated", "input", "file"} (default: generated).')
    
    parser.add_argument('--path', metavar='', 
                        type=str, default=None, 
                        help='set the file path, only used if --data is "file" (default: None).')

    parser.add_argument('--box_order', metavar='',
                        type=str, default='lwh', choices=['lwh', 'whd'],
                        help='column order of box lines in --path: "lwh" (length width height) or "whd" '
                             '(width height depth). The pallet header is always length width height (default: lwh).')
    
    parser.add_argument('--iterations', '--n_iterations', dest='n_iterations', metavar='', 
                        type=int, default=100, 
                        help='set the number of iterations to run (default: 100).')
    
    parser.add_argument('--seed', metavar='', 
                        type=int, default=None, 
                        help='set the global random seed (exploration, replay sampling, and item order unless '
                             '--item_seed/--eval_seed are set) (default: None).')

    parser.add_argument('--item_seed', metavar='',
                        type=int, default=None,
                        help='fixed base seed for the item order of each training episode, only used if --data is "file"; '
                             'episode n uses item_seed + n so runs see identical sequences (default: None, unseeded).')

    parser.add_argument('--eval_seed', metavar='',
                        type=int, default=None,
                        help='fixed base seed for the item order of each evaluation episode (final greedy evaluation '
                             'and non-training runs), only used if --data is "file" (default: None, unseeded).')
    
    parser.add_argument('--verbose', metavar='', 
                        type=int, default=1, 
                        help='set verbose level (default: 1).')
    
    parser.add_argument('--train', 
                        action='store_true', 
                        help='enable training mode, only used if method is "rl" (default: False).')
    
    parser.add_argument('--batch_size', metavar='', 
                        type=int, default=32, 
                        help='set batch_size, only used if train is True (default: 32).')

    parser.add_argument('--expanded_candidates',
                        action='store_true',
                        help='enable four-corner and placed-item placement candidates (default: False)')
    
    parser.add_argument('--visualize', 
                        action='store_true', 
                        help='enable visualization mode (default: False).')

    parser.add_argument('--unity', metavar='',
                        type=str, default=None,
                        help='path to the Unity headless evaluation executable (default: None).')

    parser.add_argument('--unity_parallel', metavar='',
                        type=int, default=1,
                        help='maximum concurrent Unity evaluations (default: 1).')

    parser.add_argument('--unity_timeout', metavar='',
                        type=int, default=600,
                        help='per-episode Unity timeout in seconds (default: 600).')

    parser.add_argument('--unity_level', metavar='',
                        type=int, default=2, choices=[0, 1, 2, 3],
                        help='0: disable Unity entirely; 1: run Unity only on the final greedy evaluation '
                             '(training runs without Unity); 2: also run Unity on every training iteration; '
                             '3: same as 2, accepted for parity with the modified version. '
                             'The baseline never uses Unity for rewards, so this only changes what is logged (default: 2).')

    parser.add_argument('--output_dir', metavar='',
                        type=str, default='.',
                        help='folder for the workbooks, plots, final model, checkpoint and unity_sims folder; created if '
                             'missing (default: current directory).')

    parser.add_argument('--continue', dest='continue_path', metavar='',
                        type=str, default=None,
                        help='output folder of an earlier training run to resume from: restores its checkpoint '
                             '(networks, optimizer, replay buffer) and appends to its workbooks. Everything is written '
                             'to that folder, so --output_dir is ignored (default: None).')
    
    return parser.parse_args()

import numpy as np
import os, shutil, time

from env import *
from agent import *
from unity_evaluator import UnityEvaluator, summarize_stability

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
UNITY_OUTPUT_DIR = os.path.join(PROJECT_DIR, 'unity_sims')
BASELINE_WORKBOOK = os.path.join(PROJECT_DIR, 'baseline_statistics.xlsx')
TRAINING_EPISODES_WORKBOOK = os.path.join(PROJECT_DIR, 'training_episodes.xlsx')
TRAINING_ITERATIONS_WORKBOOK = os.path.join(PROJECT_DIR, 'training_iterations.xlsx')
TRAINING_STABILITY_WORKBOOK = os.path.join(PROJECT_DIR, 'training_stability.xlsx')

heuristics = {
    'bl': bottom_left,
    'baf': best_area_fit, 
    'bssf': best_short_side_fit, 
    'blsf': best_long_side_fit, 
}

def _baseline_row(result, agent, history_index, method, mode, seed,
                  iteration, local_episode, env, file_conveyor):
    utils, n_bins, episode_reward, items_packed = agent.ep_history[history_index]
    stability = result.get('stability') or {}
    summary = summarize_stability(stability)
    steps = stability.get('steps') or []
    final_step = steps[-1] if steps else {}
    pallet_size = (
        file_conveyor.pallet_size
        if file_conveyor is not None and file_conveyor.pallet_size is not None
        else (None, None, None)
    )

    return {
        'method': method,
        'mode': mode,
        'seed': seed,
        'iteration': iteration,
        'episode': local_episode,
        'global_episode': result['episode_id'],
        'pallet_width': pallet_size[0],
        'pallet_height': pallet_size[1],
        'pallet_depth': pallet_size[2],
        'grid_width': env.size[0],
        'grid_height': env.size[1],
        'grid_depth': env.size[2],
        'horizontal_padding': env.h_pad,
        'vertical_padding': env.v_pad,
        'rotation_policy': 'original_and_y_axis_only',
        'items_packed': items_packed,
        'mean_utilization': float(np.mean(utils)) if utils else 0.0,
        'min_utilization': float(np.min(utils)) if utils else 0.0,
        'max_utilization': float(np.max(utils)) if utils else 0.0,
        'used_bins': n_bins,
        'episode_reward': episode_reward,
        'unity_status': result.get('status'),
        'unity_error': result.get('error'),
        'unity_placements': result.get('placements_count'),
        'unity_evaluated_steps': stability.get('evaluated_steps'),
        'final_stability_score': stability.get('final_stability_score'),
        'final_tilt_stability_score': stability.get('final_tilt_stability_score'),
        'final_motion_stability_score': stability.get('final_motion_stability_score'),
        'final_tipped_boxes': final_step.get('num_tipped_boxes'),
        'final_num_boxes': summary['num_boxes'],
        'final_mean_tilt_deg': summary['mean_tilt_deg'],
        'final_max_tilt_deg': summary['max_tilt_deg'],
        'final_max_drift': summary['max_drift'],
        'unity_runtime_seconds': result.get('runtime_seconds'),
        'final_wobbling_boxes': final_step.get('num_wobbling_boxes'),
        'final_unstable_boxes': final_step.get('num_unstable_boxes'),
        'placements_file': result.get('placements_file'),
        'stability_file': result.get('stability_file'),
    }


def _log_order(row):
    """Sort key placing rows in iteration then episode order, with the final 'eval' block last."""
    if row['iteration'] == 'eval':
        return (1, 0, row['episode'])
    return (0, int(row['iteration']), row['episode'])


def _unity_extras(unity_row):
    """Stability columns for one episode from its row in baseline_rows."""
    return {
        'unity_succeeded': unity_row.get('unity_status') == 'completed',
        'stability_score': unity_row.get('final_stability_score'),
        'tilt_stability_score': unity_row.get('final_tilt_stability_score'),
        'motion_stability_score': unity_row.get('final_motion_stability_score'),
        'num_boxes': unity_row.get('final_num_boxes'),
        'tipped_boxes': unity_row.get('final_tipped_boxes'),
        'wobbling_boxes': unity_row.get('final_wobbling_boxes'),
        'unstable_boxes': unity_row.get('final_unstable_boxes'),
        'mean_tilt_deg': unity_row.get('final_mean_tilt_deg'),
        'max_tilt_deg': unity_row.get('final_max_tilt_deg'),
        'max_drift': unity_row.get('final_max_drift'),
        'unity_runtime_seconds': unity_row.get('unity_runtime_seconds'),
    }


def _episode_extras(config, meta, unity_row):
    """Run configuration, item sequence, runtime and (only when Unity ran) stability columns for one episode.
    unity_row is None when Unity did not run on the episode's block."""
    extras = {
        **config,
        'episode_seed': meta['episode_seed'],
        'item_order_hash': meta['item_order_hash'],
        'runtime_seconds': round(meta['runtime_seconds'], 3),
    }
    if unity_row is not None:
        extras.update(_unity_extras(unity_row))
    return extras


def _training_episode_rows(agent, history_start, history_end, iteration,
                           config=None, unity_rows=None):
    """unity_rows is the block's Unity results, or None if Unity did not run on it."""
    unity_by_episode = {row['episode']: row for row in unity_rows or []}
    rows = []
    for local_episode, history_index in enumerate(
            range(history_start, history_end)):
        utils, n_bins, episode_reward, items_packed = agent.ep_history[history_index]
        extras = {}
        if config is not None:
            extras = _episode_extras(
                config,
                agent.ep_meta[history_index],
                (unity_by_episode.get(local_episode) or {}) if unity_rows is not None else None)
        for bin_index, utilization in enumerate(utils):
            rows.append({
                'iteration': iteration,
                'episode': local_episode,
                'bin': bin_index,
                'util_percent': float(utilization) * 100.0,
                'items_packed': items_packed,
                'reward': episode_reward,
                'n_bins': n_bins,
                **extras,
            })
    return rows


def _training_iteration_row(agent, history_start, history_end, iteration,
                            stability_scores=()):
    histories = agent.ep_history[history_start:history_end]
    item_counts = [items_packed for _, _, _, items_packed in histories]
    utilizations = [
        float(utilization)
        for utils, _, _, _ in histories
        for utilization in utils
    ]
    rewards = [float(episode_reward) for _, _, episode_reward, _ in histories]
    def aggregate(values, function):
        return float(function(values)) if values else None

    return {
        'iteration': iteration,
        'mean_util': aggregate(utilizations, np.mean),
        'min_util': aggregate(utilizations, np.min),
        'max_util': aggregate(utilizations, np.max),
        'mean_items_packed': aggregate(item_counts, np.mean),
        'min_items_packed': aggregate(item_counts, np.min),
        'max_items_packed': aggregate(item_counts, np.max),
        'mean_reward': aggregate(rewards, np.mean),
        'min_reward': aggregate(rewards, np.min),
        'max_reward': aggregate(rewards, np.max),
        'mean_stability': aggregate(stability_scores, np.mean),
    }


def _training_stability_row(baseline_row):
    score = baseline_row['final_stability_score']
    succeeded = baseline_row['unity_status'] == 'completed' and score is not None
    return {
        'iteration': baseline_row['iteration'],
        'episode': baseline_row['episode'],
        'global_episode': baseline_row['global_episode'],
        'unity_succeeded': succeeded,
        # Unity never produces a reward in the baseline; the column only keeps the sheet layout identical
        'unity_reward': None,
        'stability_score': round(float(score), 4) if succeeded else None,
    }


def _write_excel(rows, path):
    if not rows:
        return
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError(
            'Excel output requires pandas and openpyxl. Install the '
            'dependencies from originalDeepPack3D/requirements.txt.') from error
    pd.DataFrame(rows).to_excel(path, index=False)
    print(f'Statistics saved to {path}')


def _collect_unity_rows(evaluator, rows, agent, history_start, episode_offset,
                        method, mode, seed, iteration, env, file_conveyor,
                        workbook=BASELINE_WORKBOOK):
    evaluator.wait_all()
    for result in sorted(evaluator.drain(), key=lambda item: item['episode_id']):
        local_episode = result['episode_id'] - episode_offset
        history_index = history_start + local_episode
        if history_index < history_start or history_index >= len(agent.ep_history):
            print(
                f"[Unity] episode {result['episode_id']}: no matching "
                'DeepPack3D episode history')
            continue
        rows.append(_baseline_row(
            result,
            agent,
            history_index,
            method,
            mode,
            seed,
            iteration,
            local_episode,
            env,
            file_conveyor,
        ))

    if rows:
        _write_excel(rows, workbook)


def deeppack3d(method, lookahead, *, n_iterations=100, seed=None, item_seed=None, eval_seed=None, verbose=1, data='generated', path=None, box_order='lwh', train=False, continue_path=None, output_dir='.', visualize=False, batch_size=32, expanded_candidates=False, unity_exe=None, unity_parallel=1, unity_timeout=600, unity_level=2):
    reset_rng(seed)
    resume = continue_path is not None
    if resume:
        output_dir = continue_path
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    baseline_workbook = os.path.join(output_dir, 'baseline_statistics.xlsx')
    episodes_workbook = os.path.join(output_dir, 'training_episodes.xlsx')
    iterations_workbook = os.path.join(output_dir, 'training_iterations.xlsx')
    stability_workbook = os.path.join(output_dir, 'training_stability.xlsx')
    
    env = MultiBinPackerEnv(n_bins=1, 
                            max_bins=1, 
                            size=(32, 32, 32), 
                            k=lookahead, 
                            prealloc_items=100, 
                            verbose=verbose,
                            expanded_candidates=expanded_candidates)

    file_conveyor = None
    if data == 'file':
        file_conveyor = FileConveyor(k=env.k, path=path, box_order=box_order)
        env.conveyor = file_conveyor.reset()
        if file_conveyor.bin_size is not None:
            env.size = file_conveyor.bin_size
            env.inv_scale = file_conveyor.inv_scale
            _, height, _ = env.size
            env.v_pad_headroom = (height + 1) * env.v_pad
            env.packers = [
                SpacePartitioner(
                    env.size,
                    floor_height=env.v_pad,
                    v_pad_headroom=env.v_pad_headroom,
                    h_pad_headroom=env.h_pad,
                )
                for _ in range(env.n_bins)
            ]
            if verbose > 0:
                print(
                    f'Pallet {file_conveyor.pallet_size} -> '
                    f'grid bin {env.size} '
                    f'(scale={file_conveyor.scale:.6f}, '
                    f'1 grid unit = {file_conveyor.inv_scale:.3f} mm)')
    elif data == 'input':
        env.conveyor = InputConveyor(k=env.k).reset()

    unity_evaluator = None
    baseline_rows = []
    training_episode_data = []
    training_iteration_data = []
    training_stability_data = []
    if unity_exe is not None and unity_level > 0:
        unity_evaluator = UnityEvaluator(
            exe_path=unity_exe,
            placements_dir=os.path.join(output_dir, 'unity_sims'),
            max_parallel=unity_parallel,
            timeout=unity_timeout,
        )
        if unity_level >= 2:
            print(f'Unity physics statistics enabled (level {unity_level}, every iteration plus final evaluation): {unity_exe}')
        else:
            print(f'Unity physics statistics enabled (level 1, final evaluation only): {unity_exe}')
    elif unity_exe is not None:
        print('Unity physics statistics disabled (--unity_level=0)')

    # Level 1 trains without Unity; the final evaluation still uses unity_evaluator
    train_unity = unity_evaluator if unity_level >= 2 else None

    if visualize:
        if os.path.exists('./outputs'):
            shutil.rmtree('./outputs')
        os.makedirs('./outputs')

    if train:
        print(f'Training with method "{method}" and lookahead {lookahead}...')
        
        if method != 'rl':
            raise Exception('training mode can only be used if method is "rl"')

        # env = BinPackerEnv(size=(32, 32, 32), k=env.k, bin_size=(32, 32, 32))
        agent = Agent(env, train=True, verbose=verbose > 0, visualize=visualize, batch_size=batch_size)

        # When continuing, restore the checkpoint and load the existing logs so new rows are appended to them
        first_iteration = 1
        if resume:
            import pandas as pd
            state = agent.load_checkpoint(output_dir)
            first_iteration = state['iteration'] + 1

            def load_log(log_path):
                rows = pd.read_excel(log_path).to_dict('records') if os.path.exists(log_path) else []
                # Rows of an iteration that was logged but never checkpointed are dropped; it is run again
                return [row for row in rows
                        if not (isinstance(row['iteration'], (int, np.integer)) and row['iteration'] > state['iteration'])]
            training_episode_data = load_log(episodes_workbook)
            training_iteration_data = load_log(iterations_workbook)
            training_stability_data = load_log(stability_workbook)
            baseline_rows = load_log(baseline_workbook)
            print(f'Continuing from {output_dir}, starting at iteration {first_iteration}')
        agent.new_transitions = []
        # Unity rows arrive in the order the sims finish, so only the rows added by this run are sorted before saving
        stability_start = len(training_stability_data)
        baseline_start = len(baseline_rows)
        # Episode ids are global (they continue across resumes); the agent's history only holds this run's episodes
        id_base = (first_iteration - 1) * 100

        run_config = {
            'implementation': 'baseline',
            'method': method,
            'lookahead': lookahead,
            'data': data,
            'path': path,
            'box_order': box_order,
            'grid_size': 'x'.join(map(str, env.size)),
            'expanded_candidates': expanded_candidates,
            'min_support': env.min_support,
            'unity_level': unity_level if unity_evaluator is not None else 0,
            'unity_rewards': False,
            'seed': seed,
            'item_seed': item_seed,
            'eval_seed': eval_seed,
            'continued_from': continue_path,
        }

        # Unity sims finish on their own schedule and can land after their iteration was logged, so the rows
        # waiting on one are tracked by episode id and filled in by collect_unity().
        pending_unity = {}  # episode id -> (iteration label, mode, local episode, that episode's rows)
        iteration_rows = {}  # iteration label -> its row in training_iteration_data
        stability_scores = {}  # iteration label -> stability scores received so far

        def collect_unity(evaluator):
            """Fill in the Unity columns of every logged episode whose sim has finished since the last call."""
            for result in sorted(evaluator.drain(), key=lambda item: item['episode_id']):
                ep_id = result['episode_id']
                if ep_id not in pending_unity:
                    continue
                label, mode, local_episode, rows = pending_unity.pop(ep_id)
                # Episode ids are global, the agent's history only holds this run's episodes
                unity_row = _baseline_row(
                    result, agent, ep_id - id_base, method, mode, seed, label, local_episode, env, file_conveyor)
                baseline_rows.append(unity_row)
                training_stability_data.append(_training_stability_row(unity_row))
                for row in rows:
                    row.update(_unity_extras(unity_row))
                if unity_row['unity_status'] == 'completed' and unity_row['final_stability_score'] is not None:
                    scores = stability_scores.setdefault(label, [])
                    scores.append(float(unity_row['final_stability_score']))
                    iteration_rows[label]['mean_stability'] = float(np.mean(scores))

        def log_iteration(label, mode, history_start, episode_offset, evaluator):
            history_end = len(agent.ep_history)
            new_rows = _training_episode_rows(
                agent, history_start, history_end, label, config=run_config)
            training_episode_data.extend(new_rows)
            if evaluator is not None:
                rows_by_episode = {}
                for row in new_rows:
                    rows_by_episode.setdefault(row['episode'], []).append(row)
                for local_episode, rows in rows_by_episode.items():
                    pending_unity[episode_offset + local_episode] = (label, mode, local_episode, rows)
            iteration_rows[label] = _training_iteration_row(
                agent, history_start, history_end, label)
            training_iteration_data.append(iteration_rows[label])
            if evaluator is not None:
                collect_unity(evaluator)
            histories = agent.ep_history[history_start:history_end]
            utils_flat = [u for utils, _, _, _ in histories for u in utils]
            return (np.mean(utils_flat) * 100,
                    np.mean([items_packed for _, _, _, items_packed in histories]))

        def save_logs():
            if unity_evaluator is not None:
                collect_unity(unity_evaluator)
            # Unity rows arrive in the order the sims finish, so put them back in iteration and episode order
            training_stability_data[stability_start:] = sorted(training_stability_data[stability_start:], key=_log_order)
            baseline_rows[baseline_start:] = sorted(baseline_rows[baseline_start:], key=_log_order)
            _write_excel(training_episode_data, episodes_workbook)
            _write_excel(training_iteration_data, iterations_workbook)
            if training_stability_data:
                _write_excel(training_stability_data, stability_workbook)
            if baseline_rows:
                _write_excel(baseline_rows, baseline_workbook)

        agent.eps = max(0.975 ** (first_iteration - 1), 0.025)
        last_iteration = first_iteration + n_iterations - 1
        for iteration in range(first_iteration, last_iteration + 1):
            print(f'Iteration {iteration}')
            start_time = time.time()
            history_start = len(agent.ep_history)
            episode_offset = (iteration - 1) * 100
            yield from agent.run(
                100,
                verbose=verbose > 1,
                unity_evaluator=train_unity,
                ep_offset=episode_offset,
                item_seed=None if item_seed is None else item_seed + episode_offset,
            )
            # Only make sure every sim has started; those still running are logged once they finish
            if train_unity is not None:
                print('Waiting for all Unity sims to start...')
                train_unity.wait_started()
            avg_util, avg_items = log_iteration(iteration, 'train', history_start, episode_offset, train_unity)
            print(f'Iteration {iteration} completed in {time.time() - start_time:.2f} seconds, Avg Util: {avg_util:.2f}%, Avg Items: {avg_items:.2f}')
            agent.eps = max(agent.eps * 0.975, 0.025)

            # Logs and checkpoint are saved together so a resume never finds one ahead of the other
            if (iteration + 1) % 10 == 0 or iteration == last_iteration:
                save_logs()
                agent.save_checkpoint(output_dir, iteration)
                print(f'Data and checkpoint saved after iteration {iteration}')

        # Greedy evaluation of the final policy (no exploration, no training), logged as iteration 'eval'
        print('Final evaluation (greedy, no training)...')
        start_time = time.time()
        agent.eps = 0.0
        history_start = len(agent.ep_history)
        episode_offset = last_iteration * 100
        yield from agent.run(
            100,
            verbose=verbose > 1,
            train=False,
            unity_evaluator=unity_evaluator,
            ep_offset=episode_offset,
            item_seed=eval_seed,
        )
        if unity_evaluator is not None:
            print('Waiting for all Unity sims to finish...')
            unity_evaluator.wait_all()
        avg_util, avg_items = log_iteration('eval', 'eval', history_start, episode_offset, unity_evaluator)
        save_logs()
        print(f'Evaluation completed in {time.time() - start_time:.2f} seconds, Avg Util: {avg_util:.2f}%, Avg Items: {avg_items:.2f}')

        if unity_evaluator is not None:
            unity_evaluator.shutdown(wait=True)
            
        data = np.asarray([utils for utils, n_bins, ep_reward, items_packed in agent.ep_history])
        # y = np.ones(100)
        # data = np.convolve(data, y, 'valid') / len(y)
        plt.figure()
        plt.plot(data)
        plt.savefig(os.path.join(output_dir, 'util.jpg'))
        # plt.show()
        
        data = np.asarray([ep_reward for utils, n_bins, ep_reward, items_packed in agent.ep_history])
        # y = np.ones(100)
        # data = np.convolve(data, y, 'valid') / len(y)
        plt.figure()
        plt.plot(data)
        plt.savefig(os.path.join(output_dir, 'ep_reward.jpg'))
        # plt.show()

        import uuid
        uid = uuid.uuid4()
        print(f'saved model at {os.path.join(output_dir, f"{uid}.h5")}')
        agent.q_net.save(os.path.join(output_dir, f'{uid}.h5'))
    else:
        if verbose > 0:
            print(f'Testing with method "{method}" and lookahead {lookahead}...')
        
        if method == 'rl':
            model_path = f'./models/k={lookahead}.h5'
            agent = Agent(env, train=False, verbose=verbose > 0, visualize=visualize, batch_size=batch_size)
            agent.q_net = tf.keras.models.load_model(model_path, compile=False)
            agent.eps = 0.0
        else:
            agent = HeuristicAgent(heuristics[method], env, verbose=verbose > 0, visualize=visualize)
        
        start_time = time.time()
        history_start = len(agent.ep_history)
        
        try:
            yield from agent.run(
                n_iterations,
                verbose=verbose > 1,
                unity_evaluator=unity_evaluator,
                ep_offset=0,
                item_seed=eval_seed,
            )
        except Exception as e:
            if np.all(np.array(env.conveyor.reset().peek()) == None):
                if verbose > 0:
                    print('\n=====the end of conveyor line=====')
            else:
                print(e)

        if unity_evaluator is not None:
            _collect_unity_rows(
                unity_evaluator,
                baseline_rows,
                agent,
                history_start,
                0,
                method,
                'test',
                seed,
                0,
                env,
                file_conveyor,
                baseline_workbook,
            )
            unity_evaluator.shutdown(wait=True)

        if verbose > 0:
            print()
            next_items = np.array(env.conveyor.reset().peek()).tolist()
            avg_util = np.mean([util for utils, n_bins, ep_reward, items_packed in agent.ep_history[:] for util in utils[:]])
            used_items = np.sum([n_bins for utils, n_bins, ep_reward, items_packed in agent.ep_history[:] for util in utils[:]])
            avg_items_packed = np.mean([items_packed for utils, n_bins, ep_reward, items_packed in agent.ep_history[:]])
            
            print(f'Used time: {int(time.time() - start_time)} seconds')
            print(f'Next items: {next_items}')
            print(f'Average space util: {avg_util}')
            print(f'Used bins: {used_items}')
            print(f'Average items packed: {avg_items_packed:.2f}')

def main():
    args = parse_args()
    
    reset_rng(args.seed)

    for _ in deeppack3d(args.method, 
                        args.lookahead, 
                        n_iterations=args.n_iterations, 
                        seed=args.seed, 
                        item_seed=args.item_seed,
                        eval_seed=args.eval_seed,
                        train=args.train, 
                        verbose=args.verbose, 
                        data=args.data, 
                        path=args.path,
                        box_order=args.box_order,
                        visualize=args.visualize, 
                        batch_size=args.batch_size,
                        expanded_candidates=args.expanded_candidates,
                        unity_exe=args.unity,
                        unity_parallel=args.unity_parallel,
                        unity_timeout=args.unity_timeout,
                        unity_level=args.unity_level,
                        continue_path=args.continue_path,
                        output_dir=args.output_dir):
        pass

if __name__ == "__main__":
    main()