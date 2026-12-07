import numpy as np
import json, os, shutil, time
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from env import *
from agent import *
import pandas as pd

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

    parser.add_argument('--continue', dest='continue_path', metavar='',
                        type=str, default=None,
                        help='folder containing agent.h5, agent_memory.pkl and the training xlsx logs from a previous '
                             'training run; training resumes from them and appends to the logs (default: None).')
    
    parser.add_argument('--batch_size', metavar='', 
                        type=int, default=32, 
                        help='set batch_size, only used if train is True (default: 32).')
    
    parser.add_argument('--expanded_candidates',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='use four-corner and placed-box placement candidates; --no-expanded_candidates uses the '
                             'original single near corner per free split (default: True).')

    parser.add_argument('--visualize', 
                        action='store_true', 
                        help='enable visualization mode (default: False).')
    
    parser.add_argument('--unity', metavar='', 
                        type=str, default=None, 
                        help='path to PackingSim_Linux.x86_64 for physics eval (default: None).')
    
    parser.add_argument('--unity_level', metavar='', 
                        type=int, default=2, choices=[0, 1, 2, 3], 
                        help='0: disable Unity entirely; 1: run Unity only on the final greedy evaluation '
                             'for stability logging (no reward shaping); 2: also run Unity on every training '
                             'iteration for logging only; 3: like 2, but also use its stability rewards (default: 2).')
    parser.add_argument('--unity_parallel', metavar='', 
                        type=int, default=6, 
                        help='maximum number of Unity sims running concurrently (default: 6).')

    parser.add_argument('--output_dir', metavar='',
                        type=str, default='.',
                        help='folder for the model, memory, logs and plots of a fresh training run, and for the '
                             'unity_sims folder; created if missing. A --continue run keeps writing to its own folder '
                             '(default: current directory).')
    
    return parser.parse_args()

heuristics = {
    'bl': bottom_left,
    'baf': best_area_fit, 
    'bssf': best_short_side_fit, 
    'blsf': best_long_side_fit, 
}

def save_line_plot(values, path):
    """Save a line plot of `values` to `path`."""
    sns.lineplot(data=np.asarray(values))
    plt.savefig(path)
    # plt.show()
    plt.close()  # show() used to close the figure; without this the next plot would be drawn on top of this one

def log_order(row):
    """Sort key placing rows in iteration then episode order, with the final 'eval' block last."""
    if row['iteration'] == 'eval':
        return (1, 0, row['episode'])
    return (0, int(row['iteration']), row['episode'])

def episode_extras(run_config, meta):
    """Run configuration, item sequence and runtime columns for one episode."""
    return {
        **run_config,
        'episode_seed': meta['episode_seed'],
        'item_order_hash': meta['item_order_hash'],
        'runtime_seconds': round(meta['runtime_seconds'], 3),
    }

def unity_columns(result):
    """Unity stability columns for one episode from its sim result record. result=None gives the blank placeholder
    columns an episode carries from the moment it is logged until its sim finishes."""
    result = result or {}
    return {
        'unity_succeeded': result.get('status') == 'completed',
        **summarize_stability(result.get('stability') or {}),
        'unity_runtime_seconds': result.get('runtime_seconds'),
    }

def training_episode_rows(agent, history_start, history_end, label, run_config, unity_ran):
    """One row per bin for each episode in agent.ep_history[history_start:history_end]. When Unity ran on the block,
    every row starts with blank Unity columns that are filled in once its sim result arrives."""
    rows_by_episode = {}
    for ep_idx, history_index in enumerate(range(history_start, history_end)):
        utils, n_bins, ep_reward, items_packed = agent.ep_history[history_index]
        extras = episode_extras(run_config, agent.ep_meta[history_index])
        if unity_ran:
            extras.update(unity_columns(None))
        rows_by_episode[ep_idx] = [{
            'iteration': label,
            'episode': ep_idx,
            'bin': bin_idx,
            'util_percent': float(util) * 100.0,
            'items_packed': items_packed,
            'reward': ep_reward,
            'n_bins': n_bins,
            **extras,
        } for bin_idx, util in enumerate(utils)]
    return rows_by_episode

def training_iteration_row(agent, history_start, history_end, label):
    """Summary row for the episodes in agent.ep_history[history_start:history_end]; mean_stability is filled in as
    Unity results arrive."""
    histories = agent.ep_history[history_start:history_end]
    utilizations = [float(util) for utils, _, _, _ in histories for util in utils]
    item_counts = [items_packed for _, _, _, items_packed in histories]
    rewards = [float(ep_reward) for _, _, ep_reward, _ in histories]

    def aggregate(values, function):
        return float(function(values)) if values else None

    return {
        'iteration': label,
        'mean_util': aggregate(utilizations, np.mean),
        'min_util': aggregate(utilizations, np.min),
        'max_util': aggregate(utilizations, np.max),
        'mean_items_packed': aggregate(item_counts, np.mean),
        'min_items_packed': aggregate(item_counts, np.min),
        'max_items_packed': aggregate(item_counts, np.max),
        'mean_reward': aggregate(rewards, np.mean),
        'min_reward': aggregate(rewards, np.min),
        'max_reward': aggregate(rewards, np.max),
        'mean_stability': None,
    }

def estimate_training_steps(episode_rows, updates_per_episode=1, min_memory=1000):
    """Gradient steps taken so far, rebuilt from the episode log for saves that predate agent_state.json.
    Training only starts once the replay buffer holds more than min_memory transitions (one per packed item),
    then runs updates_per_episode steps after every episode. Evaluation rows never train."""
    episodes = {}
    for row in episode_rows:
        if isinstance(row['iteration'], (int, np.integer)):
            episodes[(int(row['iteration']), int(row['episode']))] = row['items_packed']
    transitions = steps = 0
    for key in sorted(episodes):
        transitions += episodes[key]
        if transitions > min_memory:
            steps += updates_per_episode
    return steps

def deeppack3d(method, lookahead, *, n_iterations=100, seed=None, item_seed=None, eval_seed=None, verbose=1, data='generated', path=None, box_order='lwh', train=False, continue_path=None, output_dir='.', visualize=False, batch_size=32, expanded_candidates=True, unity_exe=None, unity_level=2, unity_parallel=6):
    reset_rng(seed)
    
    env = MultiBinPackerEnv(n_bins=1, 
                            max_bins=1, 
                            size=(32, 32, 32), 
                            k=lookahead, 
                            prealloc_items=100, 
                            verbose=verbose,
                            expanded_candidates=expanded_candidates)

    if data == 'file':
        file_conveyor = FileConveyor(k=env.k, path=path, box_order=box_order)
        env.conveyor = file_conveyor.reset()
        # If the file specifies a pallet size, rescale the env to match
        if file_conveyor.bin_size is not None:
            env.size = file_conveyor.bin_size
            # Store inverse scale for converting grid coords back to real-world units
            env.inv_scale = file_conveyor.inv_scale
            # Recompute v_pad_headroom for the grid bin height
            W, H, D = env.size
            env.v_pad_headroom = (H + 1) * env.v_pad
            env.packers = [SpacePartitioner(env.size, floor_height=env.v_pad,
                                            v_pad_headroom=env.v_pad_headroom,
                                            h_pad_headroom=env.h_pad)
                           for _ in range(env.n_bins)]
            if verbose > 0:
                print(f'Pallet {file_conveyor.pallet_size} -> '
                      f'grid bin {env.size} '
                      f'(scale={file_conveyor.scale:.6f}, '
                      f'1 grid unit = {file_conveyor.inv_scale:.3f} mm)')
    elif data == 'input':
        env.conveyor = InputConveyor(k=env.k).reset()

    if visualize:
        if os.path.exists('./outputs'):
            shutil.rmtree('./outputs')
        os.makedirs('./outputs')

    resume = continue_path is not None
    out_dir = continue_path if resume else output_dir
    os.makedirs(out_dir, exist_ok=True)

    # Initialize Unity evaluator if exe path provided and not disabled by level 0
    unity_evaluator = None
    unity_rewards = train and unity_level >= 3
    if unity_exe is not None and unity_level > 0:
        unity_evaluator = UnityEvaluator(
            exe_path=unity_exe,
            placements_dir=os.path.join(out_dir, 'unity_sims'),
            max_parallel=unity_parallel,
            timeout=600,
            # Cost of one fully tipped box; gives ~-20±13 per episode against the env reward's ~58±9
            reward_scale=2.0,
        )
        if not train:
            print(f'Unity physics eval enabled (test run, statistics only): {unity_exe}')
        elif unity_rewards:
            print(f'Unity physics eval enabled (level 3, every iteration with reward shaping, plus final evaluation): {unity_exe}')
        elif unity_level >= 2:
            print(f'Unity physics eval enabled (level 2, every iteration for logging only, plus final evaluation): {unity_exe}')
        else:
            print(f'Unity physics eval enabled (level 1, final evaluation logging only): {unity_exe}')
    elif unity_exe is not None:
        print('Unity physics eval disabled (--unity_level=0)')

    if train:
        print(f'Training with method "{method}" and lookahead {lookahead}...')
        
        if method != 'rl':
            raise Exception('training mode can only be used if method is "rl"')

        # env = BinPackerEnv(size=(32, 32, 32), k=env.k, bin_size=(32, 32, 32))

        episodes_xlsx = os.path.join(out_dir, 'training_episodes.xlsx')
        iterations_xlsx = os.path.join(out_dir, 'training_iterations.xlsx')
        stability_xlsx = os.path.join(out_dir, 'training_stability.xlsx')
        agent = Agent(env, train=True, verbose=verbose > 0, visualize=visualize, batch_size=batch_size)

        # Initialize lists to store episode data
        episode_data = []
        iteration_data = []
        stability_data = []

        # When continuing, restore the checkpoint and load the existing logs so new rows are appended to them
        first_iteration = 1
        if resume:
            def load_log(log_path):
                return pd.read_excel(log_path).to_dict('records') if os.path.exists(log_path) else []
            episode_data = load_log(episodes_xlsx)
            iteration_data = load_log(iterations_xlsx)
            stability_data = load_log(stability_xlsx)

            # Saves that predate the iteration/epoch fields fall back to the logs
            done_iterations = [r['iteration'] for r in iteration_data if isinstance(r['iteration'], (int, np.integer))]
            state = agent.load_checkpoint(out_dir, fallback_state={
                'iteration': int(max(done_iterations)) if done_iterations else 0,
                'epoch': estimate_training_steps(episode_data, agent.updates_per_episode),
            })
            first_iteration = state['iteration'] + 1

            # Rows of an iteration that was logged but never checkpointed are dropped; it is run again
            def checkpointed(row):
                return not (isinstance(row['iteration'], (int, np.integer)) and row['iteration'] > state['iteration'])
            episode_data = [row for row in episode_data if checkpointed(row)]
            iteration_data = [row for row in iteration_data if checkpointed(row)]
            stability_data = [row for row in stability_data if checkpointed(row)]
            print(f'Continuing from {continue_path}, starting at iteration {first_iteration}')

        # Stability rows arrive in the order the sims finish, so the rows added by this run are sorted before saving
        stability_start = len(stability_data)

        # Decay is applied once per finished iteration, so resuming picks the schedule up where it left off
        agent.eps = max(0.975 ** (first_iteration - 1), 0.025)
        if resume:
            print(f'Resuming with eps={agent.eps:.4f}')

        run_config = {
            'implementation': 'modified',
            'method': method,
            'lookahead': lookahead,
            'data': data,
            'path': path,
            'box_order': box_order,
            'grid_size': 'x'.join(map(str, env.size)),
            'expanded_candidates': expanded_candidates,
            'min_support': env.min_support,
            'unity_level': unity_level if unity_evaluator is not None else 0,
            'unity_rewards': unity_evaluator is not None and unity_rewards,
            'seed': seed,
            'item_seed': item_seed,
            'eval_seed': eval_seed,
            'continued_from': continue_path,
        }

        # Unity sims finish on their own schedule and can land after their iteration was logged, so the rows
        # waiting on one are tracked by episode id and filled in by collect_unity().
        pending_unity = {}  # episode id -> (iteration label, episode index, that episode's rows)
        iteration_rows = {}  # iteration label -> its row in iteration_data
        stability_scores = {}  # iteration label -> stability scores received so far

        def collect_unity():
            """Fill in the Unity columns of every logged episode whose sim has finished since the last call."""
            if unity_evaluator is None:
                return
            for result in sorted(unity_evaluator.drain_log(), key=lambda r: r['episode_id']):
                ep_id = result['episode_id']
                if ep_id not in pending_unity:
                    continue
                label, ep_idx, rows = pending_unity.pop(ep_id)
                columns = unity_columns(result)
                completed = columns['unity_succeeded']
                stability_score = columns['stability_score']
                scored = completed and stability_score is not None
                stability_data.append({
                    'iteration': label,
                    'episode': ep_idx,
                    'global_episode': ep_id,
                    'unity_succeeded': scored,
                    'unity_reward': round(result['unity_reward'], 4) if completed else None,
                    'stability_score': round(float(stability_score), 4) if scored else None,
                })
                for row in rows:
                    row.update(columns)
                if scored:
                    scores = stability_scores.setdefault(label, [])
                    scores.append(float(stability_score))
                    iteration_rows[label]['mean_stability'] = float(np.mean(scores))

        def log_block(label, history_start, ep_offset, unity_ran):
            """Log the episodes in agent.ep_history[history_start:] under iteration `label`, then fill in any Unity
            results that have arrived. ep_offset is the Unity episode id of the block's first episode; unity_ran says
            whether Unity ran on it."""
            history_end = len(agent.ep_history)
            rows_by_episode = training_episode_rows(agent, history_start, history_end, label, run_config, unity_ran)
            for ep_idx, rows in rows_by_episode.items():
                episode_data.extend(rows)
                if unity_ran:
                    pending_unity[ep_offset + ep_idx] = (label, ep_idx, rows)
            iteration_rows[label] = training_iteration_row(agent, history_start, history_end, label)
            iteration_data.append(iteration_rows[label])
            collect_unity()
            return iteration_rows[label]

        def save_logs():
            collect_unity()
            pd.DataFrame(episode_data).to_excel(episodes_xlsx, index=False)
            pd.DataFrame(iteration_data).to_excel(iterations_xlsx, index=False)
            if stability_data:
                stability_data[stability_start:] = sorted(stability_data[stability_start:], key=log_order)
                pd.DataFrame(stability_data).to_excel(stability_xlsx, index=False)
        
        last_iteration = first_iteration + n_iterations - 1
        for i in range(first_iteration, last_iteration + 1):
            print(f'Iteration {i}')
            start_time = time.time()
            history_start = len(agent.ep_history)
            
            # Unity runs during training at level 2 (logging only) and level 3 (also reward shaping)
            active_unity = unity_evaluator if unity_level >= 2 else None
            
            yield from agent.run(100, verbose=verbose > 1, unity_evaluator=active_unity, unity_rewards=unity_rewards, ep_offset=(i - 1) * 100,
                                  item_seed=None if item_seed is None else item_seed + (i - 1) * 100)

            # Make sure every Unity sim has at least started (so the queue can't grow across iterations), then apply
            # the stability rewards that have arrived. Sims still running finish in the background and are applied
            # and logged once they land.
            if active_unity is not None:
                print('Waiting for all Unity sims to start...')
                active_unity.wait_started()
                if unity_rewards:
                    agent.apply_unity_results(active_unity)
                else:
                    # Unused reward copies would otherwise pile up in the queue for the whole run
                    active_unity.drain()

            summary = log_block(i, history_start, (i - 1) * 100, active_unity is not None)

            #agent.eps = max(agent.eps * 0.95, 0.025)
            agent.eps = max(agent.eps * 0.975, 0.025)
            
            # Logs and checkpoint are saved together so a resume never finds one ahead of the other
            if (i + 1) % 10 == 0 or i == last_iteration:
                save_logs()
                agent.save_checkpoint(out_dir, i)
                print(f'Data and checkpoint saved after iteration {i}')
            
            print(f'Iteration {i} completed in {time.time() - start_time:.2f} seconds, Avg Util: {summary["mean_util"]*100:.2f}%, Avg Items: {summary["mean_items_packed"]:.2f}')

        # Final greedy evaluation of the trained policy (no exploration, no training), logged as iteration 'eval'
        print('Final evaluation (greedy, no training)...')
        start_time = time.time()
        agent.eps = 0.0
        history_start = len(agent.ep_history)
        yield from agent.run(100, verbose=verbose > 1, train=False, unity_evaluator=unity_evaluator, unity_rewards=False, ep_offset=last_iteration * 100, item_seed=eval_seed)  # follows the last training iteration's episode ids
        if unity_evaluator is not None:
            print('Waiting for all Unity sims to finish...')
            unity_evaluator.wait_all()
        summary = log_block('eval', history_start, last_iteration * 100, unity_evaluator is not None)
        save_logs()
        print(f'Evaluation completed in {time.time() - start_time:.2f} seconds, Avg Util: {summary["mean_util"]*100:.2f}%, Avg Items: {summary["mean_items_packed"]:.2f}')
            
        if unity_evaluator is not None:
            unity_evaluator.shutdown(wait=True)

        save_line_plot([utils for utils, n_bins, ep_reward, items_packed in agent.ep_history], os.path.join(out_dir, 'util.jpg'))
        save_line_plot([ep_reward for utils, n_bins, ep_reward, items_packed in agent.ep_history], os.path.join(out_dir, 'ep_reward.jpg'))

        import uuid
        uid = uuid.uuid4()
        print(f'saved model at {os.path.join(out_dir, f"{uid}.h5")}')
        agent.q_net.save(os.path.join(out_dir, f'{uid}.h5'))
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
        
        try:
            yield from agent.run(n_iterations, verbose=verbose > 1, unity_evaluator=unity_evaluator, ep_offset=0, item_seed=eval_seed)
        except Exception as e:
            if np.all(np.array(env.conveyor.reset().peek()) == None):
                if verbose > 0:
                    print('\n=====the end of conveyor line=====')
            else:
                print(e)

        if unity_evaluator is not None:
            print('Waiting for all Unity sims to finish...')
            unity_evaluator.wait_all()
            test_rows = []
            for result in sorted(unity_evaluator.drain_log(), key=lambda r: r['episode_id']):
                ep_id = result['episode_id']
                if ep_id >= len(agent.ep_history):
                    print(f'[Unity] episode {ep_id}: no matching DeepPack3D episode history')
                    continue
                utils, n_bins, ep_reward, items_packed = agent.ep_history[ep_id]
                test_rows.append({
                    'method': method,
                    'mode': 'test',
                    'lookahead': lookahead,
                    'data': data,
                    'path': path,
                    'seed': seed,
                    'eval_seed': eval_seed,
                    'iteration': 0,
                    'episode': ep_id,
                    'global_episode': ep_id,
                    'items_packed': items_packed,
                    'mean_utilization': float(np.mean(utils)) if utils else 0.0,
                    'min_utilization': float(np.min(utils)) if utils else 0.0,
                    'max_utilization': float(np.max(utils)) if utils else 0.0,
                    'used_bins': n_bins,
                    'episode_reward': ep_reward,
                    'unity_reward': round(result['unity_reward'], 4) if result['status'] == 'completed' else None,
                    'unity_status': result['status'],
                    'unity_error': result['error'],
                    'unity_placements': result['placements_count'],
                    'episode_seed': agent.ep_meta[ep_id]['episode_seed'],
                    'item_order_hash': agent.ep_meta[ep_id]['item_order_hash'],
                    'runtime_seconds': round(agent.ep_meta[ep_id]['runtime_seconds'], 3),
                    **unity_columns(result),
                    'placements_file': result['placements_file'],
                    'stability_file': result['stability_file'],
                })
            if test_rows:
                test_xlsx = os.path.join(out_dir, 'test_statistics.xlsx')
                pd.DataFrame(test_rows).to_excel(test_xlsx, index=False)
                print(f'Statistics saved to {test_xlsx}')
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
                        continue_path=args.continue_path,
                        output_dir=args.output_dir,
                        expanded_candidates=args.expanded_candidates,
                        verbose=args.verbose, 
                        data=args.data, 
                        path=args.path,
                        box_order=args.box_order,
                        visualize=args.visualize, 
                        batch_size=args.batch_size,
                        unity_exe=args.unity,
                        unity_level=args.unity_level,
                        unity_parallel=args.unity_parallel):
        pass

if __name__ == "__main__":
    main()